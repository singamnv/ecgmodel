"""Train the image model on ECG pages rendered on the fly.

Usage:
    .venv/bin/python -m ecgai.train.train_image --config configs/image_baseline_cpu.yaml
    .venv/bin/python -m ecgai.train.train_image --config configs/image_baseline_cpu.yaml --set epochs=2 out_dir=runs/try
    .venv/bin/python -m ecgai.train.train_image --config configs/image_baseline_cpu.yaml --resume

A start without --resume in a folder that already holds last.pt is refused, because it would
delete the logs of that run and overwrite its checkpoints. Add --resume to continue, choose
another name or out_dir, or pass --overwrite to start over on purpose.

Outputs in OUT (config out_dir, default runs/<name>):
    train.log    everything printed, including a progress line every log_every steps (tail -f it)
    log.jsonl    one JSON line per epoch: losses, images per second, validation AUROC per task
    last.pt      newest checkpoint with everything --resume needs; written after every epoch and,
                 with save_every > 0, also every save_every steps inside an epoch and once more
                 before every validation
    best.pt      checkpoint of the epoch with the best validation summary score (the mean of the
                 mean AUROC of the trained clinical targets and the mean AUROC of the trained ECG
                 findings, ecgai.train.metrics.summary_score)

What one step does: draw a batch with the weighted sampler, render every ECG as a page image
(ecgai.render, profile train_profile), preprocess it (ecgai.preprocess), and minimize the masked
multi-task BCE over the registry tasks, plus kd_weight * distillation loss when teacher logits
are configured. Validation, model selection, and best.pt use the EMA weights on fixed
val_profile images of the val split.

Resuming is exact: images are a function of (seed, epoch, ECG), the epoch's draws of
(seed, epoch), the learning rate and the dropout masks of the step number, and last.pt holds
the weights, EMA, optimizer, and counters. A run that is killed and resumed therefore ends with
the same weights as an uninterrupted one (same machine, same thread count). The best score is
never taken from last.pt: on --resume it is computed again from the validation metrics stored in
best.pt, with the current summary rule, so best.pt and the score to beat always belong together.
At an epoch end best.pt is written before last.pt, and last.pt carries the epoch's log line, so a
kill between the writes loses neither the best checkpoint nor the line in log.jsonl.

Next steps after training: ecgai.train.evaluate (test metrics) and ecgai.train.export (ONNX).
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset

from ecgai.models.image_model import ECGImageModel, count_parameters
from ecgai.preprocess import PreprocessSpec
from ecgai.render import PROFILES
from ecgai.train.common import (
    CombinedData,
    ModelEMA,
    append_jsonl,
    cosine_warmup_lr,
    json_safe,
    load_checkpoint,
    load_config,
    load_data,
    load_teacher_logits,
    logged_epochs,
    save_checkpoint,
    seed_everything,
    teacher_coverage,
    weight_decay_groups,
)
from ecgai.train.dataset import (
    ECGImageDataset,
    draw_epoch_rows,
    draw_non_ecg,
    limit_rows,
    make_loader,
    sampled_prevalence,
    sampling_weights,
    spread_rows,
    target_positive,
)
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS
from ecgai.train.evaluate import input_check_metrics, predict_rows, resolve_device
from ecgai.train.losses import kd_bce_with_logits, masked_bce_with_logits
from ecgai.train.metrics import evaluate_tasks, summary_score

# Every accepted config key with its default. Unknown keys are rejected so a typo in --set
# cannot silently do nothing. configs/image_baseline_cpu.yaml documents each key.
DEFAULTS: dict = {
    "name": "image_model",
    "out_dir": None,  # None means runs/<name>
    # All three stores: OMI labels exist only in chongqing and AF risk labels only in mimic_iv_ecg.
    "stores": ["data/processed/ptbxl", "data/processed/chongqing", "data/processed/mimic_iv_ecg"],
    # model
    "backbone": "convnext_atto",
    "pretrained": False,  # True: timm downloads ImageNet weights (needs internet)
    "pretrained_file": None,  # local weights from scripts/fetch_pretrained.py; implies pretrained
    "height": 320,
    "width": 448,
    "drop_rate": 0.1,
    "drop_path_rate": 0.0,
    "channels_last": False,  # NHWC memory layout for the model and its inputs
    "bf16": False,  # CPU only: bfloat16 autocast for the training forward and backward pass
    # schedule
    "epochs": 12,
    "samples_per_epoch": 16000,  # None means the number of train ECGs
    "batch_size": 32,
    "lr": 2e-4,
    "weight_decay": 0.05,
    "warmup_steps": 400,
    "ema_decay": 0.999,
    "grad_clip": 1.0,  # max gradient norm; 0 or None disables clipping
    "max_steps": None,  # smoke tests: the whole run is at most this many optimizer steps
    # distillation
    "teacher_logits": None,
    "kd_weight": 1.0,
    "kd_temperature": 1.0,
    "kd_labeled_weight": 1.0,
    "teacher_min_coverage": 0.0,
    "kd_home_only": [],  # tasks distilled only on ECGs of the datasets that have positive train labels for them
    # data
    "train_profile": "train",
    "val_profile": "clean",
    "limit_val": None,
    "val_keep_positives": True,  # with limit_val: keep every val ECG that is positive for a clinical target
    "min_pos": 20,
    "min_neg": None,  # None means the same as min_pos
    "dataset_weights": None,
    "pos_boost": 0.5,
    "pos_cap": 10.0,
    "non_ecg_share": 0.0,
    "seed": 0,
    # hardware and logging
    "device": "auto",
    "num_workers": 2,
    "torch_threads": 4,
    "eval_batch_size": 64,
    "log_every": 20,
    "save_every": 0,  # also write last.pt every this many steps inside an epoch (0: epoch ends only)
}


def resolve_config(cfg: dict) -> dict:
    """Fill defaults, reject unknown keys, and check values."""
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown config keys {unknown}; known keys are {sorted(DEFAULTS)}")
    cfg = {**DEFAULTS, **cfg}
    if isinstance(cfg["stores"], (str, Path)):
        cfg["stores"] = [cfg["stores"]]
    cfg["stores"] = [str(s) for s in cfg["stores"]]
    if cfg["out_dir"] is None:
        cfg["out_dir"] = f"runs/{cfg['name']}"
    cfg["out_dir"] = str(cfg["out_dir"])
    if cfg["min_neg"] is None:
        cfg["min_neg"] = cfg["min_pos"]
    for key in ("pretrained_file", "teacher_logits"):
        if cfg[key] is not None:
            cfg[key] = str(cfg[key])
    for key in ("epochs", "batch_size", "height", "width", "log_every", "eval_batch_size"):
        if int(cfg[key]) < 1:
            raise ValueError(f"{key} must be at least 1")
    for key in ("samples_per_epoch", "max_steps", "limit_val"):
        if cfg[key] is not None and int(cfg[key]) < 1:
            raise ValueError(f"{key} must be at least 1 or null")
    for key in ("train_profile", "val_profile"):
        if cfg[key] not in PROFILES:
            raise ValueError(f"{key} must be one of {PROFILES}, got {cfg[key]!r}")
    if not 0.0 <= float(cfg["non_ecg_share"]) <= 0.5:
        raise ValueError("non_ecg_share must be between 0 and 0.5")
    if cfg["dataset_weights"] is not None and not isinstance(cfg["dataset_weights"], dict):
        raise ValueError("dataset_weights must be a mapping {dataset key: weight} or null")
    if float(cfg["kd_weight"]) < 0 or float(cfg["kd_temperature"]) <= 0:
        raise ValueError("kd_weight must be >= 0 and kd_temperature > 0")
    if float(cfg["kd_labeled_weight"]) < 0 or not 0.0 <= float(cfg["teacher_min_coverage"]) <= 1.0:
        raise ValueError("kd_labeled_weight must be >= 0 and teacher_min_coverage between 0 and 1")
    for key in ("bf16", "channels_last", "val_keep_positives", "pretrained"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false, got {cfg[key]!r}")
    home_only = cfg["kd_home_only"]
    if home_only is None:
        home_only = []
    if isinstance(home_only, str):
        home_only = [home_only]
    unknown_tasks = sorted(set(home_only) - set(TASK_KEYS))
    if unknown_tasks:
        raise ValueError(f"kd_home_only names tasks that are not in the registry: {unknown_tasks}")
    cfg["kd_home_only"] = [str(k) for k in home_only]
    return cfg


# Fewer warmup steps than this with pretrained weights get a warning in the log.
MIN_SAFE_WARMUP = 40

# --resume refuses when one of these differs from the checkpoint: the stored weights would not
# fit the model, or the batches would no longer be the ones the run was started with. Other
# changes (for example another seed to get past a page that cannot be rendered) only log a warning.
RESUME_MUST_MATCH: tuple[str, ...] = ("backbone", "height", "width", "stores", "batch_size")


@dataclass
class RunState:
    """Counters of a run; stored in last.pt so that --resume continues where the run stopped."""

    epoch: int = 0  # completed epochs
    global_step: int = 0  # completed optimizer steps
    step_in_epoch: int = 0  # completed steps of the epoch in progress (0 at an epoch boundary)
    best_score: float = -math.inf
    best_epoch: int = 0
    # running sums of the epoch in progress
    loss_sum: float = 0.0
    bce_sum: float = 0.0
    kd_sum: float = 0.0
    n_images: int = 0
    train_seconds: float = 0.0
    epoch_rates: list[float] = field(default_factory=list)  # images per second of every finished epoch
    render_retries: int = 0  # failed render attempts of the epoch in progress (ecgai.train.dataset, "Render failures")


class _Log:
    """Print a line and append it to OUT/train.log, so a background run can be followed with tail."""

    def __init__(self, path: Path, prefix: str) -> None:
        self.path, self.prefix = path, prefix

    def __call__(self, message: str) -> None:
        line = f"[{self.prefix}] {message}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


def plan_steps(cfg: dict, n_train: int) -> tuple[int, int, int]:
    """(steps per epoch, total optimizer steps of the run, warmup steps).

    An epoch is samples_per_epoch // batch_size full batches. max_steps shortens the whole run:
    the cosine schedule then ends at max_steps, so a smoke run is a complete miniature run.
    Warmup never takes more than half of the run.
    """
    samples = int(cfg["samples_per_epoch"]) if cfg["samples_per_epoch"] is not None else n_train
    steps_per_epoch = max(1, samples // int(cfg["batch_size"]))
    total = steps_per_epoch * int(cfg["epochs"])
    if cfg["max_steps"] is not None:
        total = min(total, int(cfg["max_steps"]))
    warmup = min(int(cfg["warmup_steps"]), total // 2)
    return steps_per_epoch, total, warmup


def build_model(cfg: dict, n_tasks: int, load_pretrained: bool = True) -> ECGImageModel:
    """The model described by a config; load_pretrained=False skips the ImageNet weights (resume, evaluation)."""
    return ECGImageModel(
        cfg["backbone"],
        n_tasks,
        pretrained=bool(cfg["pretrained"]) and load_pretrained,
        pretrained_file=cfg["pretrained_file"] if load_pretrained else None,
        drop_rate=float(cfg["drop_rate"]),
        drop_path_rate=float(cfg["drop_path_rate"]),
    )


def forward_logits(model: nn.Module, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Logits float32 [B, T] of one forward pass with the speed settings of a config.

    channels_last: the images are handed over in NHWC memory layout (convert the model once
                   with model.to(memory_format=torch.channels_last)).
    Mixed precision: float16 autocast on CUDA; on CPU bfloat16 autocast when cfg["bf16"] is true,
                   plain float32 otherwise. The logits are cast back to float32 here, so every
                   loss is computed in float32 whatever the forward pass used.
    """
    if cfg["channels_last"]:
        x = x.contiguous(memory_format=torch.channels_last)
    if x.device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
    elif cfg["bf16"]:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(x)
    else:
        logits = model(x)
    return logits.float()


def _load_teacher(cfg: dict, data: CombinedData, trainable: np.ndarray, log: _Log) -> tuple[np.ndarray | None, np.ndarray]:
    """(teacher logits [N, T] or None, bool [T] tasks to distill).

    Logs what is distilled: the number of tasks, the share of ECGs with a teacher prediction
    overall and per dataset, and what kd_home_only removed. A teacher file that covers less than
    teacher_min_coverage of a dataset stops the run (ecgai.train.common.load_teacher_logits).

    kd_home_only: for each task named there, the teacher values are dropped (set to NaN) on the
    ECGs of every dataset that has no positive train label for the task. Reason: on such a
    dataset the teacher may tell "this ECG is from another hospital" rather than the diagnosis
    (a task with positives from one dataset only invites exactly that), and distilling its
    output on every ECG would teach the image model the same shortcut. The hard labels are not
    touched.
    """
    no_tasks = np.zeros(len(trainable), dtype=bool)
    if cfg["teacher_logits"] is None or float(cfg["kd_weight"]) == 0.0:
        log("no teacher (teacher_logits is null or kd_weight is 0): training on the hard labels only")
        return None, no_tasks
    logits, teacher_trained = load_teacher_logits(cfg["teacher_logits"], data, min_coverage=float(cfg["teacher_min_coverage"]))
    kd_tasks = trainable & teacher_trained
    if not kd_tasks.any():
        log(f"teacher logits {cfg['teacher_logits']}: distilling 0 tasks (the teacher trained none of the trainable tasks), training on the hard labels only")
        return None, no_tasks
    coverage = teacher_coverage(logits[:, kd_tasks], data)
    log(f"teacher logits {cfg['teacher_logits']}: distilling {int(kd_tasks.sum())} tasks, {coverage['overall']:.1%} of all ECGs have teacher predictions")
    log("teacher predictions per dataset: " + ", ".join(f"{name} {c['covered']} of {c['n']} ({c['share']:.1%})" for name, c in coverage["by_dataset"].items()))
    without = [k for k, m, d in zip(data.task_keys, trainable, kd_tasks) if m and not d and k != INPUT_CHECK_TASK]
    if without:
        log(f"trainable tasks without a teacher head (hard labels only): {', '.join(without)}")
    if cfg["kd_home_only"]:
        datasets = data.index["dataset"].to_numpy().astype(str)
        home = data.train_sources(positives_only=True)
        for key in cfg["kd_home_only"]:
            column = list(data.task_keys).index(key)
            if not kd_tasks[column]:
                log(f"kd_home_only: {key} is not distilled at all, nothing to do")
                continue
            outside = ~np.isin(datasets, home[key])
            dropped = int(np.isfinite(logits[outside, column]).sum())
            logits[outside, column] = np.nan
            kept = int(np.isfinite(logits[:, column]).sum())
            log(
                f"kd_home_only: {key} is distilled only on ECGs of {', '.join(home[key])} (datasets with positive train labels): "
                f"{kept} teacher values kept, {dropped} on other datasets not used"
            )
    return logits, kd_tasks


# Non-ECG images drawn per validation to score the input check head.
MAX_VAL_NON_ECG = 256


# Heads whose validation AUROC is printed in the "epoch N done" line: the three clinical
# targets the stores can train, and the input check. The stop rule in the config header reads them.
EPOCH_LINE_TASKS: tuple[str, ...] = ("omi", "af_risk_1y", "af_risk_5y", INPUT_CHECK_TASK)


def validation_rows(data: CombinedData, cfg: dict) -> np.ndarray:
    """The fixed validation rows of a run (ascending row positions).

    limit_val null: the whole validation split. Otherwise a fixed subset of about limit_val ECGs.
    With val_keep_positives (default) the subset holds EVERY validation ECG that is positive for
    a clinical target (group "target") and is filled up to limit_val with a random sample of the
    other ECGs; without it the subset is a plain random sample. Keeping the positives matters
    because the model selection score is half made of heads with few positives (82 validation
    ECGs with OMI): a plain sample of a third of the split would keep about 28 of them. The AUROC
    of a head does not depend on the share of positives, so the enriched subset is fine for
    choosing the best epoch; its validation loss, AUPRC and calibration are NOT those of the full
    split, and final metrics always use the full splits (ecgai.train.export, ecgai.train.evaluate).
    When the positives would take more than half of limit_val (a smoke run with a tiny limit),
    the subset is a plain random sample instead.
    """
    rows = data.split_indices("val")
    limit = cfg["limit_val"]
    if limit is None or int(limit) >= len(rows) or not cfg["val_keep_positives"]:
        return limit_rows(rows, limit)
    keep = target_positive(data, rows)
    if 2 * int(keep.sum()) > int(limit):
        # A smoke run with a tiny limit_val: positives alone would fill the subset and leave no
        # negatives to compare them with. Fall back to a plain random sample.
        return limit_rows(rows, limit)
    return limit_rows(rows, limit, keep=keep)


def _validate(model: nn.Module, data: CombinedData, val_rows: np.ndarray, spec: PreprocessSpec, cfg: dict, trainable: np.ndarray) -> tuple[dict, float, float]:
    """Validation with the given (EMA) model in float32: (per-task metrics, summary score, masked BCE loss)."""
    speed = {"batch_size": int(cfg["eval_batch_size"]), "num_workers": int(cfg["num_workers"]), "channels_last": bool(cfg["channels_last"])}
    logits = predict_rows(model, data, val_rows, spec, cfg["val_profile"], **speed)
    labels = data.labels[val_rows]
    # Heads without supervision produce noise; NaN scores make evaluate_tasks report None for them.
    metrics = evaluate_tasks(labels, np.where(trainable[None, :], logits.astype(np.float64), np.nan), data.task_keys)
    masked = np.where(trainable[None, :], labels, np.nan).astype(np.float32)
    loss = float(masked_bce_with_logits(torch.from_numpy(logits), torch.from_numpy(masked)))
    check_col = list(data.task_keys).index(INPUT_CHECK_TASK)
    if trainable[check_col]:
        # The stores hold no label for the input check: the validation pages are its positives,
        # a fixed set of non-ECG images its negatives. It is a hidden head and not part of the loss
        # or the summary score reported here. The recordings behind the strips and few-lead pages
        # among the non-ECG images are spread evenly over the validation rows (all stores).
        non_ecg = predict_rows(model, data, spread_rows(val_rows, MAX_VAL_NON_ECG), spec, cfg["val_profile"], non_ecg=True, **speed)
        metrics[INPUT_CHECK_TASK] = input_check_metrics(logits[:, check_col], non_ecg[:, check_col])
    return metrics, summary_score(metrics, data.task_keys, trainable), loss


def _stored_score(ckpt: dict, task_keys: tuple[str, ...], trainable: np.ndarray) -> float:
    """Validation summary score of a checkpoint, computed from the validation metrics it stores."""
    return summary_score(ckpt["val_metrics"] or {}, task_keys, trainable)


def run(cfg: dict, resume: bool = False, overwrite: bool = False) -> dict:
    """Train according to cfg (see DEFAULTS) and return a summary dict.

    resume:    continue from OUT/last.pt when it exists (otherwise start from scratch).
    overwrite: allow a start from scratch in a folder that already holds last.pt or best.pt; the
               old checkpoints and logs are deleted first. Without it such a start is refused
               (FileExistsError), so a forgotten --resume cannot destroy a run.

    Summary keys: out_dir, epochs_completed, global_step, total_steps, best_epoch, best_score,
    images_per_s (median over the epochs), trained_tasks, render_retries.
    """
    cfg = resolve_config(cfg)
    device = resolve_device(cfg["device"])
    torch.set_num_threads(int(cfg["torch_threads"]))
    seed_everything(int(cfg["seed"]))
    out_dir = Path(cfg["out_dir"])
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    resuming = resume and last_path.exists()
    existing = [p.name for p in (last_path, best_path) if p.exists()]
    if existing and not resuming and not overwrite:
        if resume:
            raise FileExistsError(f"cannot resume: {last_path} does not exist, but {best_path} does. Move it away, or pass --overwrite to delete it and start from scratch.")
        raise FileExistsError(
            f"{out_dir} already holds a run ({', '.join(existing)}). Add --resume to continue it, choose another name or out_dir "
            "for a new run, or pass --overwrite to delete its checkpoints and logs and start from scratch."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    if not resuming:
        for name in ("log.jsonl", "train.log", "last.pt", "best.pt"):
            (out_dir / name).unlink(missing_ok=True)
    log = _Log(out_dir / "train.log", cfg["name"])
    if resume and not resuming:
        log(f"--resume given but {last_path} does not exist, starting from scratch")

    ckpt = None
    if resuming:
        ckpt = load_checkpoint(last_path)
        if ckpt["kind"] != "image":
            raise ValueError(f"{last_path} is not an image checkpoint")
        for key in RESUME_MUST_MATCH:
            if key in ckpt["config"] and ckpt["config"][key] != json_safe(cfg[key]):
                raise ValueError(
                    f"cannot resume {last_path}: {key} is {cfg[key]!r} now, but the run was started with {ckpt['config'][key]!r}. "
                    "Use the settings of the first start, or start a new run in another out_dir."
                )

    # ---- data
    data = load_data(cfg["stores"])
    task_keys = data.task_keys
    spec = PreprocessSpec(height=int(cfg["height"]), width=int(cfg["width"]))
    trainable = np.array(data.trainable_mask(int(cfg["min_pos"]), int(cfg["min_neg"])), dtype=bool)
    if not trainable.any():
        raise ValueError("no task has enough labels to train; check the stores and min_pos")
    # The input check head has no labels in the stores: it is trained when non-ECG images are mixed in.
    non_ecg_share = float(cfg["non_ecg_share"])
    check_col = list(task_keys).index(INPUT_CHECK_TASK)
    trainable[check_col] = non_ecg_share > 0
    train_rows = data.split_indices("train")
    all_val_rows = data.split_indices("val")
    val_rows = validation_rows(data, cfg)
    datasets = data.index["dataset"].to_numpy()
    weights = sampling_weights(
        data.labels[train_rows], datasets[train_rows], task_keys, trainable,
        dataset_weights=cfg["dataset_weights"], pos_boost=float(cfg["pos_boost"]), pos_cap=float(cfg["pos_cap"]),
    )

    batch_size = int(cfg["batch_size"])
    steps_per_epoch, total_steps, warmup_steps = plan_steps(cfg, len(train_rows))

    log(f"{len(data)} ECGs from {len(data.stores)} store(s): train {len(train_rows)}, val {len(val_rows)} of {len(all_val_rows)} used for validation")
    if len(val_rows) < len(all_val_rows):
        n_kept = int(target_positive(data, val_rows).sum())
        n_all = int(target_positive(data, all_val_rows).sum())
        per_dataset = ", ".join(f"{d} {int((datasets[val_rows] == d).sum())}" for d in sorted(set(datasets[all_val_rows])))
        log(
            f"validation subset (limit_val {cfg['limit_val']}, val_keep_positives {cfg['val_keep_positives']}): {n_kept} of the {n_all} validation ECGs "
            f"that are positive for a clinical target are in it; per dataset: {per_dataset}. Its AUROC is used to choose the best epoch only."
            + (" The positives do not fit into half of limit_val, so this is a plain random sample." if cfg["val_keep_positives"] and n_kept < n_all else "")
        )
    teacher, kd_tasks = _load_teacher(cfg, data, trainable, log)
    use_kd = teacher is not None

    # ---- model, optimizer
    model = build_model(cfg, len(task_keys), load_pretrained=not resuming)
    if not resuming:
        prior = sampled_prevalence(data.labels[train_rows], weights)
        prior[check_col] = 1.0 - non_ecg_share
        model.init_head_bias(torch.from_numpy(np.where(trainable, prior, np.nan)))
    model.to(device)
    if cfg["channels_last"]:
        model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=float(cfg["ema_decay"]))
    optimizer = torch.optim.AdamW(weight_decay_groups(model, float(cfg["weight_decay"])), lr=float(cfg["lr"]))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        torch.backends.cudnn.benchmark = True
    trainable_t = torch.tensor(trainable, device=device)
    kd_tasks_t = torch.tensor(kd_tasks, device=device)
    if use_amp:
        precision = "float16 autocast (CUDA)" + (", bf16 is a CPU setting and is ignored" if cfg["bf16"] else "")
    else:
        precision = "bfloat16 autocast for training steps, float32 loss and validation" if cfg["bf16"] else "float32"

    log(
        f"model {cfg['backbone']}: {count_parameters(model) / 1e6:.2f} M parameters, input {spec.height} x {spec.width}, device {device}, "
        f"{cfg['torch_threads']} torch threads, {cfg['num_workers']} render workers, {precision}, memory layout {'channels_last' if cfg['channels_last'] else 'default (NCHW)'}"
    )
    log(f"schedule: {steps_per_epoch} steps per epoch x batch {batch_size}, {total_steps} steps in total, {warmup_steps} warmup steps, peak lr {float(cfg['lr']):.2e}")
    if warmup_steps < MIN_SAFE_WARMUP and (cfg["pretrained"] or cfg["pretrained_file"]):
        log(
            f"warning: only {warmup_steps} warmup steps. The first AdamW steps at a learning rate near the peak can destroy pretrained "
            f"features (scripts/overfit_check.py shows it at 3e-4 without warmup). Use at least {MIN_SAFE_WARMUP} warmup steps for a real run."
        )
    log(f"trainable tasks ({int(trainable.sum())}): {', '.join(k for k, m in zip(task_keys, trainable) if m)}")
    shares = {str(d): float(weights[datasets[train_rows] == d].sum()) for d in sorted(set(datasets[train_rows]))}
    log("share of draws per dataset: " + ", ".join(f"{d} {s:.1%}" for d, s in shares.items()))
    if non_ecg_share > 0:
        log(f"input check: {non_ecg_share:.0%} of the training images are non-ECG images (head {INPUT_CHECK_TASK})")
    else:
        log(f"input check: off (non_ecg_share 0), the head {INPUT_CHECK_TASK} is not trained")

    # ---- resume
    state = RunState()
    val_metrics: dict | None = None
    if ckpt is not None:
        if tuple(ckpt["task_keys"]) != tuple(task_keys):
            raise ValueError(f"{last_path} does not belong to this model and task registry")
        if ckpt["trained_mask"] != [bool(v) for v in trainable]:
            raise ValueError(f"{last_path} was trained with a different set of trainable tasks; start a new run")
        changed = sorted(k for k in cfg if k in ckpt["config"] and ckpt["config"][k] != json_safe(cfg[k]) and k != "out_dir")
        if changed:
            log(f"warning: config differs from the checkpoint in {changed}; schedule or data may no longer match the first part of the run")
        extra = ckpt["extra"]
        model.load_state_dict(ckpt["model_state"])
        ema.load_state_dict(ckpt["ema_state"], num_updates=extra["ema_updates"])
        optimizer.load_state_dict(extra["optimizer_state"])
        if use_amp and extra.get("scaler_state"):
            scaler.load_state_dict(extra["scaler_state"])
        state = RunState(**extra["run_state"])
        val_metrics = ckpt["val_metrics"]
        log(f"resumed from {last_path}: {state.epoch} epochs and {state.global_step} steps done ({state.step_in_epoch} steps into the next epoch)")
        # The score to beat always comes from best.pt itself, computed with the current summary
        # rule: last.pt can be newer or older than best.pt after a kill, and the rule may have changed.
        state.best_score, state.best_epoch = -math.inf, 0
        if best_path.exists():
            best = load_checkpoint(best_path)
            if best["kind"] != "image" or tuple(best["task_keys"]) != tuple(task_keys):
                raise ValueError(f"{best_path} does not belong to this model and task registry; move it away before resuming")
            state.best_score, state.best_epoch = _stored_score(best, task_keys, trainable), int(best["epoch"])
            log(f"best so far: epoch {state.best_epoch} with val summary {state.best_score:.4f} (computed again from the validation metrics stored in best.pt)")
            del best
        else:
            log(f"{best_path} does not exist: the next validated epoch becomes the best")
        log_record = extra.get("log_record")
        if log_record and int(log_record.get("epoch", -1)) == state.epoch and state.epoch not in logged_epochs(out_dir / "log.jsonl"):
            append_jsonl(out_dir / "log.jsonl", log_record)
            log(f"log.jsonl had no line for epoch {state.epoch}; wrote it from last.pt")
        del ckpt

    last_record: dict | None = None

    def save_last() -> None:
        save_checkpoint(
            last_path, kind="image", model_state=model.state_dict(), ema_state=ema.state_dict(), config=cfg,
            task_keys=task_keys, trained_mask=trainable, epoch=state.epoch, val_metrics=val_metrics,
            extra={
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if use_amp else None,
                "ema_updates": ema.num_updates,
                "run_state": asdict(state),
                "preprocess": spec.to_dict(),
                "log_record": last_record,
            },
        )

    grad_clip = float(cfg["grad_clip"] or 0.0)
    log_every, save_every = int(cfg["log_every"]), int(cfg["save_every"] or 0)
    kd_weight, kd_temperature, kd_labeled_weight = float(cfg["kd_weight"]), float(cfg["kd_temperature"]), float(cfg["kd_labeled_weight"])
    total_retries = 0

    # step_in_epoch > 0 with every step done: the run was stopped during the last validation.
    while state.global_step < total_steps or state.step_in_epoch > 0:
        epoch = state.epoch + 1
        steps_this_epoch = min(steps_per_epoch, state.step_in_epoch + total_steps - state.global_step)
        mark = time.perf_counter()
        window_images, window_start = 0, mark
        if state.step_in_epoch < steps_this_epoch:
            epoch_rows = draw_epoch_rows(train_rows, weights, steps_per_epoch * batch_size, int(cfg["seed"]), epoch)
            non_ecg = draw_non_ecg(len(epoch_rows), non_ecg_share, int(cfg["seed"]), epoch) if non_ecg_share > 0 else None
            dataset = ECGImageDataset(
                data, epoch_rows, spec, profile=cfg["train_profile"], seed=int(cfg["seed"]), epoch=epoch, teacher_logits=teacher, non_ecg=non_ecg,
            )
            # Slicing the epoch's item list (instead of drawing a new one) keeps a resumed epoch
            # on exactly the batches the interrupted run would have seen next.
            todo = Subset(dataset, range(state.step_in_epoch * batch_size, steps_this_epoch * batch_size))
            loader = make_loader(todo, batch_size, int(cfg["num_workers"]), drop_last=True, pin_memory=use_amp)
        else:
            loader = ()  # every step of this epoch was done before the stop; only its validation is missing
        model.train()
        for x, y, t, _, retries in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            # Tasks below the label threshold get no supervision at all, so trained_mask is exact.
            y = torch.where(trainable_t, y, torch.full_like(y, float("nan")))
            lr = cosine_warmup_lr(state.global_step, total_steps, float(cfg["lr"]), warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            # Dropout and stochastic depth masks depend only on the step number (exact resume).
            torch.manual_seed(int(cfg["seed"]) * 1_000_003 + state.global_step)
            logits = forward_logits(model, x, cfg)  # float32, whatever precision the forward pass used
            bce = masked_bce_with_logits(logits, y)
            if use_kd:
                kd = kd_bce_with_logits(logits, t.to(device, non_blocking=True), kd_tasks_t, kd_temperature, labels=y, labeled_weight=kd_labeled_weight)
            else:
                kd = logits.new_zeros(())
            loss = bce + kd_weight * kd
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {state.global_step} (lr {lr:.2e}); lower lr or check the data. last.pt holds the last saved state.")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            n = int(x.shape[0])
            now = time.perf_counter()
            state.global_step += 1
            state.step_in_epoch += 1
            state.loss_sum += loss.item() * n
            state.bce_sum += bce.item() * n
            state.kd_sum += kd.item() * n
            state.n_images += n
            state.train_seconds += now - mark
            mark = now
            window_images += n
            failed = int(retries.sum())
            if failed:
                state.render_retries += failed
                log(f"warning: {failed} render attempt(s) failed in this batch and were repeated with another draw ({state.render_retries} in this epoch so far)")
            if state.step_in_epoch % log_every == 0 or state.step_in_epoch == steps_this_epoch:
                rate = window_images / max(now - window_start, 1e-9)
                remaining = (total_steps - state.global_step) * batch_size / max(rate, 1e-9)
                log(
                    f"epoch {epoch} step {state.step_in_epoch}/{steps_this_epoch} (total {state.global_step}/{total_steps}) "
                    f"loss {state.loss_sum / state.n_images:.4f} last {loss.item():.4f}"
                    + (f" bce {bce.item():.4f} kd {kd.item():.4f}" if use_kd else "")
                    + f" lr {lr:.2e} {rate:.1f} img/s, about {remaining / 60:.0f} min of training left"
                )
                window_images, window_start = 0, now
            if save_every and state.step_in_epoch % save_every == 0 and state.step_in_epoch < steps_this_epoch:
                save_last()
                mark = time.perf_counter()  # checkpoint time is not training time

        # ---- end of epoch: checkpoint, validate with the EMA weights, checkpoint, log
        # Saved first, so a stop during the validation costs only the validation.
        save_last()
        eval_start = time.perf_counter()
        val_metrics, score, val_loss = _validate(ema.module, data, val_rows, spec, cfg, trainable)
        eval_seconds = time.perf_counter() - eval_start
        # best_epoch == epoch: best.pt of this very epoch was written before a stop, and the
        # epoch's validation is being repeated after --resume. It is still the best.
        is_best = score > state.best_score or state.best_epoch == epoch
        rate = state.n_images / max(state.train_seconds, 1e-9)
        last_record = json_safe({
            "epoch": epoch,
            "step": state.global_step,
            "lr": cosine_warmup_lr(max(state.global_step - 1, 0), total_steps, float(cfg["lr"]), warmup_steps),
            "train_loss": state.loss_sum / max(1, state.n_images),
            "train_bce": state.bce_sum / max(1, state.n_images),
            "train_kd": state.kd_sum / max(1, state.n_images) if use_kd else None,
            "val_loss": val_loss,
            "val_summary": score,
            "is_best": is_best,
            "val_auroc": {k: val_metrics[k]["auroc"] for k, m in zip(task_keys, trainable) if m},
            "images_per_s": rate,
            "train_images": state.n_images,
            "train_seconds": state.train_seconds,
            "eval_seconds": eval_seconds,
            "n_val": int(len(val_rows)),
            "render_retries": state.render_retries,
        })
        record = last_record
        total_retries += state.render_retries
        state.epoch = epoch
        state.epoch_rates.append(rate)
        if is_best:
            state.best_score, state.best_epoch = score, epoch
        state.step_in_epoch, state.loss_sum, state.bce_sum, state.kd_sum, state.n_images, state.train_seconds = 0, 0.0, 0.0, 0.0, 0, 0.0
        state.render_retries = 0
        # best.pt before last.pt: after a stop between the two writes, --resume repeats this
        # validation and finds the same best.pt. The other order could lose the best checkpoint.
        if is_best:
            save_checkpoint(
                best_path, kind="image", model_state=model.state_dict(), ema_state=ema.state_dict(), config=cfg,
                task_keys=task_keys, trained_mask=trainable, epoch=epoch, val_metrics=val_metrics,
                extra={"val_summary": score, "global_step": state.global_step, "preprocess": spec.to_dict()},
            )
        save_last()  # carries the log line, so a stop before the next statement does not lose it
        append_jsonl(out_dir / "log.jsonl", record)
        heads = " ".join(
            f"{k} {val_metrics[k]['auroc']:.3f}" if val_metrics.get(k, {}).get("auroc") is not None else f"{k} n/a"
            for k in EPOCH_LINE_TASKS if k in task_keys and trainable[list(task_keys).index(k)]
        )
        log(
            f"epoch {epoch} done: train_loss {record['train_loss']:.4f} val_loss {val_loss:.4f} val_summary {score:.4f}{' *' if is_best else ''} "
            + (f"val AUROC {heads} " if heads else "")
            + f"| {rate:.1f} img/s ({record['train_seconds'] / 60:.1f} min train, {eval_seconds / 60:.1f} min validation of {len(val_rows)} ECGs)"
            + (f", {record['render_retries']} render retries" if record["render_retries"] else "")
        )

    summary = {
        "out_dir": str(out_dir),
        "epochs_completed": state.epoch,
        "global_step": state.global_step,
        "total_steps": total_steps,
        "best_epoch": state.best_epoch,
        "best_score": state.best_score if state.best_epoch else None,
        "images_per_s": float(np.median(state.epoch_rates)) if state.epoch_rates else None,
        "trained_tasks": [k for k, m in zip(task_keys, trainable) if m],
        "render_retries": total_retries,
    }
    log(
        f"finished: {state.epoch} epochs, {state.global_step} steps, best val summary "
        f"{summary['best_score'] if summary['best_score'] is not None else float('nan'):.4f} at epoch {state.best_epoch}; checkpoints in {out_dir}"
    )
    return json_safe(summary)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="YAML config, for example configs/image_baseline_cpu.yaml")
    ap.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="config overrides, values parsed as YAML")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    ap.add_argument("--overwrite", action="store_true", help="start from scratch although OUT holds a run: its checkpoints and logs are deleted")
    args = ap.parse_args(argv)
    run(load_config(args.config, args.overrides), resume=args.resume, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
