"""Train the image model on ECG pages rendered on the fly.

Usage:
    .venv/bin/python -m ecgai.train.train_image --config configs/image_baseline_cpu.yaml
    .venv/bin/python -m ecgai.train.train_image --config configs/image_baseline_cpu.yaml --set epochs=2 out_dir=runs/try
    .venv/bin/python -m ecgai.train.train_image --config configs/image_baseline_cpu.yaml --resume

Outputs in OUT (config out_dir, default runs/<name>):
    train.log    everything printed, including a progress line every log_every steps (tail -f it)
    log.jsonl    one JSON line per epoch: losses, images per second, validation AUROC per task
    last.pt      newest checkpoint with everything --resume needs; written after every epoch and,
                 with save_every > 0, also every save_every steps inside an epoch
    best.pt      checkpoint of the epoch with the best validation summary score

What one step does: draw a batch with the weighted sampler, render every ECG as a page image
(ecgai.render, profile train_profile), preprocess it (ecgai.preprocess), and minimize the masked
multi-task BCE over the registry tasks, plus kd_weight * distillation loss when teacher logits
are configured. Validation, model selection, and best.pt use the EMA weights on fixed
val_profile images of the val split.

Resuming is exact: images are a function of (seed, epoch, ECG), the epoch's draws of
(seed, epoch), the learning rate and the dropout masks of the step number, and last.pt holds
the weights, EMA, optimizer, and counters. A run that is killed and resumed therefore ends with
the same weights as an uninterrupted one (same machine, same thread count).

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
    save_checkpoint,
    seed_everything,
    weight_decay_groups,
)
from ecgai.train.dataset import (
    ECGImageDataset,
    draw_epoch_rows,
    limit_rows,
    make_loader,
    sampled_prevalence,
    sampling_weights,
)
from ecgai.train.evaluate import predict_rows, resolve_device
from ecgai.train.losses import kd_bce_with_logits, masked_bce_with_logits
from ecgai.train.metrics import evaluate_tasks, summary_score

# Every accepted config key with its default. Unknown keys are rejected so a typo in --set
# cannot silently do nothing. configs/image_baseline_cpu.yaml documents each key.
DEFAULTS: dict = {
    "name": "image_model",
    "out_dir": None,  # None means runs/<name>
    "stores": ["data/processed/ptbxl"],
    # model
    "backbone": "convnext_atto",
    "pretrained": False,  # True: timm downloads ImageNet weights (needs internet)
    "pretrained_file": None,  # local weights from scripts/fetch_pretrained.py; implies pretrained
    "height": 320,
    "width": 448,
    "drop_rate": 0.1,
    "drop_path_rate": 0.0,
    # schedule
    "epochs": 12,
    "samples_per_epoch": 16000,  # None means the number of train ECGs
    "batch_size": 32,
    "lr": 3e-4,
    "weight_decay": 0.05,
    "warmup_steps": 300,
    "ema_decay": 0.999,
    "grad_clip": 1.0,  # max gradient norm; 0 or None disables clipping
    "max_steps": None,  # smoke tests: the whole run is at most this many optimizer steps
    # distillation
    "teacher_logits": None,
    "kd_weight": 1.0,
    "kd_temperature": 1.0,
    # data
    "train_profile": "train",
    "val_profile": "clean",
    "limit_val": None,
    "min_pos": 20,
    "min_neg": None,  # None means the same as min_pos
    "dataset_weights": None,
    "pos_boost": 0.5,
    "pos_cap": 10.0,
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
    if cfg["dataset_weights"] is not None and not isinstance(cfg["dataset_weights"], dict):
        raise ValueError("dataset_weights must be a mapping {dataset key: weight} or null")
    if float(cfg["kd_weight"]) < 0 or float(cfg["kd_temperature"]) <= 0:
        raise ValueError("kd_weight must be >= 0 and kd_temperature > 0")
    return cfg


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


def _load_teacher(cfg: dict, data: CombinedData, trainable: np.ndarray, log: _Log) -> tuple[np.ndarray | None, np.ndarray]:
    """(teacher logits [N, T] or None, bool [T] tasks to distill)."""
    no_tasks = np.zeros(len(trainable), dtype=bool)
    if cfg["teacher_logits"] is None or float(cfg["kd_weight"]) == 0.0:
        return None, no_tasks
    logits, teacher_trained = load_teacher_logits(cfg["teacher_logits"], data)
    kd_tasks = trainable & teacher_trained
    covered = float(np.isfinite(logits[:, kd_tasks]).any(axis=1).mean()) if kd_tasks.any() else 0.0
    log(f"teacher logits {cfg['teacher_logits']}: distilling {int(kd_tasks.sum())} tasks, {covered:.1%} of all ECGs have teacher predictions")
    if not kd_tasks.any():
        return None, no_tasks
    return logits, kd_tasks


def _validate(model: nn.Module, data: CombinedData, val_rows: np.ndarray, spec: PreprocessSpec, cfg: dict, trainable: np.ndarray) -> tuple[dict, float, float]:
    """Validation with the given (EMA) model: (per-task metrics, summary score, masked BCE loss)."""
    logits = predict_rows(model, data, val_rows, spec, cfg["val_profile"], batch_size=int(cfg["eval_batch_size"]), num_workers=int(cfg["num_workers"]))
    labels = data.labels[val_rows]
    # Heads without supervision produce noise; NaN scores make evaluate_tasks report None for them.
    metrics = evaluate_tasks(labels, np.where(trainable[None, :], logits.astype(np.float64), np.nan), data.task_keys)
    masked = np.where(trainable[None, :], labels, np.nan).astype(np.float32)
    loss = float(masked_bce_with_logits(torch.from_numpy(logits), torch.from_numpy(masked)))
    return metrics, summary_score(metrics, data.task_keys, trainable), loss


def run(cfg: dict, resume: bool = False) -> dict:
    """Train according to cfg (see DEFAULTS) and return a summary dict.

    Summary keys: out_dir, epochs_completed, global_step, total_steps, best_epoch, best_score,
    images_per_s (median over the epochs), trained_tasks.
    """
    cfg = resolve_config(cfg)
    device = resolve_device(cfg["device"])
    torch.set_num_threads(int(cfg["torch_threads"]))
    seed_everything(int(cfg["seed"]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    resuming = resume and last_path.exists()
    if not resuming:
        for name in ("log.jsonl", "train.log"):
            (out_dir / name).unlink(missing_ok=True)
    log = _Log(out_dir / "train.log", cfg["name"])
    if resume and not resuming:
        log(f"--resume given but {last_path} does not exist, starting from scratch")

    # ---- data
    data = load_data(cfg["stores"])
    task_keys = data.task_keys
    spec = PreprocessSpec(height=int(cfg["height"]), width=int(cfg["width"]))
    trainable = data.trainable_mask(int(cfg["min_pos"]), int(cfg["min_neg"]))
    if not trainable.any():
        raise ValueError("no task has enough labels to train; check the stores and min_pos")
    train_rows = data.split_indices("train")
    val_rows = limit_rows(data.split_indices("val"), cfg["limit_val"])
    datasets = data.index["dataset"].to_numpy()
    weights = sampling_weights(
        data.labels[train_rows], datasets[train_rows], task_keys, trainable,
        dataset_weights=cfg["dataset_weights"], pos_boost=float(cfg["pos_boost"]), pos_cap=float(cfg["pos_cap"]),
    )
    teacher, kd_tasks = _load_teacher(cfg, data, trainable, log)
    use_kd = teacher is not None

    batch_size = int(cfg["batch_size"])
    steps_per_epoch, total_steps, warmup_steps = plan_steps(cfg, len(train_rows))

    # ---- model, optimizer
    model = build_model(cfg, len(task_keys), load_pretrained=not resuming)
    if not resuming:
        prior = sampled_prevalence(data.labels[train_rows], weights)
        model.init_head_bias(torch.from_numpy(np.where(trainable, prior, np.nan)))
    model.to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=float(cfg["ema_decay"]))
    optimizer = torch.optim.AdamW(weight_decay_groups(model, float(cfg["weight_decay"])), lr=float(cfg["lr"]))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        torch.backends.cudnn.benchmark = True
    trainable_t = torch.tensor(trainable, device=device)
    kd_tasks_t = torch.tensor(kd_tasks, device=device)

    log(f"{len(data)} ECGs from {len(data.stores)} store(s): train {len(train_rows)}, val {len(val_rows)} used for validation")
    log(
        f"model {cfg['backbone']}: {count_parameters(model) / 1e6:.2f} M parameters, input {spec.height} x {spec.width}, device {device}, "
        f"{cfg['torch_threads']} torch threads, {cfg['num_workers']} render workers"
    )
    log(f"schedule: {steps_per_epoch} steps per epoch x batch {batch_size}, {total_steps} steps in total, {warmup_steps} warmup steps")
    log(f"trainable tasks ({int(trainable.sum())}): {', '.join(k for k, m in zip(task_keys, trainable) if m)}")
    shares = {str(d): float(weights[datasets[train_rows] == d].sum()) for d in sorted(set(datasets[train_rows]))}
    log("share of draws per dataset: " + ", ".join(f"{d} {s:.1%}" for d, s in shares.items()))

    # ---- resume
    state = RunState()
    val_metrics: dict | None = None
    if resuming:
        ckpt = load_checkpoint(last_path)
        if ckpt["kind"] != "image" or tuple(ckpt["task_keys"]) != tuple(task_keys):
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
            },
        )

    grad_clip = float(cfg["grad_clip"] or 0.0)
    log_every, save_every = int(cfg["log_every"]), int(cfg["save_every"] or 0)
    kd_weight, kd_temperature = float(cfg["kd_weight"]), float(cfg["kd_temperature"])

    while state.global_step < total_steps:
        epoch = state.epoch + 1
        steps_this_epoch = min(steps_per_epoch, state.step_in_epoch + total_steps - state.global_step)
        epoch_rows = draw_epoch_rows(train_rows, weights, steps_per_epoch * batch_size, int(cfg["seed"]), epoch)
        dataset = ECGImageDataset(data, epoch_rows, spec, profile=cfg["train_profile"], seed=int(cfg["seed"]), epoch=epoch, teacher_logits=teacher)
        # Slicing the epoch's item list (instead of drawing a new one) keeps a resumed epoch
        # on exactly the batches the interrupted run would have seen next.
        todo = Subset(dataset, range(state.step_in_epoch * batch_size, steps_this_epoch * batch_size))
        loader = make_loader(todo, batch_size, int(cfg["num_workers"]), drop_last=True, pin_memory=use_amp)
        model.train()
        mark = time.perf_counter()
        window_images, window_start, lr = 0, mark, 0.0
        for x, y, t, _ in loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            # Tasks below the label threshold get no supervision at all, so trained_mask is exact.
            y = torch.where(trainable_t, y, torch.full_like(y, float("nan")))
            lr = cosine_warmup_lr(state.global_step, total_steps, float(cfg["lr"]), warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            # Dropout and stochastic depth masks depend only on the step number (exact resume).
            torch.manual_seed(int(cfg["seed"]) * 1_000_003 + state.global_step)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            bce = masked_bce_with_logits(logits, y)
            kd = kd_bce_with_logits(logits, t.to(device, non_blocking=True), kd_tasks_t, kd_temperature) if use_kd else logits.new_zeros(())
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

        # ---- end of epoch: validate with the EMA weights, checkpoint, log
        eval_start = time.perf_counter()
        val_metrics, score, val_loss = _validate(ema.module, data, val_rows, spec, cfg, trainable)
        eval_seconds = time.perf_counter() - eval_start
        is_best = score > state.best_score
        rate = state.n_images / max(state.train_seconds, 1e-9)
        record = {
            "epoch": epoch,
            "step": state.global_step,
            "lr": lr,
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
        }
        state.epoch = epoch
        state.epoch_rates.append(rate)
        if is_best:
            state.best_score, state.best_epoch = score, epoch
        state.step_in_epoch, state.loss_sum, state.bce_sum, state.kd_sum, state.n_images, state.train_seconds = 0, 0.0, 0.0, 0.0, 0, 0.0
        save_last()
        if is_best:
            save_checkpoint(
                best_path, kind="image", model_state=model.state_dict(), ema_state=ema.state_dict(), config=cfg,
                task_keys=task_keys, trained_mask=trainable, epoch=epoch, val_metrics=val_metrics,
                extra={"val_summary": score, "global_step": state.global_step, "preprocess": spec.to_dict()},
            )
        append_jsonl(out_dir / "log.jsonl", record)
        log(
            f"epoch {epoch} done: train_loss {record['train_loss']:.4f} val_loss {val_loss:.4f} val_summary {score:.4f}{' *' if is_best else ''} "
            f"{rate:.1f} img/s ({record['train_seconds'] / 60:.1f} min train, {eval_seconds / 60:.1f} min validation of {len(val_rows)} ECGs)"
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
    args = ap.parse_args(argv)
    run(load_config(args.config, args.overrides), resume=args.resume)


if __name__ == "__main__":
    main()
