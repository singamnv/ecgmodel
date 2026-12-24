"""Train the 1D signal model (the distillation teacher and waveform reference).

Usage:
    .venv/bin/python -m ecgai.train.train_signal --config configs/signal_teacher.yaml
    .venv/bin/python -m ecgai.train.train_signal --config configs/signal_teacher.yaml --set epochs=3 torch_threads=2
    .venv/bin/python -m ecgai.train.train_signal --config configs/signal_teacher.yaml --resume

Outputs in OUT (config out_dir, default runs/<name>):
    log.jsonl            one JSON line per epoch (losses, validation AUROC per task, throughput)
    last.pt              checkpoint after the most recent epoch (also holds what --resume needs)
    best.pt              checkpoint of the epoch with the best validation summary score
    metrics.json         best.pt evaluated on val and test (bootstrap CIs on test), Platt
                         calibration and operating thresholds fitted on val
    teacher_logits.npz   ecg_uid (str [N]) and logits (float32 [N, T]) for EVERY row of every
                         store, from the EMA weights of best.pt, plus task_keys (str [T]) and
                         trained_mask (bool [T]). Columns of tasks the teacher did not train
                         are NaN. Read it with common.load_teacher_logits.

Validation, model selection, and all final outputs use the EMA weights. Logits of the TRAIN rows
in teacher_logits.npz are in-sample predictions (the teacher was fitted on those labels); val and
test rows are out of sample.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ecgai.core import FS
from ecgai.models.signal_model import ECGSignalModel, count_parameters
from ecgai.train.calibration import apply_platt, fit_platt
from ecgai.train.common import (
    CombinedData,
    ModelEMA,
    append_jsonl,
    cosine_warmup_lr,
    json_safe,
    load_checkpoint,
    load_config,
    load_data,
    save_checkpoint,
    save_teacher_logits,
    seed_everything,
    weight_decay_groups,
)
from ecgai.train.losses import masked_bce_with_logits
from ecgai.train.metrics import evaluate_tasks, operating_thresholds, summary_score

# Every accepted config key with its default. Unknown keys are rejected so a typo in --set
# cannot silently do nothing.
DEFAULTS: dict = {
    "name": "signal_teacher",
    "stores": ["data/processed/ptbxl"],
    "epochs": 30,
    "batch_size": 64,
    "lr": 2e-3,  # peak learning rate of AdamW
    "weight_decay": 0.05,
    "width": 32,
    "depth": 2,
    "drop": 0.2,
    "ema_decay": 0.999,
    "num_workers": 0,  # DataLoader workers; 0 reads in the main process (reading is not the bottleneck)
    "torch_threads": 4,
    "min_pos": 20,  # labeled TRAIN positives a task needs to be trained
    "min_neg": None,  # labeled TRAIN negatives; None means the same as min_pos
    "seed": 0,
    "out_dir": None,  # None means runs/<name>
    "warmup_fraction": 0.05,  # share of all optimizer steps spent on linear warmup
    "grad_clip": 1.0,  # max gradient norm
    "augment": True,
    # bfloat16 autocast for the training forward and backward pass. About 2x faster on CPUs with
    # AVX512-BF16 or AMX (Intel Sapphire Rapids and later), slower on CPUs without them. Weights,
    # optimizer, validation, and the final outputs stay in float32.
    "bf16": False,
    "eval_batch_size": 256,
    "n_boot": 200,  # bootstrap resamples for the test AUROC intervals
}


@dataclass(frozen=True)
class SignalAugment:
    """Light waveform augmentation. Amplitudes in mV, times in seconds.

    The gain range is deliberately small: several labels (low voltage, LVH) are defined by
    absolute amplitude, so strong rescaling would change the truth.
    """

    gain_range: float = 0.10  # whole-ECG gain drawn uniformly from 1 +/- gain_range
    lead_gain_std: float = 0.03  # extra per-lead gain, normal around 1
    max_shift_s: float = 0.4  # time shift, uniform in +/- max_shift_s, edges replicated
    wander_prob: float = 0.5  # share of ECGs that get baseline wander
    wander_max_mv: float = 0.15  # peak wander amplitude per lead, uniform in [0, max]
    wander_freq_hz: tuple[float, float] = (0.05, 0.5)
    lead_drop_prob: float = 0.10  # share of ECGs that lose leads
    lead_drop_max: int = 2  # leads zeroed in such an ECG: 1..lead_drop_max


def augment_batch(x: torch.Tensor, generator: torch.Generator, aug: SignalAugment = SignalAugment()) -> torch.Tensor:
    """Augment a batch of ECGs. x float32 [B, 12, L] in mV -> same shape, new tensor."""
    b, c, n = x.shape

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=generator)

    # Leads that are entirely zero are missing leads and must stay zero.
    present = x.abs().amax(dim=2, keepdim=True) > 0

    max_shift = int(round(aug.max_shift_s * FS))
    if max_shift > 0:
        shift = torch.randint(-max_shift, max_shift + 1, (b, 1), generator=generator)
        source = (torch.arange(n).unsqueeze(0) - shift).clamp_(0, n - 1)  # [B, L], edge replication
        x = x.gather(2, source.unsqueeze(1).expand(b, c, n))

    gain = 1.0 + (rand(b, 1, 1) * 2.0 - 1.0) * aug.gain_range
    lead_gain = 1.0 + torch.randn((b, c, 1), generator=generator) * aug.lead_gain_std
    x = x * gain * lead_gain

    if aug.wander_prob > 0 and aug.wander_max_mv > 0:
        f_lo, f_hi = aug.wander_freq_hz
        freq = f_lo + rand(b, 1, 1) * (f_hi - f_lo)
        phase = rand(b, c, 1) * (2.0 * math.pi)
        amplitude = rand(b, c, 1) * aug.wander_max_mv * (rand(b, 1, 1) < aug.wander_prob) * present
        t = torch.arange(n, dtype=x.dtype).view(1, 1, n) / FS
        x = x + amplitude * torch.sin(2.0 * math.pi * freq * t + phase)

    if aug.lead_drop_prob > 0 and aug.lead_drop_max > 0:
        n_drop = torch.randint(1, aug.lead_drop_max + 1, (b, 1), generator=generator)
        n_drop = n_drop * (rand(b, 1) < aug.lead_drop_prob)
        rank = rand(b, c).argsort(dim=1).argsort(dim=1)  # a random permutation of 0..c-1 per ECG
        x = x.masked_fill((rank < n_drop).unsqueeze(2), 0.0)
    return x


class SignalDataset(Dataset):
    """ECGs of the given row positions of a CombinedData.

    Item: (signal float32 [12, N_SAMPLES] in mV, row position int64).
    """

    def __init__(self, data: CombinedData, rows: np.ndarray) -> None:
        self.data = data
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, j: int) -> tuple[torch.Tensor, int]:
        row = int(self.rows[j])
        return torch.from_numpy(self.data.signal_mv(row)), row


@torch.inference_mode()
def predict_logits(model: nn.Module, data: CombinedData, rows: np.ndarray, batch_size: int = 256, num_workers: int = 0) -> np.ndarray:
    """Logits of a model in eval mode for the given row positions: float32 [len(rows), T]."""
    model.eval()
    loader = DataLoader(SignalDataset(data, rows), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = [model(x).float().cpu().numpy() for x, _ in loader]
    if not out:
        return np.zeros((0, model.n_tasks), dtype=np.float32)
    return np.concatenate(out, axis=0)


def resolve_config(cfg: dict) -> dict:
    """Fill defaults, reject unknown keys, and normalize derived values."""
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown config keys {unknown}; known keys are {sorted(DEFAULTS)}")
    cfg = {**DEFAULTS, **cfg}
    if isinstance(cfg["stores"], (str, Path)):
        cfg["stores"] = [cfg["stores"]]
    cfg["stores"] = [str(s) for s in cfg["stores"]]
    if cfg["min_neg"] is None:
        cfg["min_neg"] = cfg["min_pos"]
    if cfg["out_dir"] is None:
        cfg["out_dir"] = f"runs/{cfg['name']}"
    cfg["out_dir"] = str(cfg["out_dir"])
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be at least 1")
    return cfg


def _build_model(cfg: dict, n_tasks: int) -> ECGSignalModel:
    return ECGSignalModel(n_tasks, width=cfg["width"], depth=cfg["depth"], drop=cfg["drop"])


def _val_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(masked_bce_with_logits(torch.from_numpy(logits), torch.from_numpy(labels)))


def train_one_epoch(
    model: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    data: CombinedData,
    train_rows: np.ndarray,
    train_labels: torch.Tensor,
    cfg: dict,
    epoch: int,
    global_step: int,
    total_steps: int,
) -> tuple[float, int, float, float]:
    """One pass over the train split.

    train_labels: float32 [N, T] for ALL rows of data, with untrainable tasks set to NaN.
    epoch: 1-based. Returns (mean loss, new global step, samples per second, last learning rate).
    """
    # Seeded per epoch so that a resumed run sees the same batches as an uninterrupted one.
    generator = torch.Generator().manual_seed(int(cfg["seed"]) * 100_003 + epoch)
    order = torch.randperm(len(train_rows), generator=generator).numpy()
    batch_size = int(cfg["batch_size"])
    loader = DataLoader(
        SignalDataset(data, train_rows[order]),
        batch_size=batch_size,
        shuffle=False,
        drop_last=len(train_rows) >= batch_size,
        num_workers=int(cfg["num_workers"]),
    )
    warmup_steps = int(round(cfg["warmup_fraction"] * total_steps))
    model.train()
    loss_sum, n_seen, lr = 0.0, 0, 0.0
    start = time.perf_counter()
    for x, rows in loader:
        if cfg["augment"]:
            x = augment_batch(x, generator)
        lr = cosine_warmup_lr(global_step, total_steps, float(cfg["lr"]), warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(cfg["bf16"])):
            logits = model(x)
        loss = masked_bce_with_logits(logits.float(), train_labels[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"]:
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        optimizer.step()
        ema.update(model)
        global_step += 1
        loss_sum += loss.item() * len(rows)
        n_seen += len(rows)
    seconds = time.perf_counter() - start
    return loss_sum / max(1, n_seen), global_step, n_seen / max(seconds, 1e-9), lr


def final_evaluation(cfg: dict, data: CombinedData, out_dir: Path, train_stats: dict) -> dict:
    """Evaluate best.pt, write metrics.json and teacher_logits.npz, and return the metrics dict."""
    ckpt = load_checkpoint(out_dir / "best.pt")
    task_keys = tuple(ckpt["task_keys"])
    if task_keys != tuple(data.task_keys):
        raise ValueError("best.pt was trained with a different task registry")
    trained = np.asarray(ckpt["trained_mask"], dtype=bool)
    model = _build_model(ckpt["config"], len(task_keys))
    model.load_state_dict(ckpt["ema_state"] if ckpt["ema_state"] is not None else ckpt["model_state"])

    start = time.perf_counter()
    logits = predict_logits(model, data, np.arange(len(data)), int(cfg["eval_batch_size"]), int(cfg["num_workers"]))
    eval_rate = len(data) / max(time.perf_counter() - start, 1e-9)

    val, test = data.split_indices("val"), data.split_indices("test")
    val_metrics = evaluate_tasks(data.labels[val], logits[val], task_keys)
    test_metrics = evaluate_tasks(data.labels[test], logits[test], task_keys, with_ci=True, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))

    calibration, thresholds, test_at_val_thresholds = {}, {}, {}
    for t in np.flatnonzero(trained):
        key = task_keys[t]
        calibration[key] = fit_platt(data.labels[val, t], logits[val, t])
        thresholds[key] = operating_thresholds(data.labels[val, t], apply_platt(logits[val, t], calibration[key]))
        y_test = data.labels[test, t]
        if thresholds[key] is None or not ((y_test == 1).any() and (y_test == 0).any()):
            continue
        p_test = apply_platt(logits[test, t], calibration[key])
        test_at_val_thresholds[key] = {
            point: {
                "sensitivity": float(np.mean(p_test[y_test == 1] >= thresholds[key][point]["threshold"])),
                "specificity": float(np.mean(p_test[y_test == 0] < thresholds[key][point]["threshold"])),
            }
            for point in ("sens90", "spec90")
        }

    metrics = {
        "name": cfg["name"],
        "kind": "signal",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stores": cfg["stores"],
        "n_ecgs": {split: int(len(data.split_indices(split))) for split in ("train", "val", "test")},
        "n_params": count_parameters(model),
        "epochs": int(cfg["epochs"]),
        "best_epoch": int(ckpt["epoch"]),
        "task_keys": list(task_keys),
        "trained_mask": [bool(v) for v in trained],
        "trained_tasks": [task_keys[t] for t in np.flatnonzero(trained)],
        "val_summary": summary_score(val_metrics, task_keys, trained),
        "test_summary": summary_score(test_metrics, task_keys, trained),
        "val": val_metrics,
        "test": test_metrics,
        "calibration": calibration,
        "thresholds": thresholds,
        "test_at_val_thresholds": test_at_val_thresholds,
        "throughput": {**train_stats, "eval_samples_per_s": eval_rate, "torch_threads": int(cfg["torch_threads"])},
    }
    (out_dir / "metrics.json").write_text(json.dumps(json_safe(metrics), indent=2, allow_nan=False) + "\n")
    save_teacher_logits(out_dir / "teacher_logits.npz", data.index["ecg_uid"].tolist(), logits, task_keys, trained)
    return metrics


def run(cfg: dict, resume: bool = False) -> dict:
    """Train according to cfg (see DEFAULTS) and return the final metrics dict."""
    cfg = resolve_config(cfg)
    torch.set_num_threads(int(cfg["torch_threads"]))
    seed_everything(int(cfg["seed"]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(cfg["stores"])
    task_keys = data.task_keys
    trainable = data.trainable_mask(int(cfg["min_pos"]), int(cfg["min_neg"]))
    if not trainable.any():
        raise ValueError("no task has enough labels to train; check the stores and min_pos")
    train_rows, val_rows = data.split_indices("train"), data.split_indices("val")
    # Tasks below the label threshold get no supervision at all, so trained_mask is exact.
    train_labels = torch.from_numpy(np.where(trainable[None, :], data.labels, np.nan).astype(np.float32))

    model = _build_model(cfg, len(task_keys))
    ema = ModelEMA(model, decay=float(cfg["ema_decay"]))
    optimizer = torch.optim.AdamW(weight_decay_groups(model, float(cfg["weight_decay"])), lr=float(cfg["lr"]))
    batch_size = int(cfg["batch_size"])
    steps_per_epoch = len(train_rows) // batch_size if len(train_rows) >= batch_size else 1
    total_steps = steps_per_epoch * int(cfg["epochs"])

    print(f"[{cfg['name']}] {len(data)} ECGs from {len(data.stores)} store(s): train {len(train_rows)}, val {len(val_rows)}, test {len(data.split_indices('test'))}")
    print(f"[{cfg['name']}] model: {count_parameters(model) / 1e6:.2f} M parameters, {cfg['torch_threads']} threads, {steps_per_epoch} steps per epoch")
    print(f"[{cfg['name']}] trainable tasks ({int(trainable.sum())}): {', '.join(k for k, m in zip(task_keys, trainable) if m)}", flush=True)

    start_epoch, global_step, best_score = 0, 0, -math.inf
    train_rates: list[float] = []
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if resume and last_path.exists():
        ckpt = load_checkpoint(last_path)
        if ckpt["kind"] != "signal" or tuple(ckpt["task_keys"]) != tuple(task_keys):
            raise ValueError(f"{last_path} does not belong to this model and task registry")
        if ckpt["trained_mask"] != [bool(v) for v in trainable]:
            raise ValueError(f"{last_path} was trained with a different set of trainable tasks; start a new run")
        model.load_state_dict(ckpt["model_state"])
        extra = ckpt["extra"]
        ema.load_state_dict(ckpt["ema_state"], num_updates=extra["ema_updates"])
        optimizer.load_state_dict(extra["optimizer_state"])
        start_epoch, global_step, best_score = int(ckpt["epoch"]), int(extra["global_step"]), float(extra["best_score"])
        train_rates = [float(v) for v in extra.get("train_rates", [])]
        print(f"[{cfg['name']}] resumed from {last_path} after epoch {start_epoch}", flush=True)
    elif resume:
        print(f"[{cfg['name']}] --resume given but {last_path} does not exist, starting from scratch", flush=True)
    else:
        (out_dir / "log.jsonl").unlink(missing_ok=True)

    for epoch in range(start_epoch + 1, int(cfg["epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_loss, global_step, rate, lr = train_one_epoch(model, ema, optimizer, data, train_rows, train_labels, cfg, epoch, global_step, total_steps)
        train_rates.append(rate)
        eval_start = time.perf_counter()
        val_logits = predict_logits(ema.module, data, val_rows, int(cfg["eval_batch_size"]), int(cfg["num_workers"]))
        val_metrics = evaluate_tasks(data.labels[val_rows], val_logits, task_keys)
        score = summary_score(val_metrics, task_keys, trainable)
        is_best = score > best_score
        best_score = max(best_score, score)

        save_kwargs = dict(
            kind="signal",
            model_state=model.state_dict(),
            ema_state=ema.state_dict(),
            config=cfg,
            task_keys=task_keys,
            trained_mask=trainable,
            epoch=epoch,
            val_metrics=val_metrics,
        )
        resume_state = {
            "optimizer_state": optimizer.state_dict(),
            "global_step": global_step,
            "ema_updates": ema.num_updates,
            "best_score": best_score,
            "train_rates": train_rates,
        }
        save_checkpoint(last_path, **save_kwargs, extra=resume_state)
        if is_best:
            save_checkpoint(best_path, **save_kwargs, extra={"val_summary": score})

        record = {
            "epoch": epoch,
            "step": global_step,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": _val_loss(val_logits, np.where(trainable[None, :], data.labels[val_rows], np.nan).astype(np.float32)),
            "val_summary": score,
            "is_best": is_best,
            "val_auroc": {k: val_metrics[k]["auroc"] for k, m in zip(task_keys, trainable) if m},
            "train_samples_per_s": rate,
            "train_seconds": eval_start - epoch_start,
            "eval_seconds": time.perf_counter() - eval_start,
        }
        append_jsonl(out_dir / "log.jsonl", record)
        print(
            f"[{cfg['name']}] epoch {epoch}/{cfg['epochs']} train_loss {train_loss:.4f} val_loss {record['val_loss']:.4f} "
            f"val_summary {score:.4f}{' *' if is_best else ''} lr {lr:.2e} {rate:.0f} samples/s "
            f"({record['train_seconds']:.0f} s train, {record['eval_seconds']:.0f} s eval)",
            flush=True,
        )

    train_stats = {"train_samples_per_s": float(np.median(train_rates)) if train_rates else None}
    metrics = final_evaluation(cfg, data, out_dir, train_stats)
    print(f"[{cfg['name']}] best epoch {metrics['best_epoch']}: val summary {metrics['val_summary']:.4f}, test summary {metrics['test_summary']:.4f}")
    for key in metrics["trained_tasks"]:
        v, t = metrics["val"][key], metrics["test"][key]
        fmt = lambda a: "  n/a " if a is None else f"{a:.4f}"  # noqa: E731
        print(f"    {key:18s} val {fmt(v['auroc'])} (n_pos {v['n_pos']:5d})  test {fmt(t['auroc'])} [{fmt(t['auroc_lo'])}, {fmt(t['auroc_hi'])}]")
    print(f"[{cfg['name']}] wrote {out_dir / 'metrics.json'} and {out_dir / 'teacher_logits.npz'}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="YAML config, for example configs/signal_teacher.yaml")
    ap.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="config overrides, values parsed as YAML")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    args = ap.parse_args(argv)
    run(load_config(args.config, args.overrides), resume=args.resume)


if __name__ == "__main__":
    main()
