"""Evaluate an image checkpoint on rendered ECG images.

Usage:
    .venv/bin/python -m ecgai.train.evaluate --checkpoint runs/image_baseline_cpu/best.pt \
        --split test --profiles clean eval_photo --out runs/image_baseline_cpu/metrics_test.json

For every render profile this reports, per task: AUROC with a 95% bootstrap interval, AUPRC,
the number of labeled ECGs, and the number of positives. The EMA weights of the checkpoint are
used. Evaluation images are fixed per ECG (ecgai.train.dataset.EVAL_SEED), so repeated runs and
different checkpoints see exactly the same pictures.

What these numbers are: performance on images DRAWN BY ecgai.render from held-out waveforms.
"clean" is an ideal digital page, "eval_photo" a simulated phone photo. They say nothing
certain about real photographs or scans, which no public dataset provides with these labels.

As a library:
    model, ckpt, spec = load_image_checkpoint(path)
    logits, labels, rows = predict_split(model, data, "test", spec, "clean")
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from ecgai.models.image_model import ECGImageModel
from ecgai.preprocess import PreprocessSpec
from ecgai.render import PROFILES
from ecgai.tasks import get_task
from ecgai.train.common import CombinedData, json_safe, load_checkpoint, load_data
from ecgai.train.dataset import EVAL_SEED, ECGImageDataset, limit_rows, make_loader
from ecgai.train.metrics import evaluate_tasks, summary_score

# Name of each render profile inside model_meta.json metrics ("test_clean", "test_photo").
PROFILE_LABELS = {"clean": "clean", "eval_photo": "photo", "train": "train"}


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    """"auto" picks CUDA when available, else CPU; anything else is passed to torch.device."""
    if isinstance(name, torch.device):
        return name
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def spec_from_checkpoint(ckpt: dict) -> PreprocessSpec:
    """The preprocess contract a checkpoint was trained with."""
    stored = ckpt.get("extra", {}).get("preprocess")
    if stored:
        return PreprocessSpec.from_dict(stored)
    cfg = ckpt["config"]
    return PreprocessSpec(height=int(cfg["height"]), width=int(cfg["width"]))


def load_image_checkpoint(path: str | Path, device: str | torch.device = "cpu", use_ema: bool = True) -> tuple[ECGImageModel, dict, PreprocessSpec]:
    """Rebuild the model of an image checkpoint in eval mode.

    Returns (model, checkpoint dict, preprocess spec). use_ema selects the EMA weights (the ones
    validation and model selection used); the raw last-step weights are loaded when the
    checkpoint has no EMA state or use_ema is False.
    """
    ckpt = load_checkpoint(path)
    if ckpt["kind"] != "image":
        raise ValueError(f"{path} is a {ckpt['kind']!r} checkpoint, expected an image checkpoint")
    cfg = ckpt["config"]
    model = ECGImageModel(
        cfg["backbone"],
        len(ckpt["task_keys"]),
        pretrained=False,
        drop_rate=float(cfg.get("drop_rate", 0.0)),
        drop_path_rate=float(cfg.get("drop_path_rate", 0.0)),
    )
    state = ckpt["ema_state"] if use_ema and ckpt["ema_state"] is not None else ckpt["model_state"]
    model.load_state_dict(state)
    model.to(resolve_device(device)).eval()
    return model, ckpt, spec_from_checkpoint(ckpt)


@torch.inference_mode()
def predict_rows(
    model: nn.Module,
    data: CombinedData,
    rows: np.ndarray,
    spec: PreprocessSpec,
    profile: str,
    *,
    seed: int = EVAL_SEED,
    batch_size: int = 64,
    num_workers: int = 0,
) -> np.ndarray:
    """Logits for the given row positions on fixed evaluation images: float32 [len(rows), T].

    The model is put in eval mode and run on the device its parameters live on (float16
    autocast on CUDA). Images come from ECGImageDataset with evaluation randomness.
    """
    model.eval()
    device = next(model.parameters()).device
    dataset = ECGImageDataset(data, rows, spec, profile=profile, seed=seed, epoch=None)
    loader = make_loader(dataset, batch_size, num_workers, pin_memory=device.type == "cuda")
    out = []
    for x, _, _, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        out.append(logits.float().cpu().numpy())
    if not out:
        return np.zeros((0, data.labels.shape[1]), dtype=np.float32)
    return np.concatenate(out, axis=0)


def predict_split(
    model: nn.Module,
    data: CombinedData,
    split: str,
    spec: PreprocessSpec,
    profile: str,
    *,
    limit: int | None = None,
    seed: int = EVAL_SEED,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logits and labels of one split under one render profile.

    Returns (logits float32 [n, T], labels float32 [n, T] with NaN = unlabeled, row positions
    int64 [n]). limit keeps a reproducible random subset of the split (for smoke tests).
    """
    rows = limit_rows(data.split_indices(split), limit)
    logits = predict_rows(model, data, rows, spec, profile, seed=seed, batch_size=batch_size, num_workers=num_workers)
    return logits, data.labels[rows], rows


def task_metrics(
    labels: np.ndarray,
    logits: np.ndarray,
    task_keys: Sequence[str],
    trained_mask: Sequence[bool],
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, dict]:
    """Per-task metrics with bootstrap intervals; heads that were never trained report None.

    labels, logits: [n, T]. Returns {task_key: {"auroc", "auroc_lo", "auroc_hi", "auprc", "n", "n_pos"}}.
    The logits of an untrained head are noise, so its AUROC is withheld (None) even when the
    split has labels for it; n and n_pos are still reported.
    """
    trained = np.asarray(trained_mask, dtype=bool)
    scores = np.where(trained[None, :], np.asarray(logits, dtype=np.float64), np.nan)
    with_ci = n_boot >= 2
    metrics = evaluate_tasks(labels, scores, task_keys, with_ci=with_ci, n_boot=max(int(n_boot), 2), seed=seed)
    if not with_ci:
        for m in metrics.values():
            m["auroc_lo"], m["auroc_hi"] = None, None
    return metrics


def evaluate_checkpoint(
    checkpoint: str | Path,
    split: str = "test",
    profiles: Sequence[str] = ("clean", "eval_photo"),
    *,
    stores: Sequence[str] | None = None,
    limit: int | None = None,
    batch_size: int = 64,
    num_workers: int = 2,
    n_boot: int = 200,
    seed: int = EVAL_SEED,
    device: str = "auto",
) -> dict:
    """Evaluate a checkpoint on one split for several render profiles and return a JSON-safe dict.

    stores overrides the stores recorded in the checkpoint config. The result has
    "profiles": {profile: {"summary": mean AUROC over trained non-aux tasks, "images_per_s",
    "tasks": {task_key: metrics}}} plus identifying fields.
    """
    for profile in profiles:
        if profile not in PROFILES:
            raise ValueError(f"unknown render profile {profile!r}, expected one of {PROFILES}")
    model, ckpt, spec = load_image_checkpoint(checkpoint, device=device)
    cfg = ckpt["config"]
    data = load_data(list(stores) if stores else cfg["stores"])
    task_keys = tuple(ckpt["task_keys"])
    if task_keys != tuple(data.task_keys):
        raise ValueError("the checkpoint was trained with a different task registry")
    trained = np.asarray(ckpt["trained_mask"], dtype=bool)

    result: dict = {
        "checkpoint": str(checkpoint),
        "model_name": cfg.get("name"),
        "backbone": cfg.get("backbone"),
        "epoch": int(ckpt["epoch"]),
        "split": split,
        "stores": [str(s.root) for s in data.stores],
        "eval_seed": int(seed),
        "preprocess": spec.to_dict(),
        "task_keys": list(task_keys),
        "trained_mask": [bool(m) for m in trained],
        "trained_tasks": [k for k, m in zip(task_keys, trained) if m],
        "profiles": {},
    }
    for profile in profiles:
        start = time.perf_counter()
        logits, labels, rows = predict_split(model, data, split, spec, profile, limit=limit, seed=seed, batch_size=batch_size, num_workers=num_workers)
        seconds = time.perf_counter() - start
        metrics = task_metrics(labels, logits, task_keys, trained, n_boot=n_boot)
        result["n_ecgs"] = int(len(rows))
        result["profiles"][profile] = {
            "summary": summary_score(metrics, task_keys, trained),
            "images_per_s": len(rows) / max(seconds, 1e-9),
            "tasks": metrics,
        }
    return json_safe(result)


def _fmt(value: float | None, width: int = 5) -> str:
    return "n/a".rjust(width) if value is None else f"{value:.3f}".rjust(width)


def format_metrics_table(conditions: dict[str, dict[str, dict]], task_keys: Sequence[str], trained_mask: Sequence[bool]) -> str:
    """Plain-text table: one row per trained task, one AUROC [interval] column per condition.

    conditions: {condition name: {task_key: metrics dict}} (for example "test_clean", "test_photo").
    """
    names = list(conditions)
    width = max([len(k) for k in task_keys] + [4])
    header = "task".ljust(width) + "  group  " + "  ".join(f"{name + ' AUROC [95% CI]':<26}" for name in names) + "  n_pos / n"
    lines = [header, "-" * len(header)]
    for key, trained in zip(task_keys, trained_mask):
        if not trained:
            continue
        cells = []
        last = {}
        for name in names:
            m = conditions[name].get(key, {})
            last = m or last
            cells.append(f"{_fmt(m.get('auroc'))} [{_fmt(m.get('auroc_lo'))}, {_fmt(m.get('auroc_hi'))}]".ljust(26))
        group = get_task(key).group[:6].ljust(7)
        lines.append(f"{key.ljust(width)}  {group}" + "  ".join(cells) + f"  {last.get('n_pos', 0)} / {last.get('n', 0)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="image checkpoint, for example runs/NAME/best.pt")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--profiles", nargs="+", default=["clean", "eval_photo"], choices=PROFILES, help="render profiles to evaluate")
    ap.add_argument("--out", type=Path, default=None, help="write the metrics as JSON to this file")
    ap.add_argument("--stores", nargs="+", default=None, help="signal stores (default: the stores in the checkpoint config)")
    ap.add_argument("--limit", type=int, default=None, help="evaluate a reproducible random subset of this many ECGs")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers that render the images")
    ap.add_argument("--torch-threads", type=int, default=None, help="PyTorch CPU threads (default: leave as is)")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples for the AUROC intervals (0 disables them)")
    ap.add_argument("--device", default="auto", help='"auto", "cpu", or "cuda"')
    args = ap.parse_args(argv)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        profiles=args.profiles,
        stores=args.stores,
        limit=args.limit,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_boot=args.n_boot,
        device=args.device,
    )
    conditions = {f"{args.split}_{PROFILE_LABELS[p]}": result["profiles"][p]["tasks"] for p in args.profiles}
    print(f"{args.checkpoint}: epoch {result['epoch']}, {result['n_ecgs']} {args.split} ECGs, backbone {result['backbone']}")
    print(format_metrics_table(conditions, result["task_keys"], result["trained_mask"]))
    for p in args.profiles:
        print(f"summary ({p}): mean AUROC over trained non-aux tasks {result['profiles'][p]['summary']:.4f}, {result['profiles'][p]['images_per_s']:.1f} images/s")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
