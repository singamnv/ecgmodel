"""Learning check: can the image model fit a handful of fixed ECG pages?

Usage (about 2 minutes on 4 CPU cores):
    .venv/bin/python scripts/overfit_check.py --config configs/image_baseline_cpu.yaml

What it does
    1. Reads the model settings from the config (backbone, pretrained weights, input size,
       dropout, weight decay, lr, bf16, channels_last) and opens the stores of the config.
    2. Picks 48 fixed training ECGs of one dataset (PTB-XL by default) and renders each ONCE with
       the "clean" profile. The 48 images never change: no augmentation, no non-ECG images, no
       teacher, no sampler.
    3. Trains the model on these 48 images for 80 steps at batch 16 with a constant learning
       rate and the same loss as the trainer (masked multi-task BCE on the hard labels), and
       prints the mean loss of every 10 steps.
    4. Scores the 48 images again in eval mode, before and after training.

How to read it
    The head biases start at the label base rates of the 48 ECGs (as in the trainer), so the
    starting loss is what a model gets that looks at no image at all. A working pipeline
    (pixels -> backbone -> heads -> loss -> gradient -> optimizer) memorizes 48 fixed images
    quickly: the loss must fall well below half of its starting value and the AUROC on the 48
    images must go toward 1. If the loss stays near the start, either something between the
    image and the labels is broken, or the learning rate is too high for the model. Tell the two
    apart with --lr 1e-4: a sound pipeline passes there.

    Measured on this machine with convnext_atto at 320 x 448 (December 2026, 4 threads, 48 PTB-XL
    pages, batch 16, about 75 s per run with nothing else running). Start loss 0.2844 in all runs.

        lr      warmup   steps   end loss   AUROC on the 48   result
        1e-4    none      80     0.0814     1.000             PASS
        2e-4    none      80     0.0935     0.999             PASS  (the lr of the shipped configs)
        3e-4    none      80     0.2830     0.761             FAIL
        5e-4    none      80     0.2832     0.610             FAIL
        3e-4    40 steps  100    0.0203     1.000             PASS
        5e-4    40 steps  100    0.0162     1.000             PASS

    The two failures are not a broken pipeline. Without warmup the first full-size AdamW steps
    wreck the pretrained features: the "feature spread" this script prints (how much the pooled
    features differ between the 48 images) falls from 0.35 to 0.03 at 3e-4 and to 0.001 at 5e-4,
    so every image looks the same to the heads and the loss stays at the value of a model that
    ignores the image. With 40 warmup steps (--warmup-steps 40) the same learning rates pass.
    The trainer always warms up, so this check is stricter than a real run: a config whose lr
    passes here without warmup is on the safe side. At 2e-4 the loss is flat for the first 30
    steps and falls after that; do not stop the check early.

    With bf16=true the run also passes (end loss 0.1127), with channels_last=true the numbers are
    the same as without it (0.0935). Neither setting made a training step faster on this CPU
    (about 18 images per second in all four combinations).

    This checks the plumbing only. Memorizing 48 pages says nothing about how well the model
    will do on new ECGs.

Exit code 0 when the final loss is below --pass-ratio (default 0.5) times the starting loss,
1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecgai.preprocess import PreprocessSpec  # noqa: E402
from ecgai.train.common import load_config, load_data, seed_everything, weight_decay_groups  # noqa: E402
from ecgai.train.dataset import EVAL_SEED, ECGImageDataset, task_prevalence  # noqa: E402
from ecgai.train.losses import masked_bce_with_logits  # noqa: E402
from ecgai.train.metrics import evaluate_tasks  # noqa: E402
from ecgai.train.train_image import build_model, forward_logits, resolve_config  # noqa: E402


def pick_rows(data, dataset: str, n: int, seed: int) -> np.ndarray:
    """n fixed train rows of one dataset (ascending), the same for every run with this seed."""
    index = data.index
    candidates = np.flatnonzero((index["dataset"].to_numpy() == dataset) & (index["split"].to_numpy() == "train"))
    if len(candidates) < n:
        raise ValueError(f"dataset {dataset!r} has only {len(candidates)} train ECGs in the stores of this config, {n} are needed")
    return np.sort(np.random.default_rng(seed).choice(candidates, size=n, replace=False))


@torch.inference_mode()
def score(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor, cfg: dict) -> tuple[float, np.ndarray, float]:
    """(masked BCE, logits [n, T], feature spread) of the model in eval mode and float32 on all images.

    Feature spread: how much the pooled backbone features differ between the images, as the
    standard deviation across images divided by the mean absolute value (averaged over the
    feature dimensions). Near 0 means the backbone gives every image the same features: it no
    longer sees the page, and no head can tell two ECGs apart.
    """
    model.eval()
    plain = {**cfg, "bf16": False}  # scored in float32, as validation and the exported model
    logits = torch.cat([forward_logits(model, images[i : i + 16], plain) for i in range(0, len(images), 16)])
    features = torch.cat([model.features(images[i : i + 16]) for i in range(0, len(images), 16)]).float()
    spread = float(features.std(dim=0).mean() / features.abs().mean().clamp(min=1e-12))
    return float(masked_bce_with_logits(logits, labels)), logits.numpy(), spread


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="image training config, for example configs/image_baseline_cpu.yaml")
    ap.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="config overrides, as for the trainer")
    ap.add_argument("--dataset", default="ptbxl", help="dataset key the ECGs are taken from")
    ap.add_argument("--n", type=int, default=48, help="number of fixed ECG images")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="constant learning rate (default: the lr of the config)")
    ap.add_argument("--warmup-steps", type=int, default=0, help="raise the lr linearly from 0 over this many steps first (default 0: constant from step 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=None, help="PyTorch CPU threads (default: torch_threads of the config)")
    ap.add_argument("--pass-ratio", type=float, default=0.5, help="the check passes when final loss < this times the starting loss")
    args = ap.parse_args(argv)

    cfg = resolve_config(load_config(args.config, args.overrides))
    torch.set_num_threads(int(args.torch_threads or cfg["torch_threads"]))
    seed_everything(args.seed)
    lr = float(cfg["lr"] if args.lr is None else args.lr)

    data = load_data(cfg["stores"])
    task_keys = data.task_keys
    spec = PreprocessSpec(height=int(cfg["height"]), width=int(cfg["width"]))
    rows = pick_rows(data, args.dataset, args.n, args.seed)

    # ---- the fixed images: one clean page per ECG, rendered once
    start = time.perf_counter()
    dataset = ECGImageDataset(data, rows, spec, profile="clean", seed=EVAL_SEED, epoch=None)
    items = [dataset[j] for j in range(len(dataset))]
    images = torch.stack([item[0] for item in items])
    labels = torch.stack([item[1] for item in items])
    # Only heads with at least one label among these ECGs can be fitted; the others stay masked.
    labeled = ~torch.isnan(labels)
    used = labeled.any(dim=0).numpy()
    both = np.array([used[t] and 0 < float(labels[labeled[:, t], t].sum()) < int(labeled[:, t].sum()) for t in range(len(task_keys))])
    print(f"{args.n} fixed {args.dataset} train ECGs, rendered once as clean pages of {spec.height} x {spec.width} px in {time.perf_counter() - start:.1f} s")
    print(f"pixel values after preprocessing: mean {images.mean():.3f}, std {images.std():.3f}, min {images.min():.2f}, max {images.max():.2f}")
    print(f"heads with labels: {int(used.sum())}, of them with both classes among the {args.n} ECGs: {int(both.sum())}")
    print("positives per head: " + ", ".join(f"{k} {int(np.nansum(labels[:, t].numpy()))}" for t, k in enumerate(task_keys) if used[t]))

    # ---- model as in the trainer: pretrained weights, head bias at the base rates
    model = build_model(cfg, len(task_keys))
    prior = task_prevalence(labels.numpy())
    model.init_head_bias(torch.from_numpy(np.where(used, prior, np.nan)))
    if cfg["channels_last"]:
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(weight_decay_groups(model, float(cfg["weight_decay"])), lr=lr)
    print(
        f"model {cfg['backbone']} (pretrained file {cfg['pretrained_file']}, pretrained {cfg['pretrained']}), constant lr {lr:g}"
        + (f" after {args.warmup_steps} warmup steps" if args.warmup_steps else "")
        + f", batch {args.batch_size}, {args.steps} steps, bf16 {cfg['bf16']}, channels_last {cfg['channels_last']}, {torch.get_num_threads()} threads"
    )

    start_loss, _, start_spread = score(model, images, labels, cfg)
    print(f"step   0  loss on all {args.n} images (eval mode) {start_loss:.4f}   <- a model that ignores the image; feature spread {start_spread:.3f}")

    # ---- training: every pass visits the 48 images once in a new fixed order
    order_rng = np.random.default_rng([args.seed, 1])
    queue: list[int] = []
    window: list[float] = []
    grad_clip = float(cfg["grad_clip"] or 0.0)
    train_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        while len(queue) < args.batch_size:
            queue += order_rng.permutation(args.n).tolist()
        batch, queue = queue[: args.batch_size], queue[args.batch_size :]
        model.train()
        torch.manual_seed(args.seed * 1_000_003 + step)
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1.0, step / max(1, args.warmup_steps))
        logits = forward_logits(model, images[batch], cfg)
        loss = masked_bce_with_logits(logits, labels[batch])
        if not torch.isfinite(loss):
            print(f"step {step}: loss is not finite. FAILED")
            return 1
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        window.append(loss.item())
        if step % 10 == 0 or step == args.steps:
            print(f"step {step:3d}  mean train loss of the last {len(window)} steps {np.mean(window):.4f}")
            window = []
    seconds = time.perf_counter() - train_start

    end_loss, logits, end_spread = score(model, images, labels, cfg)
    metrics = evaluate_tasks(labels.numpy(), np.where(used[None, :], logits.astype(np.float64), np.nan), task_keys)
    aurocs = {k: metrics[k]["auroc"] for t, k in enumerate(task_keys) if both[t] and metrics[k]["auroc"] is not None}
    ratio = end_loss / max(start_loss, 1e-12)
    print(f"step {args.steps:3d}  loss on all {args.n} images (eval mode) {end_loss:.4f} = {ratio:.2f} x the starting loss; feature spread {end_spread:.3f}")
    print(f"AUROC on the {args.n} training images (in-sample, memorized): mean {np.mean(list(aurocs.values())):.3f} over {len(aurocs)} heads; " + ", ".join(f"{k} {v:.2f}" for k, v in aurocs.items()))
    print(f"{args.steps * args.batch_size / seconds:.1f} images per second in training ({seconds:.0f} s)")
    passed = ratio < args.pass_ratio
    print(
        f"RESULT: {'PASS' if passed else 'FAIL'} at constant lr {lr:g}: the loss went from {start_loss:.4f} to {end_loss:.4f} "
        f"({'below' if passed else 'NOT below'} {args.pass_ratio:g} x the start)."
    )
    if not passed:
        print(
            "The model did not fit the fixed images. First run this check again with --lr 1e-4. If it passes there, the pipeline "
            "is sound and the learning rate above is too high for this model (a feature spread that fell toward 0 says the same: "
            "the pretrained backbone was damaged by too large steps). If it fails there too, look for a break between images and labels."
        )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
