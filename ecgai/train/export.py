"""Export an image checkpoint for deployment: model.onnx plus model_meta.json.

Usage:
    .venv/bin/python -m ecgai.train.export --checkpoint runs/image_baseline_cpu/best.pt --out web/model [--name NAME]

Steps:
  1. Load the EMA weights of the checkpoint.
  2. Predict the val split on fixed "clean" and "eval_photo" images. Both sets are pooled and,
     per trained task, a Platt calibration (p = sigmoid(a * logit + b)) and the two operating
     thresholds (ecgai.train.metrics.operating_thresholds) are fitted on them.
  3. Predict the test split per profile and compute AUROC (95% bootstrap interval), AUPRC, n, and
     n_pos. These become TaskMeta.metrics as {"test_clean": {...}, "test_photo": {...}}.
  4. Export ONNX (input "image" [N, 1, H, W], output "logits" [N, T], dynamic batch) and compare
     its output with PyTorch on real preprocessed images. The export fails when the largest
     absolute logit difference is 1e-3 or more.
  5. Write model.onnx, model_meta.json (the ecgai.meta contract), and export_report.json (the
     numbers behind the metadata: per-profile val metrics, the ONNX check, timings).

Calibration and thresholds describe rendered images of the validation split, which has the
natural label prevalence of its datasets. Test metrics are likewise measured on rendered images,
not on real photographs; model_meta.json says so in its notes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from ecgai.data.cards import CARDS
from ecgai.meta import INPUT_NAME, OUTPUT_NAME, ModelMeta, TaskMeta
from ecgai.preprocess import PreprocessSpec
from ecgai.train.calibration import apply_platt, fit_platt
from ecgai.train.common import CombinedData, json_safe, load_data
from ecgai.train.dataset import ECGImageDataset, limit_rows
from ecgai.train.evaluate import PROFILE_LABELS, format_metrics_table, load_image_checkpoint, predict_rows, task_metrics
from ecgai.train.metrics import operating_thresholds, summary_score

OPSET = 17
MAX_ONNX_DIFF = 1e-3  # largest accepted absolute logit difference between ONNX Runtime and PyTorch
EXPORT_PROFILES: tuple[str, ...] = ("clean", "eval_photo")


def export_onnx(model: nn.Module, spec: PreprocessSpec, path: str | Path, opset: int = OPSET) -> str:
    """Write the model as a single-file ONNX graph and return the name of the exporter used.

    Input "image" float32 [N, 1, spec.height, spec.width], output "logits" float32 [N, T], N dynamic.
    The TorchScript exporter is tried first: it folds constants and writes the plainest graph
    (opset 17, pooling as GlobalAveragePool), which every ONNX Runtime build including the WASM
    one reads. If this PyTorch no longer ships it, the newer exporter is used instead (opset 18
    or later). Either way the caller verifies the file against PyTorch (check_onnx).
    """
    model = model.eval()
    device = next(model.parameters()).device
    example = torch.zeros(2, 1, spec.height, spec.width, device=device)
    path = str(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(
                model, (example,), path,
                input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
                opset_version=opset, do_constant_folding=True, dynamo=False,
            )
            exporter = "torchscript"
        except Exception as legacy_error:  # noqa: BLE001 - any failure here falls back to the new exporter
            try:
                program = torch.onnx.export(
                    model, (example,), None,
                    input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                    dynamic_shapes=({0: torch.export.Dim("batch")},),
                    opset_version=max(opset, 18), dynamo=True, optimize=True,
                )
                program.save(path, external_data=False)
                exporter = "dynamo"
            except Exception as dynamo_error:  # noqa: BLE001
                raise RuntimeError(f"ONNX export failed with both exporters: torchscript: {legacy_error!r}; dynamo: {dynamo_error!r}") from dynamo_error
    onnx.checker.check_model(onnx.load(path))
    return exporter


def check_onnx(model: nn.Module, onnx_path: str | Path, images: np.ndarray, n_tasks: int) -> dict:
    """Compare ONNX Runtime with PyTorch on preprocessed images.

    images: float32 [n, 1, H, W]. The ONNX model is run once on the whole batch and once image by
    image (which exercises the dynamic batch axis). Returns {"max_abs_diff", "n_images",
    "opset", "ir_version", "bytes"}; raises RuntimeError on a wrong interface or a difference of
    MAX_ONNX_DIFF or more.
    """
    proto = onnx.load(str(onnx_path))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if [i.name for i in inputs] != [INPUT_NAME] or [o.name for o in outputs] != [OUTPUT_NAME]:
        raise RuntimeError(f"ONNX interface is {[i.name for i in inputs]} -> {[o.name for o in outputs]}, expected {INPUT_NAME} -> {OUTPUT_NAME}")
    if list(inputs[0].shape[1:]) != list(images.shape[1:]) or isinstance(inputs[0].shape[0], int):
        raise RuntimeError(f"ONNX input shape is {inputs[0].shape}, expected [batch, {', '.join(str(s) for s in images.shape[1:])}]")
    images = np.ascontiguousarray(images, dtype=np.float32)
    with torch.inference_mode():
        reference = model.eval().cpu().float()(torch.from_numpy(images)).numpy()
    batched = session.run([OUTPUT_NAME], {INPUT_NAME: images})[0]
    single = np.concatenate([session.run([OUTPUT_NAME], {INPUT_NAME: images[i : i + 1]})[0] for i in range(len(images))], axis=0)
    if batched.shape != (len(images), n_tasks) or single.shape != batched.shape:
        raise RuntimeError(f"ONNX output has shape {batched.shape}, expected ({len(images)}, {n_tasks})")
    diff = float(max(np.abs(batched - reference).max(), np.abs(single - reference).max()))
    if not diff < MAX_ONNX_DIFF:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff:.3g} (limit {MAX_ONNX_DIFF:g})")
    opset = max((o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")), default=0)
    return {"max_abs_diff": diff, "n_images": int(len(images)), "opset": int(opset), "ir_version": int(proto.ir_version), "bytes": os.path.getsize(onnx_path)}


def check_images(data: CombinedData, rows: np.ndarray, spec: PreprocessSpec, n: int) -> np.ndarray:
    """Real preprocessed model inputs for the ONNX check: float32 [m, 1, H, W], half clean, half photo style."""
    rows = np.asarray(rows)[: max(1, n // 2)]
    images = []
    for profile in EXPORT_PROFILES:
        dataset = ECGImageDataset(data, rows, spec, profile=profile, epoch=None)
        images += [dataset[j][0].numpy() for j in range(len(dataset))]
    return np.stack(images)


def fit_calibration(labels: np.ndarray, logits: np.ndarray, trained: np.ndarray) -> tuple[list[dict | None], list[dict | None]]:
    """Platt calibration and operating thresholds per task from (pooled) validation predictions.

    labels, logits: [n, T]. Returns (calibrations, thresholds), one entry per task, None for
    untrained tasks. Thresholds are None when the labels lack one of the classes.
    """
    calibrations: list[dict | None] = []
    thresholds: list[dict | None] = []
    for t in range(labels.shape[1]):
        if not trained[t]:
            calibrations.append(None)
            thresholds.append(None)
            continue
        calibration = fit_platt(labels[:, t], logits[:, t])
        calibrations.append({"a": float(calibration["a"]), "b": float(calibration["b"])})
        thresholds.append(operating_thresholds(labels[:, t], apply_platt(logits[:, t], calibration)))
    return calibrations, thresholds


def dataset_entries(data: CombinedData) -> list[dict]:
    """One model_meta "datasets" entry per dataset with train rows: its card plus n_train."""
    train = data.index.loc[data.index["split"] == "train", "dataset"]
    entries = []
    for key, n_train in train.value_counts().sort_index().items():
        card = CARDS[key].to_dict() if key in CARDS else {"key": str(key), "name": str(key), "license": "unknown", "citation": ""}
        entries.append({**card, "n_train": int(n_train)})
    return entries


def export_model(
    checkpoint: str | Path,
    out_dir: str | Path,
    name: str | None = None,
    *,
    stores: Sequence[str] | None = None,
    limit: int | None = None,
    batch_size: int = 64,
    num_workers: int = 2,
    n_boot: int = 200,
    n_check: int = 16,
    opset: int = OPSET,
) -> dict:
    """Run the export described in the module docstring and return the report dict.

    checkpoint: image checkpoint (best.pt). out_dir: receives model.onnx, model_meta.json, and
    export_report.json. name: model_name in the metadata (default: the config name).
    stores overrides the stores of the checkpoint config; limit caps the val and test ECGs used
    (smoke tests only, the metadata notes record it). Runs on the CPU.
    """
    started = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ckpt, spec = load_image_checkpoint(checkpoint, device="cpu")
    cfg = ckpt["config"]
    data = load_data(list(stores) if stores else cfg["stores"])
    task_keys = tuple(ckpt["task_keys"])
    if task_keys != tuple(data.task_keys):
        raise ValueError("the checkpoint was trained with a different task registry")
    trained = np.asarray(ckpt["trained_mask"], dtype=bool)
    predict = dict(batch_size=batch_size, num_workers=num_workers)

    # ---- validation: calibration and thresholds on clean and photo-style images pooled
    val_rows = limit_rows(data.split_indices("val"), limit)
    val_logits = {p: predict_rows(model, data, val_rows, spec, p, **predict) for p in EXPORT_PROFILES}
    val_labels = data.labels[val_rows]
    pooled_logits = np.concatenate([val_logits[p] for p in EXPORT_PROFILES], axis=0)
    pooled_labels = np.concatenate([val_labels] * len(EXPORT_PROFILES), axis=0)
    calibrations, thresholds = fit_calibration(pooled_labels, pooled_logits, trained)
    val_metrics = {f"val_{PROFILE_LABELS[p]}": task_metrics(val_labels, val_logits[p], task_keys, trained, n_boot=0) for p in EXPORT_PROFILES}

    # ---- test metrics per profile
    test_rows = limit_rows(data.split_indices("test"), limit)
    test_labels = data.labels[test_rows]
    test_metrics = {
        f"test_{PROFILE_LABELS[p]}": task_metrics(test_labels, predict_rows(model, data, test_rows, spec, p, **predict), task_keys, trained, n_boot=n_boot)
        for p in EXPORT_PROFILES
    }

    # ---- ONNX: export to a temporary name, verify, then move into place
    onnx_path, tmp_path = out_dir / "model.onnx", out_dir / "model.onnx.tmp"
    exporter = export_onnx(model, spec, tmp_path, opset=opset)
    check_rows = test_rows if len(test_rows) else val_rows
    try:
        onnx_check = check_onnx(model, tmp_path, check_images(data, check_rows, spec, n_check), len(task_keys))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, onnx_path)
    onnx_check["exporter"] = exporter

    # ---- metadata
    sources = data.train_sources()
    tasks: list[TaskMeta] = []
    for t, key in enumerate(task_keys):
        meta = TaskMeta.from_registry(key)
        if trained[t]:
            meta.trained = True
            meta.calibration = calibrations[t]
            meta.thresholds = json_safe(thresholds[t])
            meta.metrics = json_safe({condition: metrics[key] for condition, metrics in test_metrics.items()})
            meta.train_sources = list(sources.get(key, []))
        tasks.append(meta)
    model_name = name or str(cfg.get("name", "ecg-image-model"))
    summaries = {condition: summary_score(metrics, task_keys, trained) for condition, metrics in {**val_metrics, **test_metrics}.items()}
    notes = (
        f"Image model {cfg['backbone']} at {spec.height} x {spec.width} px (grayscale), checkpoint epoch {int(ckpt['epoch'])}. "
        "Trained only on ECG pages rendered from public waveforms with randomized layouts and simulated photo effects. "
        f"Calibration and risk thresholds were fitted on {len(val_rows)} validation ECGs, each rendered as a clean page and as a simulated photo. "
        f"Metrics named test_clean and test_photo come from {len(test_rows)} held-out test ECGs rendered the same two ways. "
        "No real photographed or scanned ECGs were evaluated, so accuracy on real images is unknown."
        + (f" SMOKE EXPORT: validation and test were limited to {limit} ECGs each." if limit is not None else "")
    )
    model_meta = ModelMeta(
        model_name=model_name,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        backbone=str(cfg["backbone"]),
        preprocess=spec.to_dict(),
        tasks=tasks,
        datasets=dataset_entries(data),
        notes=notes,
    )
    meta_path = out_dir / "model_meta.json"
    model_meta.save(meta_path)
    ModelMeta.load(meta_path)  # the file must satisfy the contract it was written under

    report = json_safe(
        {
            "checkpoint": str(checkpoint),
            "model_name": model_name,
            "epoch": int(ckpt["epoch"]),
            "stores": [str(s.root) for s in data.stores],
            "n_val": int(len(val_rows)),
            "n_test": int(len(test_rows)),
            "limit": limit,
            "onnx": onnx_check,
            "summary_auroc": summaries,
            "calibration": {key: calibrations[t] for t, key in enumerate(task_keys) if trained[t]},
            "thresholds": {key: thresholds[t] for t, key in enumerate(task_keys) if trained[t]},
            "val": val_metrics,
            "test": test_metrics,
            "seconds": time.perf_counter() - started,
            "files": {"onnx": str(onnx_path), "meta": str(meta_path)},
        }
    )
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["task_keys"] = list(task_keys)
    report["trained_mask"] = [bool(m) for m in trained]
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="image checkpoint, for example runs/NAME/best.pt")
    ap.add_argument("--out", required=True, type=Path, help="output directory, for example web/model")
    ap.add_argument("--name", default=None, help="model name written to the metadata (default: the config name)")
    ap.add_argument("--stores", nargs="+", default=None, help="signal stores (default: the stores in the checkpoint config)")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests: use at most this many val and test ECGs")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers that render the images")
    ap.add_argument("--torch-threads", type=int, default=None, help="PyTorch CPU threads (default: leave as is)")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples for the test AUROC intervals")
    ap.add_argument("--opset", type=int, default=OPSET, help="ONNX opset (17 or newer)")
    args = ap.parse_args(argv)
    if args.opset < 17:
        ap.error("--opset must be 17 or newer")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    report = export_model(
        args.checkpoint, args.out, args.name,
        stores=args.stores, limit=args.limit, batch_size=args.batch_size, num_workers=args.num_workers, n_boot=args.n_boot, opset=args.opset,
    )
    check = report["onnx"]
    print(f"model {report['model_name']} (epoch {report['epoch']}): {report['n_val']} val ECGs for calibration, {report['n_test']} test ECGs")
    print(format_metrics_table(report["test"], report["task_keys"], report["trained_mask"]))
    print("mean AUROC over trained non-aux tasks: " + ", ".join(f"{k} {v:.4f}" for k, v in report["summary_auroc"].items()))
    print(
        f"ONNX check passed: max |logit difference| {check['max_abs_diff']:.2e} on {check['n_images']} real images "
        f"(limit {MAX_ONNX_DIFF:g}); opset {check['opset']}, {check['bytes'] / 1e6:.1f} MB, {check['exporter']} exporter"
    )
    print(f"wrote {report['files']['onnx']}, {report['files']['meta']}, and {Path(report['files']['meta']).with_name('export_report.json')} in {report['seconds']:.0f} s")


if __name__ == "__main__":
    main()
