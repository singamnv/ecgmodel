"""Export an image checkpoint for deployment: model.onnx plus model_meta.json.

Usage:
    .venv/bin/python -m ecgai.train.export --checkpoint runs/image_baseline_cpu/best.pt \
        --out runs/image_baseline_cpu/export --n-boot 1000 [--name NAME]

Export to a folder of the run first, read export_report.json, and only then copy model.onnx and
model_meta.json TOGETHER into web/model. The two files belong to each other: the metadata
describes exactly this graph.

Steps:
  1. Load the EMA weights of the checkpoint, write the ONNX graph under a temporary name (input
     "image" [N, 1, H, W], output "logits" [N, T], dynamic batch) and compare it with PyTorch on
     real preprocessed images. The export stops here when the largest absolute logit difference
     is 1e-3 or more, before any of the long steps.
  2. Predict the val split on fixed "clean" and "eval_photo" images and the test split on
     "clean", "eval_photo" and "eval_varied" images.
  3. Calibration: per trained head a Platt fit (p = sigmoid(a * logit + b)) on the validation
     images of both renderings pooled.
  4. Thresholds: computed on ONE image per validation ECG, the clean page for about half of the
     ECGs and the simulated photo for the others (rendering_choice, a fixed hash of the ECG id).
     So every count inside a thresholds object is a number of ECGs, and a head gets thresholds
     (and risk bands) only with at least 20 positive and 20 negative validation ECGs. The "test"
     block applies the same thresholds to the test split, again one image per ECG.
  5. Test metrics per rendering: AUROC (95% bootstrap interval over patients), AUPRC, n, n_pos.
     They become TaskMeta.metrics as "test_clean", "test_photo" and "test_varied". The varied
     rendering is reported only; it is never used for calibration or thresholds. Heads labeled
     by two or more datasets also get one "test_clean_<dataset>" row per dataset.
  6. Quality bar: a clinical target or ECG finding whose validation AUROC is below 0.60 on its
     worse rendering, or whose lower interval bound is 0.55 or less, is withheld: it is written
     as trained = false (the app lists it as unavailable) and the numbers stay in the report.
     A head without a validation AUROC in the export stores is withheld as well.
  7. Input check (when the checkpoint trained that head): score rendered pages and generated
     non-ECG images of val and test, calibrate the head, set its threshold on validation
     (fit_input_check). The block is dropped when the head is clearly useless on validation.
  8. Probes (ecgai.train.probes) on the clean renderings: metrics per dataset, the source probe,
     the OMI probe (also on the photo rendering) and the gap between a train sample and
     validation. Skipped when --limit is set.
  9. Build and check the metadata in memory, then move model.onnx and model_meta.json into
     place together, and write export_report.json (the numbers behind the metadata, sha256 of the
     ONNX file and of the checkpoint, warnings). The raw logits are saved next to the checkpoint
     as export_logits.npz, so calibration questions can be answered later without predicting again.

Calibration and thresholds describe rendered images of the validation split, which has the
natural label prevalence of its datasets. Test metrics are likewise measured on rendered images,
not on real photographs; model_meta.json says so in its notes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from ecgai.data.cards import CARDS
from ecgai.meta import INPUT_NAME, OUTPUT_NAME, ModelMeta, TaskMeta
from ecgai.preprocess import PreprocessSpec
from ecgai.tasks import INPUT_CHECK_TASK, get_task
from ecgai.train.calibration import MIN_PER_CLASS, apply_platt, fit_platt
from ecgai.train.common import CombinedData, json_safe, load_data
from ecgai.train.dataset import ECGImageDataset, limit_rows, spread_rows
from ecgai.train.evaluate import PROFILE_LABELS, SUMMARY_TEXT, format_metrics_table, input_check_metrics, load_image_checkpoint, patient_groups, predict_rows, task_metrics
from ecgai.train.metrics import MIN_BAND_PER_CLASS, labeled_pairs, operating_thresholds, summary_score, thresholds_on_split
from ecgai.train.probes import TRAIN_SAMPLE_ROWS, omi_probe, run_probes, summary_lines, train_sample_rows

OPSET = 17
MAX_ONNX_DIFF = 1e-3  # largest accepted absolute logit difference between ONNX Runtime and PyTorch
# Renderings behind calibration, thresholds and the two main test conditions.
EXPORT_PROFILES: tuple[str, ...] = ("clean", "eval_photo")
# Renderings that are only reported, on the test split. Never used for calibration or thresholds.
REPORT_PROFILES: tuple[str, ...] = ("eval_varied",)
# Rendering the probes and the per-dataset test rows use.
PROBE_PROFILE = "clean"
INPUT_CHECK_PASS_RATE = 0.99  # share of validation ECG pages the input check threshold must let pass
MAX_NON_ECG = 1000  # non-ECG images per split and profile used for the input check

# Quality bar of a head that the app shows (groups below). On the worse of the validation
# renderings the AUROC must reach MIN_SHOWN_AUROC and, when intervals were computed, its lower
# bound must be above MIN_SHOWN_AUROC_LO. A head below the bar is exported as trained = false.
SHOWN_GROUPS: tuple[str, ...] = ("target", "finding")
MIN_SHOWN_AUROC = 0.60
MIN_SHOWN_AUROC_LO = 0.55
# The input check block is dropped when the head is clearly useless on validation: AUROC below
# MIN_CHECK_AUROC or fewer than MIN_CHECK_REJECT of the non-ECG images rejected. Between that and
# WARN_CHECK_REJECT it is kept with a loud warning.
MIN_CHECK_AUROC = 0.90
MIN_CHECK_REJECT = 0.50
WARN_CHECK_REJECT = 0.90
# A Platt slope above this means the raw logit of the head hardly varies; worth a look.
WARN_SLOPE = 40.0
# Warn when a rendering keeps less than this share of the validation positives at or above the low cut.
WARN_LOW_CUT_SENSITIVITY = 0.85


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


def sha256_file(path: str | Path) -> str:
    """Hex sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rendering_choice(ecg_uids: Sequence[str], n: int) -> np.ndarray:
    """Which of n renderings stands for each ECG where an ECG must count once: int64 [len], values 0 to n - 1.

    A fixed hash of the ECG id, the same on every machine and run, so about 1 / n of the ECGs get
    each rendering. It is salted and therefore unrelated to the hash that seeds the ECG's
    evaluation image (ecgai.train.dataset.ecg_keys).
    """
    if int(n) < 1:
        raise ValueError("n must be at least 1")
    values = [int.from_bytes(hashlib.blake2b(f"rendering|{u}".encode("utf-8"), digest_size=8).digest(), "little") % int(n) for u in ecg_uids]
    return np.asarray(values, dtype=np.int64)


def one_per_ecg(logits_by_rendering: Sequence[np.ndarray], choice: np.ndarray) -> np.ndarray:
    """One row per ECG: row i of the result is row i of logits_by_rendering[choice[i]].

    logits_by_rendering: arrays [n, T], one per rendering, rows aligned. choice: int [n].
    """
    stacked = np.stack([np.asarray(a) for a in logits_by_rendering], axis=0)
    choice = np.asarray(choice, dtype=np.int64)
    if choice.shape != (stacked.shape[1],) or (len(choice) and (choice.min() < 0 or choice.max() >= stacked.shape[0])):
        raise ValueError("choice must hold one rendering index per ECG")
    return stacked[choice, np.arange(stacked.shape[1])]


def fit_calibration(
    labels: np.ndarray,
    logits: np.ndarray,
    trained: np.ndarray,
    renderings: int = 1,
    threshold_labels: np.ndarray | None = None,
    threshold_logits: np.ndarray | None = None,
    test_labels: np.ndarray | None = None,
    test_logits: np.ndarray | None = None,
) -> tuple[list[dict | None], list[dict | None]]:
    """Platt calibration and operating thresholds per task from validation predictions.

    labels, logits: [n * renderings, T], the validation images of all renderings pooled. They
        are used for the Platt fit only. renderings says how many images of every ECG the
        arrays hold; the slope is fitted only with MIN_PER_CLASS (10) positive and negative
        ECGs, that is renderings times as many images (below that a = 1, offset only).
    threshold_labels, threshold_logits: [m, T] with ONE row per validation ECG. Thresholds and
        band counts are computed on them, so every count is a number of ECGs and the rule
        "at least MIN_BAND_PER_CLASS (20) positive and negative ECGs" needs no scaling. They may
        be left out only when renderings is 1 (labels and logits are then used).
    test_labels, test_logits: optional [k, T] with ONE row per test ECG. When given, each
        thresholds object gets its "test" block (ecgai.train.metrics.thresholds_on_split).
    Returns (calibrations, thresholds), one entry per task: None for untrained tasks, thresholds
    None when validation has too few ECGs of one class.
    """
    if threshold_labels is None or threshold_logits is None:
        if int(renderings) != 1:
            raise ValueError("with more than one rendering per ECG, pass threshold_labels and threshold_logits with one row per ECG")
        threshold_labels, threshold_logits = labels, logits
    calibrations: list[dict | None] = []
    thresholds: list[dict | None] = []
    for t in range(labels.shape[1]):
        if not trained[t]:
            calibrations.append(None)
            thresholds.append(None)
            continue
        calibration = fit_platt(labels[:, t], logits[:, t], min_per_class=MIN_PER_CLASS * max(1, int(renderings)))
        calibrations.append({"a": float(calibration["a"]), "b": float(calibration["b"])})
        found = operating_thresholds(threshold_labels[:, t], apply_platt(threshold_logits[:, t], calibration), min_per_class=MIN_BAND_PER_CLASS)
        if found is not None and test_labels is not None and test_logits is not None:
            found["test"] = thresholds_on_split(test_labels[:, t], apply_platt(test_logits[:, t], calibration), found)
        thresholds.append(found)
    return calibrations, thresholds


def calibration_check(labels: np.ndarray, logits: np.ndarray, calibration: Mapping, thresholds: Mapping | None) -> dict:
    """How one head's calibration and thresholds hold on one set of images (reporting only).

    labels, logits: [n] of one head on one split and one rendering.
    Returns {
        "n", "n_pos", "observed_rate": share of positives among the labeled ECGs,
        "mean_predicted": mean calibrated probability of the same ECGs (close to observed_rate
            when the calibration holds here),
        "recalibration": {"a", "b"} of a Platt fit of these labels on the calibrated logit
            a * x + b (a near 1 and b near 0 mean the calibration holds; None with fewer than
            MIN_PER_CLASS ECGs of one class),
        "at_thresholds": ecgai.train.metrics.thresholds_on_split, or None without thresholds,
        "sensitivity_at_low_cut": share of positives at or above the lower of the two cuts
            (None without thresholds or positives),
    }
    """
    pos, x = labeled_pairs(labels, logits)
    n, n_pos = int(pos.size), int(pos.sum())
    z = float(calibration["a"]) * x.astype(np.float64) + float(calibration["b"])
    prob = apply_platt(x, calibration)
    enough = min(n_pos, n - n_pos) >= MIN_PER_CLASS
    recalibration = fit_platt(pos.astype(np.float64), z) if enough else None
    low_cut = min(float(thresholds[point]["threshold"]) for point in ("sens90", "spec90")) if thresholds else None
    return {
        "n": n,
        "n_pos": n_pos,
        "observed_rate": n_pos / n if n else None,
        "mean_predicted": float(prob.mean()) if n else None,
        "recalibration": {"a": float(recalibration["a"]), "b": float(recalibration["b"])} if recalibration else None,
        "at_thresholds": thresholds_on_split(labels, apply_platt(logits, calibration), thresholds) if thresholds else None,
        "sensitivity_at_low_cut": float(np.mean(prob[pos] >= low_cut)) if low_cut is not None and n_pos else None,
    }


def quality_verdict(key: str, val_metrics: Mapping[str, Mapping[str, Mapping]]) -> str | None:
    """Why a head must not be shown, or None when it passes.

    val_metrics: {condition: {task_key: metrics}} of the validation renderings (with interval
    bounds when they were computed). Rules, in this order:
      * a rendering without a validation AUROC (the export stores hold too few labeled
        validation ECGs of one class for this head): withheld, whatever its group;
      * heads of SHOWN_GROUPS only: validation AUROC below MIN_SHOWN_AUROC on the worse
        rendering, or a lower interval bound of MIN_SHOWN_AUROC_LO or less.
    Auxiliary heads are hidden anyway and are not judged by performance.
    """
    aurocs = {condition: metrics.get(key, {}).get("auroc") for condition, metrics in val_metrics.items()}
    missing = [condition for condition, value in aurocs.items() if value is None]
    if missing or not aurocs:
        return "no validation AUROC in the export stores (too few labeled validation ECGs of one class)"
    if get_task(key).group not in SHOWN_GROUPS:
        return None
    worst = min(aurocs, key=aurocs.get)
    if aurocs[worst] < MIN_SHOWN_AUROC:
        return f"validation AUROC {aurocs[worst]:.3f} on {worst} is below {MIN_SHOWN_AUROC:.2f}"
    bounds = {condition: metrics.get(key, {}).get("auroc_lo") for condition, metrics in val_metrics.items()}
    bounds = {condition: value for condition, value in bounds.items() if value is not None}
    if bounds:
        lowest = min(bounds, key=bounds.get)
        if bounds[lowest] <= MIN_SHOWN_AUROC_LO:
            return f"lower bound {bounds[lowest]:.3f} of the validation AUROC interval on {lowest} is not above {MIN_SHOWN_AUROC_LO:.2f}"
    return None


def input_check_rates(page_logits: np.ndarray, non_ecg_logits: np.ndarray, calibration: Mapping, threshold: float) -> dict:
    """Pass rate of ECG pages and reject rate of non-ECG images at a threshold on the calibrated probability.

    Returns {"ecg_pass_rate", "non_ecg_reject_rate", "n_ecg", "n_non_ecg"}; a rate is None
    without images of that kind.
    """
    pages = np.asarray(apply_platt(np.asarray(page_logits, dtype=np.float64), calibration), dtype=np.float64)
    non_ecg = np.asarray(apply_platt(np.asarray(non_ecg_logits, dtype=np.float64), calibration), dtype=np.float64)
    return {
        "ecg_pass_rate": float(np.mean(pages >= threshold)) if len(pages) else None,
        "non_ecg_reject_rate": float(np.mean(non_ecg < threshold)) if len(non_ecg) else None,
        "n_ecg": int(len(pages)),
        "n_non_ecg": int(len(non_ecg)),
    }


def fit_input_check(val_pages: np.ndarray, val_non_ecg: np.ndarray, test_pages: np.ndarray, test_non_ecg: np.ndarray) -> tuple[dict, dict, dict]:
    """Calibration and threshold of the input check head ("is this a full 12-lead ECG page?").

    Arguments are that head's logits: [n] for ECG pages and [m] for non-ECG images of the
    validation split, and the same for the test split (all profiles pooled).
    Returns (calibration {"a", "b"}, the ModelMeta.input_check block, the validation rates
    {"ecg_pass_rate", "non_ecg_reject_rate", "n_ecg", "n_non_ecg"}).

    The probability is Platt-scaled on the validation images; the mix of the two classes is our
    choice, so it is a score for the gate and not a real-world probability. The threshold lets at
    least INPUT_CHECK_PASS_RATE (99%) of the validation pages pass. When the classes are apart,
    it sits in the middle between that cut and the value 99% of the validation non-ECG images
    stay below, which leaves room for real pages that look a little different from rendered
    ones. The rates in the block are measured on the test images (validation when test is empty).
    """
    if len(val_pages) == 0 or len(val_non_ecg) == 0:
        raise ValueError("the input check needs validation ECG pages and non-ECG images")
    labels = np.r_[np.ones(len(val_pages)), np.zeros(len(val_non_ecg))]
    platt = fit_platt(labels, np.r_[val_pages, val_non_ecg])
    calibration = {"a": float(platt["a"]), "b": float(platt["b"])}

    def prob(logits: np.ndarray) -> np.ndarray:
        return np.asarray(apply_platt(np.asarray(logits, dtype=np.float64), calibration), dtype=np.float64)

    pages, non_ecg = np.sort(prob(val_pages)), prob(val_non_ecg)
    may_fail = int(math.floor((1.0 - INPUT_CHECK_PASS_RATE) * len(pages) + 1e-9))
    below = float(pages[may_fail - 1]) if may_fail > 0 else 0.0
    page_cut = (below + float(pages[may_fail])) / 2.0
    non_ecg_cut = float(np.quantile(non_ecg, INPUT_CHECK_PASS_RATE))
    threshold = (page_cut + non_ecg_cut) / 2.0 if non_ecg_cut < page_cut else page_cut
    threshold = float(min(max(threshold, 1e-6), 1.0 - 1e-6))

    held_out = len(test_pages) > 0 and len(test_non_ecg) > 0
    measured = input_check_rates(test_pages, test_non_ecg, calibration, threshold) if held_out else input_check_rates(val_pages, val_non_ecg, calibration, threshold)
    block = {"task": INPUT_CHECK_TASK, "threshold": threshold, **measured}
    return calibration, block, input_check_rates(val_pages, val_non_ecg, calibration, threshold)


def input_check_verdict(val_aurocs: Sequence[float | None], val_reject_rate: float | None) -> tuple[bool, str | None]:
    """(keep the input check block?, message or None) from validation numbers.

    val_aurocs: the head's validation AUROC per rendering (ECG pages against non-ECG images).
    val_reject_rate: share of validation non-ECG images below the threshold.
    The block is dropped only when the head is clearly useless: an AUROC below MIN_CHECK_AUROC
    or a reject rate below MIN_CHECK_REJECT. A reject rate below WARN_CHECK_REJECT keeps the
    block and returns a warning. A weak gate is still better than none, as long as it lets
    99% of the ECG pages pass, which the threshold guarantees on validation.
    """
    known = [float(v) for v in val_aurocs if v is not None]
    if not known or val_reject_rate is None:
        return False, "the input check has no validation AUROC or reject rate; input_check is null"
    if min(known) < MIN_CHECK_AUROC:
        return False, f"INPUT CHECK DROPPED: validation AUROC {min(known):.3f} is below {MIN_CHECK_AUROC:.2f}; input_check is null and the app cannot tell whether an image is an ECG page"
    if val_reject_rate < MIN_CHECK_REJECT:
        return False, f"INPUT CHECK DROPPED: it rejects only {val_reject_rate:.1%} of the validation non-ECG images (below {MIN_CHECK_REJECT:.0%}); input_check is null"
    if val_reject_rate < WARN_CHECK_REJECT:
        return True, f"WEAK INPUT CHECK: it rejects only {val_reject_rate:.1%} of the validation non-ECG images (below {WARN_CHECK_REJECT:.0%}); kept, but many non-ECG images will pass"
    return True, None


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
    quality_bar: bool = True,
    save_logits: bool = True,
) -> dict:
    """Run the export described in the module docstring and return the report dict.

    checkpoint: image checkpoint (best.pt). out_dir: receives model.onnx, model_meta.json, and
    export_report.json. name: model_name in the metadata (default: the config name).
    stores overrides the stores of the checkpoint config (recorded in notes and report); limit
    caps the val and test ECGs used and skips the probes; quality_bar=False shows heads whatever
    their validation AUROC. limit and quality_bar=False are for smoke tests only, and the
    metadata notes record them. save_logits writes export_logits.npz (export_logits_limitN.npz
    with a limit) next to the checkpoint: val_ecg_uid, test_ecg_uid, val_clean, val_photo,
    test_clean, test_photo, test_varied, task_keys, trained_mask. Runs on the CPU in float32.
    """
    started = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ckpt, spec = load_image_checkpoint(checkpoint, device="cpu")
    cfg = ckpt["config"]
    used_stores = [str(s) for s in stores] if stores else [str(s) for s in cfg["stores"]]
    stores_overridden = bool(stores) and used_stores != [str(s) for s in cfg["stores"]]
    data = load_data(used_stores)
    task_keys = tuple(ckpt["task_keys"])
    if task_keys != tuple(data.task_keys):
        raise ValueError("the checkpoint was trained with a different task registry")
    trained = np.asarray(ckpt["trained_mask"], dtype=bool)
    check_col = task_keys.index(INPUT_CHECK_TASK)
    predict = dict(batch_size=batch_size, num_workers=num_workers)
    notices: list[str] = []
    val_rows = limit_rows(data.split_indices("val"), limit)
    test_rows = limit_rows(data.split_indices("test"), limit)
    if len(val_rows) == 0:
        raise ValueError("the export stores have no validation ECGs; calibration needs them")

    # ---- ONNX first: a graph that cannot be exported or does not match PyTorch stops the export
    # within a minute instead of after all predictions. It stays under a temporary name until
    # the metadata is ready, so model.onnx and model_meta.json always change together.
    onnx_path, onnx_tmp = out_dir / "model.onnx", out_dir / "model.onnx.tmp"
    meta_path, meta_tmp = out_dir / "model_meta.json", out_dir / "model_meta.json.tmp"
    report_path = out_dir / "export_report.json"
    try:
        exporter = export_onnx(model, spec, onnx_tmp, opset=opset)
        onnx_check = check_onnx(model, onnx_tmp, check_images(data, test_rows if len(test_rows) else val_rows, spec, n_check), len(task_keys))
        onnx_check["exporter"] = exporter

        # ---- predictions on fixed images: val for calibration and thresholds, test for the report
        test_profiles = EXPORT_PROFILES + REPORT_PROFILES
        val_labels, test_labels = data.labels[val_rows], data.labels[test_rows]
        val_logits = {p: predict_rows(model, data, val_rows, spec, p, **predict) for p in EXPORT_PROFILES}
        test_logits = {p: predict_rows(model, data, test_rows, spec, p, **predict) for p in test_profiles}

        # ---- calibration on the pooled validation images; thresholds on one image per ECG
        n_pool = len(EXPORT_PROFILES)
        uids = data.index["ecg_uid"].to_numpy()
        val_choice, test_choice = rendering_choice(uids[val_rows], n_pool), rendering_choice(uids[test_rows], n_pool)
        calibrations, thresholds = fit_calibration(
            np.concatenate([val_labels] * n_pool, axis=0), np.concatenate([val_logits[p] for p in EXPORT_PROFILES], axis=0), trained,
            renderings=n_pool,
            threshold_labels=val_labels, threshold_logits=one_per_ecg([val_logits[p] for p in EXPORT_PROFILES], val_choice),
            test_labels=test_labels, test_logits=one_per_ecg([test_logits[p] for p in EXPORT_PROFILES], test_choice),
        )

        # ---- metrics per rendering (intervals resample patients)
        val_groups, test_groups = patient_groups(data, val_rows), patient_groups(data, test_rows)
        val_metrics = {
            f"val_{PROFILE_LABELS[p]}": task_metrics(val_labels, val_logits[p], task_keys, trained, n_boot=n_boot, groups=val_groups) for p in EXPORT_PROFILES
        }
        test_metrics = {
            f"test_{PROFILE_LABELS[p]}": task_metrics(test_labels, test_logits[p], task_keys, trained, n_boot=n_boot, groups=test_groups) for p in test_profiles
        }

        # ---- input check head: rendered pages against generated non-ECG images
        input_check, input_check_report = None, None
        if trained[check_col]:
            non_ecg_rows = {"val": spread_rows(val_rows, MAX_NON_ECG), "test": spread_rows(test_rows, MAX_NON_ECG) if len(test_rows) else test_rows}
            non_ecg = {
                "val": {p: predict_rows(model, data, non_ecg_rows["val"], spec, p, non_ecg=True, **predict)[:, check_col] for p in EXPORT_PROFILES},
                "test": {p: predict_rows(model, data, non_ecg_rows["test"], spec, p, non_ecg=True, **predict)[:, check_col] for p in test_profiles},
            }
            pages = {"val": {p: val_logits[p][:, check_col] for p in EXPORT_PROFILES}, "test": {p: test_logits[p][:, check_col] for p in test_profiles}}
            calibrations[check_col], block, val_rates = fit_input_check(
                np.concatenate([pages["val"][p] for p in EXPORT_PROFILES]), np.concatenate([non_ecg["val"][p] for p in EXPORT_PROFILES]),
                np.concatenate([pages["test"][p] for p in EXPORT_PROFILES]), np.concatenate([non_ecg["test"][p] for p in EXPORT_PROFILES]),
            )
            thresholds[check_col] = None  # a hidden head has no risk bands
            for p in EXPORT_PROFILES:
                val_metrics[f"val_{PROFILE_LABELS[p]}"][INPUT_CHECK_TASK] = input_check_metrics(pages["val"][p], non_ecg["val"][p])
            for p in test_profiles:
                test_metrics[f"test_{PROFILE_LABELS[p]}"][INPUT_CHECK_TASK] = input_check_metrics(pages["test"][p], non_ecg["test"][p])
            keep, message = input_check_verdict([val_metrics[f"val_{PROFILE_LABELS[p]}"][INPUT_CHECK_TASK]["auroc"] for p in EXPORT_PROFILES], val_rates["non_ecg_reject_rate"])
            if message:
                notices.append(message)
            by_rendering = {
                f"{split}_{PROFILE_LABELS[p]}": input_check_rates(pages[split][p], non_ecg[split][p], calibrations[check_col], block["threshold"])
                for split in ("val", "test") for p in pages[split]
            }
            varied = by_rendering.get(f"test_{PROFILE_LABELS[REPORT_PROFILES[0]]}", {})
            input_check_report = {
                "kept": keep,
                "message": message,
                "threshold": block["threshold"],
                "rates_measured_on": "test" if len(test_rows) else "val",
                "block": block,
                "val": val_rates,
                "by_rendering": by_rendering,
                "varied_test_pass_rate": varied.get("ecg_pass_rate"),
            }
            if varied.get("ecg_pass_rate") is not None and varied["ecg_pass_rate"] < 0.95:
                notices.append(
                    f"input check: only {varied['ecg_pass_rate']:.1%} of the test ECG pages with varied layouts pass the threshold; "
                    "real pages that differ from the standard layout may be rejected"
                )
            input_check = block if keep else None

        # ---- which heads may be shown
        withheld: dict[str, str] = {}
        for t, key in enumerate(task_keys):
            if not trained[t] or key == INPUT_CHECK_TASK:
                continue
            reason = quality_verdict(key, val_metrics)
            if reason is not None and (quality_bar or reason.startswith("no validation AUROC")):
                withheld[key] = reason
        if trained[check_col] and input_check is None:
            withheld[INPUT_CHECK_TASK] = "the input check block was dropped"
        for key, reason in withheld.items():
            if key != INPUT_CHECK_TASK:
                notices.append(f"WITHHELD {key}: {reason}. It is exported as not trained and the app lists it as unavailable.")

        # ---- reporting only: does the calibration hold per rendering, on val and on test
        conditions = {**{f"val_{PROFILE_LABELS[p]}": (val_labels, val_logits[p]) for p in EXPORT_PROFILES}, **{f"test_{PROFILE_LABELS[p]}": (test_labels, test_logits[p]) for p in test_profiles}}
        calibration_report: dict[str, dict] = {}
        for t, key in enumerate(task_keys):
            if not trained[t] or key == INPUT_CHECK_TASK:
                continue
            calibration_report[key] = {condition: calibration_check(y[:, t], x[:, t], calibrations[t], thresholds[t]) for condition, (y, x) in conditions.items()}
            if calibrations[t]["a"] > WARN_SLOPE:
                notices.append(f"{key}: Platt slope {calibrations[t]['a']:.1f} is above {WARN_SLOPE:g}; the raw logit of this head hardly varies")
            if key in withheld:
                continue
            for condition in (f"val_{PROFILE_LABELS[p]}" for p in EXPORT_PROFILES):
                sensitivity = calibration_report[key][condition]["sensitivity_at_low_cut"]
                if sensitivity is not None and sensitivity < WARN_LOW_CUT_SENSITIVITY:
                    notices.append(
                        f"{key}: on {condition} only {sensitivity:.1%} of the positives are at or above the low cut (the pooled cut aims at 90%); "
                        "the low band is less safe on this rendering"
                    )

        # ---- probes on the clean renderings (need every val row and a train sample)
        probes, probes_note, sample_rows, sample_logits = None, None, None, None
        probe_mask = trained.copy()
        probe_mask[check_col] = False  # the input check has no labels in the stores
        if limit is not None:
            probes_note = "probes skipped: --limit is set, and they need every validation ECG"
        elif not probe_mask.any():
            probes_note = "probes skipped: no trained head has labels"
        else:
            sample_rows = train_sample_rows(data, TRAIN_SAMPLE_ROWS, seed=0)
            sample_logits = predict_rows(model, data, sample_rows, spec, PROBE_PROFILE, **predict)
            full = np.full((len(data), len(task_keys)), np.nan, dtype=np.float32)
            full[val_rows], full[test_rows], full[sample_rows] = val_logits[PROBE_PROFILE], test_logits[PROBE_PROFILE], sample_logits
            probes = run_probes(data, full, calibrations, thresholds, probe_mask, n_boot=n_boot, max_train_rows=TRAIN_SAMPLE_ROWS, train_sample_seed=0)
            photo = np.full_like(full, np.nan)
            photo[val_rows] = val_logits["eval_photo"]
            probes["probes"]["omi_photo"] = omi_probe(data, photo, calibrations, thresholds, probe_mask, "val")
            probes["rendering"] = PROFILE_LABELS[PROBE_PROFILE]

        # ---- metadata, built and checked in memory
        positive_sources, labeled_sources = data.train_sources(positives_only=True), data.train_sources()
        negative_only = {
            key: sorted(set(labeled_sources[key]) - set(positive_sources[key]))
            for t, key in enumerate(task_keys) if trained[t] and key not in withheld and set(labeled_sources[key]) - set(positive_sources[key])
        }
        tasks: list[TaskMeta] = []
        for t, key in enumerate(task_keys):
            meta = TaskMeta.from_registry(key)
            if trained[t] and key not in withheld:
                meta.trained = True
                meta.calibration = calibrations[t]
                meta.thresholds = json_safe(thresholds[t])
                meta.metrics = json_safe({condition: metrics[key] for condition, metrics in test_metrics.items()})
                if probes is not None:
                    # Heads labeled by two or more datasets: the same test metrics per dataset.
                    by_dataset = probes["test_by_dataset"].get(key, {})
                    meta.metrics.update(json_safe({f"test_{PROFILE_LABELS[PROBE_PROFILE]}_{dataset}": m for dataset, m in by_dataset.items()}))
                meta.train_sources = ["synthetic"] if key == INPUT_CHECK_TASK else list(positive_sources.get(key, []))
            tasks.append(meta)
        model_name = name or str(cfg.get("name", "ecg-image-model"))
        summaries = {condition: summary_score(metrics, task_keys, trained) for condition, metrics in {**val_metrics, **test_metrics}.items()}
        shown_withheld = sorted(k for k in withheld if k != INPUT_CHECK_TASK and get_task(k).group in SHOWN_GROUPS)
        notes = (
            f"Image model {cfg['backbone']} at {spec.height} x {spec.width} px (grayscale), checkpoint epoch {int(ckpt['epoch'])}. "
            "Trained only on ECG pages rendered from public waveforms with randomized layouts and simulated photo effects. "
            f"Calibration (Platt scaling) was fitted on {len(val_rows)} validation ECGs, each rendered as a clean page and as a simulated photo, both images pooled. "
            "Risk thresholds and every count inside a thresholds object use one image per ECG: the clean page for about half of the ECGs and the "
            "simulated photo for the others, chosen by a fixed hash of the ECG id. So every count is a number of ECGs, and a prediction has "
            f"thresholds only with at least {MIN_BAND_PER_CLASS} positive and {MIN_BAND_PER_CLASS} negative validation ECGs. "
            f"The test block of a thresholds object applies the same thresholds to {len(test_rows)} held-out test ECGs, again one image per ECG. "
            f"Metrics named test_clean and test_photo come from these test ECGs rendered the same two ways. test_varied renders them with varied "
            "page layouts, crops and photo effects; it is reported only and was not used for calibration or thresholds. "
            + ("Metrics named test_clean_ followed by a dataset key repeat test_clean for the test ECGs of that dataset alone. " if probes is not None else "")
            + "All intervals resample patients. "
            "No real photographed or scanned ECGs were evaluated, so accuracy on real images is unknown. "
            "Training data lists the datasets that supplied positive training labels for a prediction."
            + (
                " Datasets that supplied negative labels only: " + "; ".join(f"{key} ({', '.join(names)})" for key, names in negative_only.items()) + "."
                if negative_only
                else ""
            )
            + (
                f" Withheld because the validation AUROC was below {MIN_SHOWN_AUROC:.2f} on one rendering, its interval reached {MIN_SHOWN_AUROC_LO:.2f} or lower, "
                f"or validation labels were missing: {', '.join(shown_withheld)}."
                if shown_withheld
                else ""
            )
            + (
                f" The input check threshold lets at least {INPUT_CHECK_PASS_RATE:.0%} of the rendered validation pages pass; its pass and reject rates "
                f"were measured on rendered {'test' if len(test_rows) else 'validation'} pages and generated non-ECG images, not on real photographs."
                if input_check is not None
                else " This model has no usable input check, so it cannot tell whether a pasted image is an ECG page."
            )
            + (" The stores were overridden at export: " + ", ".join(used_stores) + "." if stores_overridden else "")
            + (f" SMOKE EXPORT: validation and test were limited to {limit} ECGs each." if limit is not None else "")
            + (" SMOKE EXPORT: the quality bar for shown predictions was switched off." if not quality_bar else "")
        )
        model_meta = ModelMeta(
            model_name=model_name,
            created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            backbone=str(cfg["backbone"]),
            preprocess=spec.to_dict(),
            tasks=tasks,
            datasets=dataset_entries(data),
            notes=notes,
            input_check=json_safe(input_check),
        )
        model_meta.validate()
        meta_text = json.dumps(model_meta.to_dict(), indent=2, allow_nan=False) + "\n"
        ModelMeta.from_dict(json.loads(meta_text))  # the text must satisfy the contract it is written under
        meta_tmp.write_text(meta_text)

        # ---- raw logits next to the checkpoint (never in the web folder)
        logits_path = None
        if save_logits:
            logits_path = Path(checkpoint).with_name("export_logits.npz" if limit is None else f"export_logits_limit{int(limit)}.npz")
            arrays = {
                "val_ecg_uid": uids[val_rows].astype(str), "test_ecg_uid": uids[test_rows].astype(str),
                **{f"val_{PROFILE_LABELS[p]}": val_logits[p] for p in EXPORT_PROFILES},
                **{f"test_{PROFILE_LABELS[p]}": test_logits[p] for p in test_profiles},
                "task_keys": np.asarray(task_keys, dtype=str), "trained_mask": trained,
            }
            if sample_rows is not None:
                arrays["train_sample_ecg_uid"], arrays[f"train_sample_{PROFILE_LABELS[PROBE_PROFILE]}"] = uids[sample_rows].astype(str), sample_logits
            logits_tmp = logits_path.with_name(logits_path.name + ".tmp.npz")
            np.savez(logits_tmp, **arrays)
            os.replace(logits_tmp, logits_path)

        # ---- both files into place together
        os.replace(onnx_tmp, onnx_path)
        os.replace(meta_tmp, meta_path)
    finally:
        onnx_tmp.unlink(missing_ok=True)
        meta_tmp.unlink(missing_ok=True)

    report = json_safe(
        {
            "checkpoint": str(checkpoint),
            "model_name": model_name,
            "epoch": int(ckpt["epoch"]),
            "stores": [str(s.root) for s in data.stores],
            "stores_overridden": stores_overridden,
            "n_val": int(len(val_rows)),
            "n_test": int(len(test_rows)),
            "limit": limit,
            "quality_bar": bool(quality_bar),
            "sha256": {"onnx": sha256_file(onnx_path), "meta": sha256_file(meta_path), "checkpoint": sha256_file(checkpoint)},
            "onnx": onnx_check,
            "summary_auroc": summaries,
            "summary_is": SUMMARY_TEXT,
            "thresholds_basis": (
                "one image per ECG (clean or photo, by a fixed hash of the ECG id); counts are ECGs. "
                f"Share of ECGs that use the photo: val {float(np.mean(val_choice == 1)):.3f}"
                + (f", test {float(np.mean(test_choice == 1)):.3f}" if len(test_rows) else "")
            ),
            "notices": notices,
            "withheld": withheld,
            "negative_only_sources": negative_only,
            "calibration": {key: calibrations[t] for t, key in enumerate(task_keys) if trained[t]},
            "thresholds": {key: thresholds[t] for t, key in enumerate(task_keys) if trained[t]},
            "calibration_check": calibration_report,
            "input_check": input_check,
            "input_check_val": input_check_report["val"] if input_check_report else None,
            "input_check_report": input_check_report,
            "val": val_metrics,
            "test": test_metrics,
            "probes": probes,
            "probes_note": probes_note,
            "seconds": time.perf_counter() - started,
            "files": {"onnx": str(onnx_path), "meta": str(meta_path), "report": str(report_path), "logits": str(logits_path) if logits_path else None},
        }
    )
    report_tmp = report_path.with_name(report_path.name + ".tmp")
    report_tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace(report_tmp, report_path)
    report["task_keys"] = list(task_keys)
    report["trained_mask"] = [bool(m) for m in trained]
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="image checkpoint, for example runs/NAME/best.pt")
    ap.add_argument("--out", required=True, type=Path, help="output directory, for example runs/NAME/export (copy both files to web/model afterwards)")
    ap.add_argument("--name", default=None, help="model name written to the metadata (default: the config name)")
    ap.add_argument("--stores", nargs="+", default=None, help="signal stores (default: the stores in the checkpoint config)")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests: use at most this many val and test ECGs (skips the probes)")
    ap.add_argument("--no-quality-bar", action="store_true", help="smoke tests: show every trained head, whatever its validation AUROC")
    ap.add_argument("--no-logits", action="store_true", help="do not write export_logits.npz next to the checkpoint")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers that render the images")
    ap.add_argument("--torch-threads", type=int, default=None, help="PyTorch CPU threads (default: leave as is)")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples for the AUROC intervals (use 1000 for the final export)")
    ap.add_argument("--opset", type=int, default=OPSET, help="ONNX opset (17 or newer)")
    args = ap.parse_args(argv)
    if args.opset < 17:
        ap.error("--opset must be 17 or newer")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    report = export_model(
        args.checkpoint, args.out, args.name,
        stores=args.stores, limit=args.limit, batch_size=args.batch_size, num_workers=args.num_workers, n_boot=args.n_boot, opset=args.opset,
        quality_bar=not args.no_quality_bar, save_logits=not args.no_logits,
    )
    check = report["onnx"]
    print(f"model {report['model_name']} (epoch {report['epoch']}): {report['n_val']} val ECGs for calibration and thresholds, {report['n_test']} test ECGs")
    print(format_metrics_table(report["test"], report["task_keys"], report["trained_mask"]))
    print(f"{SUMMARY_TEXT}: " + ", ".join(f"{k} {v:.4f}" for k, v in report["summary_auroc"].items()))
    gate = report["input_check"]
    if gate:
        print(
            f"input check: threshold {gate['threshold']:.4f}, passes {gate['ecg_pass_rate']:.1%} of {gate['n_ecg']} {report['input_check_report']['rates_measured_on']} ECG pages, "
            f"rejects {gate['non_ecg_reject_rate']:.1%} of {gate['n_non_ecg']} non-ECG images"
            + (
                f"; {report['input_check_report']['varied_test_pass_rate']:.1%} of the varied test pages pass"
                if report["input_check_report"]["varied_test_pass_rate"] is not None
                else ""
            )
        )
    else:
        print("input check: none (the head was not trained or was dropped), model_meta.json has input_check null")
    if report["probes"] is not None:
        for line in summary_lines(report["probes"]):
            print(line)
        photo = report["probes"]["probes"].get("omi_photo")
        if photo is not None:
            print("OMI probe on the photo rendering: " + ("flags: " + "; ".join(photo["flags"]) if photo["flags"] else "no flag"))
    else:
        print(report["probes_note"])
    for notice in report["notices"]:
        print(f"WARNING: {notice}")
    print(
        f"ONNX check passed: max |logit difference| {check['max_abs_diff']:.2e} on {check['n_images']} real images "
        f"(limit {MAX_ONNX_DIFF:g}); opset {check['opset']}, {check['bytes'] / 1e6:.1f} MB, {check['exporter']} exporter"
    )
    files = report["files"]
    print(f"wrote {files['onnx']}, {files['meta']} and {files['report']} in {report['seconds']:.0f} s" + (f"; raw logits in {files['logits']}" if files["logits"] else ""))
    print(f"sha256 model.onnx {report['sha256']['onnx']}")


if __name__ == "__main__":
    main()
