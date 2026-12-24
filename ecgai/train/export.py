"""Export an image checkpoint for deployment: model.onnx plus model_meta.json.

Usage:
    .venv/bin/python -m ecgai.train.export --checkpoint runs/image_baseline_cpu/best.pt \
        --out runs/image_baseline_cpu/export --n-boot 1000 [--name NAME] [--turned-ecgs 300]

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
     The check is also scored on pictures it must not let pass: ECG pages turned by 90, 180 and
     270 degrees and pictures with two ECGs (up to MAX_TURNED_ECGS ECGs per split, clean page
     and photo). The threshold stays above 99% of the turned validation pages when it can, and
     the report lists the reject rate per kind of picture (input_check_report.by_kind).
  8. Probes (ecgai.train.probes) on the clean renderings: metrics per dataset, the source probe,
     the OMI probe (validation and test, also on the photo rendering) and the gap between a
     train sample and validation. Skipped when --limit is set.
  9. Build and check the metadata in memory, then move model.onnx and model_meta.json into
     place together, and write export_report.json (the numbers behind the metadata, sha256 of the
     ONNX file and of the checkpoint, warnings). The raw logits are saved next to the checkpoint
     as export_logits.npz, so calibration questions can be answered later without predicting again.

Report only (export_report.json and the printed log, never model_meta.json):
  * input_check_report.by_kind: reject rate of the input check per kind of non-ECG picture, for
    turned pages and for pictures with two ECGs, on validation and on test.
  * omi_by_acute_mi: the OMI head among ECGs with an acute MI diagnosis and against ECGs
    without one, and what each OMI band holds (omi_by_acute_mi).
  * af_outside_definition: how often the new AF heads put ECGs that are already in atrial
    fibrillation or flutter, and paced ECGs, in their high band (high_band_share).
  * low_cut_intervals: exact binomial intervals for the sensitivity at the low cut and for the
    share of positives in the low band of the clinical targets (low_cut_intervals).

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

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.stats import beta
from torch import nn
from torch.utils.data import Dataset

from ecgai.data.cards import CARDS
from ecgai.meta import INPUT_NAME, OUTPUT_NAME, ModelMeta, TaskMeta
from ecgai.preprocess import ROTATIONS, PreprocessSpec, model_input, to_gray
from ecgai.render import PROFILES, render_non_ecg, render_page, render_training_image, sample_params
from ecgai.render.augment import Rand
from ecgai.render.negatives import NON_ECG_KINDS, NON_ECG_WEIGHTS
from ecgai.render.renderer import apply_min_long_side, finish_image
from ecgai.tasks import INPUT_CHECK_TASK, get_task
from ecgai.train.calibration import MIN_PER_CLASS, apply_platt, fit_platt
from ecgai.train.common import CombinedData, json_safe, load_data
from ecgai.train.dataset import EVAL_SEED, NON_ECG_STREAM, RENDER_TRIES, RETRY_STREAM, ECGImageDataset, ecg_keys, limit_rows, make_loader, spread_rows
from ecgai.train.evaluate import PROFILE_LABELS, SUMMARY_TEXT, format_metrics_table, input_check_metrics, load_image_checkpoint, patient_groups, predict_rows, task_metrics
from ecgai.train.metrics import BANDS, MIN_BAND_PER_CLASS, band_counts, binary_metrics, bootstrap_auroc_ci, labeled_pairs, operating_thresholds, summary_score, thresholds_on_split
from ecgai.train.probes import OMI_REFERENCE_DATASET, OMI_TASK, TRAIN_SAMPLE_ROWS, omi_probe, run_probes, summary_lines, train_sample_rows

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

# Pictures the input check must not let pass although they show ECG traces: a page turned by a
# quarter or half turn (clockwise, as the Rotate button of the page turns it) and two ECGs in one
# picture. PICTURE_KINDS names every kind of picture InputCheckPictures can draw.
TURNS: tuple[int, ...] = tuple(d for d in ROTATIONS if d != 0)
TWO_ECG_LAYOUTS: tuple[str, ...] = ("stacked", "side_by_side")
UPRIGHT_KIND = "upright"
NON_ECG_KIND = "non_ecg"
TURNED_KINDS: tuple[str, ...] = tuple(f"turned_{d}" for d in TURNS)
TWO_ECG_KINDS: tuple[str, ...] = tuple(f"two_ecg_{layout}" for layout in TWO_ECG_LAYOUTS)
PICTURE_KINDS: tuple[str, ...] = (UPRIGHT_KIND,) + TURNED_KINDS + TWO_ECG_KINDS + (NON_ECG_KIND,)
# ECGs per split behind the turned pages and the two-ECG pictures of the export. Each ECG is drawn
# as a clean page and as a photo, so every kind has twice this many pictures per split. These
# are the only pictures the export scores beyond its usual ones: five per ECG and rendering.
# 300 ECGs per split are 6,000 pictures, about 5 minutes on 2 CPU threads.
MAX_TURNED_ECGS = 300
# Extra seed word of a two-ECG picture (1 and 2 are taken by ecgai.train.dataset).
TWO_ECG_STREAM = 3
# Warn when the input check rejects less than this share of a kind of turned page or two-ECG
# picture on validation.
WARN_WRONG_REJECT = 0.95
# The cohort and the label behind omi_by_acute_mi: the angiography cohort labels both.
ACUTE_MI_TASK = "acute_mi"
# The heads of af_outside_definition: the risk heads, and the rhythm labels they are not defined for.
AF_RISK_TASKS: tuple[str, ...] = ("af_risk_1y", "af_risk_5y")
OUTSIDE_AF_DEFINITION: tuple[str, ...] = ("afib_flutter", "paced")
BINOMIAL_LEVEL = 0.95  # two-sided level of the exact binomial intervals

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


def fit_input_check(
    val_pages: np.ndarray,
    val_non_ecg: np.ndarray,
    test_pages: np.ndarray,
    test_non_ecg: np.ndarray,
    val_other_negatives: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict, dict, dict]:
    """Calibration and threshold of the input check head ("is this a full 12-lead ECG page?").

    Arguments are that head's logits: [n] for ECG pages and [m] for non-ECG images of the
    validation split, and the same for the test split (all profiles pooled).
    val_other_negatives: optional {name: logits [k]} of further validation pictures that must
        not pass, for example ECG pages turned by 90, 180 and 270 degrees. They only move the
        threshold (below). They enter neither the calibration nor the rates, so the block keeps
        its meaning: ECG pages against generated non-ECG images.
    Returns (calibration {"a", "b"}, the ModelMeta.input_check block, the validation rates
    {"ecg_pass_rate", "non_ecg_reject_rate", "n_ecg", "n_non_ecg"}).

    The probability is Platt-scaled on the validation images; the mix of the two classes is our
    choice, so it is a score for the gate and not a real-world probability. The threshold lets at
    least INPUT_CHECK_PASS_RATE (99%) of the validation pages pass. Every group of validation
    negatives (the non-ECG images and each entry of val_other_negatives) has a value that 99% of
    its pictures stay below. When the highest of these values is below the cut of the pages, the
    threshold sits in the middle between the two, which leaves room for real pages that look a
    little different from rendered ones and still rejects 99% of every group. Otherwise it is
    the cut of the pages. The rates in the block are measured on the test images (validation
    when test is empty).
    """
    if len(val_pages) == 0 or len(val_non_ecg) == 0:
        raise ValueError("the input check needs validation ECG pages and non-ECG images")
    labels = np.r_[np.ones(len(val_pages)), np.zeros(len(val_non_ecg))]
    platt = fit_platt(labels, np.r_[val_pages, val_non_ecg])
    calibration = {"a": float(platt["a"]), "b": float(platt["b"])}

    def prob(logits: np.ndarray) -> np.ndarray:
        return np.asarray(apply_platt(np.asarray(logits, dtype=np.float64), calibration), dtype=np.float64)

    pages = np.sort(prob(val_pages))
    may_fail = int(math.floor((1.0 - INPUT_CHECK_PASS_RATE) * len(pages) + 1e-9))
    below = float(pages[may_fail - 1]) if may_fail > 0 else 0.0
    page_cut = (below + float(pages[may_fail])) / 2.0
    negatives = [val_non_ecg] + [group for group in (val_other_negatives or {}).values() if len(group)]
    negative_cut = max(float(np.quantile(prob(group), INPUT_CHECK_PASS_RATE)) for group in negatives)
    threshold = (page_cut + negative_cut) / 2.0 if negative_cut < page_cut else page_cut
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


# ---- pictures that must not pass the input check ---------------------------------------------


def non_ecg_kind(rng: np.random.Generator) -> str:
    """The kind of non-ECG image a generator in this state makes ecgai.render.render_non_ecg draw.

    One of ecgai.render.NON_ECG_KINDS. It repeats the first two steps of render_non_ecg (four
    seeds, then the weighted pick with the first of them), which that function runs whether or
    not a kind is named. tests/test_refit_and_report.py compares it with the picture that comes
    out, so a change over there cannot go unnoticed. The generator is advanced: pass a fresh
    one in the state the picture was drawn from.
    """
    seeds = rng.integers(0, 2**63 - 1, size=4)
    return Rand(np.random.default_rng(int(seeds[0]))).pick(NON_ECG_KINDS, NON_ECG_WEIGHTS)


def two_ecg_picture(sig_a: np.ndarray, sig_b: np.ndarray, rng: np.random.Generator, profile: str, layout: str, min_long_side: int | None = None) -> np.ndarray:
    """Two different ECG pages in one picture: RGB uint8 [H, W, 3], the size varies.

    sig_a, sig_b: float32 [12, 2500] millivolts, two recordings. layout: "stacked" (the page of
    sig_a above the page of sig_b) or "side_by_side" (the page of sig_a left of the other).
    Each page is drawn like a page of the profile with a style of its own, by the calls of
    ecgai.render.render_training_image (sample_params, apply_min_long_side, render_page). The
    second page is resized to the width (stacked) or the height (side by side) of the first, a
    white gap of 0 to 3% of the first page may lie between them, and the photo effects of the
    first page's style are then applied to the whole picture (finish_image). So a photo shows
    one sheet or one screen with two ECGs, as in a serial comparison view.
    Deterministic for a given rng state.
    """
    if layout not in TWO_ECG_LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}, expected one of {TWO_ECG_LAYOUTS}")
    if profile not in PROFILES:
        raise ValueError(f"unknown render profile {profile!r}, expected one of {PROFILES}")
    seeds = rng.integers(0, 2**63 - 1, size=6)
    styles, pages = [], []
    for k, sig in enumerate((sig_a, sig_b)):
        params = sample_params(np.random.default_rng(int(seeds[k])), profile)
        if min_long_side:
            apply_min_long_side(params, int(min_long_side))
        styles.append(params)
        pages.append(render_page(sig, params, np.random.default_rng(int(seeds[2 + k]))))
    first, second = pages
    gap_share = float(np.random.default_rng(int(seeds[4])).uniform(0.0, 0.03))
    if layout == "stacked":
        width = first.shape[1]
        height = max(1, int(round(second.shape[0] * width / second.shape[1])))
        second = cv2.resize(second, (width, height), interpolation=cv2.INTER_AREA if width < second.shape[1] else cv2.INTER_LINEAR)
        gap = np.full((int(gap_share * first.shape[0]), width, 3), 255, dtype=np.uint8)
        picture = np.concatenate([first, gap, second], axis=0)
    else:
        height = first.shape[0]
        width = max(1, int(round(second.shape[1] * height / second.shape[0])))
        second = cv2.resize(second, (width, height), interpolation=cv2.INTER_AREA if height < second.shape[0] else cv2.INTER_LINEAR)
        gap = np.full((height, int(gap_share * first.shape[1]), 3), 255, dtype=np.uint8)
        picture = np.concatenate([first, gap, second], axis=1)
    return finish_image(np.ascontiguousarray(picture), styles[0], np.random.default_rng(int(seeds[5])), min_long_side)


class InputCheckPictures(Dataset):
    """Pictures that test or teach the input check, several per ECG, as model inputs.

    data:     the combined signal stores.
    rows:     int row positions into data, one per item.
    spec:     the preprocess contract.
    profile:  render profile of every item, or one profile per item (ecgai.render.PROFILES).
    kinds:    the pictures of an item, in this order. Each is one of PICTURE_KINDS:
                "upright"                 the ECG page as drawn (the only kind that should pass)
                "turned_90", "turned_180", "turned_270"
                                          the same page turned clockwise by that many degrees, the
                                          way ecgai.preprocess turns a picture for the Rotate button
                "two_ecg_stacked", "two_ecg_side_by_side"
                                          two_ecg_picture of this ECG and its partner
                "non_ecg"                 ecgai.render.render_non_ecg with the recording of this
                                          ECG. The kind may be repeated; every repeat is another picture.
    seed:     base seed. With EVAL_SEED (the default) the page is the fixed evaluation page of
              the ECG, the picture ECGImageDataset draws with epoch None.
    partners: row positions [len(rows)] of the second ECG of the two-ECG pictures. Default: the
              next row of rows (the first for the last), so the two pages differ whenever rows
              holds more than one ECG.

    Every picture goes through ecgai.preprocess.model_input (gray, letterbox, normalize), the
    function the server uses, so the model sees what it sees in the app.

    Randomness: one generator per picture, a pure function of the seed and the ecg_uid.
        page                   default_rng([seed, key])
        two-ECG picture        default_rng([seed, key, TWO_ECG_STREAM, index of the layout])
        i-th non-ECG picture   default_rng([seed, key, NON_ECG_STREAM, i])
    A render that raises is repeated with [..., RETRY_STREAM, attempt] appended, up to
    RENDER_TRIES attempts, as in ECGImageDataset.

    Item: (images float32 [len(kinds), 1, H, W], row position int).
    """

    def __init__(
        self,
        data: CombinedData,
        rows: np.ndarray,
        spec: PreprocessSpec,
        profile: str | Sequence[str],
        kinds: Sequence[str],
        seed: int = EVAL_SEED,
        partners: np.ndarray | None = None,
    ) -> None:
        self.data = data
        self.rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if len(self.rows) and (self.rows.min() < 0 or self.rows.max() >= len(data)):
            raise ValueError("rows hold positions outside the data")
        self.spec = spec
        self.profiles = [str(profile)] * len(self.rows) if isinstance(profile, str) else [str(p) for p in profile]
        unknown = sorted(set(self.profiles) - set(PROFILES))
        if unknown or len(self.profiles) != len(self.rows):
            raise ValueError(f"profile must be one of {PROFILES}, or one of them per row; got {unknown or len(self.profiles)}")
        self.kinds = tuple(str(k) for k in kinds)
        unknown = sorted(set(self.kinds) - set(PICTURE_KINDS))
        if unknown or not self.kinds:
            raise ValueError(f"kinds must be taken from {PICTURE_KINDS}, got {unknown or 'none'}")
        if int(seed) < 0:
            raise ValueError("seed must not be negative")
        self.seed = int(seed)
        self.partners = np.roll(self.rows, -1) if partners is None else np.asarray(partners, dtype=np.int64).reshape(-1)
        if self.partners.shape != self.rows.shape:
            raise ValueError(f"partners has {self.partners.shape[0]} entries, expected one per row ({len(self.rows)})")
        self._keys = ecg_keys(data.index["ecg_uid"].to_numpy()[self.rows]) if len(self.rows) else np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def min_long_side(self) -> int:
        """Smallest long side of every rendered picture: the longer side of the model input."""
        return max(int(self.spec.height), int(self.spec.width))

    def _rng(self, j: int, attempt: int, *stream: int) -> np.random.Generator:
        words = [self.seed, int(self._keys[j]), *stream]
        return np.random.default_rng(words if attempt == 0 else [*words, RETRY_STREAM, int(attempt)])

    def pictures(self, j: int, attempt: int = 0) -> list[tuple[np.ndarray, int]]:
        """The pictures of item j before preprocessing: (uint8 picture, gray or RGB, degrees to turn it), one per kind."""
        sig = self.data.signal_mv(int(self.rows[j]))
        profile, size = self.profiles[j], self.min_long_side
        page: np.ndarray | None = None
        out: list[tuple[np.ndarray, int]] = []
        n_non_ecg = 0
        for kind in self.kinds:
            if kind == UPRIGHT_KIND or kind in TURNED_KINDS:
                if page is None:
                    page = to_gray(render_training_image(sig, self._rng(j, attempt), profile, min_long_side=size))
                out.append((page, 0 if kind == UPRIGHT_KIND else TURNS[TURNED_KINDS.index(kind)]))
            elif kind in TWO_ECG_KINDS:
                layout = TWO_ECG_KINDS.index(kind)
                other = self.data.signal_mv(int(self.partners[j]))
                out.append((two_ecg_picture(sig, other, self._rng(j, attempt, TWO_ECG_STREAM, layout), profile, TWO_ECG_LAYOUTS[layout], min_long_side=size), 0))
            else:
                out.append((render_non_ecg(self._rng(j, attempt, NON_ECG_STREAM, n_non_ecg), profile, min_long_side=size, sig_mv=sig), 0))
                n_non_ecg += 1
        return out

    def __getitem__(self, j: int) -> tuple[torch.Tensor, int]:
        error: Exception | None = None
        for attempt in range(RENDER_TRIES):
            try:
                images = [model_input(picture, self.spec, rotate=degrees).tensor[0] for picture, degrees in self.pictures(j, attempt)]
                return torch.from_numpy(np.stack(images)), int(self.rows[j])
            except Exception as caught:  # noqa: BLE001 - one bad picture must not end a long run
                error = caught
                warnings.warn(
                    f"drawing the input check pictures of ECG {self.data.index['ecg_uid'].iloc[int(self.rows[j])]} (profile {self.profiles[j]}) "
                    f"failed on attempt {attempt + 1} of {RENDER_TRIES}: {caught!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        raise RuntimeError(f"drawing failed {RENDER_TRIES} times for ECG {self.data.index['ecg_uid'].iloc[int(self.rows[j])]} (row {int(self.rows[j])}, profile {self.profiles[j]}); last error: {error!r}") from error


@torch.inference_mode()
def predict_pictures(model: nn.Module, dataset: InputCheckPictures, *, batch_size: int = 64, num_workers: int = 0, features: bool = False) -> np.ndarray:
    """The model output for every picture of an InputCheckPictures: float32 [items, kinds, T].

    features=True returns the pooled backbone features instead, [items, kinds, feature_dim]
    (model.features, the input of the linear head; scripts/refit_input_check.py fits on them).
    batch_size counts pictures. The model is put in eval mode and run on its own device.
    """
    model.eval()
    device = next(model.parameters()).device
    n_kinds = len(dataset.kinds)
    loader = make_loader(dataset, max(1, int(batch_size) // n_kinds), num_workers)
    out = []
    for x, _ in loader:
        x = x.reshape(-1, *x.shape[2:]).to(device)
        y = model.features(x) if features else model(x)
        out.append(y.float().cpu().numpy().reshape(-1, n_kinds, y.shape[-1]))
    if not out:
        width = int(model.feature_dim) if features else len(dataset.data.task_keys)
        return np.zeros((0, n_kinds, width), dtype=np.float32)
    return np.concatenate(out, axis=0)


def wrong_picture_logits(
    model: nn.Module, data: CombinedData, rows: np.ndarray, spec: PreprocessSpec, profile: str, column: int, *, batch_size: int = 64, num_workers: int = 0
) -> dict[str, np.ndarray]:
    """One head's logits on the turned pages and the two-ECG pictures of the given rows.

    Returns {kind: float32 [len(rows)]} for the kinds of TURNED_KINDS and TWO_ECG_KINDS, drawn
    with evaluation randomness in the given profile. The turned pages are the fixed evaluation
    pages of these ECGs, turned.
    """
    kinds = TURNED_KINDS + TWO_ECG_KINDS
    logits = predict_pictures(model, InputCheckPictures(data, rows, spec, profile, kinds), batch_size=batch_size, num_workers=num_workers)
    return {kind: logits[:, k, column] for k, kind in enumerate(kinds)}


@torch.inference_mode()
def predict_non_ecg(model: nn.Module, data: CombinedData, rows: np.ndarray, spec: PreprocessSpec, profile: str, *, batch_size: int = 64, num_workers: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Logits and kinds of the fixed non-ECG evaluation images of the given rows.

    The same images as ecgai.train.evaluate.predict_rows(..., non_ecg=True): one per row, drawn
    with evaluation randomness in the given profile.
    Returns (logits float32 [len(rows), T], kinds str [len(rows)], each one of
    ecgai.render.NON_ECG_KINDS). The kind is read from the generator that drew the image
    (non_ecg_kind), also when a failed render was repeated with another generator.
    """
    model.eval()
    device = next(model.parameters()).device
    dataset = ECGImageDataset(data, rows, spec, profile=profile, seed=EVAL_SEED, epoch=None, non_ecg=np.ones(len(rows), dtype=bool))
    out, attempts = [], []
    for x, _, _, _, retries in make_loader(dataset, batch_size, num_workers):
        out.append(model(x.to(device)).float().cpu().numpy())
        attempts.append(np.asarray(retries, dtype=np.int64))
    if not out:
        return np.zeros((0, data.labels.shape[1]), dtype=np.float32), np.zeros(0, dtype=str)
    kinds = [non_ecg_kind(dataset.non_ecg_rng(j, int(attempt))) for j, attempt in enumerate(np.concatenate(attempts))]
    return np.concatenate(out, axis=0), np.asarray(kinds, dtype=str)


def reject_rate(logits: np.ndarray, calibration: Mapping, threshold: float) -> dict:
    """How many pictures the input check rejects: {"n", "n_rejected", "reject_rate"}.

    logits: the input check head's logits [n]. A picture is rejected when its calibrated
    probability is below the threshold. reject_rate is None without pictures.
    """
    prob = np.asarray(apply_platt(np.asarray(logits, dtype=np.float64).reshape(-1), calibration), dtype=np.float64)
    n, n_rejected = int(prob.size), int(np.sum(prob < threshold))
    return {"n": n, "n_rejected": n_rejected, "reject_rate": n_rejected / n if n else None}


def input_check_by_kind(
    non_ecg_logits: Mapping[str, np.ndarray],
    non_ecg_kinds: Mapping[str, np.ndarray],
    wrong_logits: Mapping[str, Mapping[str, np.ndarray]],
    calibration: Mapping,
    threshold: float,
) -> dict:
    """Reject rates of the input check per kind of picture that must not pass (one split).

    non_ecg_logits: {rendering: logits [m]} of the generated non-ECG images (the images behind
        the non_ecg_reject_rate of the input check block); non_ecg_kinds: {rendering: kinds
        str [m]}, each one of ecgai.render.NON_ECG_KINDS.
    wrong_logits: {rendering: {kind: logits [k]}} of the turned pages and two-ECG pictures
        (wrong_picture_logits).
    Returns {
        "non_ecg": {kind: {"n", "n_rejected", "reject_rate"}} for every kind of NON_ECG_KINDS,
            all renderings pooled (reject_rate None for a kind without images),
        "non_ecg_all": the same three numbers over all non-ECG images,
        "turned": {"turned_90": {"n", "n_rejected", "reject_rate", "by_rendering": {rendering:
            {"n", "n_rejected", "reject_rate"}}}, "turned_180": ..., "turned_270": ...},
        "two_ecg": {"two_ecg_stacked": the same shape, "two_ecg_side_by_side": ...},
    }
    """
    logits = np.concatenate([np.asarray(non_ecg_logits[r], dtype=np.float64).reshape(-1) for r in non_ecg_logits]) if non_ecg_logits else np.zeros(0)
    kinds = np.concatenate([np.asarray(non_ecg_kinds[r], dtype=str).reshape(-1) for r in non_ecg_logits]) if non_ecg_logits else np.zeros(0, dtype=str)
    if logits.shape != kinds.shape:
        raise ValueError(f"{logits.shape[0]} non-ECG logits but {kinds.shape[0]} kinds")
    unknown = sorted(set(kinds.tolist()) - set(NON_ECG_KINDS))
    if unknown:
        raise ValueError(f"unknown kinds of non-ECG image: {unknown}")

    def wrong(kind: str) -> dict:
        per_rendering = {r: np.asarray(by_kind[kind], dtype=np.float64).reshape(-1) for r, by_kind in wrong_logits.items() if kind in by_kind}
        pooled = np.concatenate(list(per_rendering.values())) if per_rendering else np.zeros(0)
        return {**reject_rate(pooled, calibration, threshold), "by_rendering": {r: reject_rate(x, calibration, threshold) for r, x in per_rendering.items()}}

    return {
        "non_ecg": {kind: reject_rate(logits[kinds == kind], calibration, threshold) for kind in NON_ECG_KINDS},
        "non_ecg_all": reject_rate(logits, calibration, threshold),
        "turned": {kind: wrong(kind) for kind in TURNED_KINDS},
        "two_ecg": {kind: wrong(kind) for kind in TWO_ECG_KINDS},
    }


# ---- report only: OMI by acute MI, the new AF heads outside their definition, exact intervals --


def binomial_interval(k: int, n: int, level: float = BINOMIAL_LEVEL) -> tuple[float | None, float | None]:
    """Exact (Clopper-Pearson) two-sided interval for a share of k out of n: (lo, hi).

    lo is 0 when k is 0 and hi is 1 when k equals n. (None, None) when n is 0.
    Example: 3 of 489 gives (0.0013, 0.0178) at the default level of 95%.
    """
    k, n = int(k), int(n)
    if n < 0 or not 0 <= k <= max(n, 0):
        raise ValueError(f"k must lie between 0 and n, got k = {k}, n = {n}")
    if not 0.0 < float(level) < 1.0:
        raise ValueError("level must lie between 0 and 1")
    if n == 0:
        return None, None
    tail = (1.0 - float(level)) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return lo, hi


def share_with_interval(k: int, n: int, level: float = BINOMIAL_LEVEL) -> dict:
    """{"k", "n", "share", "lo", "hi"}: k of n with its exact binomial interval (None values when n is 0)."""
    lo, hi = binomial_interval(k, n, level)
    return {"k": int(k), "n": int(n), "share": int(k) / int(n) if int(n) else None, "lo": lo, "hi": hi}


def low_cut_intervals(thresholds: Mapping | None, level: float = BINOMIAL_LEVEL) -> dict | None:
    """Exact intervals for what the low cut of one head does, from the counts of its thresholds object.

    thresholds: ecgai.train.metrics.operating_thresholds with its "test" block. Counts are ECGs.
    Returns None without thresholds. Otherwise {"val": entry, "test": entry or None} with entry = {
        "sensitivity_at_low_cut":  share_with_interval(positives at or above the low cut, all positives),
        "low_band_positive_share": share_with_interval(positives in the low band, ECGs in the low band),
    }
    The low cut is the lower of the two thresholds, so the positives below it are the positives
    of the low band. The validation numbers are in-sample (the cut was chosen there); the test
    numbers are held out.
    """
    if not thresholds:
        return None

    def entry(block: Mapping | None) -> dict | None:
        if not block or not block.get("bands"):
            return None
        low, n_pos = block["bands"]["low"], int(block["n_pos"])
        return {
            "sensitivity_at_low_cut": share_with_interval(n_pos - int(low["n_pos"]), n_pos, level),
            "low_band_positive_share": share_with_interval(int(low["n_pos"]), int(low["n"]), level),
        }

    return {"val": entry(thresholds), "test": entry(thresholds.get("test"))}


def omi_by_acute_mi(
    omi: np.ndarray,
    acute_mi: np.ndarray,
    logits: np.ndarray,
    groups: np.ndarray | None = None,
    band_prob: np.ndarray | None = None,
    thresholds: Mapping | None = None,
    n_boot: int = 200,
    seed: int = 0,
) -> dict | None:
    """The OMI head among ECGs with an acute MI diagnosis and against ECGs without one (one split).

    omi, acute_mi: labels [n] (1.0, 0.0, NaN) of the OMI head and of the acute MI diagnosis for
        the same ECGs. Only ECGs that carry both labels are used (the angiography cohort).
    logits: the OMI head's logits [n] on one rendering (any score that rises with OMI works).
    groups: patient ids [n]; with them the intervals resample patients (bootstrap_auroc_ci).
    band_prob, thresholds: the calibrated OMI probability [n] on ONE image per ECG and the OMI
        thresholds object. With both, "bands" is filled.
    Returns None when no ECG carries both labels. Otherwise {
        "n", "n_omi", "n_acute_mi": ECGs with both labels, OMI among them, acute MI among them,
        "n_omi_without_acute_mi": OMI ECGs without an acute MI diagnosis (0 in the Chongqing data),
        "within_acute_mi":     OMI against the other ECGs with an acute MI diagnosis,
        "against_no_acute_mi": OMI against the ECGs without an acute MI diagnosis,
            each {"auroc", "auroc_lo", "auroc_hi", "n", "n_pos"} (None where undefined),
        "bands": {"low": {"n", "n_omi", "n_acute_mi"}, "intermediate": ..., "high": ...} or None,
    }
    An OMI head can score well on the whole cohort by telling acute MI from no acute MI. The first
    AUROC shows how it does where that is no help: every ECG there has an acute MI.
    """
    omi = np.asarray(omi, dtype=np.float64).reshape(-1)
    acute_mi = np.asarray(acute_mi, dtype=np.float64).reshape(-1)
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    if not omi.shape == acute_mi.shape == logits.shape:
        raise ValueError("omi, acute_mi and logits must have one entry per ECG")
    both = ~np.isnan(omi) & ~np.isnan(acute_mi)
    if not both.any():
        return None
    patients = None if groups is None else np.asarray(groups).reshape(-1)

    def auroc(sel: np.ndarray) -> dict:
        m = binary_metrics(omi[sel], logits[sel])
        lo, hi = bootstrap_auroc_ci(omi[sel], logits[sel], n_boot=n_boot, seed=seed, groups=None if patients is None else patients[sel])
        return {"auroc": m["auroc"], "auroc_lo": lo, "auroc_hi": hi, "n": m["n"], "n_pos": m["n_pos"]}

    bands = None
    if band_prob is not None and thresholds:
        prob = np.asarray(band_prob, dtype=np.float64).reshape(-1)
        by_omi, by_acute = band_counts(omi[both], prob[both], thresholds), band_counts(acute_mi[both], prob[both], thresholds)
        bands = {band: {"n": by_omi[band]["n"], "n_omi": by_omi[band]["n_pos"], "n_acute_mi": by_acute[band]["n_pos"]} for band in BANDS}
    return {
        "n": int(both.sum()),
        "n_omi": int((omi[both] == 1.0).sum()),
        "n_acute_mi": int((acute_mi[both] == 1.0).sum()),
        "n_omi_without_acute_mi": int(((omi == 1.0) & (acute_mi == 0.0)).sum()),
        "within_acute_mi": auroc(both & (acute_mi == 1.0)),
        "against_no_acute_mi": auroc(both & ((omi == 1.0) | (acute_mi == 0.0))),
        "bands": bands,
    }


def high_band_share(logits: np.ndarray, calibration: Mapping, thresholds: Mapping | None) -> dict:
    """How many ECGs one head puts in its high band: {"n", "n_high", "high_share", "median_probability"}.

    logits: the head's logits [n] for the ECGs in question. n_high and high_share are None when
    the head has no thresholds; high_share and median_probability are None without ECGs.
    """
    prob = np.asarray(apply_platt(np.asarray(logits, dtype=np.float64).reshape(-1), calibration), dtype=np.float64)
    n = int(prob.size)
    n_high = band_counts(np.zeros(n), prob, thresholds)["high"]["n"] if thresholds else None
    return {
        "n": n,
        "n_high": n_high,
        "high_share": n_high / n if n and n_high is not None else None,
        "median_probability": float(np.median(prob)) if n else None,
    }


def af_outside_definition(
    labels: np.ndarray, logits: Mapping[str, np.ndarray], calibrations: Sequence[Mapping | None], thresholds: Sequence[Mapping | None], task_keys: Sequence[str], trained: Sequence[bool]
) -> dict:
    """The new AF heads on ECGs they are not defined for: already in AF or flutter, or paced (one split).

    labels: [n, T] of the split. logits: {rendering: [n, T]}. calibrations, thresholds: per task.
    Returns {group: {head: {rendering: high_band_share}}} with group "afib_flutter" (ECGs
    labeled with atrial fibrillation or flutter as the current rhythm) and "paced" (ECGs labeled
    paced), and head "af_risk_1y" and "af_risk_5y". Heads that were not trained and groups
    whose label is not in the task list are left out.
    The risk heads are defined for sinus rhythm ECGs only; a high band there says nothing.
    """
    keys = list(task_keys)
    out: dict[str, dict] = {}
    for group in OUTSIDE_AF_DEFINITION:
        if group not in keys:
            continue
        member = np.asarray(labels)[:, keys.index(group)] == 1.0
        heads = {}
        for head in AF_RISK_TASKS:
            if head not in keys or not trained[keys.index(head)] or calibrations[keys.index(head)] is None:
                continue
            t = keys.index(head)
            heads[head] = {rendering: high_band_share(np.asarray(x)[member, t], calibrations[t], thresholds[t]) for rendering, x in logits.items()}
        if heads:
            out[group] = heads
    return out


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
    turned_ecgs: int = MAX_TURNED_ECGS,
) -> dict:
    """Run the export described in the module docstring and return the report dict.

    checkpoint: image checkpoint (best.pt). out_dir: receives model.onnx, model_meta.json, and
    export_report.json. name: model_name in the metadata (default: the config name).
    stores overrides the stores of the checkpoint config (recorded in notes and report); limit
    caps the val and test ECGs used and skips the probes; quality_bar=False shows heads whatever
    their validation AUROC. limit and quality_bar=False are for smoke tests only, and the
    metadata notes record them. save_logits writes export_logits.npz (export_logits_limitN.npz
    with a limit) next to the checkpoint: val_ecg_uid, test_ecg_uid, val_clean, val_photo,
    test_clean, test_photo, test_varied, task_keys, trained_mask. turned_ecgs is the number of
    ECGs per split behind the turned pages and two-ECG pictures of the input check (five more
    pictures per ECG and rendering; they are the only extra pictures the report needs).
    Runs on the CPU in float32.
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
    if int(turned_ecgs) < 1:
        raise ValueError("turned_ecgs must be at least 1")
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

        # ---- input check head: rendered pages against generated non-ECG images, and against
        # pictures with ECG traces that must not pass (turned pages, two ECGs in one picture)
        input_check, input_check_report = None, None
        if trained[check_col]:
            non_ecg_rows = {"val": spread_rows(val_rows, MAX_NON_ECG), "test": spread_rows(test_rows, MAX_NON_ECG) if len(test_rows) else test_rows}
            split_profiles = {"val": EXPORT_PROFILES, "test": test_profiles}
            non_ecg: dict[str, dict[str, np.ndarray]] = {"val": {}, "test": {}}
            non_ecg_kinds: dict[str, dict[str, np.ndarray]] = {"val": {}, "test": {}}
            for split, profiles in split_profiles.items():
                for p in profiles:
                    non_ecg_logits, non_ecg_kinds[split][p] = predict_non_ecg(model, data, non_ecg_rows[split], spec, p, **predict)
                    non_ecg[split][p] = non_ecg_logits[:, check_col]
            wrong_rows = {"val": spread_rows(val_rows, int(turned_ecgs)), "test": spread_rows(test_rows, int(turned_ecgs)) if len(test_rows) else test_rows}
            wrong = {split: {p: wrong_picture_logits(model, data, wrong_rows[split], spec, p, check_col, **predict) for p in EXPORT_PROFILES} for split in ("val", "test")}
            pages = {"val": {p: val_logits[p][:, check_col] for p in EXPORT_PROFILES}, "test": {p: test_logits[p][:, check_col] for p in test_profiles}}
            calibrations[check_col], block, val_rates = fit_input_check(
                np.concatenate([pages["val"][p] for p in EXPORT_PROFILES]), np.concatenate([non_ecg["val"][p] for p in EXPORT_PROFILES]),
                np.concatenate([pages["test"][p] for p in EXPORT_PROFILES]), np.concatenate([non_ecg["test"][p] for p in EXPORT_PROFILES]),
                val_other_negatives={kind: np.concatenate([wrong["val"][p][kind] for p in EXPORT_PROFILES]) for kind in TURNED_KINDS},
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
            # Per kind, on the two renderings behind the block (the non-ECG images of by_kind are
            # exactly the images behind non_ecg_reject_rate, so the kinds add up to that rate).
            by_kind = {
                split: input_check_by_kind(
                    {PROFILE_LABELS[p]: non_ecg[split][p] for p in EXPORT_PROFILES}, {PROFILE_LABELS[p]: non_ecg_kinds[split][p] for p in EXPORT_PROFILES},
                    {PROFILE_LABELS[p]: wrong[split][p] for p in EXPORT_PROFILES}, calibrations[check_col], block["threshold"],
                )
                for split in ("val", "test")
            }
            by_kind["n_ecgs_turned_and_two_ecg"] = {split: int(len(wrong_rows[split])) for split in ("val", "test")}
            by_kind["renderings"] = [PROFILE_LABELS[p] for p in EXPORT_PROFILES]
            by_kind["how_to_read"] = (
                "Share of pictures below the input check threshold, per kind, on rendered pictures only. non_ecg: the generated non-ECG "
                "images behind non_ecg_reject_rate, by kind (ecgai.render.NON_ECG_KINDS), clean and photo rendering pooled. turned: the "
                "evaluation page of an ECG turned clockwise by 90, 180 or 270 degrees. two_ecg: two ECG pages in one picture, one above "
                "the other or side by side. Turned pages and two-ECG pictures come from n_ecgs_turned_and_two_ecg ECGs per split, each "
                "as a clean page and as a simulated photo. The threshold was chosen on validation knowing the turned validation pages; "
                "the test numbers are held out."
            )
            for kind, rates in {**by_kind["val"]["turned"], **by_kind["val"]["two_ecg"]}.items():
                if rates["reject_rate"] is not None and rates["reject_rate"] < WARN_WRONG_REJECT:
                    notices.append(
                        f"input check: only {rates['reject_rate']:.1%} of {rates['n']} validation pictures of kind {kind} are rejected "
                        f"(below {WARN_WRONG_REJECT:.0%}); such pictures pass and give wrong estimates"
                    )
            input_check_report = {
                "kept": keep,
                "message": message,
                "threshold": block["threshold"],
                "rates_measured_on": "test" if len(test_rows) else "val",
                "block": block,
                "val": val_rates,
                "by_rendering": by_rendering,
                "varied_test_pass_rate": varied.get("ecg_pass_rate"),
                "by_kind": by_kind,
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
            photo[val_rows], photo[test_rows] = val_logits["eval_photo"], test_logits["eval_photo"]
            probes["probes"]["omi_photo"] = omi_probe(data, photo, calibrations, thresholds, probe_mask, "val")
            # The same groups on the held-out test split. Reporting only: the flags of the
            # validation probe are the ones the summary lines print.
            probes["probes"]["omi_test"] = omi_probe(data, full, calibrations, thresholds, probe_mask, "test")
            probes["probes"]["omi_photo_test"] = omi_probe(data, photo, calibrations, thresholds, probe_mask, "test")
            probes["rendering"] = PROFILE_LABELS[PROBE_PROFILE]

        # ---- reporting only: OMI by acute MI, the new AF heads outside their definition, and
        # exact intervals at the low cut. All from logits that are already computed.
        by_split = {"val": (val_rows, val_labels, val_logits, val_choice, val_groups), "test": (test_rows, test_labels, test_logits, test_choice, test_groups)}
        omi_report = None
        if OMI_TASK in task_keys and ACUTE_MI_TASK in task_keys and trained[task_keys.index(OMI_TASK)]:
            omi_col, acute_col = task_keys.index(OMI_TASK), task_keys.index(ACUTE_MI_TASK)
            omi_report = {
                "task": OMI_TASK,
                "cohort": OMI_REFERENCE_DATASET,
                "rendering": PROFILE_LABELS[PROBE_PROFILE],
                "bands_basis": "one image per ECG, as the thresholds",
                "how_to_read": (
                    "ECGs of the angiography cohort that carry an OMI label. within_acute_mi: AUROC of OMI against the other ECGs with an "
                    "acute MI diagnosis. against_no_acute_mi: AUROC of OMI against the ECGs without an acute MI diagnosis. A head that "
                    "mostly tells acute MI from no acute MI scores high on the second and near 0.5 on the first. bands: per OMI band the "
                    "number of ECGs, of OMI ECGs and of ECGs with any acute MI diagnosis. Intervals resample patients."
                ),
            }
            datasets = data.index["dataset"].to_numpy().astype(str)
            for split, (split_rows, split_labels, split_logits, split_choice, split_groups) in by_split.items():
                in_cohort = datasets[split_rows] == OMI_REFERENCE_DATASET
                band_logits = one_per_ecg([split_logits[p] for p in EXPORT_PROFILES], split_choice)[:, omi_col]
                omi_report[split] = omi_by_acute_mi(
                    np.where(in_cohort, split_labels[:, omi_col], np.nan), split_labels[:, acute_col], split_logits[PROBE_PROFILE][:, omi_col], split_groups,
                    band_prob=apply_platt(band_logits, calibrations[omi_col]), thresholds=thresholds[omi_col], n_boot=n_boot,
                )
        af_report = {
            "how_to_read": (
                "The new AF heads are defined for sinus rhythm ECGs only. This is the share of ECGs labeled with atrial fibrillation or "
                "flutter as the current rhythm, and of ECGs labeled paced, that they put in their high band, per rendering. "
                "A high band on such an ECG says nothing about later AF."
            ),
            **{
                split: af_outside_definition(split_labels, {PROFILE_LABELS[p]: split_logits[p] for p in EXPORT_PROFILES}, calibrations, thresholds, task_keys, trained)
                for split, (_, split_labels, split_logits, _, _) in by_split.items()
            },
        }
        if not (af_report["val"] or af_report["test"]):
            af_report = None
        interval_report = {
            "method": f"exact binomial (Clopper-Pearson), two-sided {BINOMIAL_LEVEL:.0%}",
            "basis": "one image per ECG, as the thresholds; counts are ECGs. Validation is the split the cuts were chosen on, test is held out.",
            "tasks": {
                key: low_cut_intervals(thresholds[t])
                for t, key in enumerate(task_keys)
                if trained[t] and get_task(key).group == "target" and thresholds[t]
            },
        }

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
            "low_cut_intervals": interval_report,
            "calibration_check": calibration_report,
            "omi_by_acute_mi": omi_report,
            "af_outside_definition": af_report,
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


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100.0 * value:.{digits}f}%"


def _auroc_text(m: Mapping) -> str:
    """'0.750 [0.685, 0.814] (n 190, 87 OMI)' from an entry of omi_by_acute_mi."""
    if m["auroc"] is None:
        return f"n/a (n {m['n']}, {m['n_pos']} OMI)"
    interval = f" [{m['auroc_lo']:.3f}, {m['auroc_hi']:.3f}]" if m["auroc_lo"] is not None and m["auroc_hi"] is not None else ""
    return f"{m['auroc']:.3f}{interval} (n {m['n']}, {m['n_pos']} OMI)"


def _share_text(entry: Mapping) -> str:
    """'84 of 87 (96.6%, 90.3% to 99.3%)' from share_with_interval."""
    if not entry["n"]:
        return "0 of 0"
    return f"{entry['k']} of {entry['n']} ({_pct(entry['share'])}, {_pct(entry['lo'])} to {_pct(entry['hi'])})"


def extra_report_lines(report: Mapping) -> list[str]:
    """Plain text lines about the report-only blocks of an export report, for the printed log.

    Covers input_check_report.by_kind, omi_by_acute_mi, the OMI probe on the test split,
    af_outside_definition and low_cut_intervals. Blocks that are missing or None give no line.
    """
    lines: list[str] = []
    gate = report.get("input_check_report")
    by_kind = gate.get("by_kind") if gate else None
    if by_kind:
        for split in ("val", "test"):
            kinds, n_ecgs = by_kind[split], by_kind["n_ecgs_turned_and_two_ecg"][split]
            if not n_ecgs:
                continue
            wrong = {**kinds["turned"], **kinds["two_ecg"]}
            lines.append(
                f"input check, {split}, pictures with ECG traces that must not pass ({n_ecgs} ECGs, {' and '.join(by_kind['renderings'])} rendering): "
                + ", ".join(f"{kind} {_pct(r['reject_rate'])} of {r['n']} rejected" for kind, r in wrong.items())
            )
            lines.append(
                f"input check, {split}, non-ECG images rejected by kind: "
                + ", ".join(f"{kind} {_pct(r['reject_rate'])} of {r['n']}" for kind, r in kinds["non_ecg"].items() if r["n"])
                + f"; all {_pct(kinds['non_ecg_all']['reject_rate'])} of {kinds['non_ecg_all']['n']}"
            )
    omi = report.get("omi_by_acute_mi")
    if omi:
        for split in ("val", "test"):
            part = omi.get(split)
            if not part:
                continue
            line = (
                f"OMI by acute MI, {split}, {omi['rendering']} pages: within acute MI AUROC {_auroc_text(part['within_acute_mi'])}; "
                f"against no acute MI {_auroc_text(part['against_no_acute_mi'])}"
            )
            if part["bands"]:
                line += "; bands (ECGs, OMI, any acute MI): " + ", ".join(f"{band} {b['n']}, {b['n_omi']}, {b['n_acute_mi']}" for band, b in part["bands"].items())
            lines.append(line)
    probes = (report.get("probes") or {}).get("probes") or {}
    for name, label in (("omi_test", "clean"), ("omi_photo_test", "photo")):
        probe = probes.get(name)
        if not probe:
            continue
        parts = []
        for group_name, group in probe["groups"].items():
            median = "n/a" if group["median_probability"] is None else f"{group['median_probability']:.3f}"
            share = group["band_share"]
            bands = "" if share is None else ", bands " + " / ".join(str(int(round(share[band] * group["n"]))) for band in BANDS)
            parts.append(f"{group_name} n={group['n']} median p {median}{bands}")
        lines.append(f"OMI probe on the test split, {label} rendering (bands low / intermediate / high): " + "; ".join(parts) + (f". Flags: {'; '.join(probe['flags'])}" if probe["flags"] else ". No flag"))
    outside = report.get("af_outside_definition")
    if outside:
        for split in ("val", "test"):
            for group, heads in (outside.get(split) or {}).items():
                parts = []
                for head, renderings in heads.items():
                    shares = [f"{r} {m['n_high']} of {m['n']} ({_pct(m['high_share'])})" for r, m in renderings.items() if m["n_high"] is not None]
                    parts.append(f"{head} " + (", ".join(shares) if shares else "has no risk bands"))
                lines.append(f"new AF heads on ECGs labeled {group}, {split}, share in the high band: " + "; ".join(parts))
    intervals = report.get("low_cut_intervals")
    for key, entry in ((intervals or {}).get("tasks") or {}).items():
        for split in ("val", "test"):
            if entry and entry.get(split):
                e = entry[split]
                lines.append(
                    f"exact {BINOMIAL_LEVEL:.0%} intervals, {key}, {split}: sensitivity at the low cut {_share_text(e['sensitivity_at_low_cut'])}; "
                    f"positives in the low band {_share_text(e['low_band_positive_share'])}"
                )
    return lines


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
    ap.add_argument(
        "--turned-ecgs", type=int, default=MAX_TURNED_ECGS,
        help=f"ECGs per split behind the turned pages and two-ECG pictures of the input check (default {MAX_TURNED_ECGS}; each adds 10 pictures per split)",
    )
    ap.add_argument("--opset", type=int, default=OPSET, help="ONNX opset (17 or newer)")
    args = ap.parse_args(argv)
    if args.opset < 17:
        ap.error("--opset must be 17 or newer")
    if args.turned_ecgs < 1:
        ap.error("--turned-ecgs must be at least 1")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    report = export_model(
        args.checkpoint, args.out, args.name,
        stores=args.stores, limit=args.limit, batch_size=args.batch_size, num_workers=args.num_workers, n_boot=args.n_boot, opset=args.opset,
        quality_bar=not args.no_quality_bar, save_logits=not args.no_logits, turned_ecgs=args.turned_ecgs,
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
    for line in extra_report_lines(report):
        print(line)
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
