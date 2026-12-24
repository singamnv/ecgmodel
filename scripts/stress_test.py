"""Stress test of an exported model: the same ECGs, drawn again with one change at a time.

    .venv/bin/python scripts/stress_test.py --model-dir web/model --out reports/stress_test.json
                                            [--limit N] [--only name,name] [--workers 2] [--table]
    .venv/bin/python scripts/stress_test.py --from-json reports/stress_test.json --table

What the test is
    A fixed set of TEST split ECGs is drawn as the clean page of the project (the defaults of
    ecgai.render.RenderParams). That is the baseline. Every experiment then draws the same
    ECGs again with ONE change: a rotation, a camera tilt, a crop, a white border, a
    screenshot around the page, other colors, another gain or paper speed, a second ECG in
    the picture, moire, glare and so on. Every picture goes the way an upload goes through
    the server (ecgai.preprocess.model_input_from_bytes, the ONNX model in onnxruntime,
    ecgai.meta), with the model in --model-dir. One shortcut: a picture that is drawn as an
    array is not written to a file first. A PNG gives back the same pixels, so the model input
    is the same (a test checks this); only jpeg30 is scored from encoded bytes. Per experiment
    the test reports how many pictures pass the input check, and per head how well the model
    still separates the ECGs (AUROC) and how far its calibrated probabilities moved against
    the baseline page.

What the test is not
    Every picture is generated. There is no real photograph, no real scanner and no real
    screenshot in this test, so it does not say how the model does on real pictures. It only
    says which single, simulated change the model handles, which one the input check stops,
    and which one passes the input check although the model reads the page worse. The ECGs are
    few (see below), so small differences mean nothing: read the interval of the AUROC change.

The samples (fixed seeds, so every run and every model sees the same ECGs)
    main    370 ECGs. 200 from the PTB-XL test split, enriched: 40 picked with atrial
            fibrillation or flutter, 35 with LBBB, 45 with a myocardial infarction, 60 normal,
            20 others. 170 from the Chongqing test split: 60 with an occlusion MI and 110
            without. Heads: afib_flutter, lbbb, mi_any, normal_ecg on the PTB-XL part, omi on
            the Chongqing part. These are the five main heads.
    second  228 ECGs from the PTB-XL test split: 60 picked with LV hypertrophy, all with low
            voltage (18 at most), 40 with first degree AV block, 110 others. Used only for the
            gain and speed experiments, with the heads lvh, low_voltage and av_block_1, because
            these depend on the size and the duration of the waves. Not drawn when --only
            names none of these experiments.
    An ECG that was picked for one label, or as one of the others, can have further labels. So
    a head of the PTB-XL part has more positives than were picked for it (49 with atrial
    fibrillation or flutter, for example). "samples" in the JSON has the counts.
    The data is read from data/processed/<dataset>/manifest.csv and signals.npy. Without the
    data the script prints one line and exits with code 2.

The experiments
    One entry per name in EXPERIMENTS, with a one line description. Rotations by less than 180
    degrees alternate the direction: ECG 0, 2, 4, ... counter-clockwise, ECG 1, 3, 5, ...
    clockwise. rot270 gives every ECG the quarter turn that rot90 did not give it. A tilt is a
    camera tilt: "top away" means the top edge of the page is farther from the camera. The
    pictures with two ECGs (stacked, two_ecg_side_by_side) are scored against the labels of
    the first ECG (top, left); "auroc_other_ecg" scores them against the second one.

The numbers (per experiment in the JSON)
    input_check_pass   share of pictures that are usable: not blank and passed by the input
                       check. "all" is the main sample, "ptbxl" and "chongqing" its two parts.
                       A model without an input check ("input_check" is null in the JSON) stops
                       no picture: every picture that is not blank counts as passed, and no
                       experiment can get class B. The script prints a note in that case.
    per head           n (ECGs with a label), n_pos, auroc over all pictures (passed or not),
                       auroc_change against the baseline page with a 95% interval (the same
                       ECGs resampled 1000 times, both pages at once), mean_shift_points (mean
                       of p_changed - p_baseline in percentage points, over all pictures of the
                       part), mean_abs_shift_points, the share of positives in the high band
                       and in the low band, and the share of negatives in the high band (the
                       bands of ecgai.meta.risk_band; null for a head without thresholds).
                       Also: auroc_passed_only (pictures that pass the input check, null with
                       fewer than 30), the mean probability of positives and of negatives, and
                       band_changed (share of pictures whose band differs from the baseline).
    Fractions are rounded to 4 decimals and points to 2. A head the model has not trained is
    left out.

The table (--table)
    One row per experiment: the description, the input check pass rate in percent, the AUROC
    of the five main heads, "Max drop" (the largest AUROC drop among them), "Max shift" (the
    mean shift, in points, of the main head that moved most) and the class. Only the table
    goes to stdout. Progress and notes go to stderr.

How to read the classes
    The rule looks at the five main heads only:
    accepted        at least 50% of the pictures pass the input check.
    accuracy kept   the largest AUROC drop is at most 0.05, the largest mean absolute shift is
                    below 10 points, and no mean shift reaches 5 points up or down.
    A   accepted and accuracy kept. The model handles this change.
    B   not accepted. The input check stops most of these pictures, so the user is told to
        take another picture. "accuracy_kept" says whether the numbers held anyway.
    C   accepted, accuracy not kept. The pictures pass the input check, but the model reads
        them worse or its probabilities move. This is the class to worry about.
    The baseline has the class "ref". With --limit the classes mean little (few ECGs).
    The heads of the second sample (lvh, low_voltage, av_block_1) are NOT part of the class.
    "second_sample" of a gain or speed experiment holds their largest AUROC drop and shift and
    its own "accuracy_kept" under the same limits. Read it next to the class: a gain change
    can keep the five main heads (class A) and still move the LV hypertrophy head.

Run time and design
    Scoring is the slow part: about 45 ms per picture on one CPU thread, against about 20 ms
    to draw and preprocess it. Each worker process draws the pictures of one ECG and scores
    them with its own one-thread ONNX session, one picture at a time, so no picture outlives
    its ECG. The full run (53 experiments, 21434 pictures) took 13 minutes with --workers 2 on
    a 4 core CPU without GPU that was busy with another job. --workers 1 runs everything in
    this process. The run is deterministic: a second run writes the same JSON apart from
    "created_utc". If a worker process is killed (out of memory, for example), the run stops
    with one line and exit code 2 and writes nothing.

Options
    --limit N       the first N ECGs of each part of each sample (quick runs, tests)
    --only a,b      only these experiments (the baseline is always included)
    --table         print a Markdown table of the JSON that was just written (or of --from-json)
    --from-json F   read a JSON of an earlier run and print its table; nothing is run
    --data-dir D    folder with the processed data (default: data/processed)
    --logits-out F  also save the raw logits and blank flags of every picture (.npz)
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import io
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.meta import ModelMeta, parse_meta_json, risk_band  # noqa: E402
from ecgai.preprocess import model_input, model_input_from_bytes, to_gray  # noqa: E402
from ecgai.render import RenderParams, render_page  # noqa: E402

SEED = 20261224
N_BOOT = 1000
WHITE = (255, 255, 255)

# Main sample, PTB-XL part: label column and number of ECGs with the label, then 20 others.
MAIN_PLAN = (("y_afib_flutter", 40), ("y_lbbb", 35), ("y_mi_any", 45), ("y_normal_ecg", 60))
MAIN_OTHERS = 20
MAIN_OMI = (60, 110)  # Chongqing part: with and without occlusion MI
# Second sample (PTB-XL): label column and number of ECGs (fewer when the split has fewer), then 110 others.
SECOND_PLAN = (("y_lvh", 60), ("y_low_voltage", 18), ("y_av_block_1", 40))
SECOND_OTHERS = 110

# (dataset, head) of the five main heads, and the short names of the table.
MAIN_HEADS = (("ptbxl", "afib_flutter"), ("ptbxl", "lbbb"), ("ptbxl", "mi_any"), ("ptbxl", "normal_ecg"), ("chongqing", "omi"))
SHORT = {"afib_flutter": "AF", "lbbb": "LBBB", "mi_any": "MI", "normal_ecg": "Normal", "omi": "OMI"}
SECOND_HEADS = ("lvh", "low_voltage", "av_block_1")
DATASETS = ("ptbxl", "chongqing")

LIMB_3X2 = (("I", "aVR"), ("II", "aVL"), ("III", "aVF"))
LIMB_6X1 = (("I",), ("II",), ("III",), ("aVR",), ("aVL",), ("aVF",))

# name -> one line description (short: it is the first column of the table), in the order of the report.
# make_pictures() draws them.
EXPERIMENTS = {
    "baseline": "Clean page (reference)",
    "rot5": "Rotated 5 degrees",
    "rot10": "Rotated 10 degrees",
    "rot15": "Rotated 15 degrees",
    "rot20": "Rotated 20 degrees",
    "rot30": "Rotated 30 degrees",
    "rot90": "Turned 90 degrees",
    "rot180": "Upside down (180 degrees)",
    "rot270": "Turned 270 degrees",
    "tilt10": "Tilted 10 degrees, top away",
    "tilt30_top": "Tilted 30 degrees, top away",
    "tilt30_right": "Tilted 30 degrees, right away",
    "tilt45_top": "Tilted 45 degrees, top away",
    "hires2160": "Sharper page, 2160 px wide",
    "down1200": "Shrunk to 1200 px wide",
    "down800": "Shrunk to 800 px wide",
    "down500": "Shrunk to 500 px wide",
    "down300": "Shrunk to 300 px wide",
    "jpeg30": "JPEG quality 30",
    "screenshot50": "Screenshot, page 50% of area",
    "screenshot25": "Screenshot, page 25% of area",
    "pad_white72": "White border, page 85% of width",
    "pad_white50": "White border, page 71% of width",
    "pad_white25": "White border, page 50% of width",
    "portrait_desk": "Portrait photo on a desk",
    "portrait_white": "Portrait frame on white",
    "crop_right25": "Right 25% cut off",
    "crop_bottom25": "Bottom 25% cut off",
    "crop_left15": "Left 15% cut off",
    "crop_right50": "Right half cut off",
    "crop_left50": "Left half cut off",
    "crop_top50": "Top half cut off",
    "dark_render": "White traces on black, no grid",
    "dark_invert": "Colors inverted",
    "blue_nogrid": "Blue traces, no grid",
    "red_nogrid": "Red traces, no grid",
    "pinkgrid_faint": "Strong pink grid, thin traces",
    "photocopy": "Low contrast gray photocopy",
    "gain10_nopulse": "No calibration pulse",
    "gain5_pulse": "Gain 5 mm/mV, with pulse",
    "gain5_nopulse": "Gain 5 mm/mV, no pulse",
    "gain20_pulse": "Gain 20 mm/mV, with pulse",
    "gain20_nopulse": "Gain 20 mm/mV, no pulse",
    "speed50_pulse": "Speed 50 mm/s, with pulse",
    "speed50_nopulse": "Speed 50 mm/s, no pulse",
    "limb6_3x2": "6 limb leads only, 3 rows of 2",
    "limb6_6x1": "6 limb leads only, 6 rows",
    "stacked": "Two ECGs, one above the other",
    "two_ecg_side_by_side": "Two ECGs side by side",
    "moire": "Screen moire pattern",
    "monitor_photo": "Photo of a monitor",
    "glare_v1v3": "Glare spot over V1 to V3",
    "finger_corner": "Finger over bottom right corner",
}
# Experiments that are also run on the second sample (gain and paper speed).
SECOND_EXPERIMENTS = ("baseline", "gain10_nopulse", "gain5_pulse", "gain5_nopulse", "gain20_pulse", "gain20_nopulse", "speed50_pulse", "speed50_nopulse")
# Pictures with two ECGs: the second ECG is number (i + n // 2) % n of the same part.
TWO_ECG_EXPERIMENTS = ("stacked", "two_ecg_side_by_side")

RULE = {
    "pass_rate_min": 0.5,
    "auroc_drop_max": 0.05,
    "mean_abs_shift_points_max": 10.0,
    "mean_shift_points_max": 5.0,
    "text": (
        "The rule uses the five main heads (afib_flutter, lbbb, mi_any, normal_ecg on PTB-XL, omi on Chongqing) "
        "and compares each experiment with the baseline page of the same ECGs. "
        "Accepted: at least 50% of the pictures pass the input check. "
        "Accuracy kept: the largest AUROC drop is at most 0.05, the largest mean absolute shift of the calibrated "
        "probability is below 10 points, and no mean shift reaches 5 points up or down. "
        "A: accepted and accuracy kept. B: not accepted (the input check stops most pictures; accuracy_kept says "
        "whether the numbers held anyway). C: accepted but accuracy not kept. ref: the baseline."
    ),
}


class StressError(Exception):
    """A problem the user can fix (missing data, missing model, unknown experiment). Exit code 2."""


# ---------------------------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------------------------
def check_data(data_dir: Path) -> None:
    """Raise StressError unless the manifest and the signal store of both data sets are there."""
    missing = [str(data_dir / d / f) for d in DATASETS for f in ("manifest.csv", "signals.npy") if not (data_dir / d / f).is_file()]
    if missing:
        raise StressError(f"data not found: {', '.join(missing)}. The stress test needs the processed PTB-XL and Chongqing data (manifest.csv and signals.npy in {data_dir}/<dataset>).")


def _test_split(data_dir: Path, dataset: str):
    import pandas as pd

    m = pd.read_csv(data_dir / dataset / "manifest.csv")
    return m[m["split"] == "test"]


def _pick(t, rng: np.random.Generator, plan, others: int, at_most: bool) -> list[int]:
    """Row numbers of t: for each (column, n) of the plan n rows with the label not taken yet, then `others` more."""
    taken: list[int] = []
    for col, n in plan:
        pool = [i for i in np.flatnonzero((t[col] == 1).to_numpy()) if i not in taken]
        taken += [int(i) for i in rng.choice(pool, size=min(n, len(pool)) if at_most else n, replace=False)]
    rest = [i for i in range(len(t)) if i not in taken]
    taken += [int(i) for i in rng.choice(rest, size=others, replace=False)]
    return taken


def load_main_sample(data_dir: Path) -> dict:
    """The main sample: {"ptbxl": frame of 200 ECGs, "chongqing": frame of 170 ECGs} from the test splits."""
    rng = np.random.default_rng(SEED)
    out = {}
    t = _test_split(data_dir, "ptbxl").sort_values("ecg_uid").reset_index(drop=True)
    out["ptbxl"] = t.iloc[_pick(t, rng, MAIN_PLAN, MAIN_OTHERS, at_most=False)].reset_index(drop=True)
    t = _test_split(data_dir, "chongqing")
    t = t[t["y_omi"].notna()].sort_values("ecg_uid").reset_index(drop=True)
    pos = rng.choice(np.flatnonzero((t["y_omi"] == 1).to_numpy()), size=MAIN_OMI[0], replace=False)
    neg = rng.choice(np.flatnonzero((t["y_omi"] == 0).to_numpy()), size=MAIN_OMI[1], replace=False)
    out["chongqing"] = t.iloc[[int(i) for i in np.concatenate([pos, neg])]].reset_index(drop=True)
    return out


def load_second_sample(data_dir: Path) -> dict:
    """The second sample: {"ptbxl": frame of 228 ECGs} for LV hypertrophy, low voltage and first degree AV block."""
    rng = np.random.default_rng(SEED + 1)
    t = _test_split(data_dir, "ptbxl").sort_values("ecg_uid").reset_index(drop=True)
    return {"ptbxl": t.iloc[_pick(t, rng, SECOND_PLAN, SECOND_OTHERS, at_most=True)].reset_index(drop=True)}


# ---------------------------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------------------------
def page(sig: np.ndarray, **changes) -> np.ndarray:
    """The clean page of the project (RenderParams defaults) with the given fields changed. sig: [12, 2500] mV."""
    return render_page(sig, replace(RenderParams(), **changes), np.random.default_rng(0))


def hires(sig: np.ndarray) -> np.ndarray:
    """The clean page at 8 px/mm (2160 x 1520), with the line widths raised to match."""
    k = 2.0
    return page(sig, px_per_mm=8.0, trace_width_px=min(1.0 * k, 3.2), grid_minor_width_px=math.sqrt(k), grid_major_width_px=math.sqrt(k))


def long_side(img: np.ndarray, n: int) -> np.ndarray:
    """Resize so that the longer side has n pixels."""
    h, w = img.shape[:2]
    f = n / max(h, w)
    return cv2.resize(img, (max(int(round(w * f)), 1), max(int(round(h * f)), 1)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def jpeg_bytes(img: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------
# Changes of a finished page picture (RGB uint8 [H, W, 3] in, RGB uint8 out)
# ---------------------------------------------------------------------------------------------
def rotate(img: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate counter-clockwise by degrees (negative: clockwise) on a canvas that holds the whole page, white fill."""
    if degrees % 90 == 0:
        return np.ascontiguousarray(np.rot90(img, k=int(degrees // 90) % 4))
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), degrees, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(math.ceil(w * c + h * s)), int(math.ceil(h * c + w * s))
    m[0, 2] += nw / 2.0 - w / 2.0
    m[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=WHITE)


def tilt(img: np.ndarray, degrees: float, far: str = "top", distance: float = 1.5) -> np.ndarray:
    """Pinhole camera view of the flat page: the phone plane and the page plane differ by `degrees`.

    far: the page edge that is farther from the camera ("top" or "right"). distance: camera to
    page centre in units of the long page side. White fill, 2% white margin.
    """
    h, w = img.shape[:2]
    corners = np.array([[-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], [-w / 2.0, h / 2.0]])
    direction = np.array({"top": (0.0, -1.0), "right": (1.0, 0.0)}[far])
    t = math.radians(degrees)
    along = corners @ direction
    flat = corners - np.outer(along * (1.0 - math.cos(t)), direction)
    d = distance * max(w, h)
    quad = flat * (d / (d + along * math.sin(t)))[:, None]
    quad -= quad.min(axis=0)
    margin = 0.02 * max(w, h)
    quad += margin
    ow, oh = int(math.ceil(quad[:, 0].max() + margin)), int(math.ceil(quad[:, 1].max() + margin))
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    return cv2.warpPerspective(img, m, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=WHITE)


def pad_white(img: np.ndarray, width_share: float) -> np.ndarray:
    """The page in the middle of a white picture; the page takes `width_share` of the width and of the height.

    The share of the area is width_share squared: 0.5 gives 25%, 0.7071 gives 50%, 0.85 gives 72%.
    """
    h, w = img.shape[:2]
    k = 1.0 / width_share
    c = np.full((int(round(h * k)), int(round(w * k)), 3), 255, np.uint8)
    y0, x0 = (c.shape[0] - h) // 2, (c.shape[1] - w) // 2
    c[y0 : y0 + h, x0 : x0 + w] = img
    return c


def _portrait_frame(img: np.ndarray) -> tuple[int, int, int, int]:
    """Size and page position of a 3:4 portrait frame; the page takes 92% of the width: (ch, cw, y0, x0)."""
    h, w = img.shape[:2]
    cw = int(round(w / 0.92))
    ch = int(round(cw * 4 / 3))
    return ch, cw, (ch - h) // 2, (cw - w) // 2


def portrait_white(img: np.ndarray) -> np.ndarray:
    """A landscape page in the middle of a white portrait (3:4) frame; page width 92% of the frame."""
    h, w = img.shape[:2]
    ch, cw, y0, x0 = _portrait_frame(img)
    c = np.full((ch, cw, 3), 255, np.uint8)
    c[y0 : y0 + h, x0 : x0 + w] = img
    return c


def portrait_desk(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The frame of portrait_white with a desk-like background (wood tone with grain) and a shadow."""
    h, w = img.shape[:2]
    ch, cw, y0, x0 = _portrait_frame(img)
    base = np.array([150, 118, 86], np.float32)  # wood tone
    yy = np.arange(ch, dtype=np.float32)[:, None]
    xx = np.arange(cw, dtype=np.float32)[None, :]
    grain = 10.0 * np.sin(yy / 23.0 + 2.5 * np.sin(xx / 310.0)) + 6.0 * np.sin(yy / 5.3 + xx / 140.0)
    c = np.clip(base[None, None, :] + grain[:, :, None] + rng.normal(0, 3, (ch, cw, 1)), 0, 255).astype(np.uint8)
    cv2.rectangle(c, (x0 + 8, y0 + 8), (x0 + w + 8, y0 + h + 8), (95, 72, 52), -1)  # shadow
    c[y0 : y0 + h, x0 : x0 + w] = img
    return c


def _text(img, text, x, y, scale, color, thick=1):
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def screenshot(img: np.ndarray, share: float = 0.5) -> np.ndarray:
    """The page inside a larger screenshot of a grey application window; the page covers `share` of the area."""
    h, w = img.shape[:2]
    k = 1.0 / math.sqrt(share)
    cw, ch = int(round(w * k)), int(round(h * k))
    c = np.full((ch, cw, 3), 236, np.uint8)
    u = ch / 1075.0  # unit: the layout was drawn for a 1527 x 1075 window
    title = int(40 * u)
    cv2.rectangle(c, (0, 0), (cw, title), (52, 58, 66), -1)
    _text(c, "ECG Viewer 4.2 - Workstation CARD-07", 14 * u, title * 0.68, 0.6 * u, (240, 240, 240))
    for i in range(3):
        cv2.rectangle(c, (int(cw - (i + 1) * 46 * u), int(8 * u)), (int(cw - (i + 1) * 46 * u + 28 * u), int(title - 8 * u)), (120, 126, 134), -1)
    bar = title + int(48 * u)
    cv2.rectangle(c, (0, title), (cw, bar), (214, 216, 220), -1)
    _text(c, "File    Edit    View    Measure    Compare    Print    Tools    Help", 14 * u, title + 31 * u, 0.6 * u, (30, 30, 30))
    for i in range(9):
        x = cw * 0.52 + i * 58 * u
        cv2.rectangle(c, (int(x), int(title + 9 * u)), (int(x + 44 * u), int(bar - 9 * u)), (150, 154, 160), 1)
    status = ch - int(30 * u)
    cv2.rectangle(c, (0, status), (cw, ch), (200, 202, 206), -1)
    _text(c, "Ready    |    1 study loaded    |    Zoom 100%    |    User: demo", 14 * u, ch - 9 * u, 0.5 * u, (40, 40, 40))
    x0 = cw - w - int(0.012 * cw)
    y0 = bar + int(14 * u)
    # left panel: a study list
    cv2.rectangle(c, (int(10 * u), y0), (x0 - int(14 * u), status - int(12 * u)), (250, 250, 250), -1)
    cv2.rectangle(c, (int(10 * u), y0), (x0 - int(14 * u), status - int(12 * u)), (160, 160, 160), 1)
    _text(c, "Studies", 24 * u, y0 + 32 * u, 0.7 * u, (20, 20, 20), 2)
    lines = ("DOE, JOHN", "ID 000421  M  62 y", "", "Resting ECG  10:14", "Resting ECG  08:02", "Resting ECG  yesterday", "Holter 24 h", "Echo report", "", "Filter: all", "Sort: newest first", "", "Notes", "Lorem ipsum dolor sit", "amet, consectetur", "adipiscing elit, sed do", "eiusmod tempor", "incididunt ut labore", "et dolore magna aliqua.")
    for i, line in enumerate(lines):
        _text(c, line, 24 * u, y0 + (70 + i * 30) * u, 0.55 * u, (50, 50, 50))
    cv2.rectangle(c, (int(18 * u), int(y0 + 141 * u)), (x0 - int(22 * u), int(y0 + 171 * u)), (60, 110, 200), 1)
    # the page with a thin border and a drop shadow
    cv2.rectangle(c, (x0 + 5, y0 + 5), (x0 + w + 5, y0 + h + 5), (190, 190, 190), -1)
    c[y0 : y0 + h, x0 : x0 + w] = img
    cv2.rectangle(c, (x0 - 1, y0 - 1), (x0 + w, y0 + h), (120, 120, 120), 1)
    # panel under the page
    py = y0 + h + int(22 * u)
    if status - py > 40 * u:
        cv2.rectangle(c, (x0, py), (x0 + w, status - int(12 * u)), (250, 250, 250), -1)
        cv2.rectangle(c, (x0, py), (x0 + w, status - int(12 * u)), (160, 160, 160), 1)
        _text(c, "Measurements        Comments        History        Export", x0 + 16 * u, py + 30 * u, 0.6 * u, (30, 30, 30))
        for i, line in enumerate(("Recorded with a 12-channel device. Filter 0.05 to 150 Hz.", "No comment entered.", "Last opened by demo.")):
            if py + (66 + i * 28) * u < status - 16 * u:
                _text(c, line, x0 + 16 * u, py + (66 + i * 28) * u, 0.5 * u, (70, 70, 70))
    return c


def photocopy(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low contrast gray copy: paper 220, black ink 150, slight blur and noise."""
    g = to_gray(img).astype(np.float32)
    g = 150.0 + g * (70.0 / 255.0)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    g += rng.normal(0, 3.0, g.shape).astype(np.float32)
    g = np.clip(g, 0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


@functools.lru_cache(maxsize=4)
def _moire_field(h: int, w: int, strength: float) -> np.ndarray:
    """What strong moire does to a white picture, as factors 0..1 [h, w, 3] (in steps of 1/255).

    The beat of two fine gratings (screen pixels against sensor pixels), with color fringes.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    p1, p2, th = 2.9, 3.1, math.radians(3.0)
    a = 2 * np.pi * xx / p1
    b = 2 * np.pi * (xx * math.cos(th) + yy * math.sin(th)) / p2
    a2 = 2 * np.pi * yy / p1
    b2 = 2 * np.pi * (yy * math.cos(th) - xx * math.sin(th)) / p2
    out = np.full((h, w, 3), 255, np.uint8).astype(np.float32)
    for ch, phase in enumerate((0.0, 2.1, 4.2)):
        beat = 0.5 * (np.cos(a - b + phase) + np.cos(a2 - b2 + phase))  # slow bands, -1..1
        fine = 0.5 * (np.cos(a) + np.cos(a2))  # the pixel raster itself
        mod = 1.0 - strength * (0.5 + 0.5 * beat) - 0.12 * (0.5 + 0.5 * fine)
        out[:, :, ch] *= mod
    return np.clip(out, 0, 255).astype(np.uint8).astype(np.float32) / 255.0


def moire(img: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """Strong moire over the picture (see _moire_field)."""
    return np.clip(img.astype(np.float32) * _moire_field(img.shape[0], img.shape[1], strength), 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=4)
def _vignette(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (1.0 - 0.18 * (((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) / 0.5))[:, :, None]


def monitor_photo(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Photograph of a monitor: dark bezel and surroundings, moire, a little blur, darker corners, sensor noise, JPEG 80."""
    h, w = img.shape[:2]
    pad = int(0.05 * w)
    f = np.full((h + 2 * pad, w + 2 * pad, 3), 22, np.uint8)
    f[pad : pad + h, pad : pad + w] = img
    f = moire(f, 0.45)
    f = cv2.GaussianBlur(f, (0, 0), 0.8)
    f = f.astype(np.float32) * _vignette(f.shape[0], f.shape[1]) + rng.normal(0, 4.0, f.shape).astype(np.float32)
    f = np.clip(f, 0, 255).astype(np.uint8)
    return np.asarray(Image.open(io.BytesIO(jpeg_bytes(f, 80))).convert("RGB"))


@functools.lru_cache(maxsize=4)
def _glare_alpha(h: int, w: int) -> np.ndarray:
    """Strength 0..1 [h, w, 3] of the glare spot (in steps of 1/255)."""
    ppm = w / 270.0  # the clean page is 270 mm wide
    cx, cy, sx, sy = 171.0 * ppm, 80.0 * ppm, 28.0 * ppm, 45.0 * ppm
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    alpha = np.clip(1.25 * np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)), 0, 1)[:, :, None]
    white = np.clip(np.zeros((h, w, 3), np.float32) * (1 - alpha) + 255.0 * alpha, 0, 255).astype(np.uint8)
    return white.astype(np.float32) / 255.0


def glare(img: np.ndarray) -> np.ndarray:
    """A glare spot over V1 to V3 of the clean 3x4 page (third column, rows 1 to 3): the centre is washed out to white."""
    a = _glare_alpha(img.shape[0], img.shape[1])
    return np.clip(img.astype(np.float32) * (1 - a) + 255.0 * a, 0, 255).astype(np.uint8)


def finger(img: np.ndarray) -> np.ndarray:
    """A finger over the bottom right corner (end of the rhythm strip, part of V6)."""
    out = img.copy()
    h, w = out.shape[:2]
    thick = int(0.16 * min(h, w))
    a = (int(w + 0.06 * w), int(h + 0.08 * h))
    b = (int(w - 0.17 * w), int(h - 0.26 * h))
    shadow = np.zeros_like(out)
    cv2.line(shadow, (a[0] + 10, a[1] + 10), (b[0] + 10, b[1] + 10), (50, 50, 50), thick, cv2.LINE_AA)
    shadow = cv2.blur(shadow, (25, 25))
    out = cv2.subtract(out, shadow)
    cv2.line(out, a, b, (222, 172, 142), thick, cv2.LINE_AA)
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    cv2.ellipse(out, b, (int(thick * 0.40), int(thick * 0.30)), ang, 0, 360, (238, 200, 178), -1, cv2.LINE_AA)
    x0, y0 = int(w * 0.70), int(h * 0.60)
    out[y0:, x0:] = cv2.blur(out[y0:, x0:], (5, 5))
    return out


# ---------------------------------------------------------------------------------------------
# The experiments
# ---------------------------------------------------------------------------------------------
def make_pictures(sig: np.ndarray, other: np.ndarray, i: int, rng_for) -> dict:
    """name -> function that returns the picture (RGB uint8 array, or encoded bytes) of ECG number i.

    sig, other: [12, 2500] mV; `other` is the second ECG of the pictures with two ECGs.
    rng_for(name) returns the random generator of that experiment for this ECG.
    Nothing but the clean page is drawn before a function is called.
    """
    base = page(sig)
    sign = 1 if i % 2 == 0 else -1  # even: counter-clockwise, odd: clockwise
    h, w = base.shape[:2]
    kept: dict = {}

    def sharp() -> np.ndarray:
        if "hires" not in kept:
            kept["hires"] = hires(sig)
        return kept["hires"]

    def second() -> np.ndarray:
        if "other" not in kept:
            kept["other"] = page(other)
        return kept["other"]

    return {
        "baseline": lambda: base,
        "rot5": lambda: rotate(base, 5 * sign),
        "rot10": lambda: rotate(base, 10 * sign),
        "rot15": lambda: rotate(base, 15 * sign),
        "rot20": lambda: rotate(base, 20 * sign),
        "rot30": lambda: rotate(base, 30 * sign),
        "rot90": lambda: rotate(base, 90 * sign),
        "rot180": lambda: rotate(base, 180),
        "rot270": lambda: rotate(base, 270 * sign),
        "tilt10": lambda: tilt(base, 10, "top"),
        "tilt30_top": lambda: tilt(base, 30, "top"),
        "tilt30_right": lambda: tilt(base, 30, "right"),
        "tilt45_top": lambda: tilt(base, 45, "top"),
        "hires2160": sharp,
        "down1200": lambda: long_side(sharp(), 1200),
        "down800": lambda: long_side(sharp(), 800),
        "down500": lambda: long_side(sharp(), 500),
        "down300": lambda: long_side(sharp(), 300),
        "jpeg30": lambda: jpeg_bytes(base, 30),
        "screenshot50": lambda: screenshot(base, 0.5),
        "screenshot25": lambda: screenshot(base, 0.25),
        "pad_white72": lambda: pad_white(base, 0.85),
        "pad_white50": lambda: pad_white(base, math.sqrt(0.5)),
        "pad_white25": lambda: pad_white(base, 0.5),
        "portrait_desk": lambda: portrait_desk(base, rng_for("portrait_desk")),
        "portrait_white": lambda: portrait_white(base),
        "crop_right25": lambda: base[:, : int(w * 0.75)],
        "crop_bottom25": lambda: base[: int(h * 0.75)],
        "crop_left15": lambda: base[:, int(w * 0.15) :],
        "crop_right50": lambda: base[:, : int(w * 0.50)],
        "crop_left50": lambda: base[:, int(w * 0.50) :],
        "crop_top50": lambda: base[int(h * 0.50) :],
        "dark_render": lambda: page(sig, background=(0, 0, 0), trace_color=(255, 255, 255), ink_color=(255, 255, 255), grid_style="none"),
        "dark_invert": lambda: 255 - base,
        "blue_nogrid": lambda: page(sig, trace_color=(0, 70, 200), grid_style="none"),
        "red_nogrid": lambda: page(sig, trace_color=(220, 30, 30), grid_style="none"),
        "pinkgrid_faint": lambda: page(sig, grid_color=(255, 60, 130), grid_minor_alpha=0.9, grid_major_alpha=1.0, grid_minor_width_px=1.3, grid_major_width_px=2.0, trace_color=(120, 120, 120), trace_width_px=0.8),
        "photocopy": lambda: photocopy(base, rng_for("photocopy")),
        "gain10_nopulse": lambda: page(sig, cal_pulse="none"),
        "gain5_pulse": lambda: page(sig, gain_mm_per_mv=5.0),
        "gain5_nopulse": lambda: page(sig, gain_mm_per_mv=5.0, cal_pulse="none"),
        "gain20_pulse": lambda: page(sig, gain_mm_per_mv=20.0),
        "gain20_nopulse": lambda: page(sig, gain_mm_per_mv=20.0, cal_pulse="none"),
        "speed50_pulse": lambda: page(sig, speed_mm_per_s=50.0),
        "speed50_nopulse": lambda: page(sig, speed_mm_per_s=50.0, cal_pulse="none"),
        "limb6_3x2": lambda: page(sig, lead_grid=LIMB_3X2, rhythm_leads=("II",)),
        "limb6_6x1": lambda: page(sig, lead_grid=LIMB_6X1, rhythm_leads=()),
        "stacked": lambda: np.vstack([base, second()]),
        "two_ecg_side_by_side": lambda: np.hstack([base, second()]),
        "moire": lambda: moire(base),
        "monitor_photo": lambda: monitor_photo(base, rng_for("monitor_photo")),
        "glare_v1v3": lambda: glare(base),
        "finger_corner": lambda: finger(base),
    }


def other_index(i: int, n: int) -> int:
    """Number of the second ECG in the pictures with two ECGs, for ECG i of a part with n ECGs."""
    return (i + n // 2) % n


# ---------------------------------------------------------------------------------------------
# Scoring: the path of ecgai/serve/app.py Predictor.predict
# ---------------------------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(model_dir: Path, threads: int = 1):
    """(metadata, ONNX session) of an exported model folder, loaded as the server loads them."""
    import onnxruntime as ort

    model_dir = Path(model_dir)
    meta_path, onnx_path = model_dir / "model_meta.json", model_dir / "model.onnx"
    for path in (meta_path, onnx_path):
        if not path.is_file():
            raise StressError(f"{path} not found. --model-dir must be a folder with model.onnx and model_meta.json.")
    try:
        meta = ModelMeta.from_dict(parse_meta_json(meta_path.read_bytes()))
    except ValueError as exc:
        raise StressError(f"{meta_path} cannot be used: {exc}") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(onnx_path.read_bytes(), options, providers=["CPUExecutionProvider"])
    except Exception as exc:  # onnxruntime raises its own error types for a file it cannot read
        raise StressError(f"{onnx_path} could not be loaded as an ONNX model ({str(exc)[:200]})") from exc
    inputs, outputs = [i.name for i in session.get_inputs()], [o.name for o in session.get_outputs()]
    if meta.input_name not in inputs or meta.output_name not in outputs:
        raise StressError(f"{onnx_path}: expected input {meta.input_name!r} and output {meta.output_name!r}, found inputs {inputs} and outputs {outputs}")
    return meta, session


def score_picture(picture, meta: ModelMeta, session) -> tuple[np.ndarray, bool]:
    """One picture through preprocessing and the model: (logits [T] float32, blank flag).

    picture: encoded bytes, or an RGB uint8 array. An array skips the encoding: the server path
    model_input_from_bytes is "decode, then model_input", and a PNG gives back the same pixels,
    so the model input is the same (tests/test_stress_test.py checks this).
    """
    prepared = model_input_from_bytes(picture, meta.spec) if isinstance(picture, (bytes, bytearray)) else model_input(picture, meta.spec)
    (logits,) = session.run([meta.output_name], {meta.input_name: prepared.tensor})
    logits = np.asarray(logits, dtype=np.float32)[0]
    if logits.shape[0] != len(meta.tasks):
        raise RuntimeError(f"the model returns {logits.shape[0]} values, the metadata lists {len(meta.tasks)} heads")
    if not np.isfinite(logits).all():
        raise RuntimeError("the model returned values that are not numbers")
    return logits, bool(prepared.blank)


_STATE: dict = {}  # per process: the model, the data folder, the open signal stores


def _init_worker(model_dir: str, data_dir: str, sha256: str | None = None) -> None:
    """Load the model once in this process. sha256: refuse a model.onnx that is not the file the parent saw.

    A problem is kept and raised by the first job: a pool starts a new worker for every worker
    that dies while it starts, so an error raised here would never reach the parent.
    """
    cv2.setNumThreads(1)
    _STATE.clear()
    try:
        if sha256 is not None and file_sha256(Path(model_dir) / "model.onnx") != sha256:
            raise RuntimeError(f"{model_dir}/model.onnx changed while the stress test was running")
        meta, session = load_model(Path(model_dir), threads=1)
    except Exception as exc:
        _STATE["error"] = f"{type(exc).__name__}: {exc}"
        return
    _STATE.update(meta=meta, session=session, data_dir=Path(data_dir), stores={})


def _signal(dataset: str, sig_index: int) -> np.ndarray:
    """One ECG of the signal store in millivolts, float32 [12, 2500]."""
    stores = _STATE["stores"]
    if dataset not in stores:
        stores[dataset] = np.load(_STATE["data_dir"] / dataset / "signals.npy", mmap_mode="r")
    return np.asarray(stores[dataset][int(sig_index)], dtype=np.float32) / 1000.0


def _score_ecg(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    """All pictures of one ECG: (logits [E, T] float32, blank [E] bool) for the E experiment names of the job."""
    dataset, ds_id, i, sig_index, other_sig_index, names = job
    if "error" in _STATE:
        raise RuntimeError(f"the worker could not load the model: {_STATE['error']}")
    meta, session = _STATE["meta"], _STATE["session"]

    def rng_for(name: str) -> np.random.Generator:
        return np.random.default_rng([SEED, ds_id, i, sum(name.encode())])

    pictures = make_pictures(_signal(dataset, sig_index), _signal(dataset, other_sig_index), i, rng_for)
    logits = np.empty((len(names), len(meta.tasks)), np.float32)
    blank = np.zeros(len(names), bool)
    for k, name in enumerate(names):
        logits[k], blank[k] = score_picture(pictures[name](), meta, session)
    return logits, blank


def run_experiments(parts: list[dict], model_dir: Path, data_dir: Path, workers: int, sha256: str | None = None, log=None) -> None:
    """Score every ECG of every part under its experiments; fills part["logits"] and part["blank"] (name -> array).

    parts: dicts with "dataset", "ds_id" (seed of the random changes), "frame" and "names".
    """
    jobs, owner = [], []
    for p, part in enumerate(parts):
        index = part["frame"]["sig_index"].to_numpy()
        n = len(index)
        for i in range(n):
            jobs.append((part["dataset"], part["ds_id"], i, int(index[i]), int(index[other_index(i, n)]), tuple(part["names"])))
            owner.append(p)
    results: list = []
    t0 = time.time()

    def collect(stream) -> None:
        for k, result in enumerate(stream, 1):
            results.append(result)
            if log and (k % 25 == 0 or k == len(jobs)):
                log(f"{k}/{len(jobs)} ECGs, {time.time() - t0:.0f} s")

    if workers <= 1:
        _init_worker(str(model_dir), str(data_dir), sha256)
        collect(map(_score_ecg, jobs))
    else:
        # "spawn": a fresh interpreter per worker, so no thread of this process is copied into it.
        # A ProcessPoolExecutor notices a worker that ended (multiprocessing.Pool would wait for its result for ever).
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker, initargs=(str(model_dir), str(data_dir), sha256)) as pool:
            try:
                collect(pool.map(_score_ecg, jobs))  # results come back in the order of the jobs
            except BrokenProcessPool as exc:
                raise StressError(WORKER_ENDED) from exc
    for p, part in enumerate(parts):
        mine = [r for r, o in zip(results, owner) if o == p]
        part["logits"] = {name: np.stack([r[0][k] for r in mine]) for k, name in enumerate(part["names"])}
        part["blank"] = {name: np.array([bool(r[1][k]) for r in mine]) for k, name in enumerate(part["names"])}


# ---------------------------------------------------------------------------------------------
# Summary numbers
# ---------------------------------------------------------------------------------------------
def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC by ranks (ties get the mean rank); y is 0/1 without NaN, with both classes."""
    from scipy.stats import rankdata

    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC over the entries with a label (y not NaN). NaN with fewer than 10 labels or only one class."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = ~np.isnan(y)
    if ok.sum() < 10 or len(set(y[ok])) < 2:
        return float("nan")
    return _auc(y[ok], p[ok])


def paired_ci(y: np.ndarray, p0: np.ndarray, p1: np.ndarray, n_boot: int = N_BOOT, seed: int = 7) -> tuple[float, float] | None:
    """95% interval of AUROC(p1) - AUROC(p0) from resampling the ECGs (both pictures of an ECG stay together).

    A resample with only one class is skipped. None when no resample has both classes.
    """
    y, p0, p1 = np.asarray(y, dtype=float), np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    ok = ~np.isnan(y)
    y, p0, p1 = y[ok], p0[ok], p1[ok]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(_auc(y[i], p1[i]) - _auc(y[i], p0[i]))
    if not d:
        return None
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def bands(p: np.ndarray, thresholds: dict | None) -> np.ndarray:
    """Risk band of every probability ("low", "intermediate", "high", or None without thresholds)."""
    return np.array([risk_band(float(v), thresholds) for v in p], dtype=object)


def _share(mask: np.ndarray) -> float:
    return float(np.mean(mask)) if len(mask) else float("nan")


def head_summary(y, p0, p1, usable, thresholds: dict | None, baseline: bool = False, n_boot: int = N_BOOT) -> dict:
    """The numbers of one head in one experiment. Shifts and shares are fractions (0..1), NaN when not defined.

    y: labels (1, 0 or NaN) [N]. p0, p1: calibrated probabilities on the baseline page and on
    the changed page of the same ECGs. usable: which changed pictures pass the input check.
    """
    y, p0, p1 = np.asarray(y, dtype=float), np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    usable = np.asarray(usable, dtype=bool)
    pos, neg = y == 1, y == 0
    a0, a1 = auroc(y, p0), auroc(y, p1)
    if baseline:
        ci = (0.0, 0.0)
    elif math.isnan(a0) or math.isnan(a1):
        ci = None
    else:
        ci = paired_ci(y, p0, p1, n_boot)
    out = {
        "n": int((~np.isnan(y)).sum()),
        "n_pos": int(pos.sum()),
        "auroc": a1,
        "auroc_change": a1 - a0,
        "auroc_change_ci95": ci,
        "auroc_passed_only": auroc(y[usable], p1[usable]) if usable.sum() >= 30 else float("nan"),
        "mean_shift": float(np.mean(p1 - p0)),
        "mean_abs_shift": float(np.mean(np.abs(p1 - p0))),
        "mean_p_pos": float(p1[pos].mean()) if pos.any() else float("nan"),
        "mean_p_neg": float(p1[neg].mean()) if neg.any() else float("nan"),
        "pos_high": float("nan"),
        "pos_low": float("nan"),
        "neg_high": float("nan"),
        "band_changed": float("nan"),
    }
    b0, b1 = bands(p0, thresholds), bands(p1, thresholds)
    if len(b1) and b1[0] is not None:
        out.update(pos_high=_share(b1[pos] == "high"), pos_low=_share(b1[pos] == "low"), neg_high=_share(b1[neg] == "high"), band_changed=_share(b0 != b1))
    return out


def classify(pass_rate: float, auroc_changes, mean_shifts, mean_abs_shifts) -> dict:
    """The class of an experiment from the numbers of the main heads (fractions, NaN is ignored).

    Returns max_auroc_drop (None when no head has an AUROC), accuracy_kept and "class" (A, B or C).
    """
    drops = [-d for d in auroc_changes if d is not None and math.isfinite(d)]
    shifts = [abs(s) for s in mean_shifts if s is not None and math.isfinite(s)]
    abs_shifts = [s for s in mean_abs_shifts if s is not None and math.isfinite(s)]
    drop = max(drops) if drops else None
    strong = (bool(abs_shifts) and max(abs_shifts) >= RULE["mean_abs_shift_points_max"] / 100.0) or (bool(shifts) and max(shifts) >= RULE["mean_shift_points_max"] / 100.0)
    bad = (drop is not None and drop > RULE["auroc_drop_max"]) or strong
    if pass_rate >= RULE["pass_rate_min"]:
        cls = "C" if bad else "A"
    else:
        cls = "B"
    return {"max_auroc_drop": drop, "accuracy_kept": not bad, "class": cls}


def _num(x, digits: int = 4):
    """A number for the JSON: rounded, None for NaN or None."""
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), digits) + 0.0  # + 0.0 turns -0.0 into 0.0


def _head_json(sample: str, dataset: str, s: dict) -> dict:
    ci = s["auroc_change_ci95"]
    return {
        "sample": sample,
        "dataset": dataset,
        "n": s["n"],
        "n_pos": s["n_pos"],
        "auroc": _num(s["auroc"]),
        "auroc_change": _num(s["auroc_change"]),
        "auroc_change_ci95": None if ci is None else [_num(ci[0]), _num(ci[1])],
        "auroc_passed_only": _num(s["auroc_passed_only"]),
        "mean_shift_points": _num(100 * s["mean_shift"], 2),
        "mean_abs_shift_points": _num(100 * s["mean_abs_shift"], 2),
        "mean_p_pos_points": _num(100 * s["mean_p_pos"], 2),
        "mean_p_neg_points": _num(100 * s["mean_p_neg"], 2),
        "pos_in_high_band": _num(s["pos_high"]),
        "pos_in_low_band": _num(s["pos_low"]),
        "neg_in_high_band": _num(s["neg_high"]),
        "band_changed": _num(s["band_changed"]),
    }


def _worst(raw: dict, pass_rate: float, baseline: bool) -> dict:
    """The largest AUROC drop and the largest shifts over the heads in raw (head -> head_summary), and the rule."""
    rule = classify(pass_rate, [s["auroc_change"] for s in raw.values()], [s["mean_shift"] for s in raw.values()], [s["mean_abs_shift"] for s in raw.values()])
    drop_head = max((h for h in raw if math.isfinite(raw[h]["auroc_change"])), key=lambda h: -raw[h]["auroc_change"], default=None)
    shift_head = max(raw, key=lambda h: abs(raw[h]["mean_shift"]), default=None)
    return {
        "max_auroc_drop": _num(rule["max_auroc_drop"]),
        "max_auroc_drop_head": drop_head,
        "max_mean_shift_points": None if shift_head is None else _num(100 * raw[shift_head]["mean_shift"], 2),
        "max_mean_shift_head": shift_head,
        "max_mean_abs_shift_points": _num(100 * max((s["mean_abs_shift"] for s in raw.values()), default=float("nan")), 2),
        "accuracy_kept": None if baseline else rule["accuracy_kept"],
        "class": "ref" if baseline else rule["class"],
    }


def _calibrated(meta: ModelMeta, logits: np.ndarray, blank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(probabilities [N, T], usable [N]) as ecgai.meta gives them for every picture."""
    probs = np.stack([meta.probabilities(row) for row in logits])
    usable = np.array([meta.input_status(p, bool(b))["usable"] for p, b in zip(probs, blank)], dtype=bool)
    return probs, usable


def _labels(frame, head: str) -> np.ndarray:
    return frame[f"y_{head}"].to_numpy(dtype=float)


def build_report(meta: ModelMeta, model_sha256: str, main: dict, second: dict | None, limit: int = 0, n_boot: int = N_BOOT) -> dict:
    """The report (the JSON without the time stamp) from the scored parts.

    main: {"ptbxl": part, "chongqing": part}; second: {"ptbxl": part} or None when no experiment
    of the second sample was run. A part is a dict with "frame", "names", "logits" and "blank"
    (see run_experiments).
    """
    tasks = {t.key: (k, t) for k, t in enumerate(meta.tasks)}
    check = meta.input_check or None

    def trained(head: str) -> bool:
        return head in tasks and tasks[head][1].trained

    cal: dict = {}
    for sample, parts in (("main", main), ("second", second or {})):
        for dataset, part in parts.items():
            for name in part["names"]:
                cal[sample, dataset, name] = _calibrated(meta, part["logits"][name], part["blank"][name])

    def summary(sample: str, dataset: str, part: dict, head: str, name: str) -> dict | None:
        if not trained(head):
            return None
        k, task = tasks[head]
        p0, (p1, usable) = cal[sample, dataset, "baseline"][0][:, k], cal[sample, dataset, name]
        return head_summary(_labels(part["frame"], head), p0, p1[:, k], usable, task.thresholds, baseline=name == "baseline", n_boot=n_boot)

    names = [e for e in EXPERIMENTS if e in main["ptbxl"]["names"]]
    experiments = []
    for name in names:
        usable = {d: cal["main", d, name][1] for d in DATASETS}
        n = sum(len(u) for u in usable.values())
        pass_rate = float(sum(u.sum() for u in usable.values()) / n)
        entry = {
            "name": name,
            "description": EXPERIMENTS[name],
            "n_pictures": n,
            "n_blank": int(sum(main[d]["blank"][name].sum() for d in DATASETS)),
            "input_check_pass": {"all": _num(pass_rate), **{d: _num(float(usable[d].mean())) for d in DATASETS}},
        }
        heads, raw = {}, {}
        for dataset, head in MAIN_HEADS:
            s = summary("main", dataset, main[dataset], head, name)
            if s is None:
                continue
            raw[head] = s
            heads[head] = _head_json("main", dataset, s)
            if name in TWO_ECG_EXPERIMENTS:  # also against the labels of the second ECG of the picture
                y = _labels(main[dataset]["frame"], head)
                yb = y[[other_index(i, len(y)) for i in range(len(y))]]
                heads[head]["auroc_other_ecg"] = _num(auroc(yb, cal["main", dataset, name][0][:, tasks[head][0]]))
        if second and name in second["ptbxl"]["names"]:
            raw2 = {}
            for head in SECOND_HEADS:
                s = summary("second", "ptbxl", second["ptbxl"], head, name)
                if s is not None:
                    raw2[head] = s
                    heads[head] = _head_json("second", "ptbxl", s)
            # The same limits on the heads of the second sample. They are NOT part of the class.
            worst2 = _worst(raw2, 1.0, name == "baseline")
            del worst2["class"]
            entry["second_sample"] = {"n_pictures": len(second["ptbxl"]["frame"]), "input_check_pass": _num(float(cal["second", "ptbxl", name][1].mean())), **worst2}
        entry["heads"] = heads
        entry.update(_worst(raw, pass_rate, name == "baseline"))
        experiments.append(entry)

    def positives(frame, heads) -> dict:
        return {h: int((_labels(frame, h) == 1).sum()) for h in heads if f"y_{h}" in frame.columns}

    samples = {
        "main": {
            "seed": SEED,
            "n": sum(len(main[d]["frame"]) for d in DATASETS),
            "ptbxl": {"n": len(main["ptbxl"]["frame"]), "n_pos": positives(main["ptbxl"]["frame"], [h for d, h in MAIN_HEADS if d == "ptbxl"])},
            "chongqing": {"n": len(main["chongqing"]["frame"]), "n_pos": positives(main["chongqing"]["frame"], [h for d, h in MAIN_HEADS if d == "chongqing"])},
        },
        "second": None,
    }
    if second:
        frame = second["ptbxl"]["frame"]
        samples["second"] = {"seed": SEED + 1, "n": len(frame), "ptbxl": {"n": len(frame), "n_pos": positives(frame, SECOND_HEADS)}, "experiments": [e for e in EXPERIMENTS if e in second["ptbxl"]["names"]]}
    return {
        "what": "Stress test of scripts/stress_test.py: the same ECGs drawn with one change at a time. All pictures are generated; no real photograph.",
        "model": {"name": meta.model_name, "created_utc": meta.created_utc, "backbone": meta.backbone, "sha256": model_sha256},
        "input_check": None if not check else {"task": check.get("task"), "threshold": check.get("threshold")},
        "limit": int(limit) if limit else None,
        "samples": samples,
        "main_heads": [{"head": h, "short": SHORT[h], "dataset": d, "trained": trained(h)} for d, h in MAIN_HEADS],
        "second_heads": [{"head": h, "dataset": "ptbxl", "trained": trained(h)} for h in SECOND_HEADS],
        "bootstrap": {"n_resamples": n_boot, "seed": 7, "interval": "2.5 to 97.5 percentile"},
        "units": "auroc and shares are fractions (0 to 1); *_points are percentage points of the calibrated probability",
        "rule": RULE,
        "experiments": experiments,
    }


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------
def to_json(obj, compact_depth: int = 4, _depth: int = 0) -> str:
    """JSON text with one space of indent; anything nested `compact_depth` levels deep is written on one line."""
    if _depth >= compact_depth or not isinstance(obj, (dict, list)) or not obj:
        return json.dumps(obj, allow_nan=False)
    pad, end = " " * (_depth + 1), " " * _depth
    if isinstance(obj, dict):
        items = [f"{pad}{json.dumps(str(k))}: {to_json(v, compact_depth, _depth + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    return "[\n" + ",\n".join(pad + to_json(v, compact_depth, _depth + 1) for v in obj) + "\n" + end + "]"


def markdown_table(report: dict) -> str:
    """A Markdown table of a report: one row per experiment."""

    def cell(value, fmt: str) -> str:
        return "n/a" if value is None else format(value, fmt)

    heads = [h for _, h in MAIN_HEADS]
    lines = [
        "| Change | Pass % | " + " | ".join(SHORT[h] for h in heads) + " | Max drop | Max shift | Class |",
        "|---|" + "---:|" * (len(heads) + 3) + ":---:|",
    ]
    for e in report["experiments"]:
        reference = e["class"] == "ref"
        aucs = [cell((e["heads"].get(h) or {}).get("auroc"), ".3f") for h in heads]
        passed = e["input_check_pass"]["all"]
        row = [
            e["description"],
            cell(None if passed is None else 100 * passed, ".1f"),
            *aucs,
            "" if reference else cell(e.get("max_auroc_drop"), ".3f"),
            "" if reference else cell(e.get("max_mean_shift_points"), "+.1f"),
            e["class"],
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


WORKER_ENDED = "a worker process ended before it gave its result (killed, out of memory, or an error printed above). Nothing was written. Run again; --workers 1 needs the least memory."
NO_INPUT_CHECK = "note: this model has no input check. Every picture that is not blank counts as passed, so no experiment can get class B."


def table_notes(report: dict) -> list[str]:
    """What the table does not show: a model without an input check, and class A experiments whose second sample heads move beyond the limits."""
    notes = []
    if "input_check" in report and not report["input_check"]:
        notes.append(NO_INPUT_CHECK)
    names = [e["name"] for e in report["experiments"] if e.get("class") == "A" and (e.get("second_sample") or {}).get("accuracy_kept") is False]
    if names:
        notes.append(f"note: class A covers the five main heads only. The heads of the second sample (lvh, low_voltage, av_block_1) move beyond the limits in: {', '.join(names)}. See second_sample in the JSON.")
    return notes


def _print_table(report: dict) -> None:
    """The table on stdout, the notes on stderr."""
    table, notes = markdown_table(report), table_notes(report)  # both before anything is printed
    print(table)
    for line in notes:
        _log(line)


def check_output(path: Path) -> None:
    """Raise StressError when the file `path` cannot be written later, so a long run is not lost at its end."""
    if path.is_dir():
        raise StressError(f"{path} is a folder. Give a file name.")
    folder = path.parent
    while not folder.exists():  # the nearest folder that exists; the folders below it are made after the run
        folder = folder.parent
    if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
        raise StressError(f"{path} cannot be written: {folder} is not a folder that can be written to")


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def run(model_dir: Path, data_dir: Path, names: list[str], limit: int = 0, workers: int = 2, n_boot: int = N_BOOT, log=_log) -> tuple[dict, dict]:
    """Run the experiments `names` (baseline included) and return (report, raw arrays for --logits-out)."""
    check_data(data_dir)
    meta, _ = load_model(model_dir)  # checks the folder before any worker starts
    sha256 = file_sha256(model_dir / "model.onnx")
    main_frames, second_frames = load_main_sample(data_dir), load_second_sample(data_dir)
    if limit:
        main_frames = {d: f.iloc[:limit].reset_index(drop=True) for d, f in main_frames.items()}
        second_frames = {d: f.iloc[:limit].reset_index(drop=True) for d, f in second_frames.items()}
    main = {d: {"dataset": d, "ds_id": k, "frame": main_frames[d], "names": names} for k, d in enumerate(DATASETS)}
    second_names = [e for e in SECOND_EXPERIMENTS if e in names]
    second = None
    if len(second_names) > 1:  # more than the baseline
        second = {"ptbxl": {"dataset": "ptbxl", "ds_id": len(DATASETS), "frame": second_frames["ptbxl"], "names": second_names}}
    parts = list(main.values()) + (list(second.values()) if second else [])
    pictures = sum(len(p["frame"]) * len(p["names"]) for p in parts)
    log(f"model {meta.model_name} ({model_dir}), {len(names)} experiments, {pictures} pictures, {max(workers, 1)} worker(s)")
    run_experiments(parts, model_dir, data_dir, workers, sha256, log)
    log("summary numbers ...")
    report = build_report(meta, sha256, main, second, limit, n_boot)
    arrays = {}
    for sample, group in (("main", main), ("second", second or {})):
        for dataset, part in group.items():
            for name in part["names"]:
                arrays[f"{sample}/{dataset}/{name}/logits"] = part["logits"][name]
                arrays[f"{sample}/{dataset}/{name}/blank"] = part["blank"][name]
    return report, arrays


def parse_only(text: str) -> list[str]:
    """The experiments of --only in report order, baseline first. Empty text: all."""
    wanted = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in wanted if x not in EXPERIMENTS]
    if unknown:
        raise StressError(f"unknown experiment(s) {', '.join(unknown)}. Known: {', '.join(EXPERIMENTS)}")
    return [e for e in EXPERIMENTS if not wanted or e in wanted or e == "baseline"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", metavar="DIR", type=Path, default=ROOT / "web" / "model", help="folder with model.onnx and model_meta.json (default: web/model)")
    ap.add_argument("--out", metavar="FILE", type=Path, default=None, help="where the JSON report is written (needed unless --from-json is given)")
    ap.add_argument("--limit", metavar="N", type=int, default=0, help="only the first N ECGs of each part of each sample (default: all)")
    ap.add_argument("--only", metavar="NAMES", default="", help="comma separated experiment names (the baseline is always included; default: all)")
    ap.add_argument("--workers", type=int, default=2, help="processes that draw and score (default: 2; 1 runs in this process)")
    ap.add_argument("--table", action="store_true", help="print a Markdown table of the report to stdout")
    ap.add_argument("--from-json", metavar="FILE", type=Path, default=None, help="print the table of this report and run nothing")
    ap.add_argument("--data-dir", metavar="DIR", type=Path, default=ROOT / "data" / "processed", help="folder with the processed data (default: data/processed)")
    ap.add_argument("--logits-out", metavar="FILE", type=Path, default=None, help="also save the raw logits and blank flags of every picture (.npz)")
    args = ap.parse_args(argv)
    try:
        if args.from_json is not None:
            if not args.from_json.is_file():
                raise StressError(f"{args.from_json} not found")
            try:
                _print_table(json.loads(args.from_json.read_text()))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise StressError(f"{args.from_json} is not a report of this script ({type(exc).__name__}: {exc})") from exc
            return 0
        if args.out is None:
            raise StressError("give --out FILE for the JSON report (or --from-json FILE to print the table of an earlier run)")
        if args.limit < 0:
            raise StressError("--limit must be 0 or more")
        for path in (args.out, args.logits_out):
            if path is not None:
                check_output(path)
        t0 = time.time()
        report, arrays = run(args.model_dir, args.data_dir, parse_only(args.only), args.limit, args.workers)
    except StressError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_json({"created_utc": stamp, **report}) + "\n")
    _log(f"wrote {args.out} ({len(report['experiments'])} experiments) in {time.time() - t0:.0f} s")
    if args.logits_out is not None:
        args.logits_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.logits_out, **arrays)
        _log(f"wrote {args.logits_out}")
    if args.limit:
        _log(f"note: --limit {args.limit} was used. With so few ECGs the AUROCs and the classes mean little.")
    if not report["input_check"] and not args.table:  # with --table it is one of the notes of the table
        _log(NO_INPUT_CHECK)
    if args.table:
        _print_table(json.loads(args.out.read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
