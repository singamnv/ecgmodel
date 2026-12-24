"""Numbers that the README and the page quote and that no other report holds, from stored logits.

    .venv/bin/python scripts/extra_report.py [--logits FILE] [--model-dir DIR] [--data-dir DIR]
                                             [--export-report FILE] [--out FILE]

Why
    The export writes its numbers to reports/export_report.json. Some sentences of the README
    and of the page use numbers that are not in that file: how often the rule that hides the
    new AF rows misses, the OMI row next to the hospital's STEMI diagnosis, the OMI row on old
    infarcts, and others. This script computes them and writes reports/extra_report.json, so
    that each of these sentences has a file behind it.

No model runs here
    The export saves the raw logits of every validation and test ECG (export_logits.npz next
    to the checkpoint). The script reads them, applies the calibration and the cuts of
    model_meta.json, and counts ECGs. Labels come from the processed manifests. Three columns
    come from the raw files: the STEMI, NSTEMI and Paced columns and the time to angiography of
    the Chongqing table, and the infarction stage of the PTB-XL database file. It takes a few
    seconds.

The method check comes first
    For every head with bands the script counts, on validation and on test, how many ECGs
    fall in each band and how many of them have the finding. The export stored the same counts
    in model_meta.json. If one count differs, the logits, the manifests and the model do not
    belong together: the script prints one line, writes nothing and ends with code 2. The
    counts of the OMI row on test are written to the report ("method_check"), next to the
    stored ones. The export report must also name the sha256 of this model_meta.json.

Kinds of picture
    clean         the clean page of every ECG
    photo         the simulated photo of every ECG
    varied        the varied page of every ECG (test only)
    one_per_ecg   one picture per ECG as the export chooses it: the simulated photo when a fixed
                  hash of the ECG id is odd, the clean page otherwise. The band counts of the
                  README table use this choice.
    Every block of the report says which kind it uses ("pictures").

The blocks ("val" is the validation split, "test" the test split)
    sinus_rule                      The rule that hides both new AF rows: it fires when the
                                    atrial fibrillation or flutter row or the paced rhythm row
                                    is in its high band (ecgai.meta.sinus_only_rule_fires). On
                                    ECGs labeled with AF or flutter, and on ECGs labeled paced:
                                    how many the rule misses, how many of the missed ones show a
                                    new AF row in its high band, and what the row of that label
                                    misses alone. On the index ECGs of the new AF labels: how
                                    many the rule hides by mistake.
    omi_vs_stemi_diagnosis          Chongqing ECGs with an OMI label. How many OMI ECGs the
                                    hospital's STEMI diagnosis marks and at which specificity,
                                    the same for the OMI high band, the bands of the OMI ECGs
                                    with an NSTEMI diagnosis, and the bands of the ECGs with a
                                    STEMI diagnosis and a negative OMI label.
    omi_on_ptbxl                    The OMI row on PTB-XL ECGs, which have no angiography: who
                                    is in the high band, and the bands of infarcts in the
                                    chronic stage (stage III or II to III in the field
                                    infarction_stadium1), of infarcts with stage "unknown", and
                                    of ECGs without an infarction or ischemia statement.
    acute_mi_by_time                Chongqing ECGs of the acute MI row by the time to
                                    angiography: up to 24 hours and more than 24 hours. Share
                                    with an acute MI diagnosis and mean predicted probability.
    rare_labels                     The two rows without bands (acute MI pattern, low QRS
                                    voltage): the probabilities of ECGs with the label and of
                                    ECGs without it, and how rare the label is.
    omi_above_acute_mi              Chongqing ECGs whose OMI probability is above their acute
                                    MI probability.
    auroc_drop                      Copied from the export report: the drop of the test AUROC
                                    from clean pages to photos and to varied pages, over the
                                    heads of the README results table.
    omi_negatives_without_acute_mi  Chongqing ECGs with a negative OMI label: the share
                                    without an acute MI diagnosis, per split.
    omi_paced                       Chongqing ECGs with an OMI label that the table flags as
                                    Paced: how many are an OMI, and their bands.

The numbers
    Every count is a number of ECGs. A share is k / n as a fraction from 0 to 1, rounded to 4
    decimals. A probability is the calibrated output of a head, also from 0 to 1, rounded to 6
    decimals. An AUROC drop is rounded to 4 decimals. A value that cannot be computed (no ECG
    in the group) is null.
    The input check of the page is not applied: every picture counts, also one that the page
    would refuse as not being an ECG page.
    Every ECG counts once. The script stops when the logits hold an ECG id twice or a value
    that is not a finite number in the column of a trained head.

The file
    The JSON names every input file by its path inside the repository and its sha256. It holds
    no time stamp of the run and no path of this machine, so a second run on the same inputs
    writes the same bytes. The only time in it is the creation time of the model, copied from
    model_meta.json. One summary line per block goes to stdout.

Options
    --logits FILE         export_logits.npz of the export (default: runs/image_cpu_convnext_atto/export_logits.npz)
    --model-dir DIR       folder with model_meta.json (default: web/model)
    --data-dir DIR        folder with processed/<dataset>/manifest.csv, raw/chongqing/csv/CSV/train.csv
                          and the PTB-XL database file under raw/ptb-xl (default: data)
    --export-report FILE  export_report.json of the same export (default: reports/export_report.json)
    --out FILE            where the JSON is written (default: reports/extra_report.json)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.meta import BANDS, RHYTHM_GATE_TASKS, SINUS_ONLY_TASKS, ModelMeta, parse_meta_json  # noqa: E402

LOW, INTERMEDIATE, HIGH = 0, 1, 2  # band codes: the index into ecgai.meta.BANDS
SPLITS = ("val", "test")
SPLIT_NAMES = {"val": "validation", "test": "test", "train": "training"}
RENDERINGS = {"val": ("clean", "photo"), "test": ("clean", "photo", "varied")}  # the logits the export saves
ONE_PER_ECG = "one_per_ecg"
PICTURES = {
    "clean": "clean pages",
    "photo": "simulated photos",
    "varied": "varied pages",
    ONE_PER_ECG: "one picture per ECG as the export chooses it (the clean page or the simulated photo, by a fixed hash of the ECG id)",
}
PICTURES_PER_KIND = {**PICTURES, "varied": "varied pages (test split only)"}  # "pictures" of a block that goes through every kind
DATASETS = ("ptbxl", "chongqing", "mimic_iv_ecg")
DAY_MINUTES = 24 * 60  # the 24 hour window of the OMI label (ecgai.data.chongqing.MAX_MINUTES_BEFORE_ANGIO)
CHRONIC_STAGES = ("Stadium III", "Stadium II-III")  # values of infarction_stadium1 in the PTB-XL database file
UNKNOWN_STAGE = "unknown"
RARE_HEADS = ("acute_mi_pattern", "low_voltage")  # the two rows of the page without bands
BAND_HEADS = ("omi",) + RHYTHM_GATE_TASKS + SINUS_ONLY_TASKS  # heads whose bands the blocks use
PROBABILITY_HEADS = ("acute_mi",) + RARE_HEADS  # heads whose probability the blocks use
TABLE_GROUPS = ("target", "finding")  # the heads of the README results table (scripts/results_table.py)
SHARE_DIGITS, PROBABILITY_DIGITS, AUROC_DIGITS = 4, 6, 4


class ExtraReportError(Exception):
    """A problem the user can fix (a missing input, files that do not belong together). Exit code 2."""


# ---------------------------------------------------------------------------------------------
# Probabilities, bands, and the choice of one picture per ECG: the rules of the export
# ---------------------------------------------------------------------------------------------
def probabilities(logits: np.ndarray, calibration: Mapping) -> np.ndarray:
    """Calibrated probabilities sigmoid(a * logit + b) as float64, the formula of ecgai.train.calibration.apply_platt."""
    return expit(float(calibration["a"]) * np.asarray(logits, dtype=np.float64) + float(calibration["b"]))


def band_codes(prob: np.ndarray, thresholds: Mapping) -> np.ndarray:
    """Band of every probability as a code: 0 low, 1 intermediate, 2 high (the rule of ecgai.meta.risk_band).

    The low cut is the smaller of the two thresholds and the high cut the larger one.
    High is p >= high cut, low is p < low cut, everything else is intermediate.
    """
    a, b = (float(thresholds[point]["threshold"]) for point in ("sens90", "spec90"))
    lo, hi = min(a, b), max(a, b)
    prob = np.asarray(prob, dtype=np.float64)
    return np.where(prob >= hi, HIGH, np.where(prob < lo, LOW, INTERMEDIATE)).astype(np.int8)


def rendering_choice(ecg_uids: Sequence[str], n: int = 2) -> np.ndarray:
    """Which of n renderings stands for each ECG: the fixed hash of ecgai.train.export.rendering_choice.

    With the two renderings of the export, 0 is the clean page and 1 the simulated photo.
    """
    values = [int.from_bytes(hashlib.blake2b(f"rendering|{u}".encode("utf-8"), digest_size=8).digest(), "little") % int(n) for u in ecg_uids]
    return np.asarray(values, dtype=np.int64)


def one_per_ecg(clean: np.ndarray, photo: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """Row i of the result is row i of `photo` where choice[i] is 1 and of `clean` where it is 0."""
    return np.where(np.asarray(choice).reshape(-1, 1) == 1, photo, clean)


# ---------------------------------------------------------------------------------------------
# Small helpers for the numbers of the JSON
# ---------------------------------------------------------------------------------------------
def share(k: int, n: int) -> float | None:
    """k / n rounded to 4 decimals; None without ECGs."""
    return round(int(k) / int(n), SHARE_DIGITS) + 0.0 if n else None


def k_of_n(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "share": share(k, n)}


def _probability(x) -> float | None:
    """A probability for the JSON: rounded to 6 decimals, None when there is none."""
    return round(float(x), PROBABILITY_DIGITS) + 0.0 if x is not None and math.isfinite(x) else None


def _count(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))


def band_tally(codes: np.ndarray, mask: np.ndarray) -> dict:
    """How many ECGs of `mask` are in each band: {"low": int, "intermediate": int, "high": int}."""
    return {band: _count(mask & (codes == i)) for i, band in enumerate(BANDS)}


def band_counts(labels: np.ndarray, codes: np.ndarray) -> dict:
    """Labeled ECGs per band, as model_meta.json stores them: {"low": {"n", "n_pos"}, "intermediate": ..., "high": ...}.

    labels: 1.0, 0.0 or NaN per ECG. An ECG without a label (NaN) is not counted.
    """
    labels = np.asarray(labels, dtype=np.float64)
    labeled, pos = ~np.isnan(labels), labels == 1.0
    return {band: {"n": _count(labeled & (codes == i)), "n_pos": _count(pos & (codes == i))} for i, band in enumerate(BANDS)}


# ---------------------------------------------------------------------------------------------
# The method check
# ---------------------------------------------------------------------------------------------
def _bands_text(bands: Mapping) -> str:
    return ", ".join(f"{band} {bands[band]['n_pos']} of {bands[band]['n']}" for band in BANDS)


def check_method(recomputed: Mapping[str, Mapping[str, dict]], stored: Mapping[str, Mapping[str, dict | None]]) -> dict:
    """Compare the band counts recomputed from the logits with the ones stored in the metadata.

    recomputed, stored: {head: {split: {"low": {"n", "n_pos"}, "intermediate": ..., "high": ...}}}.
    A stored entry that is None (the metadata holds no counts for it) is not compared.
    Raises ExtraReportError when a count differs, or when the OMI counts on test are not stored.
    Returns the "method_check" entries of the report.
    """
    pairs = [(head, split) for head in recomputed for split in recomputed[head] if stored.get(head, {}).get(split) is not None]
    if ("omi", "test") not in pairs:
        raise ExtraReportError("method check not possible: model_meta.json stores no band counts of the OMI head on the test split")
    different = [(head, split) for head, split in pairs if recomputed[head][split] != stored[head][split]]
    if different:
        head, split = ("omi", "test") if ("omi", "test") in different else different[0]
        raise ExtraReportError(
            f"method check failed: the band counts recomputed from the logits differ from model_meta.json for {len(different)} of {len(pairs)} tables, "
            f"for example {head} on {SPLIT_NAMES[split]} (with the finding: recomputed {_bands_text(recomputed[head][split])}; stored {_bands_text(stored[head][split])}). "
            "The logits, the manifests and the model do not belong together. Nothing was written."
        )
    return {
        "omi_test": {"recomputed": recomputed["omi"]["test"], "stored_in_model_meta": stored["omi"]["test"], "equal": True},
        "all_heads_with_bands": {"heads": sorted({head for head, _ in pairs}), "tables_compared": len(pairs), "tables_equal": len(pairs)},
    }


# ---------------------------------------------------------------------------------------------
# The blocks: each function counts on plain arrays with one entry per ECG
# ---------------------------------------------------------------------------------------------
def sinus_rule_counts(af: np.ndarray, paced: np.ndarray, index: Mapping[str, np.ndarray], gate_bands: Mapping[str, np.ndarray], risk_bands: Mapping[str, np.ndarray]) -> dict:
    """The rule that hides the new AF rows, on one split and one kind of picture.

    af, paced: bool [n]: the ECG is labeled with atrial fibrillation or flutter, or as paced.
    index: {head: bool [n]} for the two new AF heads: the ECG carries the label of that head,
        so it is an index ECG (sinus rhythm, no AF so far, not paced).
    gate_bands: {head: band codes [n]} of the heads in ecgai.meta.RHYTHM_GATE_TASKS.
    risk_bands: {head: band codes [n]} of the heads in ecgai.meta.SINUS_ONLY_TASKS.
    The rule fires when a gate head is in its high band. "missed" is an ECG of the group on
    which it does not fire, so the rule does not hide the new AF rows although they mean
    nothing there. The input check of the page is not applied.
    """
    fires = np.zeros(len(af), dtype=bool)
    for head in RHYTHM_GATE_TASKS:
        fires |= gate_bands[head] == HIGH

    def group(member: np.ndarray, own_row: str) -> dict:
        missed = member & ~fires
        out = {"n": _count(member), "rule_fires": _count(member & fires), "missed": _count(missed), "missed_share": share(_count(missed), _count(member))}
        out[f"missed_by_{own_row}_row_alone"] = _count(member & (gate_bands[own_row] != HIGH))
        for head in SINUS_ONLY_TASKS:
            out[f"missed_with_{head}_high"] = _count(missed & (risk_bands[head] == HIGH))
        return out

    hidden = {head: _count(index[head] & fires) for head in SINUS_ONLY_TASKS}
    return {
        "af_ecgs": group(af, "afib_flutter"),
        "paced_ecgs": group(paced, "paced"),
        "new_af_index_ecgs": {head: {"n": _count(index[head]), "hidden_by_mistake": hidden[head], "hidden_share": share(hidden[head], _count(index[head]))} for head in SINUS_ONLY_TASKS},
    }


def omi_vs_stemi_counts(omi: np.ndarray, stemi: np.ndarray, nstemi: np.ndarray, band: np.ndarray) -> dict:
    """The hospital's STEMI diagnosis and the OMI high band as two markers of the OMI label (one split).

    omi: the OMI label [n] (1.0, 0.0, NaN). Only ECGs with a label count.
    stemi, nstemi: bool [n], the STEMI and NSTEMI columns of the Chongqing table.
    band: band codes [n] of the OMI head.
    "marks_omi" is k OMI ECGs marked of n OMI ECGs. "specificity" is k ECGs not marked of n
    ECGs with a negative OMI label.
    """
    omi = np.asarray(omi, dtype=np.float64)
    pos, neg = omi == 1.0, omi == 0.0

    def marker(marked: np.ndarray) -> dict:
        return {"marks_omi": k_of_n(_count(pos & marked), _count(pos)), "specificity": k_of_n(_count(neg & ~marked), _count(neg))}

    def group(member: np.ndarray) -> dict:
        return {"n": _count(member), "bands": band_tally(band, member)}

    return {
        "ecgs_with_omi_label": {"n": _count(pos | neg), "n_omi": _count(pos)},
        "stemi_diagnosis": marker(stemi),
        "omi_high_band": marker(band == HIGH),
        "omi_with_nstemi_diagnosis": group(pos & nstemi),
        "omi_with_stemi_diagnosis": group(pos & stemi),
        "omi_with_neither_diagnosis": group(pos & ~stemi & ~nstemi),
        "stemi_diagnosis_without_omi": group(neg & stemi),
    }


def omi_on_ptbxl_counts(band: np.ndarray, acute: np.ndarray, infarct: np.ndarray, ischemia: np.ndarray, stage: np.ndarray) -> dict:
    """The OMI head on PTB-XL ECGs (one split).

    band: band codes [n] of the OMI head. acute, infarct, ischemia: the labels [n] (1.0, 0.0,
    NaN) of the acute MI pattern, of an infarction of any age, and of ischemic ST-T changes.
    stage: the field infarction_stadium1 of the PTB-XL database file [n], "" when empty.
    An infarct is an ECG with a positive infarction label. It is in the chronic stage when
    the field says stage III or II to III, and its stage is unknown when the field says so.
    """
    acute, infarct, ischemia = (np.asarray(x, dtype=np.float64) for x in (acute, infarct, ischemia))
    high, has_infarct = band == HIGH, infarct == 1.0

    def group(member: np.ndarray) -> dict:
        bands = band_tally(band, member)
        return {"n": _count(member), "bands": bands, "high_share": share(bands["high"], _count(member))}

    return {
        "ecgs": group(np.ones(len(band), dtype=bool)),
        "in_high_band": {"n": _count(high), "with_acute_stage_label": _count(high & (acute == 1.0)), "with_infarction_statement": _count(high & has_infarct)},
        "infarct_chronic_stage": group(has_infarct & np.isin(stage, CHRONIC_STAGES)),
        "infarct_stage_unknown": group(has_infarct & (stage == UNKNOWN_STAGE)),
        "no_infarction_or_ischemia_statement": group((infarct == 0.0) & (acute == 0.0) & (ischemia == 0.0)),
    }


def acute_mi_by_time_counts(acute_mi: np.ndarray, minutes: np.ndarray, prob: np.ndarray) -> dict:
    """The acute MI label by the time from the ECG to angiography (one split).

    acute_mi: the label [n] (1.0, 0.0, NaN); ECGs without a label are left out.
    minutes: minutes from the ECG to angiography [n]. prob: acute MI probability [n].
    "within_24h" is up to 24 hours (the window of the OMI label), "beyond_24h" is more.
    """
    acute_mi, minutes, prob = (np.asarray(x, dtype=np.float64) for x in (acute_mi, minutes, prob))
    labeled = ~np.isnan(acute_mi)

    def group(member: np.ndarray) -> dict:
        n, n_pos = _count(member), _count(member & (acute_mi == 1.0))
        return {"n": n, "n_acute_mi": n_pos, "share": share(n_pos, n), "mean_predicted": _probability(prob[member].mean()) if n else None}

    largest = float(minutes[labeled].max()) if labeled.any() else None
    return {
        "all": group(labeled),
        "within_24h": group(labeled & (minutes <= DAY_MINUTES)),
        "beyond_24h": group(labeled & (minutes > DAY_MINUTES)),
        "largest_interval_minutes": None if largest is None else int(round(largest)),
        "largest_interval_days": None if largest is None else round(largest / DAY_MINUTES, 2),
    }


def rare_label_counts(labels: np.ndarray, prob: np.ndarray) -> dict:
    """The probabilities of a head on the ECGs with its label and on the ECGs without it (one split).

    labels: 1.0, 0.0 or NaN per ECG; NaN is left out. prob: calibrated probability [n].
    "one_in" is the prevalence as "1 in N": N is n / k rounded to a whole number (a half goes up).
    """
    labels, prob = np.asarray(labels, dtype=np.float64), np.asarray(prob, dtype=np.float64)
    pos, neg = prob[labels == 1.0], prob[labels == 0.0]
    k, n = int(pos.size), int(pos.size + neg.size)
    return {
        "with_label": {
            "n": k,
            "median": _probability(np.median(pos)) if k else None,
            "below_5_percent": _count(pos < 0.05),
            "below_10_percent": _count(pos < 0.10),
            "at_50_percent_or_more": _count(pos >= 0.5),
            "maximum": _probability(pos.max()) if k else None,
        },
        "without_label": {
            "n": int(neg.size),
            "median": _probability(np.median(neg)) if neg.size else None,
            "percentile_99": _probability(np.percentile(neg, 99)) if neg.size else None,
        },
        "prevalence": {"k": k, "n": n, "share": share(k, n), "one_in": int(math.floor(n / k + 0.5)) if k else None},
    }


def probability_on_group(prob: np.ndarray, member: np.ndarray) -> dict:
    """Median of a probability on the ECGs of `member`, and how many are below 5%."""
    values = np.asarray(prob, dtype=np.float64)[member]
    return {"n": int(values.size), "median": _probability(np.median(values)) if values.size else None, "below_5_percent": _count(values < 0.05)}


def above_counts(first: np.ndarray, second: np.ndarray, member: np.ndarray) -> dict:
    """k ECGs of `member` whose `first` probability is above their `second` probability, of n."""
    return k_of_n(_count(member & (np.asarray(first) > np.asarray(second))), _count(member))


def auroc_drop_stats(test_metrics: Mapping, heads: Sequence[tuple[str, str]]) -> dict:
    """The drop of the test AUROC from clean pages to photos and to varied pages.

    test_metrics: the "test" block of the export report: {"test_clean": {head: {"auroc": ...}},
    "test_photo": ..., "test_varied": ...}. heads: (key, name) of the heads to use.
    A drop is the AUROC on clean pages minus the AUROC on the other pictures, so a negative
    value means the head did better on the other pictures.
    """
    if not heads:
        raise ExtraReportError("the model has no trained head of the README results table")

    def auroc(condition: str, key: str) -> float:
        value = ((test_metrics.get(condition) or {}).get(key) or {}).get("auroc")
        if value is None:
            raise ExtraReportError(f"the export report holds no test AUROC of the head {key} in {condition}")
        return float(value)

    out: dict = {"heads": [key for key, _ in heads]}
    names = dict(heads)
    for rendering in ("photo", "varied"):
        drops = {key: auroc("test_clean", key) - auroc(f"test_{rendering}", key) for key, _ in heads}
        ranked = sorted(drops, key=lambda key: drops[key])  # sorted keeps the table order among equal drops
        values = np.array(list(drops.values()))

        def entry(key: str) -> dict:
            return {"head": key, "name": names[key], "drop": round(drops[key], AUROC_DIGITS) + 0.0}

        out[f"clean_to_{rendering}"] = {
            "mean": round(float(values.mean()), AUROC_DIGITS) + 0.0,
            "median": round(float(np.median(values)), AUROC_DIGITS) + 0.0,
            "smallest": entry(ranked[0]),
            "largest": entry(ranked[-1]),
            "per_head": {key: round(drops[key], AUROC_DIGITS) + 0.0 for key, _ in heads},
        }
    return out


def negatives_without_acute_mi(omi: np.ndarray, acute_mi: np.ndarray) -> dict:
    """Of the ECGs with a negative OMI label, how many carry no acute MI diagnosis."""
    negative = np.asarray(omi, dtype=np.float64) == 0.0
    without = _count(negative & (np.asarray(acute_mi, dtype=np.float64) == 0.0))
    return {"n_negatives": _count(negative), "without_acute_mi": without, "share": share(without, _count(negative))}


def omi_paced_counts(paced_flag: np.ndarray, omi: np.ndarray, band: np.ndarray) -> dict:
    """ECGs with an OMI label that the Chongqing table flags as Paced: how many are an OMI, and the bands.

    paced_flag: bool [n], the Paced column. omi: the OMI label [n] (1.0, 0.0, NaN).
    band: band codes [n] of the OMI head.
    """
    omi = np.asarray(omi, dtype=np.float64)
    flagged = paced_flag & ~np.isnan(omi)
    with_omi = flagged & (omi == 1.0)
    return {
        "paced_ecgs_with_omi_label": {"n": _count(flagged), "n_omi": _count(with_omi), "bands": band_tally(band, flagged)},
        "paced_omi_ecgs": {"n": _count(with_omi), "bands": band_tally(band, with_omi)},
    }


# ---------------------------------------------------------------------------------------------
# Reading the inputs
# ---------------------------------------------------------------------------------------------
class Scores:
    """Calibrated probabilities and band codes of one split on one kind of picture, one row per ECG."""

    def __init__(self, logits: np.ndarray, tasks: Sequence) -> None:
        self._logits = logits
        self._tasks = {t.key: (i, t) for i, t in enumerate(tasks)}
        self._prob: dict[str, np.ndarray] = {}
        self._band: dict[str, np.ndarray] = {}

    def prob(self, key: str) -> np.ndarray:
        if key not in self._prob:
            column, task = self._tasks[key]
            self._prob[key] = probabilities(self._logits[:, column], task.calibration)
        return self._prob[key]

    def band(self, key: str) -> np.ndarray:
        if key not in self._band:
            self._band[key] = band_codes(self.prob(key), self._tasks[key][1].thresholds)
        return self._band[key]


class Inputs:
    """Everything the report is computed from, read and joined by load_inputs."""

    def __init__(self, meta: ModelMeta, report: dict, frames: dict, scores: dict, chongqing: pd.DataFrame, raw_minutes: np.ndarray, files: dict) -> None:
        self.meta = meta
        self.report = report  # the export report
        self.frames = frames  # split -> DataFrame with one row per ECG, in the order of the logits
        self.scores = scores  # split -> kind of picture -> Scores
        self.chongqing = chongqing  # the whole Chongqing manifest (all splits)
        self.raw_minutes = raw_minutes  # the time to angiography of every row of the raw Chongqing table
        self.files = files  # name -> (path, folder the path is named from when it is outside the repository)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shown_path(path: Path, base: Path, root: Path = ROOT) -> str:
    """How the report names a file: its path inside the repository, with forward slashes.

    A file outside the repository is named by its path below `base` (the folder of its option)
    after the words "outside the repository", so the report never holds a path of this machine.
    The path is first taken as it is written (a data folder that is a link stays inside the
    repository), then with links followed.
    """
    for full in (Path(os.path.abspath(path)), Path(path).resolve()):
        for top in (Path(os.path.abspath(root)), Path(root).resolve()):
            if full.is_relative_to(top):
                return full.relative_to(top).as_posix()
    full, below = Path(os.path.abspath(path)), Path(os.path.abspath(base))
    return "outside the repository: " + (full.relative_to(below).as_posix() if full.is_relative_to(below) else full.name)


def find_ptbxl_database(data_dir: Path) -> Path:
    """The PTB-XL database file below <data-dir>/raw/ptb-xl: in that folder or in one folder below it."""
    folder = data_dir / "raw" / "ptb-xl"
    found = sorted(p for pattern in ("ptbxl_database.csv", "*/ptbxl_database.csv") for p in folder.glob(pattern) if p.is_file())
    if len(found) > 1:
        raise ExtraReportError(f"more than one ptbxl_database.csv below {folder}: {', '.join(str(p) for p in found)}. Keep one.")
    return found[0] if found else folder / "ptbxl_database.csv"


def data_files(data_dir: Path) -> dict:
    """name -> path of every data file the report reads. Raises ExtraReportError with all missing files in one line."""
    files = {f"manifest_{d}": data_dir / "processed" / d / "manifest.csv" for d in DATASETS}
    files["chongqing_table"] = data_dir / "raw" / "chongqing" / "csv" / "CSV" / "train.csv"
    files["ptbxl_database"] = find_ptbxl_database(data_dir)
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise ExtraReportError(
            f"data not found: {', '.join(missing)}. The report needs the three processed manifests ({data_dir}/processed/<dataset>/manifest.csv), "
            f"the Chongqing table ({data_dir}/raw/chongqing/csv/CSV/train.csv) and the PTB-XL database file (ptbxl_database.csv below {data_dir}/raw/ptb-xl)."
        )
    return files


def read_logits(path: Path) -> dict:
    """The arrays of an export_logits.npz, checked: ECG ids and one logits array [n, T] per split and kind of picture."""
    if not path.is_file():
        raise ExtraReportError(
            f"{path} not found. The export writes this file next to the checkpoint (python -m ecgai.train.export, without --no-logits). "
            "Run the export first, or give the file with --logits."
        )
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {name: z[name] for name in z.files}
    except (OSError, ValueError, zipfile.BadZipFile, pickle.UnpicklingError, AttributeError) as exc:
        raise ExtraReportError(f"{path} cannot be read as an .npz file ({type(exc).__name__}: {str(exc)[:200]})") from exc
    needed = ["task_keys"] + [f"{split}_ecg_uid" for split in SPLITS] + [f"{split}_{r}" for split in SPLITS for r in RENDERINGS[split]]
    missing = [name for name in needed if name not in arrays]
    if missing:
        raise ExtraReportError(f"{path} is not an export_logits.npz of this project: it has no array {', '.join(missing)}")
    n_tasks = len(arrays["task_keys"])
    for split in SPLITS:
        n = len(arrays[f"{split}_ecg_uid"])
        for r in RENDERINGS[split]:
            if arrays[f"{split}_{r}"].shape != (n, n_tasks):
                raise ExtraReportError(f"{path}: the array {split}_{r} has the shape {arrays[f'{split}_{r}'].shape}, expected {(n, n_tasks)} (ECGs, heads)")
    for split in SPLITS:  # an ECG in both splits is found later: the manifests put it in one split only
        ids = pd.Series(np.asarray(arrays[f"{split}_ecg_uid"]).astype(str))
        twice = ids[ids.duplicated()]
        if len(twice):
            raise ExtraReportError(f"{path}: the array {split}_ecg_uid holds an ECG id more than once ({twice.nunique()} ids, first: {twice.iloc[0]}). Every ECG must count once.")
    return arrays


def check_finite(arrays: Mapping[str, np.ndarray], trained: Sequence[bool], keys: Sequence[str], path: Path) -> None:
    """Stop when a logit of a trained head is not a finite number: no band and no probability can be computed from it."""
    columns = np.flatnonzero(np.asarray(trained, dtype=bool))
    for split in SPLITS:
        for r in RENDERINGS[split]:
            bad = ~np.isfinite(np.asarray(arrays[f"{split}_{r}"], dtype=np.float64)[:, columns])
            if bad.any():
                row, column = (int(i) for i in np.argwhere(bad)[0])
                raise ExtraReportError(
                    f"{path}: the array {split}_{r} holds values that are not finite numbers ({_count(bad)} in the columns of trained heads, "
                    f"first: head {keys[columns[column]]}, ECG {arrays[f'{split}_ecg_uid'][row]}). No band and no probability can be computed from them."
                )


def read_meta(model_dir: Path) -> ModelMeta:
    path = model_dir / "model_meta.json"
    if not path.is_file():
        raise ExtraReportError(f"{path} not found. --model-dir must be a folder with model_meta.json.")
    try:
        return ModelMeta.from_dict(parse_meta_json(path.read_bytes()))
    except ValueError as exc:
        raise ExtraReportError(f"{path} cannot be used: {exc}") from exc


def read_export_report(path: Path) -> dict:
    if not path.is_file():
        raise ExtraReportError(f"{path} not found. Give the export_report.json of the same export with --export-report.")
    try:
        report = json.loads(path.read_text())
    except ValueError as exc:
        raise ExtraReportError(f"{path} is not a JSON file ({exc})") from exc
    if not isinstance(report, dict) or not isinstance(report.get("test"), dict):
        raise ExtraReportError(f"{path} is not an export report of this project: it has no \"test\" block")
    return report


def _read_csv(path: Path, columns: Sequence[str], **options) -> pd.DataFrame:
    """A CSV file as a DataFrame; ExtraReportError when it cannot be read or a needed column is missing."""
    try:
        frame = pd.read_csv(path, **options)
    except (ValueError, OSError) as exc:  # pandas raises ValueError (ParserError, EmptyDataError) for a file it cannot parse
        raise ExtraReportError(f"{path} cannot be read as a CSV file ({str(exc)[:200]})") from exc
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ExtraReportError(f"{path} has no column {', '.join(missing)}")
    return frame


def read_manifests(files: Mapping[str, Path]) -> pd.DataFrame:
    """The three processed manifests as one DataFrame, indexed by the ECG id."""
    frames = [_read_csv(files[f"manifest_{d}"], ("ecg_uid", "dataset", "split"), dtype={"ecg_uid": str, "patient_uid": str}) for d in DATASETS]
    manifest = pd.concat(frames, ignore_index=True)
    if not manifest["ecg_uid"].is_unique:
        raise ExtraReportError("the manifests hold an ECG id more than once")
    return manifest.set_index("ecg_uid")


def read_chongqing_table(path: Path) -> pd.DataFrame:
    """The raw Chongqing table, indexed by the ECG id of the manifest ("chongqing:" and the record number)."""
    table = _read_csv(path, ("ecg_row_record", "Time_Interval", "STEMI", "NSTEMI", "Paced"), dtype={"Patient_id": str, "ecg_row_record": str})
    table.index = "chongqing:" + table["ecg_row_record"].str.replace(".dat", "", regex=False)
    if not table.index.is_unique:
        raise ExtraReportError(f"{path} holds a record more than once (column ecg_row_record, first: {table['ecg_row_record'][table.index.duplicated()].iloc[0]})")
    return table


def read_ptbxl_stage(path: Path) -> pd.Series:
    """The field infarction_stadium1 of the PTB-XL database file, "" when empty, indexed by the ECG id of the manifest."""
    db = _read_csv(path, ("ecg_id", "infarction_stadium1"), usecols=lambda c: c in ("ecg_id", "infarction_stadium1"))
    if db["ecg_id"].isna().any() or db["ecg_id"].duplicated().any():
        raise ExtraReportError(f"{path} holds an ECG without an ecg_id, or an ecg_id more than once")
    return pd.Series(db["infarction_stadium1"].fillna("").astype(str).to_numpy(), index=[f"ptbxl:{int(i)}" for i in db["ecg_id"]])


def split_frame(split: str, uids: np.ndarray, manifest: pd.DataFrame, table: pd.DataFrame, stage: pd.Series) -> pd.DataFrame:
    """One row per ECG of the logits of one split, in their order: the manifest row, the raw Chongqing columns, the PTB-XL stage."""
    uids = np.asarray(uids).astype(str)
    unknown = uids[~pd.Index(uids).isin(manifest.index)]
    if len(unknown):
        raise ExtraReportError(f"{len(unknown)} of {len(uids)} {SPLIT_NAMES[split]} ECGs of the logits are not in the manifests (first: {unknown[0]}). The logits and the data do not belong together.")
    frame = manifest.loc[uids].copy()
    other = sorted(set(frame["split"]) - {split})
    if other:
        raise ExtraReportError(f"the manifests put {_count(frame['split'] != split)} {SPLIT_NAMES[split]} ECGs of the logits in another split ({', '.join(map(str, other))}). The logits and the data do not belong together.")
    cohort = (frame["dataset"] == "chongqing").to_numpy()
    raw = table.reindex(uids)
    if raw.loc[cohort, "Time_Interval"].isna().any():
        raise ExtraReportError(f"{_count(raw.loc[cohort, 'Time_Interval'].isna())} Chongqing {SPLIT_NAMES[split]} ECGs have no row with a time to angiography in the raw Chongqing table")
    frame["minutes"] = raw["Time_Interval"].to_numpy(dtype=np.float64)
    for name, column in (("stemi", "STEMI"), ("nstemi", "NSTEMI"), ("paced_flag", "Paced")):
        frame[name] = (raw[column] == 1).to_numpy() & cohort
    ptbxl = (frame["dataset"] == "ptbxl").to_numpy()
    stages = stage.reindex(uids)
    if stages[ptbxl].isna().any():
        raise ExtraReportError(f"{_count(stages[ptbxl].isna())} PTB-XL {SPLIT_NAMES[split]} ECGs are not in the PTB-XL database file")
    frame["stage"] = stages.fillna("").to_numpy()
    return frame


def load_inputs(logits_path: Path, model_dir: Path, data_dir: Path, report_path: Path) -> Inputs:
    """Read and join every input. Raises ExtraReportError with one clear line for a missing or unfit file."""
    logits_path, model_dir, data_dir, report_path = Path(logits_path), Path(model_dir), Path(data_dir), Path(report_path)
    arrays = read_logits(logits_path)
    meta = read_meta(model_dir)
    report = read_export_report(report_path)
    files = data_files(data_dir)

    keys, meta_keys = [str(k) for k in arrays["task_keys"]], [t.key for t in meta.tasks]
    if keys != meta_keys:
        raise ExtraReportError(f"{logits_path} and {model_dir / 'model_meta.json'} list different heads, so they are not from the same export")
    check_finite(arrays, [t.trained for t in meta.tasks], keys, logits_path)
    tasks = {t.key: t for t in meta.tasks}
    no_bands = [k for k in BAND_HEADS if k not in tasks or not tasks[k].trained or not tasks[k].thresholds]
    no_probability = [k for k in PROBABILITY_HEADS if k not in tasks or not tasks[k].trained]
    if no_bands or no_probability:
        parts = ([f"no bands for {', '.join(no_bands)}"] if no_bands else []) + ([f"no trained head {', '.join(no_probability)}"] if no_probability else [])
        raise ExtraReportError(f"the model in {model_dir} has {' and '.join(parts)}. This report needs them.")

    manifest, table, stage = read_manifests(files), read_chongqing_table(files["chongqing_table"]), read_ptbxl_stage(files["ptbxl_database"])
    frames, scores = {}, {}
    for split in SPLITS:
        uids = arrays[f"{split}_ecg_uid"].astype(str)
        frames[split] = split_frame(split, uids, manifest, table, stage)
        by_picture = {r: arrays[f"{split}_{r}"] for r in RENDERINGS[split]}
        by_picture[ONE_PER_ECG] = one_per_ecg(by_picture["clean"], by_picture["photo"], rendering_choice(uids))
        scores[split] = {r: Scores(x, meta.tasks) for r, x in by_picture.items()}
    all_files = {"logits": (logits_path, logits_path.parent), "model_meta": (model_dir / "model_meta.json", model_dir), "export_report": (report_path, report_path.parent)}
    all_files.update({name: (path, data_dir) for name, path in files.items()})
    return Inputs(
        meta=meta, report=report, frames=frames, scores=scores, chongqing=manifest[manifest["dataset"] == "chongqing"],
        raw_minutes=table["Time_Interval"].to_numpy(dtype=np.float64), files=all_files,
    )


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------
def _labels(frame: pd.DataFrame, key: str) -> np.ndarray:
    """The label column of a head as float64 (1.0, 0.0, NaN); all NaN when no manifest has the column."""
    column = f"y_{key}"
    return frame[column].to_numpy(dtype=np.float64) if column in frame.columns else np.full(len(frame), np.nan)


def method_check(inp: Inputs, sha256: Mapping[str, str]) -> dict:
    """The "method_check" block. Raises ExtraReportError when the stored band counts are not reproduced."""
    heads = [t for t in inp.meta.tasks if t.trained and t.thresholds]
    recomputed = {t.key: {split: band_counts(_labels(inp.frames[split], t.key), inp.scores[split][ONE_PER_ECG].band(t.key)) for split in SPLITS} for t in heads}
    stored = {t.key: {"val": t.thresholds.get("bands"), "test": (t.thresholds.get("test") or {}).get("bands")} for t in heads}
    result = check_method(recomputed, stored)
    named = (inp.report.get("sha256") or {}).get("meta")
    if named is not None and named != sha256["model_meta"]:
        raise ExtraReportError(
            "the export report was written for another model_meta.json (it names the sha256 "
            f"{named}, the file has {sha256['model_meta']}). Give the export_report.json of the same export. Nothing was written."
        )
    return {
        "what": (
            "Before any block: the band counts of every head with bands, recomputed from the stored logits with the calibration and "
            "the cuts of model_meta.json, must equal the counts that the export stored in model_meta.json. The script stops when one differs."
        ),
        "pictures": PICTURES[ONE_PER_ECG],
        "passed": True,
        **result,
        "export_report_names_this_model_meta": None if named is None else True,
    }


def build_report(inp: Inputs) -> dict:
    """The whole report as a dict. The method check runs first and raises ExtraReportError when it fails."""
    sha256 = {name: sha256_file(path) for name, (path, _) in inp.files.items()}
    check = method_check(inp, sha256)

    frames, scores = inp.frames, inp.scores
    pictures_of = {split: RENDERINGS[split] + (ONE_PER_ECG,) for split in SPLITS}
    cohort = {split: (frames[split]["dataset"] == "chongqing").to_numpy() for split in SPLITS}
    ptbxl = {split: (frames[split]["dataset"] == "ptbxl").to_numpy() for split in SPLITS}

    def column(split: str, name: str) -> np.ndarray:
        return frames[split][name].to_numpy()

    def cohort_omi(split: str) -> np.ndarray:
        """The OMI label of the Chongqing ECGs; NaN for every other ECG."""
        return np.where(cohort[split], _labels(frames[split], "omi"), np.nan)

    sinus_rule = {
        "what": (
            "The rule that hides both new AF rows fires when the atrial fibrillation or flutter row or the paced rhythm row is in its high band. "
            "af_ecgs are ECGs labeled with atrial fibrillation or flutter, paced_ecgs are ECGs labeled paced. missed: the rule does not fire, so it does not hide the new AF rows although they mean nothing there. "
            "missed_with_..._high: missed ECGs whose new AF row is in its high band. "
            "missed_by_..._row_alone: what that one row would miss without the other. new_af_index_ecgs are the ECGs with the new AF label (sinus rhythm, no AF so far, not paced); there a rule that fires hides the rows by mistake. "
            "The input check of the page is not applied: a picture that the page would refuse counts as well."
        ),
        "pictures": PICTURES_PER_KIND,
    }
    for split in SPLITS:
        frame = frames[split]
        sinus_rule[split] = {
            picture: sinus_rule_counts(
                _labels(frame, "afib_flutter") == 1.0, _labels(frame, "paced") == 1.0, {head: ~np.isnan(_labels(frame, head)) for head in SINUS_ONLY_TASKS},
                {head: scores[split][picture].band(head) for head in RHYTHM_GATE_TASKS}, {head: scores[split][picture].band(head) for head in SINUS_ONLY_TASKS},
            )
            for picture in pictures_of[split]
        }

    omi_vs_stemi = {
        "what": (
            "Chongqing ECGs with an OMI label (ECG up to 24 hours before angiography). marks_omi: k of the n OMI ECGs are marked. specificity: k of the n ECGs with a negative OMI label are not marked. "
            "The STEMI and NSTEMI columns are the hospital's diagnosis for the stay, not a reading of the ECG."
        ),
        "pictures": PICTURES[ONE_PER_ECG],
        **{split: omi_vs_stemi_counts(cohort_omi(split), column(split, "stemi"), column(split, "nstemi"), scores[split][ONE_PER_ECG].band("omi")) for split in SPLITS},
    }

    omi_on_ptbxl = {
        "what": (
            "The OMI row on PTB-XL ECGs. PTB-XL has no angiography, so nothing here is an OMI label. in_high_band: how many of these ECGs carry the acute stage label (the label of the acute MI pattern row) and how many an infarction statement. "
            "infarct_chronic_stage: infarction statement with stage III or II to III in the field infarction_stadium1. infarct_stage_unknown: infarction statement with the stage \"unknown\". "
            "no_infarction_or_ischemia_statement: no infarction of any age, no acute MI pattern, no ischemic ST-T statement."
        ),
        "pictures": PICTURES["clean"],
    }
    for split in SPLITS:
        frame, member = frames[split], ptbxl[split]
        omi_on_ptbxl[split] = omi_on_ptbxl_counts(
            scores[split]["clean"].band("omi")[member], _labels(frame, "acute_mi_pattern")[member], _labels(frame, "mi_any")[member],
            _labels(frame, "ischemic_sttc")[member], column(split, "stage")[member],
        )

    beyond = _count(inp.raw_minutes > DAY_MINUTES)
    acute_mi_by_time = {
        "what": (
            "Chongqing ECGs of the acute MI row by the time from the ECG to angiography. within_24h: up to 24 hours, the group the OMI row is calibrated on. beyond_24h: more than 24 hours. "
            "share: ECGs with an acute MI diagnosis. mean_predicted: mean acute MI probability of the same ECGs. raw_file: every row of the Chongqing table, all splits."
        ),
        "pictures": PICTURES["clean"] + " (for mean_predicted)",
        **{split: acute_mi_by_time_counts(_labels(frames[split], "acute_mi")[cohort[split]], column(split, "minutes")[cohort[split]], scores[split]["clean"].prob("acute_mi")[cohort[split]]) for split in SPLITS},
        "raw_file": {
            "n": int(inp.raw_minutes.size),
            "beyond_24h": beyond,
            "share": share(beyond, inp.raw_minutes.size),
            "largest_interval_minutes": int(round(float(np.nanmax(inp.raw_minutes)))) if inp.raw_minutes.size else None,
        },
    }

    rare_labels = {
        "what": (
            "The two rows without bands. with_label: ECGs that carry the label; without_label: ECGs labeled as not having it. median, maximum and percentile_99 are probabilities of that row. "
            "below_5_percent, below_10_percent and at_50_percent_or_more count ECGs. prevalence: k ECGs with the label of n labeled ECGs, and one_in as in \"1 in N\". "
            "acute_mi_pattern_on_omi_ecgs: the acute MI pattern row on the Chongqing ECGs with a positive OMI label."
        ),
        "pictures": PICTURES["clean"],
    }
    for split in SPLITS:
        clean = scores[split]["clean"]
        rare_labels[split] = {head: rare_label_counts(_labels(frames[split], head), clean.prob(head)) for head in RARE_HEADS}
        rare_labels[split]["acute_mi_pattern_on_omi_ecgs"] = probability_on_group(clean.prob("acute_mi_pattern"), cohort_omi(split) == 1.0)

    omi_above = {
        "what": "k of the n Chongqing ECGs of the split have an OMI probability above their acute MI probability, although every OMI is an acute MI.",
        "pictures": PICTURES_PER_KIND,
        **{split: {picture: above_counts(scores[split][picture].prob("omi"), scores[split][picture].prob("acute_mi"), cohort[split]) for picture in pictures_of[split]} for split in SPLITS},
    }

    table_heads = [(t.key, t.name) for t in inp.meta.tasks if t.trained and t.group in TABLE_GROUPS]
    auroc_drop = {
        "what": (
            "Copied from the \"test\" block of the export report, nothing is recomputed: test AUROC on clean pages minus test AUROC on simulated photos, and minus test AUROC on varied pages, "
            "over the heads of the README results table. A negative drop means the head did better on the other pictures."
        ),
        "pictures": f"{PICTURES['clean']} against {PICTURES['photo']} and against {PICTURES['varied']}, test split",
        **auroc_drop_stats(inp.report["test"], table_heads),
    }

    chongqing = inp.chongqing
    omi_all, acute_all, split_all = _labels(chongqing, "omi"), _labels(chongqing, "acute_mi"), chongqing["split"].to_numpy().astype(str)
    negatives = {
        "what": (
            "Chongqing ECGs with a negative OMI label, from the manifest: how many carry no acute MI diagnosis. "
            "Validation and test negatives are ECGs up to 24 hours before angiography; training negatives are not limited to that window."
        ),
        "pictures": "none (labels only)",
        **{split: negatives_without_acute_mi(omi_all[split_all == split], acute_all[split_all == split]) for split in ("test", "val", "train")},
        "all": negatives_without_acute_mi(omi_all, acute_all),
    }

    both = {
        name: np.concatenate([values(split) for split in SPLITS])
        for name, values in (("paced_flag", lambda s: column(s, "paced_flag")), ("omi", cohort_omi), ("band", lambda s: scores[s][ONE_PER_ECG].band("omi")))
    }
    omi_paced = {
        "what": (
            "Chongqing ECGs with an OMI label (ECG up to 24 hours before angiography) that the Chongqing table flags in its Paced column. "
            "n_omi: how many of them are an OMI. bands: the OMI band of these ECGs. The table does not say what the Paced column means exactly."
        ),
        "pictures": PICTURES[ONE_PER_ECG],
        **{split: omi_paced_counts(column(split, "paced_flag"), cohort_omi(split), scores[split][ONE_PER_ECG].band("omi")) for split in SPLITS},
        "val_and_test": omi_paced_counts(both["paced_flag"], both["omi"], both["band"]),
    }

    return {
        "what": "Numbers that the README and the page quote and that no other report holds. Computed by scripts/extra_report.py from the logits the export stored. No model was run.",
        "model": {"name": inp.meta.model_name, "created_utc": inp.meta.created_utc},
        "inputs": {name: {"path": shown_path(path, base), "sha256": sha256[name]} for name, (path, base) in inp.files.items()},
        "how_to_read": {
            "counts": "Every count is a number of ECGs.",
            "shares": f"A share is k / n as a fraction from 0 to 1, rounded to {SHARE_DIGITS} decimals.",
            "probabilities": f"A probability (median, mean_predicted, maximum, percentile_99) is the calibrated output of a head as a fraction from 0 to 1, rounded to {PROBABILITY_DIGITS} decimals.",
            "splits": "val is the validation split, test is the test split, train is the training split.",
            "bands": "low, intermediate and high are the bands of the page: the two cuts of the head in model_meta.json, the rule of ecgai.meta.risk_band.",
            "input_check": "The input check of the page is not applied: every picture counts, also one that the page would refuse as not being an ECG page.",
            "null": "null means that the value cannot be computed because the group holds no ECG.",
        },
        "method_check": check,
        "sinus_rule": sinus_rule,
        "omi_vs_stemi_diagnosis": omi_vs_stemi,
        "omi_on_ptbxl": omi_on_ptbxl,
        "acute_mi_by_time": acute_mi_by_time,
        "rare_labels": rare_labels,
        "omi_above_acute_mi": omi_above,
        "auroc_drop": auroc_drop,
        "omi_negatives_without_acute_mi": negatives,
        "omi_paced": omi_paced,
    }


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------
def to_json(obj, compact_depth: int = 4, width: int = 240, _depth: int = 0) -> str:
    """JSON text with one space of indent.

    Written on one line: anything nested `compact_depth` levels deep, and an object or list of
    plain values (no object, no list inside) whose line is at most `width` characters long.
    NaN and infinity are refused.
    """
    flat = json.dumps(obj, allow_nan=False)
    if not isinstance(obj, (dict, list)) or not obj or _depth >= compact_depth:
        return flat
    values = list(obj.values()) if isinstance(obj, dict) else obj
    if len(flat) <= width and not any(isinstance(v, (dict, list)) for v in values):
        return flat
    pad, end = " " * (_depth + 1), " " * _depth
    if isinstance(obj, dict):
        items = [f"{pad}{json.dumps(str(k))}: {to_json(v, compact_depth, width, _depth + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    return "[\n" + ",\n".join(pad + to_json(v, compact_depth, width, _depth + 1) for v in obj) + "\n" + end + "]"


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def _of(k: int, n: int) -> str:
    return f"{k:,} of {n:,}"


def summary_lines(report: Mapping) -> list[str]:
    """One plain line for the method check and one per block, with the test split numbers."""
    check = report["method_check"]
    lines = [
        "method check passed: OMI bands on test recomputed from the logits (" + _bands_text(check["omi_test"]["recomputed"]) + " with the finding) equal model_meta.json; "
        f"{check['all_heads_with_bands']['tables_equal']} of {check['all_heads_with_bands']['tables_compared']} band tables of {len(check['all_heads_with_bands']['heads'])} heads agree."
    ]
    rule = report["sinus_rule"]["test"]["clean"]
    af, paced, index = rule["af_ecgs"], rule["paced_ecgs"], rule["new_af_index_ecgs"]["af_risk_1y"]
    lines.append(
        f"a. sinus_rule (test, clean pages): the rule misses {_of(af['missed'], af['n'])} ECGs in AF ({_pct(af['missed_share'])}; of the missed, {af['missed_with_af_risk_1y_high']} show the 1 year row high and "
        f"{af['missed_with_af_risk_5y_high']} the 5 year row high) and {_of(paced['missed'], paced['n'])} paced ECGs (the paced row alone misses {paced['missed_by_paced_row_alone']}); "
        f"it hides the rows by mistake on {_of(index['hidden_by_mistake'], index['n'])} index ECGs ({_pct(index['hidden_share'])})."
    )
    omi = report["omi_vs_stemi_diagnosis"]["test"]
    stemi, high, nstemi, lone = omi["stemi_diagnosis"], omi["omi_high_band"], omi["omi_with_nstemi_diagnosis"], omi["stemi_diagnosis_without_omi"]
    lines.append(
        f"b. omi_vs_stemi_diagnosis (test, one picture per ECG): {omi['ecgs_with_omi_label']['n']:,} ECGs, {omi['ecgs_with_omi_label']['n_omi']:,} with OMI; "
        f"the STEMI diagnosis marks {_of(stemi['marks_omi']['k'], stemi['marks_omi']['n'])} at specificity {_pct(stemi['specificity']['share'])}, "
        f"the OMI high band {_of(high['marks_omi']['k'], high['marks_omi']['n'])} at {_pct(high['specificity']['share'])}; OMI with an NSTEMI diagnosis {nstemi['n']:,} "
        f"({nstemi['bands']['high']} high, {nstemi['bands']['intermediate']} intermediate, {nstemi['bands']['low']} low); STEMI diagnosis without OMI {lone['n']:,} ({lone['bands']['high']} high)."
    )
    ptb = report["omi_on_ptbxl"]["test"]
    chronic, unknown, none = ptb["infarct_chronic_stage"], ptb["infarct_stage_unknown"], ptb["no_infarction_or_ischemia_statement"]
    lines.append(
        f"c. omi_on_ptbxl (test, clean pages): {_of(ptb['in_high_band']['n'], ptb['ecgs']['n'])} PTB-XL ECGs in the OMI high band ({ptb['in_high_band']['with_acute_stage_label']} with the acute stage label, "
        f"{ptb['in_high_band']['with_infarction_statement']} with an infarction statement); chronic stage infarcts {chronic['n']:,} ({chronic['bands']['high']} high, {chronic['bands']['intermediate']} intermediate, "
        f"{chronic['bands']['low']} low); stage unknown {unknown['n']:,} ({unknown['bands']['high']} high); no infarction or ischemia statement {none['n']:,} ({none['bands']['high']} high)."
    )
    by_time = report["acute_mi_by_time"]
    t, raw = by_time["test"], by_time["raw_file"]
    lines.append(
        f"d. acute_mi_by_time (test, clean pages): {t['within_24h']['n']:,} ECGs within 24 hours ({_pct(t['within_24h']['share'])} acute MI, mean predicted {_pct(t['within_24h']['mean_predicted'])}), "
        f"{t['beyond_24h']['n']:,} beyond ({_pct(t['beyond_24h']['share'])}, mean predicted {_pct(t['beyond_24h']['mean_predicted'])}); all {_pct(t['all']['share'])} (validation {_pct(by_time['val']['all']['share'])}); "
        f"largest interval {t['largest_interval_days']} days; {_of(raw['beyond_24h'], raw['n'])} rows of the raw file beyond 24 hours ({_pct(raw['share'])})."
    )
    rare = report["rare_labels"]["test"]
    parts = []
    for head in RARE_HEADS:
        w, wo, prevalence = rare[head]["with_label"], rare[head]["without_label"], rare[head]["prevalence"]
        parts.append(
            f"{head} {w['n']} with the label (1 in {prevalence['one_in']}), median {_pct(w['median'], 2)}, {w['below_5_percent']} below 5%, {w['below_10_percent']} below 10%, "
            f"{w['at_50_percent_or_more']} at 50% or more, maximum {_pct(w['maximum'])}, without the label median {_pct(wo['median'], 3)} and 99th percentile {_pct(wo['percentile_99'])}"
        )
    on_omi = rare["acute_mi_pattern_on_omi_ecgs"]
    lines.append(f"e. rare_labels (test, clean pages): {'; '.join(parts)}; acute_mi_pattern on the {on_omi['n']} OMI ECGs median {_pct(on_omi['median'], 2)}.")
    above = report["omi_above_acute_mi"]["test"]
    lines.append(
        f"f. omi_above_acute_mi (test): clean {_of(above['clean']['k'], above['clean']['n'])} ({_pct(above['clean']['share'])}), photo {_pct(above['photo']['share'])}, "
        f"varied {_pct(above['varied']['share'])}, one picture per ECG {_pct(above[ONE_PER_ECG]['share'])}."
    )
    drop = report["auroc_drop"]
    parts = [
        f"clean to {r} mean {d['mean']:.4f}, median {d['median']:.4f}, smallest {d['smallest']['drop']:.4f} ({d['smallest']['head']}), largest {d['largest']['drop']:.4f} ({d['largest']['head']})"
        for r, d in (("photo", drop["clean_to_photo"]), ("varied", drop["clean_to_varied"]))
    ]
    lines.append(f"g. auroc_drop (test, {len(drop['heads'])} heads, from the export report): {'; '.join(parts)}.")
    neg = report["omi_negatives_without_acute_mi"]
    lines.append(
        f"h. omi_negatives_without_acute_mi: test {_of(neg['test']['without_acute_mi'], neg['test']['n_negatives'])} ({_pct(neg['test']['share'])}), validation {_pct(neg['val']['share'])}, "
        f"training {_pct(neg['train']['share'])}, all {_pct(neg['all']['share'])}."
    )
    paced = report["omi_paced"]["val_and_test"]
    bands = paced["paced_omi_ecgs"]["bands"]
    lines.append(
        f"i. omi_paced (validation and test, one picture per ECG): {paced['paced_ecgs_with_omi_label']['n']} ECGs within 24 hours flagged Paced, {paced['paced_omi_ecgs']['n']} of them with OMI "
        f"({bands['low']} low, {bands['intermediate']} intermediate, {bands['high']} high)."
    )
    return lines


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logits", metavar="FILE", type=Path, default=ROOT / "runs" / "image_cpu_convnext_atto" / "export_logits.npz", help="export_logits.npz of the export (default: runs/image_cpu_convnext_atto/export_logits.npz)")
    ap.add_argument("--model-dir", metavar="DIR", type=Path, default=ROOT / "web" / "model", help="folder with model_meta.json (default: web/model)")
    ap.add_argument("--data-dir", metavar="DIR", type=Path, default=ROOT / "data", help="folder with the processed manifests and the raw Chongqing and PTB-XL tables (default: data)")
    ap.add_argument("--export-report", metavar="FILE", type=Path, default=ROOT / "reports" / "export_report.json", help="export_report.json of the same export (default: reports/export_report.json)")
    ap.add_argument("--out", metavar="FILE", type=Path, default=ROOT / "reports" / "extra_report.json", help="where the JSON is written (default: reports/extra_report.json)")
    args = ap.parse_args(argv)
    try:
        if args.out.is_dir():
            raise ExtraReportError(f"{args.out} is a folder. Give a file name.")
        report = build_report(load_inputs(args.logits, args.model_dir, args.data_dir, args.export_report))
        text = to_json(report) + "\n"
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text)
        except OSError as exc:
            raise ExtraReportError(f"{args.out} cannot be written ({exc})") from exc
    except ExtraReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for line in summary_lines(report):
        print(line)
    _log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
