"""Tests for scripts/extra_report.py: the counting functions, the method check and the script as a whole.

The counting functions get small made-up arrays whose results are worked out by hand in the
comments. The script as a whole runs on a made-up data folder with 37 made-up ECGs (WORLD
below) whose expected counts are again worked out by hand. The band counts that the made-up
model_meta.json stores are computed here with the functions of the export, not with the
script, so the method check of the script is tested against the export's own code. The last
test runs the script on the real files and is skipped when they are not on the disk.
"""
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecgai import meta as meta_module
from ecgai.meta import ModelMeta, TaskMeta
from ecgai.preprocess import PreprocessSpec
from ecgai.tasks import TASK_KEYS
from ecgai.train import export
from ecgai.train.calibration import apply_platt
from ecgai.train.metrics import band_counts as export_band_counts

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")
LO, MID, HI = 0, 1, 2  # band codes of the script


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


er = _load_script("extra_report")


def _bands(low: int, intermediate: int, high: int) -> dict:
    return {"low": low, "intermediate": intermediate, "high": high}


def _assert_same(got, want, where: str = "report") -> None:
    """got equals want: counts and texts exactly (a count must be an int), fractions within 1.5e-6."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and list(got) == list(want), f"{where}: keys {list(got) if isinstance(got, dict) else got} != {list(want)}"
        for key in want:
            _assert_same(got[key], want[key], f"{where}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{where}: {got} != {want}"
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_same(g, w, f"{where}[{i}]")
    elif isinstance(want, float):
        assert isinstance(got, float) and abs(got - want) <= 1.5e-6, f"{where}: {got} != {want}"
    else:
        assert type(got) is type(want) and got == want, f"{where}: {got!r} != {want!r}"


# ---- probabilities, bands, one picture per ECG -------------------------------------------------


def test_probabilities_and_bands_follow_the_rules_of_the_metadata():
    # sigmoid(2 * 0 + 1) = 0.731059, sigmoid(2 * -0.5 + 1) = 0.5, sigmoid(2 * 1 + 1) = 0.952574
    p = er.probabilities(np.array([0.0, -0.5, 1.0], dtype=np.float32), {"a": 2.0, "b": 1.0})
    assert p.dtype == np.float64 and p.tolist() == pytest.approx([0.731059, 0.5, 0.952574], abs=1e-6)
    assert p.tolist() == pytest.approx([meta_module.sigmoid(1.0), meta_module.sigmoid(0.0), meta_module.sigmoid(3.0)], abs=1e-15)
    # Cuts at 20% and 60%: a probability on the low cut is intermediate, one on the high cut is high.
    thresholds = {"sens90": {"threshold": 0.2}, "spec90": {"threshold": 0.6}}
    inverted = {"sens90": {"threshold": 0.6}, "spec90": {"threshold": 0.2}}  # a strong head: the same two cuts
    values = np.array([0.0, 0.1, 0.2, 0.5999, 0.6, 0.9, 1.0])
    for th in (thresholds, inverted):
        codes = er.band_codes(values, th)
        assert codes.tolist() == [LO, LO, MID, MID, HI, HI, HI]
        assert [meta_module.BANDS[c] for c in codes] == [meta_module.risk_band(float(v), th) for v in values]
    assert (LO, MID, HI) == (er.LOW, er.INTERMEDIATE, er.HIGH) and meta_module.BANDS == ("low", "intermediate", "high")


def test_one_picture_per_ecg_is_the_choice_of_the_export():
    uids = [f"ptbxl:{i}" for i in range(40)] + [f"chongqing:{i:05d}" for i in range(40)] + [f"mimic_iv_ecg:{4000 + i}" for i in range(40)]
    choice = er.rendering_choice(uids)
    assert choice.tolist() == export.rendering_choice(uids, 2).tolist() and set(choice.tolist()) == {0, 1}
    # 0 is the clean page, 1 the simulated photo.
    clean, photo = np.array([[1, 2], [3, 4], [5, 6]]), np.array([[10, 20], [30, 40], [50, 60]])
    assert er.one_per_ecg(clean, photo, np.array([0, 1, 0])).tolist() == [[1, 2], [30, 40], [5, 6]]
    assert er.one_per_ecg(clean, photo, np.array([0, 1, 0])).tolist() == export.one_per_ecg([clean, photo], np.array([0, 1, 0])).tolist()


def test_band_counts_and_tally_by_hand():
    #                   0    1    2    3    4    5    6
    labels = np.array([1.0, 0.0, NAN, 1.0, 0.0, 1.0, NAN])
    codes = np.array([LO, LO, LO, MID, HI, HI, HI])
    # low: ECGs 0, 1 labeled (2 is not), one positive. intermediate: ECG 3. high: ECGs 4, 5 labeled, one positive.
    assert er.band_counts(labels, codes) == {"low": {"n": 2, "n_pos": 1}, "intermediate": {"n": 1, "n_pos": 1}, "high": {"n": 2, "n_pos": 1}}
    prob = np.array([0.1, 0.1, 0.1, 0.5, 0.9, 0.9, 0.9])
    th = {"sens90": {"threshold": 0.2}, "spec90": {"threshold": 0.8}}
    assert er.band_counts(labels, er.band_codes(prob, th)) == export_band_counts(labels, prob, th)
    assert er.band_tally(codes, np.array([True, False, True, True, False, True, True])) == _bands(2, 1, 2)
    assert er.share(1, 3) == 0.3333 and er.share(2, 3) == 0.6667 and er.share(0, 5) == 0.0 and er.share(0, 0) is None
    assert er.k_of_n(3, 8) == {"k": 3, "n": 8, "share": 0.375}


# ---- the method check --------------------------------------------------------------------------


def _table(low, intermediate, high) -> dict:
    return {band: {"n": n, "n_pos": k} for band, (k, n) in zip(("low", "intermediate", "high"), (low, intermediate, high))}


def test_method_check_passes_on_equal_counts_and_stops_on_a_difference():
    omi = _table((3, 489), (26, 188), (58, 116))
    recomputed = {"omi": {"val": _table((8, 449), (27, 180), (47, 112)), "test": omi}, "paced": {"val": _table((1, 5), (0, 2), (4, 4)), "test": _table((0, 3), (1, 1), (2, 2))}}
    stored = json.loads(json.dumps(recomputed))
    stored["paced"]["test"] = None  # counts the metadata does not hold are not compared
    result = er.check_method(recomputed, stored)
    assert result == {
        "omi_test": {"recomputed": omi, "stored_in_model_meta": omi, "equal": True},
        "all_heads_with_bands": {"heads": ["omi", "paced"], "tables_compared": 3, "tables_equal": 3},
    }
    # One count off in another head: the run must stop and name the head, the split and both sets of counts.
    stored["paced"]["val"]["high"]["n_pos"] = 3
    with pytest.raises(er.ExtraReportError) as failed:
        er.check_method(recomputed, stored)
    text = str(failed.value)
    assert text.startswith("method check failed") and "1 of 3 tables" in text and "paced on validation" in text
    assert "recomputed low 1 of 5, intermediate 0 of 2, high 4 of 4" in text and "stored low 1 of 5, intermediate 0 of 2, high 3 of 4" in text
    assert "Nothing was written" in text
    # The OMI counts on test are named first when they differ too.
    stored["omi"]["test"]["low"]["n"] = 490
    with pytest.raises(er.ExtraReportError, match="2 of 3 tables, for example omi on test .*recomputed low 3 of 489.*stored low 3 of 490"):
        er.check_method(recomputed, stored)
    # Without stored OMI counts on test there is nothing to prove the method with.
    with pytest.raises(er.ExtraReportError, match="method check not possible"):
        er.check_method(recomputed, {"omi": {"val": recomputed["omi"]["val"], "test": None}})


# ---- the counting functions, each on a few made-up ECGs ----------------------------------------


def test_sinus_rule_counts_by_hand():
    #                       0     1     2     3     4     5     6     7
    af = np.array([         1,    1,    1,    1,    0,    0,    0,    0], dtype=bool)
    paced = np.array([      0,    0,    0,    1,    1,    1,    0,    0], dtype=bool)
    index_1y = np.array([   0,    0,    0,    0,    0,    0,    1,    1], dtype=bool)
    index_5y = np.array([   0,    0,    0,    0,    0,    0,    0,    1], dtype=bool)
    band_af = np.array([    HI,   MID,  LO,   LO,   LO,   HI,   HI,   LO])
    band_paced = np.array([ LO,   LO,   HI,   MID,  HI,   LO,   LO,   LO])
    band_1y = np.array([    HI,   HI,   LO,   HI,   HI,   LO,   LO,   LO])
    band_5y = np.array([    LO,   HI,   LO,   LO,   LO,   HI,   LO,   LO])
    # The rule fires on ECG 0 (AF row high), 2 (paced row high), 4 (paced row high), 5 and 6 (AF row high).
    # ECGs in AF are 0 to 3: the rule fires on 0 and 2 and misses 1 and 3. The AF row alone misses 1, 2 and 3.
    #   Of the missed, the 1 year row is high on 1 and 3, the 5 year row on 1 only.
    # Paced ECGs are 3, 4 and 5: the rule fires on 4 and 5 and misses 3. The paced row alone misses 3 and 5.
    #   On the missed ECG 3 the 1 year row is high and the 5 year row is not.
    # Index ECGs: 6 and 7 for 1 year (hidden by mistake on 6), 7 for 5 years (not hidden).
    got = er.sinus_rule_counts(af, paced, {"af_risk_1y": index_1y, "af_risk_5y": index_5y}, {"afib_flutter": band_af, "paced": band_paced}, {"af_risk_1y": band_1y, "af_risk_5y": band_5y})
    _assert_same(got, {
        "af_ecgs": {"n": 4, "rule_fires": 2, "missed": 2, "missed_share": 0.5, "missed_by_afib_flutter_row_alone": 3, "missed_with_af_risk_1y_high": 2, "missed_with_af_risk_5y_high": 1},
        "paced_ecgs": {"n": 3, "rule_fires": 2, "missed": 1, "missed_share": 0.3333, "missed_by_paced_row_alone": 2, "missed_with_af_risk_1y_high": 1, "missed_with_af_risk_5y_high": 0},
        "new_af_index_ecgs": {"af_risk_1y": {"n": 2, "hidden_by_mistake": 1, "hidden_share": 0.5}, "af_risk_5y": {"n": 1, "hidden_by_mistake": 0, "hidden_share": 0.0}},
    })
    assert tuple(meta_module.RHYTHM_GATE_TASKS) == ("afib_flutter", "paced") and tuple(meta_module.SINUS_ONLY_TASKS) == ("af_risk_1y", "af_risk_5y")
    # The rule is the one of the metadata module: a result with these bands gets the same answer.
    for i in range(8):
        predictions = [{"key": "afib_flutter", "band": meta_module.BANDS[band_af[i]]}, {"key": "paced", "band": meta_module.BANDS[band_paced[i]]}]
        assert meta_module.sinus_only_rule_fires(predictions) == (i in (0, 2, 4, 5, 6))
    # A group without ECGs has no share.
    empty = er.sinus_rule_counts(np.zeros(8, bool), paced, {"af_risk_1y": index_1y, "af_risk_5y": np.zeros(8, bool)}, {"afib_flutter": band_af, "paced": band_paced}, {"af_risk_1y": band_1y, "af_risk_5y": band_5y})
    assert empty["af_ecgs"]["n"] == 0 and empty["af_ecgs"]["missed_share"] is None and empty["new_af_index_ecgs"]["af_risk_5y"] == {"n": 0, "hidden_by_mistake": 0, "hidden_share": None}


def test_omi_vs_stemi_counts_by_hand():
    #                 0    1    2    3    4    5    6    7    8
    omi = np.array([  1,   1,   1,   1,   0,   0,   0,   0,   NAN])
    stemi = np.array([1,   1,   0,   0,   1,   0,   0,   0,   1], dtype=bool)
    nstemi = np.array([0,  0,   1,   0,   0,   1,   0,   0,   0], dtype=bool)
    band = np.array([ HI,  MID, LO,  HI,  HI,  LO,  MID, LO,  HI])
    # 8 ECGs have a label (ECG 8 has none and counts nowhere), 4 are an OMI (0 to 3), 4 are not (4 to 7).
    # STEMI diagnosis: marks OMI ECGs 0 and 1 (2 of 4); of the 4 without OMI only ECG 4 has it (3 of 4 not marked).
    # High band: OMI ECGs 0 and 3 (2 of 4); of the 4 without OMI only ECG 4 is high (3 of 4 not marked).
    # OMI with NSTEMI: ECG 2 (low). OMI with STEMI: ECGs 0 (high) and 1 (intermediate). OMI with neither: ECG 3 (high).
    # STEMI diagnosis with a negative OMI label: ECG 4 (high).
    _assert_same(er.omi_vs_stemi_counts(omi, stemi, nstemi, band), {
        "ecgs_with_omi_label": {"n": 8, "n_omi": 4},
        "stemi_diagnosis": {"marks_omi": {"k": 2, "n": 4, "share": 0.5}, "specificity": {"k": 3, "n": 4, "share": 0.75}},
        "omi_high_band": {"marks_omi": {"k": 2, "n": 4, "share": 0.5}, "specificity": {"k": 3, "n": 4, "share": 0.75}},
        "omi_with_nstemi_diagnosis": {"n": 1, "bands": _bands(1, 0, 0)},
        "omi_with_stemi_diagnosis": {"n": 2, "bands": _bands(0, 1, 1)},
        "omi_with_neither_diagnosis": {"n": 1, "bands": _bands(0, 0, 1)},
        "stemi_diagnosis_without_omi": {"n": 1, "bands": _bands(0, 0, 1)},
    })


def test_omi_on_ptbxl_counts_by_hand():
    #                   0    1    2    3    4    5    6    7    8    9
    band = np.array([   HI,  HI,  MID, LO,  HI,  LO,  HI,  HI,  MID, HI])
    acute = np.array([  1,   0,   0,   0,   NAN, 0,   0,   0,   NAN, NAN])
    infarct = np.array([1,   1,   1,   1,   1,   0,   0,   NAN, 1,   0])
    ischemia = np.array([0,  0,   0,   0,   0,   0,   1,   0,   0,   0])
    stage = np.array(["Stadium I", "Stadium III", "Stadium II-III", "Stadium III", "unknown", "", "", "Stadium III", "Stadium II", "Stadium I"], dtype=object)
    # All 10: 2 low (3, 5), 2 intermediate (2, 8), 6 high (0, 1, 4, 6, 7, 9): 6 / 10 = 0.6.
    # In the high band: ECG 0 has the acute stage label; ECGs 0, 1 and 4 have an infarction statement.
    # Chronic stage infarcts: 1 (high), 2 (intermediate), 3 (low). ECG 7 has the stage but no infarction label.
    #   ECG 8 is an infarct in stage II: that is not the chronic stage (only III and II to III are).
    # Stage unknown: ECG 4 (high). No infarction or ischemia statement: ECG 5 only (6 has ischemia, 7 no infarction label,
    #   9 has no infarction and no ischemia but its acute stage label is unknown, as for the training negatives of the OMI row).
    _assert_same(er.omi_on_ptbxl_counts(band, acute, infarct, ischemia, stage), {
        "ecgs": {"n": 10, "bands": _bands(2, 2, 6), "high_share": 0.6},
        "in_high_band": {"n": 6, "with_acute_stage_label": 1, "with_infarction_statement": 3},
        "infarct_chronic_stage": {"n": 3, "bands": _bands(1, 1, 1), "high_share": 0.3333},
        "infarct_stage_unknown": {"n": 1, "bands": _bands(0, 0, 1), "high_share": 1.0},
        "no_infarction_or_ischemia_statement": {"n": 1, "bands": _bands(1, 0, 0), "high_share": 0.0},
    })
    assert er.CHRONIC_STAGES == ("Stadium III", "Stadium II-III") and er.UNKNOWN_STAGE == "unknown"


def test_acute_mi_by_time_counts_by_hand():
    #                    0     1      2      3      4     5
    acute = np.array([   1,    0,     1,     0,     0,    NAN])
    minutes = np.array([ 60,   1440,  1441,  3000,  100,  200])
    prob = np.array([    0.8,  0.2,   0.6,   0.1,   0.3,  0.9])
    # ECG 5 has no label. All: 5 ECGs, 2 acute MI, mean (0.8 + 0.2 + 0.6 + 0.1 + 0.3) / 5 = 0.4.
    # Up to 24 hours (1440 minutes counts): ECGs 0, 1, 4: 1 acute MI, mean 1.3 / 3 = 0.433333.
    # More than 24 hours: ECGs 2, 3: 1 acute MI, mean 0.35. Largest interval 3000 minutes = 2.08 days.
    _assert_same(er.acute_mi_by_time_counts(acute, minutes, prob), {
        "all": {"n": 5, "n_acute_mi": 2, "share": 0.4, "mean_predicted": 0.4},
        "within_24h": {"n": 3, "n_acute_mi": 1, "share": 0.3333, "mean_predicted": 0.433333},
        "beyond_24h": {"n": 2, "n_acute_mi": 1, "share": 0.5, "mean_predicted": 0.35},
        "largest_interval_minutes": 3000,
        "largest_interval_days": 2.08,
    })
    nothing = er.acute_mi_by_time_counts(np.array([NAN]), np.array([10.0]), np.array([0.5]))
    assert nothing["all"] == {"n": 0, "n_acute_mi": 0, "share": None, "mean_predicted": None} and nothing["largest_interval_minutes"] is None


def test_rare_label_counts_by_hand():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, NAN])
    prob = np.array([0.02, 0.04, 0.2, 0.6, 0.001, 0.002, 0.003, 0.004, 0.1, 0.99])
    # With the label: 0.02, 0.04, 0.2, 0.6: median (0.04 + 0.2) / 2 = 0.12; two below 5%, two below 10%, one at 50% or more.
    # Without: 0.001, 0.002, 0.003, 0.004, 0.1: median 0.003; 99th percentile at position 0.99 * 4 = 3.96,
    #   so 0.004 + 0.96 * (0.1 - 0.004) = 0.09616. The ECG without a label (0.99) counts nowhere.
    # Prevalence 4 of 9 = 0.4444, 9 / 4 = 2.25, so "1 in 2".
    _assert_same(er.rare_label_counts(labels, prob), {
        "with_label": {"n": 4, "median": 0.12, "below_5_percent": 2, "below_10_percent": 2, "at_50_percent_or_more": 1, "maximum": 0.6},
        "without_label": {"n": 5, "median": 0.003, "percentile_99": 0.09616},
        "prevalence": {"k": 4, "n": 9, "share": 0.4444, "one_in": 2},
    })
    # The limits: exactly 5% is not below 5%, exactly 50% is "50% or more". 9 / 2 = 4.5 goes up to "1 in 5".
    edge = er.rare_label_counts(np.array([1, 1, 0, 0, 0, 0, 0, 0, 0]), np.array([0.05, 0.5, 0, 0, 0, 0, 0, 0, 0]))
    assert (edge["with_label"]["below_5_percent"], edge["with_label"]["below_10_percent"], edge["with_label"]["at_50_percent_or_more"]) == (0, 1, 1)
    assert edge["prevalence"] == {"k": 2, "n": 9, "share": 0.2222, "one_in": 5}
    nobody = er.rare_label_counts(np.array([0.0, NAN]), np.array([0.3, 0.4]))
    assert nobody["with_label"] == {"n": 0, "median": None, "below_5_percent": 0, "below_10_percent": 0, "at_50_percent_or_more": 0, "maximum": None}
    assert nobody["prevalence"] == {"k": 0, "n": 1, "share": 0.0, "one_in": None}
    # Median on a group, and how many are below 5%: 0.01, 0.04, 0.3 (the fourth ECG is not in the group).
    _assert_same(er.probability_on_group(np.array([0.01, 0.04, 0.3, 0.9]), np.array([True, True, True, False])), {"n": 3, "median": 0.04, "below_5_percent": 2})


def test_above_negatives_and_paced_counts_by_hand():
    # Above: ECG 0 (0.5 > 0.4). ECG 1 is equal, ECG 2 is not in the group, ECG 3 is below.
    member = np.array([True, True, False, True])
    assert er.above_counts(np.array([0.5, 0.2, 0.9, 0.3]), np.array([0.4, 0.2, 0.1, 0.8]), member) == {"k": 1, "n": 3, "share": 0.3333}
    # Negative OMI label: ECGs 0, 1, 2, 5. Without acute MI: 0 and 2 (ECG 5 has no acute MI label).
    omi, acute = np.array([0, 0, 0, 1, NAN, 0]), np.array([0, 1, 0, 1, 0, NAN])
    assert er.negatives_without_acute_mi(omi, acute) == {"n_negatives": 4, "without_acute_mi": 2, "share": 0.5}
    # Flagged Paced with an OMI label: ECGs 0, 1, 4 (2 has no label, 3 is not flagged); OMI among them: 0 and 4.
    flag = np.array([True, True, True, False, True])
    got = er.omi_paced_counts(flag, np.array([1, 0, NAN, 1, 1]), np.array([LO, HI, HI, HI, MID]))
    assert got == {"paced_ecgs_with_omi_label": {"n": 3, "n_omi": 2, "bands": _bands(1, 1, 1)}, "paced_omi_ecgs": {"n": 2, "bands": _bands(1, 1, 0)}}


# The made-up test AUROCs of the eight heads of the made-up model: clean pages 0.9 everywhere.
#   clean to photo drops: 0.01, 0.02, 0, 0.03, -0.01, 0.05, 0.01, 0.01: sum 0.12, mean 0.015; sorted
#     -0.01, 0, 0.01, 0.01, 0.01, 0.02, 0.03, 0.05: median 0.01; smallest acute_mi_pattern, largest low_voltage.
#   clean to varied drops: 0.08, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0: sum 0.32, mean 0.04, median 0.04;
#     smallest paced, largest omi.
AUROC_HEADS = ("omi", "af_risk_1y", "af_risk_5y", "acute_mi", "acute_mi_pattern", "low_voltage", "afib_flutter", "paced")
PHOTO_AUROC = dict(zip(AUROC_HEADS, (0.89, 0.88, 0.90, 0.87, 0.91, 0.85, 0.89, 0.89)))
VARIED_AUROC = dict(zip(AUROC_HEADS, (0.82, 0.86, 0.86, 0.86, 0.86, 0.86, 0.86, 0.90)))
TEST_METRICS = {
    "test_clean": {k: {"auroc": 0.9} for k in AUROC_HEADS},
    "test_photo": {k: {"auroc": v} for k, v in PHOTO_AUROC.items()},
    "test_varied": {k: {"auroc": v} for k, v in VARIED_AUROC.items()},
}
AUROC_DROP = {
    "heads": list(AUROC_HEADS),
    "clean_to_photo": {
        "mean": 0.015, "median": 0.01,
        "smallest": {"head": "acute_mi_pattern", "name": "Acute MI pattern (ST elevation stage)", "drop": -0.01},
        "largest": {"head": "low_voltage", "name": "Low QRS voltage", "drop": 0.05},
        "per_head": dict(zip(AUROC_HEADS, (0.01, 0.02, 0.0, 0.03, -0.01, 0.05, 0.01, 0.01))),
    },
    "clean_to_varied": {
        "mean": 0.04, "median": 0.04,
        "smallest": {"head": "paced", "name": "Paced rhythm", "drop": 0.0},
        "largest": {"head": "omi", "name": "Occlusion MI (OMI)", "drop": 0.08},
        "per_head": dict(zip(AUROC_HEADS, (0.08, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.0))),
    },
}


def _head_names() -> list:
    return [(k, TaskMeta.from_registry(k).name) for k in AUROC_HEADS]


def test_auroc_drop_stats_by_hand():
    _assert_same(er.auroc_drop_stats(TEST_METRICS, _head_names()), AUROC_DROP)
    # Only the heads that are asked for count.
    two = er.auroc_drop_stats(TEST_METRICS, _head_names()[:2])
    assert two["heads"] == ["omi", "af_risk_1y"] and two["clean_to_photo"]["mean"] == 0.015 and two["clean_to_varied"]["largest"]["head"] == "omi"
    missing = {**TEST_METRICS, "test_varied": {k: v for k, v in TEST_METRICS["test_varied"].items() if k != "paced"}}
    with pytest.raises(er.ExtraReportError, match="no test AUROC of the head paced in test_varied"):
        er.auroc_drop_stats(missing, _head_names())
    with pytest.raises(er.ExtraReportError, match="no trained head"):
        er.auroc_drop_stats(TEST_METRICS, [])


def test_json_text_and_file_names(tmp_path):
    text = er.to_json({"a": {"k": 1, "n": 2, "share": 0.5}, "b": {"c": {"d": {"e": {"f": 1}}}}, "long": {"text": "x" * 300}, "list": [1, 2], "none": None})
    assert json.loads(text) == {"a": {"k": 1, "n": 2, "share": 0.5}, "b": {"c": {"d": {"e": {"f": 1}}}}, "long": {"text": "x" * 300}, "list": [1, 2], "none": None}
    lines = text.splitlines()
    assert ' "a": {"k": 1, "n": 2, "share": 0.5},' in lines and ' "list": [1, 2],' in lines  # a short object of plain values is one line
    assert '    "e": {"f": 1}' in lines  # four levels deep: one line
    assert ' "long": {' in lines  # too long for one line
    with pytest.raises(ValueError):
        er.to_json({"a": NAN})
    # A file of the repository is named by its path inside it; another file never by a path of this machine.
    assert er.shown_path(ROOT / "reports" / "export_report.json", ROOT / "reports") == "reports/export_report.json"
    assert er.shown_path(tmp_path / "data" / "processed" / "ptbxl" / "manifest.csv", tmp_path / "data") == "outside the repository: processed/ptbxl/manifest.csv"
    assert er.shown_path(tmp_path / "elsewhere" / "x.npz", tmp_path / "data") == "outside the repository: x.npz"


# ---- the summary lines on stdout ---------------------------------------------------------------


def _other_numbers(obj):
    """The same object with every number changed, so a line that reads the wrong entry gets another text."""
    if isinstance(obj, dict):
        return {key: _other_numbers(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_other_numbers(value) for value in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    return obj + 1000 if isinstance(obj, int) else round(obj / 2 + 0.3, 6)


def test_summary_lines_by_hand():
    """Every number of the ten lines is the number of the report it names: the test split, and the pictures the line says.

    The made-up report below holds only what the lines read. No two numbers of a line are equal,
    and every entry the lines must not read (validation, the other pictures) holds other numbers.
    """
    rule = {
        "af_ecgs": {"n": 200, "rule_fires": 169, "missed": 31, "missed_share": 0.155, "missed_by_afib_flutter_row_alone": 37, "missed_with_af_risk_1y_high": 12, "missed_with_af_risk_5y_high": 14},
        "paced_ecgs": {"n": 40, "rule_fires": 34, "missed": 6, "missed_share": 0.15, "missed_by_paced_row_alone": 9, "missed_with_af_risk_1y_high": 2, "missed_with_af_risk_5y_high": 3},
        "new_af_index_ecgs": {"af_risk_1y": {"n": 3000, "hidden_by_mistake": 45, "hidden_share": 0.015}, "af_risk_5y": {"n": 900, "hidden_by_mistake": 18, "hidden_share": 0.02}},
    }
    stemi = {
        "ecgs_with_omi_label": {"n": 1200, "n_omi": 150},
        "stemi_diagnosis": {"marks_omi": {"k": 100, "n": 150, "share": 0.6667}, "specificity": {"k": 987, "n": 1050, "share": 0.94}},
        "omi_high_band": {"marks_omi": {"k": 90, "n": 150, "share": 0.6}, "specificity": {"k": 956, "n": 1050, "share": 0.9105}},
        "omi_with_nstemi_diagnosis": {"n": 50, "bands": _bands(4, 21, 25)},
        "omi_with_stemi_diagnosis": {"n": 100, "bands": _bands(5, 30, 65)},
        "omi_with_neither_diagnosis": {"n": 0, "bands": _bands(0, 0, 0)},
        "stemi_diagnosis_without_omi": {"n": 63, "bands": _bands(10, 20, 33)},
    }
    ptb = {
        "ecgs": {"n": 2500, "bands": _bands(2100, 320, 80), "high_share": 0.032},
        "in_high_band": {"n": 80, "with_acute_stage_label": 8, "with_infarction_statement": 60},
        "infarct_chronic_stage": {"n": 170, "bands": _bands(90, 61, 19), "high_share": 0.1118},
        "infarct_stage_unknown": {"n": 210, "bands": _bands(88, 95, 27), "high_share": 0.1286},
        "no_infarction_or_ischemia_statement": {"n": 1600, "bands": _bands(1525, 70, 5), "high_share": 0.0031},
    }
    by_time = {
        "all": {"n": 1900, "n_acute_mi": 300, "share": 0.1579, "mean_predicted": 0.149},
        "within_24h": {"n": 800, "n_acute_mi": 200, "share": 0.25, "mean_predicted": 0.181234},
        "beyond_24h": {"n": 1100, "n_acute_mi": 99, "share": 0.09, "mean_predicted": 0.126789},
        "largest_interval_minutes": 9360,
        "largest_interval_days": 6.5,
    }
    rare = {
        "acute_mi_pattern": {
            "with_label": {"n": 14, "median": 0.0374, "below_5_percent": 8, "below_10_percent": 9, "at_50_percent_or_more": 4, "maximum": 0.768},
            "without_label": {"n": 1810, "median": 0.00024, "percentile_99": 0.074},
            "prevalence": {"k": 14, "n": 1824, "share": 0.0077, "one_in": 130},
        },
        "low_voltage": {
            "with_label": {"n": 18, "median": 0.0548, "below_5_percent": 7, "below_10_percent": 16, "at_50_percent_or_more": 1, "maximum": 0.188},
            "without_label": {"n": 2180, "median": 0.00274, "percentile_99": 0.096},
            "prevalence": {"k": 18, "n": 2198, "share": 0.0082, "one_in": 122},
        },
        "acute_mi_pattern_on_omi_ecgs": {"n": 87, "median": 0.0492, "below_5_percent": 44},
    }
    above = {"clean": {"k": 130, "n": 1800, "share": 0.0722}, "photo": {"k": 182, "n": 1800, "share": 0.1011}, "varied": {"k": 271, "n": 1800, "share": 0.1506}, "one_per_ecg": {"k": 163, "n": 1800, "share": 0.0906}}
    paced = {"paced_ecgs_with_omi_label": {"n": 33, "n_omi": 6, "bands": _bands(17, 14, 2)}, "paced_omi_ecgs": {"n": 6, "bands": _bands(2, 3, 1)}}
    report = {
        "method_check": {
            "omi_test": {"recomputed": _table((3, 40), (5, 20), (7, 10)), "stored_in_model_meta": _other_numbers(_table((3, 40), (5, 20), (7, 10))), "equal": True},
            "all_heads_with_bands": {"heads": ["afib_flutter", "omi", "paced"], "tables_compared": 6, "tables_equal": 5},
        },
        "sinus_rule": {"val": {k: _other_numbers(rule) for k in ("clean", "photo", "one_per_ecg")}, "test": {"clean": rule, **{k: _other_numbers(rule) for k in ("photo", "varied", "one_per_ecg")}}},
        "omi_vs_stemi_diagnosis": {"val": _other_numbers(stemi), "test": stemi},
        "omi_on_ptbxl": {"val": _other_numbers(ptb), "test": ptb},
        "acute_mi_by_time": {"val": {**_other_numbers(by_time), "all": {"n": 1700, "n_acute_mi": 243, "share": 0.1432, "mean_predicted": 0.15}}, "test": by_time, "raw_file": {"n": 18000, "beyond_24h": 10080, "share": 0.56, "largest_interval_minutes": 10079}},
        "rare_labels": {"val": _other_numbers(rare), "test": rare},
        "omi_above_acute_mi": {"val": _other_numbers(above), "test": above},
        "auroc_drop": {
            "heads": ["omi", "lbbb", "rbbb", "low_voltage"],
            "clean_to_photo": {"mean": 0.0095, "median": 0.0072, "smallest": {"head": "lbbb", "name": "Left bundle branch block", "drop": -0.0003}, "largest": {"head": "low_voltage", "name": "Low QRS voltage", "drop": 0.038}, "per_head": {}},
            "clean_to_varied": {"mean": 0.0237, "median": 0.0263, "smallest": {"head": "rbbb", "name": "Right bundle branch block", "drop": -0.0007}, "largest": {"head": "omi", "name": "Occlusion MI (OMI)", "drop": 0.0426}, "per_head": {}},
        },
        "omi_negatives_without_acute_mi": {
            "test": {"n_negatives": 700, "without_acute_mi": 600, "share": 0.8571}, "val": {"n_negatives": 650, "without_acute_mi": 561, "share": 0.8634},
            "train": {"n_negatives": 13500, "without_acute_mi": 12277, "share": 0.9094}, "all": {"n_negatives": 14850, "without_acute_mi": 13436, "share": 0.9048},
        },
        "omi_paced": {"val": _other_numbers(paced), "test": _other_numbers(paced), "val_and_test": paced},
    }
    assert er.summary_lines(report) == [
        "method check passed: OMI bands on test recomputed from the logits (low 3 of 40, intermediate 5 of 20, high 7 of 10 with the finding) equal model_meta.json; "
        "5 of 6 band tables of 3 heads agree.",
        "a. sinus_rule (test, clean pages): the rule misses 31 of 200 ECGs in AF (15.5%; of the missed, 12 show the 1 year row high and 14 the 5 year row high) "
        "and 6 of 40 paced ECGs (the paced row alone misses 9); it hides the rows by mistake on 45 of 3,000 index ECGs (1.5%).",
        "b. omi_vs_stemi_diagnosis (test, one picture per ECG): 1,200 ECGs, 150 with OMI; the STEMI diagnosis marks 100 of 150 at specificity 94.0%, "
        "the OMI high band 90 of 150 at 91.0%; OMI with an NSTEMI diagnosis 50 (25 high, 21 intermediate, 4 low); STEMI diagnosis without OMI 63 (33 high).",
        "c. omi_on_ptbxl (test, clean pages): 80 of 2,500 PTB-XL ECGs in the OMI high band (8 with the acute stage label, 60 with an infarction statement); "
        "chronic stage infarcts 170 (19 high, 61 intermediate, 90 low); stage unknown 210 (27 high); no infarction or ischemia statement 1,600 (5 high).",
        "d. acute_mi_by_time (test, clean pages): 800 ECGs within 24 hours (25.0% acute MI, mean predicted 18.1%), 1,100 beyond (9.0%, mean predicted 12.7%); "
        "all 15.8% (validation 14.3%); largest interval 6.5 days; 10,080 of 18,000 rows of the raw file beyond 24 hours (56.0%).",
        "e. rare_labels (test, clean pages): acute_mi_pattern 14 with the label (1 in 130), median 3.74%, 8 below 5%, 9 below 10%, 4 at 50% or more, maximum 76.8%, "
        "without the label median 0.024% and 99th percentile 7.4%; low_voltage 18 with the label (1 in 122), median 5.48%, 7 below 5%, 16 below 10%, 1 at 50% or more, "
        "maximum 18.8%, without the label median 0.274% and 99th percentile 9.6%; acute_mi_pattern on the 87 OMI ECGs median 4.92%.",
        "f. omi_above_acute_mi (test): clean 130 of 1,800 (7.2%), photo 10.1%, varied 15.1%, one picture per ECG 9.1%.",
        "g. auroc_drop (test, 4 heads, from the export report): clean to photo mean 0.0095, median 0.0072, smallest -0.0003 (lbbb), largest 0.0380 (low_voltage); "
        "clean to varied mean 0.0237, median 0.0263, smallest -0.0007 (rbbb), largest 0.0426 (omi).",
        "h. omi_negatives_without_acute_mi: test 600 of 700 (85.7%), validation 86.3%, training 90.9%, all 90.5%.",
        "i. omi_paced (validation and test, one picture per ECG): 33 ECGs within 24 hours flagged Paced, 6 of them with OMI (2 low, 3 intermediate, 1 high).",
    ]


# ---- the script as a whole, on made-up files ---------------------------------------------------
#
# The made-up model has identity calibration and the cuts 20% and 80% for its five heads with
# bands, so a logit of -3 is low (4.7%), 0 is intermediate (50%) and +3 is high (95.3%). The
# acute MI head has the calibration a = 2, b = 1. A band text has one letter per picture:
# "H" high on every picture, "LH" low on the clean page and high on the photo (the varied page
# is as the clean page), "LLH" low, low, and high on the varied page. A probability is one value
# for every picture, or (clean, photo) with the varied page as the clean page, or (clean, photo,
# varied). "picture" is the picture the export chooses for the ECG: the test gives every ECG an
# id whose hash makes that choice. One head outside the README results table is trained too
# (WORLD_OTHER_HEADS): it has no bands and no test AUROC, and no block may use it.
BAND_LOGIT = {"L": -3.0, "I": 0.0, "H": 3.0}
WORLD_BAND_HEADS = ("omi", "af_risk_1y", "af_risk_5y", "afib_flutter", "paced")
WORLD_PROBABILITY_HEADS = ("acute_mi", "acute_mi_pattern", "low_voltage")
WORLD_OTHER_HEADS = ("aux_male",)  # trained, group "aux": not a head of the README results table
ACUTE_MI_CALIBRATION = {"a": 2.0, "b": 1.0}
IDENTITY = {"a": 1.0, "b": 0.0}
DEFAULT_PROBABILITY = 0.01


def _ecg(name, dataset, split, picture="clean", labels=None, bands=None, probs=None, **raw) -> dict:
    return {"name": name, "dataset": dataset, "split": split, "picture": picture, "labels": labels or {}, "bands": bands or {}, "probs": probs or {}, "raw": raw}


WORLD = [
    # MIMIC, test. M1 to M3 are index ECGs of the new AF label, M4 to M6 are in atrial fibrillation.
    _ecg("M1", "mimic_iv_ecg", "test", "clean", {"af_risk_1y": 0}),
    _ecg("M2", "mimic_iv_ecg", "test", "photo", {"af_risk_1y": 1, "af_risk_5y": 1}, {"afib_flutter": "LH"}),
    _ecg("M3", "mimic_iv_ecg", "test", "clean", {"af_risk_1y": 0, "af_risk_5y": 0}, {"paced": "HL"}),
    _ecg("M4", "mimic_iv_ecg", "test", "photo", {"afib_flutter": 1}, {"afib_flutter": "HI", "af_risk_1y": "H", "af_risk_5y": "LH"}),
    _ecg("M5", "mimic_iv_ecg", "test", "clean", {"afib_flutter": 1}, {"paced": "HL", "af_risk_1y": "HL"}),
    _ecg("M6", "mimic_iv_ecg", "test", "clean", {"afib_flutter": 1}, {"afib_flutter": "HHL"}),
    # PTB-XL, test. P1 and P2 are paced (P2 also in AF), P3 to P6 and P12 are infarcts, P7 to P9 have low voltage.
    _ecg("P1", "ptbxl", "test", "clean", {"paced": 1}, {"paced": "IH", "af_risk_1y": "H"}),
    _ecg("P2", "ptbxl", "test", "photo", {"paced": 1, "afib_flutter": 1}, {"afib_flutter": "H"}),
    _ecg("P3", "ptbxl", "test", "clean", {"mi_any": 1}, {"omi": "HL"}, stage="Stadium III"),
    _ecg("P4", "ptbxl", "test", "clean", {"mi_any": 1}, {"omi": "I"}, stage="Stadium II-III"),
    _ecg("P5", "ptbxl", "test", "photo", {"mi_any": 1, "acute_mi_pattern": NAN}, {"omi": "H"}, stage="unknown"),
    _ecg("P6", "ptbxl", "test", "clean", {"mi_any": 1, "acute_mi_pattern": 1}, {"omi": "H"}, {"acute_mi_pattern": 0.6}, stage="Stadium I"),
    _ecg("P7", "ptbxl", "test", "clean", {"low_voltage": 1}, probs={"low_voltage": (0.04, 0.6)}),
    _ecg("P8", "ptbxl", "test", "photo", {"low_voltage": 1}, {"omi": "H"}, {"low_voltage": 0.2}),
    _ecg("P9", "ptbxl", "test", "clean", {"ischemic_sttc": 1, "low_voltage": 1}, {"omi": "I"}, {"low_voltage": 0.08, "acute_mi_pattern": 0.3}),
    _ecg("P10", "ptbxl", "test", "clean", {"acute_mi_pattern": NAN}, {"omi": "H"}, stage="Stadium I"),
    _ecg("P11", "ptbxl", "test", "photo", {"mi_any": NAN, "acute_mi_pattern": NAN}, stage="Stadium III"),
    _ecg("P12", "ptbxl", "test", "clean", {"mi_any": 1, "acute_mi_pattern": 1}, probs={"acute_mi_pattern": (0.04, 0.9)}, stage="Stadium I-II"),
    # Chongqing, test. C1 to C3 are an OMI, C4 to C7 are not, C8 to C10 were recorded more than 24 hours before angiography.
    _ecg("C1", "chongqing", "test", "clean", {"omi": 1, "acute_mi": 1}, {"omi": "HL"}, {"acute_mi": 0.9, "acute_mi_pattern": 0.02}, minutes=300, STEMI=1),
    _ecg("C2", "chongqing", "test", "photo", {"omi": 1, "acute_mi": 1}, {"omi": "HI"}, {"acute_mi": 0.8, "acute_mi_pattern": (0.04, 0.5)}, minutes=1440, NSTEMI=1),
    _ecg("C3", "chongqing", "test", "clean", {"omi": 1, "acute_mi": 1}, {"omi": "LH"}, {"acute_mi": 0.7, "acute_mi_pattern": 0.3}, minutes=60, NSTEMI=1, Paced=1),
    _ecg("C4", "chongqing", "test", "photo", {"omi": 0, "acute_mi": 1}, {"omi": "LH"}, {"acute_mi": 0.6}, minutes=100, STEMI=1),
    _ecg("C5", "chongqing", "test", "clean", {"omi": 0, "acute_mi": 1}, {"omi": "I"}, {"acute_mi": (0.5, 0.3, 0.5)}, minutes=200, NSTEMI=1),
    _ecg("C6", "chongqing", "test", "clean", {"omi": 0, "acute_mi": 0}, {"omi": "LLH"}, {"acute_mi": 0.1}, minutes=500, Paced=1),
    _ecg("C7", "chongqing", "test", "photo", {"omi": 0, "acute_mi": 0}, {"omi": "H"}, {"acute_mi": 0.2}, minutes=700),
    _ecg("C8", "chongqing", "test", "clean", {"omi": NAN, "acute_mi": 1}, {"omi": "H"}, {"acute_mi": 0.4}, minutes=1441, STEMI=1),
    _ecg("C9", "chongqing", "test", "clean", {"omi": NAN, "acute_mi": 0}, {"omi": "LLH"}, {"acute_mi": 0.1}, minutes=5000, Paced=1),
    _ecg("C10", "chongqing", "test", "photo", {"omi": NAN, "acute_mi": 0}, {"omi": "LH"}, {"acute_mi": 0.1}, minutes=10000),
    # Validation.
    _ecg("MV1", "mimic_iv_ecg", "val", "clean", {"af_risk_1y": 0, "af_risk_5y": 0}),
    _ecg("MV2", "mimic_iv_ecg", "val", "photo", {"afib_flutter": 1}, {"afib_flutter": "LH", "af_risk_1y": "H"}),
    _ecg("PV1", "ptbxl", "val", "clean", {"paced": 1}, {"paced": "H"}),
    _ecg("PV2", "ptbxl", "val", "clean", {"mi_any": 1, "low_voltage": 1}, {"omi": "I"}, {"low_voltage": 0.7}, stage="Stadium III"),
    _ecg("PV3", "ptbxl", "val", "photo", {"mi_any": 1, "acute_mi_pattern": 1}, {"omi": "H"}, {"acute_mi_pattern": 0.06}, stage="Stadium I"),
    _ecg("CV1", "chongqing", "val", "photo", {"omi": 1, "acute_mi": 1}, {"omi": "LI"}, {"acute_mi": 0.4}, minutes=30, STEMI=1, Paced=1),
    _ecg("CV2", "chongqing", "val", "clean", {"omi": 0, "acute_mi": 0}, probs={"acute_mi": 0.1}, minutes=1000),
    _ecg("CV3", "chongqing", "val", "clean", {"omi": NAN, "acute_mi": 1}, {"omi": "H"}, {"acute_mi": 0.3}, minutes=2000, NSTEMI=1),
    # Training rows: only in the manifests, never in the logits. The PTB-XL row is an OMI negative of the training
    # (an ECG without infarction or ischemia); it has no acute MI label and must not count among the Chongqing negatives.
    _ecg("T1", "chongqing", "train", labels={"omi": 0, "acute_mi": 0}, minutes=3000),
    _ecg("T2", "chongqing", "train", labels={"omi": 0, "acute_mi": 1}, minutes=100, NSTEMI=1),
    _ecg("T3", "chongqing", "train", labels={"omi": 1, "acute_mi": 1}, minutes=50, STEMI=1),
    _ecg("T4", "chongqing", "train", labels={"omi": 0, "acute_mi": 0}, minutes=9000),
    _ecg("PT1", "ptbxl", "train", labels={"omi": 0}),
]
MANIFEST_LABELS = {
    "ptbxl": {"acute_mi_pattern": 0.0, "afib_flutter": 0.0, "ischemic_sttc": 0.0, "low_voltage": 0.0, "mi_any": 0.0, "omi": NAN, "paced": 0.0},
    "chongqing": {"acute_mi": NAN, "omi": NAN},
    "mimic_iv_ecg": {"af_risk_1y": NAN, "af_risk_5y": NAN, "afib_flutter": 0.0},
}


def _three(value) -> list:
    """clean, photo, varied from one value (all three), two (clean, photo; varied as clean) or three."""
    values = list(value) if isinstance(value, (str, tuple)) else [value]
    return {1: values * 3, 2: values + values[:1], 3: values}[len(values)]


def _logits_of(ecg: dict, picture: int) -> np.ndarray:
    """The 25 raw logits of one made-up ECG on one picture (0 clean, 1 photo, 2 varied)."""
    row = np.zeros(len(TASK_KEYS), dtype=np.float32)
    for head in WORLD_BAND_HEADS:
        row[TASK_KEYS.index(head)] = BAND_LOGIT[_three(ecg["bands"].get(head, "L"))[picture]]
    for head in WORLD_PROBABILITY_HEADS:
        p = _three(ecg["probs"].get(head, DEFAULT_PROBABILITY))[picture]
        logit = math.log(p / (1 - p))
        row[TASK_KEYS.index(head)] = (logit - 1.0) / 2.0 if head == "acute_mi" else logit
    return row


def _with_ids(world: list) -> list:
    """Every made-up ECG with an id whose picture choice (the hash of the export) is the one its row names."""
    counters, out = {"ptbxl": 0, "chongqing": 0, "mimic_iv_ecg": 4000}, []
    for ecg in world:
        while True:
            counters[ecg["dataset"]] += 1
            number = counters[ecg["dataset"]]
            uid = f"chongqing:{number:05d}" if ecg["dataset"] == "chongqing" else f"{ecg['dataset']}:{number}"
            if int(export.rendering_choice([uid], 2)[0]) == {"clean": 0, "photo": 1}[ecg["picture"]]:
                break
        out.append({**ecg, "uid": uid, "number": number})
    return out


def _stored_thresholds(head: str, ecgs: dict, inverted: bool) -> dict:
    """A thresholds object whose band counts are computed as the export computes them (one picture per ECG)."""
    cuts = (0.8, 0.2) if inverted else (0.2, 0.8)  # inverted: a strong head, sens90 above spec90; the same two cuts
    th = {"sens90": {"threshold": cuts[0], "sensitivity": 0.9, "specificity": 0.6}, "spec90": {"threshold": cuts[1], "sensitivity": 0.6, "specificity": 0.9}}
    column = TASK_KEYS.index(head)
    for split in ("val", "test"):
        rows = ecgs[split]
        labels = np.array([{**MANIFEST_LABELS[e["dataset"]], **e["labels"]}.get(head, NAN) for e in rows], dtype=np.float64)
        choice = export.rendering_choice([e["uid"] for e in rows], 2)
        one = export.one_per_ecg([np.stack([_logits_of(e, picture) for e in rows]) for picture in (0, 1)], choice)
        counts = export_band_counts(labels, apply_platt(one[:, column], IDENTITY), th)
        block = {"n_pos": int(np.nansum(labels == 1)), "n_neg": int(np.nansum(labels == 0)), "bands": counts}
        if split == "val":
            th.update(block)
        else:
            th["test"] = {"sens90": {"sensitivity": 0.9, "specificity": 0.6}, "spec90": {"sensitivity": 0.6, "specificity": 0.9}, **block}
    return th


def _write_world(folder: Path) -> dict:
    """Write the made-up inputs below `folder` and return the paths of the four options."""
    world = _with_ids(WORLD)
    data = folder / "data"
    # Manifests, last row first: nothing may depend on the row order.
    for dataset, defaults in MANIFEST_LABELS.items():
        rows = [
            {"ecg_uid": e["uid"], "dataset": dataset, "patient_uid": f"{dataset}:p{e['number']}", "split": e["split"], "sig_index": i, **{f"y_{k}": v for k, v in {**defaults, **e["labels"]}.items()}}
            for i, e in enumerate(e for e in world if e["dataset"] == dataset)
        ]
        (data / "processed" / dataset).mkdir(parents=True)
        pd.DataFrame(rows[::-1]).to_csv(data / "processed" / dataset / "manifest.csv", index=False)
    # The raw Chongqing table: every Chongqing ECG and one record that is not in the manifest (2500 minutes).
    table = [
        {"Patient_id": f"P{e['number']:05d}", "ecg_row_record": f"{e['number']:05d}.dat", "Time_Interval": e["raw"]["minutes"], "AMI": int(e["labels"]["acute_mi"] == 1),
         "NSTEMI": e["raw"].get("NSTEMI", 0), "STEMI": e["raw"].get("STEMI", 0), "Paced": e["raw"].get("Paced", 0)}
        for e in world if e["dataset"] == "chongqing"
    ]
    table.append({"Patient_id": "P99999", "ecg_row_record": "99999.dat", "Time_Interval": 2500, "AMI": 0, "NSTEMI": 0, "STEMI": 0, "Paced": 1})
    (data / "raw" / "chongqing" / "csv" / "CSV").mkdir(parents=True)
    pd.DataFrame(table[::-1]).to_csv(data / "raw" / "chongqing" / "csv" / "CSV" / "train.csv", index=False)
    # The PTB-XL database file, one folder below raw/ptb-xl as in the download. An empty stage is an empty field.
    db = [{"ecg_id": e["number"], "patient_id": 1.0, "infarction_stadium1": e["raw"].get("stage", ""), "report": "made up"} for e in world if e["dataset"] == "ptbxl"]
    (data / "raw" / "ptb-xl" / "ptb-xl-1.0.3").mkdir(parents=True)
    pd.DataFrame(db[::-1]).to_csv(data / "raw" / "ptb-xl" / "ptb-xl-1.0.3" / "ptbxl_database.csv", index=False)
    # The logits, in another order than the manifests (by name).
    ecgs = {split: sorted((e for e in world if e["split"] == split), key=lambda e: e["name"]) for split in ("val", "test")}
    arrays = {"task_keys": np.asarray(TASK_KEYS, dtype=str), "trained_mask": np.array([k in WORLD_BAND_HEADS + WORLD_PROBABILITY_HEADS + WORLD_OTHER_HEADS for k in TASK_KEYS])}
    for split, rows in ecgs.items():
        arrays[f"{split}_ecg_uid"] = np.asarray([e["uid"] for e in rows], dtype=str)
        for picture, name in enumerate(("clean", "photo", "varied")):
            if split == "test" or name != "varied":
                arrays[f"{split}_{name}"] = np.stack([_logits_of(e, picture) for e in rows])
    (folder / "run").mkdir()
    np.savez(folder / "run" / "export_logits.npz", **arrays)
    # The model metadata: band counts from the functions of the export.
    tasks = []
    for key in TASK_KEYS:
        task = TaskMeta.from_registry(key)
        if key in WORLD_BAND_HEADS + WORLD_PROBABILITY_HEADS + WORLD_OTHER_HEADS:
            task.trained, task.calibration = True, dict(ACUTE_MI_CALIBRATION if key == "acute_mi" else IDENTITY)
        if key in WORLD_BAND_HEADS:
            task.thresholds = _stored_thresholds(key, ecgs, inverted=key == "afib_flutter")
        tasks.append(task)
    model = folder / "model"
    model.mkdir()
    ModelMeta(model_name="made-up", created_utc="2026-01-01T00:00:00Z", backbone="none", preprocess=PreprocessSpec(height=96, width=128).to_dict(), tasks=tasks).save(model / "model_meta.json")
    # The export report: the sha256 of the metadata and the made-up test AUROCs.
    report = {"sha256": {"meta": hashlib.sha256((model / "model_meta.json").read_bytes()).hexdigest()}, "test": TEST_METRICS}
    (folder / "export_report.json").write_text(json.dumps(report))
    return {"logits": folder / "run" / "export_logits.npz", "model_dir": model, "data_dir": data, "export_report": folder / "export_report.json", "uids": {e["name"]: e["uid"] for e in world}}


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    return _write_world(tmp_path_factory.mktemp("extra_report_world"))


def _args(world: dict, out: Path, **changed) -> list:
    paths = {**{k: world[k] for k in ("logits", "model_dir", "data_dir", "export_report")}, **changed}
    return ["--logits", str(paths["logits"]), "--model-dir", str(paths["model_dir"]), "--data-dir", str(paths["data_dir"]), "--export-report", str(paths["export_report"]), "--out", str(out)]


def _sinus(af: tuple, paced: tuple, index_1y: tuple, index_5y: tuple) -> dict:
    """A sinus_rule entry from (n, fires, missed, share, own row alone, 1 year high, 5 years high) and (n, hidden, share)."""
    names = ("n", "rule_fires", "missed", "missed_share", "missed_by_{}_row_alone", "missed_with_af_risk_1y_high", "missed_with_af_risk_5y_high")
    return {
        "af_ecgs": {name.format("afib_flutter"): v for name, v in zip(names, af)},
        "paced_ecgs": {name.format("paced"): v for name, v in zip(names, paced)},
        "new_af_index_ecgs": {"af_risk_1y": dict(zip(("n", "hidden_by_mistake", "hidden_share"), index_1y)), "af_risk_5y": dict(zip(("n", "hidden_by_mistake", "hidden_share"), index_5y))},
    }


def test_the_made_up_ids_get_the_picture_their_row_names(world):
    for ecg in WORLD:
        assert int(er.rendering_choice([world["uids"][ecg["name"]]])[0]) == {"clean": 0, "photo": 1}[ecg["picture"]], ecg["name"]


def test_run_on_made_up_files_gives_the_counts_worked_out_by_hand(world, tmp_path, capsys):
    out = tmp_path / "reports" / "extra.json"  # the folder is made by the script
    assert er.main(_args(world, out)) == 0
    printed = capsys.readouterr()
    text = out.read_text()
    report = json.loads(text)
    assert list(report) == [
        "what", "model", "inputs", "how_to_read", "method_check", "sinus_rule", "omi_vs_stemi_diagnosis", "omi_on_ptbxl", "acute_mi_by_time", "rare_labels",
        "omi_above_acute_mi", "auroc_drop", "omi_negatives_without_acute_mi", "omi_paced",
    ]
    assert report["model"] == {"name": "made-up", "created_utc": "2026-01-01T00:00:00Z"}

    # ---- the method check. OMI on test, one picture per ECG: C1 high (clean), C2 intermediate (photo), C3 low (clean)
    # are the three OMI ECGs; C4 high (photo), C5 intermediate, C6 low (clean), C7 high are the four without OMI.
    check = report["method_check"]
    omi_test = _table((1, 2), (1, 2), (1, 3))
    assert check["passed"] is True and check["omi_test"] == {"recomputed": omi_test, "stored_in_model_meta": omi_test, "equal": True}
    assert check["all_heads_with_bands"] == {"heads": sorted(WORLD_BAND_HEADS), "tables_compared": 10, "tables_equal": 10}
    assert check["export_report_names_this_model_meta"] is True and check["pictures"].startswith("one picture per ECG")

    # ---- sinus_rule, test. The rule fires (AF row or paced row high):
    #   clean pages   M3 (paced row), M4 (AF row), M5 (paced row), M6, P2
    #   photos        M2 (AF row), M6, P1 (paced row), P2
    #   varied pages  as clean pages, but not M6 (its AF row is low there)
    #   one per ECG   M2 (photo), M3, M5, M6 (clean), P2 (photo)
    # ECGs in AF: M4, M5, M6, P2. Paced ECGs: P1, P2. Index ECGs: M1, M2, M3 (1 year) and M2, M3 (5 years).
    rule = report["sinus_rule"]
    assert rule["pictures"] == {"clean": "clean pages", "photo": "simulated photos", "varied": "varied pages (test split only)", "one_per_ecg": er.PICTURES["one_per_ecg"]}
    assert list(rule["test"]) == ["clean", "photo", "varied", "one_per_ecg"] and list(rule["val"]) == ["clean", "photo", "one_per_ecg"]
    # clean: no AF ECG missed; the AF row alone misses M5. P1 missed (1 year row high); the paced row alone misses P1 and P2. M3 hidden.
    _assert_same(rule["test"]["clean"], _sinus((4, 4, 0, 0.0, 1, 0, 0), (2, 1, 1, 0.5, 2, 1, 0), (3, 1, 0.3333), (2, 1, 0.5)), "sinus clean")
    # photo: M4 and M5 missed; on M4 both new AF rows are high, on M5 none. No paced ECG missed; the paced row alone misses P2. M2 hidden.
    _assert_same(rule["test"]["photo"], _sinus((4, 2, 2, 0.5, 2, 1, 1), (2, 2, 0, 0.0, 1, 0, 0), (3, 1, 0.3333), (2, 1, 0.5)), "sinus photo")
    # varied: M6 missed, its new AF rows are low; the AF row alone misses M5 and M6.
    _assert_same(rule["test"]["varied"], _sinus((4, 3, 1, 0.25, 2, 0, 0), (2, 1, 1, 0.5, 2, 1, 0), (3, 1, 0.3333), (2, 1, 0.5)), "sinus varied")
    # one per ECG: M4 missed (photo: both new AF rows high); the AF row alone misses M4 and M5. P1 missed. M2 and M3 hidden.
    _assert_same(rule["test"]["one_per_ecg"], _sinus((4, 3, 1, 0.25, 2, 1, 1), (2, 1, 1, 0.5, 2, 1, 0), (3, 2, 0.6667), (2, 2, 1.0)), "sinus one per ECG")
    # validation: MV2 in AF is missed on the clean page (1 year row high) and caught on the photo, which is also its one picture. PV1 paced, caught.
    _assert_same(rule["val"]["clean"], _sinus((1, 0, 1, 1.0, 1, 1, 0), (1, 1, 0, 0.0, 0, 0, 0), (1, 0, 0.0), (1, 0, 0.0)), "sinus val clean")
    for picture in ("photo", "one_per_ecg"):
        _assert_same(rule["val"][picture], _sinus((1, 1, 0, 0.0, 0, 0, 0), (1, 1, 0, 0.0, 0, 0, 0), (1, 0, 0.0), (1, 0, 0.0)), f"sinus val {picture}")

    # ---- omi_vs_stemi_diagnosis, one picture per ECG. Test: 7 ECGs with a label, C1 to C3 OMI.
    #   STEMI diagnosis: C1 of the 3 OMI; of the 4 without OMI only C4 has it. C8 has it too but no OMI label.
    #   High band: C1 of the 3 OMI; C4 and C7 of the 4 without OMI are high, so 2 of 4 are not.
    #   OMI with NSTEMI: C2 (intermediate), C3 (low). OMI with STEMI: C1 (high). STEMI without OMI: C4 (high).
    stemi = report["omi_vs_stemi_diagnosis"]
    assert stemi["pictures"] == er.PICTURES["one_per_ecg"]
    _assert_same(stemi["test"], {
        "ecgs_with_omi_label": {"n": 7, "n_omi": 3},
        "stemi_diagnosis": {"marks_omi": {"k": 1, "n": 3, "share": 0.3333}, "specificity": {"k": 3, "n": 4, "share": 0.75}},
        "omi_high_band": {"marks_omi": {"k": 1, "n": 3, "share": 0.3333}, "specificity": {"k": 2, "n": 4, "share": 0.5}},
        "omi_with_nstemi_diagnosis": {"n": 2, "bands": _bands(1, 1, 0)},
        "omi_with_stemi_diagnosis": {"n": 1, "bands": _bands(0, 0, 1)},
        "omi_with_neither_diagnosis": {"n": 0, "bands": _bands(0, 0, 0)},
        "stemi_diagnosis_without_omi": {"n": 1, "bands": _bands(0, 0, 1)},
    }, "stemi test")
    # Validation: CV1 (OMI, STEMI, intermediate on its photo) and CV2 (no OMI, low). CV3 has no OMI label.
    _assert_same(stemi["val"], {
        "ecgs_with_omi_label": {"n": 2, "n_omi": 1},
        "stemi_diagnosis": {"marks_omi": {"k": 1, "n": 1, "share": 1.0}, "specificity": {"k": 1, "n": 1, "share": 1.0}},
        "omi_high_band": {"marks_omi": {"k": 0, "n": 1, "share": 0.0}, "specificity": {"k": 1, "n": 1, "share": 1.0}},
        "omi_with_nstemi_diagnosis": {"n": 0, "bands": _bands(0, 0, 0)},
        "omi_with_stemi_diagnosis": {"n": 1, "bands": _bands(0, 1, 0)},
        "omi_with_neither_diagnosis": {"n": 0, "bands": _bands(0, 0, 0)},
        "stemi_diagnosis_without_omi": {"n": 0, "bands": _bands(0, 0, 0)},
    }, "stemi val")

    # ---- omi_on_ptbxl, clean pages, test. OMI band on the clean page: high P3, P5, P6, P8, P10; intermediate P4, P9;
    # low P1, P2, P7, P11, P12. In the high band: the acute stage label on P6; an infarction statement on P3, P5, P6.
    # Chronic stage infarcts: P3 (high), P4 (intermediate); P11 has the stage but no infarction label. Stage unknown: P5.
    # No infarction or ischemia statement: P1, P2, P7 (low), P8 (high); not P9 (ischemia), P10 (acute label unknown), P11.
    ptb = report["omi_on_ptbxl"]
    assert ptb["pictures"] == "clean pages"
    _assert_same(ptb["test"], {
        "ecgs": {"n": 12, "bands": _bands(5, 2, 5), "high_share": 0.4167},
        "in_high_band": {"n": 5, "with_acute_stage_label": 1, "with_infarction_statement": 3},
        "infarct_chronic_stage": {"n": 2, "bands": _bands(0, 1, 1), "high_share": 0.5},
        "infarct_stage_unknown": {"n": 1, "bands": _bands(0, 0, 1), "high_share": 1.0},
        "no_infarction_or_ischemia_statement": {"n": 4, "bands": _bands(3, 0, 1), "high_share": 0.25},
    }, "ptbxl test")
    # Validation: PV1 low, PV2 intermediate (chronic stage infarct), PV3 high (acute). Nobody with stage unknown.
    _assert_same(ptb["val"]["infarct_chronic_stage"], {"n": 1, "bands": _bands(0, 1, 0), "high_share": 0.0}, "ptbxl val chronic")
    _assert_same(ptb["val"]["infarct_stage_unknown"], {"n": 0, "bands": _bands(0, 0, 0), "high_share": None}, "ptbxl val unknown")
    _assert_same(ptb["val"]["in_high_band"], {"n": 1, "with_acute_stage_label": 1, "with_infarction_statement": 1}, "ptbxl val high")

    # ---- acute_mi_by_time, clean pages. Test, 10 Chongqing ECGs, acute MI on C1 to C5 and C8.
    #   Up to 24 hours: C1 to C7 (C2 at exactly 1440 minutes): 5 acute MI; mean (0.9 + 0.8 + 0.7 + 0.6 + 0.5 + 0.1 + 0.2) / 7 = 0.542857.
    #   Beyond: C8 (1441 minutes), C9, C10: 1 acute MI; mean (0.4 + 0.1 + 0.1) / 3 = 0.2. All: mean 4.4 / 10 = 0.44.
    #   Largest interval 10000 minutes = 6.94 days.
    by_time = report["acute_mi_by_time"]
    _assert_same(by_time["test"], {
        "all": {"n": 10, "n_acute_mi": 6, "share": 0.6, "mean_predicted": 0.44},
        "within_24h": {"n": 7, "n_acute_mi": 5, "share": 0.7143, "mean_predicted": 0.542857},
        "beyond_24h": {"n": 3, "n_acute_mi": 1, "share": 0.3333, "mean_predicted": 0.2},
        "largest_interval_minutes": 10000,
        "largest_interval_days": 6.94,
    }, "time test")
    # Validation: CV1 (30 minutes, acute MI, 0.4), CV2 (1000 minutes, 0.1), CV3 (2000 minutes, acute MI, 0.3).
    _assert_same(by_time["val"], {
        "all": {"n": 3, "n_acute_mi": 2, "share": 0.6667, "mean_predicted": 0.266667},
        "within_24h": {"n": 2, "n_acute_mi": 1, "share": 0.5, "mean_predicted": 0.25},
        "beyond_24h": {"n": 1, "n_acute_mi": 1, "share": 1.0, "mean_predicted": 0.3},
        "largest_interval_minutes": 2000,
        "largest_interval_days": 1.39,
    }, "time val")
    # The raw table: 10 test, 3 validation and 4 training rows and the record without a manifest row: 18. Beyond 24 hours:
    # C8, C9, C10, CV3, T1, T4 and that record: 7 of 18 = 0.3889.
    _assert_same(by_time["raw_file"], {"n": 18, "beyond_24h": 7, "share": 0.3889, "largest_interval_minutes": 10000}, "time raw")

    # ---- rare_labels, clean pages, test.
    # Acute MI pattern: with the label P6 (0.6) and P12 (0.04): median 0.32. Without it P1, P2, P3, P4, P7, P8 (0.01 each)
    #   and P9 (0.3): median 0.01, 99th percentile at position 5.94: 0.01 + 0.94 * 0.29 = 0.2826. 2 of 9: "1 in 5" (4.5 goes up).
    # Low voltage: with the label P7 (0.04), P8 (0.2), P9 (0.08): median 0.08. Without it the other 9 PTB-XL ECGs at 0.01. 3 of 12.
    # Acute MI pattern row on the OMI ECGs C1 (0.02), C2 (0.04), C3 (0.3): median 0.04, two below 5%.
    # The block uses the clean pages. P7 (0.6), P12 (0.9) and C2 (0.5) have other values on their photos, which must not count,
    #   also not for C2, whose one picture is the photo.
    _assert_same(report["rare_labels"]["test"], {
        "acute_mi_pattern": {
            "with_label": {"n": 2, "median": 0.32, "below_5_percent": 1, "below_10_percent": 1, "at_50_percent_or_more": 1, "maximum": 0.6},
            "without_label": {"n": 7, "median": 0.01, "percentile_99": 0.2826},
            "prevalence": {"k": 2, "n": 9, "share": 0.2222, "one_in": 5},
        },
        "low_voltage": {
            "with_label": {"n": 3, "median": 0.08, "below_5_percent": 1, "below_10_percent": 2, "at_50_percent_or_more": 0, "maximum": 0.2},
            "without_label": {"n": 9, "median": 0.01, "percentile_99": 0.01},
            "prevalence": {"k": 3, "n": 12, "share": 0.25, "one_in": 4},
        },
        "acute_mi_pattern_on_omi_ecgs": {"n": 3, "median": 0.04, "below_5_percent": 2},
    }, "rare test")
    _assert_same(report["rare_labels"]["val"]["low_voltage"]["with_label"], {"n": 1, "median": 0.7, "below_5_percent": 0, "below_10_percent": 0, "at_50_percent_or_more": 1, "maximum": 0.7}, "rare val")

    # ---- omi_above_acute_mi. OMI probability by band: low 0.047, intermediate 0.5, high 0.953. Test, 10 Chongqing ECGs:
    #   clean   C1 (0.953 > 0.9), C2 (0.953 > 0.8), C7, C8. Not C5: 0.5 against 0.5 is not above.
    #   photo   C3 (0.953 > 0.7), C4 (0.953 > 0.6), C5 (0.5 > 0.3), C7, C8, C10
    #   varied  C1, C2, C6 (0.953 > 0.1), C7, C8, C9
    #   one     C1 (clean), C4 (photo), C7 (photo), C8 (clean), C10 (photo)
    above = report["omi_above_acute_mi"]
    _assert_same(above["test"], {"clean": {"k": 4, "n": 10, "share": 0.4}, "photo": {"k": 6, "n": 10, "share": 0.6}, "varied": {"k": 6, "n": 10, "share": 0.6}, "one_per_ecg": {"k": 5, "n": 10, "share": 0.5}}, "above test")
    # Validation: clean CV3 (0.953 > 0.3); photo CV1 (0.5 > 0.4) and CV3; one per ECG CV1 (photo) and CV3 (clean).
    _assert_same(above["val"], {"clean": {"k": 1, "n": 3, "share": 0.3333}, "photo": {"k": 2, "n": 3, "share": 0.6667}, "one_per_ecg": {"k": 2, "n": 3, "share": 0.6667}}, "above val")

    # ---- auroc_drop: the made-up AUROCs of the export report (see AUROC_DROP).
    _assert_same({k: v for k, v in report["auroc_drop"].items() if k not in ("what", "pictures")}, AUROC_DROP, "auroc drop")

    # ---- omi_negatives_without_acute_mi. Test: C4 to C7, without acute MI C6 and C7. Validation: CV2. Training: T1, T2, T4,
    # without acute MI T1 and T4 (the PTB-XL training negative PT1 is not a Chongqing ECG). All: 8 negatives, 5 without.
    negatives = report["omi_negatives_without_acute_mi"]
    _assert_same({k: negatives[k] for k in ("test", "val", "train", "all")}, {
        "test": {"n_negatives": 4, "without_acute_mi": 2, "share": 0.5},
        "val": {"n_negatives": 1, "without_acute_mi": 1, "share": 1.0},
        "train": {"n_negatives": 3, "without_acute_mi": 2, "share": 0.6667},
        "all": {"n_negatives": 8, "without_acute_mi": 5, "share": 0.625},
    }, "negatives")

    # ---- omi_paced, one picture per ECG. Test: flagged Paced with an OMI label are C3 (OMI, low) and C6 (low); C9 is flagged
    # but has no OMI label. Validation: CV1 (OMI, intermediate on its photo).
    paced = report["omi_paced"]
    _assert_same({k: paced[k] for k in ("val", "test", "val_and_test")}, {
        "val": {"paced_ecgs_with_omi_label": {"n": 1, "n_omi": 1, "bands": _bands(0, 1, 0)}, "paced_omi_ecgs": {"n": 1, "bands": _bands(0, 1, 0)}},
        "test": {"paced_ecgs_with_omi_label": {"n": 2, "n_omi": 1, "bands": _bands(2, 0, 0)}, "paced_omi_ecgs": {"n": 1, "bands": _bands(1, 0, 0)}},
        "val_and_test": {"paced_ecgs_with_omi_label": {"n": 3, "n_omi": 2, "bands": _bands(2, 1, 0)}, "paced_omi_ecgs": {"n": 2, "bands": _bands(1, 1, 0)}},
    }, "paced")

    # ---- the report says that the input check of the page is not applied.
    assert "input check of the page is not applied" in report["how_to_read"]["input_check"] and "input check of the page is not applied" in rule["what"]

    # ---- every block says which pictures it uses, and what it is.
    for block in ("sinus_rule", "omi_vs_stemi_diagnosis", "omi_on_ptbxl", "acute_mi_by_time", "rare_labels", "omi_above_acute_mi", "auroc_drop", "omi_negatives_without_acute_mi", "omi_paced"):
        assert report[block]["pictures"] and isinstance(report[block]["what"], str), block

    # ---- the input files: named without a path of this machine, with the sha256 of the file.
    inputs = report["inputs"]
    assert list(inputs) == ["logits", "model_meta", "export_report", "manifest_ptbxl", "manifest_chongqing", "manifest_mimic_iv_ecg", "chongqing_table", "ptbxl_database"]
    files = {
        "logits": world["logits"], "model_meta": world["model_dir"] / "model_meta.json", "export_report": world["export_report"],
        "manifest_ptbxl": world["data_dir"] / "processed" / "ptbxl" / "manifest.csv", "manifest_chongqing": world["data_dir"] / "processed" / "chongqing" / "manifest.csv",
        "manifest_mimic_iv_ecg": world["data_dir"] / "processed" / "mimic_iv_ecg" / "manifest.csv", "chongqing_table": world["data_dir"] / "raw" / "chongqing" / "csv" / "CSV" / "train.csv",
        "ptbxl_database": world["data_dir"] / "raw" / "ptb-xl" / "ptb-xl-1.0.3" / "ptbxl_database.csv",
    }
    for name, path in files.items():
        assert inputs[name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), name
    assert inputs["manifest_ptbxl"]["path"] == "outside the repository: processed/ptbxl/manifest.csv" and inputs["logits"]["path"] == "outside the repository: export_logits.npz"
    assert inputs["ptbxl_database"]["path"] == "outside the repository: raw/ptb-xl/ptb-xl-1.0.3/ptbxl_database.csv"
    assert str(world["data_dir"].parent) not in text and str(tmp_path) not in text and str(ROOT) not in text and "/tmp" not in text
    assert "created" not in {key for key in report} and "seconds" not in text  # no time stamp of the run, no run time
    assert text.endswith("}\n") and "NaN" not in text

    # ---- stdout: one line for the method check and one per block; the note on the written file goes to stderr.
    lines = printed.out.strip().splitlines()
    assert len(lines) == 10 and lines[0].startswith("method check passed: OMI bands on test recomputed from the logits (low 1 of 2, intermediate 1 of 2, high 1 of 3 with the finding)")
    assert [line.split(" ")[0] for line in lines[1:]] == ["a.", "b.", "c.", "d.", "e.", "f.", "g.", "h.", "i."]
    assert [line.split(" ")[1] for line in lines[1:]] == ["sinus_rule", "omi_vs_stemi_diagnosis", "omi_on_ptbxl", "acute_mi_by_time", "rare_labels", "omi_above_acute_mi", "auroc_drop", "omi_negatives_without_acute_mi:", "omi_paced"]
    assert "the rule misses 0 of 4 ECGs in AF" in lines[1] and "1 of 2 paced ECGs (the paced row alone misses 2)" in lines[1] and "1 of 3 index ECGs (33.3%)" in lines[1]
    assert "the STEMI diagnosis marks 1 of 3 at specificity 75.0%, the OMI high band 1 of 3 at 50.0%" in lines[2]
    assert "clean 4 of 10 (40.0%), photo 60.0%, varied 60.0%, one picture per ECG 50.0%" in lines[6]
    assert "smallest -0.0100 (acute_mi_pattern), largest 0.0500 (low_voltage)" in lines[7] and "largest 0.0800 (omi)" in lines[7]
    assert printed.err.strip() == f"wrote {out}"
    assert "\u2014" not in text + printed.out and "\u2013" not in text + printed.out


def test_a_second_run_writes_the_same_bytes(world, tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert er.main(_args(world, first)) == 0
    assert er.main(_args(world, second)) == 0
    assert first.read_bytes() == second.read_bytes() and len(first.read_bytes()) > 5000
    # The same inputs from a copy in another folder: still the same bytes, so no folder name is in the file.
    copy = tmp_path / "copy"
    shutil.copytree(world["data_dir"].parent, copy)
    third = tmp_path / "third.json"
    moved = {"logits": copy / "run" / "export_logits.npz", "model_dir": copy / "model", "data_dir": copy / "data", "export_report": copy / "export_report.json"}
    assert er.main(_args(world, third, **moved)) == 0
    assert third.read_bytes() == first.read_bytes()


def test_the_method_check_failing_on_purpose_stops_the_run(world, tmp_path, capsys):
    """A model_meta.json whose stored OMI test counts are off by one ECG: one line, exit code 2, nothing written."""
    model = tmp_path / "model"
    model.mkdir()
    meta = json.loads((world["model_dir"] / "model_meta.json").read_text())
    omi = next(t for t in meta["tasks"] if t["key"] == "omi")
    assert omi["thresholds"]["test"]["bands"] == _table((1, 2), (1, 2), (1, 3))
    omi["thresholds"]["test"]["bands"]["low"]["n_pos"] = 0  # the real count is 1 of 2
    omi["thresholds"]["test"]["bands"]["high"]["n_pos"] = 2  # the real count is 1 of 3
    (model / "model_meta.json").write_text(json.dumps(meta))
    out = tmp_path / "extra.json"
    assert er.main(_args(world, out, model_dir=model)) == 2
    printed = capsys.readouterr()
    err = printed.err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: method check failed") and "1 of 10 tables" in err[0] and "omi on test" in err[0]
    assert "recomputed low 1 of 2, intermediate 1 of 2, high 1 of 3" in err[0] and "stored low 0 of 2, intermediate 1 of 2, high 2 of 3" in err[0]
    assert printed.out == "" and not out.exists()
    # Logits of other ECG pictures (the photo and the clean page swapped) change the choice of one picture per ECG: stopped as well.
    arrays = dict(np.load(world["logits"]))
    arrays["test_clean"], arrays["test_photo"] = arrays["test_photo"], arrays["test_clean"]
    np.savez(tmp_path / "swapped.npz", **arrays)
    assert er.main(_args(world, out, logits=tmp_path / "swapped.npz")) == 2
    assert capsys.readouterr().err.startswith("error: method check failed") and not out.exists()
    # An export report of another model: the method check holds, but the report names another model_meta.json.
    other = tmp_path / "other_report.json"
    other.write_text(json.dumps({"sha256": {"meta": "0" * 64}, "test": TEST_METRICS}))
    assert er.main(_args(world, out, export_report=other)) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "written for another model_meta.json" in err[0] and not out.exists()
    # An older export report without a sha256 block is accepted, and the report says that this was not checked.
    other.write_text(json.dumps({"test": TEST_METRICS}))
    assert er.main(_args(world, out, export_report=other)) == 0
    assert json.loads(out.read_text())["method_check"]["export_report_names_this_model_meta"] is None


def test_missing_or_unfit_inputs_exit_with_code_2_and_one_line(world, tmp_path, capsys):
    out = tmp_path / "extra.json"

    def error(**changed) -> str:
        assert er.main(_args(world, out, **changed)) == 2
        printed = capsys.readouterr()
        lines = printed.err.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith("error: ") and printed.out == "" and not out.exists()
        return lines[0]

    # The logits file exists only after an export: the message says so.
    line = error(logits=tmp_path / "no" / "export_logits.npz")
    assert "export_logits.npz not found" in line and "ecgai.train.export" in line and "--logits" in line
    assert "model_meta.json not found" in error(model_dir=tmp_path / "no_model")
    line = error(export_report=tmp_path / "no_report.json")
    assert "no_report.json not found" in line and "--export-report" in line
    line = error(data_dir=tmp_path / "no_data")
    assert line.startswith("error: data not found") and line.count("manifest.csv") >= 3 and "train.csv" in line and "ptbxl_database.csv" in line
    # A file that is not what it should be.
    (tmp_path / "garbage.npz").write_bytes(b"not an npz file")
    assert "cannot be read as an .npz file" in error(logits=tmp_path / "garbage.npz")
    arrays = dict(np.load(world["logits"]))
    np.savez(tmp_path / "no_varied.npz", **{k: v for k, v in arrays.items() if k != "test_varied"})
    assert "it has no array test_varied" in error(logits=tmp_path / "no_varied.npz")
    np.savez(tmp_path / "short.npz", **{**arrays, "val_photo": arrays["val_photo"][:-1]})
    assert "the array val_photo has the shape" in error(logits=tmp_path / "short.npz")
    np.savez(tmp_path / "other_heads.npz", **{**arrays, "task_keys": arrays["task_keys"][::-1]})
    assert "list different heads" in error(logits=tmp_path / "other_heads.npz")
    np.savez(tmp_path / "other_ecgs.npz", **{**arrays, "test_ecg_uid": np.asarray([f"ptbxl:{900000 + i}" for i in range(len(arrays["test_ecg_uid"]))])})
    line = error(logits=tmp_path / "other_ecgs.npz")
    assert "28 of 28 test ECGs of the logits are not in the manifests (first: ptbxl:900000)" in line
    np.savez(tmp_path / "wrong_split.npz", **{**arrays, "val_ecg_uid": arrays["test_ecg_uid"][:8]})
    assert "in another split (test)" in error(logits=tmp_path / "wrong_split.npz")
    # A logit that is not a finite number, in pictures and heads the method check does not look at: the run stops.
    # (Counted on, it would be an "intermediate" band, or a median that is missing without a reason.)
    for name, row, head, value in (("test_varied", 3, "afib_flutter", NAN), ("val_clean", 0, "low_voltage", NAN), ("test_photo", 5, "acute_mi", float("inf")), ("val_photo", 2, "aux_male", NAN)):
        changed = {k: v.copy() for k, v in arrays.items()}
        changed[name][row, TASK_KEYS.index(head)] = value
        np.savez(tmp_path / "not_finite.npz", **changed)
        uid = arrays[name.split("_")[0] + "_ecg_uid"][row]
        assert f"the array {name} holds values that are not finite numbers (1 in the columns of trained heads, first: head {head}, ECG {uid})" in error(logits=tmp_path / "not_finite.npz")
    # The column of a head that is not trained is never read: the same report, whatever it holds.
    assert er.main(_args(world, out)) == 0
    usual = json.loads(out.read_text())
    changed = {k: v.copy() for k, v in arrays.items()}
    changed["test_clean"][:, TASK_KEYS.index("lvsd")] = NAN
    np.savez(tmp_path / "untrained.npz", **changed)
    assert er.main(_args(world, out, logits=tmp_path / "untrained.npz")) == 0
    other = json.loads(out.read_text())
    assert usual["inputs"].pop("logits") != other["inputs"].pop("logits") and other == usual
    out.unlink()
    capsys.readouterr()
    # An ECG twice in the logits of a split would count twice.
    again = {**arrays, **{f"test_{r}": np.concatenate([arrays[f"test_{r}"], arrays[f"test_{r}"][4:5]]) for r in ("clean", "photo", "varied")}, "test_ecg_uid": np.concatenate([arrays["test_ecg_uid"], arrays["test_ecg_uid"][4:5]])}
    np.savez(tmp_path / "twice.npz", **again)
    assert f"the array test_ecg_uid holds an ECG id more than once (1 ids, first: {arrays['test_ecg_uid'][4]})" in error(logits=tmp_path / "twice.npz")
    (tmp_path / "report.json").write_text("{}")
    assert 'it has no "test" block' in error(export_report=tmp_path / "report.json")
    # A model without bands for a head the report needs.
    model = tmp_path / "model"
    model.mkdir()
    meta = json.loads((world["model_dir"] / "model_meta.json").read_text())
    next(t for t in meta["tasks"] if t["key"] == "paced")["thresholds"] = None
    (model / "model_meta.json").write_text(json.dumps(meta))
    line = error(model_dir=model)
    assert "no bands for paced" in line and "This report needs them" in line
    (model / "model_meta.json").write_text("{}")
    assert "model_meta.json cannot be used" in error(model_dir=model)
    # Data that does not fit: a Chongqing ECG without a row in the raw table, and two database files.
    data = tmp_path / "data"
    shutil.copytree(world["data_dir"], data)
    table_path = data / "raw" / "chongqing" / "csv" / "CSV" / "train.csv"
    table = pd.read_csv(table_path, dtype=str)
    table[table["ecg_row_record"] != world["uids"]["C1"].split(":")[1] + ".dat"].to_csv(table_path, index=False)
    assert "1 Chongqing test ECGs have no row with a time to angiography" in error(data_dir=data)
    table.drop(columns=["Paced"]).to_csv(table_path, index=False)
    assert "train.csv has no column Paced" in error(data_dir=data)
    # A record twice in the raw Chongqing table, an ECG twice in the PTB-XL database file: one line, not a traceback.
    pd.concat([table, table.iloc[:1]]).to_csv(table_path, index=False)
    assert f"train.csv holds a record more than once (column ecg_row_record, first: {table['ecg_row_record'].iloc[0]})" in error(data_dir=data)
    table.to_csv(table_path, index=False)
    db_path = data / "raw" / "ptb-xl" / "ptb-xl-1.0.3" / "ptbxl_database.csv"
    db_text = db_path.read_text()
    db_path.write_text(db_text + db_text.splitlines()[1] + "\n")
    assert "ptbxl_database.csv holds an ECG without an ecg_id, or an ecg_id more than once" in error(data_dir=data)
    db_path.write_text(db_text)
    shutil.copy(data / "raw" / "ptb-xl" / "ptb-xl-1.0.3" / "ptbxl_database.csv", data / "raw" / "ptb-xl" / "ptbxl_database.csv")
    assert "more than one ptbxl_database.csv" in error(data_dir=data)
    # An output that is a folder.
    assert er.main(_args(world, tmp_path)) == 2 and "is a folder" in capsys.readouterr().err


# ---- the real files ----------------------------------------------------------------------------

# sha256 of the export_logits.npz the numbers below were worked out for (the export of 2026-12-24, 18:54 UTC).
# Another export gets the checks that hold for every export, not these numbers.
KNOWN_LOGITS = "865c09da96de9b80d2fb7f5faa737eaa2ee297eef24d07a557fcb885e6c4acb9"


def test_end_to_end_on_the_real_files(tmp_path):
    logits, model, report_path, data = ROOT / "runs" / "image_cpu_convnext_atto" / "export_logits.npz", ROOT / "web" / "model" / "model_meta.json", ROOT / "reports" / "export_report.json", ROOT / "data"
    needed = [logits, model, report_path, data / "raw" / "chongqing" / "csv" / "CSV" / "train.csv"] + [data / "processed" / d / "manifest.csv" for d in er.DATASETS]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.is_file()]
    if missing or not er.find_ptbxl_database(data).is_file():
        pytest.skip(
            "needs the logits of an export (runs/image_cpu_convnext_atto/export_logits.npz), web/model, reports/export_report.json, the processed manifests "
            f"and the raw Chongqing and PTB-XL tables under data; not on this disk: {', '.join(missing) or 'ptbxl_database.csv under data/raw/ptb-xl'}"
        )
    out = tmp_path / "extra_report.json"
    command = [sys.executable, str(ROOT / "scripts" / "extra_report.py"), "--out", str(out)]
    start = time.time()
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=tmp_path)  # the defaults do not depend on the working folder
    seconds = time.time() - start
    assert done.returncode == 0, done.stderr
    assert seconds < 60, f"the script took {seconds:.0f} s"
    text = out.read_text()
    report = json.loads(text)
    lines = done.stdout.strip().splitlines()
    assert len(lines) == 10 and lines[0].startswith("method check passed") and [line[:2] for line in lines[1:]] == ["a.", "b.", "c.", "d.", "e.", "f.", "g.", "h.", "i."]

    # The inputs are named by their path in the repository, with their sha256; no path of this machine, no time stamp.
    inputs = report["inputs"]
    assert inputs["logits"]["path"] == "runs/image_cpu_convnext_atto/export_logits.npz" and inputs["model_meta"]["path"] == "web/model/model_meta.json"
    assert inputs["export_report"]["path"] == "reports/export_report.json" and inputs["chongqing_table"]["path"] == "data/raw/chongqing/csv/CSV/train.csv"
    for entry in inputs.values():
        assert not entry["path"].startswith("/") and entry["sha256"] == hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest()
    assert str(ROOT) not in text and str(tmp_path) not in text and "\u2014" not in text and "\u2013" not in text
    # A second run writes the same bytes.
    again = tmp_path / "again.json"
    assert subprocess.run(command[:-1] + [str(again)], capture_output=True, text=True, timeout=300, cwd=ROOT).returncode == 0
    assert again.read_bytes() == out.read_bytes()

    # The method check: the OMI band counts of the metadata are reproduced.
    meta, exported = json.loads(model.read_text()), json.loads(report_path.read_text())
    stored = next(t for t in meta["tasks"] if t["key"] == "omi")["thresholds"]["test"]
    check = report["method_check"]
    assert check["passed"] is True and check["omi_test"]["recomputed"] == stored["bands"] == check["omi_test"]["stored_in_model_meta"]
    assert check["all_heads_with_bands"]["tables_equal"] == check["all_heads_with_bands"]["tables_compared"] >= 2

    # Numbers that the export report holds as well, computed there by the export's own code, must agree.
    stemi = report["omi_vs_stemi_diagnosis"]["test"]
    assert stemi["ecgs_with_omi_label"] == {"n": stored["n_pos"] + stored["n_neg"], "n_omi": stored["n_pos"]}
    assert stemi["omi_high_band"]["marks_omi"] == {"k": stored["bands"]["high"]["n_pos"], "n": stored["n_pos"], "share": round(stored["bands"]["high"]["n_pos"] / stored["n_pos"], 4)}
    assert stemi["omi_high_band"]["specificity"]["k"] == stored["n_neg"] - (stored["bands"]["high"]["n"] - stored["bands"]["high"]["n_pos"])
    assert stemi["omi_with_stemi_diagnosis"]["n"] + stemi["omi_with_nstemi_diagnosis"]["n"] + stemi["omi_with_neither_diagnosis"]["n"] == stored["n_pos"]
    for split in ("val", "test"):
        cohort, by_time = exported["omi_by_acute_mi"][split], report["acute_mi_by_time"][split]
        # ECGs up to 24 hours before angiography (raw table) are the ECGs with an OMI label (manifest).
        assert (by_time["within_24h"]["n"], by_time["within_24h"]["n_acute_mi"]) == (cohort["n"], cohort["n_acute_mi"])
        assert report["omi_negatives_without_acute_mi"][split] == {"n_negatives": cohort["n"] - cohort["n_omi"], "without_acute_mi": cohort["n"] - cohort["n_acute_mi"], "share": round((cohort["n"] - cohort["n_acute_mi"]) / (cohort["n"] - cohort["n_omi"]), 4)}
        calibration = exported["calibration_check"]["acute_mi"][f"{split}_clean"]
        assert (by_time["all"]["n"], by_time["all"]["n_acute_mi"]) == (calibration["n"], calibration["n_pos"]) and by_time["all"]["mean_predicted"] == pytest.approx(calibration["mean_predicted"], abs=1e-6)
        outside = exported["af_outside_definition"][split]
        for picture in ("clean", "photo"):
            rule = report["sinus_rule"][split][picture]
            assert rule["af_ecgs"]["n"] == outside["afib_flutter"]["af_risk_1y"][picture]["n"] and rule["paced_ecgs"]["n"] == outside["paced"]["af_risk_1y"][picture]["n"]
            for group in ("af_ecgs", "paced_ecgs"):
                assert rule[group]["n"] == rule[group]["rule_fires"] + rule[group]["missed"]
                assert rule[group]["missed_with_af_risk_1y_high"] <= rule[group]["missed"] <= rule[group][f"missed_by_{'afib_flutter' if group == 'af_ecgs' else 'paced'}_row_alone"]
    for key, split in (("omi", "val"), ("omi_test", "test")):
        probe, ours = exported["probes"]["probes"][key]["groups"]["ptbxl_presumptive_negative"], report["omi_on_ptbxl"][split]["no_infarction_or_ischemia_statement"]
        assert ours["n"] == probe["n"] and ours["bands"] == {band: round(probe["band_share"][band] * probe["n"]) for band in ("low", "intermediate", "high")}
    drop = report["auroc_drop"]
    assert drop["heads"] == [t["key"] for t in meta["tasks"] if t["trained"] and t["group"] in ("target", "finding")]
    for key in drop["heads"]:
        assert drop["clean_to_varied"]["per_head"][key] == pytest.approx(exported["test"]["test_clean"][key]["auroc"] - exported["test"]["test_varied"][key]["auroc"], abs=5.1e-5)

    # reports/extra_report.json, when it was written from these same input files, holds exactly these bytes.
    committed = ROOT / "reports" / "extra_report.json"
    if committed.is_file() and json.loads(committed.read_text()).get("inputs") == inputs:
        assert committed.read_bytes() == out.read_bytes()

    if inputs["logits"]["sha256"] != KNOWN_LOGITS:
        return  # another export: the numbers below do not belong to it
    # The numbers of the review of 2026-12-24, which were recomputed there a second time with separate code.
    rule = report["sinus_rule"]
    clean = rule["test"]["clean"]
    assert clean["af_ecgs"] == {"n": 361, "rule_fires": 312, "missed": 49, "missed_share": 0.1357, "missed_by_afib_flutter_row_alone": 52, "missed_with_af_risk_1y_high": 28, "missed_with_af_risk_5y_high": 30}
    assert (clean["paced_ecgs"]["n"], clean["paced_ecgs"]["missed"], clean["paced_ecgs"]["missed_by_paced_row_alone"]) == (28, 3, 6)
    assert clean["new_af_index_ecgs"]["af_risk_1y"] == {"n": 4783, "hidden_by_mistake": 83, "hidden_share": 0.0174}
    assert (rule["test"]["photo"]["af_ecgs"]["missed"], rule["test"]["photo"]["paced_ecgs"]["missed"], rule["test"]["photo"]["new_af_index_ecgs"]["af_risk_1y"]["hidden_by_mistake"]) == (47, 3, 152)
    one = rule["test"]["one_per_ecg"]
    assert (one["af_ecgs"]["missed"], one["paced_ecgs"]["missed"], one["new_af_index_ecgs"]["af_risk_1y"]["hidden_by_mistake"]) == (48, 3, 117)
    assert (rule["val"]["one_per_ecg"]["af_ecgs"]["n"], rule["val"]["one_per_ecg"]["af_ecgs"]["missed"], rule["val"]["one_per_ecg"]["paced_ecgs"]["n"], rule["val"]["one_per_ecg"]["paced_ecgs"]["missed"]) == (357, 31, 29, 2)
    assert stemi["ecgs_with_omi_label"] == {"n": 793, "n_omi": 87}
    assert stemi["stemi_diagnosis"] == {"marks_omi": {"k": 61, "n": 87, "share": 0.7011}, "specificity": {"k": 668, "n": 706, "share": 0.9462}}
    assert stemi["omi_high_band"] == {"marks_omi": {"k": 58, "n": 87, "share": 0.6667}, "specificity": {"k": 648, "n": 706, "share": 0.9178}}
    assert stemi["omi_with_nstemi_diagnosis"] == {"n": 26, "bands": _bands(2, 13, 11)} and stemi["stemi_diagnosis_without_omi"] == {"n": 38, "bands": _bands(6, 12, 20)}
    val = report["omi_vs_stemi_diagnosis"]["val"]
    assert val["stemi_diagnosis"]["marks_omi"]["k"] == 59 and val["stemi_diagnosis"]["specificity"]["share"] == 0.9272 and val["omi_high_band"]["marks_omi"]["k"] == 47 and val["omi_high_band"]["specificity"]["share"] == 0.9014
    assert val["omi_with_nstemi_diagnosis"] == {"n": 23, "bands": _bands(5, 10, 8)} and (val["stemi_diagnosis_without_omi"]["n"], val["stemi_diagnosis_without_omi"]["bands"]["high"]) == (48, 23)
    ptb = report["omi_on_ptbxl"]["test"]
    assert (ptb["ecgs"]["n"], ptb["in_high_band"]) == (2198, {"n": 72, "with_acute_stage_label": 7, "with_infarction_statement": 59})
    assert ptb["infarct_chronic_stage"] == {"n": 166, "bands": _bands(81, 66, 19), "high_share": 0.1145} and (ptb["infarct_stage_unknown"]["n"], ptb["infarct_stage_unknown"]["bands"]["high"]) == (204, 28)
    assert (ptb["no_infarction_or_ischemia_statement"]["n"], ptb["no_infarction_or_ischemia_statement"]["bands"]["high"]) == (1493, 3)
    assert report["omi_on_ptbxl"]["val"]["infarct_chronic_stage"] == {"n": 166, "bands": _bands(66, 79, 21), "high_share": 0.1265}
    by_time = report["acute_mi_by_time"]
    assert by_time["test"]["within_24h"] == {"n": 793, "n_acute_mi": 190, "share": 0.2396, "mean_predicted": 0.177852}
    assert by_time["test"]["beyond_24h"] == {"n": 1001, "n_acute_mi": 93, "share": 0.0929, "mean_predicted": 0.125574}
    assert (by_time["test"]["all"]["share"], by_time["val"]["all"]["share"], by_time["test"]["largest_interval_days"]) == (0.1577, 0.1521, 6.98)
    assert by_time["raw_file"] == {"n": 17960, "beyond_24h": 10075, "share": 0.561, "largest_interval_minutes": 10079}
    rare = report["rare_labels"]["test"]
    assert rare["acute_mi_pattern"]["with_label"] == {"n": 14, "median": 0.037369, "below_5_percent": 8, "below_10_percent": 9, "at_50_percent_or_more": 4, "maximum": 0.767809}
    assert rare["acute_mi_pattern"]["without_label"] == {"n": 1810, "median": 0.000244, "percentile_99": 0.074583} and rare["acute_mi_pattern"]["prevalence"] == {"k": 14, "n": 1824, "share": 0.0077, "one_in": 130}
    assert rare["low_voltage"]["with_label"] == {"n": 18, "median": 0.054759, "below_5_percent": 9, "below_10_percent": 16, "at_50_percent_or_more": 0, "maximum": 0.187553}
    assert rare["low_voltage"]["prevalence"] == {"k": 18, "n": 2198, "share": 0.0082, "one_in": 122} and rare["acute_mi_pattern_on_omi_ecgs"] == {"n": 87, "median": 0.049211, "below_5_percent": 44}
    assert (report["rare_labels"]["val"]["acute_mi_pattern"]["with_label"]["n"], report["rare_labels"]["val"]["acute_mi_pattern"]["with_label"]["below_5_percent"], report["rare_labels"]["val"]["low_voltage"]["with_label"]["n"]) == (11, 3, 19)
    assert report["omi_above_acute_mi"]["test"] == {"clean": {"k": 132, "n": 1794, "share": 0.0736}, "photo": {"k": 182, "n": 1794, "share": 0.1014}, "varied": {"k": 271, "n": 1794, "share": 0.1511}, "one_per_ecg": {"k": 163, "n": 1794, "share": 0.0909}}
    assert (drop["clean_to_photo"]["mean"], drop["clean_to_varied"]["mean"], drop["clean_to_varied"]["median"]) == (0.0095, 0.0237, 0.0263)
    assert drop["clean_to_varied"]["smallest"] == {"head": "lbbb", "name": "Left bundle branch block", "drop": -0.0007} and drop["clean_to_varied"]["largest"] == {"head": "omi", "name": "Occlusion MI (OMI)", "drop": 0.0426}
    negatives = report["omi_negatives_without_acute_mi"]
    assert negatives["test"] == {"n_negatives": 706, "without_acute_mi": 603, "share": 0.8541} and (negatives["val"]["share"], negatives["train"]["share"], negatives["all"]["share"]) == (0.8634, 0.9094, 0.9048)
    assert report["omi_paced"]["val_and_test"] == {"paced_ecgs_with_omi_label": {"n": 33, "n_omi": 6, "bands": _bands(17, 14, 2)}, "paced_omi_ecgs": {"n": 6, "bands": _bands(2, 3, 1)}}
    # The ten lines on stdout for this export, word for word. Each number was compared with the report by hand.
    assert lines == [
        "method check passed: OMI bands on test recomputed from the logits (low 3 of 489, intermediate 26 of 188, high 58 of 116 with the finding) equal model_meta.json; "
        "34 of 34 band tables of 17 heads agree.",
        "a. sinus_rule (test, clean pages): the rule misses 49 of 361 ECGs in AF (13.6%; of the missed, 28 show the 1 year row high and 30 the 5 year row high) "
        "and 3 of 28 paced ECGs (the paced row alone misses 6); it hides the rows by mistake on 83 of 4,783 index ECGs (1.7%).",
        "b. omi_vs_stemi_diagnosis (test, one picture per ECG): 793 ECGs, 87 with OMI; the STEMI diagnosis marks 61 of 87 at specificity 94.6%, "
        "the OMI high band 58 of 87 at 91.8%; OMI with an NSTEMI diagnosis 26 (11 high, 13 intermediate, 2 low); STEMI diagnosis without OMI 38 (20 high).",
        "c. omi_on_ptbxl (test, clean pages): 72 of 2,198 PTB-XL ECGs in the OMI high band (7 with the acute stage label, 59 with an infarction statement); "
        "chronic stage infarcts 166 (19 high, 66 intermediate, 81 low); stage unknown 204 (28 high); no infarction or ischemia statement 1,493 (3 high).",
        "d. acute_mi_by_time (test, clean pages): 793 ECGs within 24 hours (24.0% acute MI, mean predicted 17.8%), 1,001 beyond (9.3%, mean predicted 12.6%); "
        "all 15.8% (validation 15.2%); largest interval 6.98 days; 10,075 of 17,960 rows of the raw file beyond 24 hours (56.1%).",
        "e. rare_labels (test, clean pages): acute_mi_pattern 14 with the label (1 in 130), median 3.74%, 8 below 5%, 9 below 10%, 4 at 50% or more, maximum 76.8%, "
        "without the label median 0.024% and 99th percentile 7.5%; low_voltage 18 with the label (1 in 122), median 5.48%, 9 below 5%, 16 below 10%, 0 at 50% or more, "
        "maximum 18.8%, without the label median 0.274% and 99th percentile 9.5%; acute_mi_pattern on the 87 OMI ECGs median 4.92%.",
        "f. omi_above_acute_mi (test): clean 132 of 1,794 (7.4%), photo 10.1%, varied 15.1%, one picture per ECG 9.1%.",
        "g. auroc_drop (test, 15 heads, from the export report): clean to photo mean 0.0095, median 0.0072, smallest -0.0003 (lbbb), largest 0.0380 (low_voltage); "
        "clean to varied mean 0.0237, median 0.0263, smallest -0.0007 (lbbb), largest 0.0426 (omi).",
        "h. omi_negatives_without_acute_mi: test 603 of 706 (85.4%), validation 86.3%, training 90.9%, all 90.5%.",
        "i. omi_paced (validation and test, one picture per ECG): 33 ECGs within 24 hours flagged Paced, 6 of them with OMI (2 low, 3 intermediate, 1 high).",
    ]
