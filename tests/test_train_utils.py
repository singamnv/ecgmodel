"""Tests for the shared training utilities, the signal model, and the signal trainer."""
import json
import math
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from ecgai.core import N_SAMPLES, label_col
from ecgai.data.store import create_signal_array, write_manifest
from ecgai.models.signal_model import CLAMP_MV, ECGSignalModel, count_parameters
from ecgai import meta as ecgai_meta
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS, get_task, task_index
from ecgai.train import probes, train_signal
from ecgai.train.calibration import apply_platt, fit_platt
from ecgai.train.common import (
    INDEX_COLUMNS,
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
    save_teacher_logits,
    seed_everything,
    teacher_coverage,
    weight_decay_groups,
)
from ecgai.train.losses import kd_bce_with_logits, masked_bce_with_logits
from ecgai.train.metrics import (
    BANDS,
    MIN_BAND_PER_CLASS,
    THRESHOLD_MARGIN_STEPS,
    _band_codes,
    _gap_midpoint,
    _risk_band,
    _weighted_auroc,
    band_counts,
    band_shares,
    binary_metrics,
    bootstrap_auroc_ci,
    evaluate_tasks,
    operating_thresholds,
    summary_score,
    thresholds_on_split,
)

NAN = float("nan")


def softplus(x: float) -> float:
    return math.log1p(math.exp(x))


# ---- losses ----------------------------------------------------------------------------------


def test_masked_bce_matches_hand_computation():
    logits = torch.tensor([[0.0, 2.0, 5.0], [1.0, -1.0, 5.0], [-3.0, 0.5, 5.0], [4.0, 0.0, 5.0]])
    targets = torch.tensor([[1.0, NAN, NAN], [0.0, 1.0, NAN], [NAN, 0.0, NAN], [NAN, NAN, NAN]])
    # BCE with logits: softplus(-z) for a positive, softplus(z) for a negative.
    task0 = (softplus(-0.0) + softplus(1.0)) / 2
    task1 = (softplus(1.0) + softplus(0.5)) / 2
    # Task 2 has no label in the batch and must not count as a zero in the average.
    expected = (task0 + task1) / 2
    assert masked_bce_with_logits(logits, targets).item() == pytest.approx(expected, rel=1e-6)


def test_masked_bce_averages_per_task_not_per_entry():
    # Task 0 has 4 labels, task 1 has a single one: both must weigh the same.
    logits = torch.tensor([[2.0, -1.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
    targets = torch.tensor([[1.0, 1.0], [1.0, NAN], [1.0, NAN], [1.0, NAN]])
    expected = (softplus(-2.0) + softplus(1.0)) / 2
    assert masked_bce_with_logits(logits, targets).item() == pytest.approx(expected, rel=1e-6)


def test_masked_bce_gradients_ignore_unlabeled_entries():
    logits = torch.randn(5, 3, requires_grad=True)
    targets = torch.tensor([[1.0, NAN, NAN], [0.0, 1.0, NAN], [NAN, 0.0, NAN], [1.0, NAN, NAN], [NAN, NAN, NAN]])
    loss = masked_bce_with_logits(logits, targets)
    loss.backward()
    grad = logits.grad
    assert torch.isfinite(grad).all()
    assert (grad[torch.isnan(targets)] == 0).all()  # includes the whole unlabeled task 2
    assert (grad[~torch.isnan(targets)] != 0).all()


def test_masked_bce_nothing_labeled_is_zero_with_grad():
    logits = torch.randn(4, 3, requires_grad=True)
    loss = masked_bce_with_logits(logits, torch.full((4, 3), NAN))
    assert loss.item() == 0.0 and loss.requires_grad
    loss.backward()
    assert (logits.grad == 0).all()


def test_masked_bce_pos_weight_and_shape_check():
    logits = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    targets = torch.tensor([[1.0, 1.0], [0.0, NAN]])
    pos_weight = torch.tensor([3.0, 5.0])
    task0 = (3.0 * softplus(-1.0) + softplus(0.5)) / 2
    task1 = 5.0 * softplus(2.0)
    assert masked_bce_with_logits(logits, targets, pos_weight).item() == pytest.approx((task0 + task1) / 2, rel=1e-6)
    with pytest.raises(ValueError, match="shape"):
        masked_bce_with_logits(logits, targets[:, :1])


def test_kd_loss_matches_bce_on_teacher_probabilities():
    torch.manual_seed(0)
    student, teacher = torch.randn(6, 4), torch.randn(6, 4) * 3
    mask = torch.tensor([True, False, True, True])
    expected = F.binary_cross_entropy_with_logits(student[:, mask], torch.sigmoid(teacher[:, mask]))
    assert kd_bce_with_logits(student, teacher, mask).item() == pytest.approx(expected.item(), rel=1e-6)

    temperature = 2.5
    expected_t = F.binary_cross_entropy_with_logits(student[:, mask] / temperature, torch.sigmoid(teacher[:, mask] / temperature))
    assert kd_bce_with_logits(student, teacher, mask, temperature).item() == pytest.approx(expected_t.item(), rel=1e-6)


def test_kd_loss_is_minimal_at_the_teacher_and_skips_masked_tasks():
    torch.manual_seed(1)
    teacher = torch.randn(8, 3) * 2
    mask = torch.tensor([True, True, False])
    student = teacher.clone().requires_grad_(True)
    at_teacher = kd_bce_with_logits(student, teacher, mask)
    at_teacher.backward()
    assert student.grad.abs().max().item() < 1e-6  # stationary point: student equals teacher
    moved = kd_bce_with_logits(teacher + torch.randn(8, 3), teacher, mask)
    assert moved.item() > at_teacher.item()

    student = torch.randn(8, 3, requires_grad=True)
    teacher_param = teacher.clone().requires_grad_(True)
    kd_bce_with_logits(student, teacher_param, mask).backward()
    assert (student.grad[:, 2] == 0).all() and (student.grad[:, :2] != 0).all()
    assert teacher_param.grad is None  # nothing flows into the teacher


def test_kd_loss_skips_missing_teacher_entries_and_empty_selection():
    student = torch.tensor([[0.3, -0.2], [1.0, 2.0]], requires_grad=True)
    teacher = torch.tensor([[1.5, NAN], [NAN, NAN]])
    loss = kd_bce_with_logits(student, teacher, torch.tensor([True, True]))
    expected = F.binary_cross_entropy_with_logits(torch.tensor(0.3), torch.sigmoid(torch.tensor(1.5)))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    assert torch.isfinite(student.grad).all() and student.grad[1].abs().sum() == 0

    empty = kd_bce_with_logits(student, torch.zeros(2, 2), torch.tensor([False, False]))
    assert empty.item() == 0.0 and empty.requires_grad
    with pytest.raises(ValueError, match="task_mask"):
        kd_bce_with_logits(student, teacher, torch.tensor([True]))


def test_kd_loss_labeled_weight_down_weights_entries_with_a_hard_label():
    torch.manual_seed(2)
    student, teacher = torch.randn(5, 3), torch.randn(5, 3) * 2
    teacher[4, 0] = NAN  # no teacher prediction for this entry
    labels = torch.tensor([[1.0, NAN, 0.0], [NAN, NAN, 1.0], [0.0, 1.0, NAN], [NAN, 0.0, NAN], [1.0, NAN, NAN]])
    mask = torch.tensor([True, True, False])
    use = torch.isfinite(teacher) & mask
    per_entry = F.binary_cross_entropy_with_logits(student, torch.sigmoid(torch.nan_to_num(teacher)), reduction="none")
    has_label = ~torch.isnan(labels)

    # Default behaviour is unchanged, with or without the labels.
    plain = kd_bce_with_logits(student, teacher, mask)
    assert plain.item() == pytest.approx((per_entry[use].sum() / use.sum()).item(), rel=1e-6)
    assert kd_bce_with_logits(student, teacher, mask, labels=labels).item() == plain.item()
    assert kd_bce_with_logits(student, teacher, mask, 1.0, labels=labels, labeled_weight=1.0).item() == plain.item()

    # Labeled entries are multiplied by the weight; the divisor stays the number of selected entries.
    for weight in (0.0, 0.25):
        expected = (per_entry[use & ~has_label].sum() + weight * per_entry[use & has_label].sum()) / use.sum()
        got = kd_bce_with_logits(student, teacher, mask, labels=labels, labeled_weight=weight)
        assert got.item() == pytest.approx(expected.item(), rel=1e-6)

    # Weight 0: no gradient where a hard label exists, the same gradient as before elsewhere.
    s0 = student.clone().requires_grad_(True)
    kd_bce_with_logits(s0, teacher, mask, labels=labels, labeled_weight=0.0).backward()
    s1 = student.clone().requires_grad_(True)
    kd_bce_with_logits(s1, teacher, mask).backward()
    assert (s0.grad[use & has_label] == 0).all() and (s1.grad[use & has_label] != 0).all()
    assert torch.equal(s0.grad[use & ~has_label], s1.grad[use & ~has_label])
    assert (s0.grad[~use] == 0).all() and torch.isfinite(s0.grad).all()

    # Everything labeled and weight 0: nothing left to distill, zero that still has a gradient path.
    all_labeled = kd_bce_with_logits(s0, teacher, mask, labels=torch.zeros(5, 3), labeled_weight=0.0)
    assert all_labeled.item() == 0.0 and all_labeled.requires_grad

    with pytest.raises(ValueError, match="needs the hard labels"):
        kd_bce_with_logits(student, teacher, mask, labeled_weight=0.5)
    with pytest.raises(ValueError, match="negative"):
        kd_bce_with_logits(student, teacher, mask, labels=labels, labeled_weight=-1.0)
    with pytest.raises(ValueError, match="shape"):
        kd_bce_with_logits(student, teacher, mask, labels=labels[:, :2], labeled_weight=0.5)


# ---- metrics ---------------------------------------------------------------------------------


def test_binary_metrics_match_sklearn_and_drop_nan_labels():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200).astype(float)
    score = np.round(rng.normal(size=200) + y, 1)  # rounded, so there are ties
    y_with_nan = y.copy()
    y_with_nan[::7] = np.nan
    keep = ~np.isnan(y_with_nan)
    m = binary_metrics(y_with_nan, score)
    assert m["n"] == int(keep.sum()) and m["n_pos"] == int(y[keep].sum())
    assert m["auroc"] == pytest.approx(roc_auc_score(y[keep], score[keep]))
    assert m["auprc"] == pytest.approx(average_precision_score(y[keep], score[keep]))
    assert set(m) == {"auroc", "auprc", "n", "n_pos"}


def test_binary_metrics_toy_values_and_undefined_cases():
    # 2 positives, 2 negatives, one inverted pair out of four: AUROC 0.75.
    m = binary_metrics(np.array([0, 0, 1, 1.0]), np.array([0.1, 0.4, 0.35, 0.8]))
    assert m["auroc"] == pytest.approx(0.75) and m["auprc"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert binary_metrics(np.array([1.0, 1.0, NAN]), np.array([0.2, 0.3, 0.9])) == {"auroc": None, "auprc": None, "n": 2, "n_pos": 2}
    assert binary_metrics(np.array([NAN, NAN]), np.array([0.2, NAN])) == {"auroc": None, "auprc": None, "n": 0, "n_pos": 0}
    with pytest.raises(ValueError, match="finite"):
        binary_metrics(np.array([1.0, 0.0]), np.array([0.2, NAN]))
    with pytest.raises(ValueError, match="0, 1, or NaN"):
        binary_metrics(np.array([1.0, 0.5]), np.array([0.2, 0.1]))


def test_weighted_auroc_matches_sklearn_with_sample_weights():
    rng = np.random.default_rng(1)
    n = 300
    y = rng.integers(0, 2, size=n).astype(bool)
    score = np.round(rng.normal(size=n) + y, 1)
    order = np.argsort(score, kind="stable")
    y_sorted, s_sorted = y[order], score[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=6)
    fast = _weighted_auroc(y_sorted, starts, weights)
    for k in range(6):
        resampled = np.repeat(np.arange(n), weights[k])  # the bootstrap sample these counts stand for
        assert fast[k] == pytest.approx(roc_auc_score(y_sorted[resampled], s_sorted[resampled]), abs=1e-12)
    only_negatives = np.where(y_sorted, 0, 1)
    assert np.isnan(_weighted_auroc(y_sorted, starts, only_negatives))


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=400).astype(float)
    score = rng.normal(size=400) + 1.2 * y
    y[:25] = np.nan
    auroc = binary_metrics(y, score)["auroc"]
    lo, hi = bootstrap_auroc_ci(y, score, n_boot=200, seed=0)
    assert lo < auroc < hi and 0.02 < hi - lo < 0.15
    assert bootstrap_auroc_ci(y, score, n_boot=200, seed=0) == (lo, hi)
    assert bootstrap_auroc_ci(y, score, n_boot=200, seed=1) != (lo, hi)
    assert bootstrap_auroc_ci(np.ones(10), np.arange(10.0)) == (None, None)
    assert bootstrap_auroc_ci(np.full(10, NAN), np.arange(10.0)) == (None, None)


def test_bootstrap_ci_resamples_patients_when_groups_are_given():
    rng = np.random.default_rng(8)
    n_patients, per_patient = 150, 4
    y_p = rng.integers(0, 2, size=n_patients).astype(float)
    s_p = rng.normal(size=n_patients) + y_p
    # Every patient contributes 4 identical ECGs: 600 rows, but only 150 independent ones.
    y, score, groups = (np.repeat(v, per_patient) for v in (y_p, s_p, np.arange(n_patients)))

    def width(ci):
        return ci[1] - ci[0]

    by_row = bootstrap_auroc_ci(y, score, n_boot=400, seed=0)
    by_patient = bootstrap_auroc_ci(y, score, n_boot=400, seed=0, groups=groups)
    one_ecg_each = bootstrap_auroc_ci(y_p, s_p, n_boot=400, seed=0)
    # Resampling rows pretends there are 600 independent ECGs: the interval is about half as wide
    # (1 / sqrt(4)) as it should be. Resampling patients gives the width of 150 independent ECGs.
    assert width(by_patient) > 1.6 * width(by_row)
    assert width(by_patient) == pytest.approx(width(one_ecg_each), rel=0.2)
    assert by_patient[0] < binary_metrics(y, score)["auroc"] < by_patient[1]

    # Any kind of id works, the result is reproducible, and ids of unlabeled rows are never read.
    names = np.array([f"p{g}" for g in groups], dtype=object)
    assert bootstrap_auroc_ci(y, score, n_boot=400, seed=0, groups=names) == by_patient
    assert bootstrap_auroc_ci(y, score, n_boot=400, seed=1, groups=names) != by_patient
    y_nan, names_nan = y.copy(), names.copy()
    y_nan[:8], names_nan[:8] = NAN, None
    lo, hi = bootstrap_auroc_ci(y_nan, score, n_boot=50, groups=names_nan)
    assert lo < hi
    # One ECG per patient: patient and row resampling are the same thing.
    assert width(bootstrap_auroc_ci(y_p, s_p, n_boot=400, seed=0, groups=np.arange(n_patients))) == pytest.approx(width(one_ecg_each), rel=0.2)
    # Without groups nothing changed (same random draws as before the argument existed).
    assert bootstrap_auroc_ci(y, score, n_boot=400, seed=0, groups=None) == by_row

    with pytest.raises(ValueError, match="groups"):
        bootstrap_auroc_ci(y, score, groups=groups[:-1])
    broken = names.copy()
    broken[5] = None
    with pytest.raises(ValueError, match="missing"):
        bootstrap_auroc_ci(y, score, groups=broken)


def test_bootstrap_ci_with_groups_gives_no_interval_when_none_is_honest():
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(30), np.zeros(90)]
    score = rng.normal(size=120) + y
    assert binary_metrics(y, score)["auroc"] is not None
    # One patient: every resample is the same data. A zero-width interval would claim certainty.
    assert bootstrap_auroc_ci(y, score, n_boot=200, groups=np.zeros(120)) == (None, None)
    assert bootstrap_auroc_ci(y, score, n_boot=200, groups=np.array(["p"] * 120, dtype=object)) == (None, None)
    # Two patients, one holds every positive: half of the resamples miss a class (2 draws, each
    # patient is left out with probability 1/4), so fewer than 80% are usable.
    two = np.r_[np.zeros(30), np.ones(90)]
    assert bootstrap_auroc_ci(y, score, n_boot=400, groups=two) == (None, None)
    # All positives in 2 of 12 patients: a resample misses both with probability (10/12)^12 = 0.11,
    # and it never misses the negatives. 89% are usable: an interval is reported.
    few = np.r_[np.repeat([0, 1], 15), np.repeat(np.arange(2, 12), 9)]
    lo, hi = bootstrap_auroc_ci(y, score, n_boot=400, groups=few)
    assert lo is not None and lo < hi
    # All positives in 1 of 12 patients: missed with probability (11/12)^12 = 0.35. Too few usable.
    one = np.r_[np.zeros(30), np.repeat(np.arange(1, 11), 9)]
    assert bootstrap_auroc_ci(y, score, n_boot=400, groups=one) == (None, None)
    # Without groups the old behaviour stays: rows are resampled and an interval comes out.
    assert bootstrap_auroc_ci(y, score, n_boot=200)[0] is not None
    # evaluate_tasks passes the missing interval through as None, with the AUROC itself intact.
    out = evaluate_tasks(y[:, None], score[:, None], ["lvh"], with_ci=True, n_boot=200, groups=np.zeros(120))["lvh"]
    assert out["auroc"] is not None and out["auroc_lo"] is None and out["auroc_hi"] is None


def test_evaluate_tasks_handles_unlabeled_tasks_and_ci():
    rng = np.random.default_rng(3)
    keys = ("lvh", "omi", "aux_male")
    labels = rng.integers(0, 2, size=(120, 3)).astype(np.float32)
    labels[:, 1] = np.nan
    labels[:30, 0] = np.nan
    scores = rng.normal(size=(120, 3)).astype(np.float32) + labels.copy()
    scores[:, 1] = np.nan  # scores of unlabeled rows are never inspected
    scores[:30, 0] = np.nan
    out = evaluate_tasks(labels, scores, keys)
    assert list(out) == list(keys)
    assert out["omi"] == {"auroc": None, "auprc": None, "n": 0, "n_pos": 0}
    assert out["lvh"]["n"] == 90 and out["lvh"]["auroc"] == pytest.approx(roc_auc_score(labels[30:, 0], scores[30:, 0]))
    assert "auroc_lo" not in out["lvh"]

    with_ci = evaluate_tasks(labels, scores, keys, with_ci=True, n_boot=50)
    assert with_ci["lvh"]["auroc_lo"] < with_ci["lvh"]["auroc"] < with_ci["lvh"]["auroc_hi"]
    assert with_ci["omi"]["auroc_lo"] is None and with_ci["omi"]["auroc_hi"] is None
    json.dumps(with_ci, allow_nan=False)
    with pytest.raises(ValueError):
        evaluate_tasks(labels, scores[:, :2], keys)

    # A head without any prediction (stored as NaN) is reported as not evaluated ...
    no_head = scores.copy()
    no_head[:, 2] = np.nan
    out = evaluate_tasks(labels, no_head, keys, with_ci=True, n_boot=20)
    assert out["aux_male"] == {"auroc": None, "auprc": None, "n": 120, "n_pos": int(labels[:, 2].sum()), "auroc_lo": None, "auroc_hi": None}
    # ... but predictions missing for only some labeled rows are an error.
    partly = scores.copy()
    partly[100, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_tasks(labels, partly, keys)


def test_evaluate_tasks_passes_patient_groups_to_the_bootstrap():
    rng = np.random.default_rng(9)
    keys = ("lvh", "omi")
    labels = np.repeat(rng.integers(0, 2, size=(80, 2)).astype(np.float32), 3, axis=0)  # 3 ECGs per patient
    scores = np.repeat(rng.normal(size=(80, 2)).astype(np.float32), 3, axis=0) + labels
    labels[:30, 1] = np.nan
    patients = np.repeat([f"p{i}" for i in range(80)], 3)
    plain = evaluate_tasks(labels, scores, keys, with_ci=True, n_boot=100, seed=3)
    grouped = evaluate_tasks(labels, scores, keys, with_ci=True, n_boot=100, seed=3, groups=patients)
    for t, key in enumerate(keys):
        labeled = ~np.isnan(labels[:, t])
        expected = bootstrap_auroc_ci(labels[labeled, t], scores[labeled, t], n_boot=100, seed=3, groups=patients[labeled])
        assert (grouped[key]["auroc_lo"], grouped[key]["auroc_hi"]) == expected
        # Point estimates do not depend on the grouping; the interval gets wider.
        assert {k: grouped[key][k] for k in ("auroc", "auprc", "n", "n_pos")} == {k: plain[key][k] for k in ("auroc", "auprc", "n", "n_pos")}
        assert grouped[key]["auroc_hi"] - grouped[key]["auroc_lo"] > plain[key]["auroc_hi"] - plain[key]["auroc_lo"]
    assert evaluate_tasks(labels, scores, keys, groups=patients) == evaluate_tasks(labels, scores, keys)  # no interval asked: no effect
    with pytest.raises(ValueError, match="groups"):
        evaluate_tasks(labels, scores, keys, with_ci=True, groups=patients[:-1])


def _toy_scores():
    pos = [0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.1]
    neg = [0.02, 0.05, 0.1, 0.2, 0.25, 0.3, 0.32, 0.42, 0.62, 0.85]
    return np.array([1.0] * 10 + [0.0] * 10 + [NAN]), np.array(pos + neg + [0.99])


def test_operating_thresholds_toy_case():
    y, prob = _toy_scores()
    # 10 positives and 10 negatives are too few for risk bands (the contract asks for 20 of each).
    assert MIN_BAND_PER_CLASS == 20 and operating_thresholds(y, prob) is None
    out = operating_thresholds(y, prob, min_per_class=10)
    assert list(out) == ["sens90", "spec90", "n_pos", "n_neg", "bands", "test"]
    # 9 of 10 positives must be caught: the 9th largest positive score is 0.35, and the threshold
    # is the midpoint between 0.35 and the next lower observed value, 0.32.
    assert out["sens90"] == {"threshold": pytest.approx(0.335), "sensitivity": 0.9, "specificity": 0.7}
    # 9 of 10 negatives must lie below: the 9th smallest negative score is 0.62, the next observed
    # value above it is 0.7, the threshold is their midpoint.
    assert out["spec90"] == {"threshold": pytest.approx(0.66), "sensitivity": 0.3, "specificity": 0.9}
    assert (out["n_pos"], out["n_neg"], out["test"]) == (10, 10, None)
    # high: 0.9, 0.8, 0.7 (positive) and 0.85 (negative). low: 0.1 (positive) and 7 negatives.
    assert out["bands"] == {"low": {"n": 8, "n_pos": 1}, "intermediate": {"n": 8, "n_pos": 6}, "high": {"n": 4, "n_pos": 3}}
    json.dumps(out, allow_nan=False)
    assert operating_thresholds(np.array([1.0, 1.0, NAN]), np.array([0.2, 0.4, 0.1])) is None
    assert operating_thresholds(np.array([1.0, 1.0, NAN]), np.array([0.2, 0.4, 0.1]), min_per_class=0) is None  # one class only


def test_operating_thresholds_need_twenty_of_each_class():
    rng = np.random.default_rng(10)
    for n_pos, n_neg, expected in ((19, 200, False), (200, 19, False), (20, 20, True), (20, 19, False), (25, 300, True)):
        y = np.r_[np.ones(n_pos), np.zeros(n_neg), np.full(50, NAN)]
        prob = rng.random(y.size)
        out = operating_thresholds(y, prob)
        assert (out is not None) == expected
        if expected:
            assert (out["n_pos"], out["n_neg"]) == (n_pos, n_neg)


def test_operating_thresholds_are_extremal_midpoints_on_random_data():
    rng = np.random.default_rng(4)
    for trial in range(20):
        n = int(rng.integers(60, 300))
        y = (rng.random(n) < 0.4).astype(float)
        y[:40] = [0.0, 1.0] * 20  # at least 20 of each class
        prob = np.round(1 / (1 + np.exp(-(rng.normal(size=n) + 1.5 * y))), 2 if trial % 2 else 6)
        out = operating_thresholds(y, prob)
        observed = np.unique(prob)

        def sens(t):
            return float(np.mean(prob[y == 1] >= t))

        def spec(t):
            return float(np.mean(prob[y == 0] < t))

        for point in ("sens90", "spec90"):
            t = out[point]["threshold"]
            assert t not in observed
            below, above = observed[observed < t], observed[observed > t]
            # The midpoint of two neighbouring observed values (0 and 1 stand in beyond the ends).
            assert t == pytest.approx(((below.max() if below.size else 0.0) + (above.min() if above.size else 1.0)) / 2, abs=1e-15)
            assert out[point]["sensitivity"] == sens(t) and out[point]["specificity"] == spec(t)
        # sens90 is the highest cut with at least 90% sensitivity: one observed value further up is too far.
        t = out["sens90"]["threshold"]
        higher = observed[observed > t]
        assert sens(t) >= 0.9 - 1e-12 and (sens(higher[1]) if higher.size > 1 else 0.0) < 0.9 - 1e-12
        # spec90 is the lowest cut with at least 90% specificity: one observed value further down is too far.
        t = out["spec90"]["threshold"]
        assert spec(t) >= 0.9 - 1e-12 and spec(observed[observed < t][-1]) < 0.9 - 1e-12
        assert sum(b["n"] for b in out["bands"].values()) == n and sum(b["n_pos"] for b in out["bands"].values()) == int(y.sum())


def test_operating_thresholds_with_ties_at_the_top():
    # Half of the negatives share the maximum score: no threshold between observed values reaches 90% specificity.
    y = np.array([0.0] * 40 + [1.0] * 20)
    prob = np.array([1.0] * 20 + [0.1] * 20 + [1.0] * 20)
    out = operating_thresholds(y, prob)
    assert out["spec90"]["threshold"] > 1.0 and math.isfinite(out["spec90"]["threshold"])
    assert out["spec90"]["specificity"] == 1.0 and out["spec90"]["sensitivity"] == 0.0
    assert out["sens90"] == {"threshold": pytest.approx(0.55), "sensitivity": 1.0, "specificity": 0.5}
    # Nothing can reach the high band; the 20 low negatives are "low", everything else in between.
    assert out["bands"] == {"low": {"n": 20, "n_pos": 0}, "intermediate": {"n": 40, "n_pos": 20}, "high": {"n": 0, "n_pos": 0}}

    # A constant probability: sens90 calls everything positive, spec90 nothing.
    flat = operating_thresholds(y, np.full(60, 0.25))
    assert flat["sens90"] == {"threshold": pytest.approx(0.125), "sensitivity": 1.0, "specificity": 0.0}
    assert flat["spec90"] == {"threshold": pytest.approx(0.625), "sensitivity": 0.0, "specificity": 1.0}
    assert flat["bands"]["intermediate"] == {"n": 60, "n_pos": 20}


def test_thresholds_keep_their_distance_from_observed_values():
    # Two observed values one unit in the last place apart: no threshold may be put between them.
    base = 0.3
    close = float(np.nextafter(base, 1.0))
    y = np.array([1.0] * 20 + [0.0] * 20)
    prob = np.array([close] * 18 + [0.05] * 2 + [base] * 2 + [0.1] * 16 + [0.9] * 2)
    out = operating_thresholds(y, prob)
    # sens90 would go between base and close; it moves down to the gap between 0.1 and base.
    assert out["sens90"] == {"threshold": pytest.approx(0.2), "sensitivity": 0.9, "specificity": 0.8}
    # spec90 would go between base and close as well; it moves up to the gap between close and 0.9.
    assert out["spec90"] == {"threshold": pytest.approx(0.6), "sensitivity": 0.0, "specificity": 0.9}

    # The point of the midpoints: bands must not change when the sigmoid is computed by another
    # implementation and comes out one unit in the last place higher or lower. With thresholds
    # equal to an observed probability (the old rule) the ECG that defines a threshold flips.
    rng = np.random.default_rng(11)
    y = (rng.random(3000) < 0.2).astype(float)
    logit = rng.normal(size=3000) * 2 + 2.0 * y
    calibration = fit_platt(y, logit)
    p = apply_platt(logit, calibration)
    thresholds = operating_thresholds(y, p)
    for point in ("sens90", "spec90"):
        assert np.abs(p - thresholds[point]["threshold"]).min() > 1e-12
    for other in (np.nextafter(p, 0.0), np.nextafter(p, 1.0)):
        assert (_band_codes(other, thresholds) == _band_codes(p, thresholds)).all()
    # The serving formula of ecgai.meta (not scipy's expit) gives the same bands for every row.
    z = calibration["a"] * logit + calibration["b"]
    served = np.array([1.0 / (1.0 + math.exp(-v)) if v >= 0 else math.exp(v) / (1.0 + math.exp(v)) for v in z])
    assert (_band_codes(served, thresholds) == _band_codes(p, thresholds)).all()


def test_threshold_margin_is_64_float_steps():
    base = 0.3
    step = float(np.spacing(base))
    assert THRESHOLD_MARGIN_STEPS == 64.0
    # A gap of 100 float steps leaves only 50 steps on each side of its midpoint: not used.
    assert _gap_midpoint(base, base + 100 * step) is None
    # A gap of 200 steps leaves 100 on each side: used, and the midpoint keeps its distance.
    mid = _gap_midpoint(base, base + 200 * step)
    assert mid is not None and mid - base > 64 * step and (base + 200 * step) - mid > 64 * step
    assert _gap_midpoint(0.1, 0.3) == pytest.approx(0.2)

    # In operating_thresholds: two observed values 10 steps apart. The earlier margin of 4 steps
    # would have put a threshold between them (5 steps from each); 64 steps moves it to the next gap.
    close = base + 10 * step
    y = np.array([1.0] * 20 + [0.0] * 20)
    prob = np.array([close] * 18 + [0.05] * 2 + [base] * 2 + [0.1] * 16 + [0.9] * 2)
    out = operating_thresholds(y, prob)
    assert out["sens90"] == {"threshold": pytest.approx(0.2), "sensitivity": 0.9, "specificity": 0.8}
    assert out["spec90"] == {"threshold": pytest.approx(0.6), "sensitivity": 0.0, "specificity": 0.9}
    # Float32 logits pushed through two sigmoid implementations differ by a few steps at most;
    # a threshold 64 steps away from every observed value cannot be crossed by that.
    for point in ("sens90", "spec90"):
        assert np.abs(prob - out[point]["threshold"]).min() > 64 * step


NORMAL_ORDER = {"sens90": {"threshold": 0.1}, "spec90": {"threshold": 0.4}}
INVERTED_ORDER = {"sens90": {"threshold": 0.4}, "spec90": {"threshold": 0.1}}  # a strong head


def test_band_rule_uses_the_smaller_and_the_larger_threshold():
    # Shared contract: lo = min, hi = max of the two thresholds; high when p >= hi, low when p < lo.
    for thresholds in (NORMAL_ORDER, INVERTED_ORDER):
        assert [_risk_band(v, thresholds) for v in (0.05, 0.1, 0.2, 0.4, 0.9)] == ["low", "intermediate", "intermediate", "high", "high"]
        assert _risk_band(NAN, thresholds) is None and _risk_band(float("inf"), thresholds) is None
        codes = _band_codes(np.array([0.05, 0.1, 0.2, 0.4, 0.9, NAN]), thresholds)
        assert [BANDS[c] if c >= 0 else None for c in codes] == ["low", "intermediate", "intermediate", "high", "high", None]
    assert _risk_band(0.5, None) is None and _risk_band(0.5, {}) is None and _risk_band(0.5, {"sens90": {"threshold": 0.1}}) is None

    y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, NAN])
    prob = np.array([0.05, 0.2, 0.3, 0.5, 0.6, 0.02, 0.99])
    for thresholds in (NORMAL_ORDER, INVERTED_ORDER):
        assert band_counts(y, prob, thresholds) == {"low": {"n": 2, "n_pos": 1}, "intermediate": {"n": 2, "n_pos": 1}, "high": {"n": 2, "n_pos": 1}}
        assert band_shares(prob, thresholds) == {"low": pytest.approx(2 / 7), "intermediate": pytest.approx(2 / 7), "high": pytest.approx(3 / 7)}
    assert band_shares(prob, None) is None and band_shares(np.array([]), NORMAL_ORDER) is None
    with pytest.raises(ValueError, match="finite"):
        band_shares(np.array([0.2, NAN]), NORMAL_ORDER)


def test_private_band_rule_agrees_with_meta_risk_band():
    if ecgai_meta.risk_band(0.2, INVERTED_ORDER) == "high":
        pytest.skip(
            "ecgai.meta.risk_band still has the old rule (high when p >= spec90.threshold). This check starts to run "
            "once meta.risk_band uses the smaller and the larger of the two thresholds, as the shared contract says."
        )
    grid = [0.0, 0.05, 0.1, 0.1 + 1e-12, 0.2, 0.4 - 1e-12, 0.4, 0.9, 1.0, NAN, float("inf"), float("-inf")]
    for thresholds in (NORMAL_ORDER, INVERTED_ORDER, None):
        for v in grid:
            assert ecgai_meta.risk_band(v, thresholds) == _risk_band(v, thresholds), (v, thresholds)
    # The band counts stored with real thresholds are the counts meta.risk_band gives row by row.
    rng = np.random.default_rng(12)
    y = (rng.random(400) < 0.3).astype(float)
    prob = 1 / (1 + np.exp(-(rng.normal(size=400) + 3.0 * y - 1.0)))
    thresholds = operating_thresholds(y, prob)
    by_meta = [ecgai_meta.risk_band(float(v), thresholds) for v in prob]
    for band in BANDS:
        rows = np.array([b == band for b in by_meta])
        assert thresholds["bands"][band] == {"n": int(rows.sum()), "n_pos": int(y[rows].sum())}


def test_thresholds_object_passes_the_meta_contract_check():
    if not hasattr(ecgai_meta, "check_thresholds"):
        pytest.skip("ecgai.meta has no check_thresholds yet (the schema version 2 change has not landed)")
    rng = np.random.default_rng(13)
    y = (rng.random(600) < 0.2).astype(float)
    prob = 1 / (1 + np.exp(-(rng.normal(size=600) + 2.0 * y - 1.5)))
    thresholds = operating_thresholds(y[:400], prob[:400])
    ecgai_meta.check_thresholds(json_safe(thresholds))  # "test" still None
    thresholds["test"] = thresholds_on_split(y[400:], prob[400:], thresholds)
    assert thresholds["test"] is not None
    ecgai_meta.check_thresholds(json.loads(json.dumps(json_safe(thresholds), allow_nan=False)))
    ecgai_meta.check_thresholds(operating_thresholds(y[:30], prob[:30]))  # too few positives: None is valid too


def test_thresholds_on_split_reports_out_of_sample_rates():
    y, prob = _toy_scores()
    thresholds = operating_thresholds(y, prob, min_per_class=10)  # cuts at 0.335 and 0.66
    y_test = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, NAN])
    p_test = np.array([0.9, 0.5, 0.34, 0.2, 0.7, 0.4, 0.3, 0.1, 0.05, 0.99])
    out = thresholds_on_split(y_test, p_test, thresholds)
    assert out == {
        "sens90": {"sensitivity": 0.75, "specificity": 0.6},
        "spec90": {"sensitivity": 0.25, "specificity": 0.8},
        "n_pos": 4,
        "n_neg": 5,
        "bands": {"low": {"n": 4, "n_pos": 1}, "intermediate": {"n": 3, "n_pos": 2}, "high": {"n": 2, "n_pos": 1}},
    }
    assert "threshold" not in out["sens90"] and thresholds["test"] is None  # the caller stores it
    # Applied to the rows the thresholds came from, it repeats the stored in-sample numbers.
    same = thresholds_on_split(y, prob, thresholds)
    assert same["bands"] == thresholds["bands"] and same["sens90"]["sensitivity"] == thresholds["sens90"]["sensitivity"]
    # Undefined cases give None: no thresholds, or a split without both classes.
    assert thresholds_on_split(y_test, p_test, None) is None
    assert thresholds_on_split(np.array([1.0, 1.0]), np.array([0.2, 0.9]), thresholds) is None
    assert thresholds_on_split(np.array([NAN]), np.array([0.2]), thresholds) is None


def test_summary_score_uses_trainable_non_aux_tasks():
    keys = ("lvh", "omi", "aux_male", "rbbb", "amyloid")
    metrics = {"lvh": {"auroc": 0.8}, "omi": {"auroc": 0.6}, "aux_male": {"auroc": 0.99}, "rbbb": {"auroc": None}, "amyloid": {"auroc": 0.1}}
    # aux_male is auxiliary, rbbb has no defined AUROC, amyloid is not trainable.
    assert summary_score(metrics, keys, [True, True, True, True, False]) == pytest.approx(0.7)
    assert summary_score(metrics, keys, [False, False, True, True, False]) == 0.0
    with pytest.raises(ValueError):
        summary_score(metrics, keys, [True])


def test_summary_score_weighs_targets_and_findings_equally():
    # One clinical target next to four findings: a plain mean would give the target a fifth of the vote.
    keys = ("omi", "lvh", "lbbb", "rbbb", "paced", "aux_male", INPUT_CHECK_TASK)
    assert [get_task(k).group for k in keys] == ["target", "finding", "finding", "finding", "finding", "aux", "aux"]
    metrics = {"omi": {"auroc": 0.6}, "lvh": {"auroc": 0.9}, "lbbb": {"auroc": 0.9}, "rbbb": {"auroc": 1.0}, "paced": {"auroc": 0.8}, "aux_male": {"auroc": 0.5}}
    everything = [True] * 6 + [False]
    assert summary_score(metrics, keys, everything) == pytest.approx((0.6 + 0.9) / 2)  # not the plain mean 0.84
    # A better target outweighs slightly worse findings.
    better_target = {**metrics, "omi": {"auroc": 0.7}, "lvh": {"auroc": 0.85}, "lbbb": {"auroc": 0.85}}
    assert summary_score(better_target, keys, everything) > summary_score(metrics, keys, everything)
    # Only one group trained: the score is that group's mean.
    assert summary_score(metrics, keys, [True, False, False, False, False, True, False]) == pytest.approx(0.6)
    assert summary_score(metrics, keys, [False, True, True, True, True, True, False]) == pytest.approx(0.9)
    # A trainable target without a defined AUROC does not count as a group.
    assert summary_score({**metrics, "omi": {"auroc": None}}, keys, everything) == pytest.approx(0.9)
    # The input check head has no entry and no labels anywhere: marking it trainable changes nothing.
    assert summary_score(metrics, keys, [True] * 7) == pytest.approx(0.75)


# ---- calibration -----------------------------------------------------------------------------


def test_platt_recovers_known_parameters():
    rng = np.random.default_rng(5)
    true_a, true_b = 0.6, -1.5
    logit = rng.normal(0.0, 2.5, size=60_000)
    y = (rng.random(logit.size) < 1 / (1 + np.exp(-(true_a * logit + true_b)))).astype(float)
    # Unlabeled entries (with unusable logits) must be ignored.
    y_all = np.concatenate([y, np.full(100, NAN)])
    logit_all = np.concatenate([logit, np.full(100, NAN)])
    fit = fit_platt(y_all, logit_all)
    assert fit["a"] == pytest.approx(true_a, abs=0.03) and fit["b"] == pytest.approx(true_b, abs=0.05)
    p = apply_platt(logit, fit)
    assert p.mean() == pytest.approx(y.mean(), abs=0.002)  # calibrated in the large

    # The fit must not depend on the scale or offset of the raw logit.
    shifted = fit_platt(y, 10.0 * logit + 40.0)
    assert np.allclose(apply_platt(10.0 * logit + 40.0, shifted), p, atol=1e-4)


def test_platt_fallback_with_few_positives_corrects_the_prior_only():
    rng = np.random.default_rng(6)
    logit = rng.normal(size=500)
    y = np.zeros(500)
    y[:9] = 1.0  # 9 positives: below the minimum of 10
    fit = fit_platt(y, logit)
    assert fit["a"] == 1.0
    assert apply_platt(logit, fit).mean() == pytest.approx((9 + 1) / (500 + 2), abs=1e-6)

    few_negatives = fit_platt(1.0 - y, logit)
    assert few_negatives["a"] == 1.0 and few_negatives["b"] > 0
    assert fit_platt(np.zeros(50), logit[:50])["a"] == 1.0  # no positives at all, still finite
    assert math.isfinite(fit_platt(np.zeros(50), logit[:50])["b"])
    assert fit_platt(np.full(5, NAN), np.zeros(5)) == {"a": 1.0, "b": 0.0}
    assert fit_platt(np.array([]), np.array([])) == {"a": 1.0, "b": 0.0}


def test_platt_slope_stays_positive_and_finite():
    rng = np.random.default_rng(7)
    y = (rng.random(2000) < 0.3).astype(float)
    anti = fit_platt(y, -(rng.normal(size=2000) + 2.0 * y))  # the logit ranks the wrong way round
    assert 0 < anti["a"] < 1e-3
    assert apply_platt(np.array([-5.0, 5.0]), anti) == pytest.approx([0.3, 0.3], abs=0.03)

    separated = fit_platt(np.array([0.0] * 50 + [1.0] * 50), np.r_[np.linspace(-3, -1, 50), np.linspace(1, 3, 50)])
    assert 0 < separated["a"] < 100 and math.isfinite(separated["b"])
    with pytest.raises(ValueError, match="finite"):
        fit_platt(np.array([0.0, 1.0]), np.array([0.5, np.inf]))


# ---- combined data ---------------------------------------------------------------------------


def _write_store(root, name, splits, labels):
    """Store whose ECG i is the constant signal (i + 1) * 10 uV (+ 1 uV per lead), for identification."""
    n = len(splits)
    arr = create_signal_array(root, n)
    arr[:] = ((np.arange(n)[:, None, None] + 1) * 10 + np.arange(12)[None, :, None]).astype(np.int16)
    arr.flush()
    del arr
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{name}:{i}" for i in range(n)],
            "dataset": name,
            "patient_uid": [f"{name}:p{i}" for i in range(n)],
            "split": splits,
            # Stored in reverse order so that sig_index differs from the manifest row.
            "sig_index": np.arange(n)[::-1],
            "age": np.linspace(30, 80, n),
            "sex": ["M", "F"] * (n // 2) + [""] * (n % 2),
        }
    )
    for task, values in labels.items():
        manifest[label_col(task)] = values
    write_manifest(root, manifest)
    return manifest


@pytest.fixture()
def two_stores(tmp_path):
    alt = lambda n: np.arange(n) % 2 * 1.0  # noqa: E731
    splits_a = ["train"] * 30 + ["val"] * 12 + ["test"] * 6
    afib = np.zeros(48)
    afib[[0, 1, 30, 31, 32, 33, 34]] = 1.0  # only 2 positives in train
    mi = alt(48)
    mi[:10] = np.nan
    _write_store(tmp_path / "a", "sa", splits_a, {"lvh": alt(48), "afib_flutter": afib, "mi_any": mi})
    splits_b = ["train"] * 18 + ["val"] * 6 + ["test"] * 6
    # Store b has no afib_flutter or mi_any column, and brings omi, which store a lacks.
    _write_store(tmp_path / "b", "sb", splits_b, {"lvh": alt(30), "omi": alt(30)})
    return tmp_path / "a", tmp_path / "b"


def test_load_data_combines_stores(two_stores):
    data = load_data(two_stores)
    assert isinstance(data, CombinedData) and len(data) == 78 and len(data.stores) == 2
    assert tuple(data.index.columns) == INDEX_COLUMNS
    assert data.index.index.tolist() == list(range(78))
    assert data.index["store_id"].tolist() == [0] * 48 + [1] * 30
    assert data.index["dataset"].iloc[[0, 77]].tolist() == ["sa", "sb"]
    assert data.task_keys == TASK_KEYS
    assert data.labels.shape == (78, len(TASK_KEYS)) and data.labels.dtype == np.float32

    lvh, afib, mi, omi = (data.labels[:, task_index(k)] for k in ("lvh", "afib_flutter", "mi_any", "omi"))
    assert not np.isnan(lvh).any() and lvh[:4].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert np.isnan(afib[48:]).all() and not np.isnan(afib[:48]).any()  # column missing in store b
    assert np.isnan(mi[:10]).all() and np.isnan(mi[48:]).all() and mi[10:14].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert np.isnan(omi[:48]).all() and omi[48:52].tolist() == [0.0, 1.0, 0.0, 1.0]
    untouched = [t for t, k in enumerate(TASK_KEYS) if k not in ("lvh", "afib_flutter", "mi_any", "omi")]
    assert np.isnan(data.labels[:, untouched]).all()


def test_combined_data_signals_and_splits(two_stores):
    data = load_data(two_stores)
    # Row 3 of store a has sig_index 44, whose signal is (44 + 1) * 10 uV on lead I.
    x = data.signal_mv(3)
    assert x.shape == (12, N_SAMPLES) and x.dtype == np.float32
    assert x[0, 0] == pytest.approx(0.450) and x[5, 100] == pytest.approx(0.455)
    # Row 50 is row 2 of store b: sig_index 27.
    assert data.signal_mv(50)[0, 0] == pytest.approx(0.280)

    assert data.split_indices("train").tolist() == list(range(30)) + list(range(48, 66))
    assert data.split_indices("val").tolist() == list(range(30, 42)) + list(range(66, 72))
    assert len(data.split_indices("test")) == 12
    with pytest.raises(ValueError, match="unknown split"):
        data.split_indices("dev")


def test_trainable_mask_and_counts(two_stores):
    data = load_data(two_stores)
    counts = data.label_counts()
    assert counts.loc["lvh", ["train_pos", "train_neg", "val_pos", "val_neg"]].tolist() == [24, 24, 9, 9]
    assert counts.loc["afib_flutter", ["train_pos", "val_pos", "val_neg"]].tolist() == [2, 5, 7]
    assert counts.loc["omi", ["train_pos", "val_pos", "val_neg"]].tolist() == [9, 3, 3]
    assert counts.loc["mi_any", ["train_pos", "train_neg"]].tolist() == [10, 10]

    def trainable(**kwargs):
        mask = data.trainable_mask(**kwargs)
        assert mask.shape == (len(TASK_KEYS),) and mask.dtype == bool
        return {k for k, m in zip(TASK_KEYS, mask) if m}

    # afib_flutter: too few train positives. omi: enough in train, but only 3 per class in val.
    assert trainable(min_pos=3, min_neg=3) == {"lvh", "mi_any"}
    assert trainable(min_pos=2, min_neg=2) == {"lvh", "mi_any", "afib_flutter"}
    assert trainable(min_pos=11, min_neg=3) == {"lvh"}
    assert trainable(min_pos=3, min_neg=25) == set()
    assert trainable() == {"lvh"}  # defaults: 20 and 20

    sources = data.train_sources()
    assert sources["lvh"] == ["sa", "sb"] and sources["omi"] == ["sb"] and sources["hcm"] == []


def test_combined_data_survives_pickling_without_copying_signals(two_stores):
    data = load_data(two_stores)
    blob = pickle.dumps(data)
    assert len(blob) < 200_000  # the two signal arrays alone hold 4.7 MB
    clone = pickle.loads(blob)
    assert isinstance(clone.stores[0].signals, np.memmap)
    np.testing.assert_array_equal(clone.signal_mv(50), data.signal_mv(50))
    np.testing.assert_array_equal(clone.labels, data.labels)
    assert clone.split_indices("val").tolist() == data.split_indices("val").tolist()


def test_load_data_rejects_duplicate_ecgs_and_patients_across_splits(tmp_path, two_stores):
    with pytest.raises(ValueError, match="more than one store"):
        load_data([two_stores[0], two_stores[0]])
    with pytest.raises(ValueError, match="no stores"):
        load_data([])

    # A third store that reuses a patient of store a (which is in train there) in its test split.
    arr = create_signal_array(tmp_path / "c", 2)
    arr.flush()
    del arr
    manifest = pd.DataFrame(
        {
            "ecg_uid": ["sc:0", "sc:1"],
            "dataset": "sc",
            "patient_uid": ["sa:p0", "sc:p1"],
            "split": ["test", "test"],
            "sig_index": [0, 1],
            "age": [50.0, 60.0],
            "sex": ["M", "F"],
        }
    )
    write_manifest(tmp_path / "c", manifest)
    with pytest.raises(ValueError, match="more than one split across stores"):
        load_data([two_stores[0], tmp_path / "c"])
    assert len(load_data([two_stores[1], tmp_path / "c"])) == 32  # fine without store a


def test_load_data_refuses_a_store_with_sample_weights(tmp_path):
    # Nothing downstream applies weights: calibration and metrics would describe the sampling
    # scheme, not the patients. Such a store must not load quietly.
    manifest = _write_store(tmp_path / "w", "sw", ["train"] * 6 + ["val"] * 2 + ["test"] * 2, {"lvh": np.arange(10) % 2 * 1.0})
    assert len(load_data([tmp_path / "w"])) == 10
    manifest["followup_days"] = 400.0  # other extra columns are fine
    write_manifest(tmp_path / "w", manifest)
    assert len(load_data([tmp_path / "w"])) == 10
    manifest["sample_weight"] = 1.0  # even constant weights: the column itself is refused
    write_manifest(tmp_path / "w", manifest)
    with pytest.raises(ValueError, match="sample_weight"):
        load_data([tmp_path / "w"])


def test_tasks_without_any_label_are_untrained_and_harmless(two_stores):
    # The input check head (and most clinical targets) have no label column in any signal store.
    data = load_data(two_stores)
    t = task_index(INPUT_CHECK_TASK)
    assert np.isnan(data.labels[:, t]).all()
    assert data.label_counts().loc[INPUT_CHECK_TASK].tolist() == [0] * 6
    assert not data.trainable_mask(min_pos=1, min_neg=1)[t]
    assert data.train_sources()[INPUT_CHECK_TASK] == []
    scores = np.random.default_rng(0).normal(size=data.labels.shape)
    metrics = evaluate_tasks(data.labels, scores, data.task_keys, with_ci=True, n_boot=10, groups=data.index["patient_uid"].to_numpy())
    assert metrics[INPUT_CHECK_TASK] == {"auroc": None, "auprc": None, "n": 0, "n_pos": 0, "auroc_lo": None, "auroc_hi": None}
    assert fit_platt(data.labels[:, t], scores[:, t]) == {"a": 1.0, "b": 0.0}
    assert operating_thresholds(data.labels[:, t], apply_platt(scores[:, t], {"a": 1.0, "b": 0.0})) is None
    assert thresholds_on_split(data.labels[:, t], apply_platt(scores[:, t], {"a": 1.0, "b": 0.0}), NORMAL_ORDER) is None
    # Even when marked as trained, the probes skip or report it without failing.
    everything = np.ones(len(data.task_keys), dtype=bool)
    cal = {k: {"a": 1.0, "b": 0.0} for k in data.task_keys}
    out = probes.run_probes(data, scores, cal, {k: None for k in data.task_keys}, everything, n_boot=10)
    assert INPUT_CHECK_TASK not in out["val_by_dataset"] and INPUT_CHECK_TASK not in out["probes"]["source"]["tasks"]
    gap = out["probes"]["train_gap"]["tasks"][INPUT_CHECK_TASK]
    assert gap["train"] == {"auroc": None, "n": 0, "n_pos": 0, "loss": None} and gap["auroc_gap"] is None
    json.dumps(json_safe(out), allow_nan=False)
    masked = masked_bce_with_logits(torch.zeros(4, 1, requires_grad=True), torch.full((4, 1), NAN))
    assert masked.item() == 0.0


def test_teacher_logits_roundtrip_aligns_by_ecg_uid(tmp_path, two_stores):
    data = load_data(two_stores)
    n_tasks = len(TASK_KEYS)
    trained = np.zeros(n_tasks, dtype=bool)
    trained[[task_index("lvh"), task_index("omi")]] = True
    # The file covers only store b, in reverse order.
    rows = np.arange(48, 78)[::-1]
    logits = np.arange(len(rows) * n_tasks, dtype=np.float32).reshape(len(rows), n_tasks)
    path = tmp_path / "teacher_logits.npz"
    save_teacher_logits(path, data.index["ecg_uid"].to_numpy()[rows], logits, TASK_KEYS, trained)

    with np.load(path, allow_pickle=False) as z:
        assert z["ecg_uid"].dtype.kind == "U" and z["logits"].dtype == np.float32 and z["logits"].shape == (30, n_tasks)
    with pytest.warns(UserWarning, match="not every ECG has a teacher prediction"):
        aligned, mask = load_teacher_logits(path, data)
    assert aligned.shape == (78, n_tasks) and mask.tolist() == trained.tolist()
    assert np.isnan(aligned[:48]).all()  # store a is not in the file
    assert np.isnan(aligned[:, ~trained]).all()  # untrained tasks never look like predictions
    np.testing.assert_array_equal(aligned[48:][:, trained], logits[::-1][:, trained])


def test_teacher_logits_coverage_is_reported_and_enforced(tmp_path, two_stores, recwarn):
    data = load_data(two_stores)
    n_tasks = len(TASK_KEYS)
    trained = np.zeros(n_tasks, dtype=bool)
    trained[task_index("lvh")] = True
    uids = data.index["ecg_uid"].to_numpy()
    logits = np.ones((78, n_tasks), dtype=np.float32)

    # A file for store b plus half of store a (the kind of file a teacher run on other stores leaves behind).
    part = np.r_[np.arange(0, 48, 2), np.arange(48, 78)]
    save_teacher_logits(tmp_path / "part.npz", uids[part], logits[part], TASK_KEYS, trained)
    with pytest.warns(UserWarning, match=r"sa 24 of 48 \(50.0%\), sb 30 of 30 \(100.0%\)"):
        aligned, _ = load_teacher_logits(tmp_path / "part.npz", data)
    assert teacher_coverage(aligned, data) == {
        "overall": pytest.approx(54 / 78),
        "by_dataset": {"sa": {"n": 48, "covered": 24, "share": 0.5}, "sb": {"n": 30, "covered": 30, "share": 1.0}},
    }
    # min_coverage applies to every dataset, not to the total: 69% overall, but store a has only 50%.
    with pytest.warns(UserWarning):
        load_teacher_logits(tmp_path / "part.npz", data, min_coverage=0.5)
    with pytest.raises(ValueError, match=r"too few ECGs of \['sa'\].*sa 24 of 48"):
        load_teacher_logits(tmp_path / "part.npz", data, min_coverage=0.6)
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_teacher_logits(tmp_path / "part.npz", data, min_coverage=99)

    # A complete file loads without a warning, also under the strictest setting.
    save_teacher_logits(tmp_path / "full.npz", uids, logits, TASK_KEYS, trained)
    recwarn.clear()
    aligned, _ = load_teacher_logits(tmp_path / "full.npz", data, min_coverage=1.0)
    assert len(recwarn) == 0 and teacher_coverage(aligned, data)["overall"] == 1.0
    # A teacher that trained nothing covers nothing (all columns are stored as NaN).
    save_teacher_logits(tmp_path / "empty.npz", uids, logits, TASK_KEYS, np.zeros(n_tasks, dtype=bool))
    with pytest.raises(ValueError, match="too few ECGs"):
        load_teacher_logits(tmp_path / "empty.npz", data, min_coverage=0.01)
    with pytest.raises(ValueError, match="shape"):
        teacher_coverage(aligned[:10], data)


# ---- per-dataset reporting and shortcut probes ---------------------------------------------------


def _memory_data(datasets, splits, labels, patients=None):
    """CombinedData without signals: the probes only read the index and the label matrix."""
    n = len(datasets)
    index = pd.DataFrame(
        {
            "ecg_uid": [f"e{i}" for i in range(n)],
            "dataset": list(datasets),
            "patient_uid": [f"p{i}" for i in range(n)] if patients is None else list(patients),
            "split": list(splits),
            "store_id": 0,
            "sig_index": np.arange(n),
            "age": 60.0,
            "sex": "F",
        }
    )[list(INDEX_COLUMNS)]
    matrix = np.full((n, len(TASK_KEYS)), np.nan, dtype=np.float32)
    for task, values in labels.items():
        matrix[:, task_index(task)] = values
    return CombinedData(stores=[], index=index, labels=matrix)


def _mask(*tasks):
    mask = np.zeros(len(TASK_KEYS), dtype=bool)
    mask[[task_index(t) for t in tasks]] = True
    return mask


@pytest.fixture()
def shortcut_data():
    """Two datasets with different lvh prevalence, and logits that only know the dataset.

    d1: 80% lvh positive, d2: 20% positive. The lvh logit is noise plus 3 for every d1 row, so it
    ranks ECGs by dataset and knows nothing about the patient. afib_flutter gets an honest logit.
    omi is labeled by d2 only.
    """
    rng = np.random.default_rng(20)
    n = 1200
    datasets = np.where(np.arange(n) % 2 == 0, "d1", "d2")
    splits = np.array(["train", "train", "train", "train", "val", "val", "test", "test"] * (n // 8))
    lvh = (rng.random(n) < np.where(datasets == "d1", 0.8, 0.2)).astype(float)
    afib = (rng.random(n) < 0.3).astype(float)
    omi = np.where(datasets == "d2", (rng.random(n) < 0.3).astype(float), np.nan)
    data = _memory_data(datasets, splits, {"lvh": lvh, "afib_flutter": afib, "omi": omi}, patients=[f"p{i // 2}" for i in range(n)])
    logits = rng.normal(size=(n, len(TASK_KEYS))).astype(np.float32)
    logits[:, task_index("lvh")] += 3.0 * (datasets == "d1")
    logits[:, task_index("afib_flutter")] += 2.0 * afib
    logits[:, task_index("omi")] += 2.0 * np.nan_to_num(omi)
    return data, logits, _mask("lvh", "afib_flutter", "omi")


def test_evaluate_by_dataset_shows_what_pooled_metrics_hide(shortcut_data):
    data, logits, trained = shortcut_data
    val = data.split_indices("val")
    pooled = evaluate_tasks(data.labels[val], logits[val], data.task_keys)
    out = probes.evaluate_by_dataset(data, logits, trained, "val")
    # omi is labeled by one dataset only, so it is left out; untrained heads are left out too.
    assert set(out) == {"lvh", "afib_flutter"} and set(out["lvh"]) == {"d1", "d2"}
    # The head that only knows the dataset looks good pooled and is at chance inside each dataset.
    assert pooled["lvh"]["auroc"] > 0.75
    assert all(abs(out["lvh"][d]["auroc"] - 0.5) < 0.12 for d in ("d1", "d2"))
    # The honest head is equally good pooled and per dataset.
    assert all(abs(out["afib_flutter"][d]["auroc"] - pooled["afib_flutter"]["auroc"]) < 0.08 for d in ("d1", "d2"))
    # Counts are those of each dataset's labeled rows, and the entries are the usual metrics.
    for d in ("d1", "d2"):
        rows = val[data.index["dataset"].to_numpy()[val] == d]
        expected = binary_metrics(data.labels[rows, task_index("lvh")], logits[rows, task_index("lvh")])
        assert out["lvh"][d] == expected
    assert sum(out["lvh"][d]["n"] for d in ("d1", "d2")) == pooled["lvh"]["n"]

    with_ci = probes.evaluate_by_dataset(data, logits, trained, "test", with_ci=True, n_boot=30)
    entry = with_ci["afib_flutter"]["d1"]
    assert entry["auroc_lo"] < entry["auroc"] < entry["auroc_hi"]
    with pytest.raises(ValueError, match="logits have shape"):
        probes.evaluate_by_dataset(data, logits[:, :3], trained, "val")
    with pytest.raises(ValueError, match="trained_mask"):
        probes.evaluate_by_dataset(data, logits, trained[:3], "val")


def test_source_probe_flags_a_head_that_reads_the_dataset(shortcut_data):
    data, logits, trained = shortcut_data
    out = probes.source_probe(data, logits, trained)
    assert (out["split"], out["flag_above"], out["min_rows"]) == ("val", 0.7, 20)
    assert set(out["tasks"]) == {"lvh", "afib_flutter"}  # omi negatives come from one dataset: no pair
    (lvh,) = out["tasks"]["lvh"]
    val = data.split_indices("val")
    negative = data.labels[val, task_index("lvh")] == 0
    d = data.index["dataset"].to_numpy()[val]
    assert lvh["datasets"] == ["d1", "d2"] and lvh["n"] == [int((negative & (d == "d1")).sum()), int((negative & (d == "d2")).sum())]
    # auroc is P(a d2 negative scores above a d1 negative): near 0 here, since d1 rows got +3.
    assert lvh["auroc"] < 0.1 and lvh["separation"] == pytest.approx(1 - lvh["auroc"]) and lvh["flag"] is True
    (afib,) = out["tasks"]["afib_flutter"]
    assert abs(afib["auroc"] - 0.5) < 0.12 and afib["flag"] is False
    assert out["flagged"] == [{"task": "lvh", "datasets": ["d1", "d2"], "separation": lvh["separation"]}]

    # The direction does not matter: the same shift the other way round is flagged as well.
    flipped = logits.copy()
    flipped[:, task_index("afib_flutter")] += 3.0 * (data.index["dataset"].to_numpy() == "d2")
    (afib,) = probes.source_probe(data, flipped, trained)["tasks"]["afib_flutter"]
    assert afib["auroc"] > 0.9 and afib["flag"] is True
    # A dataset with too few label-negative rows takes no part.
    assert probes.source_probe(data, logits, trained, min_rows=10_000)["tasks"] == {}
    assert probes.source_probe(data, logits, trained, flag_above=0.999)["flagged"] == []


def _omi_probe_data():
    """Val rows of PTB-XL (no OMI label) and Chongqing (OMI labeled), plus PTB-XL train negatives."""
    rows = []  # (dataset, split, omi, mi_any, acute_mi_pattern, ischemic_sttc)
    rows += [("ptbxl", "val", NAN, 0, 0, 0)] * 30  # presumptive negatives
    rows += [("ptbxl", "val", NAN, 1, 1, 0)] * 10  # acute MI pattern
    rows += [("ptbxl", "val", NAN, 0, 0, 1)] * 5  # ischemic ST-T: in neither group
    rows += [("ptbxl", "val", NAN, NAN, 0, 0)] * 5  # infarction statement uncertain (masked): in neither group
    rows += [("ptbxl", "val", 0, 0, 0, 0)] * 3  # has an OMI label, so it is part of the metrics: not probed
    rows += [("chongqing", "val", 0, NAN, NAN, NAN)] * 40  # the reference negatives
    rows += [("chongqing", "val", 1, NAN, NAN, NAN)] * 10
    rows += [("ptbxl", "train", 0, 0, 0, 0)] * 20  # train rows are never probed
    rows += [("ptbxl", "test", NAN, 1, 1, 0)] * 4
    cols = list(zip(*rows))
    data = _memory_data(cols[0], cols[1], {"omi": cols[2], "mi_any": cols[3], "acute_mi_pattern": cols[4], "ischemic_sttc": cols[5]})
    return data, np.array(cols[0]), np.array(cols[4], dtype=float), np.array(cols[2], dtype=float)


def test_omi_probe_reports_ptbxl_groups_against_the_reference():
    data, dataset, acute, omi = _omi_probe_data()
    t = task_index("omi")
    trained = _mask("omi", "mi_any")
    calibration = {"omi": {"a": 1.0, "b": 0.0}, "mi_any": {"a": 1.0, "b": 0.0}}
    thresholds = {"omi": {"sens90": {"threshold": 0.2}, "spec90": {"threshold": 0.6}}, "mi_any": None}
    rng = np.random.default_rng(21)

    # A head that reads the ECG: acute patterns and OMI score high, wherever the ECG comes from.
    logits = np.zeros((len(data), len(TASK_KEYS)), dtype=np.float32)
    logits[:, t] = -2.0 + 4.0 * ((acute == 1) | (omi == 1)) + 0.1 * rng.normal(size=len(data))
    out = probes.omi_probe(data, logits, calibration, thresholds, trained)
    assert (out["task"], out["split"], out["probe_dataset"], out["reference_dataset"]) == ("omi", "val", "ptbxl", "chongqing")
    groups = out["groups"]
    assert [groups[g]["n"] for g in ("ptbxl_presumptive_negative", "ptbxl_acute_mi_pattern", "reference_negative")] == [30, 10, 40]
    assert groups["ptbxl_acute_mi_pattern"]["median_probability"] == pytest.approx(1 / (1 + math.exp(-2.0)), abs=0.03)
    assert groups["ptbxl_acute_mi_pattern"]["band_share"] == {"low": 0.0, "intermediate": 0.0, "high": 1.0}
    assert groups["ptbxl_acute_mi_pattern"]["auroc_vs_reference"] == 1.0
    assert groups["ptbxl_presumptive_negative"]["median_probability"] == pytest.approx(1 / (1 + math.exp(2.0)), abs=0.03)
    assert groups["ptbxl_presumptive_negative"]["band_share"]["low"] == 1.0
    assert abs(groups["ptbxl_presumptive_negative"]["auroc_vs_reference"] - 0.5) < 0.15
    assert groups["reference_negative"]["band_share"]["low"] == 1.0 and "auroc_vs_reference" not in groups["reference_negative"]
    assert out["flags"] == [] and "PTB-XL" in out["how_to_read"]
    json.dumps(out, allow_nan=False)

    # A head that learned "PTB-XL means negative": every PTB-XL ECG scores low, acute pattern or not.
    shortcut = logits.copy()
    shortcut[dataset == "ptbxl", t] = -6.0 + 0.1 * rng.normal(size=int((dataset == "ptbxl").sum()))
    bad = probes.omi_probe(data, shortcut, calibration, thresholds, trained)
    assert bad["groups"]["ptbxl_acute_mi_pattern"]["band_share"] == {"low": 1.0, "intermediate": 0.0, "high": 0.0}
    assert bad["groups"]["ptbxl_acute_mi_pattern"]["auroc_vs_reference"] == 0.0
    assert bad["groups"]["ptbxl_presumptive_negative"]["auroc_vs_reference"] == 0.0
    assert bad["flags"] == ["presumptive negatives are separated from the reference", "acute MI pattern rows do not score clearly above the reference"]

    # A head without any information (random logits) must not pass either: the acute pattern
    # rows then score like everything else, far from "clearly above" the reference.
    noise = logits.copy()
    noise[:, t] = rng.normal(size=len(data))
    blind = probes.omi_probe(data, noise, calibration, thresholds, trained)
    assert blind["groups"]["ptbxl_acute_mi_pattern"]["auroc_vs_reference"] < probes.ACUTE_MIN_AUROC
    assert blind["flags"] == ["acute MI pattern rows do not score clearly above the reference"]
    # Fewer acute pattern rows than MIN_ACUTE_ROWS: too little to raise that flag.
    few = _memory_data(["ptbxl"] * 4 + ["chongqing"] * 30, ["val"] * 34, {"omi": [NAN] * 4 + [0] * 30, "acute_mi_pattern": [1] * 4 + [NAN] * 30})
    assert probes.omi_probe(few, np.zeros((34, len(TASK_KEYS))), calibration, thresholds, _mask("omi"))["flags"] == []

    # Sequences aligned with the task keys work like dicts; without thresholds there are no band shares.
    cal_list = [calibration.get(k) for k in TASK_KEYS]
    no_bands = probes.omi_probe(data, logits, cal_list, [None] * len(TASK_KEYS), trained)
    assert no_bands["groups"]["ptbxl_acute_mi_pattern"]["band_share"] is None
    assert no_bands["groups"]["ptbxl_acute_mi_pattern"]["median_probability"] == groups["ptbxl_acute_mi_pattern"]["median_probability"]
    with pytest.raises(ValueError, match="calibrations has"):
        probes.omi_probe(data, logits, cal_list[:3], thresholds, trained)
    # No OMI head, no probe. Empty groups give None values instead of failing.
    assert probes.omi_probe(data, logits, calibration, thresholds, _mask("mi_any")) is None
    other = _memory_data(["d1"] * 4, ["val"] * 4, {"omi": [0, 1, 0, 1]})
    empty = probes.omi_probe(other, np.zeros((4, len(TASK_KEYS))), calibration, thresholds, _mask("omi"))
    assert empty["groups"]["ptbxl_acute_mi_pattern"] == {"n": 0, "median_probability": None, "band_share": None, "auroc_vs_reference": None}
    assert empty["flags"] == []


def test_omi_probe_rule_is_the_rule_of_the_ptbxl_adapter():
    from ecgai.data.ptbxl import omi_negatives

    values = [0.0, 1.0, NAN]
    grid = pd.DataFrame([(a, b, c) for a in values for b in values for c in values], columns=[label_col(k) for k in ("mi_any", "acute_mi_pattern", "ischemic_sttc")])
    by_adapter = omi_negatives(grid, pd.Series(["train"] * len(grid))) == 0.0
    by_probe = np.ones(len(grid), dtype=bool)
    for task, value in probes.PRESUMPTIVE_NEGATIVE_RULE.items():
        by_probe &= (grid[label_col(task)] == value).to_numpy()
    assert by_probe.tolist() == by_adapter.tolist() and by_probe.sum() == 1
    assert (probes.OMI_TASK, probes.OMI_PROBE_DATASET, probes.OMI_REFERENCE_DATASET) == ("omi", "ptbxl", "chongqing")


def test_train_gap_shows_in_sample_fit():
    rng = np.random.default_rng(22)
    n = 3000
    splits = np.array(["train"] * 2400 + ["val"] * 400 + ["test"] * 200)
    lvh = (rng.random(n) < 0.3).astype(float)
    rare = (rng.random(n) < 0.02).astype(float)
    rare[:5] = np.nan
    data = _memory_data(["d1"] * n, splits, {"lvh": lvh, "low_voltage": rare})
    logits = rng.normal(size=(n, len(TASK_KEYS))).astype(np.float32)
    # A model that memorized the train labels of lvh and learned nothing that carries over.
    logits[:2400, task_index("lvh")] += 4.0 * lvh[:2400]
    trained = _mask("lvh", "low_voltage")

    rows = probes.train_sample_rows(data, max_rows=500, seed=0)
    assert len(rows) == 500 and (np.diff(rows) > 0).all() and rows.max() < 2400  # sorted, distinct, train rows only
    assert np.array_equal(rows, probes.train_sample_rows(data, max_rows=500, seed=0))  # fixed
    assert not np.array_equal(rows, probes.train_sample_rows(data, max_rows=500, seed=1))
    assert np.array_equal(probes.train_sample_rows(data, max_rows=5000), np.arange(2400))  # fewer train rows than the cap

    out = probes.train_gap(data, logits, trained, max_rows=500, train_sample_seed=0)
    assert out["train_rows"] == 500 and out["seed"] == 0 and set(out["tasks"]) == {"lvh", "low_voltage"}
    lvh_gap = out["tasks"]["lvh"]
    expected = binary_metrics(lvh[rows], logits[rows, task_index("lvh")])
    assert lvh_gap["train"]["auroc"] == expected["auroc"] and lvh_gap["train"]["n"] == 500 and lvh_gap["train"]["n_pos"] == expected["n_pos"]
    assert lvh_gap["val"]["n"] == 400 and abs(lvh_gap["val"]["auroc"] - 0.5) < 0.1
    assert lvh_gap["auroc_gap"] == pytest.approx(lvh_gap["train"]["auroc"] - lvh_gap["val"]["auroc"]) and lvh_gap["auroc_gap"] > 0.35
    assert lvh_gap["loss_gap"] == pytest.approx(lvh_gap["val"]["loss"] - lvh_gap["train"]["loss"]) and lvh_gap["loss_gap"] > 0
    z, y = logits[2400:2800, task_index("lvh")].astype(float), lvh[2400:2800]
    assert lvh_gap["val"]["loss"] == pytest.approx(float(np.mean(np.logaddexp(0, z) - y * z)))
    # The rare head has few positives in the sample; its gap is reported with the counts to judge it by.
    assert out["tasks"]["low_voltage"]["train"]["n_pos"] == int(np.nansum(rare[rows])) < 25
    assert out["mean_auroc_gap"] == pytest.approx(np.mean([v["auroc_gap"] for v in out["tasks"].values()]))

    # Only the sampled train rows, val and test are read: an expensive model may leave the rest NaN.
    sparse = logits.copy()
    unread = np.setdiff1d(np.arange(2400), rows)
    sparse[unread] = np.nan
    assert probes.train_gap(data, sparse, trained, max_rows=500, train_sample_seed=0) == out
    calibration = {"lvh": {"a": 1.0, "b": 0.0}, "low_voltage": {"a": 1.0, "b": 0.0}}
    result = probes.run_probes(data, sparse, calibration, {}, trained, n_boot=10, max_train_rows=500)
    assert result["probes"]["train_gap"] == out
    # The bootstrap seed does not pick the train sample: a caller that predicted the documented
    # sample may use any bootstrap seed.
    assert probes.run_probes(data, sparse, calibration, {}, trained, n_boot=10, seed=3, max_train_rows=500)["probes"]["train_gap"] == out
    # Another train sample needs other rows; the error names the rows to predict.
    with pytest.raises(ValueError, match=r"train_sample_rows\(data, max_rows=500, seed=3\)"):
        probes.run_probes(data, sparse, calibration, {}, trained, n_boot=10, max_train_rows=500, train_sample_seed=3)
    other = probes.run_probes(data, logits, calibration, {}, trained, n_boot=10, max_train_rows=500, train_sample_seed=3)["probes"]["train_gap"]
    assert other["seed"] == 3 and other != out


def test_run_probes_collects_everything_as_plain_json(shortcut_data):
    data, logits, trained = shortcut_data
    calibration = {k: {"a": 1.0, "b": 0.0} for k in ("lvh", "afib_flutter", "omi")}
    out = probes.run_probes(data, logits, calibration, {"omi": None}, trained, n_boot=20, seed=1)
    assert set(out) == {"val_by_dataset", "test_by_dataset", "probes"} and set(out["probes"]) == {"source", "omi", "train_gap"}
    assert out["val_by_dataset"] == probes.evaluate_by_dataset(data, logits, trained, "val")
    assert "auroc_lo" in out["test_by_dataset"]["lvh"]["d1"] and "auroc_lo" not in out["val_by_dataset"]["lvh"]["d1"]
    assert out["probes"]["source"]["flagged"][0]["task"] == "lvh"
    assert out["probes"]["omi"]["groups"]["reference_negative"]["n"] == 0  # no Chongqing rows in this data
    assert out["probes"]["train_gap"]["train_rows"] == 600
    text = json.dumps(out, allow_nan=False)  # plain types only, no NaN
    assert json.loads(text) == out
    lines = probes.summary_lines(out)
    assert len(lines) == 3 and "lvh (d1 vs d2" in lines[0] and lines[1].startswith("OMI probe") and lines[2].startswith("train gap")
    assert all("\u2014" not in line for line in lines)


# ---- config, seeding, schedule ---------------------------------------------------------------


def test_load_config_parses_overrides_as_yaml(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("name: base\nlr: 2e-3\nepochs: 30\nstores:\n  - data/a\naug:\n  shift: 5\n")
    cfg = load_config(path, [])
    assert cfg == {"name": "base", "lr": 0.002, "epochs": 30, "stores": ["data/a"], "aug": {"shift": 5}}
    assert isinstance(cfg["lr"], float)  # plain PyYAML would read 2e-3 as a string

    cfg = load_config(path, ["lr=1e-4", "epochs=3", "stores=[data/a, data/b]", "augment=false", "aug.shift=9", "aug.new.deep=x", "out_dir=null", "name=run=1"])
    assert cfg["lr"] == pytest.approx(1e-4) and isinstance(cfg["lr"], float)
    assert cfg["epochs"] == 3 and isinstance(cfg["epochs"], int)
    assert cfg["stores"] == ["data/a", "data/b"] and cfg["augment"] is False
    assert cfg["aug"] == {"shift": 9, "new": {"deep": "x"}} and cfg["out_dir"] is None
    assert cfg["name"] == "run=1"  # only the first "=" separates key and value
    assert load_config(path)["epochs"] == 30

    for bad in ("epochs", "=3"):
        with pytest.raises(ValueError, match="key=value"):
            load_config(path, [bad])


def test_shipped_signal_config_is_valid():
    shipped = Path(__file__).resolve().parents[1] / "configs" / "signal_teacher.yaml"
    cfg = train_signal.resolve_config(load_config(shipped, ["name=abc"]))
    assert cfg["out_dir"] == "runs/abc" and cfg["min_neg"] == cfg["min_pos"]
    assert isinstance(cfg["lr"], float)
    # The list of stores grows as datasets are converted; check its shape, not one frozen value.
    assert cfg["stores"] and all(isinstance(s, str) and s.startswith("data/processed/") for s in cfg["stores"])
    assert "data/processed/ptbxl" in cfg["stores"] and len(set(cfg["stores"])) == len(cfg["stores"])
    for key in ("name", "stores", "epochs", "batch_size", "lr", "weight_decay", "width", "depth", "drop", "ema_decay", "num_workers", "torch_threads", "min_pos", "seed", "out_dir"):
        assert key in train_signal.DEFAULTS
    with pytest.raises(ValueError, match="unknown config keys"):
        train_signal.resolve_config({"epoch": 3})


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = (torch.rand(3), np.random.rand(3))
    seed_everything(123)
    b = (torch.rand(3), np.random.rand(3))
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_cosine_warmup_schedule():
    kw = dict(total_steps=100, base_lr=1.0, warmup_steps=10)
    assert cosine_warmup_lr(0, **kw) == pytest.approx(0.1)
    assert cosine_warmup_lr(9, **kw) == pytest.approx(1.0)
    assert cosine_warmup_lr(10, **kw) == pytest.approx(1.0)
    assert cosine_warmup_lr(55, **kw) == pytest.approx(0.5)
    assert cosine_warmup_lr(100, **kw) == pytest.approx(0.0, abs=1e-12)
    assert cosine_warmup_lr(100, final_fraction=0.1, **kw) == pytest.approx(0.1)
    lrs = [cosine_warmup_lr(s, **kw) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_weight_decay_groups_exclude_biases_and_norms():
    model = ECGSignalModel(3, width=8, depth=1)
    decay, no_decay = weight_decay_groups(model, 0.05)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay["params"]) and all(p.ndim == 1 for p in no_decay["params"])
    assert sum(p.numel() for g in (decay, no_decay) for p in g["params"]) == count_parameters(model)


# ---- EMA and checkpoints ---------------------------------------------------------------------


def test_model_ema_follows_the_documented_update_rule():
    model = torch.nn.Linear(2, 1)
    ema = ModelEMA(model, decay=0.9)
    assert not any(p.requires_grad for p in ema.module.parameters()) and not ema.module.training
    start = model.weight.detach().clone()
    expected = start.clone()
    for n in range(1, 31):
        with torch.no_grad():
            model.weight.add_(1.0)
        decay = min(0.9, (1 + n) / (10 + n))
        assert ema.current_decay() == pytest.approx(decay)
        ema.update(model)
        expected = decay * expected + (1 - decay) * model.weight.detach()
    assert ema.num_updates == 30
    assert torch.allclose(ema.module.weight, expected, atol=1e-5)
    # Warmup: after the first update the average is already close to the model, not stuck at the start.
    quick = ModelEMA(torch.nn.Linear(2, 1), decay=0.999)
    assert quick.current_decay() == pytest.approx(2 / 11)


def test_model_ema_averages_batchnorm_statistics_and_copies_counters():
    model = ECGSignalModel(2, width=8, depth=1)
    ema = ModelEMA(model, decay=0.5)
    model.train()
    model(torch.randn(4, 12, 500))
    before = ema.module.stem[1].running_mean.clone()
    ema.update(model)
    after = ema.module.stem[1].running_mean
    assert not torch.equal(before, after)
    assert ema.module.stem[1].num_batches_tracked.item() == 1  # integer buffer is copied, not averaged

    other = ModelEMA(ECGSignalModel(2, width=8, depth=1))
    other.load_state_dict(ema.state_dict(), num_updates=7)
    assert other.num_updates == 7 and torch.equal(other.module.head.weight, ema.module.head.weight)


def test_checkpoint_roundtrip_loads_with_weights_only(tmp_path):
    model = ECGSignalModel(len(TASK_KEYS), width=8, depth=1)
    ema = ModelEMA(model)
    optimizer = torch.optim.AdamW(weight_decay_groups(model, 0.01), lr=1e-3)
    model(torch.randn(2, 12, 500)).sum().backward()
    optimizer.step()
    ema.update(model)
    trained = np.zeros(len(TASK_KEYS), dtype=bool)
    trained[:3] = True
    path = tmp_path / "sub" / "ckpt.pt"
    save_checkpoint(
        path,
        kind="signal",
        model_state=model.state_dict(),
        ema_state=ema.state_dict(),
        config={"lr": np.float32(1e-3), "stores": ("a", tmp_path / "b"), "depth": np.int64(1), "flag": np.bool_(True)},
        task_keys=TASK_KEYS,
        trained_mask=trained,
        epoch=np.int64(4),
        val_metrics={"lvh": {"auroc": np.float64(0.9), "auprc": None, "n": np.int64(10), "n_pos": 3}},
        extra={"optimizer_state": optimizer.state_dict(), "global_step": 17},
    )
    assert not path.with_name("ckpt.pt.tmp").exists()

    raw = torch.load(path, weights_only=True)  # the contract: no pickled Python objects
    assert set(raw) == {"kind", "model_state", "ema_state", "config", "task_keys", "trained_mask", "epoch", "val_metrics", "extra"}

    ckpt = load_checkpoint(path)
    assert ckpt["kind"] == "signal" and ckpt["epoch"] == 4 and type(ckpt["epoch"]) is int
    assert ckpt["task_keys"] == list(TASK_KEYS) and ckpt["trained_mask"] == trained.tolist()
    assert ckpt["config"] == {"lr": pytest.approx(1e-3), "stores": ["a", str(tmp_path / "b")], "depth": 1, "flag": True}
    assert type(ckpt["config"]["lr"]) is float and type(ckpt["config"]["flag"]) is bool
    assert ckpt["val_metrics"] == {"lvh": {"auroc": 0.9, "auprc": None, "n": 10, "n_pos": 3}}
    assert ckpt["extra"]["global_step"] == 17

    restored = ECGSignalModel(len(TASK_KEYS), width=8, depth=1)
    restored.load_state_dict(ckpt["model_state"])
    for a, b in zip(restored.state_dict().values(), model.state_dict().values()):
        assert torch.equal(a, b)
    restored.load_state_dict(ckpt["ema_state"])  # EMA weights load into the same model class
    new_optimizer = torch.optim.AdamW(weight_decay_groups(restored, 0.01), lr=1e-3)
    new_optimizer.load_state_dict(ckpt["extra"]["optimizer_state"])


def test_checkpoint_rejects_bad_input(tmp_path):
    kwargs = dict(model_state={}, ema_state=None, config={}, task_keys=["lvh"], trained_mask=[True], epoch=1, val_metrics=None)
    with pytest.raises(ValueError, match="kind"):
        save_checkpoint(tmp_path / "x.pt", kind="audio", **kwargs)
    with pytest.raises(ValueError, match="trained_mask"):
        save_checkpoint(tmp_path / "x.pt", kind="image", **{**kwargs, "trained_mask": [True, False]})
    with pytest.raises(TypeError, match="cannot store"):
        save_checkpoint(tmp_path / "x.pt", kind="image", **{**kwargs, "config": {"fn": print}})
    save_checkpoint(tmp_path / "ok.pt", kind="image", **kwargs)
    ckpt = load_checkpoint(tmp_path / "ok.pt")
    assert ckpt["ema_state"] is None and ckpt["extra"] == {}
    torch.save({"model_state": {}}, tmp_path / "foreign.pt")
    with pytest.raises(ValueError, match="missing keys"):
        load_checkpoint(tmp_path / "foreign.pt")


def test_json_safe_and_append_jsonl(tmp_path):
    record = {"a": np.float32(0.5), "b": float("nan"), "c": (1, np.int64(2)), "d": {"p": tmp_path, "t": torch.tensor([1.0, float("inf")])}, "e": np.array([True, False])}
    assert json_safe(record) == {"a": 0.5, "b": None, "c": [1, 2], "d": {"p": str(tmp_path), "t": [1.0, None]}, "e": [True, False]}
    append_jsonl(tmp_path / "log.jsonl", record)
    append_jsonl(tmp_path / "log.jsonl", {"epoch": 2})
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["b"] is None and json.loads(lines[1]) == {"epoch": 2}


# ---- signal model ----------------------------------------------------------------------------


def test_signal_model_shapes_and_size():
    model = ECGSignalModel(len(TASK_KEYS))
    assert 1e6 < count_parameters(model) < 4e6
    model.eval()
    x = torch.randn(3, 12, N_SAMPLES) * 0.25
    with torch.no_grad():
        out = model(x)
        assert out.shape == (3, len(TASK_KEYS)) and torch.isfinite(out).all()
        assert torch.allclose(model(x), out)  # deterministic in eval mode
        assert model.features(x).shape == (3, model.feature_dim) and model.feature_dim == 2 * 32 * 8
        assert model(torch.randn(2, 12, 1000)).shape == (2, len(TASK_KEYS))  # other lengths work too
        # Inputs are saturated at CLAMP_MV, so an electrode artifact cannot blow up the output.
        spike = x.clone()
        spike[0, 3, 100] = 30.0
        clamped = x.clone()
        clamped[0, 3, 100] = CLAMP_MV
        assert torch.allclose(model(spike), model(clamped))
    with pytest.raises(ValueError, match="expected"):
        model(torch.randn(2, 8, 100))


def test_signal_model_options_and_gradients():
    small = ECGSignalModel(5, width=8, depth=(1, 2, 1, 1), drop=0.0)
    assert len(small.blocks) == 5
    out = small(torch.randn(4, 12, 500))
    out.sum().backward()
    assert all(p.grad is not None for p in small.parameters())
    with pytest.raises(ValueError, match="depth"):
        ECGSignalModel(5, depth=(1, 2))
    with pytest.raises(ValueError, match="odd"):
        ECGSignalModel(5, kernel=6)


def test_augment_batch_is_light_and_keeps_missing_leads_zero():
    torch.manual_seed(0)
    t = torch.arange(N_SAMPLES) / 250.0
    x = 0.5 * torch.sin(2 * math.pi * 1.2 * t).repeat(32, 12, 1)
    x[:, 7] = 0.0  # a missing lead
    aug = train_signal.SignalAugment(lead_drop_prob=0.0)
    out = train_signal.augment_batch(x, torch.Generator().manual_seed(1), aug)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert (out[:, 7] == 0).all()
    assert not torch.equal(out, x) and (x[:, 0] == 0.5 * torch.sin(2 * math.pi * 1.2 * t)).all()  # input untouched
    # Gain within 10% (plus per-lead jitter) and wander up to 0.15 mV: peaks stay near 0.5 mV.
    peak = out[:, [0, 1, 2]].abs().amax(dim=2)
    assert peak.min() > 0.5 * 0.8 and peak.max() < 0.5 * 1.25 + 0.15
    again = train_signal.augment_batch(x, torch.Generator().manual_seed(1), aug)
    assert torch.equal(out, again)

    dropped = train_signal.augment_batch(x, torch.Generator().manual_seed(2), train_signal.SignalAugment(lead_drop_prob=1.0, lead_drop_max=2))
    zero_leads = (dropped.abs().amax(dim=2) == 0).sum(dim=1)  # includes the lead that was already missing
    assert ((zero_leads >= 1) & (zero_leads <= 3)).all() and (zero_leads >= 2).any()


# ---- signal trainer, end to end on a tiny synthetic dataset -----------------------------------


def _write_learnable_store(root, name, n, tasks, rng):
    """ECGs are noise whose amplitude doubles when the (shared) label is positive."""
    y = (np.arange(n) % 2).astype(float)
    arr = create_signal_array(root, n)
    arr[:] = (rng.normal(0, 100, size=(n, 12, N_SAMPLES)) * (1 + y[:, None, None])).astype(np.int16)
    arr.flush()
    del arr
    n_train, n_val = n * 6 // 10, n * 2 // 10
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{name}:{i}" for i in range(n)],
            "dataset": name,
            "patient_uid": [f"{name}:p{i}" for i in range(n)],
            "split": ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val),
            "sig_index": np.arange(n),
            "age": 50.0,
            "sex": "F",
        }
    )
    for task in tasks:
        manifest[label_col(task)] = y
    write_manifest(root, manifest)


@pytest.fixture()
def restore_torch_threads():
    """The trainer sets the global torch thread count; put it back for the tests that follow."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """A finished 2 epoch run on two tiny synthetic stores: (config path, out dir, store dirs).

    Shared by several tests, so they must not change it: tests that resume or re-evaluate work
    on a copy of the out dir (_copy_run).
    """
    threads = torch.get_num_threads()
    root = tmp_path_factory.mktemp("tiny_run")
    rng = np.random.default_rng(0)
    # Sizes are chosen so that lvh has exactly 20 positives and 20 negatives in val (14 + 6 of
    # each), enough for risk bands, while afib_flutter (store a only, 14 of each) has too few.
    _write_learnable_store(root / "a", "sa", 140, ["lvh", "afib_flutter"], rng)
    _write_learnable_store(root / "b", "sb", 60, ["lvh"], rng)
    cfg_path = root / "cfg.yaml"
    cfg_path.write_text(
        f"name: tiny\nstores: [{root / 'a'}, {root / 'b'}]\nepochs: 2\nbatch_size: 16\nlr: 3e-3\n"
        f"width: 8\ndepth: 1\nmin_pos: 5\ntorch_threads: 1\nn_boot: 20\nout_dir: {root / 'run'}\n"
    )
    train_signal.main(["--config", str(cfg_path), "--set", "seed=1"])
    torch.set_num_threads(threads)
    return cfg_path, root / "run", (root / "a", root / "b")


def _copy_run(tiny_run, tmp_path):
    cfg_path, out, _ = tiny_run
    shutil.copytree(out, tmp_path / "run")
    return cfg_path, tmp_path / "run"


def _train_signal(cfg_path, out, *args):
    """Run the trainer CLI on the tiny config with another out dir; args are overrides and flags."""
    overrides = [a for a in args if not a.startswith("--")]
    flags = [a for a in args if a.startswith("--")]
    train_signal.main(["--config", str(cfg_path), "--set", "seed=1", f"out_dir={out}", *overrides, *flags])


def _rewrite_checkpoint(path, **changes):
    ckpt = {**load_checkpoint(path), **changes}
    save_checkpoint(path, **{k: ckpt[k] for k in ("kind", "model_state", "ema_state", "config", "task_keys", "trained_mask", "epoch", "val_metrics", "extra")})


def _with_auroc(val_metrics, value):
    """The same validation metrics (label counts untouched) with every defined AUROC replaced."""
    return {k: {**m, "auroc": None if m["auroc"] is None else value} for k, m in val_metrics.items()}


def _log(out):
    return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]


def test_train_signal_end_to_end(tiny_run):
    _, out, stores = tiny_run
    for name in ("log.jsonl", "last.pt", "best.pt", "metrics.json", "teacher_logits.npz"):
        assert (out / name).exists(), name
    log = _log(out)
    assert [r["epoch"] for r in log] == [1, 2] and log[-1]["step"] == 2 * (120 // 16)
    assert set(log[0]["val_auroc"]) == {"lvh", "afib_flutter"}
    assert log[0]["train_samples_per_s"] > 0 and math.isfinite(log[0]["train_loss"])

    last = load_checkpoint(out / "last.pt")
    assert last["kind"] == "signal" and last["epoch"] == 2 and last["task_keys"] == list(TASK_KEYS)
    trained = np.array(last["trained_mask"])
    assert {k for k, m in zip(TASK_KEYS, trained) if m} == {"lvh", "afib_flutter"}
    assert last["config"]["seed"] == 1 and set(last["val_metrics"]) == set(TASK_KEYS)

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["trained_tasks"] == ["lvh", "afib_flutter"] and metrics["best_epoch"] in (1, 2)
    assert metrics["test"]["lvh"]["n"] == 28 + 12 and "auroc_lo" in metrics["test"]["lvh"]
    assert metrics["val"]["lvh"]["auroc"] > 0.9  # amplitude doubling is easy to learn
    assert set(metrics["calibration"]) == {"lvh", "afib_flutter"} and metrics["calibration"]["lvh"]["a"] > 0
    assert metrics["warnings"] == [] and metrics["auroc_interval"]["method"] == "percentile bootstrap, patients resampled"
    # The input check head has no label in any signal store: untrained, reported with zero counts.
    assert INPUT_CHECK_TASK not in metrics["trained_tasks"] and metrics["val"][INPUT_CHECK_TASK]["n"] == 0

    # Thresholds: the contract object with the held-out test rates for lvh (20 + 20 val labels),
    # none for afib_flutter (14 + 14 val labels are too few for risk bands).
    lvh = metrics["thresholds"]["lvh"]
    assert list(lvh) == ["sens90", "spec90", "n_pos", "n_neg", "bands", "test"]
    assert (lvh["n_pos"], lvh["n_neg"]) == (20, 20) and sum(b["n"] for b in lvh["bands"].values()) == 40
    assert set(lvh["test"]) == {"sens90", "spec90", "n_pos", "n_neg", "bands"} and (lvh["test"]["n_pos"], lvh["test"]["n_neg"]) == (20, 20)
    assert set(lvh["test"]["sens90"]) == {"sensitivity", "specificity"}
    assert metrics["test_at_val_thresholds"] == {"lvh": {"sens90": lvh["test"]["sens90"], "spec90": lvh["test"]["spec90"]}}
    assert metrics["thresholds"]["afib_flutter"] is None and set(metrics["thresholds"]) == {"lvh", "afib_flutter"}
    if hasattr(ecgai_meta, "check_thresholds"):
        ecgai_meta.check_thresholds(lvh)

    # Per-dataset metrics for the task both stores label, and the probes.
    assert set(metrics["val_by_dataset"]) == {"lvh"} and set(metrics["val_by_dataset"]["lvh"]) == {"sa", "sb"}
    assert metrics["val_by_dataset"]["lvh"]["sa"]["n"] == 28 and metrics["test_by_dataset"]["lvh"]["sb"]["n"] == 12
    assert "auroc_lo" in metrics["test_by_dataset"]["lvh"]["sa"]
    assert set(metrics["probes"]) == {"source", "omi", "train_gap"} and metrics["probes"]["omi"] is None
    assert metrics["probes"]["source"]["tasks"] == {}  # fewer than 20 val negatives per store
    gap = metrics["probes"]["train_gap"]
    assert gap["train_rows"] == 120 and set(gap["tasks"]) == {"lvh", "afib_flutter"}
    assert gap["tasks"]["lvh"]["val"]["auroc"] == metrics["val"]["lvh"]["auroc"]

    with np.load(out / "teacher_logits.npz", allow_pickle=False) as z:
        uids, logits = z["ecg_uid"], z["logits"]
    assert logits.shape == (200, len(TASK_KEYS)) and logits.dtype == np.float32
    assert uids.tolist() == [f"sa:{i}" for i in range(140)] + [f"sb:{i}" for i in range(60)]
    assert np.isfinite(logits[:, trained]).all() and np.isnan(logits[:, ~trained]).all()
    # The file holds the EMA weights of best.pt.
    best = load_checkpoint(out / "best.pt")
    model = ECGSignalModel(len(TASK_KEYS), width=8, depth=1)
    model.load_state_dict(best["ema_state"])
    data = load_data(stores)
    direct = train_signal.predict_logits(model, data, np.array([0, 5, 150]))
    np.testing.assert_allclose(direct[:, trained], logits[[0, 5, 150]][:, trained], rtol=1e-4, atol=1e-5)
    # A complete teacher file: loading it for the same stores raises no coverage warning or error.
    aligned, _ = load_teacher_logits(out / "teacher_logits.npz", data, min_coverage=1.0)
    assert teacher_coverage(aligned, data)["overall"] == 1.0


def test_resume_continues_and_refuses_other_settings(tiny_run, tmp_path, restore_torch_threads):
    cfg_path, out = _copy_run(tiny_run, tmp_path)
    # One more epoch continues the step count and appends to the log.
    _train_signal(cfg_path, out, "epochs=3", "--resume")
    log = _log(out)
    assert [r["epoch"] for r in log] == [1, 2, 3] and log[-1]["step"] == 3 * (120 // 16)
    resumed = load_checkpoint(out / "last.pt")
    assert resumed["epoch"] == 3 and resumed["extra"]["ema_updates"] == 21

    # Another seed, batch size, list of stores or model size is another experiment: refused with
    # a plain message (not a tensor shape error from deep inside), nothing is trained.
    stores = tiny_run[2]
    assert set(train_signal.RESUME_MUST_MATCH) == {"stores", "seed", "batch_size", "width", "depth"}
    for override, word in (("seed=2", "seed"), ("batch_size=8", "batch_size"), (f"stores=[{stores[0]}]", "stores"), ("width=16", "width"), ("depth=2", "depth")):
        with pytest.raises(ValueError, match=f"cannot resume.*{word} is"):
            train_signal.main(["--config", str(cfg_path), "--set", "seed=1", f"out_dir={out}", "epochs=4", override, "--resume"])
    # Validation labels that differ from the checkpoint mean the store was rebuilt: refused as well.
    stored = load_checkpoint(out / "last.pt")["val_metrics"]
    _rewrite_checkpoint(out / "last.pt", val_metrics={**stored, "lvh": {**stored["lvh"], "n": 39, "n_pos": 19}})
    with pytest.raises(ValueError, match="validation labels changed.*lvh: 19 positives of 39"):
        _train_signal(cfg_path, out, "epochs=4", "--resume")
    assert [r["epoch"] for r in _log(out)] == [1, 2, 3] and load_checkpoint(out / "last.pt")["epoch"] == 3
    with pytest.raises(SystemExit):
        _train_signal(cfg_path, out, "--resume", "--eval-only")  # one or the other
    with pytest.raises(ValueError, match="cannot be combined"):
        train_signal.run({"stores": [str(stores[0])], "out_dir": str(out)}, resume=True, eval_only=True)


def test_resume_takes_the_best_score_from_best_checkpoint(tiny_run, tmp_path, restore_torch_threads):
    real = load_checkpoint(tiny_run[1] / "last.pt")["val_metrics"]

    # Case 1: the run was killed after last.pt and before best.pt were written, in an epoch that
    # set a new best. last.pt (epoch 2) claims a best score that best.pt (an older epoch) does
    # not hold. The better epoch must end up in best.pt; before the fix the old one was reported.
    cfg_path, out = _copy_run(tiny_run, tmp_path / "killed")
    _rewrite_checkpoint(out / "best.pt", epoch=1, val_metrics=_with_auroc(real, 0.5), extra={"val_summary": 0.5})
    _train_signal(cfg_path, out, "--resume")
    best = load_checkpoint(out / "best.pt")
    assert best["epoch"] == 2 and best["val_metrics"] == real and best["extra"]["val_summary"] == pytest.approx(summary_score(real, TASK_KEYS, best["trained_mask"]))
    for a, b in zip(best["ema_state"].values(), load_checkpoint(out / "last.pt")["ema_state"].values()):
        assert torch.equal(a, b)
    assert json.loads((out / "metrics.json").read_text())["best_epoch"] == 2

    # Case 2: killed in the very first epoch, best.pt was never written. Before the fix the run
    # ended with a missing file error after all the remaining epochs.
    cfg_path, out = _copy_run(tiny_run, tmp_path / "no_best")
    (out / "best.pt").unlink()
    _train_signal(cfg_path, out, "--resume")
    assert load_checkpoint(out / "best.pt")["epoch"] == 2 and json.loads((out / "metrics.json").read_text())["best_epoch"] == 2

    # Case 3: last.pt carries a best score that no checkpoint holds (2.0 here). The score to beat
    # is the one of best.pt, so the next good epoch becomes the new best.
    cfg_path, out = _copy_run(tiny_run, tmp_path / "stale")
    _rewrite_checkpoint(out / "best.pt", epoch=1, val_metrics=_with_auroc(real, 0.5), extra={"val_summary": 0.5})
    last = load_checkpoint(out / "last.pt")
    _rewrite_checkpoint(out / "last.pt", val_metrics=_with_auroc(real, 0.4), extra={**last["extra"], "best_score": 2.0})
    _train_signal(cfg_path, out, "epochs=3", "--resume")
    assert _log(out)[-1]["is_best"] is True and _log(out)[-1]["val_summary"] > 0.5
    assert load_checkpoint(out / "best.pt")["epoch"] == 3 and json.loads((out / "metrics.json").read_text())["best_epoch"] == 3


def test_resumed_run_repeats_an_uninterrupted_run(tiny_run, tmp_path, monkeypatch, restore_torch_threads):
    cfg_path = tiny_run[0]
    assert train_signal.resolve_config(load_config(cfg_path))["drop"] > 0  # dropout is what used to differ
    _train_signal(cfg_path, tmp_path / "whole", "epochs=3")

    # The same run, killed at the start of epoch 3 and resumed.
    original = train_signal.train_one_epoch

    def killed_in_epoch_3(*args, **kwargs):
        if args[7] == 3:  # the epoch argument
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(train_signal, "train_one_epoch", killed_in_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        _train_signal(cfg_path, tmp_path / "parts", "epochs=3")
    assert load_checkpoint(tmp_path / "parts" / "last.pt")["epoch"] == 2
    monkeypatch.setattr(train_signal, "train_one_epoch", original)
    _train_signal(cfg_path, tmp_path / "parts", "epochs=3", "--resume")

    whole, parts = load_checkpoint(tmp_path / "whole" / "last.pt"), load_checkpoint(tmp_path / "parts" / "last.pt")
    assert whole["epoch"] == parts["epoch"] == 3
    for state in ("model_state", "ema_state"):
        for name, value in whole[state].items():
            assert torch.equal(value, parts[state][name]), f"{state} {name} differs after resume"
    assert [r["train_loss"] for r in _log(tmp_path / "whole")] == [r["train_loss"] for r in _log(tmp_path / "parts")]
    assert [r["val_summary"] for r in _log(tmp_path / "whole")] == [r["val_summary"] for r in _log(tmp_path / "parts")]


def test_resume_writes_the_log_line_a_kill_swallowed(tiny_run, tmp_path, monkeypatch, restore_torch_threads):
    cfg_path = tiny_run[0]
    out = tmp_path / "run"
    real_append = train_signal.append_jsonl

    def die_at_epoch_2(path, record):
        if record["epoch"] == 2:
            raise KeyboardInterrupt  # killed after last.pt was written, before the log line
        real_append(path, record)

    monkeypatch.setattr(train_signal, "append_jsonl", die_at_epoch_2)
    with pytest.raises(KeyboardInterrupt):
        _train_signal(cfg_path, out, "epochs=3")
    monkeypatch.setattr(train_signal, "append_jsonl", real_append)
    assert [r["epoch"] for r in _log(out)] == [1] and load_checkpoint(out / "last.pt")["epoch"] == 2
    stored = load_checkpoint(out / "last.pt")["extra"]["log_record"]
    assert stored["epoch"] == 2 and math.isfinite(stored["train_loss"])

    _train_signal(cfg_path, out, "epochs=3", "--resume")
    log = _log(out)
    assert [r["epoch"] for r in log] == [1, 2, 3] and log[1] == json.loads(json.dumps(stored))
    # The numbers are those of a 3 epoch run that was never interrupted.
    _train_signal(cfg_path, tmp_path / "whole", "epochs=3")
    assert [r["train_loss"] for r in log] == [r["train_loss"] for r in _log(tmp_path / "whole")]
    assert [r["val_summary"] for r in log] == [r["val_summary"] for r in _log(tmp_path / "whole")]
    # Resuming again adds nothing: the line is written once.
    _train_signal(cfg_path, out, "epochs=3", "--resume")
    assert [r["epoch"] for r in _log(out)] == [1, 2, 3]


def _comparable(metrics):
    """metrics.json without the parts that depend on when and how fast it was computed."""
    return {k: v for k, v in metrics.items() if k not in ("created_utc", "throughput")}


def test_eval_only_recomputes_the_outputs_of_a_finished_run(tiny_run, tmp_path, restore_torch_threads):
    cfg_path, out = _copy_run(tiny_run, tmp_path)
    before = json.loads((out / "metrics.json").read_text())
    with np.load(out / "teacher_logits.npz", allow_pickle=False) as z:
        logits_before = z["logits"]
    best_bytes = (out / "best.pt").read_bytes()
    # best.pt is all that is needed. It has the format the trainer has always written: the nine
    # checkpoint keys, EMA weights, one head per task of the registry, extra = {"val_summary"}.
    best = load_checkpoint(out / "best.pt")
    assert set(best) == {"kind", "model_state", "ema_state", "config", "task_keys", "trained_mask", "epoch", "val_metrics", "extra"}
    assert set(best["extra"]) == {"val_summary"} and best["ema_state"]["head.weight"].shape[0] == len(TASK_KEYS)
    for name in ("metrics.json", "teacher_logits.npz", "last.pt", "log.jsonl"):
        (out / name).unlink()

    _train_signal(cfg_path, out, "--eval-only")
    after = json.loads((out / "metrics.json").read_text())
    assert _comparable(after) == _comparable(before)
    assert after["throughput"]["train_samples_per_s"] is None and after["epochs"] == 2  # no last.pt: epochs from best.pt
    with np.load(out / "teacher_logits.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["logits"], logits_before)
    # Nothing was trained: best.pt is untouched, and neither last.pt nor a log appeared.
    assert (out / "best.pt").read_bytes() == best_bytes
    assert not (out / "last.pt").exists() and not (out / "log.jsonl").exists()

    # With last.pt present, the training throughput and the epoch count are taken from it.
    shutil.copy(tiny_run[1] / "last.pt", out / "last.pt")
    _train_signal(cfg_path, out, "epochs=9", "--eval-only")
    again = json.loads((out / "metrics.json").read_text())
    assert again["epochs"] == 2 and again["throughput"]["train_samples_per_s"] == before["throughput"]["train_samples_per_s"]

    # A checkpoint without stored validation metrics (older or foreign) is still evaluated.
    _rewrite_checkpoint(out / "best.pt", val_metrics=None, extra={})
    _train_signal(cfg_path, out, "--eval-only")
    assert _comparable(json.loads((out / "metrics.json").read_text())) == _comparable(before)

    with pytest.raises(FileNotFoundError, match="--eval-only needs"):
        _train_signal(cfg_path, tmp_path / "nowhere", "--eval-only")
    assert not (tmp_path / "nowhere").exists()


def test_eval_only_warns_when_the_data_is_not_the_training_data(tiny_run, tmp_path, restore_torch_threads, capsys):
    cfg_path, out = _copy_run(tiny_run, tmp_path)
    stores = tiny_run[2]
    # Evaluate on store a alone: another list of stores, and other validation label counts.
    _train_signal(cfg_path, out, f"stores=[{stores[0]}]", "--eval-only")
    metrics = json.loads((out / "metrics.json").read_text())
    assert len(metrics["warnings"]) == 2
    assert "trained on the stores" in metrics["warnings"][0] and str(stores[1]) in metrics["warnings"][0]
    assert "validation labels are not the ones" in metrics["warnings"][1] and "lvh: 20 positives of 40" in metrics["warnings"][1]
    assert "WARNING" in capsys.readouterr().out
    assert metrics["n_ecgs"] == {"train": 84, "val": 28, "test": 28}
    assert metrics["thresholds"]["lvh"] is None  # 14 + 14 val labels on this store alone


def _bf16_autocast_works() -> bool:
    """Some CPU builds of PyTorch have no bfloat16 convolution at all."""
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.nn.Conv1d(1, 1, 3)(torch.zeros(1, 1, 8))
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(not _bf16_autocast_works(), reason="this PyTorch build has no bfloat16 convolution on CPU")
def test_train_signal_bf16_option(tmp_path, restore_torch_threads):
    _write_learnable_store(tmp_path / "a", "sa", 100, ["lvh"], np.random.default_rng(1))
    metrics = train_signal.run(
        {"name": "bf16", "stores": [str(tmp_path / "a")], "epochs": 2, "batch_size": 16, "lr": 3e-3, "width": 8, "depth": 1, "min_pos": 5, "torch_threads": 1, "n_boot": 20, "bf16": True, "out_dir": str(tmp_path / "run")}
    )
    assert metrics["trained_tasks"] == ["lvh"] and metrics["val"]["lvh"]["auroc"] > 0.9
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert all(math.isfinite(r["train_loss"]) for r in log)
    ckpt = load_checkpoint(tmp_path / "run" / "best.pt")
    assert all(v.dtype != torch.bfloat16 for v in ckpt["ema_state"].values())  # weights stay float32
