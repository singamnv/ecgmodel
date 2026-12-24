"""Tests for the shared training utilities, the signal model, and the signal trainer."""
import json
import math
import pickle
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
from ecgai.tasks import TASK_KEYS, task_index
from ecgai.train import train_signal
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
    weight_decay_groups,
)
from ecgai.train.losses import kd_bce_with_logits, masked_bce_with_logits
from ecgai.train.metrics import (
    _weighted_auroc,
    binary_metrics,
    bootstrap_auroc_ci,
    evaluate_tasks,
    operating_thresholds,
    summary_score,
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


def test_operating_thresholds_toy_case():
    pos = [0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.1]
    neg = [0.02, 0.05, 0.1, 0.2, 0.25, 0.3, 0.32, 0.42, 0.62, 0.85]
    y = np.array([1.0] * 10 + [0.0] * 10 + [NAN])
    prob = np.array(pos + neg + [0.99])
    out = operating_thresholds(y, prob)
    # 9 of 10 positives must be caught: the 9th largest positive score is 0.35.
    assert out["sens90"] == {"threshold": 0.35, "sensitivity": 0.9, "specificity": 0.7}
    # 9 of 10 negatives must lie strictly below: the first observed score above 0.62 is 0.7.
    assert out["spec90"] == {"threshold": 0.7, "sensitivity": 0.3, "specificity": 0.9}
    assert operating_thresholds(np.array([1.0, 1.0, NAN]), np.array([0.2, 0.4, 0.1])) is None


def test_operating_thresholds_are_extremal_on_random_data():
    rng = np.random.default_rng(4)
    for trial in range(20):
        n = int(rng.integers(15, 200))
        y = (rng.random(n) < 0.3).astype(float)
        y[:2] = [0.0, 1.0]
        prob = np.round(1 / (1 + np.exp(-(rng.normal(size=n) + 1.5 * y))), 2 if trial % 2 else 6)
        out = operating_thresholds(y, prob)
        candidates = np.unique(prob)
        sens = np.array([np.mean(prob[y == 1] >= t) for t in candidates])
        spec = np.array([np.mean(prob[y == 0] < t) for t in candidates])
        ok_sens = sens >= 0.9 - 1e-12
        assert out["sens90"]["threshold"] == candidates[ok_sens].max()
        assert out["sens90"]["sensitivity"] >= 0.9 - 1e-12
        ok_spec = spec >= 0.9 - 1e-12
        if ok_spec.any():
            assert out["spec90"]["threshold"] == candidates[ok_spec].min()
        else:
            assert out["spec90"]["threshold"] > candidates.max()
        assert out["spec90"]["specificity"] >= 0.9 - 1e-12


def test_operating_thresholds_with_ties_at_the_top():
    # Half of the negatives share the maximum score: no observed threshold reaches 90% specificity.
    y = np.array([0.0] * 10 + [1.0] * 4)
    prob = np.array([1.0] * 5 + [0.1] * 5 + [1.0] * 4)
    out = operating_thresholds(y, prob)
    assert out["spec90"]["threshold"] > 1.0 and math.isfinite(out["spec90"]["threshold"])
    assert out["spec90"]["specificity"] == 1.0 and out["spec90"]["sensitivity"] == 0.0
    assert out["sens90"]["threshold"] == 1.0 and out["sens90"]["sensitivity"] == 1.0


def test_summary_score_uses_trainable_non_aux_tasks():
    keys = ("lvh", "omi", "aux_male", "rbbb", "amyloid")
    metrics = {"lvh": {"auroc": 0.8}, "omi": {"auroc": 0.6}, "aux_male": {"auroc": 0.99}, "rbbb": {"auroc": None}, "amyloid": {"auroc": 0.1}}
    # aux_male is auxiliary, rbbb has no defined AUROC, amyloid is not trainable.
    assert summary_score(metrics, keys, [True, True, True, True, False]) == pytest.approx(0.7)
    assert summary_score(metrics, keys, [False, False, True, True, False]) == 0.0
    with pytest.raises(ValueError):
        summary_score(metrics, keys, [True])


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
    aligned, mask = load_teacher_logits(path, data)
    assert aligned.shape == (78, n_tasks) and mask.tolist() == trained.tolist()
    assert np.isnan(aligned[:48]).all()  # store a is not in the file
    assert np.isnan(aligned[:, ~trained]).all()  # untrained tasks never look like predictions
    np.testing.assert_array_equal(aligned[48:][:, trained], logits[::-1][:, trained])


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
    assert isinstance(cfg["lr"], float) and cfg["stores"] == ["data/processed/ptbxl"]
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


def test_train_signal_end_to_end_and_resume(tmp_path, restore_torch_threads):
    rng = np.random.default_rng(0)
    _write_learnable_store(tmp_path / "a", "sa", 100, ["lvh", "afib_flutter"], rng)
    _write_learnable_store(tmp_path / "b", "sb", 60, ["lvh"], rng)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"name: tiny\nstores: [{tmp_path / 'a'}, {tmp_path / 'b'}]\nepochs: 2\nbatch_size: 16\nlr: 3e-3\n"
        f"width: 8\ndepth: 1\nmin_pos: 5\ntorch_threads: 1\nn_boot: 20\nout_dir: {tmp_path / 'run'}\n"
    )
    out = tmp_path / "run"
    train_signal.main(["--config", str(cfg_path), "--set", "seed=1"])

    for name in ("log.jsonl", "last.pt", "best.pt", "metrics.json", "teacher_logits.npz"):
        assert (out / name).exists(), name
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2] and log[-1]["step"] == 2 * (96 // 16)
    assert set(log[0]["val_auroc"]) == {"lvh", "afib_flutter"}
    assert log[0]["train_samples_per_s"] > 0 and math.isfinite(log[0]["train_loss"])

    last = load_checkpoint(out / "last.pt")
    assert last["kind"] == "signal" and last["epoch"] == 2 and last["task_keys"] == list(TASK_KEYS)
    trained = np.array(last["trained_mask"])
    assert {k for k, m in zip(TASK_KEYS, trained) if m} == {"lvh", "afib_flutter"}
    assert last["config"]["seed"] == 1 and set(last["val_metrics"]) == set(TASK_KEYS)

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["trained_tasks"] == ["lvh", "afib_flutter"] and metrics["best_epoch"] in (1, 2)
    assert metrics["test"]["lvh"]["n"] == 20 + 12 and "auroc_lo" in metrics["test"]["lvh"]
    assert metrics["val"]["lvh"]["auroc"] > 0.9  # amplitude doubling is easy to learn
    assert set(metrics["calibration"]) == {"lvh", "afib_flutter"} and metrics["calibration"]["lvh"]["a"] > 0
    assert set(metrics["thresholds"]["lvh"]) == {"sens90", "spec90"}

    with np.load(out / "teacher_logits.npz", allow_pickle=False) as z:
        uids, logits = z["ecg_uid"], z["logits"]
    assert logits.shape == (160, len(TASK_KEYS)) and logits.dtype == np.float32
    assert uids.tolist() == [f"sa:{i}" for i in range(100)] + [f"sb:{i}" for i in range(60)]
    assert np.isfinite(logits[:, trained]).all() and np.isnan(logits[:, ~trained]).all()
    # The file holds the EMA weights of best.pt.
    best = load_checkpoint(out / "best.pt")
    model = ECGSignalModel(len(TASK_KEYS), width=8, depth=1)
    model.load_state_dict(best["ema_state"])
    data = load_data([tmp_path / "a", tmp_path / "b"])
    direct = train_signal.predict_logits(model, data, np.array([0, 5, 130]))
    np.testing.assert_allclose(direct[:, trained], logits[[0, 5, 130]][:, trained], rtol=1e-4, atol=1e-5)

    # Resume: one more epoch continues the step count and appends to the log.
    train_signal.main(["--config", str(cfg_path), "--set", "seed=1", "epochs=3", "--resume"])
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2, 3] and log[-1]["step"] == 3 * (96 // 16)
    resumed = load_checkpoint(out / "last.pt")
    assert resumed["epoch"] == 3 and resumed["extra"]["ema_updates"] == 18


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
