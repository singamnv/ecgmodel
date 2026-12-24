"""Tests for the input check refit, the report-only numbers of the export, and two scripts.

Covers scripts/refit_input_check.py (the fit, the row replacement), the report-only functions of
ecgai.train.export (input check by kind, OMI by acute MI, the new AF heads outside their
definition, exact binomial intervals), scripts/results_table.py (cut formatting, report lines)
and scripts/predict_folder.py (against the placeholder model). Everything runs on synthetic
arrays; no signal store and no trained model is needed.
"""
import csv
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from scipy.stats import binom

from ecgai.core import FS, N_SAMPLES
from ecgai.models.image_model import ECGImageModel
from ecgai.preprocess import PreprocessSpec, model_input, preprocess, to_gray
from ecgai.render import NON_ECG_KINDS, render_non_ecg, render_page, render_training_image, sample_params
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS
from ecgai.train import export
from ecgai.train.dataset import NON_ECG_STREAM, ecg_keys
from ecgai.train.metrics import operating_thresholds, thresholds_on_split

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")
SMALL = PreprocessSpec(height=96, width=128)
IDENTITY = {"a": 1.0, "b": 0.0}  # calibration that leaves the logit alone: probability = sigmoid(logit)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def refit():
    return _load_script("refit_input_check")


@pytest.fixture(scope="module")
def results_table():
    return _load_script("results_table")


@pytest.fixture(scope="module")
def predict_folder():
    return _load_script("predict_folder")


class FakeData:
    """The parts of ecgai.train.common.CombinedData the picture code reads, on synthetic signals."""

    def __init__(self, n: int = 6, splits=None, datasets=None, patients=None) -> None:
        rng = np.random.default_rng(3)
        t = np.arange(N_SAMPLES) / FS
        rate = (1.0 + np.arange(n))[:, None, None]
        self.signals = (0.8 * np.sin(2 * np.pi * rate * t)[:, :, :] * np.ones((1, 12, 1)) + rng.normal(0, 0.02, (n, 12, N_SAMPLES))).astype(np.float32)
        self.index = pd.DataFrame(
            {
                "ecg_uid": [f"x:{i}" for i in range(n)],
                "dataset": datasets if datasets is not None else ["x"] * n,
                "patient_uid": patients if patients is not None else [f"x:p{i}" for i in range(n)],
                "split": splits if splits is not None else ["val"] * n,
            }
        )
        self.task_keys = list(TASK_KEYS)
        self.labels = np.full((n, len(TASK_KEYS)), NAN, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.index)

    def signal_mv(self, i: int) -> np.ndarray:
        return self.signals[int(i)]

    def split_indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.index["split"].to_numpy() == split)


# ---- refit script: the fit --------------------------------------------------------------------


def _two_clouds(rng, n_pos=300, n_neg=900, d=12, gap=2.0):
    """Features [n, d] with very different scales per column; positives are shifted along a hidden direction."""
    scale = rng.uniform(0.01, 50.0, d)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)].astype(int)
    z = rng.normal(size=(n_pos + n_neg, d)) + gap * (2 * y[:, None] - 1) * direction
    return (z * scale + 100.0 * scale).astype(np.float32), y


def test_fit_logistic_separates_and_folds_the_scaling(refit):
    rng = np.random.default_rng(0)
    x, y = _two_clouds(rng)
    weight, bias = refit.fit_logistic(x, y, c=0.1)
    assert weight.shape == (12,) and weight.dtype == np.float64 and np.isfinite(weight).all() and np.isfinite(bias)
    logit = x.astype(np.float64) @ weight + bias
    assert np.mean((logit > 0) == (y == 1)) > 0.97
    # Balanced classes: with three times as many negatives the cut at zero is still fair to both.
    assert np.mean(logit[y == 1] > 0) > 0.95 and np.mean(logit[y == 0] < 0) > 0.95

    # fold_scaling: weights for standardized features give the same logit on raw features.
    mean, sd = x.astype(np.float64).mean(axis=0), x.astype(np.float64).std(axis=0)
    coef, intercept = rng.normal(size=12), 0.7
    folded_weight, folded_bias = refit.fold_scaling(coef, intercept, mean, sd)
    np.testing.assert_allclose(x.astype(np.float64) @ folded_weight + folded_bias, ((x - mean) / sd) @ coef + intercept, rtol=1e-9, atol=1e-9)

    # The penalty acts on the standardized weights: a stronger penalty gives a smaller logit spread.
    strong, _ = refit.fit_logistic(x, y, c=1e-4)
    weak, _ = refit.fit_logistic(x, y, c=10.0)
    assert np.linalg.norm(strong * sd) < 0.2 * np.linalg.norm(weak * sd)
    # The minimum of the stated objective: the gradient with respect to the standardized weights is zero.
    z, sign, c = (x - mean) / sd, 2.0 * y - 1.0, 0.1
    sample = np.where(y == 1, len(y) / (2.0 * (y == 1).sum()), len(y) / (2.0 * (y == 0).sum()))
    coef = weight * sd
    slope = -sign * sample / (1.0 + np.exp(sign * (z @ coef + (bias + weight @ mean))))
    assert np.abs(c * (z.T @ slope) + coef).max() < 1e-2 and abs(slope.sum()) < 1e-2

    # A column that never varies gets no weight and breaks nothing.
    flat = np.c_[x, np.full(len(x), 5.0)]
    flat_weight, _ = refit.fit_logistic(flat, y, c=0.1)
    assert flat_weight[-1] == 0.0 and np.isfinite(flat_weight).all()
    with pytest.raises(ValueError, match="positives"):
        refit.fit_logistic(x, np.ones(len(x)), c=0.1)
    with pytest.raises(ValueError, match="one label per row"):
        refit.fit_logistic(x, y[:-1], c=0.1)
    with pytest.raises(ValueError, match="positive"):
        refit.fit_logistic(x, y, c=0.0)


def test_rates_at_cut_lets_99_percent_of_upright_pages_pass(refit):
    kinds = np.array(["upright"] * 200 + ["turned_180"] * 100 + ["non_ecg"] * 50)
    logit = np.r_[np.arange(200, dtype=float), np.full(60, -5.0), np.full(40, 50.0), np.full(50, -9.0)]
    rates = refit.rates_at_cut(logit, kinds)
    # 200 upright pages: two may fail, so the cut is the third lowest upright logit.
    assert rates["cut"] == 2.0 and rates["n_upright"] == 200 and rates["upright_pass_rate"] == 0.99
    assert rates["reject"]["turned_180"] == {"n": 100, "n_rejected": 60, "reject_rate": 0.6}
    assert rates["reject"]["non_ecg"] == {"n": 50, "n_rejected": 50, "reject_rate": 1.0}
    assert rates["worst_reject_rate"] == 0.6 and rates["mean_reject_rate"] == pytest.approx(0.8)
    # A given cut is used as it is.
    fixed = refit.rates_at_cut(logit, kinds, cut=100.0)
    assert fixed["upright_pass_rate"] == 0.5 and fixed["reject"]["turned_180"]["n_rejected"] == 100
    # Fewer than 100 upright pages: none may fail.
    assert refit.rates_at_cut(np.r_[3.0, 1.0, 2.0, 0.0], np.array(["upright"] * 3 + ["non_ecg"]))["upright_pass_rate"] == 1.0
    with pytest.raises(ValueError, match="no upright"):
        refit.rates_at_cut(np.zeros(3), np.array(["non_ecg"] * 3))


def test_picture_weights_and_weighted_fit(refit):
    kinds = np.array(["upright"] * 10 + ["turned_90"] * 20 + ["non_ecg"] * 20)
    plain = refit.picture_weights(kinds)
    assert plain.sum() == pytest.approx(50.0) and plain[:10].sum() == pytest.approx(25.0) and plain[10:].sum() == pytest.approx(25.0)
    assert np.allclose(plain[10:30], plain[30:])  # every negative counts once
    heavy = refit.picture_weights(kinds, non_ecg_weight=4.0)
    assert heavy[:10].sum() == pytest.approx(25.0) and heavy[10:].sum() == pytest.approx(25.0)  # the classes stay balanced
    assert heavy[30] == pytest.approx(4.0 * heavy[10])
    # Two-ECG pictures can count less, or not at all.
    mixed = np.array(["upright"] * 10 + ["turned_90"] * 10 + ["two_ecg_stacked"] * 10 + ["two_ecg_side_by_side"] * 10)
    light = refit.picture_weights(mixed, two_ecg_weight=0.5)
    assert light[20] == pytest.approx(0.5 * light[10]) and light[30] == light[20] and light[10:].sum() == pytest.approx(20.0)
    without = refit.picture_weights(mixed, two_ecg_weight=0.0)
    assert (without[20:] == 0.0).all() and without[10:20].sum() == pytest.approx(20.0) and without[:10].sum() == pytest.approx(20.0)
    with pytest.raises(ValueError, match="not be negative"):
        refit.picture_weights(mixed, two_ecg_weight=-1.0)
    with pytest.raises(ValueError, match="upright pages and negatives"):
        refit.picture_weights(np.array(["non_ecg"] * 3))
    with pytest.raises(ValueError, match="positive"):
        refit.picture_weights(kinds, non_ecg_weight=0.0)

    # The default of fit_logistic is the plain picture weights; a weight of zero removes a picture.
    rng = np.random.default_rng(4)
    x, y = _two_clouds(rng, n_pos=100, n_neg=300, d=6, gap=1.0)
    kinds = np.where(y == 1, "upright", np.where(np.arange(len(y)) % 2 == 0, "turned_90", "non_ecg"))
    default = refit.fit_logistic(x, y, 0.1)
    weighted = refit.fit_logistic(x, y, 0.1, refit.picture_weights(kinds))
    np.testing.assert_allclose(weighted[0], default[0], rtol=1e-6, atol=1e-9)
    keep = np.arange(len(y)) % 5 != 0
    zeroed = refit.fit_logistic(x, y, 0.1, np.where(keep, refit.picture_weights(kinds), 0.0))
    # Two kinds of negatives that lie in different directions from the upright pages: more weight
    # on the non-ECG pictures turns the separating direction towards them.
    plane = np.r_[rng.normal(0.0, 1.0, (300, 2)), rng.normal(0.0, 1.0, (300, 2)) + [-3.0, 0.0], rng.normal(0.0, 1.0, (300, 2)) + [0.0, -3.0]]
    plane_kinds = np.array(["upright"] * 300 + ["turned_90"] * 300 + ["non_ecg"] * 300)
    plane_y = (plane_kinds == "upright").astype(int)
    even, _ = refit.fit_logistic(plane, plane_y, 1.0, refit.picture_weights(plane_kinds))
    tilted, tilted_bias = refit.fit_logistic(plane, plane_y, 1.0, refit.picture_weights(plane_kinds, 8.0))
    assert even[0] > 0 and even[1] > 0 and tilted[1] / tilted[0] > 1.5 * even[1] / even[0]
    rates_even = refit.rates_at_cut(plane @ even, plane_kinds)["reject"]
    rates_tilted = refit.rates_at_cut(plane @ tilted + tilted_bias, plane_kinds)["reject"]
    assert rates_tilted["non_ecg"]["reject_rate"] > rates_even["non_ecg"]["reject_rate"] and rates_tilted["turned_90"]["reject_rate"] < rates_even["turned_90"]["reject_rate"]
    assert np.isfinite(zeroed[0]).all() and not np.allclose(zeroed[0], default[0])
    with pytest.raises(ValueError, match="one number per picture"):
        refit.fit_logistic(x, y, 0.1, np.ones(3))
    with pytest.raises(ValueError, match="none negative"):
        refit.fit_logistic(x, y, 0.1, -np.ones(len(y)))


def test_choose_settings_scores_the_held_out_pictures(refit):
    rng = np.random.default_rng(1)
    x, y = _two_clouds(rng, n_pos=200, n_neg=600, d=8, gap=3.0)
    kinds = np.where(y == 1, "upright", np.where(np.arange(len(y)) % 2 == 0, "turned_90", "non_ecg"))
    held = np.arange(len(y)) % 3 == 0
    c, non_ecg_weight, tried = refit.choose_settings(x[~held], kinds[~held], x[held], kinds[held], c_grid=(1.0, 0.001, 0.03), weight_grid=(2.0, 1.0))
    # Every candidate is tried once, in a fixed order, and scored on the held-out pictures only.
    assert [(r["non_ecg_weight"], r["c"]) for r in tried] == [(1.0, 0.001), (1.0, 0.03), (1.0, 1.0), (2.0, 0.001), (2.0, 0.03), (2.0, 1.0)]
    assert all(r["n_upright"] == int((held & (y == 1)).sum()) and set(r["reject"]) == {"turned_90", "non_ecg"} for r in tried)
    top = max(tried, key=lambda r: (round(r["worst_reject_rate"], 6), round(r["mean_reject_rate"], 6), -abs(r["non_ecg_weight"] - 1.0), -r["c"]))
    assert (c, non_ecg_weight) == (top["c"], top["non_ecg_weight"]) and top["worst_reject_rate"] > 0.8
    assert all(r["score"] == [r["worst_reject_rate"], pytest.approx(r["mean_reject_rate"])] for r in tried)
    # A result is what fit_logistic and rates_at_cut give for that candidate.
    weight, bias = refit.fit_logistic(x[~held], y[~held], 0.03, refit.picture_weights(kinds[~held], 2.0))
    rates = refit.rates_at_cut(x[held].astype(np.float64) @ weight + bias, kinds[held])
    assert {k: v for k, v in tried[4].items() if k != "score"} == {"c": 0.03, "non_ecg_weight": 2.0, **rates}
    # Two-ECG pictures that are left out of the fit do not count for the choice either.
    two = np.where(kinds == "non_ecg", "two_ecg_stacked", kinds)
    scrambled = x.copy()
    scrambled[two == "two_ecg_stacked"] = x[two == "upright"][rng.integers(0, 200, int((two == "two_ecg_stacked").sum()))]  # two-ECG pictures that look like pages
    _, _, left_out = refit.choose_settings(scrambled[~held], two[~held], scrambled[held], two[held], c_grid=(0.03,), weight_grid=(1.0,), two_ecg_weight=0.0)
    assert left_out[0]["worst_reject_rate"] < 0.2 and left_out[0]["score"][0] == left_out[0]["reject"]["turned_90"]["reject_rate"] > 0.8
    # Other held-out pictures change the scores, not the candidates.
    other = refit.choose_settings(x[~held], kinds[~held], x[held][::2], kinds[held][::2], c_grid=(0.03,), weight_grid=(2.0,))[2][0]
    assert other["n_upright"] < tried[4]["n_upright"] and other["c"] == 0.03


def test_patient_holdout_and_train_sample(refit):
    patients = np.array([f"p{i // 3}" for i in range(300)])  # 100 patients with 3 ECGs each
    out = refit.patient_holdout(patients, 0.2, seed=0)
    assert out.sum() == 60 and len(set(patients[out]) & set(patients[~out])) == 0
    assert np.array_equal(out, refit.patient_holdout(patients, 0.2, seed=0)) and not np.array_equal(out, refit.patient_holdout(patients, 0.2, seed=1))
    with pytest.raises(ValueError, match="two patients"):
        refit.patient_holdout(np.array(["p"] * 5), 0.2, seed=0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        refit.patient_holdout(patients, 1.0, seed=0)

    # Only train rows, the same number from every dataset, shuffled.
    n = 120
    data = FakeData(n, splits=["train", "val", "test"] * 40, datasets=["a"] * 90 + ["b"] * 30)
    rows = refit.sample_train_rows(data, 16, seed=0)
    assert len(rows) == 16 and len(set(rows.tolist())) == 16
    assert (data.index["split"].to_numpy()[rows] == "train").all()
    assert sorted(data.index["dataset"].to_numpy()[rows].tolist()) == ["a"] * 8 + ["b"] * 8
    assert rows.tolist() != sorted(rows.tolist()) and np.array_equal(rows, refit.sample_train_rows(data, 16, seed=0))
    # A dataset with fewer train ECGs than its share gives all it has (10 of "b" are train rows).
    many = refit.sample_train_rows(data, 60, seed=0)
    assert (data.index["dataset"].to_numpy()[many] == "b").sum() == 10 and (data.index["dataset"].to_numpy()[many] == "a").sum() == 30
    assert refit.picture_kinds(2) == ("upright", "turned_90", "turned_180", "turned_270", "two_ecg_stacked", "two_ecg_side_by_side", "non_ecg", "non_ecg")
    with pytest.raises(ValueError, match="at least one"):
        refit.picture_kinds(0)


# ---- refit script: the row replacement --------------------------------------------------------


def test_replace_head_row_changes_one_row_only(refit):
    torch.manual_seed(0)
    model = ECGImageModel("test_resnet", n_tasks=5).eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    before = {k: v.clone() for k, v in state.items()}
    row = np.linspace(-1.0, 1.0, model.feature_dim)
    new = refit.replace_head_row(state, 3, row, 0.25)

    # The input is untouched, and so is everything but row 3 of the head.
    assert all(torch.equal(state[k], before[k]) for k in state)
    assert list(new) == list(state)
    assert all(new[k] is state[k] for k in state if k not in ("head.weight", "head.bias"))
    others = [0, 1, 2, 4]
    assert torch.equal(new["head.weight"][others], before["head.weight"][others]) and torch.equal(new["head.bias"][others], before["head.bias"][others])
    np.testing.assert_allclose(new["head.weight"][3].numpy(), row, rtol=1e-6)
    assert new["head.bias"][3].item() == 0.25 and new["head.weight"].dtype == before["head.weight"].dtype
    refit.assert_only_row_changed(before, new, 3)

    # The model with the new row gives the same logits for every other head, bit for bit.
    x = torch.randn(6, 1, 64, 96)
    refitted = ECGImageModel("test_resnet", n_tasks=5).eval()
    refitted.load_state_dict(new)
    with torch.inference_mode():
        old_logits, new_logits, features = model(x), refitted(x), model.features(x)
    assert torch.equal(old_logits[:, others], new_logits[:, others]) and not torch.equal(old_logits[:, 3], new_logits[:, 3])
    np.testing.assert_allclose(new_logits[:, 3].numpy(), features.numpy() @ row.astype(np.float32) + 0.25, rtol=1e-4, atol=1e-5)

    # The check notices a change anywhere else.
    with pytest.raises(AssertionError, match="outside row 3"):
        refit.assert_only_row_changed(before, refit.replace_head_row(new, 1, row, 0.0), 3)
    tampered = dict(new)
    name = next(k for k in new if k not in ("head.weight", "head.bias") and new[k].is_floating_point())
    tampered[name] = new[name] + 1.0
    with pytest.raises(AssertionError, match=name):
        refit.assert_only_row_changed(before, tampered, 3)
    with pytest.raises(ValueError, match="no row 5"):
        refit.replace_head_row(state, 5, row, 0.0)
    with pytest.raises(ValueError, match="weights"):
        refit.replace_head_row(state, 3, row[:-1], 0.0)
    with pytest.raises(ValueError, match="not finite"):
        refit.replace_head_row(state, 3, np.full(model.feature_dim, np.inf), 0.0)


def test_extract_cache_is_tied_to_the_checkpoint(refit, tmp_path):
    data, rows, kinds = FakeData(3), np.array([0, 2]), ("upright", "turned_180")
    torch.manual_seed(0)
    model_a = ECGImageModel("test_resnet", n_tasks=len(TASK_KEYS)).eval()
    torch.manual_seed(1)
    model_b = ECGImageModel("test_resnet", n_tasks=len(TASK_KEYS)).eval()
    lines: list[str] = []
    common = dict(batch_size=4, workers=0, cache=tmp_path, tag="t", log=lines.append)
    first = refit.extract(model_a, data, rows, SMALL, "clean", kinds, 0, source="a", **common)
    assert first.shape == (2, 2, model_a.feature_dim) and first.dtype == np.float32 and (tmp_path / "t.npz").exists()
    assert len(lines) == 1 and "4 pictures of 2 ECGs" in lines[0]
    # The same source, ECGs, pictures and seed: read from the file, the model is not run.
    assert np.array_equal(refit.extract(model_b, data, rows, SMALL, "clean", kinds, 0, source="a", **common), first) and "read from" in lines[-1]
    # Another checkpoint: the file is not used, the features are extracted again and replace it.
    other = refit.extract(model_b, data, rows, SMALL, "clean", kinds, 0, source="b", **common)
    assert not np.array_equal(other, first) and "extracting again" in lines[-2] and "4 pictures of 2 ECGs" in lines[-1]
    assert np.array_equal(refit.extract(model_a, data, rows, SMALL, "clean", kinds, 0, source="b", **common), other) and "read from" in lines[-1]
    # A file without a source (an earlier version of the script) is not trusted.
    with np.load(tmp_path / "t.npz") as saved:
        legacy = {name: saved[name] for name in saved.files if name != "source"}
    np.savez(tmp_path / "t.npz", **legacy)
    assert np.array_equal(refit.extract(model_a, data, rows, SMALL, "clean", kinds, 0, source="b", **common), first) and "extracting again" in lines[-2]
    # Other ECGs, another seed or other kinds: extracted again as well.
    for changed in (dict(rows=np.array([0, 1])), dict(seed=5), dict(kinds=("upright",))):
        args = {"rows": rows, "seed": 0, "kinds": kinds, **changed}
        refit.extract(model_a, data, args["rows"], SMALL, "clean", args["kinds"], args["seed"], source="b", **common)
        assert "extracting again" in lines[-2], changed
    # Without a cache folder nothing is written.
    plain = refit.extract(model_a, data, rows, SMALL, "clean", kinds, 0, batch_size=4, workers=0, cache=None, tag="u", log=lines.append, source="a")
    assert np.array_equal(plain, first) and not (tmp_path / "u.npz").exists()


# ---- export: pictures that must not pass ------------------------------------------------------


def test_non_ecg_kind_names_the_picture_that_is_drawn():
    sig = FakeData(1).signal_mv(0)
    seen = set()
    for seed in range(40):
        kind = export.non_ecg_kind(np.random.default_rng([seed, 5, NON_ECG_STREAM]))
        assert kind in NON_ECG_KINDS
        seen.add(kind)
        if seed < 12:  # the picture drawn without naming a kind is the picture of that kind
            free = render_non_ecg(np.random.default_rng([seed, 5, NON_ECG_STREAM]), "clean", min_long_side=128, sig_mv=sig)
            named = render_non_ecg(np.random.default_rng([seed, 5, NON_ECG_STREAM]), "clean", min_long_side=128, sig_mv=sig, kind=kind)
            assert np.array_equal(free, named), kind
    assert len(seen) >= 6


def test_two_ecg_picture_layouts():
    data = FakeData(2)
    a, b = data.signal_mv(0), data.signal_mv(1)
    page = render_page(a, sample_params(np.random.default_rng(0), "clean"), np.random.default_rng(1))
    ratio = page.shape[0] / page.shape[1]
    stacked = export.two_ecg_picture(a, b, np.random.default_rng(7), "clean", "stacked", min_long_side=128)
    side = export.two_ecg_picture(a, b, np.random.default_rng(7), "clean", "side_by_side", min_long_side=128)
    assert stacked.dtype == np.uint8 and stacked.ndim == 3 and stacked.shape[2] == 3 and side.shape[2] == 3
    # Two pages above each other are about twice as tall for their width, two side by side half as tall.
    assert 1.8 * ratio < stacked.shape[0] / stacked.shape[1] < 2.3 * ratio
    assert 0.43 * ratio < side.shape[0] / side.shape[1] < 0.56 * ratio
    assert max(stacked.shape[:2]) >= 128 and max(side.shape[:2]) >= 128
    assert np.array_equal(stacked, export.two_ecg_picture(a, b, np.random.default_rng(7), "clean", "stacked", min_long_side=128))
    assert not np.array_equal(stacked, export.two_ecg_picture(b, a, np.random.default_rng(7), "clean", "stacked", min_long_side=128))
    # The two halves show different recordings.
    half = stacked.shape[0] // 2
    top, bottom = stacked[: half - 10], stacked[-(half - 10):]
    assert top.shape == bottom.shape and not np.array_equal(top, bottom)
    photo = export.two_ecg_picture(a, b, np.random.default_rng(7), "eval_photo", "stacked", min_long_side=128)
    assert photo.dtype == np.uint8 and photo.shape[2] == 3
    with pytest.raises(ValueError, match="layout"):
        export.two_ecg_picture(a, b, np.random.default_rng(7), "clean", "diagonal")
    with pytest.raises(ValueError, match="profile"):
        export.two_ecg_picture(a, b, np.random.default_rng(7), "sketch", "stacked")


def test_input_check_pictures_items_and_predictions():
    data = FakeData(4)
    rows = np.array([2, 0, 3])
    kinds = export.PICTURE_KINDS + ("non_ecg",)
    pictures = export.InputCheckPictures(data, rows, SMALL, "clean", kinds)
    assert len(pictures) == 3 and pictures.min_long_side == 128 and pictures.partners.tolist() == [0, 3, 2]
    images, row = pictures[0]
    assert row == 2 and images.shape == (len(kinds), 1, 96, 128) and images.dtype == torch.float32
    by_kind = dict(zip(kinds[:7], images.numpy()))

    # The upright picture is the evaluation page of the ECG, preprocessed as the app does it.
    key = int(ecg_keys(np.array(["x:2"]))[0])
    page = to_gray(render_training_image(data.signal_mv(2), np.random.default_rng([0, key]), "clean", min_long_side=128))
    np.testing.assert_array_equal(by_kind["upright"], preprocess(page, SMALL)[0])
    # A turned picture is that page turned before preprocessing, as the Rotate button turns it.
    for degrees in (90, 180, 270):
        np.testing.assert_array_equal(by_kind[f"turned_{degrees}"], model_input(page, SMALL, rotate=degrees).tensor[0])
        assert not np.array_equal(by_kind[f"turned_{degrees}"], by_kind["upright"])
    # A two-ECG picture shows this ECG and its partner (row 0 here), drawn by two_ecg_picture.
    for layout, name in enumerate(export.TWO_ECG_LAYOUTS):
        both = export.two_ecg_picture(data.signal_mv(2), data.signal_mv(0), np.random.default_rng([0, key, export.TWO_ECG_STREAM, layout]), "clean", name, min_long_side=128)
        np.testing.assert_array_equal(by_kind[f"two_ecg_{name}"], model_input(both, SMALL).tensor[0])
    # Half a turn of a page is the letterboxed page upside down (the padding is symmetric here).
    np.testing.assert_allclose(by_kind["turned_180"], by_kind["upright"][:, ::-1, ::-1], atol=0.05)
    # The two non-ECG pictures of one ECG differ, and so do the two layouts.
    assert not np.array_equal(images[6].numpy(), images[7].numpy()) and not np.array_equal(by_kind["two_ecg_stacked"], by_kind["two_ecg_side_by_side"])
    # Pictures are a pure function of the seed and the ECG.
    again, _ = export.InputCheckPictures(data, np.array([2]), SMALL, "clean", kinds, partners=np.array([0]))[0]
    assert torch.equal(images, again)
    other_seed, _ = export.InputCheckPictures(data, rows, SMALL, "clean", kinds, seed=5)[0]
    assert not torch.equal(images[4:], other_seed[4:])  # other two-ECG and non-ECG pictures (a clean page has no random part)
    photo_a, _ = export.InputCheckPictures(data, rows, SMALL, "eval_photo", ("upright",))[0]
    photo_b, _ = export.InputCheckPictures(data, rows, SMALL, "eval_photo", ("upright",), seed=5)[0]
    assert not torch.equal(photo_a, photo_b) and not torch.equal(photo_a[0], images[0])
    # One profile per row.
    mixed = export.InputCheckPictures(data, rows, SMALL, ["clean", "eval_photo", "clean"], ("upright",))
    assert torch.equal(mixed[0][0][0], images[0]) and mixed[1][0].shape == (1, 1, 96, 128)

    torch.manual_seed(0)
    model = ECGImageModel("test_resnet", n_tasks=len(TASK_KEYS)).eval()
    small = export.InputCheckPictures(data, rows, SMALL, "clean", ("upright", "turned_180", "two_ecg_stacked"))
    logits = export.predict_pictures(model, small, batch_size=4)
    features = export.predict_pictures(model, small, batch_size=4, features=True)
    assert logits.shape == (3, 3, len(TASK_KEYS)) and features.shape == (3, 3, model.feature_dim) and logits.dtype == np.float32
    with torch.inference_mode():
        direct = model(small[1][0]).numpy()
        head = model.head(torch.from_numpy(features.reshape(-1, model.feature_dim))).numpy().reshape(logits.shape)
    np.testing.assert_allclose(logits[1], direct, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(logits, head, rtol=1e-4, atol=1e-5)  # the head is one linear layer on the features
    column = TASK_KEYS.index(INPUT_CHECK_TASK)
    wrong = export.wrong_picture_logits(model, data, rows, SMALL, "clean", column, batch_size=8)
    assert set(wrong) == {"turned_90", "turned_180", "turned_270", "two_ecg_stacked", "two_ecg_side_by_side"}
    assert all(v.shape == (3,) for v in wrong.values())
    np.testing.assert_allclose(wrong["turned_180"], logits[:, 1, column], rtol=1e-4, atol=1e-5)
    assert export.predict_pictures(model, export.InputCheckPictures(data, np.zeros(0, dtype=int), SMALL, "clean", ("upright",))).shape == (0, 1, len(TASK_KEYS))

    with pytest.raises(ValueError, match="kinds"):
        export.InputCheckPictures(data, rows, SMALL, "clean", ("upright", "sideways"))
    with pytest.raises(ValueError, match="profile"):
        export.InputCheckPictures(data, rows, SMALL, ["clean", "clean"], ("upright",))
    with pytest.raises(ValueError, match="outside"):
        export.InputCheckPictures(data, np.array([9]), SMALL, "clean", ("upright",))
    with pytest.raises(ValueError, match="partners"):
        export.InputCheckPictures(data, rows, SMALL, "clean", ("upright",), partners=np.array([0]))


def test_input_check_by_kind_counts_every_picture_once():
    # Probability = sigmoid(logit); threshold 0.5 rejects a picture with a negative logit.
    non_ecg = {"clean": np.array([-3.0, -2.0, 4.0, -1.0]), "photo": np.array([-5.0, 6.0])}
    kinds = {"clean": np.array(["text_page", "eeg", "eeg", "text_page"]), "photo": np.array(["eeg", "rhythm_strip"])}
    wrong = {
        "clean": {"turned_90": np.array([-1.0, -1.0]), "turned_180": np.array([2.0, -1.0]), "turned_270": np.array([-4.0, -4.0]), "two_ecg_stacked": np.array([3.0, 3.0]), "two_ecg_side_by_side": np.array([-2.0, 1.0])},
        "photo": {"turned_90": np.array([-1.0, 5.0]), "turned_180": np.array([2.0, 2.0]), "turned_270": np.array([-4.0, -4.0]), "two_ecg_stacked": np.array([-3.0, 3.0]), "two_ecg_side_by_side": np.array([-2.0, -1.0])},
    }
    out = export.input_check_by_kind(non_ecg, kinds, wrong, IDENTITY, 0.5)
    assert set(out) == {"non_ecg", "non_ecg_all", "turned", "two_ecg"} and tuple(out["non_ecg"]) == NON_ECG_KINDS
    assert out["non_ecg"]["text_page"] == {"n": 2, "n_rejected": 2, "reject_rate": 1.0}
    assert out["non_ecg"]["eeg"] == {"n": 3, "n_rejected": 2, "reject_rate": pytest.approx(2 / 3)}
    assert out["non_ecg"]["rhythm_strip"] == {"n": 1, "n_rejected": 0, "reject_rate": 0.0}
    assert out["non_ecg"]["blobs"] == {"n": 0, "n_rejected": 0, "reject_rate": None}
    # The kinds add up to the pictures behind the block's non_ecg_reject_rate.
    assert out["non_ecg_all"] == {"n": 6, "n_rejected": 4, "reject_rate": pytest.approx(4 / 6)}
    assert sum(r["n"] for r in out["non_ecg"].values()) == 6 and sum(r["n_rejected"] for r in out["non_ecg"].values()) == 4
    rates = export.input_check_rates(np.zeros(0), np.concatenate(list(non_ecg.values())), IDENTITY, 0.5)
    assert rates["non_ecg_reject_rate"] == out["non_ecg_all"]["reject_rate"]

    assert tuple(out["turned"]) == ("turned_90", "turned_180", "turned_270") and tuple(out["two_ecg"]) == ("two_ecg_stacked", "two_ecg_side_by_side")
    assert {k: out["turned"]["turned_90"][k] for k in ("n", "n_rejected", "reject_rate")} == {"n": 4, "n_rejected": 3, "reject_rate": 0.75}
    assert out["turned"]["turned_90"]["by_rendering"] == {"clean": {"n": 2, "n_rejected": 2, "reject_rate": 1.0}, "photo": {"n": 2, "n_rejected": 1, "reject_rate": 0.5}}
    assert out["turned"]["turned_180"]["reject_rate"] == 0.25 and out["turned"]["turned_270"]["reject_rate"] == 1.0
    assert out["two_ecg"]["two_ecg_stacked"]["n_rejected"] == 1 and out["two_ecg"]["two_ecg_side_by_side"]["reject_rate"] == 0.75
    # A higher threshold rejects more.
    assert export.input_check_by_kind(non_ecg, kinds, wrong, IDENTITY, 0.999)["turned"]["turned_180"]["reject_rate"] == 1.0
    assert export.reject_rate(np.zeros(0), IDENTITY, 0.5) == {"n": 0, "n_rejected": 0, "reject_rate": None}
    json.dumps(out, allow_nan=False)

    with pytest.raises(ValueError, match="unknown kinds"):
        export.input_check_by_kind(non_ecg, {**kinds, "photo": np.array(["eeg", "selfie"])}, wrong, IDENTITY, 0.5)
    with pytest.raises(ValueError, match="kinds"):
        export.input_check_by_kind(non_ecg, {**kinds, "photo": np.array(["eeg"])}, wrong, IDENTITY, 0.5)


def test_fit_input_check_stays_above_the_turned_pages():
    rng = np.random.default_rng(2)
    val_pages, val_non = rng.normal(8.0, 1.0, 1000), rng.normal(-8.0, 1.0, 600)
    test_pages, test_non = rng.normal(8.0, 1.0, 500), rng.normal(-8.0, 1.0, 300)
    turned = {"turned_90": rng.normal(-6.0, 1.0, 400), "turned_180": rng.normal(2.0, 1.0, 400)}  # upside down pages score near the pages
    plain_calibration, plain_block, plain_val = export.fit_input_check(val_pages, val_non, test_pages, test_non)
    calibration, block, val_rates = export.fit_input_check(val_pages, val_non, test_pages, test_non, val_other_negatives=turned)

    # The calibration and the meaning of the block do not change: pages against non-ECG images.
    assert calibration == plain_calibration and set(block) == set(plain_block) == {"task", "threshold", "ecg_pass_rate", "non_ecg_reject_rate", "n_ecg", "n_non_ecg"}
    assert block["n_ecg"] == 500 and block["n_non_ecg"] == 300 and val_rates["n_ecg"] == 1000 and val_rates["n_non_ecg"] == 600
    assert val_rates["ecg_pass_rate"] >= 0.99 and block["non_ecg_reject_rate"] == 1.0
    # The threshold moved up: it now rejects 99% of every kind of turned validation page.
    assert block["threshold"] > plain_block["threshold"]
    assert export.reject_rate(turned["turned_180"], plain_calibration, plain_block["threshold"])["reject_rate"] < 0.5
    for logits in turned.values():
        assert export.reject_rate(logits, calibration, block["threshold"])["reject_rate"] >= 0.99
    # It sits in the middle between the pages' cut and the worst group of negatives.
    prob = lambda z: 1.0 / (1.0 + np.exp(-(calibration["a"] * z + calibration["b"])))  # noqa: E731
    pages = np.sort(prob(val_pages))
    page_cut = (pages[9] + pages[10]) / 2.0
    assert block["threshold"] == pytest.approx((page_cut + np.quantile(prob(turned["turned_180"]), 0.99)) / 2.0)

    # Turned pages that overlap the upright pages cannot be rejected without losing pages: the
    # threshold falls back to the cut that lets 99% of the validation pages pass.
    _, overlap_block, overlap_val = export.fit_input_check(val_pages, val_non, test_pages, test_non, val_other_negatives={"turned_180": rng.normal(8.0, 1.0, 400)})
    assert overlap_block["threshold"] == pytest.approx(page_cut) and overlap_val["ecg_pass_rate"] == 0.99
    # Empty groups are ignored.
    _, empty_block, _ = export.fit_input_check(val_pages, val_non, test_pages, test_non, val_other_negatives={"turned_90": np.zeros(0)})
    assert empty_block == plain_block


# ---- export: report-only numbers --------------------------------------------------------------


def test_binomial_interval_is_the_exact_interval():
    # The numbers of the OMI head of the shipped model.
    assert export.binomial_interval(3, 489) == pytest.approx((0.00127, 0.01782), abs=5e-5)
    assert export.binomial_interval(84, 87) == pytest.approx((0.9025, 0.9928), abs=5e-5)
    assert export.binomial_interval(74, 82) == pytest.approx((0.8168, 0.9569), abs=5e-5)
    assert export.binomial_interval(8, 449) == pytest.approx((0.0077, 0.0348), abs=5e-5)
    # The definition: at each bound the observed count is as extreme as 2.5% of the draws.
    for k, n in ((3, 489), (84, 87), (1, 5), (17, 40)):
        lo, hi = export.binomial_interval(k, n)
        assert lo < k / n < hi
        assert binom.sf(k - 1, n, lo) == pytest.approx(0.025, rel=1e-6) and binom.cdf(k, n, hi) == pytest.approx(0.025, rel=1e-6)
    assert export.binomial_interval(0, 20)[0] == 0.0 and export.binomial_interval(0, 20)[1] == pytest.approx(1 - 0.025 ** (1 / 20))
    assert export.binomial_interval(20, 20)[1] == 1.0 and export.binomial_interval(20, 20)[0] == pytest.approx(0.025 ** (1 / 20))
    assert export.binomial_interval(0, 0) == (None, None)
    narrow, wide = export.binomial_interval(5, 50, level=0.8), export.binomial_interval(5, 50, level=0.99)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]
    for k, n in ((-1, 5), (6, 5), (1, -1)):
        with pytest.raises(ValueError, match="between 0 and n"):
            export.binomial_interval(k, n)
    with pytest.raises(ValueError, match="level"):
        export.binomial_interval(1, 5, level=1.0)
    assert export.share_with_interval(3, 489) == {"k": 3, "n": 489, "share": 3 / 489, "lo": pytest.approx(0.00127, abs=5e-5), "hi": pytest.approx(0.01782, abs=5e-5)}
    assert export.share_with_interval(0, 0) == {"k": 0, "n": 0, "share": None, "lo": None, "hi": None}


def test_low_cut_intervals_read_the_counts_of_the_thresholds():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60), np.zeros(540)]
    prob = np.clip(np.r_[rng.beta(4, 3, 60), rng.beta(1.5, 8, 540)], 0.001, 0.999)
    thresholds = operating_thresholds(y, prob)
    y_test = np.r_[np.ones(40), np.zeros(360)]
    prob_test = np.clip(np.r_[rng.beta(4, 3, 40), rng.beta(1.5, 8, 360)], 0.001, 0.999)
    thresholds["test"] = thresholds_on_split(y_test, prob_test, thresholds)
    out = export.low_cut_intervals(thresholds)
    low_cut = min(thresholds["sens90"]["threshold"], thresholds["spec90"]["threshold"])
    for split, labels, p in (("val", y, prob), ("test", y_test, prob_test)):
        below = p < low_cut
        sens, share = out[split]["sensitivity_at_low_cut"], out[split]["low_band_positive_share"]
        assert (sens["k"], sens["n"]) == (int(((labels == 1) & ~below).sum()), int((labels == 1).sum()))
        assert (share["k"], share["n"]) == (int(((labels == 1) & below).sum()), int(below.sum()))
        assert (sens["lo"], sens["hi"]) == export.binomial_interval(sens["k"], sens["n"]) and sens["lo"] < sens["share"] < sens["hi"]
        assert (share["lo"], share["hi"]) == export.binomial_interval(share["k"], share["n"])
    json.dumps(out, allow_nan=False)
    assert export.low_cut_intervals(None) is None
    without_test = {k: v for k, v in thresholds.items() if k != "test"}
    assert export.low_cut_intervals(without_test)["test"] is None and export.low_cut_intervals(without_test)["val"] == out["val"]


def test_omi_by_acute_mi_on_known_scores():
    # 12 cohort ECGs with both labels, 2 with an acute MI label only, 1 ECG of another dataset.
    #            OMI (all with acute MI)   acute MI without OMI     no acute MI                    unlabeled OMI    other
    omi = np.array([1, 1, 1, 1,             0, 0, 0, 0,              0, 0, 0, 0,                    NAN, NAN,        NAN])
    acute = np.array([1, 1, 1, 1,           1, 1, 1, 1,              0, 0, 0, 0,                    1, 0,            NAN])
    score = np.array([4.0, 3.0, 1.0, 0.5,   3.5, 2.0, 0.0, -1.0,     -2.0, -3.0, 0.7, -4.0,         9.0, 9.0,        9.0])
    patients = np.array([f"p{i}" for i in range(15)])
    out = export.omi_by_acute_mi(omi, acute, score, patients, n_boot=50)
    assert (out["n"], out["n_omi"], out["n_acute_mi"], out["n_omi_without_acute_mi"]) == (12, 4, 8, 0)
    # Within acute MI: 4 OMI against 4 others; 11 of the 16 pairs are ordered correctly.
    within = out["within_acute_mi"]
    assert (within["n"], within["n_pos"]) == (8, 4) and within["auroc"] == pytest.approx(11 / 16)
    # Against no acute MI: 4 OMI against 4 ECGs without acute MI; 15 of 16 pairs.
    against = out["against_no_acute_mi"]
    assert (against["n"], against["n_pos"]) == (8, 4) and against["auroc"] == pytest.approx(15 / 16)
    assert within["auroc_lo"] <= within["auroc"] <= within["auroc_hi"] and against["auroc_lo"] <= against["auroc"] <= against["auroc_hi"]
    assert out["bands"] is None
    # The same seed gives the same intervals; no resamples, no interval.
    assert export.omi_by_acute_mi(omi, acute, score, patients, n_boot=50) == out
    assert export.omi_by_acute_mi(omi, acute, score, patients, n_boot=0)["within_acute_mi"]["auroc_lo"] is None

    # Bands: probabilities of one image per ECG against the two cuts of the OMI head.
    prob = 1.0 / (1.0 + np.exp(-score))
    thresholds = {"sens90": {"threshold": 0.4}, "spec90": {"threshold": 0.9}}
    bands = export.omi_by_acute_mi(omi, acute, score, patients, band_prob=prob, thresholds=thresholds, n_boot=0)["bands"]
    assert bands == {
        "low": {"n": 4, "n_omi": 0, "n_acute_mi": 1},  # scores -1.0, -2.0, -3.0, -4.0
        "intermediate": {"n": 5, "n_omi": 2, "n_acute_mi": 4},  # scores 1.0, 0.5, 2.0, 0.0, 0.7
        "high": {"n": 3, "n_omi": 2, "n_acute_mi": 3},  # scores 4.0, 3.0, 3.5
    }
    assert sum(b["n"] for b in bands.values()) == out["n"] and sum(b["n_omi"] for b in bands.values()) == out["n_omi"]
    # An OMI without an acute MI diagnosis is counted, and stays out of the first comparison.
    odd = export.omi_by_acute_mi(np.r_[omi, 1.0], np.r_[acute, 0.0], np.r_[score, 5.0], n_boot=0)
    assert odd["n_omi_without_acute_mi"] == 1 and odd["within_acute_mi"]["n"] == 8 and odd["against_no_acute_mi"]["n_pos"] == 5
    # Nothing to say without ECGs that carry both labels.
    assert export.omi_by_acute_mi(np.full(3, NAN), np.array([1.0, 0.0, 1.0]), np.zeros(3)) is None
    # One class only: counts are reported, the AUROC is not defined.
    alone = export.omi_by_acute_mi(np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([0.1, 0.2]), n_boot=20)
    assert alone["within_acute_mi"] == {"auroc": None, "auroc_lo": None, "auroc_hi": None, "n": 2, "n_pos": 2}
    with pytest.raises(ValueError, match="one entry per ECG"):
        export.omi_by_acute_mi(omi, acute[:-1], score)


def test_af_outside_definition_counts_the_high_band():
    keys = ["af_risk_1y", "af_risk_5y", "afib_flutter", "paced", "lvh"]
    labels = np.array(
        [
            # 1y   5y   afib paced lvh
            [NAN, NAN, 1.0, 0.0, 0.0],
            [NAN, NAN, 1.0, 0.0, 1.0],
            [NAN, NAN, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, NAN, NAN, 0.0],
        ]
    )
    clean = np.zeros((6, 5))
    clean[:, 0] = [2.0, 0.0, 3.0, 1.0, 5.0, 5.0]  # af_risk_1y logits; the second ECG is in the intermediate band (probability 0.5)
    clean[:, 1] = [2.0, 2.0, 2.0, -3.0, 5.0, 5.0]  # af_risk_5y logits
    photo = clean.copy()
    photo[1, 0] = 4.0
    calibrations = [IDENTITY, IDENTITY, IDENTITY, IDENTITY, IDENTITY]
    cuts = {"sens90": {"threshold": 0.2}, "spec90": {"threshold": 0.6}}  # high band: logit of about 0.41 or more
    thresholds = [cuts, cuts, None, None, None]
    out = export.af_outside_definition(labels, {"clean": clean, "photo": photo}, calibrations, thresholds, keys, [True] * 5)
    assert set(out) == {"afib_flutter", "paced"} and set(out["afib_flutter"]) == {"af_risk_1y", "af_risk_5y"}
    one_year = out["afib_flutter"]["af_risk_1y"]
    assert one_year["clean"] == {"n": 3, "n_high": 2, "high_share": pytest.approx(2 / 3), "median_probability": pytest.approx(1 / (1 + np.exp(-2.0)))}
    assert one_year["photo"]["n_high"] == 3 and one_year["photo"]["high_share"] == 1.0
    assert out["afib_flutter"]["af_risk_5y"]["clean"]["n_high"] == 3
    assert out["paced"]["af_risk_1y"]["clean"]["n"] == 2 and out["paced"]["af_risk_1y"]["clean"]["n_high"] == 2
    assert out["paced"]["af_risk_5y"]["clean"]["n_high"] == 1 and out["paced"]["af_risk_5y"]["clean"]["high_share"] == 0.5
    json.dumps(out, allow_nan=False)
    # A head without thresholds has no high band; a head that was not trained is left out.
    no_bands = export.af_outside_definition(labels, {"clean": clean}, calibrations, [None] * 5, keys, [True] * 5)
    assert no_bands["paced"]["af_risk_1y"]["clean"]["n_high"] is None and no_bands["paced"]["af_risk_1y"]["clean"]["high_share"] is None
    assert set(export.af_outside_definition(labels, {"clean": clean}, calibrations, thresholds, keys, [False, True, True, True, True])["paced"]) == {"af_risk_5y"}
    assert export.af_outside_definition(labels, {"clean": clean}, calibrations, thresholds, keys, [False] * 5) == {}
    assert export.af_outside_definition(labels[:, [0, 1, 4]], {"clean": clean[:, [0, 1, 4]]}, [IDENTITY] * 3, [cuts, cuts, None], ["af_risk_1y", "af_risk_5y", "lvh"], [True] * 3) == {}
    assert export.high_band_share(np.zeros(0), IDENTITY, cuts) == {"n": 0, "n_high": 0, "high_share": None, "median_probability": None}


def _report_with_every_block() -> dict:
    rate = lambda k, n: {"n": n, "n_rejected": k, "reject_rate": k / n if n else None}  # noqa: E731
    wrong = lambda k: {**rate(k, 1000), "by_rendering": {"clean": rate(k // 2, 500), "photo": rate(k - k // 2, 500)}}  # noqa: E731
    kinds = {
        "non_ecg": {kind: rate(0, 0) for kind in NON_ECG_KINDS} | {"eeg": rate(150, 160), "text_page": rate(120, 120)},
        "non_ecg_all": rate(270, 280),
        "turned": {"turned_90": wrong(1000), "turned_180": wrong(998), "turned_270": wrong(1000)},
        "two_ecg": {"two_ecg_stacked": wrong(990), "two_ecg_side_by_side": wrong(985)},
    }
    auroc = lambda a, lo, hi, n, pos: {"auroc": a, "auroc_lo": lo, "auroc_hi": hi, "n": n, "n_pos": pos}  # noqa: E731
    omi_split = {
        "n": 793, "n_omi": 87, "n_acute_mi": 190, "n_omi_without_acute_mi": 0,
        "within_acute_mi": auroc(0.7503, 0.6853, 0.8143, 190, 87), "against_no_acute_mi": auroc(0.9518, 0.9336, 0.9681, 690, 87),
        "bands": {"low": {"n": 489, "n_omi": 3, "n_acute_mi": 30}, "intermediate": {"n": 188, "n_omi": 26, "n_acute_mi": 71}, "high": {"n": 116, "n_omi": 58, "n_acute_mi": 89}},
    }
    probe = {
        "groups": {
            "ptbxl_presumptive_negative": {"n": 1493, "median_probability": 0.0057, "band_share": {"low": 1421 / 1493, "intermediate": 69 / 1493, "high": 3 / 1493}},
            "ptbxl_acute_mi_pattern": {"n": 14, "median_probability": 0.2347, "band_share": {"low": 3 / 14, "intermediate": 4 / 14, "high": 7 / 14}},
            "reference_negative": {"n": 706, "median_probability": 0.0224, "band_share": None},
        },
        "flags": ["presumptive negatives are separated from the reference"],
    }
    high = lambda k, n: {"n": n, "n_high": k, "high_share": k / n, "median_probability": 0.2}  # noqa: E731
    outside = {"afib_flutter": {"af_risk_1y": {"clean": high(339, 361), "photo": high(336, 361)}, "af_risk_5y": {"clean": high(342, 361), "photo": high(339, 361)}}, "paced": {"af_risk_1y": {"clean": high(27, 28), "photo": high(24, 28)}}}
    interval = lambda k, n: export.share_with_interval(k, n)  # noqa: E731
    return {
        "input_check_report": {"by_kind": {"val": kinds, "test": kinds, "n_ecgs_turned_and_two_ecg": {"val": 500, "test": 500}, "renderings": ["clean", "photo"], "how_to_read": "..."}},
        "omi_by_acute_mi": {"task": "omi", "cohort": "chongqing", "rendering": "clean", "val": None, "test": omi_split},
        "probes": {"probes": {"omi": probe, "omi_photo": None, "omi_test": probe, "omi_photo_test": None}},
        "af_outside_definition": {"how_to_read": "...", "val": {}, "test": outside},
        "low_cut_intervals": {
            "method": "exact binomial (Clopper-Pearson), two-sided 95%",
            "tasks": {"omi": {"val": {"sensitivity_at_low_cut": interval(74, 82), "low_band_positive_share": interval(8, 449)}, "test": {"sensitivity_at_low_cut": interval(84, 87), "low_band_positive_share": interval(3, 489)}}},
        },
    }


def test_extra_report_lines_of_the_export_log():
    lines = export.extra_report_lines(_report_with_every_block())
    text = "\n".join(lines)
    assert "input check, test, pictures with ECG traces that must not pass (500 ECGs, clean and photo rendering): turned_90 100.0% of 1000 rejected, turned_180 99.8% of 1000 rejected" in text
    assert "two_ecg_side_by_side 98.5% of 1000 rejected" in text
    assert "input check, val, non-ECG images rejected by kind: eeg 93.8% of 160, text_page 100.0% of 120; all 96.4% of 280" in text
    assert "OMI by acute MI, test, clean pages: within acute MI AUROC 0.750 [0.685, 0.814] (n 190, 87 OMI); against no acute MI 0.952 [0.934, 0.968] (n 690, 87 OMI)" in text
    assert "bands (ECGs, OMI, any acute MI): low 489, 3, 30, intermediate 188, 26, 71, high 116, 58, 89" in text
    assert "OMI probe on the test split, clean rendering (bands low / intermediate / high):" in text and "ptbxl_acute_mi_pattern n=14 median p 0.235, bands 3 / 4 / 7" in text
    assert "new AF heads on ECGs labeled afib_flutter, test, share in the high band: af_risk_1y clean 339 of 361 (93.9%), photo 336 of 361 (93.1%); af_risk_5y clean 342 of 361 (94.7%)" in text
    assert "new AF heads on ECGs labeled paced, test, share in the high band: af_risk_1y clean 27 of 28 (96.4%), photo 24 of 28 (85.7%)" in text
    # A head without thresholds (a small export) has no high band to count.
    no_bands = {"af_outside_definition": {"val": {}, "test": {"paced": {"af_risk_1y": {"clean": {"n": 3, "n_high": None, "high_share": None, "median_probability": 0.1}}}}}}
    assert export.extra_report_lines(no_bands) == ["new AF heads on ECGs labeled paced, test, share in the high band: af_risk_1y has no risk bands"]
    assert "exact 95% intervals, omi, test: sensitivity at the low cut 84 of 87 (96.6%, 90.3% to 99.3%); positives in the low band 3 of 489 (0.6%, 0.1% to 1.8%)" in text
    assert "exact 95% intervals, omi, val: sensitivity at the low cut 74 of 82 (90.2%, 81.7% to 95.7%); positives in the low band 8 of 449 (1.8%, 0.8% to 3.5%)" in text
    assert sum("OMI by acute MI" in line for line in lines) == 1  # the validation part is None here
    assert "\u2014" not in text and "\u2013" not in text
    # A report without these blocks (an export without the heads, or an older file) prints nothing.
    assert export.extra_report_lines({}) == []
    assert export.extra_report_lines({"input_check_report": None, "omi_by_acute_mi": None, "probes": None, "af_outside_definition": None, "low_cut_intervals": {"tasks": {}}}) == []


# ---- scripts/results_table.py -----------------------------------------------------------------


def test_results_table_cut_formatting(results_table):
    cut, pair = results_table.cut, results_table.cut_pair
    assert (cut(0.1544), cut(0.05), cut(0.0042), cut(0.5)) == ("15%", "5.0%", "0.42%", "50%")
    # Two cuts that would print the same get one more decimal each (the ischemic ST-T head).
    assert pair(0.1544, 0.1549) == ("15.4%", "15.5%")
    assert pair(0.0211, 0.0213) == ("2.11%", "2.13%") and pair(0.00421, 0.00424) == ("0.421%", "0.424%")
    # Still the same with one more decimal: keep adding, up to four.
    assert pair(0.15441, 0.15444) == ("15.441%", "15.444%")
    assert pair(0.154400001, 0.154400002) == ("15.4400%", "15.4400%")
    # Cuts that already differ, and equal cuts, print as before.
    assert pair(0.02, 0.31) == ("2.0%", "31%") and pair(0.098, 0.102) == ("9.8%", "10%") and pair(0.2, 0.2) == ("20%", "20%")


def test_results_table_report_lines(results_table):
    meta = {"tasks": [{"key": "omi", "name": "Occlusion MI (OMI)"}, {"key": "af_risk_1y", "name": "New AF within 1 year"}, {"key": "af_risk_5y", "name": "New AF within 5 years"}]}
    lines = results_table.report_lines(_report_with_every_block(), meta)
    text = "\n".join(lines)
    assert "- Test, ECG pages that must not pass (500 ECGs): turned by 90 degrees 1,000 of 1,000 (100.0%); turned by 180 degrees 998 of 1,000 (99.8%); turned by 270 degrees 1,000 of 1,000 (100.0%); two ECGs, one above the other 990 of 1,000 (99.0%); two ECGs side by side 985 of 1,000 (98.5%)." in lines
    assert "- Validation, generated non-ECG pictures by kind: eeg 150 of 160 (93.8%); text page 120 of 120 (100.0%); all kinds 270 of 280 (96.4%)." in lines
    assert (
        "- Test: OMI against other ECGs with acute MI 0.750 (0.685 to 0.814) (190 ECGs, 87 OMI); OMI against ECGs without acute MI 0.952 (0.934 to 0.968) (690 ECGs, 87 OMI). "
        "OMI bands: low 489 ECGs with 3 OMI and 30 with any acute MI; intermediate 188 ECGs with 26 OMI and 71 with any acute MI; high 116 ECGs with 58 OMI and 89 with any acute MI."
    ) in lines
    assert "- Test, clean: PTB-XL ECGs taken as negative n 1,493, median 0.01, bands 1,421 / 69 / 3; PTB-XL ECGs with an acute MI pattern n 14, median 0.23, bands 3 / 4 / 7; angiography cohort ECGs without OMI n 706, median 0.02." in lines
    assert "- ECGs in atrial fibrillation or flutter, test: New AF within 1 year: 339 of 361 (93.9%) clean, 336 of 361 (93.1%) photo; New AF within 5 years: 342 of 361 (94.7%) clean, 339 of 361 (93.9%) photo." in lines
    assert "- Paced ECGs, test: New AF within 1 year: 27 of 28 (96.4%) clean, 24 of 28 (85.7%) photo." in lines
    no_bands = {"af_outside_definition": {"val": {}, "test": {"paced": {"af_risk_1y": {"clean": {"n": 3, "n_high": None, "high_share": None, "median_probability": 0.1}}}}}}
    assert "- Paced ECGs, test: New AF within 1 year: no risk bands." in results_table.report_lines(no_bands, meta)
    assert "- Occlusion MI (OMI), test: sensitivity 84 of 87, 96.6% (90.3% to 99.3%); positives in the low band 3 of 489, 0.6% (0.1% to 1.8%)." in lines
    assert "- Occlusion MI (OMI), validation: sensitivity 74 of 82, 90.2% (81.7% to 95.7%); positives in the low band 8 of 449, 1.8% (0.8% to 3.5%)." in lines
    assert "\u2014" not in text and "\u2013" not in text and "None" not in text and "nan" not in text
    # A report of an older export names what it does not have.
    old = results_table.report_lines({"input_check_report": {"kept": True}, "probes": {"probes": {"omi": _report_with_every_block()["probes"]["probes"]["omi"]}}}, meta)
    assert old[0] == "Input check by kind of picture: not in this report." and "OMI among ECGs with an acute MI diagnosis: not in this report." in old
    assert "- Test: not in this report." in old and "Exact intervals at the low cut: not in this report." in old
    assert "New AF heads on ECGs in atrial fibrillation and on paced ECGs: not in this report." in old


def test_results_table_prints_the_report_only_on_request(results_table, tmp_path, capsys):
    _load_script("make_dummy_model").build_dummy(tmp_path)
    results_table.main(["--model-dir", str(tmp_path)])
    plain = capsys.readouterr().out
    assert plain.count("| Prediction |") == 2 and "Input check: passes" in plain and "not in this report" not in plain
    (tmp_path / "report.json").write_text(json.dumps(_report_with_every_block()))
    results_table.main(["--model-dir", str(tmp_path), "--report", str(tmp_path / "report.json")])
    with_report = capsys.readouterr().out
    assert with_report.startswith(plain) and "turned by 180 degrees 998 of 1,000 (99.8%)" in with_report[len(plain):]
    assert "\u2014" not in with_report and "\u2013" not in with_report


# ---- scripts/predict_folder.py ----------------------------------------------------------------


def _png(gray: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, format="PNG")
    return buffer.getvalue()


def test_predict_folder_on_the_placeholder_model(predict_folder, tmp_path, capsys):
    model_dir, folder = tmp_path / "model", tmp_path / "pictures"
    _load_script("make_dummy_model").build_dummy(model_dir)
    folder.mkdir()
    rng = np.random.default_rng(0)
    # The placeholder input check passes a bright picture and flags a dark one (make_dummy_model).
    paper = np.full((300, 420), 245, dtype=np.uint8)
    paper[40:260:20, 20:400] = 60
    (folder / "a_paper.png").write_bytes(_png(paper))
    (folder / "b_dark.png").write_bytes(_png(rng.integers(20, 60, size=(300, 420), dtype=np.uint8)))
    (folder / "c_white.png").write_bytes(_png(np.full((300, 420), 255, dtype=np.uint8)))
    (folder / "d_broken.jpg").write_bytes(b"this is not a picture")
    (folder / "notes.txt").write_text("not an image, skipped")
    (folder / "sub").mkdir()

    assert [p.name for p in predict_folder.image_files(folder)] == ["a_paper.png", "b_dark.png", "c_white.png", "d_broken.jpg"]
    assert predict_folder.main([str(folder), "--model-dir", str(model_dir), "--csv", str(tmp_path / "out" / "rows.csv"), "--top", "2"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("model: dummy-untrained") and "4 image file(s)" in printed[0]
    assert printed[1].startswith("a_paper.png") and " usable " in printed[1] and "[" not in printed[1] and printed[1].count("%") == 2
    assert printed[2].startswith("b_dark.png") and "not an ECG page" in printed[2] and printed[2].rstrip().endswith("]")
    assert printed[3].startswith("c_white.png") and " blank " in printed[3]
    assert printed[4].startswith("d_broken.jpg") and "not read: not a supported image" in printed[4]
    assert printed[5].endswith("rows.csv (4 rows)")

    meta, session = predict_folder.load_model(model_dir)
    with open(tmp_path / "out" / "rows.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    shown = predict_folder.shown_keys(meta)
    assert list(rows[0]) == predict_folder.csv_columns(meta) == ["file", "status", "usable", "blank", "ecg_page", "ecg_page_probability", "does_not_apply"] + [c for key in shown for c in (key, f"{key}_band")]
    assert [r["file"] for r in rows] == ["a_paper.png", "b_dark.png", "c_white.png", "d_broken.jpg"]
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "not read: not a supported image"]
    assert [r["usable"] for r in rows] == ["True", "False", "False", ""] and [r["blank"] for r in rows[:3]] == ["False", "False", "True"]
    assert rows[3][shown[0]] == "" and INPUT_CHECK_TASK not in shown and all(not key.startswith("aux_") for key in shown)

    # The same numbers as the server gives for the same bytes.
    from ecgai.serve import app as serve_app

    data = (folder / "a_paper.png").read_bytes()
    response = predict_folder.predict_bytes(data, meta, session)
    served = serve_app.Predictor(model_dir).predict(data)
    assert response["input"] == served["input"]
    assert [(p["key"], p["probability"], p["band"]) for p in response["predictions"]] == [(p["key"], p["probability"], p["band"]) for p in served["predictions"]]
    assert float(rows[0][shown[0]]) == pytest.approx(response["predictions"][0]["probability"], abs=1e-6)
    assert rows[0]["ecg_page_probability"] == str(response["input"]["ecg_page_probability"])
    # The size limits are the limits of the server.
    assert predict_folder.MAX_FILE_BYTES == serve_app.MAX_UPLOAD_BYTES and predict_folder.MAX_PIXELS == serve_app.MAX_PIXELS

    # Turning the picture first is the rotate argument of the preprocessing.
    turned = predict_folder.predict_bytes(data, meta, session, rotate=90)
    assert turned["predictions"][0]["probability"] != response["predictions"][0]["probability"]
    with pytest.raises(ValueError, match="rotate"):
        predict_folder.predict_bytes(data, meta, session, rotate=45)
    with pytest.raises(ValueError, match="empty"):
        predict_folder.predict_bytes(b"", meta, session)
    huge = io.BytesIO()
    Image.new("1", (9000, 7000)).save(huge, format="PNG")  # 63 megapixels in a few kilobytes
    with pytest.raises(ValueError, match="60 megapixels"):
        predict_folder.predict_bytes(huge.getvalue(), meta, session)

    # A line marks an estimate that does not apply, and brackets what an unusable picture gives.
    fake = {
        "input": {"blank": False, "ecg_page": True, "ecg_page_probability": 0.9912, "usable": True},
        "predictions": [
            {"key": "afib_flutter", "probability": 0.96, "band": "high", "applies": True},
            {"key": "af_risk_5y", "probability": 0.66, "band": "high", "applies": False},
            {"key": "lvh", "probability": 0.02, "band": None},
        ],
    }
    line = predict_folder.summary_line("page.png", fake, top=2)
    assert line.endswith("usable          page p 0.991 | afib_flutter 96% high, af_risk_5y 66% high (does not apply)")
    assert predict_folder.csv_row("page.png", fake)["does_not_apply"] == "af_risk_5y" and predict_folder.csv_row("page.png", fake)["lvh_band"] == ""
    fake["input"].update(ecg_page=False, usable=False)
    assert predict_folder.summary_line("page.png", fake, top=1).endswith("not an ECG page page p 0.991 | [afib_flutter 96% high]")

    # Problems are reported without a traceback.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert predict_folder.main([str(empty), "--model-dir", str(model_dir)]) == 1
    assert predict_folder.main([str(tmp_path / "missing"), "--model-dir", str(model_dir)]) == 2
    assert predict_folder.main([str(folder), "--model-dir", str(empty)]) == 2
    errors = capsys.readouterr().err
    assert "no image files" in errors and "is not a folder" in errors and "make_dummy_model" in errors
