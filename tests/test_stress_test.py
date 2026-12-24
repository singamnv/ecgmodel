"""Tests for scripts/stress_test.py: the picture changes, the summary numbers and the outputs.

All tests but the last one need no data and no trained model: pages are drawn from made-up
signals, numbers are made up, and one run uses a made-up data folder with the placeholder
model of scripts/make_dummy_model.py. The last test runs the script on the real data with
web/model and is skipped when either is missing.
"""
import importlib.util
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

from ecgai.core import N_SAMPLES
from ecgai.meta import ModelMeta, TaskMeta
from ecgai.preprocess import PreprocessSpec, model_input, model_input_from_bytes
from ecgai.render import RenderParams, render_page

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")

# The experiments of the first run of this test (scratch scripts of a review). Their names must stay.
SOURCE_NAMES = (
    "baseline rot5 rot10 rot15 rot20 rot30 rot90 rot180 tilt30_top tilt30_right tilt45_top hires2160 down1200 down800 "
    "down500 down300 jpeg30 screenshot50 screenshot25 pad_white25 portrait_desk portrait_white crop_right25 "
    "crop_bottom25 crop_left15 crop_right50 dark_render dark_invert blue_nogrid red_nogrid pinkgrid_faint photocopy "
    "gain10_nopulse gain5_pulse gain5_nopulse gain20_pulse gain20_nopulse speed50_pulse speed50_nopulse limb6_3x2 "
    "limb6_6x1 stacked moire monitor_photo glare_v1v3 finger_corner"
).split()
NEW_NAMES = ("rot270", "tilt10", "pad_white50", "pad_white72", "two_ecg_side_by_side", "crop_left50", "crop_top50")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


st = _load_script("stress_test")


def _signal(seed: int) -> np.ndarray:
    """A made-up 12 lead signal in millivolts, [12, 2500]."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES) / 250.0
    rows = [0.5 * np.sin(2 * np.pi * (1.0 + 0.07 * k + 0.1 * seed) * t) + 0.03 * rng.standard_normal(N_SAMPLES) for k in range(12)]
    return np.stack(rows).astype(np.float32)


SIG, OTHER = _signal(1), _signal(2)


def _rng_for(i: int):
    return lambda name: np.random.default_rng([st.SEED, 0, i, sum(name.encode())])


def _draw(i: int = 0) -> dict:
    """Every picture of the made-up ECG number i."""
    return {name: make() for name, make in st.make_pictures(SIG, OTHER, i, _rng_for(i)).items()}


def _pixels(picture) -> np.ndarray:
    if isinstance(picture, (bytes, bytearray)):
        return np.asarray(Image.open(io.BytesIO(picture)).convert("RGB"))
    return picture


@pytest.fixture(scope="module")
def drawn() -> dict:
    return _draw(0)


@pytest.fixture(scope="module")
def base() -> np.ndarray:
    return st.page(SIG)


# ---- the list of experiments -------------------------------------------------------------------


def test_experiment_names_and_descriptions():
    names = list(st.EXPERIMENTS)
    assert list(st.make_pictures(SIG, OTHER, 0, _rng_for(0))) == names
    assert names[0] == "baseline" and len(names) == len(set(names)) == 53
    assert set(names) == set(SOURCE_NAMES) | set(NEW_NAMES)
    assert set(st.SECOND_EXPERIMENTS) <= set(names) and st.SECOND_EXPERIMENTS[0] == "baseline"
    assert set(st.TWO_ECG_EXPERIMENTS) == {"stacked", "two_ecg_side_by_side"}
    for text in st.EXPERIMENTS.values():
        assert text and "\n" not in text and "|" not in text and text.isascii() and len(text) <= 32, text


def test_parse_only_keeps_the_report_order_and_the_baseline():
    assert st.parse_only("") == list(st.EXPERIMENTS)
    assert st.parse_only("moire, rot5") == ["baseline", "rot5", "moire"]
    with pytest.raises(st.StressError, match="unknown experiment.*rot7"):
        st.parse_only("rot5,rot7")


# ---- the pictures ------------------------------------------------------------------------------


def test_every_picture_is_rgb_uint8_and_drawn_the_same_way_twice(drawn):
    again = _draw(0)
    for name, picture in drawn.items():
        if name == "jpeg30":
            assert isinstance(picture, bytes) and picture[:2] == b"\xff\xd8" and picture == again[name]
        else:
            assert np.array_equal(picture, again[name]), name
        pixels = _pixels(picture)
        assert pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] == 3, name
        assert min(pixels.shape[:2]) >= 200 and pixels.std() > 1.0, name
    # The random changes depend on the ECG number; the direction of a rotation alternates.
    odd = _draw(1)
    assert not np.array_equal(drawn["photocopy"], odd["photocopy"])
    assert not np.array_equal(drawn["rot5"], odd["rot5"])
    assert np.array_equal(drawn["baseline"], odd["baseline"]) and np.array_equal(drawn["rot180"], odd["rot180"])


def test_baseline_is_the_clean_page_of_the_project(drawn, base):
    assert base.shape == (760, 1080, 3)
    assert np.array_equal(base, render_page(SIG, RenderParams(), np.random.default_rng(0)))
    assert np.array_equal(drawn["baseline"], base)
    assert st.hires(SIG).shape == (1520, 2160, 3) and drawn["hires2160"].shape == (1520, 2160, 3)
    for name, width in (("down1200", 1200), ("down800", 800), ("down500", 500), ("down300", 300)):
        assert drawn[name].shape[1] == width and abs(drawn[name].shape[0] / width - 760 / 1080) < 0.005


def test_rotations(drawn, base):
    h, w = base.shape[:2]
    assert np.array_equal(st.rotate(st.rotate(base, 180), 180), base)
    assert np.array_equal(st.rotate(st.rotate(base, 90), 270), base)
    assert np.array_equal(st.rotate(base, -90), st.rotate(base, 270))
    assert st.rotate(base, 90).shape == (w, h, 3) and st.rotate(base, 180).shape == (h, w, 3)
    assert np.array_equal(st.rotate(base, 180), base[::-1, ::-1])
    # ECG 0 is turned counter-clockwise; rot270 is the quarter turn that rot90 did not make.
    assert np.array_equal(drawn["rot90"], np.rot90(base, 1)) and np.array_equal(drawn["rot270"], np.rot90(base, 3))
    assert np.array_equal(drawn["rot180"], np.rot90(base, 2))
    odd = st.make_pictures(SIG, OTHER, 1, _rng_for(1))
    assert np.array_equal(odd["rot90"](), drawn["rot270"]) and np.array_equal(odd["rot270"](), drawn["rot90"])
    # A small rotation keeps the whole page on a larger white canvas.
    small = st.rotate(base, 5)
    assert small.shape[0] > h and small.shape[1] > w
    assert (small[0, 0] == 255).all() and (small[-1, -1] == 255).all()
    ink, ink_base = (255.0 - small).sum(), (255.0 - base).sum()  # the fill is white, so the ink stays
    assert abs(ink / ink_base - 1) < 0.02
    assert st.rotate(base, -5).shape == small.shape and not np.array_equal(st.rotate(base, -5), small)


@pytest.mark.parametrize("name,width_share,area_share", [("pad_white72", 0.85, 0.72), ("pad_white50", 0.71, 0.50), ("pad_white25", 0.50, 0.25)])
def test_padding_gives_the_stated_share(drawn, base, name, width_share, area_share):
    h, w = base.shape[:2]
    picture = drawn[name]
    ph, pw = picture.shape[:2]
    assert round(w / pw, 2) == width_share and round(h / ph, 2) == width_share
    assert abs(h * w / (ph * pw) - area_share) < 0.005
    y0, x0 = (ph - h) // 2, (pw - w) // 2
    assert np.array_equal(picture[y0 : y0 + h, x0 : x0 + w], base)
    border = np.ones((ph, pw), bool)
    border[y0 : y0 + h, x0 : x0 + w] = False
    assert (picture[border] == 255).all()
    assert abs(y0 - (ph - h - y0)) <= 1 and abs(x0 - (pw - w - x0)) <= 1  # centred


def test_portrait_frames_and_screenshots_hold_the_page(drawn, base):
    h, w = base.shape[:2]
    for name in ("portrait_white", "portrait_desk"):
        ph, pw = drawn[name].shape[:2]
        assert round(w / pw, 2) == 0.92 and abs(ph / pw - 4 / 3) < 0.002
        y0, x0 = (ph - h) // 2, (pw - w) // 2
        assert np.array_equal(drawn[name][y0 : y0 + h, x0 : x0 + w], base)
    assert (drawn["portrait_white"][0] == 255).all() and drawn["portrait_desk"][0].mean() < 200
    for name, share in (("screenshot50", 0.50), ("screenshot25", 0.25)):
        ph, pw = drawn[name].shape[:2]
        assert abs(h * w / (ph * pw) - share) < 0.005
        x, y = cv2.minMaxLoc(cv2.matchTemplate(drawn[name], base[100:300, 100:400], cv2.TM_SQDIFF))[2]
        assert np.array_equal(drawn[name][y - 100 : y - 100 + h, x - 100 : x - 100 + w], base)  # the whole page, pixel for pixel


def test_two_ecg_pictures_hold_both_pages(drawn, base):
    h, w = base.shape[:2]
    second = st.page(OTHER)
    assert not np.array_equal(base, second)
    stacked, side = drawn["stacked"], drawn["two_ecg_side_by_side"]
    assert stacked.shape == (2 * h, w, 3) and side.shape == (h, 2 * w, 3)
    assert np.array_equal(stacked[:h], base) and np.array_equal(stacked[h:], second)
    assert np.array_equal(side[:, :w], base) and np.array_equal(side[:, w:], second)
    assert [st.other_index(i, 10) for i in (0, 4, 5, 9)] == [5, 9, 0, 4] and st.other_index(0, 1) == 0


def test_crops(drawn, base):
    h, w = base.shape[:2]
    assert np.array_equal(drawn["crop_left50"], base[:, w // 2 :]) and np.array_equal(drawn["crop_right50"], base[:, : w // 2])
    assert np.array_equal(np.hstack([drawn["crop_right50"], drawn["crop_left50"]]), base)
    assert np.array_equal(drawn["crop_top50"], base[h // 2 :]) and drawn["crop_top50"].shape == (h // 2, w, 3)
    assert drawn["crop_right25"].shape == (h, 810, 3) and drawn["crop_bottom25"].shape == (570, w, 3) and drawn["crop_left15"].shape == (h, 918, 3)
    assert np.array_equal(drawn["crop_left15"], base[:, 162:])


def test_tilt_makes_the_far_edge_shorter(drawn, base):
    def extents(picture, axis):
        """Per row (axis 1) or column (axis 0): distance between the first and the last pixel that is not white."""
        mask = (picture != 255).any(axis=2)
        lines = mask if axis == 1 else mask.T
        used = np.flatnonzero(lines.any(axis=1))
        return np.array([np.flatnonzero(lines[k])[-1] - np.flatnonzero(lines[k])[0] for k in used])

    for name in ("tilt10", "tilt30_top", "tilt45_top"):
        widths = extents(drawn[name], 1)
        assert widths[10] < 0.97 * widths[-10], name  # the top edge is farther away, so it is shorter
    heights = extents(drawn["tilt30_right"], 0)
    assert heights[-10] < 0.9 * heights[10]
    widths = extents(base, 1)
    assert widths[10] == widths[-10]  # the flat page has no such difference
    # A stronger tilt squeezes the page more.
    assert drawn["tilt10"].shape[0] > drawn["tilt30_top"].shape[0] > drawn["tilt45_top"].shape[0]
    assert np.array_equal(st.tilt(base, 10, "top"), drawn["tilt10"])


def test_color_changes(drawn, base):
    assert np.array_equal(drawn["dark_invert"], 255 - base)
    assert drawn["dark_render"].mean() < 30 and base.mean() > 200
    assert np.array_equal(drawn["photocopy"][..., 0], drawn["photocopy"][..., 1]) and 125 <= drawn["photocopy"].min() and drawn["photocopy"].max() <= 245
    blue = drawn["blue_nogrid"].reshape(-1, 3).astype(int)
    assert (blue[:, 2] - blue[:, 0]).max() > 100  # blue ink
    assert st.moire(base).shape == base.shape and st.moire(base).mean() < base.mean()
    assert st.glare(base).mean() > base.mean() and np.array_equal(st.glare(base)[:, :100], base[:, :100])
    assert np.array_equal(st.finger(base)[:300, :600], base[:300, :600]) and not np.array_equal(st.finger(base)[500:, 800:], base[500:, 800:])
    assert drawn["monitor_photo"].shape == (760 + 2 * 54, 1080 + 2 * 54, 3)


def test_an_array_and_its_png_give_the_same_model_input(drawn):
    spec = PreprocessSpec(height=320, width=448)
    for name in ("baseline", "rot5", "screenshot50", "dark_render"):
        a, b = model_input(drawn[name], spec), model_input_from_bytes(st.png_bytes(drawn[name]), spec)
        assert np.array_equal(a.tensor, b.tensor) and a.blank == b.blank and a.box == b.box
    assert model_input_from_bytes(drawn["jpeg30"], spec).tensor.shape == (1, 1, 320, 448)


# ---- the summary numbers -----------------------------------------------------------------------


def test_auroc_helper_against_a_hand_example_and_sklearn():
    # 4 pairs of (positive, negative): 0.35 > 0.1, 0.35 < 0.4, 0.8 > 0.1, 0.8 > 0.4 -> 3 of 4.
    assert st._auc(np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert st._auc(np.array([0.0, 1.0]), np.array([0.5, 0.5])) == 0.5  # a tie counts half
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.3).astype(float)
    p = np.round(rng.random(300) * 0.5 + 0.3 * y, 2)  # rounded: many ties
    assert st.auroc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    y_gaps = y.copy()
    y_gaps[::7] = NAN  # entries without a label are left out
    keep = ~np.isnan(y_gaps)
    assert st.auroc(y_gaps, p) == pytest.approx(roc_auc_score(y_gaps[keep], p[keep]), abs=1e-12)
    assert math.isnan(st.auroc(np.ones(20), rng.random(20)))  # one class
    assert math.isnan(st.auroc(np.array([0.0, 1.0] * 4), rng.random(8)))  # fewer than 10 labels
    assert st.auroc(np.array([0.0, 1.0] * 5), np.array([0.2, 0.9] * 5)) == 1.0


def test_paired_interval_of_the_auroc_change():
    rng = np.random.default_rng(1)
    y = (rng.random(80) < 0.4).astype(float)
    p0 = np.clip(0.3 + 0.4 * y + 0.2 * rng.standard_normal(80), 0, 1)
    p1 = np.clip(0.4 + 0.05 * y + 0.3 * rng.standard_normal(80), 0, 1)  # much worse
    assert st.paired_ci(y, p0, p0, n_boot=50) == (0.0, 0.0)
    lo, hi = st.paired_ci(y, p0, p1, n_boot=200)
    assert (lo, hi) == st.paired_ci(y, p0, p1, n_boot=200)  # fixed seed
    assert lo < hi < 0 and lo < st.auroc(y, p1) - st.auroc(y, p0) < hi
    # The same resamples, scored with sklearn.
    boot, d = np.random.default_rng(7), []
    for _ in range(200):
        i = boot.integers(0, 80, 80)
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    assert (lo, hi) == pytest.approx((np.percentile(d, 2.5), np.percentile(d, 97.5)), abs=1e-12)
    assert st.paired_ci(np.ones(12), p0[:12], p1[:12], n_boot=20) is None  # never two classes


def test_head_summary_on_made_up_numbers():
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, NAN])
    p0 = np.array([0.9, 0.8, 0.75, 0.6, 0.2, 0.1, 0.1, 0.2, 0.3, 0.4, 0.8, 0.5])
    p1 = np.array([0.9, 0.8, 0.5, 0.2, 0.1, 0.1, 0.2, 0.2, 0.3, 0.75, 0.8, 0.9])
    cuts = {"sens90": {"threshold": 0.3, "sensitivity": 0.9, "specificity": 0.5}, "spec90": {"threshold": 0.7, "sensitivity": 0.5, "specificity": 0.9}}
    usable = np.ones(12, bool)
    s = st.head_summary(y, p0, p1, usable, cuts, n_boot=100)
    assert (s["n"], s["n_pos"]) == (11, 5)
    assert s["auroc"] == pytest.approx(roc_auc_score(y[:11], p1[:11])) and s["auroc_change"] == pytest.approx(roc_auc_score(y[:11], p1[:11]) - roc_auc_score(y[:11], p0[:11]))
    assert s["auroc_change"] < 0 and s["auroc_change_ci95"][0] <= s["auroc_change"] <= s["auroc_change_ci95"][1]
    assert s["mean_shift"] == pytest.approx(0.10 / 12) and s["mean_abs_shift"] == pytest.approx(1.6 / 12)
    assert s["mean_p_pos"] == pytest.approx(0.5) and s["mean_p_neg"] == pytest.approx(2.35 / 6)
    # Bands: low below 0.3, high from 0.7. Positives 0.9 0.8 high, 0.5 between, 0.2 0.1 low.
    assert s["pos_high"] == pytest.approx(2 / 5) and s["pos_low"] == pytest.approx(2 / 5) and s["neg_high"] == pytest.approx(2 / 6)
    assert s["band_changed"] == pytest.approx(4 / 12)
    assert math.isnan(s["auroc_passed_only"])  # fewer than 30 usable pictures
    # The baseline against itself, and a head without thresholds.
    ref = st.head_summary(y, p0, p0, usable, None, baseline=True)
    assert ref["auroc_change"] == 0 and ref["auroc_change_ci95"] == (0.0, 0.0) and ref["mean_shift"] == 0 and ref["mean_abs_shift"] == 0
    assert all(math.isnan(ref[k]) for k in ("pos_high", "pos_low", "neg_high", "band_changed"))
    # The JSON form: points, rounded, null for what is not defined.
    j = st._head_json("main", "ptbxl", s)
    assert j["mean_shift_points"] == 0.83 and j["mean_abs_shift_points"] == 13.33 and j["pos_in_high_band"] == 0.4 and j["neg_in_high_band"] == 0.3333
    assert j["auroc_passed_only"] is None and j["sample"] == "main" and len(j["auroc_change_ci95"]) == 2
    assert st._head_json("main", "ptbxl", ref)["pos_in_low_band"] is None
    # With 30 usable pictures the passed-only AUROC is the AUROC of those pictures.
    y3, p3 = np.tile(y[:11], 3), np.tile(p1[:11], 3)
    use = np.arange(33) < 30
    assert st.head_summary(y3, p3, p3, use, cuts, baseline=True)["auroc_passed_only"] == pytest.approx(roc_auc_score(y3[:30], p3[:30]))


def test_class_rule_on_made_up_numbers():
    def cls(pass_rate, changes, shifts, abs_shifts):
        r = st.classify(pass_rate, changes, shifts, abs_shifts)
        return r["class"], r["accuracy_kept"]

    quiet = ([0.002, -0.01, 0.0, -0.004, 0.01], [0.01, -0.02, 0.0, 0.004, -0.049], [0.02, 0.05, 0.0, 0.099, 0.03])
    assert cls(1.0, *quiet) == ("A", True)
    assert cls(0.5, *quiet) == ("A", True)  # half of the pictures passing is enough
    assert cls(0.499, *quiet) == ("B", True)
    assert st.classify(1.0, *quiet)["max_auroc_drop"] == 0.01
    # AUROC: a drop of exactly 0.05 is still kept, more is not.
    assert cls(1.0, [-0.05, 0.0], [0.0], [0.0]) == ("A", True)
    assert cls(1.0, [-0.0501, 0.2], [0.0], [0.0]) == ("C", False)
    assert cls(0.2, [-0.3], [0.0], [0.0]) == ("B", False)
    # Shifts: 5 points up or down, or 10 points mean absolute shift, on any head.
    assert cls(1.0, [0.0], [0.0499], [0.0999]) == ("A", True)
    assert cls(1.0, [0.0], [0.05], [0.0]) == ("C", False)
    assert cls(1.0, [0.0], [0.0, -0.05], [0.0]) == ("C", False)
    assert cls(1.0, [0.0], [0.0], [0.01, 0.10]) == ("C", False)
    # Heads without an AUROC are ignored; without any AUROC the shifts decide.
    assert cls(1.0, [NAN, None, -0.01], [0.0], [0.0]) == ("A", True)
    assert st.classify(1.0, [NAN], [0.0], [0.0]) == {"max_auroc_drop": None, "accuracy_kept": True, "class": "A"}
    assert cls(1.0, [NAN], [0.2], [0.2]) == ("C", False)
    # Three rows of the first run on the model of 2026-12-24 (pass rate, AUROC changes, mean shifts, mean absolute shifts).
    assert cls(0.997, [-0.066, -0.003, -0.043, -0.025, -0.026], [-0.106, 0.012, -0.024, -0.052, 0.022], [0.12, 0.03, 0.08, 0.07, 0.06])[0] == "C"  # rot15
    assert cls(0.005, [-0.273, -0.2, -0.27, -0.2, -0.26], [-0.131, -0.077, -0.012, -0.072, -0.01], [0.2, 0.1, 0.2, 0.2, 0.1])[0] == "B"  # rot30
    assert cls(0.986, [-0.004, -0.003, -0.002, -0.004, 0.0], [-0.027, 0.006, 0.078, -0.075, 0.002], [0.04, 0.01, 0.09, 0.09, 0.04])[0] == "C"  # crop_right25
    assert "0.05" in st.RULE["text"] and "50%" in st.RULE["text"] and "10 points" in st.RULE["text"] and "5 points" in st.RULE["text"]


def test_json_text_is_compact_below_the_heads_and_refuses_nan():
    obj = {"a": 1, "experiments": [{"name": "x", "heads": {"h": {"auroc": 0.5, "ci": [0.1, 0.2]}}, "empty": {}}], "none": None}
    text = st.to_json(obj)
    assert json.loads(text) == obj
    assert '    "h": {"auroc": 0.5, "ci": [0.1, 0.2]}' in text.splitlines()
    assert text.isascii() and "\t" not in text
    with pytest.raises(ValueError):
        st.to_json({"a": NAN})
    assert st._num(NAN) is None and st._num(None) is None and st._num(0.123456) == 0.1235 and st._num(12.345, 1) == 12.3
    assert str(st._num(-0.00001)) == "0.0"


TINY_REPORT = {
    "experiments": [
        {"name": "baseline", "description": "Clean page (reference)", "input_check_pass": {"all": 1.0}, "class": "ref", "max_auroc_drop": 0.0, "max_mean_shift_points": 0.0,
         "heads": {"afib_flutter": {"auroc": 0.9846}, "lbbb": {"auroc": 0.9956}, "mi_any": {"auroc": 0.9484}, "normal_ecg": {"auroc": 0.99}, "omi": {"auroc": 0.907}}},
        {"name": "rot180", "description": "Upside down (180 degrees)", "input_check_pass": {"all": 0.5946}, "class": "C", "max_auroc_drop": 0.5954, "max_mean_shift_points": 61.09,
         "heads": {"afib_flutter": {"auroc": 0.7831}, "lbbb": {"auroc": 0.8558}, "mi_any": {"auroc": 0.353}, "normal_ecg": {"auroc": 0.5294}, "omi": {"auroc": 0.6521}}},
        {"name": "rot5", "description": "Rotated 5 degrees", "input_check_pass": {"all": 0.0}, "class": "B", "max_auroc_drop": None, "max_mean_shift_points": -1.26,
         "heads": {"afib_flutter": {"auroc": None}, "lbbb": {"auroc": 1.0}}},
    ]
}


def test_markdown_table_of_a_tiny_made_up_report(tmp_path, capsys):
    expected = [
        "| Change | Pass % | AF | LBBB | MI | Normal | OMI | Max drop | Max shift | Class |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        "| Clean page (reference) | 100.0 | 0.985 | 0.996 | 0.948 | 0.990 | 0.907 |  |  | ref |",
        "| Upside down (180 degrees) | 59.5 | 0.783 | 0.856 | 0.353 | 0.529 | 0.652 | 0.595 | +61.1 | C |",
        "| Rotated 5 degrees | 0.0 | n/a | 1.000 | n/a | n/a | n/a | n/a | -1.3 | B |",
    ]
    assert st.markdown_table(TINY_REPORT).splitlines() == expected
    assert all(line.count("|") == 11 for line in expected)
    # --from-json prints the same table and runs nothing.
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(TINY_REPORT))
    assert st.main(["--from-json", str(path), "--table"]) == 0
    assert capsys.readouterr().out.splitlines() == expected
    assert st.main(["--from-json", str(tmp_path / "missing.json")]) == 2
    assert "not found" in capsys.readouterr().err


def _made_up_meta(untrained: tuple = ()) -> ModelMeta:
    """Metadata with identity calibration (probability = sigmoid(logit)) for the heads the report reads."""
    cuts = {"sens90": {"threshold": 0.3, "sensitivity": 0.9, "specificity": 0.6}, "spec90": {"threshold": 0.7, "sensitivity": 0.6, "specificity": 0.9}}
    tasks = []
    for key in ("afib_flutter", "lbbb", "mi_any", "normal_ecg", "omi", "lvh", "low_voltage", "av_block_1", "aux_ecg_page"):
        task = TaskMeta.from_registry(key)
        if key not in untrained:
            task.trained, task.calibration = True, {"a": 1.0, "b": 0.0}
            task.thresholds = None if key in ("low_voltage", "aux_ecg_page") else cuts
        tasks.append(task)
    return ModelMeta(model_name="made-up", created_utc="2026-01-01T00:00:00Z", backbone="none", preprocess=PreprocessSpec(height=96, width=128).to_dict(), tasks=tasks, input_check={"task": "aux_ecg_page", "threshold": 0.5})


def _made_up_part(rng, heads: tuple, n: int, names: list, strength: dict, page_logit: dict) -> dict:
    """A scored part: labels at random, logits = strength * (2 y - 1) + noise, the same noise for every experiment."""
    frame = pd.DataFrame({f"y_{h}": (rng.random(n) < 0.4).astype(float) for h in heads})
    keys = ("afib_flutter", "lbbb", "mi_any", "normal_ecg", "omi", "lvh", "low_voltage", "av_block_1", "aux_ecg_page")
    noise = rng.standard_normal((n, len(keys)))
    logits = {}
    for name in names:
        x = 0.5 * noise.copy()
        for h in heads:
            x[:, keys.index(h)] += strength[name] * (2 * frame[f"y_{h}"].to_numpy() - 1)
        x[:, -1] = page_logit[name]
        logits[name] = x.astype(np.float32)
    return {"frame": frame, "names": names, "logits": logits, "blank": {name: np.zeros(n, bool) for name in names}}


def test_report_from_made_up_logits():
    rng = np.random.default_rng(3)
    names = ["baseline", "rot180", "gain5_pulse", "stacked"]
    strength = {"baseline": 2.0, "rot180": 0.0, "gain5_pulse": 2.0, "stacked": 2.0}
    page = {"baseline": 4.0, "rot180": np.where(np.arange(60) < 20, 4.0, -4.0), "gain5_pulse": 4.0, "stacked": 4.0}
    main = {
        "ptbxl": _made_up_part(rng, ("afib_flutter", "lbbb", "mi_any", "normal_ecg"), 60, names, strength, page),
        "chongqing": _made_up_part(rng, ("omi",), 60, names, strength, page),
    }
    main["chongqing"]["blank"]["gain5_pulse"][:3] = True  # three blank pictures do not pass
    second = {"ptbxl": _made_up_part(rng, st.SECOND_HEADS, 60, ["baseline", "gain5_pulse"], strength, page)}
    second["ptbxl"]["logits"]["gain5_pulse"][:, 5] += 1.5  # the gain change moves the lvh head of the second sample only
    report = st.build_report(_made_up_meta(untrained=("low_voltage",)), "0" * 64, main, second, limit=60, n_boot=50)
    json.loads(st.to_json(report))  # no NaN, plain JSON types
    assert report["model"] == {"name": "made-up", "created_utc": "2026-01-01T00:00:00Z", "backbone": "none", "sha256": "0" * 64}
    assert report["input_check"] == {"task": "aux_ecg_page", "threshold": 0.5} and report["limit"] == 60
    assert report["rule"] is st.RULE and "created_utc" not in report
    assert report["samples"]["main"]["n"] == 120 and report["samples"]["second"]["experiments"] == ["baseline", "gain5_pulse"]
    assert report["samples"]["main"]["chongqing"]["n_pos"] == {"omi": int(main["chongqing"]["frame"]["y_omi"].sum())}
    assert [h["trained"] for h in report["second_heads"]] == [True, False, True]
    by_name = {e["name"]: e for e in report["experiments"]}
    assert list(by_name) == names and [e["description"] for e in report["experiments"]] == [st.EXPERIMENTS[n] for n in names]
    ref, turned, gain, two = (by_name[n] for n in names)
    assert ref["class"] == "ref" and ref["accuracy_kept"] is None and ref["input_check_pass"] == {"all": 1.0, "ptbxl": 1.0, "chongqing": 1.0}
    assert set(ref["heads"]) == {"afib_flutter", "lbbb", "mi_any", "normal_ecg", "omi", "lvh", "av_block_1"}  # low_voltage is not trained
    assert all(h["auroc"] > 0.95 and h["auroc_change"] == 0 and h["auroc_change_ci95"] == [0.0, 0.0] and h["mean_shift_points"] == 0 for h in ref["heads"].values())
    assert ref["heads"]["lvh"]["sample"] == "second" and ref["heads"]["omi"]["dataset"] == "chongqing" and ref["second_sample"]["n_pictures"] == 60 and ref["second_sample"]["input_check_pass"] == 1.0
    assert ref["second_sample"]["accuracy_kept"] is None and "class" not in ref["second_sample"]
    # rot180: the input check passes 20 of 60 pictures per part and the heads know nothing.
    assert turned["input_check_pass"] == {"all": 0.3333, "ptbxl": 0.3333, "chongqing": 0.3333} and turned["n_pictures"] == 120
    assert turned["class"] == "B" and turned["accuracy_kept"] is False and turned["max_auroc_drop"] > 0.3 and turned["max_auroc_drop_head"] in st.SHORT
    assert set(turned["heads"]) == set(st.SHORT) and "second_sample" not in turned
    assert all(0.2 < h["auroc"] < 0.8 and h["auroc_change_ci95"][1] < 0 for h in turned["heads"].values())
    # gain5_pulse: the same logits as the baseline, so nothing moves; blank pictures count as not passed.
    assert gain["class"] == "A" and gain["accuracy_kept"] is True and gain["max_auroc_drop"] == 0 and gain["max_mean_shift_points"] == 0
    assert gain["n_blank"] == 3 and gain["input_check_pass"] == {"all": 0.975, "ptbxl": 1.0, "chongqing": 0.95}
    assert gain["heads"]["av_block_1"]["n"] == 60 and gain["heads"]["av_block_1"]["band_changed"] == 0 and gain["heads"]["av_block_1"]["mean_shift_points"] == 0
    # The second sample is outside the class: its lvh head moved, the class of the five main heads stays A.
    assert gain["heads"]["lvh"]["mean_shift_points"] > 5 and gain["heads"]["lvh"]["band_changed"] > 0
    assert gain["second_sample"]["accuracy_kept"] is False and gain["second_sample"]["max_mean_shift_head"] == "lvh" and gain["second_sample"]["max_auroc_drop"] == 0
    # The pictures with two ECGs are also scored against the labels of the second ECG.
    assert all("auroc_other_ecg" in h for h in two["heads"].values()) and "auroc_other_ecg" not in gain["heads"]["omi"]
    y, p = main["chongqing"]["frame"]["y_omi"].to_numpy(), 1 / (1 + np.exp(-main["chongqing"]["logits"]["stacked"][:, 4].astype(float)))
    assert two["heads"]["omi"]["auroc_other_ecg"] == pytest.approx(roc_auc_score(np.roll(y, -30), p), abs=1e-4)
    assert two["heads"]["omi"]["auroc"] == pytest.approx(roc_auc_score(y, p), abs=1e-4)
    notes = st.table_notes(report)  # the table itself cannot show this
    assert len(notes) == 1 and "gain5_pulse" in notes[0] and "rot180" not in notes[0] and st.table_notes(TINY_REPORT) == []
    table = st.markdown_table(report).splitlines()
    assert len(table) == 2 + len(names) and table[3].startswith("| Upside down (180 degrees) | 33.3 |") and table[3].endswith("| B |")
    # Without the second sample, and with a main head that is not trained.
    alone = st.build_report(_made_up_meta(untrained=("omi",)), "0" * 64, main, None, n_boot=20)
    assert alone["samples"]["second"] is None and alone["limit"] is None
    assert all("omi" not in e["heads"] and "lvh" not in e["heads"] for e in alone["experiments"])
    assert "| n/a |" in st.markdown_table(alone).splitlines()[2]


# ---- the script as a whole ---------------------------------------------------------------------


def _made_up_data(folder: Path) -> None:
    """A data folder with the columns the samples need: 400 + 200 test ECGs that share 6 made-up signals."""
    signals = np.stack([np.round(_signal(k) * 1000) for k in range(6)]).astype(np.int16)
    block = lambda n, a, b: ((np.arange(n) >= a) & (np.arange(n) < b)).astype(float)  # noqa: E731
    n = 400
    ptbxl = pd.DataFrame({
        "ecg_uid": [f"ptbxl:{i:04d}" for i in range(n)], "split": "test", "sig_index": np.arange(n) % 6,
        "y_afib_flutter": block(n, 0, 50), "y_lbbb": block(n, 50, 90), "y_mi_any": block(n, 90, 140), "y_normal_ecg": block(n, 140, 210),
        "y_lvh": block(n, 210, 280), "y_low_voltage": block(n, 280, 290), "y_av_block_1": block(n, 290, 340),
    })
    train = ptbxl.iloc[:30].assign(split="train", ecg_uid=[f"ptbxl:t{i}" for i in range(30)])
    n = 200
    chongqing = pd.DataFrame({"ecg_uid": [f"cq:{i:04d}" for i in range(n)], "split": "test", "sig_index": np.arange(n) % 6, "y_omi": block(n, 0, 70)})
    chongqing.loc[190:, "y_omi"] = NAN
    for name, frame in (("ptbxl", pd.concat([train, ptbxl])), ("chongqing", chongqing)):
        (folder / name).mkdir(parents=True)
        frame.to_csv(folder / name / "manifest.csv", index=False)
        np.save(folder / name / "signals.npy", signals)


@pytest.fixture(scope="module")
def made_up_data(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("stress_data")
    _made_up_data(folder)
    return folder


def test_samples_are_fixed_and_follow_the_plan(made_up_data):
    main, second = st.load_main_sample(made_up_data), st.load_second_sample(made_up_data)["ptbxl"]
    assert len(main["ptbxl"]) == 200 and len(main["chongqing"]) == 170 and len(second) == 60 + 10 + 40 + 110
    assert (main["ptbxl"]["split"] == "test").all() and main["ptbxl"]["ecg_uid"].is_unique and second["ecg_uid"].is_unique
    p = main["ptbxl"]
    assert (p["y_afib_flutter"].iloc[:40] == 1).all() and (p["y_lbbb"].iloc[40:75] == 1).all() and (p["y_mi_any"].iloc[75:120] == 1).all() and (p["y_normal_ecg"].iloc[120:180] == 1).all()
    c = main["chongqing"]["y_omi"].to_numpy()
    assert (c[:60] == 1).all() and (c[60:] == 0).all()
    assert (second["y_lvh"].iloc[:60] == 1).all() and (second["y_low_voltage"].iloc[60:70] == 1).all() and (second["y_av_block_1"].iloc[70:110] == 1).all()
    again = st.load_main_sample(made_up_data)
    assert list(again["ptbxl"]["ecg_uid"]) == list(p["ecg_uid"]) and list(again["chongqing"]["ecg_uid"]) == list(main["chongqing"]["ecg_uid"])
    assert list(st.load_second_sample(made_up_data)["ptbxl"]["ecg_uid"]) == list(second["ecg_uid"])


def test_missing_data_or_model_exits_with_code_2_and_one_line(tmp_path, made_up_data, capsys):
    out = tmp_path / "report.json"
    assert st.main(["--out", str(out), "--data-dir", str(tmp_path / "no_data"), "--model-dir", str(tmp_path / "no_model")]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: data not found") and "manifest.csv" in err[0] and "signals.npy" in err[0]
    assert st.main(["--out", str(out), "--data-dir", str(made_up_data), "--model-dir", str(tmp_path / "no_model")]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "model_meta.json not found" in err[0]
    assert st.main(["--data-dir", str(made_up_data)]) == 2 and "--out" in capsys.readouterr().err
    assert st.main(["--out", str(out), "--only", "rot7", "--data-dir", str(made_up_data)]) == 2 and "unknown experiment" in capsys.readouterr().err
    assert not out.exists()


def test_run_on_made_up_data_with_the_placeholder_model(tmp_path, made_up_data, capsys):
    model_dir = tmp_path / "model"
    _load_script("make_dummy_model").build_dummy(model_dir)
    cv_threads = cv2.getNumThreads()
    try:
        reports = []
        for k in range(2):
            out = tmp_path / f"report_{k}.json"
            args = ["--model-dir", str(model_dir), "--data-dir", str(made_up_data), "--out", str(out), "--limit", "3", "--only", "dark_invert,gain5_pulse", "--workers", "1"]
            assert st.main(args + ["--table", "--logits-out", str(tmp_path / f"logits_{k}.npz")]) == 0
            reports.append(json.loads(out.read_text()))
            printed = capsys.readouterr()
    finally:
        cv2.setNumThreads(cv_threads)
        st._STATE.clear()
    first, again = reports
    assert first.pop("created_utc").endswith("Z") and again.pop("created_utc")
    assert first == again  # deterministic apart from the time stamp
    assert first["model"]["name"] == "dummy-untrained" and first["model"]["sha256"] == st.file_sha256(model_dir / "model.onnx") and first["limit"] == 3
    assert first["samples"]["main"]["n"] == 6 and first["samples"]["second"]["n"] == 3
    assert [e["name"] for e in first["experiments"]] == ["baseline", "dark_invert", "gain5_pulse"]
    ref, dark, gain = first["experiments"]
    assert all(e["n_pictures"] == 6 for e in first["experiments"])
    # The placeholder input check passes a bright picture and flags a dark one (make_dummy_model).
    assert ref["input_check_pass"]["all"] == 1.0 and dark["input_check_pass"] == {"all": 0.0, "ptbxl": 0.0, "chongqing": 0.0} and dark["class"] == "B"
    assert "second_sample" in ref and "second_sample" in gain and "second_sample" not in dark and gain["second_sample"]["n_pictures"] == 3
    assert "low_voltage" not in gain["heads"] and "lvh" in gain["heads"]  # the placeholder leaves low_voltage untrained
    assert all(h["auroc"] is None for h in gain["heads"].values())  # 3 ECGs are too few for an AUROC
    assert printed.out.splitlines() == st.markdown_table(first).splitlines() and len(printed.out.splitlines()) == 5
    assert "wrote" in printed.err
    saved = np.load(tmp_path / "logits_0.npz")
    assert saved["main/ptbxl/baseline/logits"].shape == (3, len(json.loads((model_dir / "model_meta.json").read_text())["tasks"]))
    assert saved["second/ptbxl/gain5_pulse/blank"].shape == (3,) and "second/ptbxl/dark_invert/logits" not in saved.files


def test_end_to_end_on_the_real_data_with_the_web_model(tmp_path):
    data, model = ROOT / "data" / "processed", ROOT / "web" / "model"
    needed = [data / d / f for d in st.DATASETS for f in ("manifest.csv", "signals.npy")] + [model / "model.onnx", model / "model_meta.json"]
    if not all(p.is_file() for p in needed):
        pytest.skip("needs data/processed (PTB-XL and Chongqing) and web/model")
    out = tmp_path / "report.json"
    command = [sys.executable, str(ROOT / "scripts" / "stress_test.py"), "--model-dir", str(model), "--out", str(out), "--limit", "2", "--only", "rot180,gain5_pulse", "--workers", "2", "--table"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text())
    assert [e["name"] for e in report["experiments"]] == ["baseline", "rot180", "gain5_pulse"]
    assert all(e["n_pictures"] == 4 and 0.0 <= e["input_check_pass"]["all"] <= 1.0 for e in report["experiments"])
    assert len(report["model"]["sha256"]) == 64 and report["limit"] == 2 and report["samples"]["second"]["n"] == 2
    assert report["experiments"][0]["class"] == "ref" and report["experiments"][1]["class"] in ("A", "B", "C")
    assert set(report["experiments"][2]["heads"]) >= set(st.SHORT)
    table = done.stdout.splitlines()
    assert len(table) == 5 and table[0].startswith("| Change | Pass % |") and table[2].startswith("| Clean page (reference) |")
