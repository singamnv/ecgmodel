"""Tests for scripts/stress_test.py: the picture changes, the summary numbers and the outputs.

All tests but the last one need no data and no trained model: pages are drawn from made-up
signals, numbers are made up, and the runs use a made-up data folder with the placeholder
model of scripts/make_dummy_model.py. The last test runs the script on the real data with
web/model and is skipped when either is missing.
"""
import importlib.util
import io
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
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
        assert st.EXPERIMENTS[name] == f"Shrunk to {width} px wide"
    assert st.EXPERIMENTS["hires2160"] == f"Sharper page, {drawn['hires2160'].shape[1]} px wide"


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


def test_rotate_turns_counter_clockwise_by_the_given_angle():
    # A dot 100 pixels to the right of the centre. Turned counter-clockwise by t it lies
    # 100 cos(t) to the right of the centre and 100 sin(t) above it (rows count downwards).
    img = np.full((200, 300, 3), 255, np.uint8)
    img[95:105, 245:255] = 0
    for degrees in (10, 30, -30, 90, 180, 270):
        turned = st.rotate(img, degrees)
        ys, xs = np.nonzero(turned[..., 0] < 128)
        cy, cx = (turned.shape[0] - 1) / 2, (turned.shape[1] - 1) / 2
        t = math.radians(degrees)
        assert abs(xs.mean() - (cx + 100 * math.cos(t))) < 1.5 and abs(ys.mean() - (cy - 100 * math.sin(t))) < 1.5, degrees


def test_each_experiment_draws_the_change_of_its_name_and_of_its_description(drawn, base):
    """The name, the description (the text of the table row) and the picture must say the same thing."""
    odd = st.make_pictures(SIG, OTHER, 1, _rng_for(1))
    for angle in (5, 10, 15, 20, 30):  # ECG 0 counter-clockwise, ECG 1 clockwise
        assert st.EXPERIMENTS[f"rot{angle}"] == f"Rotated {angle} degrees"
        assert np.array_equal(drawn[f"rot{angle}"], st.rotate(base, angle)), angle
        assert np.array_equal(odd[f"rot{angle}"](), st.rotate(base, -angle)), angle
    for name, degrees, far in (("tilt10", 10, "top"), ("tilt30_top", 30, "top"), ("tilt30_right", 30, "right"), ("tilt45_top", 45, "top")):
        assert st.EXPERIMENTS[name] == f"Tilted {degrees} degrees, {far} away"
        assert np.array_equal(drawn[name], st.tilt(base, degrees, far)), name
    # JPEG quality 30: the bytes Pillow writes for the clean page at that quality.
    buf = io.BytesIO()
    Image.fromarray(base).save(buf, "JPEG", quality=30)
    assert st.EXPERIMENTS["jpeg30"] == "JPEG quality 30" and drawn["jpeg30"] == buf.getvalue()
    # Pages drawn with other settings: the renderer of the project with exactly the change of the name.
    changes = {
        "gain10_nopulse": ("No calibration pulse", dict(cal_pulse="none")),
        "gain5_pulse": ("Gain 5 mm/mV, with pulse", dict(gain_mm_per_mv=5.0)),
        "gain5_nopulse": ("Gain 5 mm/mV, no pulse", dict(gain_mm_per_mv=5.0, cal_pulse="none")),
        "gain20_pulse": ("Gain 20 mm/mV, with pulse", dict(gain_mm_per_mv=20.0)),
        "gain20_nopulse": ("Gain 20 mm/mV, no pulse", dict(gain_mm_per_mv=20.0, cal_pulse="none")),
        "speed50_pulse": ("Speed 50 mm/s, with pulse", dict(speed_mm_per_s=50.0)),
        "speed50_nopulse": ("Speed 50 mm/s, no pulse", dict(speed_mm_per_s=50.0, cal_pulse="none")),
        "limb6_3x2": ("6 limb leads only, 3 rows of 2", dict(lead_grid=(("I", "aVR"), ("II", "aVL"), ("III", "aVF")), rhythm_leads=("II",))),
        "limb6_6x1": ("6 limb leads only, 6 rows", dict(lead_grid=(("I",), ("II",), ("III",), ("aVR",), ("aVL",), ("aVF",)), rhythm_leads=())),
        "blue_nogrid": ("Blue traces, no grid", dict(trace_color=(0, 70, 200), grid_style="none")),
        "red_nogrid": ("Red traces, no grid", dict(trace_color=(220, 30, 30), grid_style="none")),
        "dark_render": ("White traces on black, no grid", dict(background=(0, 0, 0), trace_color=(255, 255, 255), ink_color=(255, 255, 255), grid_style="none")),
    }
    pages = [base]
    for name, (text, change) in changes.items():
        expected = render_page(SIG, replace(RenderParams(), **change), np.random.default_rng(0))
        assert st.EXPERIMENTS[name] == text and np.array_equal(drawn[name], expected), name
        assert all(p.shape != expected.shape or not np.array_equal(p, expected) for p in pages), name  # no page drawn twice
        pages.append(expected)
    defaults = RenderParams()  # the baseline is 10 mm/mV at 25 mm/s with a calibration pulse and 12 leads
    assert (defaults.gain_mm_per_mv, defaults.speed_mm_per_s, defaults.cal_pulse != "none", sum(len(row) for row in defaults.lead_grid)) == (10.0, 25.0, True, 12)


@pytest.mark.parametrize("name,width_share,area_share", [("pad_white72", 0.85, 0.72), ("pad_white50", 0.71, 0.50), ("pad_white25", 0.50, 0.25)])
def test_padding_gives_the_stated_share(drawn, base, name, width_share, area_share):
    h, w = base.shape[:2]
    picture = drawn[name]
    ph, pw = picture.shape[:2]
    assert round(w / pw, 2) == width_share and round(h / ph, 2) == width_share
    assert abs(h * w / (ph * pw) - area_share) < 0.005
    assert st.EXPERIMENTS[name] == f"White border, page {round(100 * w / pw)}% of width"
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
        assert st.EXPERIMENTS[name] == f"Screenshot, page {round(100 * h * w / (ph * pw))}% of area"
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
    assert st.EXPERIMENTS["stacked"] == "Two ECGs, one above the other" and st.EXPERIMENTS["two_ecg_side_by_side"] == "Two ECGs side by side"
    assert [st.other_index(i, 10) for i in (0, 4, 5, 9)] == [5, 9, 0, 4] and st.other_index(0, 1) == 0


def test_crops(drawn, base):
    h, w = base.shape[:2]
    assert np.array_equal(drawn["crop_left50"], base[:, w // 2 :]) and np.array_equal(drawn["crop_right50"], base[:, : w // 2])
    assert np.array_equal(np.hstack([drawn["crop_right50"], drawn["crop_left50"]]), base)
    assert np.array_equal(drawn["crop_top50"], base[h // 2 :]) and drawn["crop_top50"].shape == (h // 2, w, 3)
    assert drawn["crop_right25"].shape == (h, 810, 3) and drawn["crop_bottom25"].shape == (570, w, 3) and drawn["crop_left15"].shape == (h, 918, 3)
    assert np.array_equal(drawn["crop_left15"], base[:, 162:])
    # The description names the side that is cut off; the picture is the rest of the page.
    kept = {
        "crop_right25": ("Right 25% cut off", base[:, : int(0.75 * w)]),
        "crop_bottom25": ("Bottom 25% cut off", base[: int(0.75 * h)]),
        "crop_left15": ("Left 15% cut off", base[:, int(0.15 * w) :]),
        "crop_right50": ("Right half cut off", base[:, : w // 2]),
        "crop_left50": ("Left half cut off", base[:, w // 2 :]),
        "crop_top50": ("Top half cut off", base[h // 2 :]),
    }
    for name, (text, picture) in kept.items():
        assert st.EXPERIMENTS[name] == text and np.array_equal(drawn[name], picture), name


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
    # An AUROC that rises is not a drop, however large the rise.
    assert cls(1.0, [0.2, 0.06], [0.0], [0.0]) == ("A", True) and st.classify(1.0, [0.2, 0.06], [0.0], [0.0])["max_auroc_drop"] == -0.06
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


def test_worst_names_the_largest_drop_and_the_largest_shift_in_either_direction():
    def head(change, shift, abs_shift):
        return {"auroc_change": change, "mean_shift": shift, "mean_abs_shift": abs_shift}

    # The largest shift is a fall (AF, 10.6 points down); normal_ecg has no AUROC; omi gained.
    raw = {"afib_flutter": head(-0.066, -0.106, 0.12), "lbbb": head(-0.003, 0.012, 0.03), "mi_any": head(-0.043, -0.024, 0.08), "normal_ecg": head(NAN, -0.052, 0.07), "omi": head(0.026, 0.022, 0.06)}
    assert st._worst(raw, 0.997, baseline=False) == {
        "max_auroc_drop": 0.066, "max_auroc_drop_head": "afib_flutter", "max_mean_shift_points": -10.6, "max_mean_shift_head": "afib_flutter",
        "max_mean_abs_shift_points": 12.0, "accuracy_kept": False, "class": "C",
    }
    up = st._worst(dict(raw, omi=head(-0.2, 0.21, 0.2)), 0.2, baseline=False)  # now omi rises most and falls most
    assert (up["max_mean_shift_points"], up["max_mean_shift_head"], up["max_auroc_drop"], up["max_auroc_drop_head"], up["class"]) == (21.0, "omi", 0.2, "omi", "B")
    # Every head gained: the largest drop is negative (the smallest gain).
    better = st._worst({"lbbb": head(0.01, 0.0, 0.0), "omi": head(0.002, -0.001, 0.01)}, 1.0, baseline=False)
    assert (better["max_auroc_drop"], better["max_auroc_drop_head"], better["max_mean_shift_points"], better["class"]) == (-0.002, "omi", -0.1, "A")
    ref = st._worst(raw, 1.0, baseline=True)
    assert ref["class"] == "ref" and ref["accuracy_kept"] is None and ref["max_mean_shift_head"] == "afib_flutter"
    assert st._worst({}, 1.0, baseline=False) == {
        "max_auroc_drop": None, "max_auroc_drop_head": None, "max_mean_shift_points": None, "max_mean_shift_head": None,
        "max_mean_abs_shift_points": None, "accuracy_kept": True, "class": "A",
    }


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
    # A file that is not a report of this script: one line, exit code 2, and nothing on stdout.
    for text in ("not json", '{"a": 1}', "[1, 2]", '{"experiments": [{"name": "x"}]}'):
        path.write_text(text)
        assert st.main(["--from-json", str(path), "--table"]) == 2
        printed = capsys.readouterr()
        assert printed.out == "" and len(printed.err.strip().splitlines()) == 1 and printed.err.startswith("error:") and "is not a report" in printed.err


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
    # The two parts differ in size (60 and 40 ECGs), so a rate over all pictures is not the mean of the two parts.
    main = {
        "ptbxl": _made_up_part(rng, ("afib_flutter", "lbbb", "mi_any", "normal_ecg"), 60, names, strength, page),
        "chongqing": _made_up_part(rng, ("omi",), 40, names, strength, dict(page, rot180=page["rot180"][:40])),
    }
    main["chongqing"]["blank"]["gain5_pulse"][:3] = True  # three blank pictures do not pass
    second = {"ptbxl": _made_up_part(rng, st.SECOND_HEADS, 60, ["baseline", "gain5_pulse"], strength, page)}
    second["ptbxl"]["logits"]["gain5_pulse"][:, 5] += 1.5  # the gain change moves the lvh head of the second sample only
    report = st.build_report(_made_up_meta(untrained=("low_voltage",)), "0" * 64, main, second, limit=60, n_boot=50)
    json.loads(st.to_json(report))  # no NaN, plain JSON types
    assert report["model"] == {"name": "made-up", "created_utc": "2026-01-01T00:00:00Z", "backbone": "none", "sha256": "0" * 64}
    assert report["input_check"] == {"task": "aux_ecg_page", "threshold": 0.5} and report["limit"] == 60
    assert report["rule"] is st.RULE and "created_utc" not in report
    assert report["samples"]["main"]["n"] == 100 and report["samples"]["second"]["experiments"] == ["baseline", "gain5_pulse"]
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
    # rot180: the input check passes 20 of 60 and 20 of 40 pictures (40 of 100) and the heads know nothing.
    assert turned["input_check_pass"] == {"all": 0.4, "ptbxl": 0.3333, "chongqing": 0.5} and turned["n_pictures"] == 100
    assert turned["class"] == "B" and turned["accuracy_kept"] is False and turned["max_auroc_drop"] > 0.3 and turned["max_auroc_drop_head"] in st.SHORT
    assert set(turned["heads"]) == set(st.SHORT) and "second_sample" not in turned
    assert all(0.2 < h["auroc"] < 0.8 and h["auroc_change_ci95"][1] < 0 for h in turned["heads"].values())
    # gain5_pulse: the same logits as the baseline, so nothing moves; blank pictures count as not passed.
    assert gain["class"] == "A" and gain["accuracy_kept"] is True and gain["max_auroc_drop"] == 0 and gain["max_mean_shift_points"] == 0
    assert gain["n_blank"] == 3 and gain["input_check_pass"] == {"all": 0.97, "ptbxl": 1.0, "chongqing": 0.925}
    assert gain["heads"]["av_block_1"]["n"] == 60 and gain["heads"]["av_block_1"]["band_changed"] == 0 and gain["heads"]["av_block_1"]["mean_shift_points"] == 0
    # The second sample is outside the class: its lvh head moved, the class of the five main heads stays A.
    assert gain["heads"]["lvh"]["mean_shift_points"] > 5 and gain["heads"]["lvh"]["band_changed"] > 0
    assert gain["second_sample"]["accuracy_kept"] is False and gain["second_sample"]["max_mean_shift_head"] == "lvh" and gain["second_sample"]["max_auroc_drop"] == 0
    # The pictures with two ECGs are also scored against the labels of the second ECG.
    assert all("auroc_other_ecg" in h for h in two["heads"].values()) and "auroc_other_ecg" not in gain["heads"]["omi"]
    y, p = main["chongqing"]["frame"]["y_omi"].to_numpy(), 1 / (1 + np.exp(-main["chongqing"]["logits"]["stacked"][:, 4].astype(float)))
    assert two["heads"]["omi"]["auroc_other_ecg"] == pytest.approx(roc_auc_score(np.roll(y, -20), p), abs=1e-4)
    assert two["heads"]["omi"]["auroc"] == pytest.approx(roc_auc_score(y, p), abs=1e-4)
    notes = st.table_notes(report)  # the table itself cannot show this
    assert len(notes) == 1 and "gain5_pulse" in notes[0] and "rot180" not in notes[0] and st.table_notes(TINY_REPORT) == []
    table = st.markdown_table(report).splitlines()
    assert len(table) == 2 + len(names) and table[3].startswith("| Upside down (180 degrees) | 40.0 |") and table[3].endswith("| B |")
    # Without the second sample, and with a main head that is not trained.
    alone = st.build_report(_made_up_meta(untrained=("omi",)), "0" * 64, main, None, n_boot=20)
    assert alone["samples"]["second"] is None and alone["limit"] is None
    assert all("omi" not in e["heads"] and "lvh" not in e["heads"] for e in alone["experiments"])
    assert "| n/a |" in st.markdown_table(alone).splitlines()[2]
    # A model without an input check stops nothing: only blank pictures do not pass, class B cannot occur, and a note says so.
    no_check = _made_up_meta()
    no_check.input_check = None
    open_report = st.build_report(no_check, "0" * 64, main, None, n_boot=20)
    open_rows = {e["name"]: e for e in open_report["experiments"]}
    assert open_report["input_check"] is None and open_rows["rot180"]["input_check_pass"]["all"] == 1.0 and open_rows["rot180"]["class"] == "C"
    assert open_rows["gain5_pulse"]["input_check_pass"] == {"all": 0.97, "ptbxl": 1.0, "chongqing": 0.925}
    assert st.table_notes(open_report) == [st.NO_INPUT_CHECK] and "no input check" in st.NO_INPUT_CHECK and st.NO_INPUT_CHECK not in notes


# ---- the script as a whole ---------------------------------------------------------------------


def _made_up_data(folder: Path) -> None:
    """A data folder with the columns the samples need: 400 + 200 test ECGs that share 6 made-up signals.

    Some ECGs have two labels (rows 40 to 49: atrial fibrillation and LBBB; rows 270 to 279: LV
    hypertrophy and AV block), so a sample that did not skip the ECGs it already holds would
    hold one twice.
    """
    signals = np.stack([np.round(_signal(k) * 1000) for k in range(6)]).astype(np.int16)
    block = lambda n, a, b: ((np.arange(n) >= a) & (np.arange(n) < b)).astype(float)  # noqa: E731
    n = 400
    ptbxl = pd.DataFrame({
        "ecg_uid": [f"ptbxl:{i:04d}" for i in range(n)], "split": "test", "sig_index": np.arange(n) % 6,
        "y_afib_flutter": block(n, 0, 50), "y_lbbb": block(n, 40, 90), "y_mi_any": block(n, 90, 140), "y_normal_ecg": block(n, 140, 210),
        "y_lvh": block(n, 210, 280), "y_low_voltage": block(n, 280, 290), "y_av_block_1": block(n, 270, 340),
    })
    train = ptbxl.iloc[:30].assign(split="train", ecg_uid=[f"ptbxl:t{i}" for i in range(30)])
    n = 200
    chongqing = pd.DataFrame({"ecg_uid": [f"cq:{i:04d}" for i in range(n)], "split": "test", "sig_index": np.arange(n) % 6, "y_omi": block(n, 0, 70)})
    chongqing.loc[190:, "y_omi"] = NAN
    for name, frame in (("ptbxl", pd.concat([train, ptbxl])), ("chongqing", chongqing)):
        (folder / name).mkdir(parents=True)
        frame.iloc[::-1].to_csv(folder / name / "manifest.csv", index=False)  # last row first: the samples must not depend on the row order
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
    assert main["chongqing"]["ecg_uid"].is_unique and main["chongqing"]["y_omi"].notna().all()
    p = main["ptbxl"]
    assert (p["y_afib_flutter"].iloc[:40] == 1).all() and (p["y_lbbb"].iloc[40:75] == 1).all() and (p["y_mi_any"].iloc[75:120] == 1).all() and (p["y_normal_ecg"].iloc[120:180] == 1).all()
    c = main["chongqing"]["y_omi"].to_numpy()
    assert (c[:60] == 1).all() and (c[60:] == 0).all()
    assert (second["y_lvh"].iloc[:60] == 1).all() and (second["y_low_voltage"].iloc[60:70] == 1).all() and (second["y_av_block_1"].iloc[70:110] == 1).all()
    # The seeds and the order of the draws are part of the test: another seed, or another order, gives other
    # ECGs than the run of the README. These are the first and the last picks on the made-up data.
    assert st.SEED == 20261224
    assert list(p["ecg_uid"].iloc[:4]) == ["ptbxl:0036", "ptbxl:0008", "ptbxl:0010", "ptbxl:0041"] and list(p["ecg_uid"].iloc[-2:]) == ["ptbxl:0372", "ptbxl:0214"]
    assert list(main["chongqing"]["ecg_uid"].iloc[:4]) == ["cq:0015", "cq:0024", "cq:0030", "cq:0003"] and list(main["chongqing"]["ecg_uid"].iloc[-2:]) == ["cq:0105", "cq:0160"]
    assert list(second["ecg_uid"].iloc[:4]) == ["ptbxl:0271", "ptbxl:0225", "ptbxl:0255", "ptbxl:0238"] and list(second["ecg_uid"].iloc[-2:]) == ["ptbxl:0103", "ptbxl:0010"]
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
    # A model file that onnxruntime cannot read.
    broken = tmp_path / "broken_model"
    _load_script("make_dummy_model").build_dummy(broken)
    (broken / "model.onnx").write_bytes(b"not a model")
    assert st.main(["--out", str(out), "--data-dir", str(made_up_data), "--model-dir", str(broken)]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error:") and "could not be loaded" in err[0] and not out.exists()


def test_an_output_that_cannot_be_written_is_refused_before_the_run(tmp_path, capsys):
    """Neither the data nor the model is there. The error names the output, so the check comes before the run."""
    (tmp_path / "a_file").write_text("x")
    nothing = ["--data-dir", str(tmp_path / "no_data"), "--model-dir", str(tmp_path / "no_model")]
    for args, reason in (
        (["--out", str(tmp_path / "a_file" / "report.json")], "cannot be written"),  # below a file
        (["--out", str(tmp_path)], "is a folder"),
        (["--out", str(tmp_path / "report.json"), "--logits-out", str(tmp_path / "a_file" / "logits.npz")], "cannot be written"),
    ):
        assert st.main(args + nothing) == 2
        err = capsys.readouterr().err.strip().splitlines()
        assert len(err) == 1 and err[0].startswith("error:") and reason in err[0], args
    # A folder that does not exist yet is fine. It is made when the report is written, not before.
    st.check_output(tmp_path / "new" / "deeper" / "report.json")
    st.check_output(tmp_path / "report.json")
    assert st.main(["--out", str(tmp_path / "new" / "deeper" / "report.json")] + nothing) == 2
    assert capsys.readouterr().err.startswith("error: data not found") and not (tmp_path / "new").exists()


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


def test_a_model_without_an_input_check_gets_a_note(tmp_path, made_up_data, capsys):
    model_dir = tmp_path / "model"
    _, meta_path = _load_script("make_dummy_model").build_dummy(model_dir)
    meta = json.loads(meta_path.read_text())
    del meta["input_check"]
    meta_path.write_text(json.dumps(meta))
    args = ["--model-dir", str(model_dir), "--data-dir", str(made_up_data), "--out", str(tmp_path / "report.json"), "--limit", "2", "--only", "dark_invert", "--workers", "1"]
    cv_threads = cv2.getNumThreads()
    try:
        assert st.main(args) == 0
        plain = capsys.readouterr()
        assert st.main(args + ["--table"]) == 0
        with_table = capsys.readouterr()
    finally:
        cv2.setNumThreads(cv_threads)
        st._STATE.clear()
    report = json.loads((tmp_path / "report.json").read_text())
    dark = report["experiments"][1]
    # With the input check of the placeholder the dark pictures do not pass (0.0, class B, see the test above).
    assert report["input_check"] is None and dark["name"] == "dark_invert" and dark["input_check_pass"]["all"] == 1.0 and dark["class"] in ("A", "C")
    assert plain.out == "" and plain.err.count(st.NO_INPUT_CHECK) == 1  # said once, with or without the table
    assert len(with_table.out.splitlines()) == 4 and with_table.err.count(st.NO_INPUT_CHECK) == 1


def test_the_run_scores_each_ecg_with_its_own_signal_second_ecg_and_random_generator(tmp_path, made_up_data):
    """Row i of the saved logits belongs to ECG i of its part: the pictures are drawn again here and scored directly."""
    model_dir = tmp_path / "model"
    _load_script("make_dummy_model").build_dummy(model_dir)
    names, limit = ["baseline", "photocopy", "gain5_pulse", "stacked"], 4
    cv_threads = cv2.getNumThreads()
    try:
        _, arrays = st.run(model_dir, made_up_data, names, limit=limit, workers=1, n_boot=20, log=lambda text: None)
        meta, session = st.load_model(model_dir)
        main, second = st.load_main_sample(made_up_data), st.load_second_sample(made_up_data)
        # (sample, data set, number of the part in the seed of the random changes, ECGs, experiments)
        parts = [("main", "ptbxl", 0, main["ptbxl"], names), ("main", "chongqing", 1, main["chongqing"], names), ("second", "ptbxl", 2, second["ptbxl"], ["baseline", "gain5_pulse"])]
        other_signal = 0
        for sample, dataset, part_number, frame, part_names in parts:
            store = np.load(made_up_data / dataset / "signals.npy")  # int16 microvolts
            index = frame["sig_index"].to_numpy()[:limit]
            for i in range(limit):
                j = (i + limit // 2) % limit  # the second ECG of the pictures with two ECGs
                other_signal += int(index[i] != index[j] and "stacked" in part_names)
                pictures = st.make_pictures(store[index[i]] / np.float32(1000), store[index[j]] / np.float32(1000), i, lambda name: np.random.default_rng([st.SEED, part_number, i, sum(name.encode())]))
                for name in part_names:
                    (expected,) = session.run([meta.output_name], {meta.input_name: model_input(pictures[name](), meta.spec).tensor})
                    saved = arrays[f"{sample}/{dataset}/{name}/logits"]
                    assert saved.shape == (limit, len(meta.tasks)) and np.allclose(saved[i], expected[0], rtol=0, atol=1e-6), (sample, dataset, name, i)
        assert other_signal >= 4  # so a run that drew the same ECG twice would be noticed
    finally:
        cv2.setNumThreads(cv_threads)
        st._STATE.clear()


def test_two_worker_processes_give_the_numbers_of_one_process(tmp_path, made_up_data):
    model_dir = tmp_path / "model"
    _load_script("make_dummy_model").build_dummy(model_dir)
    common = ["--model-dir", str(model_dir), "--data-dir", str(made_up_data), "--limit", "6", "--only", "photocopy,gain5_pulse,stacked"]
    cv_threads = cv2.getNumThreads()
    try:
        assert st.main(common + ["--workers", "1", "--out", str(tmp_path / "one.json"), "--logits-out", str(tmp_path / "one.npz")]) == 0
    finally:
        cv2.setNumThreads(cv_threads)
        st._STATE.clear()
    command = [sys.executable, str(ROOT / "scripts" / "stress_test.py"), *common, "--workers", "2", "--out", str(tmp_path / "two.json"), "--logits-out", str(tmp_path / "two.npz")]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    one, two = json.loads((tmp_path / "one.json").read_text()), json.loads((tmp_path / "two.json").read_text())
    assert one.pop("created_utc") and two.pop("created_utc") and one == two
    a, b = np.load(tmp_path / "one.npz"), np.load(tmp_path / "two.npz")
    assert sorted(a.files) == sorted(b.files) and len(a.files) == 2 * (2 * 4 + 2)
    assert all(np.array_equal(a[k], b[k]) for k in a.files)


def _worker_processes(parent: int) -> list[int]:
    """Process numbers of the worker processes that `parent` started (Linux: read from /proc)."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()  # state, parent process, ...
            command = (entry / "cmdline").read_bytes()
        except OSError:  # the process ended while we looked
            continue
        if int(fields[1]) == parent and b"spawn_main" in command:
            found.append(int(entry.name))
    return found


def test_a_killed_worker_ends_the_run_with_one_line(tmp_path, made_up_data):
    """A worker that is killed (out of memory, for example) must not leave the run waiting for ever."""
    if not Path("/proc/self/stat").is_file():
        pytest.skip("needs /proc to find the worker processes")
    model_dir, out = tmp_path / "model", tmp_path / "report.json"
    _load_script("make_dummy_model").build_dummy(model_dir)
    # All ECGs of the made-up data: long enough that the run is not over before the worker is killed.
    command = [sys.executable, str(ROOT / "scripts" / "stress_test.py"), "--model-dir", str(model_dir), "--data-dir", str(made_up_data), "--out", str(out), "--workers", "2"]
    run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
    workers: list[int] = []
    try:
        deadline = time.time() + 120
        while len(workers) < 2 and run.poll() is None and time.time() < deadline:
            time.sleep(0.2)
            workers = _worker_processes(run.pid)
        assert len(workers) == 2, f"the run did not start two workers (exit code {run.poll()})"
        os.kill(workers[0], signal.SIGKILL)
        _, err = run.communicate(timeout=60)  # without the check the run waits here until the timeout
    finally:
        if run.poll() is None:
            run.kill()
            run.communicate()
        for pid in workers:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass  # already gone
    lines = err.strip().splitlines()
    assert run.returncode == 2 and lines[-1].startswith("error: a worker process ended") and not out.exists(), err
    assert sum(line.startswith("error:") for line in lines) == 1 and "Traceback" not in err


def test_end_to_end_on_the_real_data_with_the_web_model(tmp_path):
    data, model = ROOT / "data" / "processed", ROOT / "web" / "model"
    needed = [data / d / f for d in st.DATASETS for f in ("manifest.csv", "signals.npy")] + [model / "model.onnx", model / "model_meta.json"]
    if not all(p.is_file() for p in needed):
        pytest.skip("needs data/processed (PTB-XL and Chongqing) and web/model")
    out, saved = tmp_path / "report.json", tmp_path / "logits.npz"
    command = [sys.executable, str(ROOT / "scripts" / "stress_test.py"), "--model-dir", str(model), "--out", str(out), "--logits-out", str(saved), "--limit", "2", "--only", "rot180,gain5_pulse", "--workers", "2", "--table"]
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
    # The numbers are those of an upload. The clean page of every ECG is drawn here, written as a PNG
    # file and sent through model_input_from_bytes and onnxruntime: that gives the logits the run saved.
    if st.file_sha256(model / "model.onnx") != report["model"]["sha256"]:
        pytest.skip("web/model was replaced while the test ran")
    meta, session = st.load_model(model)
    logits, sample = np.load(saved), st.load_main_sample(data)
    for dataset in st.DATASETS:
        store = np.load(data / dataset / "signals.npy", mmap_mode="r")  # int16 microvolts
        for i in range(2):
            clean = render_page(store[int(sample[dataset]["sig_index"].iloc[i])] / np.float32(1000), RenderParams(), np.random.default_rng(0))
            for name, picture in (("baseline", clean), ("rot180", clean[::-1, ::-1])):
                png = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(picture)).save(png, "PNG")
                (expected,) = session.run([meta.output_name], {meta.input_name: model_input_from_bytes(png.getvalue(), meta.spec).tensor})
                assert np.allclose(logits[f"main/{dataset}/{name}/logits"][i], expected[0], rtol=0, atol=1e-4), (dataset, name, i)
