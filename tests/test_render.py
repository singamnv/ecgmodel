"""Tests for the ECG page renderer, the photo style augmentation, and the non-ECG images (ecgai.render)."""
import inspect
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
from scipy.stats import ks_2samp

from ecgai.core import FS, LEADS, N_SAMPLES
from ecgai.render import (
    CABRERA,
    NON_ECG_KINDS,
    PROFILES,
    RenderParams,
    augment_photo,
    lead_grid,
    page_layout,
    present_signal,
    render_non_ecg,
    render_page,
    render_training_image,
    sample_params,
)

T = np.arange(N_SAMPLES) / FS


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@lru_cache(maxsize=None)
def _sampled(profile: str, n: int = 4000) -> tuple[RenderParams, ...]:
    """The page styles of seeds 0 to n - 1. Cached because several tests look at the same sample; do not modify them."""
    return tuple(sample_params(_rng(seed), profile) for seed in range(n))


def _standard_scale(p: RenderParams) -> bool:
    return p.gain_mm_per_mv == 10.0 and p.speed_mm_per_s == 25.0


def _training_params(seed: int, profile: str) -> RenderParams:
    """The page style that render_training_image(sig, _rng(seed), profile) uses (its first child generator)."""
    seeds = _rng(seed).integers(0, 2**63 - 1, size=3)
    return sample_params(np.random.default_rng(int(seeds[0])), profile)


def _ecg_like(seed: int = 0) -> np.ndarray:
    """A rough synthetic 12-lead signal: narrow spikes once a second plus slow waves, float32 [12, 2500] mV."""
    rng = _rng(seed)
    beat = np.exp(-(((T % 1.0) - 0.3) / 0.012) ** 2) - 0.25 * np.exp(-(((T % 1.0) - 0.34) / 0.02) ** 2)
    wave = 0.2 * np.exp(-(((T % 1.0) - 0.6) / 0.07) ** 2)
    amp = rng.uniform(-1.5, 1.5, size=(12, 1))
    return (amp * beat[None, :] + wave[None, :] + 0.01 * rng.standard_normal((12, N_SAMPLES))).astype(np.float32)


def _smooth_lead_ii() -> np.ndarray:
    """Zero everywhere except a smooth, aperiodic-looking wave in lead II (peak about 0.5 mV)."""
    sig = np.zeros((12, N_SAMPLES), np.float32)
    sig[LEADS.index("II")] = 0.4 * np.sin(2 * np.pi * 1.3 * T) + 0.1 * np.sin(2 * np.pi * 0.31 * T + 1.0)
    return sig


def _trace_rows(img: np.ndarray, seg: dict, half_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Recover the trace from pixels: for each pixel column of a segment, the ink-weighted mean row.

    Uses the red channel so a red or pink grid (bright in red) does not count as ink.
    Returns (columns [n], rows [n]) in px.
    """
    x_lo, x_hi = int(np.ceil(seg["x0"])) + 1, int(np.floor(seg["x1"])) - 2
    y_lo, y_hi = int(round(seg["baseline_y"] - half_px)), int(round(seg["baseline_y"] + half_px)) + 1
    ink = np.clip(255.0 - img[y_lo:y_hi, x_lo:x_hi, 0].astype(np.float64) - 60.0, 0.0, None)
    assert (ink.sum(axis=0) > 0).all(), "a pixel column of the segment has no trace ink"
    rows = (ink * np.arange(y_lo, y_hi)[:, None]).sum(axis=0) / ink.sum(axis=0)
    return np.arange(x_lo, x_hi), rows


def _expected_rows(cols: np.ndarray, seg: dict, geo: dict, sig: np.ndarray) -> np.ndarray:
    """The documented mapping: t = t0 + (x - x0) / (speed * ppm), y = baseline - sign * v * gain * ppm."""
    ppm, speed, gain = geo["px_per_mm"], geo["speed_mm_per_s"], geo["gain_mm_per_mv"]
    t = seg["t0"] + (cols - seg["x0"]) / (speed * ppm)
    return seg["baseline_y"] - seg["sign"] * np.interp(t, T, sig[seg["lead_index"]]) * gain * ppm


def _rhythm(geo: dict) -> dict:
    return next(s for s in geo["segments"] if s["kind"] == "rhythm")


# ---------------------------------------------------------------------------------------------
# API, determinism, shapes
# ---------------------------------------------------------------------------------------------
def test_public_api_and_profiles():
    assert PROFILES == ("clean", "train", "eval_photo", "eval_varied")
    assert inspect.signature(render_training_image).parameters["min_long_side"].default is None  # default: today's sizes
    with pytest.raises(ValueError):
        sample_params(_rng(), "nope")
    with pytest.raises(ValueError):
        render_page(np.zeros((12, 100), np.float32), RenderParams(), _rng())


def test_clean_profile_is_fixed_and_ignores_rng():
    sig = _ecg_like()
    p = sample_params(_rng(1), "clean")
    assert p == RenderParams() and not p.photo and p.header == ()
    assert (p.px_per_mm, p.speed_mm_per_s, p.gain_mm_per_mv, p.rhythm_leads, p.sequential) == (4.0, 25.0, 10.0, ("II",), True)
    a = render_training_image(sig, _rng(1), "clean")
    b = render_training_image(sig, _rng(999), "clean")
    assert a.dtype == np.uint8 and a.shape == (760, 1080, 3)
    np.testing.assert_array_equal(a, b)
    # white paper, black trace, red-pink grid
    assert tuple(a[2, 2]) == (255, 255, 255) and a.min() == 0
    major = a[2, 20].astype(int)
    assert major[0] > major[1] + 80 and major[0] > major[2] + 80


@pytest.mark.parametrize("profile", ["train", "eval_photo", "eval_varied"])
def test_determinism_per_seed_and_variation_across_seeds(profile):
    sig = _ecg_like()
    for seed in range(4):
        a = render_training_image(sig, _rng(seed), profile)
        b = render_training_image(sig, _rng(seed), profile)
        assert a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3
        assert min(a.shape[:2]) >= 200 and max(a.shape[:2]) <= 2400
        np.testing.assert_array_equal(a, b)
    a = render_training_image(sig, _rng(10), profile)
    b = render_training_image(sig, _rng(11), profile)
    assert a.shape != b.shape or not np.array_equal(a, b)


def test_one_generator_gives_a_new_image_on_every_call():
    sig, rng = _ecg_like(), _rng(3)
    a = render_training_image(sig, rng, "train")
    b = render_training_image(sig, rng, "train")
    assert a.shape != b.shape or not np.array_equal(a, b)


def test_eval_photo_always_applies_moderate_photo_augmentation():
    for seed in range(30):
        p = sample_params(_rng(seed), "eval_photo")
        assert p.photo and p.photo_strength == pytest.approx(0.7)
        assert p.layout in {"3x4_1r", "3x4", "3x4_3r", "6x2", "12x1"}
    photo = [sample_params(_rng(seed), "train").photo for seed in range(300)]
    assert 0.45 < np.mean(photo) < 0.75


def test_every_layout_renders():
    sig = _ecg_like()
    expected = {"3x4_1r", "3x4", "3x4_3r", "6x2", "12x1", "cabrera_6x2", "cabrera_12x1", "cabrera_3x4_1r", "rare_rhythm_alt", "rare_shuffled", "rare_6x2_1r", "rare_3x4_2r"}
    seen: dict[str, RenderParams] = {}
    for seed in range(8000):  # the rarest layout has a share of about 0.1 percent
        p = sample_params(_rng(seed), "train")
        seen.setdefault(p.layout, p)
        if expected <= set(seen):
            break
    assert expected <= set(seen), f"never sampled: {expected - set(seen)}"
    for name, p in seen.items():
        p = replace(p, px_per_mm=2.5, crop=(0.0, 0.0, 0.0, 0.0), trace_cut_mm=(0.0, 0.0, 0.0, 0.0))
        img, geo = render_page(sig, p, _rng(), return_geometry=True)
        assert img.dtype == np.uint8 and img.shape == (geo["height"], geo["width"], 3), name
        n_cols = len(p.lead_grid[0])
        assert len(geo["segments"]) == 12 + len(p.rhythm_leads), name
        assert sorted(s["lead"].lstrip("-") for s in geo["segments"] if s["kind"] == "lead") == sorted(LEADS), name
        for s in geo["segments"]:
            assert 0 <= s["x0"] < s["x1"] <= geo["width"] and 0 < s["baseline_y"] < geo["height"], name
            span = 10.0 * 25.0 / p.speed_mm_per_s / (n_cols if s["kind"] == "lead" else 1)
            assert s["t1"] - s["t0"] <= span + 1e-9 and s["t1"] <= 10.0, name
        assert len(np.unique(img.reshape(-1, 3), axis=0)) > 1, name  # something was drawn


def test_layout_frequencies_follow_the_design():
    n = 3000
    layouts = [sample_params(_rng(seed), "train") for seed in range(n)]
    frac = lambda cond: sum(1 for p in layouts if cond(p)) / n  # noqa: E731
    assert 0.40 < frac(lambda p: p.layout == "3x4_1r") < 0.50
    assert 0.08 < frac(lambda p: p.layout == "6x2") < 0.16
    assert 0.05 < frac(lambda p: p.layout == "12x1") < 0.11
    assert 0.84 < frac(lambda p: p.speed_mm_per_s == 25.0) < 0.92
    assert 0.76 < frac(lambda p: p.gain_mm_per_mv == 10.0) < 0.86
    assert 0.03 < frac(lambda p: p.grid_style == "none") < 0.10
    assert 0.015 < frac(lambda p: sum(p.background) < 150) < 0.05  # dark, monitor style pages
    assert 0.02 < frac(lambda p: p.clip_rows) < 0.09  # machines that clip tall complexes are rare
    assert all(2.0 <= p.px_per_mm <= 6.0 for p in layouts)


# ---------------------------------------------------------------------------------------------
# Physical correctness
# ---------------------------------------------------------------------------------------------
FIDELITY_CASES = {
    "clean": RenderParams(),
    "no_grid": RenderParams(grid_style="none", label_mode="none"),
    "no_grid_50mm_s_5mm_mv_bold": RenderParams(grid_style="none", label_mode="none", px_per_mm=3.3, speed_mm_per_s=50.0, gain_mm_per_mv=5.0, trace_width_px=2.0),
    "no_grid_20mm_mv_bolder": RenderParams(grid_style="none", label_mode="none", px_per_mm=5.7, gain_mm_per_mv=20.0, trace_width_px=3.0),
    "no_grid_jagged": RenderParams(grid_style="none", label_mode="none", px_per_mm=2.6, trace_antialiased=False),
    "no_grid_cropped": RenderParams(grid_style="none", label_mode="none", px_per_mm=3.1, margin_mm=(9.0, 12.0, 7.0, 11.0), crop=(0.6, 0.8, 0.5, 0.9)),
}


@pytest.mark.parametrize("case", list(FIDELITY_CASES))
def test_trace_position_matches_time_and_amplitude_formula(case):
    sig = _smooth_lead_ii()
    img, geo = render_page(sig, FIDELITY_CASES[case], _rng(), return_geometry=True)
    seg = _rhythm(geo)
    assert seg["lead"] == "II" and (seg["t0"], seg["t1"]) == (0.0, 10.0 * 25.0 / geo["speed_mm_per_s"])
    ppm = geo["px_per_mm"]
    assert seg["x1"] - seg["x0"] == pytest.approx((seg["t1"] - seg["t0"]) * geo["speed_mm_per_s"] * ppm)
    cols, rows = _trace_rows(img, seg, half_px=0.55 * geo["gain_mm_per_mv"] * ppm + 4)
    want = _expected_rows(cols, seg, geo, sig)
    err = rows - want
    assert np.abs(err).mean() < 1.5, f"mean abs error {np.abs(err).mean():.2f} px"
    assert abs(err.mean()) < 0.5, f"bias {err.mean():.2f} px"
    assert np.corrcoef(rows, want)[0, 1] > 0.99
    assert len(cols) > 0.95 * (seg["x1"] - seg["x0"])


def test_column_segments_are_drawn_from_their_own_time_window():
    """A lead in column c shows its own 2.5 s slice at the documented position (aVL: column 1, V5: column 3)."""
    sig = np.zeros((12, N_SAMPLES), np.float32)
    for name in ("aVL", "V5"):
        sig[LEADS.index(name)] = _smooth_lead_ii()[LEADS.index("II")]
    p = RenderParams(grid_style="none", label_mode="none", cal_pulse="none", separators="none", rhythm_leads=())
    img, geo = render_page(sig, p, _rng(), return_geometry=True)
    for name, col in (("aVL", 1), ("V5", 3)):
        seg = next(s for s in geo["segments"] if s["lead"] == name)
        assert (seg["col"], seg["t0"], seg["t1"]) == (col, 2.5 * col, 2.5 * col + 2.5)
        cols, rows = _trace_rows(img, seg, half_px=0.55 * geo["gain_mm_per_mv"] * geo["px_per_mm"] + 4)
        want = _expected_rows(cols, seg, geo, sig)
        assert np.abs(rows - want).mean() < 1.5 and np.corrcoef(rows, want)[0, 1] > 0.99
        # The same pixels compared with the wrong (first) time window must not match.
        wrong = _expected_rows(cols, {**seg, "t0": 0.0}, geo, sig)
        assert np.abs(rows - wrong).mean() > 3.0


def _peak_row(img: np.ndarray, seg: dict) -> int:
    """Topmost row with trace ink inside a segment's columns (px)."""
    dark = img[:, int(seg["x0"]) + 2 : int(seg["x1"]) - 2, 0] < 100
    return int(np.flatnonzero(dark.any(axis=1)).min())


def _spikes(leads: tuple[str, ...], mv: float) -> np.ndarray:
    """Triangular 80 ms waves of the given height once a second in the named leads, float32 [12, 2500] mV."""
    sig = np.zeros((12, N_SAMPLES), np.float32)
    shape = np.clip(1.0 - np.abs((T % 1.0) - 0.5) / 0.04, 0.0, None)
    for name in leads:
        sig[LEADS.index(name)] = mv * shape
    return sig


def test_tall_complexes_are_drawn_in_full():
    """QRS voltage carries diagnostic information, so the page must not cut tall waves off."""
    base = RenderParams(grid_style="none", label_mode="none", cal_pulse="none")
    for mv in (3.9, -2.9):  # top row upward, bottom row downward: the two places a page edge could cut
        sig = _spikes(("I", "V4", "II"), mv)
        img, geo = render_page(sig, base, _rng(), return_geometry=True)
        px_per_mv = geo["gain_mm_per_mv"] * geo["px_per_mm"]
        if mv > 0:
            for name in ("I", "V4"):
                seg = next(s for s in geo["segments"] if s["lead"] == name and s["kind"] == "lead")
                assert abs(_peak_row(img, seg) - (seg["baseline_y"] - mv * px_per_mv)) <= 1.5, name
        else:
            seg = _rhythm(geo)
            dark = img[:, int(seg["x0"]) + 2 : int(seg["x1"]) - 2, 0] < 100
            lowest = int(np.flatnonzero(dark.any(axis=1)).max())
            assert abs(lowest - (seg["baseline_y"] - mv * px_per_mv)) <= 1.5

    # A page that clips rows still shows 2.5 mV (more when the row is taller than that).
    img, geo = render_page(_spikes(("II",), 3.9), replace(base, clip_rows=True, lead_grid=lead_grid(LEADS, 1), rhythm_leads=(), row_height_mm=14.0), _rng(), return_geometry=True)
    seg = next(s for s in geo["segments"] if s["lead"] == "II")
    assert abs(_peak_row(img, seg) - (seg["baseline_y"] - 2.5 * geo["gain_mm_per_mv"] * geo["px_per_mm"])) <= 1.5


# ---------------------------------------------------------------------------------------------
# The layout must not give the gain away (review finding R1)
# ---------------------------------------------------------------------------------------------
_LAYOUT_NUMBERS = ("band_top_mm", "band_bottom_mm", "row_pitch_mm", "height_mm", "n_rows")


@pytest.mark.parametrize("profile", ["train", "eval_photo", "eval_varied"])
def test_layout_numbers_have_the_same_distribution_at_every_gain(profile):
    """Paper above the first and below the last trace, row distance, and page height tell nothing about the gain.

    Before the fix a page with less than 35 mm above the first baseline or less than 30 mm below the
    last one was a half gain page in 94 percent of the cases and never a standard gain page.
    """
    pages = _sampled(profile)
    gain = np.array([p.gain_mm_per_mv for p in pages])
    layouts = [page_layout(p) for p in pages]
    numbers = {name: np.array([float(lay[name]) for lay in layouts]) for name in _LAYOUT_NUMBERS}
    assert set(np.unique(gain)) == {5.0, 10.0, 20.0}
    # The one exception: pages with twelve rows are never drawn at double gain (rows too close).
    dense = numbers["n_rows"] == 12
    assert dense.sum() >= 100 and not (dense & (gain == 20.0)).any()
    assert (dense & (gain == 5.0)).any() and (dense & (gain == 10.0)).any()
    for other in (5.0, 20.0):
        assert (gain == other).sum() >= 100
        for name, values in numbers.items():
            test = ks_2samp(values[(gain == 10.0) & ~dense], values[(gain == other) & ~dense])
            assert test.pvalue > 0.002, f"{name} differs between 10 and {other:g} mm/mV (KS distance {test.statistic:.3f})"
    old_rule = (numbers["band_top_mm"] < 35.0) | (numbers["band_bottom_mm"] < 30.0)
    share = {g: float(old_rule[gain == g].mean()) for g in (5.0, 10.0, 20.0)}
    assert max(share.values()) - min(share.values()) < 0.12, share
    for g in (5.0, 10.0, 20.0):  # pages cropped close to the traces exist at every gain
        assert (numbers["band_top_mm"][gain == g] < 20.0).mean() > 0.005, g
        assert (numbers["band_bottom_mm"][gain == g] < 20.0).mean() > 0.005, g
    whole = np.array([not any(p.trace_cut_mm) for p in pages])  # a cut into the traces can remove the first row
    assert 5.0 < numbers["band_top_mm"][whole].min() < 12.0 and numbers["band_top_mm"].max() > 60.0


def test_page_layout_does_not_use_the_gain_and_matches_the_drawn_page():
    """page_layout is what the tests above measure, so it must agree with render_page."""
    sig = np.zeros((12, N_SAMPLES), np.float32)
    train = _sampled("train")
    cut = [p for p in train if any(p.trace_cut_mm)][:8]
    for p in list(train[:40]) + cut:
        half, double = page_layout(replace(p, gain_mm_per_mv=5.0)), page_layout(replace(p, gain_mm_per_mv=20.0))
        for name in ("width_mm", "height_mm", "band_top_mm", "band_bottom_mm", "row_pitch_mm", "baselines_mm", "n_rows"):
            assert half[name] == double[name], name
        p = replace(p, px_per_mm=2.5)
        lay = page_layout(p)
        img, geo = render_page(sig, p, _rng(), return_geometry=True)
        assert img.shape[1] == pytest.approx(lay["width_mm"] * 2.5, abs=0.01) and img.shape[0] == pytest.approx(lay["height_mm"] * 2.5, abs=0.01)
        ys = sorted({round(s["baseline_y"], 6) for s in geo["segments"]})
        assert len(ys) == lay["n_rows"]
        np.testing.assert_allclose(np.array(ys) / 2.5, lay["baselines_mm"], atol=1e-3)
        assert ys[0] / 2.5 == pytest.approx(lay["band_top_mm"], abs=1e-3)
        assert (img.shape[0] - ys[-1]) / 2.5 == pytest.approx(lay["band_bottom_mm"], abs=1e-3)
        assert len(geo["cal_pulses"]) == len(lay["cal_pulses_mm"])
        for cal, (x0, x1, top, base) in zip(sorted(geo["cal_pulses"], key=lambda c: c["baseline_y"]), lay["cal_pulses_mm"]):
            np.testing.assert_allclose([cal["x0"], cal["x1"], cal["top_y"], cal["baseline_y"]], np.array([x0, x1, top, base]) * 2.5, atol=1e-3)


def test_a_page_cropped_close_to_the_first_trace_draws_it_at_the_right_place():
    """plot_pad_mm may be negative: 8 mm of paper above the first baseline here, at any gain."""
    for gain in (5.0, 10.0, 20.0):
        base = RenderParams(grid_style="none", label_mode="none", cal_pulse="none", plot_pad_mm=(-12.0, 5.0), margin_mm=(5.0, 0.0, 5.0, 5.0), gain_mm_per_mv=gain)
        assert page_layout(base)["band_top_mm"] == pytest.approx(8.0)
        fits = 6.0 / gain  # mV: a wave of 6 mm fits into the 8 mm
        img, geo = render_page(_spikes(("I",), fits), base, _rng(), return_geometry=True)
        seg = next(s for s in geo["segments"] if s["lead"] == "I")
        assert seg["baseline_y"] == pytest.approx(8.0 * 4.0)
        assert abs(_peak_row(img, seg) - (seg["baseline_y"] - 6.0 * 4.0)) <= 1.5
        # A taller wave stops at the paper edge, as documented for render_page; the page still renders.
        img, geo = render_page(_spikes(("I",), 4.0 * fits), base, _rng(), return_geometry=True)
        assert _peak_row(img, next(s for s in geo["segments"] if s["lead"] == "I")) <= 1


# ---------------------------------------------------------------------------------------------
# A page with a non-standard scale always shows a calibration pulse (review finding R2)
# ---------------------------------------------------------------------------------------------
def _whole_pulses(p: RenderParams) -> list[tuple[float, float, float, float]]:
    """Calibration pulses that lie fully inside the page image, with more paper around them than
    tight photo framing can remove (1.2 percent of the page per side)."""
    lay = page_layout(p)
    w, h = lay["width_mm"], lay["height_mm"]
    kx, ky = 0.012 * w + 0.5, 0.012 * h + 0.5
    return [c for c in lay["cal_pulses_mm"] if c[0] >= kx and c[1] <= w - kx and c[2] >= ky and c[3] <= h - ky]


@pytest.mark.parametrize("profile", ["train", "eval_photo", "eval_varied"])
def test_nonstandard_gain_or_speed_always_comes_with_a_whole_calibration_pulse(profile):
    """Before the fix 4.8 percent of training pages and 2.2 percent of eval_photo pages had no scale reference."""
    n = 0
    for seed, p in enumerate(_sampled(profile)):
        if _standard_scale(p):
            continue
        n += 1
        assert p.cal_pulse in ("start", "end"), seed
        assert _whole_pulses(p), (seed, p.layout, p.crop, p.trace_cut_mm)
    assert n >= 400
    if profile != "eval_photo":  # the hardest cases are in the sample: cropped pages, and in training cut pages
        assert sum(1 for p in _sampled(profile) if not _standard_scale(p) and any(p.crop)) >= 50
    if profile == "train":
        assert sum(1 for p in _sampled(profile) if not _standard_scale(p) and any(p.trace_cut_mm)) >= 10
    standard_without = sum(1 for p in _sampled(profile) if _standard_scale(p) and p.cal_pulse == "none")
    assert standard_without > 100  # pages at 10 mm/mV and 25 mm/s may still come without a pulse


def test_forced_calibration_pulse_is_drawn_inside_the_image():
    sig = np.zeros((12, N_SAMPLES), np.float32)
    pages = [p for p in _sampled("eval_varied") if not _standard_scale(p)][:40]
    for p in pages:
        p = replace(p, px_per_mm=3.0, grid_style="none", background=(255, 255, 255), trace_color=(0, 0, 0), ink_color=(0, 0, 0), trace_width_px=1.0, trace_antialiased=True, label_mode="none", header=(), footer=("", ""), noise_mv=0.0, mains_mv=0.0)
        img = render_page(sig, p, _rng())
        x0, x1, top, base = (v * 3.0 for v in _whole_pulses(p)[0])
        dark = img[:, :, 0] < 128
        flat_top = dark[int(round(top)) - 1 : int(round(top)) + 2, int(x0) + 2 : int(x1) - 1].any(axis=0)
        assert flat_top.all(), p.layout  # the 1 mV level
        rise = dark[int(top) + 2 : int(base) - 2, int(round(x0)) - 1 : int(round(x0)) + 2].any(axis=1)
        assert rise.all(), p.layout  # the rising edge from the baseline to 1 mV


def test_photo_framing_keeps_a_whole_calibration_pulse_in_the_frame():
    from ecgai.render.augment import Rand, _place_page, _to_frame_points

    n = 0
    modes = set()
    for seed, p in enumerate(_sampled("train")):
        if not p.photo or _standard_scale(p):
            continue
        lay = page_layout(p)
        w, h = lay["width_mm"], lay["height_mm"]
        page = np.full((int(round(h * 2.0)), int(round(w * 2.0)), 3), 255, np.uint8)  # only the page size matters here
        r = Rand(_rng(seed))
        photocopy = r.p(0.04)  # augment_photo draws this first, then places the page
        frame, place, mode = _place_page(page, r, p.photo_strength, scan_like=photocopy)
        oh, ow = frame.shape[:2]
        inside = []
        for x0, x1, top, base in lay["cal_pulses_mm"]:
            pts = _to_frame_points(np.array([[x0 / w, top / h], [x1 / w, top / h], [x1 / w, base / h], [x0 / w, base / h]]), place)
            inside.append(bool((pts >= 0.0).all() and (pts[:, 0] <= ow - 1).all() and (pts[:, 1] <= oh - 1).all()))
        assert any(inside), (seed, mode, p.layout)
        modes.add(mode)
        n += 1
        if n == 250:
            break
    assert n == 250 and modes == {"desk", "tight", "screen"}


def test_text_never_prints_a_limb_and_chest_gain_pair():
    """One gain is used for all leads (split gain is not supported), so no text may suggest two (review finding R4)."""
    import re

    stated = 0
    for profile in ("train", "eval_varied"):
        for p in _sampled(profile):
            text = " | ".join(p.footer) + " | " + " | ".join(line for _, lines in p.header for line in lines)
            assert "Limb" not in text and "Chest" not in text, text
            for value in re.findall(r"([0-9.]+) ?mm/mV", text):
                assert float(value) == p.gain_mm_per_mv, text
                stated += 1
    assert stated > 1000


def test_presented_signal_is_what_is_drawn_when_filters_are_on():
    sig = _smooth_lead_ii()
    sig[LEADS.index("II")] += 0.3  # a DC offset that the baseline filter removes
    p = RenderParams(grid_style="none", label_mode="none", highpass_hz=0.5, lowpass_hz=40.0)
    img, geo = render_page(sig, p, _rng(), return_geometry=True)
    seg = _rhythm(geo)
    cols, rows = _trace_rows(img, seg, half_px=0.6 * geo["gain_mm_per_mv"] * geo["px_per_mm"] + 4)
    shown = geo["presented_mv"]
    assert shown.shape == (12, N_SAMPLES) and abs(float(shown[LEADS.index("II")].mean())) < 0.05
    assert np.abs(rows - _expected_rows(cols, seg, geo, shown)).mean() < 1.0
    clean_geo = render_page(sig, RenderParams(), _rng(), return_geometry=True)[1]
    np.testing.assert_array_equal(clean_geo["presented_mv"], sig)  # the clean profile draws the input as is


def test_calibration_pulse_is_1mv_by_200ms():
    sig = np.zeros((12, N_SAMPLES), np.float32)
    for p in (RenderParams(), RenderParams(px_per_mm=3.0, speed_mm_per_s=50.0, gain_mm_per_mv=5.0, grid_style="none")):
        img, geo = render_page(sig, p, _rng(), return_geometry=True)
        ppm = geo["px_per_mm"]
        assert len(geo["cal_pulses"]) == 4
        for cal in geo["cal_pulses"]:
            assert cal["x1"] - cal["x0"] == pytest.approx(0.2 * p.speed_mm_per_s * ppm)  # 5 mm at 25 mm/s
            assert cal["baseline_y"] - cal["top_y"] == pytest.approx(1.0 * p.gain_mm_per_mv * ppm)  # 10 mm at 10 mm/mV
        cal = geo["cal_pulses"][0]
        dark = img[:, :, 0] < 100
        mid_x = int(round((cal["x0"] + cal["x1"]) / 2))
        top_rows = np.flatnonzero(dark[: int(cal["baseline_y"]) - 3, mid_x])
        assert abs(top_rows.mean() - cal["top_y"]) <= 1.0  # the flat top, measured in the image
        mid_y = int(round((cal["baseline_y"] + cal["top_y"]) / 2))
        edges = np.flatnonzero(dark[mid_y, : int(cal["x1"]) + 6])
        assert abs(edges.min() - cal["x0"]) <= 1.0 and abs(edges.max() - cal["x1"]) <= 1.0
    clean = render_page(sig, RenderParams(), _rng(), return_geometry=True)[1]["cal_pulses"][0]
    assert (clean["x1"] - clean["x0"], clean["baseline_y"] - clean["top_y"]) == (20.0, 40.0)  # 5 mm by 10 mm at 4 px/mm


def test_grid_spacing_clean_page():
    img, geo = render_page(np.zeros((12, N_SAMPLES), np.float32), RenderParams(label_mode="none", cal_pulse="none"), _rng(), return_geometry=True)
    assert geo["grid"]["minor_px"] == 4.0 and geo["grid"]["major_px"] == 20.0
    green = img[:, :, 1].astype(int)
    for line, n in ((green[2, :], img.shape[1]), (green[:, 2], img.shape[0])):  # a row and a column clear of crossings
        np.testing.assert_array_equal(np.flatnonzero(line < 250), np.arange(0, n, 4))  # minor lines every 1 mm
        np.testing.assert_array_equal(np.flatnonzero(line < 120), np.arange(0, n, 20))  # major lines every 5 mm
    assert (geo["grid"]["x0"] % 20.0, geo["grid"]["y0"] % 20.0) == (0.0, 0.0)


@pytest.mark.parametrize("style", ["solid", "dotted", "major_only"])
def test_grid_spacing_fractional_resolution(style):
    ppm = 3.3
    p = RenderParams(px_per_mm=ppm, grid_style=style, grid_full_page=False, grid_minor_alpha=0.2, label_mode="none", cal_pulse="none", margin_mm=(7.3, 6.1, 5.0, 5.0))
    img, geo = render_page(np.zeros((12, N_SAMPLES), np.float32), p, _rng(), return_geometry=True)
    x0, y0, x1, y1 = (int(v) for v in geo["grid"]["rect"])
    assert tuple(img[1, 1]) == (255, 255, 255)  # outside the plot area there is no grid
    y_scan = int(round(geo["grid"]["y0"] + 2.5 * ppm))  # between two horizontal major lines
    depth = 255.0 - img[y_scan, x0:x1, 1].astype(np.float64)
    # A major line off the pixel raster is split over two pixels, so its peak is at least half
    # the full depth; minor lines stay below 0.2 of it.
    strong = depth > 0.3 * depth.max()
    edges = np.flatnonzero(np.diff(np.concatenate([[0], strong.astype(int), [0]])))
    centers = []
    for a, b in zip(edges[::2], edges[1::2]):
        a, b = max(a - 1, 0), min(b + 1, len(depth))  # include the faint anti-aliased flanks
        centers.append((depth[a:b] * np.arange(a, b)).sum() / depth[a:b].sum() + x0)
    centers = np.array(centers)
    assert len(centers) >= 50
    np.testing.assert_allclose(np.diff(centers), 5.0 * ppm, atol=0.3)  # major lines every 5 mm
    assert np.diff(centers).mean() == pytest.approx(5.0 * ppm, abs=0.01)
    k = np.rint((centers - geo["grid"]["x0"]) / (5.0 * ppm))
    np.testing.assert_allclose(centers, geo["grid"]["x0"] + k * 5.0 * ppm, atol=0.2)  # aligned with the stated origin
    if style != "major_only":  # the weaker minor structure repeats every 1 mm
        row = y_scan if style == "solid" else int(round(geo["grid"]["y0"] + 2.0 * ppm))  # dots sit on a minor row
        line = 255.0 - img[row, x0:x1, 1].astype(np.float64)
        spec = np.abs(np.fft.rfft(line - line.mean()))
        freqs = np.fft.rfftfreq(x1 - x0)
        band = (freqs > 1.0 / (1.5 * ppm)) & (freqs < 1.0 / (0.75 * ppm))
        assert 1.0 / freqs[band][np.argmax(spec[band])] == pytest.approx(ppm, rel=0.02)


def test_sequential_windows_show_consecutive_time_slices():
    sig = np.zeros((12, N_SAMPLES), np.float32)
    sig[:, int(2.5 * FS) + 5 : int(5.0 * FS) - 5] = 0.5  # nonzero only in seconds 2.5 to 5
    base = RenderParams(grid_style="none", label_mode="none", cal_pulse="none")
    img, geo = render_page(sig, base, _rng(), return_geometry=True)
    ink = img[:, :, 0] < 128
    lift = 0.5 * geo["gain_mm_per_mv"] * geo["px_per_mm"]
    for s in geo["segments"]:
        if s["kind"] != "lead":
            continue
        assert (s["t0"], s["t1"]) == (2.5 * s["col"], 2.5 * s["col"] + 2.5)
        xa, xb = int(s["x0"]) + 2, int(s["x1"]) - 2
        raised = ink[int(s["baseline_y"] - lift) - 2 : int(s["baseline_y"] - lift) + 3, xa:xb].any(axis=0)
        at_base = ink[int(s["baseline_y"]) - 2 : int(s["baseline_y"]) + 3, xa:xb].any(axis=0)
        if s["col"] == 1:
            assert raised.mean() > 0.9 and at_base.mean() < 0.1, s
        else:
            assert not raised.any() and at_base.all(), s
    # the rhythm strip shows the full 10 s: raised only between x(2.5 s) and x(5 s)
    r = _rhythm(geo)
    row = ink[int(r["baseline_y"] - lift) - 2 : int(r["baseline_y"] - lift) + 3].any(axis=0)
    px_per_s = geo["speed_mm_per_s"] * geo["px_per_mm"]
    cols = np.flatnonzero(row)
    assert abs(cols.min() - (r["x0"] + 2.5 * px_per_s)) < 4 and abs(cols.max() - (r["x0"] + 5.0 * px_per_s)) < 4

    # simultaneous mode: every column shows the first 2.5 s, so nothing is raised in the lead rows
    img2, geo2 = render_page(sig, replace(base, sequential=False, rhythm_leads=()), _rng(), return_geometry=True)
    assert all((s["t0"], s["t1"]) == (0.0, 2.5) for s in geo2["segments"])
    ink2 = img2[:, :, 0] < 128
    for s in geo2["segments"]:
        assert not ink2[int(s["baseline_y"] - lift) - 2 : int(s["baseline_y"] - lift) + 3, int(s["x0"]) + 2 : int(s["x1"]) - 2].any()


def test_paper_speed_50_halves_the_time_window():
    for n_cols, window in ((4, 1.25), (2, 2.5), (1, 5.0)):
        p = RenderParams(lead_grid=lead_grid(LEADS, n_cols), speed_mm_per_s=50.0, t_offset_s=1.0, rhythm_leads=("II",))
        geo = render_page(_ecg_like(), p, _rng(), return_geometry=True)[1]
        for s in geo["segments"]:
            if s["kind"] == "lead":
                assert s["t0"] == pytest.approx(1.0 + s["col"] * window) and s["t1"] - s["t0"] == pytest.approx(window)
                assert s["x1"] - s["x0"] == pytest.approx(250.0 / n_cols * geo["px_per_mm"])
            else:
                assert (s["t0"], s["t1"]) == (1.0, 6.0)


def test_standard_and_cabrera_lead_placement():
    geo = render_page(_ecg_like(), RenderParams(), _rng(), return_geometry=True)[1]
    by_pos = {(s["row"], s["col"]): s["lead"] for s in geo["segments"] if s["kind"] == "lead"}
    assert [by_pos[(r, 0)] for r in range(3)] == ["I", "II", "III"]
    assert [by_pos[(r, 1)] for r in range(3)] == ["aVR", "aVL", "aVF"]
    assert [by_pos[(r, 2)] for r in range(3)] == ["V1", "V2", "V3"]
    assert [by_pos[(r, 3)] for r in range(3)] == ["V4", "V5", "V6"]
    assert all(s["lead_index"] == LEADS.index(s["lead"]) and s["sign"] == 1.0 for s in geo["segments"])

    # Cabrera order shows aVR inverted: a positive deflection in aVR must be drawn downward.
    sig = np.zeros((12, N_SAMPLES), np.float32)
    sig[LEADS.index("aVR"), 500:2000] = 0.5
    p = RenderParams(lead_grid=lead_grid(CABRERA, 1), rhythm_leads=(), row_height_mm=16.0, grid_style="none", label_mode="none", cal_pulse="none")
    img, geo = render_page(sig, p, _rng(), return_geometry=True)
    assert [s["lead"] for s in geo["segments"]] == list(CABRERA)
    seg = next(s for s in geo["segments"] if s["lead"] == "-aVR")
    assert seg["sign"] == -1.0 and seg["lead_index"] == LEADS.index("aVR")
    x_mid = int((seg["x0"] + seg["x1"]) / 2)
    rows = np.flatnonzero(img[int(seg["baseline_y"]) - 30 : int(seg["baseline_y"]) + 30, x_mid, 0] < 128) - 30
    assert rows.mean() == pytest.approx(0.5 * p.gain_mm_per_mv * p.px_per_mm, abs=1.0)  # below the baseline


# ---------------------------------------------------------------------------------------------
# Text must not depend on the ECG
# ---------------------------------------------------------------------------------------------
def test_text_is_independent_of_the_signal():
    # By API: the sampler and the text drawing never receive the signal.
    assert list(inspect.signature(sample_params).parameters) == ["rng", "profile"]
    import ecgai.render.renderer as renderer

    for fn in (renderer._sample_text, renderer._draw_header_footer, renderer._draw_labels):
        assert not {"sig", "sig_mv", "signal", "x"} & set(inspect.signature(fn).parameters)

    quiet = np.zeros((12, N_SAMPLES), np.float32)
    busy = (0.6 * np.sin(2 * np.pi * 2.5 * T)[None, :] * np.linspace(0.2, 1.0, 12)[:, None]).astype(np.float32)  # 150 per minute
    checked = 0
    for seed in range(40):
        p = sample_params(_rng(seed), "train")
        assert p == sample_params(_rng(seed), "train")
        if not p.header or sum(p.background) < 300:
            continue
        p = replace(p, crop=(0.0, 0.0, 0.0, 0.0), clip_rows=True, mains_mv=0.0, noise_mv=0.0)
        img_a, geo_a = render_page(quiet, p, _rng(seed), return_geometry=True)
        img_b, geo_b = render_page(busy, p, _rng(seed), return_geometry=True)
        # The tallest wave is 0.6 mV, so no trace reaches above this row; the header ends at the plot top.
        first_baseline = min(seg["baseline_y"] for seg in geo_a["segments"])
        reach = first_baseline - 0.6 * p.gain_mm_per_mv * p.px_per_mm - 3
        header_bottom = int(min(geo_a["trace_box"][1], reach)) - 1
        assert geo_a["trace_box"] == geo_b["trace_box"] and header_bottom > 8
        np.testing.assert_array_equal(img_a[:header_bottom], img_b[:header_bottom])
        assert (img_a[:header_bottom].astype(int).sum(axis=2) < sum(p.background) - 150).any(), "header text was not drawn"
        assert not np.array_equal(img_a, img_b)
        checked += 1
    assert checked >= 10

    # The whole pipeline: for one seed, page style (so also the text) is the same for any signal.
    for seed in range(6):
        a = render_training_image(quiet, _rng(seed), "train")
        b = render_training_image(busy, _rng(seed), "train")
        assert a.shape == b.shape


def test_header_blocks_do_not_overlap_or_leave_the_page():
    long_line = "Left ventricular hypertrophy with repolarization abnormality and more words"
    header = ((0.0, (long_line, long_line)), (0.3, (long_line,)), (0.55, (long_line, long_line, long_line)))
    for font in ("cv_regular", "sans", "mono"):
        p = RenderParams(grid_style="none", label_mode="none", cal_pulse="none", header=header, text_font=font, text_height_mm=3.4, footer=(long_line, long_line))
        img, geo = render_page(np.zeros((12, N_SAMPLES), np.float32), p, _rng(), return_geometry=True)
        top = int(geo["trace_box"][1]) - 2
        ink_cols = (img[:top, :, 0] < 160).any(axis=0)
        x_left, x_right = geo["trace_box"][0], geo["width"] - p.margin_mm[2] * p.px_per_mm
        span = x_right - x_left
        for frac in (0.3, 0.55):  # a clear gap just before each block start
            gap = slice(int(x_left + frac * span) - 5, int(x_left + frac * span) - 1)
            assert not ink_cols[gap].any(), font
        assert not ink_cols[int(x_right) + 2 :].any(), font


# ---------------------------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["zeros", "missing_leads", "huge", "spikes", "nan"])
def test_extreme_inputs_do_not_crash(kind):
    sig = _ecg_like(2)
    if kind == "zeros":
        sig[:] = 0.0
    elif kind == "missing_leads":
        sig[3:] = 0.0
    elif kind == "huge":
        sig = (sig * 40.0).clip(-32.7, 32.7)
    elif kind == "spikes":
        sig[:, ::7] = 32.7
        sig[:, 3::7] = -32.7
    else:
        sig[2, 100:200] = np.nan
        sig[5, 7] = np.inf
    for profile in PROFILES:
        for seed in range(5):
            img = render_training_image(sig, _rng(seed), profile)
            assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3 and img.flags.c_contiguous
    for clip in (True, False):  # overflowing traces stay on the page
        p = RenderParams(clip_rows=clip, grid_style="none", label_mode="none", cal_pulse="none")
        img, geo = render_page(sig, p, _rng(), return_geometry=True)
        assert img.shape == (geo["height"], geo["width"], 3) == (760, 1040, 3)
        assert tuple(img[0, 0]) == (255, 255, 255)  # overflowing traces stop at the paper edge


def test_accepts_int_and_float64_signals_without_modifying_them():
    sig = _ecg_like()
    before = sig.copy()
    a = render_page(sig, RenderParams(highpass_hz=0.5, lowpass_hz=40.0), _rng())
    np.testing.assert_array_equal(sig, before)
    b = render_page(sig.astype(np.float64), RenderParams(highpass_hz=0.5, lowpass_hz=40.0), _rng())
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------------------------
# Photo augmentation
# ---------------------------------------------------------------------------------------------
def test_augment_photo_contract():
    page = render_page(_ecg_like(), RenderParams(), _rng())
    before = page.copy()
    sizes = set()
    for seed in range(12):
        a = augment_photo(page, _rng(seed), 1.0)
        b = augment_photo(page, _rng(seed), 1.0)
        np.testing.assert_array_equal(a, b)
        assert a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3 and a.flags.c_contiguous
        assert 300 <= max(a.shape[:2]) <= 1700
        assert not np.shares_memory(a, page)
        sizes.add(a.shape)
    np.testing.assert_array_equal(page, before)  # the input is never modified
    assert len(sizes) > 6
    first = augment_photo(page, _rng(100), 1.0)
    snapshot = first.copy()
    for seed in range(101, 107):  # results own their memory: later calls never write into an earlier one
        assert not np.shares_memory(first, augment_photo(page, _rng(seed), 1.0))
    np.testing.assert_array_equal(first, snapshot)
    same = augment_photo(page, _rng(0), 0.0)
    np.testing.assert_array_equal(same, page)
    assert same is not page
    with pytest.raises(ValueError):
        augment_photo(page[:, :, 0], _rng(0))


def test_augment_photo_keeps_the_page_readable():
    """Moderate strength must keep most trace ink and most of the page area (no destructive crops)."""
    page = render_page(_ecg_like(), RenderParams(grid_style="none"), _rng())
    kept = []
    for seed in range(40):
        out = augment_photo(page, _rng(seed), 0.7)
        gray = out.astype(np.float64).mean(axis=2)
        paper = np.percentile(gray, 80)
        ink = (gray < paper - 0.25 * max(paper, 1.0)).mean()  # fraction of clearly dark pixels
        kept.append(ink)
    kept = np.array(kept)
    base = (page.mean(axis=2) < 190).mean()
    assert np.mean(kept > 0.2 * base) >= 0.9, f"trace ink survived in only {np.mean(kept > 0.2 * base):.0%} of photos"


def test_augment_photo_crop_is_at_most_a_few_percent():
    """Framing cuts at most about 2 percent of the page per side: a box 3 percent in stays inside the frame."""
    from ecgai.render.augment import Rand, _place_page, _to_frame_points

    page = render_page(_ecg_like(), RenderParams(), _rng())
    inset = np.array([[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]])
    modes = set()
    for seed in range(300):
        strength = 1.0 if seed % 2 else 0.7
        r = Rand(_rng(seed))
        photocopy = r.p(0.04)  # augment_photo draws this first, then places the page
        frame, place, mode = _place_page(page, r, strength, scan_like=photocopy)
        modes.add(mode)
        oh, ow = frame.shape[:2]
        pts = _to_frame_points(inset, place)
        assert (pts >= 0.0).all() and (pts[:, 0] <= ow - 1).all() and (pts[:, 1] <= oh - 1).all(), (seed, mode)
        if seed < 60:  # nothing after the placement crops: the result is that frame, at most resized
            out = augment_photo(page, _rng(seed), strength)
            assert out.shape[0] <= oh and out.shape[1] <= ow
            assert out.shape[1] / out.shape[0] == pytest.approx(ow / oh, rel=0.01), (seed, mode)
    assert modes == {"desk", "tight", "screen"}


# ---------------------------------------------------------------------------------------------
# Camera geometry of photos (review finding R3)
# ---------------------------------------------------------------------------------------------
def _framings(n: int, strength: float) -> dict[str, np.ndarray]:
    """Per framing mode: rows of (edge ratio, top edge angle in degrees, curled, page width at a 448 by 320 input as a fraction of 448)."""
    from ecgai.render.augment import Rand, _place_page, _to_frame_points

    page = np.full((380, 540, 3), 255, np.uint8)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    rows: dict[str, list] = {"desk": [], "tight": [], "screen": []}
    for seed in range(n):
        frame, place, mode = _place_page(page, Rand(_rng(seed)), strength, scan_like=False)
        q = _to_frame_points(corners, place)
        top, bottom = np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3]))
        left, right = np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1]))
        ratio = max(max(top, bottom) / min(top, bottom), max(left, right) / min(left, right))
        angle = math.degrees(math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]))
        oh, ow = frame.shape[:2]
        rows[mode].append((ratio, angle, place.curl is not None, max(top, bottom) * min(448 / ow, 320 / oh) / 448.0))
    return {mode: np.array(v) for mode, v in rows.items()}


def test_photo_geometry_covers_a_tilted_and_rotated_phone():
    """Before the fix: longer over shorter opposite edge at most 1.11, top edge tilted by more than 5 degrees in 2.7 percent."""
    from ecgai.render.augment import MAX_EDGE_RATIO, MAX_ROTATION_DEG, MAX_TILT_DEG

    assert (MAX_ROTATION_DEG, MAX_TILT_DEG, MAX_EDGE_RATIO) == (15.0, 30.0, 1.3)
    got = _framings(800, 1.0)
    desk, tight, screen = got["desk"], got["tight"], got["screen"]
    assert min(len(desk), len(tight), len(screen)) >= 60
    ratio, angle, curled, width = desk[:, 0], np.abs(desk[:, 1]), desk[:, 2], desk[:, 3]
    # perspective of a phone tilted by up to about 30 degrees
    assert 1.22 < ratio.max() <= MAX_EDGE_RATIO + 0.04
    assert (ratio > 1.1).mean() > 0.2 and (ratio > 1.2).mean() > 0.02
    # rotation up to about 15 degrees (the tilt adds a little to the angle of one edge), never sideways or upside down
    assert 12.0 < angle.max() < 20.0
    assert (angle > 5.0).mean() > 0.12 and (angle > 10.0).mean() > 0.02
    assert np.median(angle) < 3.0  # most photos are still nearly straight
    # a curled page in a minority of the photos, and only in photos of a page lying on a surface
    assert 0.12 < curled.mean() < 0.35
    assert not tight[:, 2].any() and not screen[:, 2].any()
    # scans and screenshots keep their small angles
    assert np.abs(tight[:, 1]).max() < 6.0 and tight[:, 0].max() < 1.12
    assert np.abs(screen[:, 1]).max() == 0.0 and screen[:, 0].max() == pytest.approx(1.0)
    # the page stays large at the model input, so the traces stay readable at 448 by 320
    assert np.percentile(width, 1) > 0.7 and width.min() > 0.62


def test_curled_page_keeps_its_content_and_stays_in_the_frame():
    from ecgai.render.augment import Rand, _place_page, _to_frame_points

    page = render_page(_ecg_like(), RenderParams(grid_style="none"), _rng())
    inset = np.array([[0.03, 0.03], [0.5, 0.03], [0.97, 0.03], [0.97, 0.5], [0.97, 0.97], [0.5, 0.97], [0.03, 0.97], [0.03, 0.5]])
    ink_page = (page[:, :, 0] < 100).mean()
    n = 0
    for seed in range(400):
        frame, place, mode = _place_page(page, Rand(_rng(seed)), 1.0, scan_like=False)
        if place.curl is None:
            continue
        n += 1
        oh, ow = frame.shape[:2]
        pts = _to_frame_points(inset, place)
        assert (pts >= 0.0).all() and (pts[:, 0] <= ow - 1).all() and (pts[:, 1] <= oh - 1).all(), seed
        # straight page lines bend by a few percent of the page at most
        mid = _to_frame_points(np.array([[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]]), place)
        chord = np.hypot(*(mid[2] - mid[0]))
        a, b = mid[2] - mid[0], mid[1] - mid[0]
        sag = abs(a[0] * b[1] - a[1] * b[0]) / chord  # distance of the middle point from the straight line
        assert sag / chord < 0.08, seed
        if n <= 12:  # the trace ink is still there after the warp (same test as for flat pages)
            gray = frame.astype(np.float64).mean(axis=2)
            assert (gray < 110).mean() > 0.15 * ink_page, seed
    assert n >= 20


# ---------------------------------------------------------------------------------------------
# Baseline filter (review finding R5)
# ---------------------------------------------------------------------------------------------
def _highpass_gain(highpass_hz: float, f: float) -> float:
    """Amplitude of a unit sine of frequency f after the baseline filter, fitted in the middle of the record."""
    x = np.tile(np.sin(2 * np.pi * f * T).astype(np.float32), (12, 1))
    y = present_signal(x, RenderParams(highpass_hz=highpass_hz), _rng())[0].astype(np.float64)
    mid = slice(1000, 1500)
    basis = np.stack([np.sin(2 * np.pi * f * T[mid]), np.cos(2 * np.pi * f * T[mid])], axis=1)
    return float(np.hypot(*np.linalg.lstsq(basis, y[mid], rcond=None)[0]))


def test_baseline_filter_has_its_3_db_point_at_the_nominal_frequency():
    """Before the fix the gain at the nominal frequency was 0.30 (the 3 dB point was 1.8 times higher)."""
    from ecgai.render.renderer import highpass_box_samples

    for hz in (0.15, 0.5):
        assert _highpass_gain(hz, hz) == pytest.approx(0.7071, abs=0.02)
        assert _highpass_gain(hz, 2.0 * hz) > 0.95
    assert _highpass_gain(0.5, 0.5 / 3.0) < 0.2
    assert (highpass_box_samples(0.5), highpass_box_samples(0.15)) == (287, 955)
    # 0.05 Hz cannot be reached on a 10 s record: the window is as long as the record, and faster parts pass
    assert highpass_box_samples(0.05) == N_SAMPLES - 1
    assert _highpass_gain(0.05, 0.5) > 0.9


def test_baseline_filter_does_not_bend_the_ends_of_the_record():
    """A record that starts and ends on an R peak: before the fix the baseline near both ends sat 0.27 mV too low."""
    x = np.tile(np.clip(1.0 - np.minimum(T % 1.0, 1.0 - T % 1.0) / 0.04, 0.0, None).astype(np.float32), (12, 1))
    x[:, -1] = 1.0
    assert x[0, 0] == 1.0 and x[0, 125] == 0.0
    for hz in (0.05, 0.15, 0.5):
        y = present_signal(x, RenderParams(highpass_hz=hz), _rng())[0]
        level = lambda t0, t1: float(y[int(t0 * FS) : int(t1 * FS)].mean())  # noqa: E731
        assert abs(level(0.2, 0.6) - level(4.3, 4.7)) < 0.02, hz
        assert abs(level(9.4, 9.8) - level(4.3, 4.7)) < 0.02, hz


# ---------------------------------------------------------------------------------------------
# Cut off leads and covered patches, training only (review finding R7)
# ---------------------------------------------------------------------------------------------
def test_cut_and_cover_are_rare_and_never_in_evaluation_profiles():
    from ecgai.render.renderer import COLUMN_MM, TRACE_WIDTH_MM

    train = _sampled("train")
    cut = np.array([any(p.trace_cut_mm) for p in train])
    cover = np.array([p.cover for p in train])
    assert 0.015 < cut.mean() < 0.04 and 0.007 < cover.mean() < 0.027  # together about 4 percent
    assert not (cut & cover).any()
    for profile in ("eval_photo", "eval_varied"):
        assert not any(any(p.trace_cut_mm) or p.cover for p in _sampled(profile)), profile
    clean = sample_params(_rng(), "clean")
    assert not any(clean.trace_cut_mm) and not clean.cover
    sides = set()
    for p in (p for p in train if any(p.trace_cut_mm)):
        left, top, right, bottom = p.trace_cut_mm
        assert sum(v > 0 for v in p.trace_cut_mm) == 1
        sides.add(int(np.argmax(p.trace_cut_mm)))
        lay = page_layout(p)
        assert max(left, right) <= COLUMN_MM + 1e-9  # at most one column of a 3x4 page
        if left or right:
            assert lay["width_mm"] >= TRACE_WIDTH_MM - COLUMN_MM - 0.5
        if top:  # at most the first row: the second baseline is still on the page
            assert lay["baselines_mm"][1] > 0.0
        if bottom:
            assert lay["baselines_mm"][-2] < lay["height_mm"]
    assert sides == {0, 1, 2, 3}


def test_a_cut_page_renders_and_keeps_most_leads():
    sig = _ecg_like()
    pages = [p for p in _sampled("train") if any(p.trace_cut_mm)][:25]
    assert len(pages) == 25
    lost_something = 0
    for p in pages:
        full = render_page(sig, replace(p, px_per_mm=2.5, trace_cut_mm=(0.0, 0.0, 0.0, 0.0)), _rng())
        img, geo = render_page(sig, replace(p, px_per_mm=2.5), _rng(), return_geometry=True)
        h, w = img.shape[:2]
        assert img.shape == (geo["height"], geo["width"], 3) and h * w < full.shape[0] * full.shape[1]
        shown = {}
        for s in geo["segments"]:
            if s["kind"] != "lead":
                continue
            part = (min(s["x1"], w) - max(s["x0"], 0.0)) / (s["x1"] - s["x0"]) if 0.0 < s["baseline_y"] < h else 0.0
            shown[s["lead"]] = max(part, 0.0)
        assert sum(1 for v in shown.values() if v >= 0.45) >= 8, (p.layout, p.trace_cut_mm)
        lost_something += any(v < 0.999 for v in shown.values())
    assert lost_something >= 12  # the cut really enters the traces on most of these pages


@pytest.mark.parametrize("kind", ["finger", "note", "box"])
def test_cover_hides_only_a_small_patch(kind):
    from ecgai.render.augment import COVER_KINDS, Rand, add_cover

    assert COVER_KINDS == ("finger", "note", "box")
    page = render_page(_ecg_like(), RenderParams(), _rng())
    shares = []
    for seed in range(30):
        img = page.copy()
        assert add_cover(img, Rand(_rng(seed)), photo=kind != "box", kind=kind) == kind
        shares.append((img != page).any(axis=2).mean())
    assert 0.004 < min(shares) and max(shares) < 0.14 and np.median(shares) > 0.015


def test_cut_and_covered_training_images_render():
    from ecgai.render.renderer import finish_image

    sig = _ecg_like()
    found = {"cut": [], "cover": []}
    for seed in range(600):
        p = _training_params(seed, "train")
        if any(p.trace_cut_mm) and len(found["cut"]) < 3:
            found["cut"].append(seed)
        if p.cover and len(found["cover"]) < 3:
            found["cover"].append(seed)
    assert len(found["cut"]) == 3 and len(found["cover"]) == 3
    for seed in found["cut"] + found["cover"]:
        a = render_training_image(sig, _rng(seed), "train")
        np.testing.assert_array_equal(a, render_training_image(sig, _rng(seed), "train"))
        assert a.dtype == np.uint8 and a.ndim == 3 and min(a.shape[:2]) >= 100
    # without photo effects the cover is a box drawn on the page; everything else stays as it was
    page = render_page(sig, RenderParams(), _rng())
    out = finish_image(page.copy(), RenderParams(cover=True), _rng(5))
    changed = (out != page).any(axis=2)
    assert out.shape == page.shape and 0.004 < changed.mean() < 0.14
    np.testing.assert_array_equal(finish_image(page.copy(), RenderParams(), _rng(5)), page)


# ---------------------------------------------------------------------------------------------
# The third evaluation profile (review finding R8)
# ---------------------------------------------------------------------------------------------
def test_eval_varied_covers_what_eval_photo_leaves_out():
    pages = _sampled("eval_varied")
    frac = lambda cond: float(np.mean([bool(cond(p)) for p in pages]))  # noqa: E731
    assert 0.20 < frac(lambda p: p.layout.startswith("cabrera")) < 0.30
    assert 0.20 < frac(lambda p: p.layout.startswith("rare")) < 0.30
    assert 0.10 < frac(lambda p: sum(p.background) < 150) < 0.21  # dark, monitor style pages
    assert 0.28 < frac(lambda p: any(p.crop)) < 0.42  # cropped screenshots
    assert 0.20 < frac(lambda p: p.gain_mm_per_mv == 5.0) < 0.30 and 0.20 < frac(lambda p: p.gain_mm_per_mv == 20.0) < 0.30
    assert 0.20 < frac(lambda p: p.speed_mm_per_s == 50.0) < 0.30
    assert 0.45 < frac(lambda p: p.photo) < 0.55  # photo effects in about half of the pages
    strengths = np.array([p.photo_strength for p in pages if p.photo])
    assert strengths.min() < 0.45 and strengths.max() > 1.05 and strengths.std() > 0.15  # of random strength
    assert {p.layout for p in pages} >= {"3x4_1r", "6x2", "12x1", "cabrera_6x2", "cabrera_12x1", "cabrera_3x4_1r", "rare_rhythm_alt", "rare_shuffled", "rare_6x2_1r", "rare_3x4_2r"}
    sig = _ecg_like()
    for seed in range(12):
        img = render_training_image(sig, _rng(seed), "eval_varied")
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3 and min(img.shape[:2]) >= 200
    # eval_photo is still the plain case: standard layouts, light paper, no crop, one strength
    for p in _sampled("eval_photo")[:1500]:
        assert p.layout in {"3x4_1r", "3x4", "3x4_3r", "6x2", "12x1"} and sum(p.background) >= 150 and not any(p.crop)
        assert p.photo and p.photo_strength == pytest.approx(0.7)


# ---------------------------------------------------------------------------------------------
# min_long_side
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", ["train", "eval_photo", "eval_varied"])
def test_min_long_side_is_a_lower_bound_on_the_image_size(profile):
    """With the default (None) some images are shorter than a 704 px model input and would be enlarged by the letterbox."""
    sig = _ecg_like()
    default = [max(render_training_image(sig, _rng(seed), profile).shape[:2]) for seed in range(24)]
    assert min(default) < 704
    for seed in range(24):
        img = render_training_image(sig, _rng(seed), profile, min_long_side=704)
        assert img.dtype == np.uint8 and img.ndim == 3 and max(img.shape[:2]) >= 704, seed
        assert max(img.shape[:2]) >= default[seed] - 1 or max(img.shape[:2]) >= 704
    for seed in range(4):
        assert max(render_training_image(sig, _rng(seed), profile, min_long_side=1300).shape[:2]) >= 1300


def test_min_long_side_draws_the_page_finer_instead_of_resizing_it():
    from ecgai.render.renderer import apply_min_long_side

    sig = _ecg_like()
    clean = render_training_image(sig, _rng(), "clean")
    np.testing.assert_array_equal(render_training_image(sig, _rng(), "clean", min_long_side=704), clean)  # already 1080 wide
    big = render_training_image(sig, _rng(), "clean", min_long_side=1500)
    assert max(big.shape[:2]) >= 1500 and big.shape[1] / big.shape[0] == pytest.approx(1080 / 760, rel=0.01)
    p = replace(sample_params(_rng(3), "train"), px_per_mm=2.0, photo=False, crop=(0.0, 0.0, 0.0, 0.0), trace_cut_mm=(0.0, 0.0, 0.0, 0.0))
    before = page_layout(p)
    apply_min_long_side(p, 1000)
    assert p.px_per_mm > 2.0 and page_layout(p)["width_mm"] == pytest.approx(before["width_mm"], abs=0.5)
    img, geo = render_page(sig, p, _rng(), return_geometry=True)
    assert max(img.shape[:2]) >= 1000 and geo["px_per_mm"] == pytest.approx(p.px_per_mm)


# ---------------------------------------------------------------------------------------------
# Images that are not a 12-lead ECG page (ecgai.render.negatives)
# ---------------------------------------------------------------------------------------------
def test_non_ecg_contract():
    from ecgai.render.negatives import NON_ECG_WEIGHTS

    assert len(NON_ECG_KINDS) == len(set(NON_ECG_KINDS)) == len(NON_ECG_WEIGHTS) and sum(NON_ECG_WEIGHTS) == pytest.approx(1.0)
    hard = ("blank_paper", "rhythm_strip", "few_leads", "eeg", "slow_wave")  # ECG page furniture with the wrong content
    assert sum(w for k, w in zip(NON_ECG_KINDS, NON_ECG_WEIGHTS) if k in hard) >= 0.5
    params = inspect.signature(render_non_ecg).parameters
    assert list(params)[:3] == ["rng", "profile", "min_long_side"] and params["profile"].default == "train" and params["min_long_side"].default is None
    sig = _ecg_like()
    sizes = set()
    for seed in range(40):
        a = render_non_ecg(_rng(seed))
        b = render_non_ecg(_rng(seed))
        np.testing.assert_array_equal(a, b)  # the same generator state gives the same image
        assert a.dtype == np.uint8 and a.ndim == 2 and a.flags.c_contiguous  # gray [H, W], like to_gray of a page
        assert 16 <= min(a.shape) and max(a.shape) <= 2600
        sizes.add(a.shape)
        np.testing.assert_array_equal(render_non_ecg(_rng(seed), "train", None, sig), render_non_ecg(_rng(seed), sig_mv=sig))
    assert len(sizes) > 20
    rng = _rng(7)  # one generator gives a new image on every call
    first, second = render_non_ecg(rng), render_non_ecg(rng)
    assert first.shape != second.shape or not np.array_equal(first, second)
    with pytest.raises(ValueError):
        render_non_ecg(_rng(), "nope")
    with pytest.raises(ValueError):
        render_non_ecg(_rng(), kind="nope")


@pytest.mark.parametrize("kind", NON_ECG_KINDS)
def test_every_non_ecg_kind_renders(kind):
    sig = _ecg_like()
    seen = set()
    for profile in PROFILES:
        for seed in range(4):
            img = render_non_ecg(_rng(seed), profile, None, sig if seed % 2 else None, kind=kind)
            assert img.dtype == np.uint8 and img.ndim == 2 and min(img.shape) >= 16, (profile, seed)
            assert int(img.max()) - int(img.min()) >= 8, (profile, seed)  # something was drawn
            seen.add(img.tobytes())
    assert len(seen) >= 12  # different seeds and profiles give different images
    for seed in range(3):
        big = render_non_ecg(_rng(seed), "train", 704, None, kind=kind)
        assert big.ndim == 2 and max(big.shape) >= 704, seed


def test_non_ecg_images_get_the_same_photo_effects_as_ecg_pages(monkeypatch):
    """No exception over a few hundred seeds, and the photo effects follow the page sampler of the profile."""
    from ecgai.render import negatives

    seen = []
    real_finish = negatives.finish_image

    def spy(img, params, rng, min_long_side=None):
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3 and img.flags.c_contiguous
        seen.append((params.photo, params.photo_strength, params.cover))
        return real_finish(img, params, rng, min_long_side)

    monkeypatch.setattr(negatives, "finish_image", spy)
    sig = _ecg_like()
    for seed in range(300):
        img = render_non_ecg(_rng(1000 + seed), "train", None, sig if seed % 3 else None)
        assert img.dtype == np.uint8 and img.ndim == 2
    photo = np.array([s[0] for s in seen])
    page_photo = np.mean([p.photo for p in _sampled("train")])
    assert len(seen) == 300 and abs(photo.mean() - page_photo) < 0.09  # about 60 percent, as for ECG pages
    strengths = np.array([s[1] for s in seen if s[0]])
    assert 0.35 <= strengths.min() < 0.5 and 1.0 < strengths.max() <= 1.15
    seen.clear()
    for seed in range(12):
        render_non_ecg(_rng(seed), "eval_photo")
        render_non_ecg(_rng(seed), "clean")
    assert [s[:2] for s in seen[0::2]] == [(True, pytest.approx(0.7))] * 12  # eval_photo: always, one strength
    assert [s for s in seen[1::2]] == [(False, 0.0, False)] * 12  # clean: never


def test_non_ecg_kind_choice_and_use_of_the_recording():
    a, b = _ecg_like(1), _ecg_like(2)
    for seed in range(3):
        picked = render_non_ecg(_rng(seed))
        same = [k for k in NON_ECG_KINDS if (img := render_non_ecg(_rng(seed), kind=k)).shape == picked.shape and np.array_equal(img, picked)]
        assert len(same) == 1, same  # kind=None picks one kind; naming it gives the same image
    for seed in range(4):
        for kind in ("rhythm_strip", "few_leads"):  # these draw the recording that was passed in
            x, y = render_non_ecg(_rng(seed), "clean", None, a, kind=kind), render_non_ecg(_rng(seed), "clean", None, b, kind=kind)
            assert x.shape == y.shape and not np.array_equal(x, y), (seed, kind)
            synthetic = render_non_ecg(_rng(seed), "clean", None, None, kind=kind)  # without one a synthetic ECG is drawn
            assert synthetic.shape != x.shape or not np.array_equal(synthetic, x)
        for kind in ("text_page", "eeg", "blank_paper", "medical_image"):  # these do not look at it
            np.testing.assert_array_equal(render_non_ecg(_rng(seed), "clean", None, a, kind=kind), render_non_ecg(_rng(seed), "clean", None, None, kind=kind))
    before = a.copy()
    render_non_ecg(_rng(0), "train", None, a, kind="few_leads")
    np.testing.assert_array_equal(a, before)  # the recording is never modified


def test_non_ecg_pages_with_ecg_furniture_show_at_most_six_leads():
    from ecgai.render import negatives
    from ecgai.render.augment import Rand

    sig = _ecg_like()
    own_layout = 0
    for seed in range(60):
        for strip in (False, True):
            p = sample_params(_rng(seed), "train")
            whole = page_layout(replace(p, crop=(0.0, 0.0, 0.0, 0.0), trace_cut_mm=(0.0, 0.0, 0.0, 0.0)))
            ppm = p.px_per_mm
            draw = negatives._rhythm_strip if strip else negatives._few_leads
            img = draw(p, Rand(_rng(seed + 1)), _rng(seed + 2), sig, None)
            n_leads = sum(len(row) for row in p.lead_grid) + len(p.rhythm_leads)
            if p.layout in ("few_leads", "rhythm_strip"):  # a page of its own with few leads
                own_layout += 1
                assert (n_leads == 1) if strip else (2 <= n_leads <= 6), (seed, p.layout)
            else:  # a part cut out of the full page: clearly smaller than the page
                assert n_leads >= 12
                area = img.shape[0] * img.shape[1] / ppm**2
                assert area < 0.72 * whole["width_mm"] * whole["height_mm"], (seed, strip, p.layout)
            assert img.dtype == np.uint8 and img.ndim == 3 and min(img.shape[:2]) >= 16
    assert 30 < own_layout < 90
