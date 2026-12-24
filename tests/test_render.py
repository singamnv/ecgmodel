"""Tests for the ECG page renderer and the photo style augmentation (ecgai.render)."""
import inspect
from dataclasses import replace

import numpy as np
import pytest

from ecgai.core import FS, LEADS, N_SAMPLES
from ecgai.render import (
    CABRERA,
    PROFILES,
    RenderParams,
    augment_photo,
    lead_grid,
    render_page,
    render_training_image,
    sample_params,
)

T = np.arange(N_SAMPLES) / FS


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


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
    assert PROFILES == ("clean", "train", "eval_photo")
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


@pytest.mark.parametrize("profile", ["train", "eval_photo"])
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
        p = replace(p, px_per_mm=2.5, crop=(0.0, 0.0, 0.0, 0.0))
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


@pytest.mark.parametrize("profile", ["train", "eval_photo"])
def test_sampled_pages_leave_headroom_for_tall_complexes(profile):
    """Sampled layouts keep 3.5 mV above the first and 3 mV below the last baseline (less only at high gain)."""
    for seed in range(300):
        p = sample_params(_rng(seed), profile)
        geo = render_page(np.zeros((12, N_SAMPLES), np.float32), replace(p, px_per_mm=2.0), _rng(), return_geometry=True)[1]
        ys = [s["baseline_y"] / 2.0 for s in geo["segments"]]  # mm from the top of the (possibly cropped) page
        above_mm, below_mm = min(ys), geo["height"] / 2.0 - max(ys)
        gain = p.gain_mm_per_mv
        assert above_mm >= min(3.5 * gain, p.row_height_mm / 2.0 + 30.0) - 1.5, (seed, p.layout)
        last_row = p.rhythm_height_mm if p.rhythm_leads else p.row_height_mm
        assert below_mm >= min(3.0 * gain, last_row / 2.0 + 25.0) - 1.5, (seed, p.layout)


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
        frame, m, size, mode = _place_page(page, r, strength, scan_like=photocopy)
        modes.add(mode)
        oh, ow = frame.shape[:2]
        pts = _to_frame_points(inset, m, size)
        assert (pts >= 0.0).all() and (pts[:, 0] <= ow - 1).all() and (pts[:, 1] <= oh - 1).all(), (seed, mode)
        if seed < 60:  # nothing after the placement crops: the result is that frame, at most resized
            out = augment_photo(page, _rng(seed), strength)
            assert out.shape[0] <= oh and out.shape[1] <= ow
            assert out.shape[1] / out.shape[0] == pytest.approx(ow / oh, rel=0.01), (seed, mode)
    assert modes == {"desk", "tight", "screen"}
