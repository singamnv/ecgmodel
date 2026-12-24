"""Images that are NOT a full 12-lead ECG page, for the input check head.

The hidden head ecgai.tasks.INPUT_CHECK_TASK learns "is this image a full 12-lead ECG page?".
ECG pages come from render_training_image; this module draws the other class.

Kinds (NON_ECG_KINDS)
---------------------
Pages drawn with the ECG renderer's own furniture (grid, header, footer, lead labels,
calibration pulses, fonts, colors) but with the wrong content. These matter most: the head must
not learn "page furniture means ECG".
    blank_paper    ECG paper with grid and header text, no traces
    rhythm_strip   one single strip of one lead (its own page, or the strip cut out of a full page)
    few_leads      a page with 2 to 6 leads (its own layout, or a part cut out of a full page)
    eeg            many channels of EEG-like noise without QRS complexes
    slow_wave      capnography, pressure, pleth, or breathing curves
Documents:        text_page, table, lab_report
Charts:           line_chart, bar_chart, scatter_plot
Photo-like content without any page: color_field, gradient, blobs, texture, noise
Other medical images in a crude form: medical_image (radiograph, echo sector, or CT slice look)

Every image goes through the same last steps as a real page (photo effects, a covered patch)
with the same probabilities and strengths, because the page style is sampled by the same
sample_params call. So neither the furniture nor the photo effects tell the two classes apart.

All randomness comes from the generator argument. Nothing is stored between calls except
caches of fonts and constants, so the function is safe in DataLoader workers.
"""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from ecgai.core import FS, LEADS, N_SAMPLES
from ecgai.preprocess import to_gray
from ecgai.render.augment import Rand
from ecgai.render.renderer import (
    _MIXES,
    FONTS,
    PHOTO_SIZE_RESERVE,
    PROFILES,
    RenderParams,
    _crop_rect,
    _draw_header_footer,
    _draw_lines,
    _layout_mm,
    _paint_background_and_grid,
    _raise_resolution,
    _sample_paper,
    _segments,
    apply_min_long_side,
    finish_image,
    lead_grid,
    render_page,
    sample_params,
)

NON_ECG_KINDS: tuple[str, ...] = (
    "blank_paper",
    "rhythm_strip",
    "few_leads",
    "eeg",
    "slow_wave",
    "text_page",
    "table",
    "lab_report",
    "line_chart",
    "bar_chart",
    "scatter_plot",
    "color_field",
    "gradient",
    "blobs",
    "texture",
    "noise",
    "medical_image",
)
# Share of each kind when the caller does not name one. The five page kinds with ECG furniture
# take 57 percent.
NON_ECG_WEIGHTS: tuple[float, ...] = (0.07, 0.13, 0.22, 0.08, 0.07, 0.06, 0.04, 0.05, 0.06, 0.03, 0.03, 0.04, 0.02, 0.03, 0.02, 0.02, 0.03)

RGB = tuple[int, int, int]
_T = np.arange(N_SAMPLES) / FS
_MAX_PART_PX_PER_MM = 7.0  # a small part of a page is not drawn finer than this; it is enlarged instead


# ---------------------------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------------------------
def synthetic_ecg(r: Rand) -> np.ndarray:
    """A plausible 12-lead ECG made of Gaussian P, Q, R, S, T waves: float32 [12, 2500] mV.

    Only used when the caller has no real recording to pass in.
    """
    rate = r.u(48.0, 125.0)
    rr = 60.0 / rate
    n = int(10.0 / rr) + 4
    spread = 0.18 if r.p(0.15) else 0.04  # sometimes an irregular rhythm
    beats = np.cumsum(rr * np.clip(1.0 + spread * r.rng.standard_normal(n), 0.5, 1.6)) - r.u(0.5, 1.5) * rr
    dt = _T[None, :] - beats[:, None]  # [beats, samples]
    centers = np.array([-0.16, -0.025, 0.0, 0.028, 0.16 + 0.12 * math.sqrt(rr)])
    widths = np.array([0.024, 0.009, 0.011, 0.011, 0.05 + 0.02 * rr])
    basis = np.stack([np.exp(-(((dt - c) / w) ** 2)).sum(axis=0) for c, w in zip(centers, widths)])  # [5, samples]
    amp = np.stack(
        [
            r.rng.uniform(0.04, 0.2, 12),  # P
            -r.rng.uniform(0.0, 0.15, 12),  # Q
            r.rng.uniform(0.25, 1.7, 12),  # R
            -r.rng.uniform(0.0, 0.6, 12),  # S
            r.rng.uniform(0.08, 0.45, 12),  # T
        ],
        axis=1,
    )
    amp[LEADS.index("aVR")] *= -1.0
    amp[LEADS.index("V1"), 2:4] = (r.u(0.05, 0.3), -r.u(0.5, 1.5))  # small R, deep S
    sig = amp @ basis
    sig += 0.05 * r.u(0.0, 1.0) * np.sin(2.0 * math.pi * r.u(0.1, 0.4) * _T + r.u(0.0, 6.28))[None, :]
    sig += 0.008 * r.rng.standard_normal(sig.shape)
    return sig.astype(np.float32)


def _eeg_like(r: Rand, n: int) -> np.ndarray:
    """Band-limited noise with a 1/f spectrum and an alpha rhythm, no QRS: float32 [n, 2500], unit variance."""
    freqs = np.fft.rfftfreq(N_SAMPLES, 1.0 / FS)
    shape = np.zeros_like(freqs)
    band = (freqs > 0.5) & (freqs < 40.0)
    shape[band] = freqs[band] ** -r.u(0.5, 1.3)
    shape += r.u(0.0, 0.6) * np.exp(-(((freqs - r.u(8.0, 12.0)) / 0.8) ** 2))  # alpha peak
    white = r.rng.standard_normal((n + 1, N_SAMPLES))
    x = np.fft.irfft(np.fft.rfft(white, axis=1) * shape[None, :], N_SAMPLES, axis=1)
    x = x[:n] + r.u(0.0, 0.8) * x[n:]  # a part common to all channels
    x /= x.std(axis=1, keepdims=True) + 1e-9
    for _ in range(r.i(0, 3)):  # eye blinks: slow bumps in the first channels
        bump = np.exp(-(((_T - r.u(0.5, 9.5)) / r.u(0.12, 0.3)) ** 2)) * r.u(2.0, 6.0)
        k = r.i(1, max(n // 4, 1))
        x[:k] += bump[None, :] * np.linspace(1.0, 0.4, k)[:, None]
    return x.astype(np.float32)


_SLOW_NAMES = ("CO2", "Pleth", "ABP", "Resp", "CVP", "PAP", "SpO2", "ICP", "Flow", "Paw")


def _slow_wave(r: Rand, name: str) -> np.ndarray:
    """One slow monitoring curve with peak height about 1: float32 [2500]."""
    if name in ("CO2", "Flow", "Paw"):  # breath by breath plateau curves
        period = 60.0 / r.u(9.0, 26.0)
        phase = ((_T + r.u(0.0, period)) % period) / period
        duty, edge = r.u(0.3, 0.5), r.u(0.03, 0.08)
        y = np.clip(phase / edge, 0.0, 1.0) * np.clip((duty - phase) / edge, 0.0, 1.0) * (0.85 + 0.15 * phase / duty)
    elif name == "Resp":
        period = 60.0 / r.u(9.0, 26.0)
        y = 0.5 + 0.5 * np.sin(2.0 * math.pi * _T / period + r.u(0.0, 6.28) + 0.4 * np.sin(2.0 * math.pi * _T / (period * r.u(2.5, 5.0))))
    else:  # pulse curves: fast upstroke, notch, slow fall
        period = 60.0 / r.u(52.0, 115.0)
        phase = ((_T + r.u(0.0, period)) % period) / period
        y = np.exp(-(((phase - 0.14) / 0.075) ** 2)) + r.u(0.25, 0.55) * np.exp(-(((phase - 0.42) / 0.13) ** 2)) + 0.15 * (1.0 - phase)
        y *= 1.0 + r.u(0.0, 0.12) * np.sin(2.0 * math.pi * _T / r.u(3.0, 6.0))  # breathing changes the height
    y = y + r.u(0.0, 0.015) * r.rng.standard_normal(N_SAMPLES)
    return (y - np.median(y)).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Pages with ECG furniture and the wrong content
# ---------------------------------------------------------------------------------------------
def _set_rows(p: RenderParams, grid: tuple[tuple[str, ...], ...], row_mm: float, layout: str) -> None:
    """Replace the lead arrangement, keeping the sampled distance from the outer baselines to the plot edge."""
    band_top = p.plot_pad_mm[0] + p.row_height_mm / 2.0
    last = p.rhythm_height_mm if p.rhythm_leads else p.row_height_mm
    band_bottom = p.plot_pad_mm[1] + last / 2.0
    p.lead_grid, p.rhythm_leads, p.row_height_mm, p.rhythm_height_mm, p.layout = grid, (), row_mm, row_mm, layout
    p.plot_pad_mm = (band_top - row_mm / 2.0, band_bottom - row_mm / 2.0)
    p.trace_cut_mm = (0.0, 0.0, 0.0, 0.0)


def _blank_paper(p: RenderParams, r: Rand, rng: np.random.Generator, sig: np.ndarray | None, min_long_side: int | None) -> np.ndarray:
    """Empty ECG paper: grid, header and footer text, sometimes a frame, no traces."""
    if p.grid_style == "none":
        p.grid_style = r.pick(("solid", "dotted", "major_only"), (0.7, 0.15, 0.15))
    p.cal_pulse, p.trace_cut_mm = "none", (0.0, 0.0, 0.0, 0.0)
    if min_long_side:
        apply_min_long_side(p, min_long_side)
    lay = _layout_mm(p)
    ppm = p.px_per_mm
    width, height = int(round(lay.page_w * ppm)), int(round(lay.page_h * ppm))
    img = np.empty((height, width, 3), np.uint8)
    _paint_background_and_grid(img, p, lay)
    _draw_header_footer(img, p, lay)
    if p.frame:
        cv2.rectangle(img, (int(round(lay.plot_x0 * ppm)), int(round(lay.plot_y0 * ppm))), (int(round(lay.plot_x1 * ppm)), int(round(lay.plot_y1 * ppm))), p.ink_color, 1)
    x0, y0, x1, y1 = _crop_rect(p, lay, width, height)
    return np.ascontiguousarray(img[y0:y1, x0:x1])


def _page_part(p: RenderParams, r: Rand, rng: np.random.Generator, sig: np.ndarray, min_long_side: int | None, strip: bool) -> np.ndarray:
    """A part cut out of a full 12-lead page: one strip or one cell (strip), or 2 to 6 leads."""
    p.crop, p.trace_cut_mm = (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    lay = _layout_mm(p)
    ppm = p.px_per_mm
    n_rows, n_cols, n_rhythm = len(p.lead_grid), len(p.lead_grid[0]), len(p.rhythm_leads)
    col_mm = 250.0 / n_cols
    if strip and n_rhythm:  # the rhythm strip (the whole of it or a piece of at least 4 s)
        r0 = r1 = n_rows + r.i(0, n_rhythm - 1)
        xa = r.u(0.0, 0.6) if r.p(0.5) else 0.0
        x_lo, x_hi = lay.trace_x0 + 250.0 * xa, lay.trace_x0 + 250.0 * (1.0 if r.p(0.5) else r.u(xa + 0.4, 1.0))
    else:
        if strip:  # one cell: one lead for 2.5, 5, or 10 seconds
            boxes = [(a, a, c, c) for a in range(n_rows) for c in range(n_cols)]
        else:  # every block of whole cells that shows 2 to 6 leads
            boxes = [(a, b, c, d) for a in range(n_rows) for b in range(a, n_rows) for c in range(n_cols) for d in range(c, n_cols) if 2 <= (b - a + 1) * (d - c + 1) <= 6]
        r0, r1, c0, c1 = boxes[r.i(0, len(boxes) - 1)]
        x_lo, x_hi = lay.trace_x0 + c0 * col_mm, lay.trace_x0 + (c1 + 1) * col_mm
    if x_lo <= lay.trace_x0 + 1e-6:  # at the left edge, often keep the labels, the pulse, and the margin
        x_lo = r.pick((0.0, lay.plot_x0, lay.trace_x0))
    else:
        x_lo -= r.u(0.0, 3.0)
    x_hi += r.u(0.0, 3.0) if x_hi < lay.trace_x0 + 249.0 else r.u(0.0, lay.page_w - x_hi)
    y_lo = lay.baselines[r0] - lay.row_heights[r0] * r.u(0.4, 0.75)
    y_hi = lay.baselines[r1] + lay.row_heights[r1] * r.u(0.4, 0.75)
    if r0 == 0 and r.p(0.3):
        y_lo = 0.0  # with the header
    if r1 == len(lay.baselines) - 1 and r.p(0.3):
        y_hi = lay.page_h  # with the footer
    x_lo, x_hi, y_lo, y_hi = max(x_lo, 0.0), min(x_hi, lay.page_w), max(y_lo, 0.0), min(y_hi, lay.page_h)
    if min_long_side:
        need = (min_long_side * (PHOTO_SIZE_RESERVE if p.photo else 1.0) + 4.0) / max(x_hi - x_lo, y_hi - y_lo)
        _raise_resolution(p, min(need, max(_MAX_PART_PX_PER_MM, ppm)))
        ppm = p.px_per_mm
    img = render_page(sig, p, rng)
    h, w = img.shape[:2]
    xa, xb = int(x_lo * ppm), max(int(math.ceil(x_hi * ppm)), int(x_lo * ppm) + 16)
    ya, yb = int(y_lo * ppm), max(int(math.ceil(y_hi * ppm)), int(y_lo * ppm) + 16)
    return np.ascontiguousarray(img[min(ya, h - 16) : min(yb, h), min(xa, w - 16) : min(xb, w)])


def _rhythm_strip(p: RenderParams, r: Rand, rng: np.random.Generator, sig: np.ndarray | None, min_long_side: int | None) -> np.ndarray:
    """One strip of one lead: a page of its own, or the strip cut out of a full page."""
    sig = synthetic_ecg(r) if sig is None else sig
    if r.p(0.45):
        return _page_part(p, r, rng, sig, min_long_side, strip=True)
    lead = r.pick(("II", "V1", "V5", "I", "III", "aVF", "V2"), (0.5, 0.12, 0.1, 0.1, 0.06, 0.06, 0.06))
    _set_rows(p, ((lead,),), r.u(24.0, 45.0), "rhythm_strip")
    if r.p(0.5):
        p.header = ()  # a strip torn off a monitor printer has no report header
    if min_long_side:
        apply_min_long_side(p, min_long_side)
    return render_page(sig, p, rng)


def _few_leads(p: RenderParams, r: Rand, rng: np.random.Generator, sig: np.ndarray | None, min_long_side: int | None) -> np.ndarray:
    """A page with 2 to 6 leads: its own layout, or a part cut out of a full 12-lead page."""
    sig = synthetic_ecg(r) if sig is None else sig
    if r.p(0.5):
        return _page_part(p, r, rng, sig, min_long_side, strip=False)
    n = r.pick((2, 3, 4, 5, 6), (0.12, 0.3, 0.13, 0.05, 0.4))
    family = r.pick(("limb", "chest", "mixed"), (0.55, 0.2, 0.25))
    if family == "limb":
        names = LEADS[:n]
    elif family == "chest":
        start = r.i(6, 12 - n)
        names = LEADS[start : start + n]
    else:
        names = tuple(LEADS[int(k)] for k in np.sort(r.rng.permutation(12)[:n]))
    n_cols = r.pick(tuple(c for c in (1, 2, 3) if n % c == 0 and n // c >= 1))
    n_rows = n // n_cols
    row = r.u(24.0, 40.0) if n_rows <= 3 else r.u(17.0, 30.0)
    _set_rows(p, lead_grid(names, n_cols), row, "few_leads")
    if n_cols == 1:
        p.sequential = True
    if min_long_side:
        apply_min_long_side(p, min_long_side)
    return render_page(sig, p, rng)


_EEG_SITES = ("Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "Fz", "Cz", "Pz", "Fp2", "F4", "C4", "P4", "O2", "F8", "T4", "T6")
_EEG_PAIRS = ("Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fp1-F3", "F3-C3", "C3-P3", "P3-O1", "Fz-Cz", "Cz-Pz", "Fp2-F4", "F4-C4", "C4-P4", "P4-O2", "Fp2-F8", "F8-T4", "T4-T6", "T6-O2")


def _eeg(p: RenderParams, r: Rand, rng: np.random.Generator, sig: np.ndarray | None, min_long_side: int | None) -> np.ndarray:
    """Many rows of EEG-like noise with electrode names instead of lead names."""
    n = r.i(8, 18)
    bank = _EEG_SITES if (p.label_mode == "left" or r.p(0.5)) else _EEG_PAIRS  # long names do not fit the left gutter
    names = bank[:n]
    _set_rows(p, lead_grid(names, 1), r.u(7.0, 13.0), "eeg")
    p.sequential, p.highpass_hz, p.clip_rows = True, 0.0, False
    height_mm = r.u(1.0, 2.6)  # one standard deviation on paper
    x = _eeg_like(r, n) * (height_mm / p.gain_mm_per_mv)
    if min_long_side:
        apply_min_long_side(p, min_long_side)
    return render_page(x, p, rng, channels=names)


def _slow_waves(p: RenderParams, r: Rand, rng: np.random.Generator, sig: np.ndarray | None, min_long_side: int | None) -> np.ndarray:
    """One to five rows of slow monitoring curves (capnography, pressure, pleth, breathing)."""
    n = r.i(1, 5)
    names = tuple(_SLOW_NAMES[int(k)] for k in r.rng.permutation(len(_SLOW_NAMES))[:n])
    if p.profile != "clean" and r.p(0.35):  # often a dark monitor screen
        _sample_paper(p, r, replace(_MIXES[p.profile], dark=1.0))
    row = r.u(22.0, 45.0)
    _set_rows(p, lead_grid(names, 1), row, "slow_wave")
    p.sequential, p.highpass_hz, p.clip_rows = True, 0.0, False
    x = np.stack([_slow_wave(r, name) * (r.u(0.25, 0.55) * row / p.gain_mm_per_mv) for name in names])
    if min_long_side:
        apply_min_long_side(p, min_long_side)
    return render_page(x, p, rng, channels=names)


# ---------------------------------------------------------------------------------------------
# Canvas helpers
# ---------------------------------------------------------------------------------------------
_WORDS = (
    "the of and to in is for with that on as by this from at are be or an it was not have has can will which their more one all "
    "report result patient date time value level study data table figure page section note summary method total average range normal "
    "high low test sample number group rate change first second after before during between under over about each other these such "
    "may should also than only into most some when where there been were its they them then both many much new use used using shown "
    "based year month day week hour system process model case type part form order list item name code unit cost price amount account "
    "service office department general review plan project work team request status update final draft version reference comment"
).split()
_LAB_TESTS = (
    ("Hemoglobin", "g/dL", 13.5, 17.5, 1),
    ("Hematocrit", "%", 41.0, 53.0, 1),
    ("WBC", "10^3/uL", 4.5, 11.0, 1),
    ("Platelets", "10^3/uL", 150.0, 400.0, 0),
    ("RBC", "10^6/uL", 4.3, 5.9, 2),
    ("MCV", "fL", 80.0, 100.0, 0),
    ("Sodium", "mmol/L", 136.0, 145.0, 0),
    ("Potassium", "mmol/L", 3.5, 5.1, 1),
    ("Chloride", "mmol/L", 98.0, 107.0, 0),
    ("Bicarbonate", "mmol/L", 22.0, 29.0, 0),
    ("Urea", "mg/dL", 7.0, 20.0, 0),
    ("Creatinine", "mg/dL", 0.7, 1.3, 2),
    ("Glucose", "mg/dL", 70.0, 100.0, 0),
    ("Calcium", "mg/dL", 8.6, 10.3, 1),
    ("Magnesium", "mg/dL", 1.7, 2.2, 1),
    ("ALT", "U/L", 7.0, 56.0, 0),
    ("AST", "U/L", 10.0, 40.0, 0),
    ("Bilirubin", "mg/dL", 0.1, 1.2, 1),
    ("Albumin", "g/dL", 3.5, 5.0, 1),
    ("CRP", "mg/L", 0.0, 5.0, 1),
    ("Troponin T", "ng/L", 0.0, 14.0, 0),
    ("NT-proBNP", "pg/mL", 0.0, 125.0, 0),
    ("TSH", "mIU/L", 0.4, 4.0, 2),
    ("INR", "", 0.8, 1.2, 2),
    ("HbA1c", "%", 4.0, 5.6, 1),
    ("LDL", "mg/dL", 0.0, 100.0, 0),
    ("Lactate", "mmol/L", 0.5, 2.2, 1),
    ("pH", "", 7.35, 7.45, 2),
)
_SERIES_COLORS = ((31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189), (20, 20, 20), (140, 86, 75), (23, 150, 170), (120, 120, 120))


def _canvas_size(r: Rand, min_long_side: int | None, photo: bool, portrait: float) -> tuple[int, int]:
    """(width, height) of a free canvas in px. portrait is the share of upright pages."""
    long = math.exp(r.u(math.log(600.0), math.log(1400.0)))
    if min_long_side:
        long = max(long, min_long_side * (PHOTO_SIZE_RESERVE if photo else 1.0) + 4.0)
    ratio = r.u(1.25, 1.8) if r.p(0.8) else r.u(1.0, 1.25)  # long side over short side
    short = long / ratio
    return (int(short), int(long)) if r.p(portrait) else (int(long), int(short))


def _paper(r: Rand, w: int, h: int, dark: float = 0.06) -> tuple[np.ndarray, RGB, bool]:
    """A plain page of one color: (canvas RGB uint8 [h, w, 3], ink color, is_dark)."""
    is_dark = r.p(dark)
    if is_dark:
        v = r.i(10, 50)
        bg, ink = (v, v, v + r.i(0, 8)), (r.i(200, 240),) * 3
    else:
        v = r.i(238, 255)
        bg, ink = (v, v - r.i(0, 5), v - r.i(0, 12)), (r.i(0, 70),) * 3
    canvas = np.empty((h, w, 3), np.uint8)
    cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), bg, -1)
    return canvas, ink, is_dark


def _words(r: Rand, n: int) -> str:
    return " ".join(_WORDS[int(k)] for k in r.rng.integers(0, len(_WORDS), n))


def _text(img: np.ndarray, lines: tuple[str, ...], x: float, y: float, cap: float, ink: RGB, font: str, pitch: float = 1.9, align: str = "left", max_width: float | None = None) -> None:
    _draw_lines(img, lines, x, y, cap * pitch, font, cap, ink, align=align, max_width=max_width)


def _mix(a: RGB, b: RGB, k: float) -> RGB:
    return tuple(int(round(x + (y - x) * k)) for x, y in zip(a, b))


# ---------------------------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------------------------
def _text_page(r: Rand, w: int, h: int) -> np.ndarray:
    """Paragraphs of text in one or two columns, with an optional title and page number."""
    img, ink, _ = _paper(r, w, h)
    font = r.pick(FONTS)
    cap = max(r.u(0.007, 0.016) * max(w, h), 5.0)
    mx, my = r.u(0.05, 0.12) * w, r.u(0.05, 0.1) * h
    y = my + cap
    if r.p(0.6):
        big = cap * r.u(1.4, 2.4)
        _text(img, (_words(r, r.i(2, 6)).title(),), mx, y + big, big, ink, r.pick(FONTS), max_width=w - 2 * mx)
        y += big * 2.6
        if r.p(0.4):
            cv2.line(img, (int(mx), int(y - big * 0.6)), (int(w - mx), int(y - big * 0.6)), ink, 1)
    n_cols = 2 if (w > h and r.p(0.6)) or r.p(0.15) else 1
    gap = 0.04 * w
    col_w = (w - 2 * mx - (n_cols - 1) * gap) / n_cols
    chars = max(int(col_w / (cap * 0.95)), 8)  # about how many letters fit on a line
    pitch = r.u(1.7, 2.3)
    n_lines = int((h - my - y) / (cap * pitch))
    for c in range(n_cols):
        lines: list[str] = []
        while len(lines) < n_lines:
            for _ in range(r.i(2, 9)):  # one paragraph
                n_words = max(int(chars / 5.5 * r.u(0.75, 1.0)), 1)
                lines.append(_words(r, n_words)[:chars])
            lines[-1] = lines[-1][: r.i(4, chars)]
            lines.append("")
        _text(img, tuple(lines[:n_lines]), mx + c * (col_w + gap), y + cap, cap, ink, font, pitch=pitch, max_width=col_w)
    if r.p(0.5):
        _text(img, (f"{r.i(1, 40)}",), w / 2.0, h - my * 0.4, cap * 0.9, ink, font)
    return img


def _table(r: Rand, w: int, h: int) -> np.ndarray:
    """A table of numbers and words, with rule lines or shaded rows (a spreadsheet look)."""
    img, ink, dark = _paper(r, w, h)
    font = r.pick(FONTS)
    n_cols, n_rows = r.i(3, 9), r.i(6, 30)
    mx, my = r.u(0.03, 0.1) * w, r.u(0.04, 0.12) * h
    top = my
    cap = max(min(r.u(0.25, 0.42) * (h - 2 * my) / (n_rows + 1), 0.02 * max(w, h)), 5.0)
    if r.p(0.5):
        _text(img, (_words(r, r.i(2, 5)).title(),), mx, top + cap * 1.3, cap * 1.3, ink, font, max_width=w - 2 * mx)
        top += cap * 3.2
    row_h = (h - my - top) / (n_rows + 1)
    edges = np.concatenate([[0.0], np.cumsum(r.rng.uniform(0.6, 1.6, n_cols))])
    xs = mx + edges / edges[-1] * (w - 2 * mx)
    line_color = _mix(ink, tuple(int(v) for v in img[0, 0]), r.u(0.2, 0.7))
    shade = _mix(tuple(int(v) for v in img[0, 0]), ink, r.u(0.06, 0.16))
    style = r.pick(("grid", "rows", "zebra", "plain"), (0.4, 0.25, 0.25, 0.1))
    cv2.rectangle(img, (int(xs[0]), int(top)), (int(xs[-1]), int(top + row_h)), _mix(tuple(int(v) for v in img[0, 0]), ink, r.u(0.1, 0.3)), -1)
    for k in range(n_rows + 1):
        y0 = top + k * row_h
        if style == "zebra" and k % 2 == 0 and k > 0:
            cv2.rectangle(img, (int(xs[0]), int(y0)), (int(xs[-1]), int(y0 + row_h)), shade, -1)
        numeric = r.rng.random(n_cols) < 0.7
        for c in range(n_cols):
            if k == 0:
                cell = _words(r, 1).title()
            elif c == 0 and r.p(0.8):
                cell = _words(r, r.i(1, 2))
            elif numeric[c]:
                cell = f"{r.u(0.0, 10.0 ** r.i(1, 4)):.{r.i(0, 2)}f}"
            else:
                cell = _words(r, 1)
            _text(img, (cell,), xs[c] + 0.3 * cap, y0 + row_h / 2.0 + cap / 2.0, cap, ink, font, max_width=max(xs[c + 1] - xs[c] - 0.6 * cap, 8.0))
    if style in ("grid", "rows"):
        for k in range(n_rows + 2):
            y = int(top + k * row_h)
            cv2.line(img, (int(xs[0]), y), (int(xs[-1]), y), line_color, 1)
    if style == "grid":
        for x in xs:
            cv2.line(img, (int(x), int(top)), (int(x), int(top + (n_rows + 1) * row_h)), line_color, 1)
    return img


def _lab_report(r: Rand, w: int, h: int) -> np.ndarray:
    """A laboratory report: letterhead, patient lines, and a list of tests with values and ranges."""
    img, ink, _ = _paper(r, w, h, dark=0.0)
    font = r.pick(FONTS)
    mx, my = r.u(0.05, 0.1) * w, r.u(0.04, 0.08) * h
    cap = max(r.u(0.008, 0.013) * max(w, h), 5.0)
    y = my + cap * 1.6
    _text(img, (r.pick(("LABORATORY REPORT", "Clinical Laboratory", "Laboratory Results", "Pathology Report", "CUMULATIVE RESULTS")),), mx, y, cap * 1.6, ink, r.pick(FONTS))
    _text(img, (f"Page 1 of {r.i(1, 4)}", f"Printed {r.i(1, 28):02d}.{r.i(1, 12):02d}.{r.i(2005, 2026)}"), w - mx, y - cap * 0.6, cap * 0.9, ink, font, align="right")
    y += cap * 2.4
    left = (f"Patient ID: {r.i(10000, 9999999)}", f"Age: {r.i(18, 96)}   Sex: {r.pick(('M', 'F'))}", f"Ward: {r.pick(('ED', 'ICU', 'Medicine', 'Clinic 3', 'CCU'))}")
    right = (f"Sample: {r.pick(('Serum', 'Plasma', 'Whole blood'))}", f"Collected: {r.i(1, 28):02d}.{r.i(1, 12):02d}.{r.i(2005, 2026)} {r.i(0, 23):02d}:{r.i(0, 59):02d}", f"Order: {r.i(100000, 99999999)}")
    _text(img, left, mx, y, cap, ink, font, max_width=0.45 * w)
    _text(img, right, 0.52 * w, y, cap, ink, font, max_width=0.45 * w - mx)
    y += cap * 1.9 * 3 + cap
    cv2.line(img, (int(mx), int(y)), (int(w - mx), int(y)), ink, 1)
    cols = np.array([0.0, 0.36, 0.52, 0.62, 0.78]) * (w - 2 * mx) + mx
    y += cap * 2.2
    for x, name in zip(cols, ("Test", "Result", "Flag", "Unit", "Reference")):
        _text(img, (name,), x, y, cap, ink, font)
    y += cap * 0.9
    cv2.line(img, (int(mx), int(y)), (int(w - mx), int(y)), ink, 1)
    pitch = cap * r.u(1.9, 2.6)
    order = r.rng.permutation(len(_LAB_TESTS))
    k = 0
    while y + pitch * 2.0 < h - my and k < len(order):
        if k % 9 == 0 and r.p(0.6):
            y += pitch
            _text(img, (r.pick(("HEMATOLOGY", "CHEMISTRY", "COAGULATION", "CARDIAC MARKERS", "ENDOCRINE")),), mx, y, cap, ink, font)
        name, unit, lo, hi, digits = _LAB_TESTS[int(order[k])]
        value = lo + (hi - lo) * r.u(-0.4, 1.4)
        flag = "H" if value > hi else ("L" if value < lo else "")
        y += pitch
        for x, cell in zip(cols, (name, f"{max(value, 0.0):.{digits}f}", flag, unit, f"{lo:g} - {hi:g}")):
            if cell:
                _text(img, (cell,), x, y, cap, ink, font)
        k += 1
    return img


# ---------------------------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------------------------
def _axes(img: np.ndarray, r: Rand, box: tuple[int, int, int, int], ink: RGB, font: str, cap: float, grid: bool) -> None:
    """Axis lines, ticks, tick labels, and optional grid lines for the plot box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    bg = tuple(int(v) for v in img[0, 0])
    nx, ny = r.i(3, 10), r.i(3, 8)
    if grid:
        color = _mix(bg, ink, r.u(0.1, 0.3))
        for k in range(nx + 1):
            x = int(x0 + (x1 - x0) * k / nx)
            cv2.line(img, (x, y0), (x, y1), color, 1)
        for k in range(ny + 1):
            y = int(y0 + (y1 - y0) * k / ny)
            cv2.line(img, (x0, y), (x1, y), color, 1)
    if r.p(0.5):
        cv2.rectangle(img, (x0, y0), (x1, y1), ink, 1)
    else:
        cv2.line(img, (x0, y0), (x0, y1), ink, 1)
        cv2.line(img, (x0, y1), (x1, y1), ink, 1)
    xa, xs = r.u(0.0, 50.0), r.u(1.0, 500.0)
    ya, ys = r.u(-50.0, 50.0), r.u(1.0, 300.0)
    tick = max(int(cap * 0.5), 2)
    for k in range(nx + 1):
        x = int(x0 + (x1 - x0) * k / nx)
        cv2.line(img, (x, y1), (x, y1 + tick), ink, 1)
        _text(img, (f"{xa + xs * k / nx:.0f}",), x - cap, y1 + tick + cap * 1.5, cap, ink, font)
    for k in range(ny + 1):
        y = int(y1 - (y1 - y0) * k / ny)
        cv2.line(img, (x0 - tick, y), (x0, y), ink, 1)
        _text(img, (f"{ya + ys * k / ny:.0f}",), x0 - tick - 0.4 * cap, y + cap / 2.0, cap, ink, font, align="right")


def _chart_frame(r: Rand, w: int, h: int) -> tuple[np.ndarray, RGB, str, float, list[tuple[int, int, int, int]]]:
    """Page, ink, font, text size, and the plot boxes of a chart (one panel, or a few stacked ones)."""
    img, ink, _ = _paper(r, w, h, dark=0.1)
    font = r.pick(FONTS)
    cap = max(r.u(0.011, 0.02) * min(w, h), 5.0)
    left, right, top, bottom = int(cap * r.u(5.0, 8.0)), int(cap * r.u(1.5, 5.0)), int(cap * r.u(2.0, 5.0)), int(cap * r.u(3.5, 6.0))
    if r.p(0.6):
        _text(img, (_words(r, r.i(2, 5)).title(),), left, top - cap * 0.8, cap * 1.2, ink, font, max_width=w - left - right)
        top += int(cap * 1.5)
    if r.p(0.5):
        _text(img, (_words(r, r.i(1, 3)),), (left + w - right) / 2.0 - 3 * cap, h - cap * 0.8, cap, ink, font)
    n = r.pick((1, 2, 3, 4), (0.7, 0.14, 0.1, 0.06))
    gap = int(cap * 3.5)
    ph = (h - top - bottom - (n - 1) * gap) // n
    return img, ink, font, cap, [(left, top + k * (ph + gap), w - right, top + k * (ph + gap) + ph) for k in range(n)]


def _series(r: Rand, n: int) -> np.ndarray:
    """One data series in [0, 1], float64 [n]."""
    kind = r.pick(("walk", "smooth", "noisy", "steps", "peaks"), (0.3, 0.25, 0.2, 0.1, 0.15))
    x = np.linspace(0.0, 1.0, n)
    if kind == "walk":
        y = np.cumsum(r.rng.standard_normal(n))
    elif kind == "smooth":
        y = sum(r.u(0.2, 1.0) * np.sin(2.0 * math.pi * r.u(0.3, 4.0) * x + r.u(0.0, 6.28)) for _ in range(3))
    elif kind == "noisy":
        y = r.u(-2.0, 2.0) * x + r.u(0.1, 0.6) * r.rng.standard_normal(n)
    elif kind == "steps":
        y = np.repeat(r.rng.standard_normal(n // 12 + 1), 12)[:n]
    else:
        y = sum(r.u(0.3, 1.0) * np.exp(-(((x - r.u(0.0, 1.0)) / r.u(0.01, 0.08)) ** 2)) for _ in range(r.i(1, 6))) + 0.02 * r.rng.standard_normal(n)
    y = y - y.min()
    return y / max(float(y.max()), 1e-9) * r.u(0.4, 1.0) + r.u(0.0, 0.3)


def _line_chart(r: Rand, w: int, h: int) -> np.ndarray:
    """One or a few panels with line series, axes, and sometimes a legend."""
    img, ink, font, cap, boxes = _chart_frame(r, w, h)
    grid = r.p(0.5)
    for x0, y0, x1, y1 in boxes:
        _axes(img, r, (x0, y0, x1, y1), ink, font, cap, grid)
        for k in range(r.i(1, 4 if len(boxes) == 1 else 2)):
            n = r.i(20, 600)
            y = np.clip(_series(r, n), 0.0, 1.2)
            pts = np.stack([np.linspace(x0, x1, n), y1 - y / 1.25 * (y1 - y0)], axis=1)
            color = r.pick(_SERIES_COLORS) if ink[0] < 128 else _mix(r.pick(_SERIES_COLORS), (255, 255, 255), 0.45)
            cv2.polylines(img, [np.rint(pts * 16).astype(np.int32).reshape(-1, 1, 2)], False, color, r.i(1, 2), cv2.LINE_AA, 4)
            if n < 60 and r.p(0.5):
                for px, py in pts:
                    cv2.circle(img, (int(px), int(py)), max(int(cap * 0.3), 2), color, -1, cv2.LINE_AA)
    if r.p(0.4):
        x0, y0, x1, _ = boxes[0]
        lx, ly = int(x1 - cap * 12), int(y0 + cap)
        for k in range(r.i(1, 3)):
            color = _SERIES_COLORS[k]
            cv2.line(img, (lx, int(ly + k * cap * 2 + cap / 2)), (int(lx + cap * 2), int(ly + k * cap * 2 + cap / 2)), color, 2)
            _text(img, (_words(r, 1),), lx + cap * 2.6, ly + k * cap * 2 + cap, cap, ink, font)
    return img


def _bar_chart(r: Rand, w: int, h: int) -> np.ndarray:
    """Bars (upright or lying, single or grouped) with axes."""
    img, ink, font, cap, boxes = _chart_frame(r, w, h)
    x0, y0, x1, y1 = boxes[0][0], boxes[0][1], boxes[-1][2], boxes[-1][3]
    _axes(img, r, (x0, y0, x1, y1), ink, font, cap, r.p(0.3))
    n, groups = r.i(3, 16), r.pick((1, 2, 3), (0.6, 0.3, 0.1))
    colors = [r.pick(_SERIES_COLORS) for _ in range(groups)]
    lying = r.p(0.25)
    span = (y1 - y0) if lying else (x1 - x0)
    slot = span / n
    fill = r.u(0.5, 0.9)
    for k in range(n):
        for g in range(groups):
            v = r.u(0.05, 1.0)
            a = slot * (k + (1.0 - fill) / 2.0 + fill * g / groups)
            b = a + slot * fill / groups
            if lying:
                cv2.rectangle(img, (x0 + 1, int(y0 + a)), (int(x0 + v * (x1 - x0)), int(y0 + b)), colors[g], -1)
            else:
                cv2.rectangle(img, (int(x0 + a), int(y1 - v * (y1 - y0))), (int(x0 + b), y1 - 1), colors[g], -1)
    return img


def _scatter_plot(r: Rand, w: int, h: int) -> np.ndarray:
    """Clouds of points with axes and sometimes a fitted line."""
    img, ink, font, cap, boxes = _chart_frame(r, w, h)
    x0, y0, x1, y1 = boxes[0][0], boxes[0][1], boxes[-1][2], boxes[-1][3]
    _axes(img, r, (x0, y0, x1, y1), ink, font, cap, r.p(0.4))
    radius = max(int(r.u(0.002, 0.006) * min(w, h)), 1)
    for _ in range(r.i(1, 3)):
        n = r.i(30, 400)
        cx, cy, sx, sy, slope = r.u(0.2, 0.8), r.u(0.2, 0.8), r.u(0.04, 0.25), r.u(0.03, 0.15), r.u(-0.8, 0.8)
        u = cx + sx * r.rng.standard_normal(n)
        v = cy + slope * (u - cx) + sy * r.rng.standard_normal(n)
        keep = (u > 0.0) & (u < 1.0) & (v > 0.0) & (v < 1.0)
        color = r.pick(_SERIES_COLORS)
        for px, py in zip(x0 + u[keep] * (x1 - x0), y1 - v[keep] * (y1 - y0)):
            cv2.circle(img, (int(px), int(py)), radius, color, -1 if r.p(0.9) else 1, cv2.LINE_AA)
        if r.p(0.3):
            cv2.line(img, (int(x0 + 0.05 * (x1 - x0)), int(y1 - np.clip(cy + slope * (0.05 - cx), 0, 1) * (y1 - y0))), (int(x0 + 0.95 * (x1 - x0)), int(y1 - np.clip(cy + slope * (0.95 - cx), 0, 1) * (y1 - y0))), color, 2, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------------------------
# Photo-like content without any page
# ---------------------------------------------------------------------------------------------
def _color_field(r: Rand, w: int, h: int) -> np.ndarray:
    """Smooth color fields at several scales, like an out-of-focus photo."""
    small = (max(w // 4, 8), max(h // 4, 8))
    acc = np.zeros((small[1], small[0], 3), np.float32)
    weight = 1.0
    for cells in (r.i(2, 4), r.i(5, 10), r.i(12, 28)):
        low = r.rng.random((max(int(cells * h / max(w, h)), 2), max(int(cells * w / max(w, h)), 2), 3), dtype=np.float32)
        acc += weight * cv2.resize(low, small, interpolation=cv2.INTER_CUBIC)
        weight *= r.u(0.3, 0.7)
    if r.p(0.4):  # mostly gray scenes exist too
        acc[:] = acc.mean(axis=2, keepdims=True) + r.u(0.0, 0.3) * (acc - acc.mean(axis=2, keepdims=True))
    acc -= acc.min()
    acc *= 255.0 * r.u(0.6, 1.0) / max(float(acc.max()), 1e-6)
    img = cv2.resize(acc.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    if r.p(0.5):
        _grain(img, r, r.i(3, 14))
    return img


def _grain(img: np.ndarray, r: Rand, amp: int) -> None:
    """Add fine noise of half range amp gray levels in place (a repeated tile, cheap)."""
    h, w = img.shape[:2]
    tile = r.rng.integers(0, 2 * amp + 1, size=(128, 128, 3), dtype=np.uint8)
    full = cv2.repeat(tile, h // 128 + 1, w // 128 + 1)[:h, :w]
    cv2.subtract(img, (amp, amp, amp, 0), dst=img)
    cv2.add(img, full, dst=img)


def _gradient(r: Rand, w: int, h: int) -> np.ndarray:
    """A linear or round color ramp between two or three colors, sometimes in bands."""
    sw, sh = max(w // 4, 8), max(h // 4, 8)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, sh, dtype=np.float32), np.linspace(-1.0, 1.0, sw, dtype=np.float32), indexing="ij")
    if r.p(0.7):
        ang = r.u(0.0, 2.0 * math.pi)
        t = 0.5 + 0.5 * (xx * math.cos(ang) + yy * math.sin(ang)) / (abs(math.cos(ang)) + abs(math.sin(ang)))
    else:
        t = np.sqrt((xx - r.u(-0.6, 0.6)) ** 2 + (yy - r.u(-0.6, 0.6)) ** 2) / r.u(0.8, 1.8)
    t = np.clip(t, 0.0, 1.0)
    if r.p(0.25):
        levels = r.i(4, 20)
        t = np.floor(t * levels) / levels
    a, b = np.array(r.rgb((0, 255), (0, 255), (0, 255)), np.float32), np.array(r.rgb((0, 255), (0, 255), (0, 255)), np.float32)
    if r.p(0.4):
        a[:], b[:] = a.mean(), b.mean()
    low = a[None, None, :] + (b - a)[None, None, :] * t[:, :, None]
    if r.p(0.3):  # a third color in the middle
        c = np.array(r.rgb((0, 255), (0, 255), (0, 255)), np.float32)
        low += (c - (a + b) / 2.0)[None, None, :] * (1.0 - np.abs(2.0 * t - 1.0))[:, :, None]
    img = cv2.resize(np.clip(low, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    if r.p(0.4):
        _grain(img, r, r.i(2, 10))
    return img


def _blobs(r: Rand, w: int, h: int) -> np.ndarray:
    """Colored shapes with sharp or soft edges on a plain or shaded ground."""
    img = np.empty((h, w, 3), np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), r.rgb((0, 255), (0, 255), (0, 255)), -1)
    gray = r.p(0.35)
    for _ in range(r.i(4, 40)):
        color = (r.i(0, 255),) * 3 if gray else r.rgb((0, 255), (0, 255), (0, 255))
        cx, cy = int(r.u(-0.1, 1.1) * w), int(r.u(-0.1, 1.1) * h)
        size = r.u(0.02, 0.35) * min(w, h)
        kind = r.pick(("ellipse", "box", "poly", "line"), (0.4, 0.25, 0.2, 0.15))
        if kind == "ellipse":
            cv2.ellipse(img, (cx, cy), (max(int(size), 2), max(int(size * r.u(0.3, 1.0)), 2)), r.u(0.0, 180.0), 0, 360, color, -1, cv2.LINE_AA)
        elif kind == "box":
            cv2.rectangle(img, (cx, cy), (cx + int(size * r.u(0.4, 2.0)), cy + int(size * r.u(0.4, 2.0))), color, -1)
        elif kind == "poly":
            pts = np.array([[cx, cy]]) + (r.rng.random((r.i(3, 6), 2)) * 2.0 - 1.0) * size
            cv2.fillPoly(img, [pts.astype(np.int32)], color, cv2.LINE_AA)
        else:
            cv2.line(img, (cx, cy), (cx + int(r.u(-2.0, 2.0) * size), cy + int(r.u(-2.0, 2.0) * size)), color, max(int(size * r.u(0.02, 0.2)), 1), cv2.LINE_AA)
    if r.p(0.5):
        k = r.i(1, max(min(w, h) // 40, 2)) * 2 + 1
        cv2.blur(img, (k, k), dst=img)
    if r.p(0.3):
        _grain(img, r, r.i(3, 12))
    return img


def _texture(r: Rand, w: int, h: int) -> np.ndarray:
    """A fine repeating pattern: stripes, checks, dots, weave, or filtered noise."""
    t = r.pick((64, 96, 128, 192, 256))
    yy, xx = np.meshgrid(np.arange(t, dtype=np.float32), np.arange(t, dtype=np.float32), indexing="ij")
    kind = r.pick(("stripes", "checks", "dots", "weave", "noise"), (0.25, 0.15, 0.2, 0.15, 0.25))
    nx, ny = r.i(0, max(t // 6, 1)), r.i(1, max(t // 6, 1))  # whole periods per tile, so the tile repeats without a seam
    if kind == "stripes":
        g = 0.5 + 0.5 * np.sin(2.0 * math.pi * (nx * xx + ny * yy) / t)
        if r.p(0.5):
            g = (g > r.u(0.3, 0.7)).astype(np.float32)
    elif kind == "checks":
        n = r.i(2, max(t // 8, 2))
        g = ((np.floor(xx * n / t) + np.floor(yy * n / t)) % 2).astype(np.float32)
    elif kind == "dots":
        n = r.i(3, max(t // 8, 3))
        g = (np.hypot((xx * n / t) % 1.0 - 0.5, (yy * n / t) % 1.0 - 0.5) < r.u(0.15, 0.45)).astype(np.float32)
    elif kind == "weave":
        n = r.i(3, max(t // 8, 3))
        g = 0.5 + 0.25 * np.sin(2.0 * math.pi * n * xx / t) * np.sign(np.sin(math.pi * n * yy / t)) + 0.25 * np.sin(2.0 * math.pi * n * yy / t)
    else:
        g = r.rng.random((t, t), dtype=np.float32)
        k = r.i(0, 3) * 2 + 1
        if k > 1:
            pad = k // 2  # blur a copy that continues around the edges, so the tile still repeats without a seam
            g = cv2.blur(cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_WRAP), (k, k))[pad:-pad, pad:-pad]
            g = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)
    a, b = np.array(r.rgb((0, 255), (0, 255), (0, 255)), np.float32), np.array(r.rgb((0, 255), (0, 255), (0, 255)), np.float32)
    if r.p(0.5):
        a[:], b[:] = a.mean(), b.mean()
    tile = np.clip(a[None, None, :] + (b - a)[None, None, :] * np.clip(g, 0.0, 1.0)[:, :, None], 0, 255).astype(np.uint8)
    scale = r.pick((1, 1, 2, 3))
    if scale > 1:
        tile = cv2.resize(tile, (t * scale, t * scale), interpolation=cv2.INTER_NEAREST if r.p(0.5) else cv2.INTER_LINEAR)
    th, tw = tile.shape[:2]
    return np.ascontiguousarray(cv2.repeat(tile, h // th + 1, w // tw + 1)[:h, :w])


def _noise(r: Rand, w: int, h: int) -> np.ndarray:
    """Plain noise: gray or colored, uniform or bell shaped, single pixels or small blocks."""
    block = r.pick((1, 1, 2, 3, 4, 8))
    sh, sw = -(-h // block), -(-w // block)
    channels = 1 if r.p(0.5) else 3
    if r.p(0.5):
        low = r.rng.integers(0, 256, size=(sh, sw, channels), dtype=np.uint8)
    else:
        low = np.clip(r.u(60.0, 200.0) + r.u(8.0, 70.0) * r.rng.standard_normal((sh, sw, channels), dtype=np.float32), 0, 255).astype(np.uint8)
    if channels == 1:
        low = cv2.cvtColor(low, cv2.COLOR_GRAY2RGB)
    if block > 1:
        low = cv2.resize(low, (sw * block, sh * block), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(low[:h, :w])


# ---------------------------------------------------------------------------------------------
# Other medical images, crude
# ---------------------------------------------------------------------------------------------
def _medical_image(r: Rand, w: int, h: int) -> np.ndarray:
    """A dark image with bright soft structures: radiograph, echo sector, or CT slice look."""
    sw, sh = max(w // 2, 16), max(h // 2, 16)  # drawn at half size: everything here is soft
    g = np.zeros((sh, sw), np.uint8)
    kind = r.pick(("xray", "echo", "ct"), (0.4, 0.35, 0.25))
    m = min(sw, sh)
    if kind == "xray":
        g[:] = r.i(0, 25)
        cx, cy = sw // 2 + int(r.u(-0.05, 0.05) * sw), sh // 2
        cv2.ellipse(g, (cx, cy), (int(0.42 * sw), int(0.5 * sh)), 0, 0, 360, r.i(110, 190), -1)  # the body
        for side in (-1, 1):  # two dark lungs
            cv2.ellipse(g, (cx + side * int(0.17 * sw), cy - int(0.05 * sh)), (int(0.13 * sw), int(0.3 * sh)), side * r.u(3.0, 12.0), 0, 360, r.i(30, 80), -1)
        cv2.rectangle(g, (cx - int(0.035 * sw), 0), (cx + int(0.035 * sw), sh), r.i(170, 230), -1)  # the spine
        cv2.ellipse(g, (cx + int(0.05 * sw), cy + int(0.18 * sh)), (int(0.13 * sw), int(0.12 * sh)), 20, 0, 360, r.i(150, 210), -1)  # the heart
        k = max(m // 14, 1) * 2 + 1
        g = cv2.blur(g, (k, k))
        ribs = np.zeros_like(g)
        for i in range(r.i(6, 10)):
            y = int(sh * (0.15 + 0.07 * i))
            for side in (-1, 1):
                cv2.ellipse(ribs, (cx + side * int(0.2 * sw), y), (int(0.2 * sw), int(0.06 * sh)), side * 12, 180, 360, r.i(25, 55), max(m // 90, 1), cv2.LINE_AA)
        g = cv2.add(g, cv2.blur(ribs, (3, 3)))
    elif kind == "echo":
        apex = (sw // 2 + int(r.u(-0.1, 0.1) * sw), int(r.u(0.02, 0.1) * sh))
        radius, half = int(r.u(0.8, 0.95) * (sh - apex[1])), r.u(30.0, 48.0)
        speckle = r.rng.random((max(sh // 3, 4), max(sw // 3, 4)), dtype=np.float32) ** 2
        tissue = np.zeros((sh, sw), np.uint8)
        for _ in range(r.i(3, 7)):  # walls and valves: bright curved bands
            c = (int(r.u(0.2, 0.8) * sw), int(r.u(0.2, 0.9) * sh))
            a0 = r.u(0.0, 360.0)
            cv2.ellipse(tissue, c, (int(r.u(0.08, 0.3) * sw), int(r.u(0.08, 0.3) * sh)), r.u(0.0, 180.0), a0, a0 + r.u(60.0, 300.0), r.i(120, 255), max(int(r.u(0.01, 0.05) * m), 1), cv2.LINE_AA)
        tissue = cv2.add(cv2.blur(tissue, (5, 5)), r.i(10, 40))
        g = cv2.multiply(tissue, cv2.resize(speckle, (sw, sh), interpolation=cv2.INTER_LINEAR), scale=1.6, dtype=cv2.CV_8U)
        sector = np.zeros((sh, sw), np.uint8)
        cv2.ellipse(sector, apex, (radius, radius), 90.0, -half, half, 255, -1, cv2.LINE_AA)
        g = cv2.multiply(g, sector, scale=1.0 / 255.0)
    else:
        c = (sw // 2, sh // 2)
        ax = (int(r.u(0.3, 0.42) * sw), int(r.u(0.3, 0.45) * sh))
        cv2.ellipse(g, c, ax, 0, 0, 360, r.i(70, 120), -1, cv2.LINE_AA)  # soft tissue
        cv2.ellipse(g, c, ax, 0, 0, 360, r.i(210, 255), max(int(r.u(0.012, 0.035) * m), 1), cv2.LINE_AA)  # bone ring
        for _ in range(r.i(3, 9)):
            cc = (c[0] + int(r.u(-0.6, 0.6) * ax[0]), c[1] + int(r.u(-0.6, 0.6) * ax[1]))
            cv2.ellipse(g, cc, (int(r.u(0.03, 0.14) * sw), int(r.u(0.03, 0.14) * sh)), r.u(0.0, 180.0), 0, 360, r.i(20, 190), -1, cv2.LINE_AA)
        g = cv2.blur(g, (3, 3))
    noise = r.rng.integers(0, r.i(6, 30), size=(128, 128), dtype=np.uint8)
    g = cv2.add(g, cv2.repeat(noise, sh // 128 + 1, sw // 128 + 1)[:sh, :sw])
    img = cv2.cvtColor(cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    cap = max(0.012 * max(w, h), 5.0)
    if r.p(0.7):  # the small white text that scanners burn into the corners
        lines = tuple(r.pick((f"ID {r.i(1000, 999999)}", f"{r.i(1, 28):02d}.{r.i(1, 12):02d}.{r.i(2000, 2026)}", f"{r.i(40, 140)} kV", f"W {r.i(200, 2000)} L {r.i(-200, 400)}", f"{r.u(1.5, 5.0):.1f} MHz", f"Depth {r.i(8, 22)} cm", "PORTABLE", "AP", "PA", "L", "R")) for _ in range(r.i(1, 4)))
        _text(img, lines, cap, cap * 2.0, cap, (230, 230, 230), "cv_regular")
        if r.p(0.5):
            _text(img, (r.pick(("L", "R", "AP", "SUPINE")),), w - cap * 2.0, cap * 2.5, cap * 1.6, (240, 240, 240), "cv_bold", align="right")
    return img


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------
_PAGE_KINDS = {"blank_paper": _blank_paper, "rhythm_strip": _rhythm_strip, "few_leads": _few_leads, "eeg": _eeg, "slow_wave": _slow_waves}
# kind -> (generator, share of upright canvases)
_CANVAS_KINDS = {
    "text_page": (_text_page, 0.7),
    "table": (_table, 0.4),
    "lab_report": (_lab_report, 0.75),
    "line_chart": (_line_chart, 0.15),
    "bar_chart": (_bar_chart, 0.2),
    "scatter_plot": (_scatter_plot, 0.2),
    "color_field": (_color_field, 0.35),
    "gradient": (_gradient, 0.35),
    "blobs": (_blobs, 0.35),
    "texture": (_texture, 0.35),
    "noise": (_noise, 0.35),
    "medical_image": (_medical_image, 0.5),
}


def render_non_ecg(
    rng: np.random.Generator,
    profile: str = "train",
    min_long_side: int | None = None,
    sig_mv: np.ndarray | None = None,
    kind: str | None = None,
) -> np.ndarray:
    """Draw one image that is not a full 12-lead ECG page.

    rng: the only source of randomness; the result is the same for the same generator state.
    profile: one of ecgai.render.PROFILES. It sets the page style of the kinds that use ECG
        furniture and, for every kind, whether and how strongly photo effects are applied,
        exactly as for a real page of that profile ("clean": never).
    min_long_side: as in render_training_image: the result is at least this many px on its long
        side. Small parts cut out of a page are enlarged for that if they have to be.
    sig_mv: a real 12-lead recording, float [12, 2500] mV in LEADS order, used for the strips
        and the pages with few leads. Without it a synthetic ECG is drawn there.
    kind: one of NON_ECG_KINDS, or None to pick one with the shares in NON_ECG_WEIGHTS.

    Returns a gray uint8 image [H, W] (already passed through ecgai.preprocess.to_gray, the same
    conversion every ECG page gets); the size varies, the caller letterboxes it.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}, expected one of {PROFILES}")
    if kind is not None and kind not in NON_ECG_KINDS:
        raise ValueError(f"unknown kind {kind!r}, expected one of {NON_ECG_KINDS}")
    seeds = rng.integers(0, 2**63 - 1, size=4)
    r = Rand(np.random.default_rng(int(seeds[0])))
    picked = r.pick(NON_ECG_KINDS, NON_ECG_WEIGHTS)
    kind = picked if kind is None else kind
    # The sampler of real pages: the same furniture, the same photo effects, the same strengths.
    params = sample_params(np.random.default_rng(int(seeds[1])), profile)
    if kind in _PAGE_KINDS:
        img = _PAGE_KINDS[kind](params, r, np.random.default_rng(int(seeds[2])), sig_mv, min_long_side)
    else:
        draw, portrait = _CANVAS_KINDS[kind]
        img = draw(r, *_canvas_size(r, min_long_side, params.photo, portrait))
    img = finish_image(np.ascontiguousarray(img), params, np.random.default_rng(int(seeds[3])), min_long_side)
    if min_long_side and max(img.shape[:2]) < min_long_side:  # a small part of a page: enlarge it
        k = (min_long_side + 0.5) / max(img.shape[:2])
        img = cv2.resize(img, (int(math.ceil(img.shape[1] * k)), int(math.ceil(img.shape[0] * k))), interpolation=cv2.INTER_LINEAR)
    return to_gray(img)
