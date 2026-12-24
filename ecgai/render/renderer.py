"""Draw 12-lead ECG pages (printout, PDF export, or screen style) from waveforms.

The image model only ever sees what this module draws, so the page must be physically exact and
varied enough to cover real printouts. Everything is drawn with OpenCV and numpy.

Coordinates
-----------
Pixel centers sit at integer coordinates (the OpenCV convention). For a drawn segment
(see the geometry returned by render_page):

    x = x0 + (t - t0) * speed_mm_per_s * px_per_mm          t in seconds
    y = baseline_y - sign * v_mV * gain_mm_per_mv * px_per_mm

Grid lines sit at grid.x0 + k * px_per_mm (minor, every 1 mm) and every fifth one is a major line.

Label independence
------------------
sample_params never sees the signal, and render_page never derives text from it. All header,
footer, and interpretation text is drawn from the random generator only, so text carries no
information about the ECG content. The one exception is deliberate and label free: the footer
may state the true paper speed and gain, as real machines do.

Gain and speed
--------------
One gain applies to all 12 leads (pages with chest leads at half gain are not drawn). The page
layout is sampled without looking at the gain: row spacing and the blank bands above the first
and below the last trace have the same distribution at 5, 10 and 20 mm/mV, so the only cues to
the gain are the calibration pulse and the scale text. The one exception: pages with twelve rows
are never drawn at 20 mm/mV, because their rows are too close for double gain. Tall complexes therefore run into the
neighbouring row or the header, and they stop at the paper edge or are cut off by a crop, as on
real pages. A page with a gain other than 10 mm/mV or a speed other than 25 mm/s always has a
calibration pulse, and no crop removes it.

Profiles (PROFILES)
-------------------
"clean"        one fixed canonical page, no randomness.
"train"        everything varies; 60 percent of pages get photo effects; about 4 percent have a
               cut into the trace area or a covered patch (never in the other profiles).
"eval_photo"   the five standard layouts with photo effects of one moderate strength.
"eval_varied"  the page types that training has and eval_photo leaves out, in large shares:
               Cabrera order, rare layouts, dark monitor style pages, cropped screenshots, half
               and double gain, 50 mm/s; photo effects of random strength in half of the pages.
"""
from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal as sps
from scipy.ndimage import uniform_filter1d

from ecgai.core import DURATION_S, FS, LEADS, N_LEADS, N_SAMPLES
from ecgai.render.augment import Rand, _scratch, add_cover, augment_photo

PROFILES: tuple[str, ...] = ("clean", "train", "eval_photo", "eval_varied")

TRACE_WIDTH_MM = 250.0  # width of the waveform area: 10 s at 25 mm/s on every supported layout
CAL_PULSE_MV = 1.0
CAL_PULSE_S = 0.2
CAL_PAD_MM = 5.0  # room around the calibration pulse: 0.5 gap, 1.5 lead in, 1.5 lead out, 1.5 gap
CLIP_MIN_MV = 2.5  # pages that clip traces to their row still show at least this much either way
MAX_PAGE_PIXELS = 2.0e6  # px_per_mm is lowered for unusually large pages to bound render time
COLUMN_MM = TRACE_WIDTH_MM / 4.0  # one column of a 3x4 page; the deepest sideways cut into the traces
CAL_KEEP_MM = 4.5  # paper kept beside a calibration pulse, so that tight photo framing cannot cut it
PHOTO_SIZE_RESERVE = 1.2  # with min_long_side a page that gets photo effects is drawn this much larger

_SHIFT = 4  # fractional bits for sub-pixel drawing (1/16 px)
_ONE = 1 << _SHIFT

RGB = tuple[int, int, int]

# ---------------------------------------------------------------------------------------------
# Lead arrangements
# ---------------------------------------------------------------------------------------------
CABRERA: tuple[str, ...] = ("aVL", "I", "-aVR", "II", "aVF", "III", "V1", "V2", "V3", "V4", "V5", "V6")


def lead_grid(order: tuple[str, ...], n_cols: int) -> tuple[tuple[str, ...], ...]:
    """Arrange 12 lead names column by column into rows: result[row][col] = order[col * n_rows + row]."""
    n_rows = len(order) // n_cols
    return tuple(tuple(order[c * n_rows + r] for c in range(n_cols)) for r in range(n_rows))


_GRID_3X4 = lead_grid(LEADS, 4)


@dataclass
class RenderParams:
    """Every sampled choice for one page. The defaults are the canonical "clean" page."""

    profile: str = "clean"
    # ---- layout
    layout: str = "3x4_1r"  # name of the layout family, for bookkeeping only
    lead_grid: tuple[tuple[str, ...], ...] = _GRID_3X4  # [row][col] lead names, "-aVR" is inverted aVR
    rhythm_leads: tuple[str, ...] = ("II",)  # full-width strips below the lead rows
    sequential: bool = True  # column c shows the c-th time window (False: all columns show the first)
    t_offset_s: float = 0.0  # start of the first window within the 10 s recording
    speed_mm_per_s: float = 25.0
    gain_mm_per_mv: float = 10.0
    px_per_mm: float = 4.0
    row_height_mm: float = 40.0
    rhythm_height_mm: float = 40.0
    margin_mm: tuple[float, float, float, float] = (5.0, 5.0, 5.0, 5.0)  # left, top, right, bottom
    plot_pad_mm: tuple[float, float] = (15.0, 5.0)  # plot area above the first and below the last row
    # band (the default leaves 4 mV above and 3 mV below). May be negative: the plot area then ends
    # inside the row band, close to the first or last baseline (a page cropped close to the traces).
    crop: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # fraction of the border outside the
    # trace box that is cut away on the left, top, right, bottom (screenshot style crop)
    trace_cut_mm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # cut INTO the trace area on
    # the left, top, right, bottom, in mm from the start of the traces, the plot top, the end of the
    # traces, the plot bottom (0 = no cut). Leads are lost. Training only.
    # ---- paper and grid
    background: RGB = (255, 255, 255)
    grid_style: str = "solid"  # "solid" | "dotted" (minor dots) | "major_only" | "none"
    grid_color: RGB = (226, 92, 104)  # color of a full-strength line
    grid_minor_alpha: float = 0.45  # line strength, 0 = background, 1 = grid_color
    grid_major_alpha: float = 1.0
    grid_minor_width_px: float = 1.0
    grid_major_width_px: float = 1.0
    grid_antialiased: bool = True
    grid_full_page: bool = True  # False: the grid covers only the plot area
    frame: bool = False  # thin rectangle around the plot area
    # ---- trace
    trace_color: RGB = (0, 0, 0)
    trace_width_px: float = 1.0
    trace_antialiased: bool = True  # False: jagged, low DPI look
    clip_rows: bool = False  # True: traces are clipped to their row band (at least 2.5 mV either way)
    # ---- signal presentation (what the machine does to the signal before printing)
    highpass_hz: float = 0.0  # baseline wander filter, 0 = off
    lowpass_hz: float = 0.0  # muscle filter, 0 = off
    mains_hz: float = 0.0  # mains interference frequency, 0 = none
    mains_mv: float = 0.0
    noise_mv: float = 0.0  # white noise standard deviation
    # ---- annotations
    cal_pulse: str = "start"  # "start" | "end" | "none"
    label_mode: str = "above"  # "above" | "below" | "left" | "none"
    label_font: str = "cv_regular"
    label_height_mm: float = 3.0  # capital letter height
    label_offset_mm: float = 7.0  # distance between the baseline and the label
    separators: str = "none"  # "none" | "tick" | "line" between columns
    separator_height_mm: float = 6.0
    ink_color: RGB = (0, 0, 0)  # labels, text, separators
    # ---- text (independent of the ECG content by construction)
    header: tuple[tuple[float, tuple[str, ...]], ...] = ()  # blocks: (x as a fraction of the plot width, lines)
    footer: tuple[str, str] = ("", "")  # left and right footer strings
    text_font: str = "cv_regular"
    text_height_mm: float = 2.6
    # ---- photo style augmentation (applied by render_training_image, not by render_page)
    photo: bool = False
    photo_strength: float = 0.0
    cover: bool = False  # a finger, sticky note, or window box hides a small patch (training only)


# ---------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------
_CV_FACES = {
    "cv_regular": cv2.FONT_HERSHEY_SIMPLEX,
    "cv_bold": cv2.FONT_HERSHEY_DUPLEX,
    "cv_serif": cv2.FONT_HERSHEY_COMPLEX,
    "cv_serif_bold": cv2.FONT_HERSHEY_TRIPLEX,
    "cv_light": cv2.FONT_HERSHEY_SCRIPT_SIMPLEX if int(cv2.__version__.split(".")[0]) >= 5 else cv2.FONT_HERSHEY_SIMPLEX,
}
# TrueType families: used when one of the files exists on this machine, else the cv2 fallback.
_TTF_FAMILIES: dict[str, tuple[tuple[str, ...], str]] = {
    "sans": (("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "LiberationSans-Regular.ttf", "FreeSans.ttf"), "cv_regular"),
    "sans_alt": (("LiberationSans-Regular.ttf", "Arial.ttf", "arial.ttf", "Carlito-Regular.ttf", "FreeSans.ttf"), "cv_regular"),
    "sans_bold": (("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf", "FreeSansBold.ttf"), "cv_bold"),
    "mono": (("DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "cour.ttf", "FreeMono.ttf"), "cv_light"),
    "serif": (("LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "times.ttf", "FreeSerif.ttf"), "cv_serif"),
}
FONTS: tuple[str, ...] = tuple(_CV_FACES) + tuple(_TTF_FAMILIES)
_FONT_DIRS = ("/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts", "~/.local/share/fonts", "/System/Library/Fonts", "/Library/Fonts", "C:/Windows/Fonts")
_TTF_CAP_PER_EM = 0.72  # capital height over em size for the sans families above


@lru_cache(maxsize=None)
def _font_files() -> dict[str, str]:
    """Map font file name to its path for every TrueType file found in the usual system folders."""
    wanted = {name for files, _ in _TTF_FAMILIES.values() for name in files}
    found: dict[str, str] = {}
    for d in _FONT_DIRS:
        root = Path(os.path.expanduser(d))
        if not root.is_dir():
            continue
        for dirpath, _, names in os.walk(root):
            for name in names:
                if name in wanted and name not in found:
                    found[name] = os.path.join(dirpath, name)
    return found


@lru_cache(maxsize=None)
def _resolve_font(name: str) -> tuple[str, object]:
    """Return ("ttf", path) or ("cv", face id) for a font name from FONTS."""
    if name in _TTF_FAMILIES:
        files, fallback = _TTF_FAMILIES[name]
        index = _font_files()
        for f in files:
            if f in index:
                return "ttf", index[f]
        name = fallback
    return "cv", _CV_FACES.get(name, cv2.FONT_HERSHEY_SIMPLEX)


@lru_cache(maxsize=None)
def _cv_cap_per_scale(face: int) -> float:
    """Capital letter height in px that cv2.putText draws at fontScale 1 (measured, version independent)."""
    probe = np.zeros((200, 200), np.uint8)
    cv2.putText(probe, "H", (20, 160), face, 4.0, 255, 1, cv2.LINE_AA)
    rows = np.flatnonzero(probe.max(axis=1) > 96)
    return (rows[-1] - rows[0] + 1) / 4.0 if rows.size else 21.0


def _em_size(cap_px: float) -> int:
    """TrueType em size in px for a capital height, quantized so glyph atlases are reused."""
    em = max(int(round(cap_px / _TTF_CAP_PER_EM)), 6)
    return em if em <= 14 else em // 2 * 2


@lru_cache(maxsize=256)
def _glyph_atlas(path: str, em_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rasterize printable ASCII once per font size (FreeType calls cost about 0.1 ms per string).

    Returns (coverage uint8 [line_h, total_w], cell start x [95], cell end x [95], ascent px).
    The cell of chr(32 + i) is atlas[:, start[i]:end[i]] and is exactly one advance wide, so a
    line of text is the concatenation of its cells (no kerning).
    """
    font = ImageFont.truetype(path, em_px)
    ascent, descent = font.getmetrics()
    advance = np.array([max(int(round(font.getlength(chr(c)))), 1) for c in range(32, 127)])
    gap = em_px  # keeps overhanging glyph parts out of the neighbouring cell
    start = np.cumsum(advance + gap) - advance
    im = Image.new("L", (int(start[-1] + advance[-1] + gap), ascent + descent + 1), 0)
    draw = ImageDraw.Draw(im)
    for i, x in enumerate(start):
        draw.text((int(x), 0), chr(32 + i), font=font, fill=255)
    return np.asarray(im).copy(), start, start + advance, ascent


def _ttf_line(path: str, em_px: int, text: str) -> tuple[np.ndarray, int]:
    """One line of text as (coverage uint8 [line_h, w], ascent px)."""
    atlas, start, end, ascent = _glyph_atlas(path, em_px)
    codes = np.frombuffer(text.encode("ascii", "replace"), np.uint8).astype(np.int64) - 32
    codes[(codes < 0) | (codes > 94)] = ord("?") - 32
    return np.concatenate([atlas[:, start[c] : end[c]] for c in codes], axis=1), ascent


@lru_cache(maxsize=4096)
def _ttf_label(path: str, em_px: int, text: str) -> tuple[np.ndarray, int]:
    return _ttf_line(path, em_px, text)


def _ttf_block(path: str, em_px: int, lines: tuple[str, ...], pitch_px: int, align: str) -> tuple[np.ndarray, int]:
    """Several lines as one coverage mask (uint8 [h, w]) plus the ascent of the first line."""
    rows = [_ttf_line(path, em_px, s) if s else None for s in lines]
    ascent = next(r[1] for r in rows if r is not None)
    line_h = next(r[0].shape[0] for r in rows if r is not None)
    width = max(r[0].shape[1] for r in rows if r is not None)
    block = np.zeros((pitch_px * (len(lines) - 1) + line_h, width), np.uint8)
    for k, r in enumerate(rows):
        if r is not None:
            x = width - r[0].shape[1] if align == "right" else 0
            view = block[k * pitch_px : k * pitch_px + line_h, x : x + r[0].shape[1]]
            np.maximum(view, r[0], out=view)
    return block, ascent


def _blend_mask(img: np.ndarray, mask: np.ndarray, x: int, y: int, color: RGB) -> None:
    """Alpha blend color into img with the coverage mask placed with its top-left corner at (x, y)."""
    h, w = img.shape[:2]
    mh, mw = mask.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + mw, w), min(y + mh, h)
    if x1 <= x0 or y1 <= y0:
        return
    alpha = cv2.cvtColor(np.ascontiguousarray(mask[y0 - y : y1 - y, x0 - x : x1 - x]), cv2.COLOR_GRAY2RGB)
    roi = img[y0:y1, x0:x1]
    ink = cv2.multiply(alpha, (*color, 0), scale=1.0 / 255.0)
    cv2.multiply(roi, cv2.bitwise_not(alpha), dst=roi, scale=1.0 / 255.0)
    cv2.add(roi, ink, dst=roi)


def _draw_lines(
    img: np.ndarray,
    lines: tuple[str, ...],
    x: float,
    y: float,
    pitch_px: float,
    font: str,
    cap_px: float,
    color: RGB,
    align: str = "left",
    max_width: float | None = None,
) -> float:
    """Draw text lines; (x, y) is the left (or right, for align="right") end of the first baseline.

    cap_px is the capital letter height in px. If the widest line exceeds max_width the whole
    block is scaled down so blocks never run into each other. Returns the drawn width in px.
    """
    if not lines or not any(lines):
        return 0.0
    kind, ref = _resolve_font(font)
    cap_px = max(cap_px, 4.0)
    if kind == "ttf":
        em = _em_size(cap_px)
        if len(lines) == 1 and len(lines[0]) <= 5:
            mask, ascent = _ttf_label(ref, em, lines[0])
        else:
            em0 = em
            mask, ascent = _ttf_block(ref, em, lines, int(round(pitch_px)), align)
            while max_width is not None and mask.shape[1] > max_width and em > 6:
                # Advances are whole pixels, so width is not linear in size: step down until it fits.
                em = max(min(em - 1, int(em * max_width / mask.shape[1])), 6)
                em = em if em <= 14 else em // 2 * 2
                mask, ascent = _ttf_block(ref, em, lines, int(round(pitch_px * em / em0)), align)
            if max_width is not None and mask.shape[1] > max_width:  # still too long at the smallest size: cut
                mask = mask[:, -int(max_width) :] if align == "right" else mask[:, : int(max_width)]
        left = x - mask.shape[1] if align == "right" else x
        _blend_mask(img, mask, int(round(left)), int(round(y)) - ascent, color)
        return float(mask.shape[1])
    scale = cap_px / _cv_cap_per_scale(ref)
    widths = [0.0] * len(lines)
    if max_width is not None or align == "right":
        for _ in range(5):  # the font snaps to whole pixel sizes, so width is not linear in scale
            widths = [float(cv2.getTextSize(s, ref, scale, 1)[0][0]) for s in lines]
            if max_width is None or max(widths) <= max_width:
                break
            shrink = 0.96 * max_width / max(widths)
            scale, pitch_px = scale * shrink, pitch_px * shrink
    for k, s in enumerate(lines):
        if s:
            left = x - widths[k] if align == "right" else x
            cv2.putText(img, s, (int(round(left)), int(round(y + k * pitch_px))), ref, scale, color, 1, cv2.LINE_AA)
    return max(widths)


# ---------------------------------------------------------------------------------------------
# Random text bank. Nothing here may depend on the ECG signal.
# ---------------------------------------------------------------------------------------------
_STATEMENTS: tuple[str, ...] = (
    "Normal sinus rhythm",
    "Normal ECG",
    "Sinus rhythm",
    "Sinus bradycardia",
    "Sinus tachycardia",
    "Sinus arrhythmia",
    "Sinus rhythm with 1st degree AV block",
    "Atrial fibrillation",
    "Atrial fibrillation with rapid ventricular response",
    "Atrial flutter with variable AV block",
    "Ectopic atrial rhythm",
    "Junctional rhythm",
    "Premature ventricular complexes",
    "Premature atrial complexes",
    "Ventricular-paced rhythm",
    "Electronic atrial pacemaker",
    "Left axis deviation",
    "Right axis deviation",
    "Leftward axis",
    "Left ventricular hypertrophy",
    "Left ventricular hypertrophy with repolarization abnormality",
    "Voltage criteria for left ventricular hypertrophy",
    "Right ventricular hypertrophy",
    "Possible left atrial enlargement",
    "Right atrial enlargement",
    "Right bundle branch block",
    "Incomplete right bundle branch block",
    "Left bundle branch block",
    "Left anterior fascicular block",
    "Nonspecific intraventricular conduction delay",
    "Nonspecific ST and T wave abnormality",
    "Nonspecific T wave abnormality",
    "T wave abnormality, consider lateral ischemia",
    "T wave abnormality, consider inferior ischemia",
    "T wave abnormality, consider anterior ischemia",
    "ST depression, consider subendocardial injury",
    "ST elevation, consider anterior injury or acute infarct",
    "ST elevation, consider inferior injury or acute infarct",
    "ST elevation, consider lateral injury or acute infarct",
    "ST elevation, consider early repolarization",
    "*** ACUTE MI / STEMI ***",
    "** ** ACUTE MI ** **",
    "Anterior infarct, age undetermined",
    "Inferior infarct, age undetermined",
    "Septal infarct, age undetermined",
    "Lateral infarct, age undetermined",
    "Anteroseptal infarct, possibly acute",
    "Cannot rule out anterior infarct, age undetermined",
    "Cannot rule out inferior infarct, age undetermined",
    "Prolonged QT",
    "Borderline prolonged QT interval",
    "Low voltage QRS",
    "Poor R wave progression",
    "Early repolarization",
    "Wolff-Parkinson-White pattern",
    "Short PR interval",
    "Minimal voltage criteria for LVH, may be normal variant",
    "Pulmonary disease pattern",
    "Abnormal ECG",
    "Borderline ECG",
    "Otherwise normal ECG",
    "No significant change was found",
    "No previous ECGs available",
    "When compared with previous ECG, no significant change",
    "Poor data quality, interpretation may be adversely affected",
    "Baseline wander in lead(s) V2",
    "Unconfirmed report",
    "Unconfirmed diagnosis",
    "Confirmed by physician",
    "Physician review required",
)
_DEVICES = ("MAC 5500", "MAC55 009C", "MAC 2000", "ELI 250c", "ELI 280", "PageWriter TC70", "PageWriter TC30", "CP 150", "CP 200", "ECG-1250", "ECG-2550", "CARDIOVIT AT-102", "BeneHeart R12", "EDAN SE-1200", "MUSE", "CardioSoft V6.7", "Cardiofax M", "AT-10 plus")
_SITES = ("ED", "ER", "CCU", "ICU", "CARDIOLOGY", "Ward 4B", "Room 12", "Clinic 3", "OPD", "Cath Lab", "Pre-op", "Medicine", "Triage", "Ambulance 7", "Telemetry")
_NAMES = ("DOE, JOHN", "DOE, JANE", "TEST, PATIENT", "SAMPLE, A", "ANON, 0421", "PATIENT, DEMO", "XXXX, XXXX", "MUSTER, MAX", "ROSSI, M.", "N.N.")
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_TITLES = ("12-Lead ECG", "Resting ECG", "ECG Report", "12 Lead; Standard Placement", "Electrocardiogram", "Routine ECG", "ECG - 12 lead resting", "12SL ECG")


def _fake_date(r: Rand) -> str:
    day, month, year = r.i(1, 28), r.i(1, 12), r.i(1996, 2026)
    hh, mm, ss = r.i(0, 23), r.i(0, 59), r.i(0, 59)
    style = r.i(0, 4)
    if style == 0:
        return f"{day:02d}-{_MONTHS[month - 1]}-{year} {hh:02d}:{mm:02d}:{ss:02d}"
    if style == 1:
        return f"{year}-{month:02d}-{day:02d} {hh:02d}:{mm:02d}"
    if style == 2:
        return f"{month:02d}/{day:02d}/{year} {hh:02d}:{mm:02d}:{ss:02d}"
    if style == 3:
        return f"{day:02d}.{month:02d}.{year} {hh:02d}:{mm:02d}"
    return f"{day} {_MONTHS[month - 1].title()} {year}, {hh:02d}:{mm:02d}"


def _fake_demographics(r: Rand) -> list[str]:
    lines = [r.pick(("ID: ", "Patient ID: ", "MRN: ", "ID ", "Pat. ID: ", "No. ")) + str(r.i(10000, 999999999))]
    if r.p(0.4):
        lines.append(r.pick(("Name: ", "", "Patient: ")) + (r.pick(_NAMES) if r.p(0.7) else ""))
    lines.append(_fake_date(r))
    age, sex = r.i(18, 97), r.pick(("M", "F", "Male", "Female"))
    lines.append(r.pick((f"{age} yr  {sex}", f"Age: {age}  Sex: {sex}", f"{sex}, {age} years", f"DOB {r.i(1, 28):02d}.{r.i(1, 12):02d}.{r.i(1925, 2005)} ({age} yr)")))
    for extra in (
        f"{r.pick(('Loc: ', 'Room: ', 'Dept: ', 'Location: '))}{r.pick(_SITES)}",
        f"Tech: {chr(65 + r.i(0, 25))}{chr(65 + r.i(0, 25))}",
        f"Order: {r.i(100000, 99999999)}",
        f"{r.i(145, 198)} cm  {r.i(42, 140)} kg",
        f"BP: {r.i(85, 210)}/{r.i(45, 120)} mmHg",
        "Medication:",
        f"Referred by: Dr. {chr(65 + r.i(0, 25))}.",
    ):
        if r.p(0.22):
            lines.append(extra)
    return lines


def _fake_measurements(r: Rand) -> list[str]:
    hr, pr, qrs, qt, qtc = r.i(36, 168), r.i(96, 280), r.i(66, 178), r.i(280, 540), r.i(350, 560)
    axes = (r.i(-30, 110), r.i(-90, 180), r.i(-60, 200))
    pr_txt = str(pr) if r.p(0.9) else "*"
    style = r.i(0, 3)
    if style == 0:
        lines = [f"Vent. rate {hr} BPM", f"PR interval {pr_txt} ms", f"QRS duration {qrs} ms", f"QT/QTc {qt}/{qtc} ms", f"P-R-T axes {axes[0]} {axes[1]} {axes[2]}"]
    elif style == 1:
        lines = [f"HR {hr} bpm", f"PR {pr_txt} ms", f"QRSD {qrs} ms", f"QT {qt} ms", f"QTc {qtc} ms", f"Axis P {axes[0]}  QRS {axes[1]}  T {axes[2]}"]
    elif style == 2:
        lines = [f"Rate {hr}", f"PR {pr_txt}", f"QRSd {qrs}", f"QT/QTcB {qt}/{qtc}", f"P/QRS/T {axes[0]}/{axes[1]}/{axes[2]}", f"RR {int(60000 / hr)} ms"]
    else:
        lines = [f"Heart rate: {hr} /min", f"PQ interval: {pr_txt} ms", f"QRS: {qrs} ms", f"QT / QTc: {qt} / {qtc} ms", f"QRS axis: {axes[1]} deg"]
    if r.p(0.25):
        lines = lines[: r.i(2, len(lines))]
    return lines


def _fake_statements(r: Rand) -> list[str]:
    n = r.i(1, 6)
    lines = [r.pick(_STATEMENTS) for _ in range(n)]
    if r.p(0.25):
        lines.append(r.pick(("Unconfirmed", "UNCONFIRMED REPORT", "Reviewed by: ____________", f"Confirmed by {r.pick(('MD', 'DR.', 'Cardiologist'))} {r.i(100, 9999)}", "Referred by:            Confirmed by:")))
    return lines


def _scale_text(r: Rand, speed: float, gain: float, lowpass: float) -> str:
    """Speed, gain, and filter note as printed by machines. Truthful about speed and gain."""
    lp = f"{lowpass:g}" if lowpass > 0 else r.pick(("150", "100", "150", "300"))
    hp = r.pick(("0.05", "0.5", "0.15", "0.01", "0.67"))
    style = r.i(0, 5)
    if style == 0:
        return f"{speed:g} mm/s   {gain:g} mm/mV   {lp} Hz"
    if style == 1:
        return f"{speed:g}mm/s {gain:g}mm/mV {lp}Hz {r.i(1, 9)}.{r.i(0, 9)}.{r.i(0, 9)} 12SL {r.i(200, 260)} CID: {r.i(1, 99)}"
    if style == 2:
        # One gain for all leads: a "Limb / Chest" pair would suggest split gain, which is never drawn.
        return f"Speed: {speed:g} mm/sec  Gain: {gain:g} mm/mV  F {r.pick((50, 60))}~ {hp}-{lp} Hz"
    if style == 3:
        return f"{speed:g} mm/s, {gain:g} mm/mV, {hp}-{lp} Hz"
    if style == 4:
        return f"{gain:g} mm/mV  {speed:g} mm/s  Filter: {hp} Hz - {lp} Hz  AC {r.pick((50, 60))} Hz"
    return f"{speed:g} mm/sec {gain:g} mm/mV"


def _sample_text(p: RenderParams, r: Rand, header_prob: float, footer_prob: float) -> None:
    """Fill p.header and p.footer from the random generator only (never from ECG content)."""
    blocks: list[tuple[float, tuple[str, ...]]] = []
    if r.p(header_prob):
        style = r.pick(("full", "two", "line", "title"), (0.42, 0.22, 0.24, 0.12))
        if style == "full":
            x_mid, x_right = r.u(0.24, 0.32), r.u(0.50, 0.58)
            blocks = [(0.0, tuple(_fake_demographics(r))), (x_mid, tuple(_fake_measurements(r))), (x_right, tuple(_fake_statements(r)))]
        elif style == "two":
            second = _fake_statements(r) if r.p(0.5) else _fake_measurements(r)
            blocks = [(0.0, tuple(_fake_demographics(r))), (r.u(0.36, 0.55), tuple(second))]
        elif style == "line":
            parts = [f"ID {r.i(1000, 99999999)}", _fake_date(r)]
            if r.p(0.5):
                parts.append(r.pick(_DEVICES))
            if r.p(0.4):
                parts.append(f"HR {r.i(36, 168)} bpm")
            blocks = [(0.0, ("    ".join(parts),))]
        else:
            lines = [r.pick(_TITLES)]
            if r.p(0.6):
                lines.append(_fake_date(r))
            blocks = [(r.pick((0.0, 0.3, 0.4)), tuple(lines))]
    p.header = tuple(blocks)
    left = right = ""
    if r.p(footer_prob):
        if r.p(0.85):
            left = _scale_text(r, p.speed_mm_per_s, p.gain_mm_per_mv, p.lowpass_hz)
        if r.p(0.6):
            right = r.pick((r.pick(_DEVICES), f"Page 1 of {r.i(1, 3)}", f"{r.pick(_DEVICES)}  SN {r.i(10000, 999999)}", f"EID:{r.i(10, 9999)} EDT: {_fake_date(r)}", f"Printed {_fake_date(r)}"))
    p.footer = (left, right)


# ---------------------------------------------------------------------------------------------
# Parameter sampling
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Mix:
    """Shares of page types in one profile."""

    wide: bool  # True: the full style range of training (tiny margins, faint grids, jagged traces, noise)
    layouts: tuple[float, ...]  # weights of 3x4_1r, 3x4, 3x4_3r, 6x2, 12x1, cabrera, rare
    speed: tuple[float, float]  # weights of 25 and 50 mm/s
    gain: tuple[float, float, float]  # weights of 10, 5 and 20 mm/mV (pages with 12 rows: 10 and 5 only)
    dark: float  # share of dark, monitor style pages
    crop: float  # share of pages with a screenshot style crop of the border
    header: float  # share of pages with header text
    photo: float  # share of pages with photo effects
    photo_strength: tuple[float, float]  # range of their strength
    cut: float = 0.0  # share of pages with a cut into the trace area
    cover: float = 0.0  # share of pages with a covered patch


_MIXES: dict[str, _Mix] = {
    "train": _Mix(True, (0.45, 0.12, 0.10, 0.12, 0.08, 0.05, 0.08), (0.88, 0.12), (0.80, 0.12, 0.08), dark=0.03, crop=0.20, header=0.65, photo=0.6, photo_strength=(0.35, 1.15), cut=0.025, cover=0.015),
    "eval_photo": _Mix(False, (0.58, 0.12, 0.10, 0.12, 0.08, 0.0, 0.0), (0.95, 0.05), (0.90, 0.06, 0.04), dark=0.0, crop=0.0, header=0.7, photo=1.0, photo_strength=(0.7, 0.7)),
    "eval_varied": _Mix(True, (0.16, 0.06, 0.08, 0.10, 0.10, 0.25, 0.25), (0.75, 0.25), (0.50, 0.25, 0.25), dark=0.15, crop=0.35, header=0.65, photo=0.5, photo_strength=(0.35, 1.15)),
}

# Blank paper between the first baseline and the plot top, and between the last baseline and the
# plot bottom, in mm: (range, weight). One distribution for every gain and every profile. The
# small values give pages that end close to the traces, like a tightly cropped screenshot.
_BAND_TOP_MM = (((6.0, 12.0), 0.04), ((12.0, 24.0), 0.26), ((24.0, 45.0), 0.70))
_BAND_BOTTOM_MM = (((5.0, 10.0), 0.04), ((10.0, 20.0), 0.36), ((20.0, 32.0), 0.60))


def _pick_range(r: Rand, ranges: tuple[tuple[tuple[float, float], float], ...]) -> float:
    lo, hi = r.pick(tuple(rng for rng, _ in ranges), tuple(wgt for _, wgt in ranges))
    return r.u(lo, hi)


def _sample_layout(p: RenderParams, r: Rand, mix: _Mix) -> None:
    """Lead arrangement, row spacing, bands, margins, crop, resolution, then speed and gain.

    Speed and gain are drawn last and nothing here depends on them, so the layout numbers say
    nothing about the gain (see the module docstring).
    """
    kind = r.pick(("3x4_1r", "3x4", "3x4_3r", "6x2", "12x1", "cabrera", "rare"), mix.layouts)
    order, n_cols, rhythm = LEADS, 4, ()
    if kind == "3x4_1r":
        rhythm = ("II",)
    elif kind == "3x4_3r":
        rhythm = r.pick((("II", "V1", "V5"), ("V1", "II", "V5"), ("II", "aVF", "V2"), ("I", "II", "V2")), (0.55, 0.2, 0.15, 0.1))
    elif kind == "6x2":
        n_cols = 2
    elif kind == "12x1":
        n_cols = 1
    elif kind == "cabrera":
        order = CABRERA
        shape = r.pick(("6x2", "12x1", "3x4_1r"), (0.6, 0.2, 0.2))
        n_cols = {"6x2": 2, "12x1": 1, "3x4_1r": 4}[shape]
        rhythm = ("II",) if shape == "3x4_1r" else ()
        kind = f"cabrera_{shape}"
    elif kind == "rare":
        sub = r.pick(("rhythm_alt", "shuffled", "6x2_1r", "3x4_2r"), (0.4, 0.25, 0.2, 0.15))
        if sub == "rhythm_alt":
            rhythm = (r.pick(("V1", "V5", "I", "III", "aVF", "V2", "V6")),)
        elif sub == "shuffled":
            order = tuple(LEADS[int(k)] for k in r.rng.permutation(N_LEADS))
            rhythm = ("II",) if r.p(0.5) else ()
        elif sub == "6x2_1r":
            n_cols, rhythm = 2, ("II",)
        else:
            rhythm = ("II", "V1")
        kind = f"rare_{sub}"
    p.layout = kind
    p.lead_grid = lead_grid(order, n_cols)
    p.rhythm_leads = tuple(rhythm)
    p.sequential = True if n_cols == 1 else r.p(0.82)

    n_rows = len(p.lead_grid)
    lo, hi = {3: (24.0, 40.0), 6: (17.0, 30.0), 12: (13.5, 22.0)}[n_rows]
    row = r.u(lo, hi)
    p.row_height_mm = row
    p.rhythm_height_mm = row * r.u(0.8, 1.1) if n_rows == 3 else max(row, r.u(14.0, 24.0))
    last = p.rhythm_height_mm if rhythm else row
    p.plot_pad_mm = (_pick_range(r, _BAND_TOP_MM) - row / 2.0, _pick_range(r, _BAND_BOTTOM_MM) - last / 2.0)
    p.px_per_mm = math.exp(r.u(math.log(2.5), math.log(6.0))) if mix.wide else r.u(3.0, 5.5)
    if mix.wide and r.p(0.2):
        p.margin_mm = (r.u(0.5, 3.0), r.u(0.5, 3.0), r.u(0.5, 3.0), r.u(0.5, 3.0))
    else:
        p.margin_mm = (r.u(2.0, 13.0), r.u(2.0, 13.0), r.u(2.0, 13.0), r.u(2.0, 13.0))
    if r.p(mix.crop):
        p.crop = tuple(r.u(0.0, 0.97) if r.p(0.55) else 0.0 for _ in range(4))

    p.speed_mm_per_s = r.pick((25.0, 50.0), mix.speed)
    # The same gain shares on every layout, with one exception: twelve rows are only 13.5 to 22 mm
    # apart, so at 20 mm/mV no lead could be followed, and machines do not print that. Such a page
    # draws its gain again from 10 and 5 mm/mV. "Twelve rows, so not double gain" holds for real
    # pages too and says nothing about the ECG.
    p.gain_mm_per_mv = r.pick((10.0, 5.0, 20.0), mix.gain)
    if n_rows == 12 and p.gain_mm_per_mv == 20.0:
        p.gain_mm_per_mv = r.pick((10.0, 5.0), mix.gain[:2])
    if p.speed_mm_per_s == 25.0:
        p.t_offset_s = r.u(0.0, 0.5) if (mix.wide and r.p(0.25)) else 0.0
    else:
        p.t_offset_s = r.u(0.0, 5.0) if r.p(0.6) else 0.0


def _sample_paper(p: RenderParams, r: Rand, mix: _Mix) -> None:
    """Background, grid, trace, and ink colors, including the rare dark (monitor style) mode."""
    train = mix.wide
    dark = r.p(mix.dark)
    if dark:
        base = r.i(0, 26)
        p.background = (base, min(base + r.i(0, 8), 40), min(base + r.i(0, 12), 44))
        p.grid_style = r.pick(("none", "major_only", "solid"), (0.45, 0.25, 0.30))
        g = r.i(45, 95)
        p.grid_color = r.pick(((g, g, g), (int(g * 0.35), g, int(g * 0.45)), (int(g * 0.4), int(g * 0.8), g)))
        p.grid_minor_alpha, p.grid_major_alpha = r.u(0.3, 0.6), r.u(0.75, 1.0)
        p.trace_color = r.pick(((60, 255, 70), (235, 235, 235), (255, 232, 60), (80, 225, 255), (120, 255, 140)), (0.4, 0.25, 0.2, 0.1, 0.05))
        p.ink_color = p.trace_color if r.p(0.5) else (200, 200, 200)
    else:
        kind = r.pick(("white", "offwhite", "cream", "gray", "pink"), (0.50, 0.18, 0.10, 0.10, 0.12) if train else (0.65, 0.15, 0.08, 0.04, 0.08))
        if kind == "white":
            p.background = (255, 255, 255)
        elif kind == "offwhite":
            v = r.i(240, 252)
            p.background = (v, v - r.i(0, 4), v - r.i(0, 8))
        elif kind == "cream":
            p.background = (255, r.i(246, 252), r.i(218, 238))
        elif kind == "gray":
            v = r.i(222, 244)
            p.background = (v, v, v)
        else:
            p.background = (255, r.i(232, 246), r.i(232, 246))
        style_w = (0.70, 0.12, 0.12, 0.06) if train else (0.80, 0.10, 0.07, 0.03)
        p.grid_style = r.pick(("solid", "dotted", "major_only", "none"), style_w)
        hue = r.pick(("red", "pink", "orange", "blue", "green", "gray", "brown"), (0.34, 0.30, 0.10, 0.06, 0.08, 0.09, 0.03) if train else (0.45, 0.35, 0.08, 0.02, 0.04, 0.05, 0.01))
        if hue == "red":
            p.grid_color = r.rgb((215, 255), (40, 110), (50, 120))
        elif hue == "pink":
            p.grid_color = r.rgb((240, 255), (120, 170), (140, 190))
        elif hue == "orange":
            p.grid_color = r.rgb((235, 255), (120, 170), (30, 90))
        elif hue == "blue":
            p.grid_color = r.rgb((70, 130), (120, 180), (210, 255))
        elif hue == "green":
            p.grid_color = r.rgb((60, 130), (165, 215), (90, 150))
        elif hue == "gray":
            v = r.i(120, 180)
            p.grid_color = (v, v, v)
        else:
            p.grid_color = r.rgb((165, 200), (110, 140), (80, 110))
        if train and r.p(0.08):  # faint grid, as on faded thermal paper or weak scans
            p.grid_minor_alpha, p.grid_major_alpha = r.u(0.08, 0.2), r.u(0.25, 0.45)
        else:
            p.grid_major_alpha = r.u(0.6, 1.0)
            p.grid_minor_alpha = min(r.u(0.22, 0.7), p.grid_major_alpha - 0.15)
        tone = r.pick(("black", "blue", "gray", "other"), (0.62, 0.14, 0.14, 0.10) if train else (0.8, 0.08, 0.1, 0.02))
        if tone == "black":
            v = r.i(0, 25)
            p.trace_color = (v, v, v)
        elif tone == "blue":
            p.trace_color = r.rgb((0, 30), (10, 50), (90, 160))
        elif tone == "gray":
            v = r.i(40, 85)
            p.trace_color = (v, v, v)
        else:
            p.trace_color = r.pick(((75, 20, 20), (20, 62, 30), (48, 26, 70), (60, 40, 20)))
        if r.p(0.6):
            p.ink_color = p.trace_color
        else:
            v = r.i(0, 70)
            p.ink_color = (v, v, v)
    scale = math.sqrt(p.px_per_mm / 4.0)
    p.grid_antialiased = r.p(0.8)
    p.grid_minor_width_px = r.u(0.55, 1.3) * scale
    p.grid_major_width_px = max(r.u(0.8, 2.2) * scale, p.grid_minor_width_px)
    p.grid_full_page = r.p(0.55)
    p.frame = (not p.grid_full_page) and r.p(0.35)


def _sample_trace_and_signal(p: RenderParams, r: Rand, mix: _Mix) -> None:
    train = mix.wide
    width_mm = r.u(0.13, 0.42) if train else r.u(0.18, 0.34)
    p.trace_width_px = min(max(width_mm * p.px_per_mm, 0.75), 3.2)
    p.trace_antialiased = (not train) or r.p(0.92)
    # The tracing is the heaviest ink on a real printout: keep grid lines from overpowering it.
    p.grid_major_width_px = min(p.grid_major_width_px, max(1.6 * p.trace_width_px, 1.0))
    p.grid_minor_width_px = min(p.grid_minor_width_px, p.grid_major_width_px)
    p.clip_rows = train and r.p(0.05)
    p.highpass_hz = r.pick((0.0, 0.05, 0.15, 0.5), (0.35, 0.30, 0.15, 0.20))
    p.lowpass_hz = r.pick((0.0, 150.0, 100.0, 40.0), (0.30, 0.30, 0.15, 0.25))
    if train and r.p(0.15):
        p.mains_hz = r.pick((50.0, 60.0))
        p.mains_mv = r.u(0.005, 0.03)
    if train and r.p(0.2):
        p.noise_mv = r.u(0.003, 0.012)


def _nonstandard_scale(p: RenderParams) -> bool:
    """True when the page needs a calibration pulse to be read: gain not 10 mm/mV or speed not 25 mm/s."""
    return p.gain_mm_per_mv != 10.0 or p.speed_mm_per_s != 25.0


def _sample_annotations(p: RenderParams, r: Rand, mix: _Mix) -> None:
    train = mix.wide
    p.cal_pulse = r.pick(("start", "end", "none"), (0.62, 0.13, 0.25))
    p.label_mode = r.pick(("above", "below", "left", "none"), (0.70, 0.08, 0.14, 0.08) if train else (0.80, 0.06, 0.12, 0.02))
    forced = r.pick(("start", "end"), (0.8, 0.2))
    if _nonstandard_scale(p) and p.cal_pulse == "none":
        # Without a pulse nobody can tell the voltage or time scale of such a page (real machines
        # always print one), so the labels that depend on amplitude or duration could not be read.
        p.cal_pulse = forced
    if p.label_mode == "left" and p.cal_pulse == "start":
        p.cal_pulse = "end" if _nonstandard_scale(p) else r.pick(("end", "none"))
    if p.label_mode == "none" and p.layout.startswith(("rare_shuffled", "cabrera")):
        p.label_mode = "above"  # an unlabeled non-standard order would be unreadable for anyone
    p.label_font = r.pick(FONTS)
    p.label_height_mm = r.u(2.2, 4.2)
    p.label_offset_mm = r.u(3.0, 9.0)
    p.separators = r.pick(("none", "tick", "line"), (0.45, 0.45, 0.10))
    p.separator_height_mm = r.u(3.0, 12.0)
    p.text_font = r.pick(FONTS)
    p.text_height_mm = r.u(1.9, 3.4)


def _protect_cal_pulse(p: RenderParams) -> None:
    """Keep CAL_KEEP_MM of paper beside the calibration pulse, whatever the margin and crop say.

    The pulse then sits at least 5 mm inside the page image, more than the 1.2 percent of the
    page that tight photo framing may cut. The rule looks only at where the pulse is, not at the
    gain, so it adds no cue to the gain.
    """
    side = {"start": 0, "end": 2}.get(p.cal_pulse)
    if side is None:
        return
    margin, crop = list(p.margin_mm), list(p.crop)
    margin[side] = max(margin[side], CAL_KEEP_MM)
    crop[side] = min(crop[side], 1.0 - CAL_KEEP_MM / margin[side])
    p.margin_mm, p.crop = tuple(margin), tuple(crop)


def _sample_trace_cut(p: RenderParams, r: Rand) -> None:
    """A cut into the trace area on one side: at most one column of a 3x4 page, or one row.

    Stands for a screenshot of only the visible part of a viewer window or a photo that misses
    one edge of the page. On a page that needs its calibration pulse the cut is moved to the
    side without the pulse (a top or bottom cut always leaves the pulses of the other rows).
    """
    side = r.pick((0, 1, 2, 3), (0.3, 0.2, 0.3, 0.2))  # left, top, right, bottom
    depth = r.u(0.15, 1.0)
    if _nonstandard_scale(p):
        if side == 0 and p.cal_pulse == "start":
            side = 2
        elif side == 2 and p.cal_pulse == "end":
            side = 0
    lay = _layout_mm(p)
    if side in (0, 2):
        full = COLUMN_MM
    elif side == 1:  # up to the middle between the first and the second row
        full = lay.baselines[0] - lay.plot_y0 + lay.row_heights[0] / 2.0
    else:
        full = lay.plot_y1 - lay.baselines[-1] + lay.row_heights[-1] / 2.0
    cut = [0.0, 0.0, 0.0, 0.0]
    cut[side] = depth * full
    p.trace_cut_mm = tuple(cut)


def sample_params(rng: np.random.Generator, profile: str = "train") -> RenderParams:
    """Sample every appearance choice for one page.

    Takes no signal by design: nothing about the page (in particular no text) can depend on the
    ECG content. "clean" always returns the same canonical page and does not touch rng.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}, expected one of {PROFILES}")
    p = RenderParams(profile=profile)
    if profile == "clean":
        return p
    mix = _MIXES[profile]
    r = Rand(rng)
    _sample_layout(p, r, mix)
    _sample_paper(p, r, mix)
    _sample_trace_and_signal(p, r, mix)
    _sample_annotations(p, r, mix)
    _sample_text(p, r, header_prob=mix.header, footer_prob=0.55)
    p.photo = r.p(mix.photo)
    p.photo_strength = r.u(*mix.photo_strength) if p.photo else 0.0
    _protect_cal_pulse(p)
    # Training only: a lead cut off at one side, or a patch covered by a finger or a note.
    hidden = r.pick(("none", "cut", "cover"), (1.0 - mix.cut - mix.cover, mix.cut, mix.cover))
    if hidden == "cut":
        _sample_trace_cut(p, r)
    p.cover = hidden == "cover"
    # Bound the pixel count of unusually large pages (12 rows at high resolution).
    lay = _layout_mm(p)
    area_px = lay.page_w * lay.page_h * p.px_per_mm**2
    if area_px > MAX_PAGE_PIXELS:
        p.px_per_mm *= math.sqrt(MAX_PAGE_PIXELS / area_px)
        p.trace_width_px = max(p.trace_width_px * math.sqrt(MAX_PAGE_PIXELS / area_px), 0.75)
    return p


# ---------------------------------------------------------------------------------------------
# Page layout (millimeters)
# ---------------------------------------------------------------------------------------------
@dataclass
class _Layout:
    """Page layout in millimeters, origin at the top-left page corner."""

    page_w: float
    page_h: float
    plot_x0: float
    plot_x1: float
    plot_y0: float
    plot_y1: float
    trace_x0: float
    cal_x0: float | None  # left end of the calibration pulse area, None if no pulse
    cal_w: float  # width of that area (0 if no pulse)
    gutter: float
    header_h: float
    text_pitch: float
    baselines: list[float]  # one per row (lead rows, then rhythm rows)
    row_heights: list[float]


def _layout_mm(p: RenderParams) -> _Layout:
    ml, mt, mr, mb = p.margin_mm
    n_lead_rows = len(p.lead_grid)
    cal_w = CAL_PULSE_S * p.speed_mm_per_s + CAL_PAD_MM if p.cal_pulse != "none" else 0.0
    gutter = (p.label_height_mm * 3.3 + 2.0) if p.label_mode == "left" else 0.0
    plot_x0 = ml
    trace_x0 = plot_x0 + gutter + (cal_w if p.cal_pulse == "start" else 0.0)
    trace_x1 = trace_x0 + TRACE_WIDTH_MM
    # The plot area is a whole number of 5 mm squares so a boxed grid closes on major lines.
    plot_w = math.ceil((trace_x1 + (cal_w if p.cal_pulse == "end" else 0.0) - plot_x0) / 5.0 - 1e-9) * 5.0
    text_pitch = p.text_height_mm * 1.6
    n_header = max((len(lines) for _, lines in p.header), default=0)
    header_h = n_header * text_pitch + p.text_height_mm if n_header else 0.0
    plot_y0 = mt + header_h
    heights = [p.row_height_mm] * n_lead_rows + [p.rhythm_height_mm] * len(p.rhythm_leads)
    baselines, y = [], plot_y0 + p.plot_pad_mm[0]
    for hgt in heights:
        baselines.append(y + hgt / 2.0)
        y += hgt
    plot_h = math.ceil((y + p.plot_pad_mm[1] - plot_y0) / 5.0 - 1e-9) * 5.0
    footer_h = p.text_height_mm * 2.2 if any(p.footer) else 0.0
    cal_x0 = None
    if p.cal_pulse == "start":
        cal_x0 = plot_x0 + gutter
    elif p.cal_pulse == "end":
        cal_x0 = trace_x1
    return _Layout(
        page_w=plot_x0 + plot_w + mr,
        page_h=plot_y0 + plot_h + footer_h + mb,
        plot_x0=plot_x0,
        plot_x1=plot_x0 + plot_w,
        plot_y0=plot_y0,
        plot_y1=plot_y0 + plot_h,
        trace_x0=trace_x0,
        cal_x0=cal_x0,
        cal_w=cal_w,
        gutter=gutter,
        header_h=header_h,
        text_pitch=text_pitch,
        baselines=baselines,
        row_heights=heights,
    )


def _lead_source(name: str, channels: tuple[str, ...] = LEADS) -> tuple[int, float]:
    """Lead name to (index into channels, sign). A leading minus sign means the inverted lead."""
    if name in channels:
        return channels.index(name), 1.0
    if name.startswith("-"):
        return channels.index(name[1:]), -1.0
    raise ValueError(f"unknown lead {name!r}, expected one of {channels}")


def _segments(p: RenderParams, lay: _Layout, channels: tuple[str, ...] = LEADS) -> list[dict]:
    """Drawn segments in pixel coordinates (before any crop). See render_page for the fields."""
    ppm = p.px_per_mm
    n_rows, n_cols = len(p.lead_grid), len(p.lead_grid[0])
    col_w = TRACE_WIDTH_MM / n_cols
    window = col_w / p.speed_mm_per_s
    segs: list[dict] = []

    def add(name: str, kind: str, row: int, col: int, x0_mm: float, t0: float, span: float) -> None:
        t0 = min(t0, float(DURATION_S))
        t1 = min(t0 + span, float(DURATION_S))
        idx, sign = _lead_source(name, channels)
        x0 = x0_mm * ppm
        segs.append(
            {
                "lead": name,
                "lead_index": idx,
                "sign": sign,
                "kind": kind,
                "row": row,
                "col": col,
                "x0": x0,
                "x1": x0 + (t1 - t0) * p.speed_mm_per_s * ppm,
                "baseline_y": lay.baselines[row] * ppm,
                "t0": t0,
                "t1": t1,
            }
        )

    for row in range(n_rows):
        for col in range(n_cols):
            t0 = p.t_offset_s + (col * window if p.sequential else 0.0)
            add(p.lead_grid[row][col], "lead", row, col, lay.trace_x0 + col * col_w, t0, window)
    for k, name in enumerate(p.rhythm_leads):
        add(name, "rhythm", n_rows + k, 0, lay.trace_x0, p.t_offset_s, TRACE_WIDTH_MM / p.speed_mm_per_s)
    return segs


# ---------------------------------------------------------------------------------------------
# Signal presentation
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _lowpass_ba(hz: float) -> tuple[np.ndarray, np.ndarray]:
    return sps.butter(4 if hz < 60 else 2, hz, "lowpass", fs=FS)


@lru_cache(maxsize=None)
def _mains_basis(hz: float) -> tuple[np.ndarray, np.ndarray]:
    """(sin, cos) of 2 pi hz t on the sample grid, float32 [N_SAMPLES] each."""
    t = 2.0 * math.pi * hz * np.arange(N_SAMPLES) / FS
    return np.sin(t).astype(np.float32), np.cos(t).astype(np.float32)


# Box length of the baseline filter in units of FS / highpass_hz. Subtracting a twice box-filtered
# copy gives the high-pass 1 - sinc(pi f n / FS)^2 (n = box length in samples), which passes
# 1 / sqrt(2) of the amplitude where sinc^2 = 1 - 1 / sqrt(2), that is at pi f n / FS = 1.7996.
HIGHPASS_BOX = 1.7996 / math.pi


def highpass_box_samples(highpass_hz: float) -> int:
    """Odd box length (samples) that puts the -3 dB point of the baseline filter at highpass_hz.

    The box cannot be longer than the recording, so 0.05 Hz on a 10 s recording ends up at
    about 0.08 Hz.
    """
    return min(int(round(HIGHPASS_BOX * FS / highpass_hz)) | 1, N_SAMPLES - 1)


def present_signal(sig_mv: np.ndarray, p: RenderParams, rng: np.random.Generator, n_channels: int = N_LEADS) -> np.ndarray:
    """Apply what an ECG machine does before printing: filters and (optionally) interference.

    sig_mv: float [12, N_SAMPLES] millivolts at FS. Returns float32 [12, N_SAMPLES] millivolts.
    The amount of randomness consumed depends only on p, never on the signal.
    n_channels: number of rows of sig_mv (12 for an ECG; other values only for non-ECG pages).
    """
    x = np.asarray(sig_mv, dtype=np.float32)
    if x.shape != (n_channels, N_SAMPLES):
        raise ValueError(f"expected signal shape {(n_channels, N_SAMPLES)}, got {x.shape}")
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if p.highpass_hz > 0:
        # Baseline filter: subtract a twice box-filtered copy of the signal. The high-pass that
        # results has its -3 dB point at highpass_hz (see HIGHPASS_BOX; measured in the tests).
        # The record is continued by reflection at both ends. That is not free of edge effects
        # (a slow drift is removed less well in the first and last half box length), but a record
        # that starts or ends on a QRS complex no longer shifts the baseline next to it.
        size = highpass_box_samples(p.highpass_hz)
        base = uniform_filter1d(uniform_filter1d(x, size, axis=1, mode="reflect"), size, axis=1, mode="reflect")
        x = x - base
    if 0 < p.lowpass_hz < 0.45 * FS:
        x = sps.filtfilt(*_lowpass_ba(float(p.lowpass_hz)), x, axis=1).astype(np.float32)
    if p.mains_mv > 0 and p.mains_hz > 0:
        phase = rng.random(n_channels) * (2.0 * math.pi)
        amp = (p.mains_mv * (0.3 + 0.7 * rng.random(n_channels))).astype(np.float32)
        sin_t, cos_t = _mains_basis(float(p.mains_hz))  # sin(wt + phase) = sin(wt) cos(phase) + cos(wt) sin(phase)
        x = x + (amp * np.cos(phase).astype(np.float32))[:, None] * sin_t + (amp * np.sin(phase).astype(np.float32))[:, None] * cos_t
    if p.noise_mv > 0:
        x = x + rng.standard_normal(x.shape, dtype=np.float32) * np.float32(p.noise_mv)
    return x


# ---------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------
def _line_profile(n: int, origin: float, spacing: float, width: float, antialiased: bool) -> np.ndarray:
    """Coverage in [0, 1] of pixels 0..n-1 by parallel lines at origin + k * spacing (px), float32 [n]."""
    i = np.arange(n, dtype=np.float32)
    d = np.abs(((i - origin + spacing / 2.0) % spacing) - spacing / 2.0)  # distance to the nearest line
    if antialiased:
        return np.clip(width / 2.0 + 0.5 - d, 0.0, min(width, 1.0)).astype(np.float32)
    return (d < max(round(width), 1) / 2.0).astype(np.float32)


def _paint_background_and_grid(img: np.ndarray, p: RenderParams, lay: _Layout) -> dict | None:
    """Fill img with the paper color and draw the grid. Returns the grid geometry (or None)."""
    h, w = img.shape[:2]
    full = p.grid_full_page and p.grid_style != "none"
    if not full:  # a full-page grid overwrites every pixel anyway
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), p.background, -1)
    if p.grid_style == "none":
        return None
    ppm = p.px_per_mm
    gx0, gy0 = lay.plot_x0 * ppm, lay.plot_y0 * ppm
    if full:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0 = int(math.floor(gx0)), int(math.floor(gy0))
        x1, y1 = min(int(math.ceil(lay.plot_x1 * ppm)) + 1, w), min(int(math.ceil(lay.plot_y1 * ppm)) + 1, h)
    aa = p.grid_antialiased
    major_x = _line_profile(x1 - x0, gx0 - x0, 5.0 * ppm, p.grid_major_width_px, aa) * p.grid_major_alpha
    major_y = _line_profile(y1 - y0, gy0 - y0, 5.0 * ppm, p.grid_major_width_px, aa) * p.grid_major_alpha
    dots = p.grid_style == "dotted"
    if p.grid_style == "major_only":
        ax, ay = major_x, major_y
    else:
        minor_w = max(p.grid_minor_width_px, 1.0) if dots else p.grid_minor_width_px
        minor_x = _line_profile(x1 - x0, gx0 - x0, ppm, minor_w, aa) * p.grid_minor_alpha
        minor_y = _line_profile(y1 - y0, gy0 - y0, ppm, minor_w, aa) * p.grid_minor_alpha
        ax, ay = (major_x, major_y) if dots else (np.maximum(major_x, minor_x), np.maximum(major_y, minor_y))
    planes = []
    for c in range(3):
        bg, fg = float(p.background[c]), float(p.grid_color[c])
        # Per channel the color is monotonic in line strength, so "strongest line wins" becomes a
        # min (grid darker than paper) or max (grid lighter) of two 1-D color profiles.
        lines_win, dots_win = (np.minimum, np.maximum) if fg <= bg else (np.maximum, np.minimum)
        col_x = np.rint(bg + (fg - bg) * ax).astype(np.uint8)
        col_y = np.rint(bg + (fg - bg) * ay).astype(np.uint8)
        plane = _scratch(f"grid{c}", (y1 - y0, x1 - x0))
        if dots:
            dot_x = np.rint(bg + (fg - bg) * minor_x).astype(np.uint8)
            dot_y = np.rint(bg + (fg - bg) * minor_y).astype(np.uint8)
            dots_win(dot_x[None, :], dot_y[:, None], out=plane)  # a dot needs a column and a row hit
            lines_win(plane, col_x[None, :], out=plane)
            lines_win(plane, col_y[:, None], out=plane)
        else:
            lines_win(col_x[None, :], col_y[:, None], out=plane)
        planes.append(plane)
    cv2.merge(planes, dst=img[y0:y1, x0:x1])
    return {"x0": gx0, "y0": gy0, "minor_px": ppm, "major_px": 5.0 * ppm, "rect": (float(x0), float(y0), float(x1), float(y1))}


def _fixed(points: np.ndarray) -> np.ndarray:
    """Float [n, 2] pixel coordinates to OpenCV fixed-point int32 [n, 1, 2] with _SHIFT fractional bits."""
    return np.rint(points * _ONE).astype(np.int32).reshape(-1, 1, 2)


def _stroke(img: np.ndarray, polylines: list[np.ndarray], color: RGB, width_px: float, antialiased: bool, background: RGB) -> None:
    """Draw open polylines (float [n, 2] px each) with an effective line width of about width_px.

    OpenCV anti-aliased lines thicker than 1 are an order of magnitude slower than thin ones, so
    bold lines are built from a few thin passes with sub-pixel offsets, and lines thinner than
    one pixel are lightened toward the paper color instead.
    """
    if not polylines:
        return
    if not antialiased:
        pts = [np.rint(pl).astype(np.int32).reshape(-1, 1, 2) for pl in polylines]
        cv2.polylines(img, pts, False, color, max(int(round(width_px)), 1), cv2.LINE_8)
        return
    if width_px < 1.0:
        k = max(width_px, 0.5) ** 0.6
        color = tuple(int(round(b + (c - b) * k)) for c, b in zip(color, background))
    base = [_fixed(pl) for pl in polylines]
    if width_px < 1.35:
        offsets = ((0.0, 0.0),)
    else:
        d = min(width_px - 1.0, 1.0) * 0.9
        offsets = ((-d / 3, -d / 3), (2 * d / 3, -d / 3), (-d / 3, 2 * d / 3))
        if width_px > 2.3:
            e = (width_px - 1.0) * 0.5
            offsets = ((-e, -e), (e, -e), (-e, e), (e, e), (0.0, 0.0))
    for dx, dy in offsets:
        shift = np.array([int(round(dx * _ONE)), int(round(dy * _ONE))], np.int32)
        cv2.polylines(img, [b + shift for b in base] if (dx or dy) else base, False, color, 1, cv2.LINE_AA, _SHIFT)


def _draw_header_footer(img: np.ndarray, p: RenderParams, lay: _Layout) -> None:
    ppm = p.px_per_mm
    cap = p.text_height_mm * ppm
    pitch = lay.text_pitch * ppm
    x_left, x_right = lay.plot_x0 * ppm, lay.plot_x1 * ppm
    span = x_right - x_left
    gap = 2.0 * ppm
    for k, (xf, lines) in enumerate(p.header):
        x = x_left + xf * span
        limit = (x_left + p.header[k + 1][0] * span - gap) if k + 1 < len(p.header) else x_right
        y = p.margin_mm[1] * ppm + cap * 1.25
        _draw_lines(img, lines, x, y, pitch, p.text_font, cap, p.ink_color, max_width=max(limit - x, 8.0))
    left, right = p.footer
    if left or right:
        y = lay.plot_y1 * ppm + cap * 1.7
        right_w = 0.0
        if right:
            right_w = _draw_lines(img, (right,), x_right, y, pitch, p.text_font, cap, p.ink_color, align="right", max_width=span * 0.4)
        if left:
            _draw_lines(img, (left,), x_left, y, pitch, p.text_font, cap, p.ink_color, max_width=span - right_w - (gap if right else 0.0))


def _draw_labels(img: np.ndarray, p: RenderParams, lay: _Layout, segs: list[dict]) -> None:
    if p.label_mode == "none":
        return
    ppm = p.px_per_mm
    cap = p.label_height_mm * ppm
    for s in segs:
        # Keep the label inside its own row band even on dense 12-row pages, and inside the plot
        # area when the page ends close to the first or last baseline.
        room = lay.row_heights[s["row"]] / 2.0
        if p.label_mode == "above":
            room = min(room, lay.baselines[s["row"]] - lay.plot_y0)
        elif p.label_mode == "below":
            room = min(room, lay.plot_y1 - lay.baselines[s["row"]])
        off = max(min(p.label_offset_mm, room - p.label_height_mm - 0.3), 1.2) * ppm
        x, y, align = s["x0"] + 1.5 * ppm, s["baseline_y"] - off, "left"
        if p.label_mode == "below":
            y = s["baseline_y"] + off + cap
        elif p.label_mode == "left" and s["col"] == 0:
            x, y, align = s["x0"] - 1.2 * ppm, s["baseline_y"] + cap / 2.0, "right"
        _draw_lines(img, (s["lead"],), x, y, 0.0, p.label_font, cap, p.ink_color, align=align)


def _cal_polyline(x0: float, baseline: float, p: RenderParams) -> tuple[np.ndarray, dict]:
    """Calibration pulse (1 mV by 0.2 s) starting at page x0 px. Returns (points [6, 2], geometry)."""
    ppm = p.px_per_mm
    xa = x0 + 0.5 * ppm
    xb = xa + 1.5 * ppm
    xc = xb + CAL_PULSE_S * p.speed_mm_per_s * ppm
    xd = xc + 1.5 * ppm
    top = baseline - CAL_PULSE_MV * p.gain_mm_per_mv * ppm
    pts = np.array([[xa, baseline], [xb, baseline], [xb, top], [xc, top], [xc, baseline], [xd, baseline]], np.float64)
    return pts, {"x0": xb, "x1": xc, "baseline_y": baseline, "top_y": top}


def _trace_box_mm(p: RenderParams, lay: _Layout) -> tuple[float, float, float, float]:
    """The box that a border crop never enters: plot start to trace end, plus an end calibration pulse."""
    x1 = lay.trace_x0 + TRACE_WIDTH_MM + (lay.cal_w if p.cal_pulse == "end" else 0.0)
    return lay.plot_x0, lay.plot_y0, x1, lay.plot_y1


def _crop_rect(p: RenderParams, lay: _Layout, width: int, height: int) -> tuple[int, int, int, int]:
    """Pixel rectangle (x0, y0, x1, y1) of the page that is kept after params.crop and params.trace_cut_mm."""
    ppm = p.px_per_mm
    bx0, by0, bx1, by1 = (v * ppm for v in _trace_box_mm(p, lay))
    x0 = int(max(min(p.crop[0], 1.0) * bx0, 0))
    y0 = int(max(min(p.crop[1], 1.0) * by0, 0))
    x1 = width - int(max(min(p.crop[2], 1.0) * (width - bx1), 0))
    y1 = height - int(max(min(p.crop[3], 1.0) * (height - by1), 0))
    left, top, right, bottom = p.trace_cut_mm
    if left > 0:
        x0 = int(round((lay.trace_x0 + left) * ppm))
    if top > 0:
        y0 = int(round((lay.plot_y0 + top) * ppm))
    if right > 0:
        x1 = int(round((lay.trace_x0 + TRACE_WIDTH_MM - right) * ppm))
    if bottom > 0:
        y1 = int(round((lay.plot_y1 - bottom) * ppm))
    x0, y0 = min(max(x0, 0), width - 8), min(max(y0, 0), height - 8)
    return x0, y0, min(max(x1, x0 + 8), width), min(max(y1, y0 + 8), height)


def _apply_crop(img: np.ndarray, geometry: dict, rect: tuple[int, int, int, int]) -> np.ndarray:
    """Keep the pixel rectangle rect = (x0, y0, x1, y1) of the page and shift the geometry accordingly."""
    h, w = img.shape[:2]
    cx0, cy0, cx1, cy1 = rect
    if (cx0, cy0, cx1, cy1) == (0, 0, w, h):
        return img
    bx0, by0, bx1, by1 = geometry["trace_box"]
    for s in geometry["segments"]:
        s["x0"] -= cx0
        s["x1"] -= cx0
        s["baseline_y"] -= cy0
    for c in geometry["cal_pulses"]:
        c["x0"] -= cx0
        c["x1"] -= cx0
        c["baseline_y"] -= cy0
        c["top_y"] -= cy0
    if geometry["grid"] is not None:
        g = geometry["grid"]
        g["x0"] -= cx0
        g["y0"] -= cy0
        r = g["rect"]
        g["rect"] = (max(r[0] - cx0, 0.0), max(r[1] - cy0, 0.0), min(r[2] - cx0, float(cx1 - cx0)), min(r[3] - cy0, float(cy1 - cy0)))
    geometry["trace_box"] = (bx0 - cx0, by0 - cy0, bx1 - cx0, by1 - cy0)
    geometry["width"], geometry["height"] = cx1 - cx0, cy1 - cy0
    return np.ascontiguousarray(img[cy0:cy1, cx0:cx1])


def page_layout(params: RenderParams) -> dict:
    """Layout numbers of the page image that render_page returns, without drawing it.

    All values are in millimeters of paper; positions are measured from the top-left corner of
    the image (after params.crop and params.trace_cut_mm).
        width_mm, height_mm   size of the image
        n_rows                trace rows on the page (lead rows plus rhythm strips)
        row_pitch_mm          distance between neighbouring lead rows
        baselines_mm          y of every row baseline
        band_top_mm           paper from the top image edge down to the first baseline
        band_bottom_mm        paper from the last baseline down to the bottom image edge
        cal_pulses_mm         one (x0, x1, top_y, baseline_y) per row: rising edge, falling edge,
                              top, and foot of each calibration pulse; empty when there is none
    A value can lie outside the image (negative band, pulse beyond an edge) when a cut removed
    that part of the page.
    """
    p = params
    lay = _layout_mm(p)
    ppm = p.px_per_mm
    width, height = int(round(lay.page_w * ppm)), int(round(lay.page_h * ppm))
    x0, y0, x1, y1 = (v / ppm for v in _crop_rect(p, lay, width, height))
    pulses = []
    if lay.cal_x0 is not None:
        left = lay.cal_x0 + 2.0  # 0.5 mm gap and 1.5 mm lead in, see _cal_polyline
        right = left + CAL_PULSE_S * p.speed_mm_per_s
        pulses = [(left - x0, right - x0, b - CAL_PULSE_MV * p.gain_mm_per_mv - y0, b - y0) for b in lay.baselines]
    return {
        "width_mm": x1 - x0,
        "height_mm": y1 - y0,
        "n_rows": len(lay.baselines),
        "row_pitch_mm": p.row_height_mm,
        "baselines_mm": [b - y0 for b in lay.baselines],
        "band_top_mm": lay.baselines[0] - y0,
        "band_bottom_mm": y1 - lay.baselines[-1],
        "cal_pulses_mm": pulses,
    }


def render_page(
    sig_mv: np.ndarray,
    params: RenderParams,
    rng: np.random.Generator,
    return_geometry: bool = False,
    *,
    channels: tuple[str, ...] = LEADS,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Draw one ECG page.

    sig_mv: float [12, 2500] millivolts at 250 Hz in ecgai.core.LEADS order.
    params: from sample_params (or built by hand).
    rng: used only for signal-level interference (mains, noise); untouched when those are off.
    channels: names of the rows of sig_mv. Leave the default for an ECG. Other names (and another
        number of rows) are for pages that are not a 12-lead ECG (ecgai.render.negatives); the
        names in params.lead_grid and params.rhythm_leads must then come from this list.

    Returns an RGB uint8 image [H, W, 3]; with return_geometry also a dict:
        width, height            image size in px
        px_per_mm, speed_mm_per_s, gain_mm_per_mv
        segments                 list of dicts, one per drawn waveform segment:
                                   lead ("II", "-aVR", ...), lead_index (row of sig_mv), sign (+1 or -1),
                                   kind ("lead" or "rhythm"), row, col, x0, x1, baseline_y (px, floats),
                                   t0, t1 (seconds; the segment shows samples in [t0, t1))
        cal_pulses               list of dicts x0, x1, baseline_y, top_y (px) of each 1 mV by 0.2 s pulse, one
                                   per row. A pulse that does not fit on the page is drawn as far as the
                                   page goes; its top_y is then above the image (negative).
        grid                     None, or dict x0, y0 (px position of one major line crossing),
                                   minor_px, major_px (line spacing), rect (x0, y0, x1, y1 covered area)
        trace_box                (x0, y0, x1, y1) px box that params.crop never enters: the plot area from
                                   the plot start to the trace end (to the end of the calibration pulse
                                   when the pulse is drawn after the traces)
        presented_mv             float32 [12, 2500], the signal after presentation filters (what was drawn)
    A sample at time t of a segment sits at
        x = x0 + (t - t0) * speed_mm_per_s * px_per_mm,  y = baseline_y - sign * v * gain_mm_per_mv * px_per_mm
    with y limited to the page, or with params.clip_rows to the row band or 2.5 mV, whichever is larger.
    params.crop and params.trace_cut_mm are applied last; all positions refer to the returned image.
    """
    p = params
    ppm = p.px_per_mm
    lay = _layout_mm(p)
    width, height = int(round(lay.page_w * ppm)), int(round(lay.page_h * ppm))
    img = np.empty((height, width, 3), np.uint8)
    grid = _paint_background_and_grid(img, p, lay)
    _draw_header_footer(img, p, lay)

    sig = present_signal(sig_mv, p, rng, n_channels=len(channels))
    segs = _segments(p, lay, channels)
    n_lead_rows = len(p.lead_grid)
    plot_top, plot_bottom = lay.plot_y0 * ppm, lay.plot_y1 * ppm
    y_min, y_max = 1.0, height - 2.0  # like a printer, a trace only stops at the paper edge
    px_per_s, px_per_mv = p.speed_mm_per_s * ppm, p.gain_mm_per_mv * ppm

    strokes: list[np.ndarray] = []
    for s in segs:
        n0, n1 = int(round(s["t0"] * FS)), min(int(round(s["t1"] * FS)), N_SAMPLES)
        if n1 - n0 < 2:
            continue
        pts = np.empty((n1 - n0, 2), np.float64)
        pts[:, 0] = s["x0"] + (np.arange(n0, n1) / FS - s["t0"]) * px_per_s
        ys = s["baseline_y"] - s["sign"] * sig[s["lead_index"], n0:n1].astype(np.float64) * px_per_mv
        if p.clip_rows:
            # Machines that clip still allow about 2.5 mV, so dense pages overlap before they clip.
            half = max(lay.row_heights[s["row"]] * ppm / 2.0, CLIP_MIN_MV * px_per_mv)
            lo, hi = max(s["baseline_y"] - half, y_min), min(s["baseline_y"] + half, y_max)
        else:
            lo, hi = y_min, y_max
        pts[:, 1] = np.clip(ys, lo, hi)
        strokes.append(pts)

    cal_pulses: list[dict] = []
    if lay.cal_x0 is not None:
        for base_mm in lay.baselines:
            # Not limited to the page: a pulse that is taller than the paper above it leaves the
            # image (OpenCV clips the line). Bending it along the edge would draw a false, lower top.
            pts, cal = _cal_polyline(lay.cal_x0 * ppm, base_mm * ppm, p)
            strokes.append(pts)
            cal_pulses.append(cal)
    _stroke(img, strokes, p.trace_color, p.trace_width_px, p.trace_antialiased, p.background)

    n_cols = len(p.lead_grid[0])
    if p.separators != "none" and n_cols > 1:
        col_w = TRACE_WIDTH_MM / n_cols * ppm
        thick = max(int(round(p.trace_width_px)), 1)
        for c in range(1, n_cols):
            xb = int(round(lay.trace_x0 * ppm + c * col_w))
            if p.separators == "line":
                y0 = int(round(max((lay.baselines[0] - lay.row_heights[0] / 2.0) * ppm, plot_top) + ppm))
                y1 = int(round(min((lay.baselines[n_lead_rows - 1] + lay.row_heights[n_lead_rows - 1] / 2.0) * ppm, plot_bottom) - ppm))
                cv2.line(img, (xb, y0), (xb, y1), p.ink_color, 1, cv2.LINE_AA)
            else:
                half = p.separator_height_mm * ppm / 2.0
                for row in range(n_lead_rows):
                    yb = lay.baselines[row] * ppm
                    cv2.line(img, (xb, int(round(yb - half))), (xb, int(round(yb + half))), p.ink_color, thick, cv2.LINE_AA)
    if p.frame:
        cv2.rectangle(img, (int(round(lay.plot_x0 * ppm)), int(round(plot_top))), (int(round(lay.plot_x1 * ppm)), int(round(plot_bottom))), p.ink_color, 1)
    _draw_labels(img, p, lay, segs)

    geometry = {
        "width": width,
        "height": height,
        "px_per_mm": ppm,
        "speed_mm_per_s": p.speed_mm_per_s,
        "gain_mm_per_mv": p.gain_mm_per_mv,
        "segments": segs,
        "cal_pulses": cal_pulses,
        "grid": grid,
        "trace_box": tuple(v * ppm for v in _trace_box_mm(p, lay)),
        "presented_mv": sig,
    }
    if any(p.crop) or any(p.trace_cut_mm):
        img = _apply_crop(img, geometry, _crop_rect(p, lay, width, height))
    return (img, geometry) if return_geometry else img


def _raise_resolution(params: RenderParams, px_per_mm: float) -> None:
    """Set params.px_per_mm to at least px_per_mm (in place); line widths grow with the resolution."""
    if px_per_mm > params.px_per_mm:
        k = px_per_mm / params.px_per_mm
        params.px_per_mm = px_per_mm
        params.trace_width_px = min(params.trace_width_px * k, 3.2)
        params.grid_minor_width_px *= math.sqrt(k)
        params.grid_major_width_px *= math.sqrt(k)


def apply_min_long_side(params: RenderParams, min_long_side: int) -> None:
    """Raise params.px_per_mm (in place) until the page image is at least min_long_side px long.

    A page that gets photo effects is drawn PHOTO_SIZE_RESERVE times larger, because the camera
    view (tilt, tight framing) can shorten its long side.
    """
    lay = page_layout(params)
    reserve = PHOTO_SIZE_RESERVE if params.photo else 1.0
    _raise_resolution(params, (min_long_side * reserve + 4.0) / max(lay["width_mm"], lay["height_mm"]))


def finish_image(img: np.ndarray, params: RenderParams, rng: np.random.Generator, min_long_side: int | None = None) -> np.ndarray:
    """The steps after the page is drawn: photo effects and the covered patch, as params say.

    img: RGB uint8 [H, W, 3], owned by the caller (it may be changed in place). Shared by ECG
    pages and non-ECG images, so both get exactly the same effects.
    """
    if params.photo:
        return augment_photo(img, rng, params.photo_strength, cover=params.cover, min_long_side=min_long_side)
    if params.cover:
        add_cover(img, Rand(rng), photo=False)
    return img


def render_training_image(sig_mv: np.ndarray, rng: np.random.Generator, profile: str = "train", min_long_side: int | None = None) -> np.ndarray:
    """Sample a page style, draw the ECG, and (per the profile) apply photo style augmentation.

    sig_mv: float32 [12, 2500] millivolts at 250 Hz in LEADS order.
    min_long_side: None (default) keeps the sampled resolution. With a number, the returned
        image is at least that many px on its long side, so a model input of that size is never
        fed an enlarged image: the page is drawn at a higher resolution where needed (not
        resized), and the photo effects keep their output at least that large. Pass the long
        side of the model input (for example 704 for a 704 by 512 input).
    Returns RGB uint8 [H, W, 3]; the size varies, the caller letterboxes it (ecgai.preprocess).
    Deterministic for a given rng state. The page style, the drawing noise, and the photo
    augmentation use three independent child generators, so the style and augmentation of a
    given seed are the same for every signal.
    """
    seeds = rng.integers(0, 2**63 - 1, size=3)
    params = sample_params(np.random.default_rng(int(seeds[0])), profile)
    if min_long_side:
        apply_min_long_side(params, int(min_long_side))
    img = render_page(sig_mv, params, np.random.default_rng(int(seeds[1])))
    return finish_image(img, params, np.random.default_rng(int(seeds[2])), min_long_side)


def configure_worker(cv_threads: int = 1, tune_malloc: bool = False) -> None:
    """Optional setup for data loading processes; call once per worker (for example in worker_init_fn).

    cv_threads: OpenCV thread count for this process (1 avoids oversubscription with several workers).
    tune_malloc: on glibc, keep freed image buffers in the heap instead of returning them to the
    kernel, at the price of a larger resident set (up to tens of MB per process). Off by default:
    a micro-benchmark of repeated multi-megabyte allocations got faster with it, but the full
    renderer reuses its large buffers and showed no measurable gain (about 11 ms per image either
    way). No effect on other platforms.
    """
    cv2.setNumThreads(int(cv_threads))
    if tune_malloc:
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.mallopt(-3, 32 * 1024 * 1024)  # M_MMAP_THRESHOLD: serve image-sized blocks from the heap
            libc.mallopt(-1, 256 * 1024 * 1024)  # M_TRIM_THRESHOLD: do not hand freed blocks back
            libc.mallopt(-2, 64 * 1024 * 1024)  # M_TOP_PAD: grow the heap in large steps
        except (OSError, AttributeError):
            pass
