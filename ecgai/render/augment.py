"""Photo style augmentation: make a rendered ECG page look like a phone photo, scan, or screenshot.

Models trained on clean renders collapse on phone photos (PhysioNet Challenge 2024), so most
training images pass through augment_photo. The order of effects follows the physical chain:

    paper (creases, stains, pen marks, photocopy) -> scene (desk background or screenshot
    bars, perspective, shadows, glare) -> optics (blur, moire) -> sensor (noise, color, gamma)
    -> file (downsampling, JPEG)

All randomness comes from the generator argument. Magnitudes are kept in a range where a
cardiologist can still read the tracing; `strength` scales them.
"""
from __future__ import annotations

import math
import threading
from functools import lru_cache

import cv2
import numpy as np

RGB = tuple[int, int, int]

_FIELD_SHAPE = (24, 32)  # low resolution grid for smooth illumination fields (rows, cols)
_NOISE_TILE = 128  # sensor noise is generated once per call on a small tile and repeated
_MIN_LONG_SIDE = 480  # never downsample an image below this long side
_OUT_LONG_SIDE = (560.0, 1120.0)  # px range of the photographed frame; the model reads 448 by 320

_tls = threading.local()


class Rand:
    """Scalar helpers over one numpy Generator (cheap and deterministic)."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def u(self, a: float, b: float) -> float:
        return float(a + (b - a) * self.rng.random())

    def p(self, prob: float) -> bool:
        return bool(self.rng.random() < prob)

    def i(self, a: int, b: int) -> int:
        """Integer in [a, b] inclusive."""
        return int(a + int(self.rng.random() * (b - a + 1)))

    def n(self, sigma: float) -> float:
        return float(self.rng.standard_normal() * sigma)

    def pick(self, options: tuple, weights: tuple[float, ...] | None = None):
        if weights is None:
            return options[min(int(self.rng.random() * len(options)), len(options) - 1)]
        x = self.rng.random() * sum(weights)
        for opt, wgt in zip(options, weights):
            x -= wgt
            if x < 0:
                return opt
        return options[-1]

    def rgb(self, r: tuple[int, int], g: tuple[int, int], b: tuple[int, int]) -> RGB:
        return (self.i(*r), self.i(*g), self.i(*b))


def _scratch(key: str, shape: tuple[int, ...]) -> np.ndarray:
    """Uninitialized uint8 work buffer of this shape, reused between calls on the same thread.

    Full-frame temporaries are the main cost on machines where fresh pages are slow to map, so
    intermediate planes live in these buffers. They are never returned to the caller.
    """
    store = _tls.__dict__.setdefault("buffers", {})
    n = int(np.prod(shape))
    buf = store.get(key)
    if buf is None or buf.size < n:
        buf = np.empty(int(n * 1.3) + 64, np.uint8)
        store[key] = buf
    return buf[:n].reshape(shape)


@lru_cache(maxsize=None)
def _field_grid() -> tuple[np.ndarray, np.ndarray]:
    """Coordinates of the low resolution field in [-1, 1]: (xx, yy), float32 [rows, cols]."""
    rows, cols = _FIELD_SHAPE
    yy, xx = np.meshgrid(np.linspace(-1, 1, rows, dtype=np.float32), np.linspace(-1, 1, cols, dtype=np.float32), indexing="ij")
    return xx, yy


def _to_frame(low: np.ndarray, width: int, height: int, key: str) -> np.ndarray:
    """Upsample a low resolution uint8 field [rows, cols] to a 3-channel frame [height, width, 3] (scratch)."""
    plane = cv2.resize(low, (width, height), dst=_scratch(key + "1", (height, width)), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(plane, cv2.COLOR_GRAY2RGB, dst=_scratch(key + "3", (height, width, 3)))


# ---------------------------------------------------------------------------------------------
# Scene: background, rotation, perspective, crop
# ---------------------------------------------------------------------------------------------
def _desk_background(height: int, width: int, r: Rand) -> np.ndarray:
    """A desk, table, or dark surface for the page to lie on. RGB uint8 [height, width, 3]."""
    kind = r.pick(("dark", "wood", "light", "gray", "cloth"), (0.25, 0.30, 0.20, 0.15, 0.10))
    if kind == "dark":
        v = r.i(8, 60)
        base = (v + r.i(-6, 6), v + r.i(-6, 6), v + r.i(-6, 6))
    elif kind == "wood":
        base = r.rgb((120, 195), (85, 140), (45, 95))
    elif kind == "light":
        v = r.i(200, 246)
        base = (v, v - r.i(0, 8), v - r.i(0, 14))
    elif kind == "gray":
        v = r.i(90, 175)
        base = (v, v, v)
    else:
        base = r.pick((r.rgb((30, 80), (60, 110), (120, 190)), r.rgb((40, 90), (110, 160), (70, 120)), r.rgb((130, 180), (40, 80), (50, 90))))
    lh, lw = max(height // 8, 2), max(width // 8, 2)
    tex = r.rng.standard_normal((lh, lw), dtype=np.float32) * r.u(1.0, 6.0)
    if kind == "wood":  # grain: streaks along one axis
        streak = np.cumsum(r.rng.standard_normal(lh if r.p(0.7) else lw, dtype=np.float32)) * r.u(1.5, 4.0)
        tex += (streak - streak.mean())[:, None] if streak.size == lh else (streak - streak.mean())[None, :]
    tex += np.linspace(-1.0, 1.0, lw, dtype=np.float32)[None, :] * r.u(-18.0, 18.0)
    low = np.clip(tex[:, :, None] + np.asarray(base, np.float32), 0, 255).astype(np.uint8)
    return cv2.resize(low, (width, height), interpolation=cv2.INTER_LINEAR)


_CHROME_WORDS = ("ECG Viewer", "File  Edit  View  Tools", "Patient chart", "12-lead ECG", "Results", "Document 1 of 3", "Print  Export  Zoom", "100%", "Cardiology", "Report.pdf", "< Back", "Page 1 / 1", "Compare", "Measurements")


def _place_page(img: np.ndarray, r: Rand, s: float, scan_like: bool) -> tuple[np.ndarray, np.ndarray, tuple[int, int], str]:
    """Rotate, warp, and frame the page as a camera (or a screenshot) would show it.

    Modes: "desk" (photo of the page lying on a surface), "tight" (scan or cropped photo, the
    page fills the frame), "screen" (unrotated screenshot with viewer bars around the page).
    Returns (frame RGB uint8 [oh, ow, 3], homography 3x3 from source px to frame px,
    source size (w, h), mode). The crop never removes more than about 2 percent of the page
    on any side.
    """
    h, w = img.shape[:2]
    mode = "tight" if scan_like else r.pick(("desk", "tight", "screen"), (0.46, 0.42, 0.12))
    u = r.rng.random()
    if u < 0.15:
        angle = 0.0
    elif u < 0.90:
        angle = min(max(r.n(1.3), -3.0), 3.0)
    else:
        angle = r.u(-10.0, 10.0)
    angle *= min(s, 1.0)
    if mode == "tight":
        angle = min(max(angle, -4.0), 4.0)
    warp = r.p(0.7 if mode == "desk" else 0.3)
    amount = (r.u(0.008, 0.045) if mode == "desk" else r.u(0.002, 0.012)) * min(s, 1.5) if warp else 0.0
    jitter = (r.rng.random((4, 2)) * 2.0 - 1.0) * (amount * min(w, h))
    if mode == "desk":
        margins = [r.u(0.0, 0.14) for _ in range(4)]
    elif mode == "tight":
        margins = [r.u(-0.012, 0.02) for _ in range(4)]
    else:  # left panel, title bar, right edge, status bar
        margins = [r.u(0.03, 0.16) if r.p(0.35) else r.u(0.0, 0.02), r.u(0.03, 0.10), r.u(0.0, 0.03), r.u(0.02, 0.06) if r.p(0.5) else r.u(0.0, 0.02)]
        angle, jitter = 0.0, jitter * 0.0
    target_long = r.u(*_OUT_LONG_SIDE)
    border_kind = r.pick(("white", "dark", "page"), (0.5, 0.25, 0.25))
    border_level = r.i(232, 255) if border_kind == "white" else r.i(0, 50)

    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    center = np.array([w / 2.0, h / 2.0])
    a = math.radians(angle)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    quad = (corners - center) @ rot.T + center + jitter
    x0 = quad[:, 0].min() - margins[0] * w
    y0 = quad[:, 1].min() - margins[1] * h
    x1 = quad[:, 0].max() + margins[2] * w
    y1 = quad[:, 1].max() + margins[3] * h
    scale = min(1.0, target_long / max(x1 - x0, y1 - y0))
    ow, oh = max(int(round((x1 - x0) * scale)), 8), max(int(round((y1 - y0) * scale)), 8)
    dst = ((quad - np.array([x0, y0])) * scale).astype(np.float32)

    # Bilinear warping aliases when it shrinks by more than about 1.6x: halve first (exact area mean).
    src, remaining = img, scale
    while remaining < 0.6 and min(src.shape[:2]) >= 400:
        src = cv2.resize(src, (src.shape[1] // 2, src.shape[0] // 2), interpolation=cv2.INTER_AREA)
        remaining *= 2.0
    sh, sw = src.shape[:2]
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32), dst)
    if mode == "desk":
        frame = _desk_background(oh, ow, r)
        cv2.warpPerspective(src, m, (ow, oh), dst=frame, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    elif mode == "screen":
        panel = r.pick((r.i(225, 248), r.i(28, 70), r.i(120, 190)), (0.5, 0.3, 0.2))
        bar = max(min(panel + r.i(-30, 30), 255), 0)
        frame = cv2.warpPerspective(src, m, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(panel, panel, panel + r.i(0, 6)))
        top = int(round(margins[1] * h * scale))
        if top >= 6:
            cv2.rectangle(frame, (0, 0), (ow - 1, top - 1), (bar, bar, min(bar + r.i(0, 14), 255)), -1)
            ink = (235, 235, 235) if bar < 128 else (40, 40, 40)
            size = max(top * 0.45, 5.0) / 21.0
            for k in range(r.i(1, 3)):
                cv2.putText(frame, r.pick(_CHROME_WORDS), (int(ow * (0.01 + 0.3 * k + r.u(0.0, 0.08))), int(top * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)
    else:
        if border_kind == "page":
            border = tuple(int(v) for v in img[min(1, h - 1), min(1, w - 1)])
        else:
            border = (border_level, border_level, border_level)
        frame = cv2.warpPerspective(src, m, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return frame, m.astype(np.float64), (sw, sh), mode


def _to_frame_points(points_uv: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Map page-relative points [n, 2] in [0, 1] (u right, v down) to frame px [n, 2] through homography m."""
    src = (np.asarray(points_uv, np.float64) * np.array(size, np.float64)).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(src, m).reshape(-1, 2)


# ---------------------------------------------------------------------------------------------
# Paper: creases, stains, pen marks
# ---------------------------------------------------------------------------------------------
def _roi(frame: np.ndarray, points: np.ndarray, pad: int) -> tuple[int, int, int, int] | None:
    """Integer box (x0, y0, x1, y1) around points [n, 2], padded and clipped to the frame."""
    h, w = frame.shape[:2]
    x0, y0 = int(math.floor(points[:, 0].min())) - pad, int(math.floor(points[:, 1].min())) - pad
    x1, y1 = int(math.ceil(points[:, 0].max())) + pad + 1, int(math.ceil(points[:, 1].max())) + pad + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    return (x0, y0, x1, y1) if x1 - x0 >= 2 and y1 - y0 >= 2 else None


def _creases(frame: np.ndarray, m: np.ndarray, size: tuple[int, int], r: Rand, s: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Fold lines: a thin dark line, often with a light flank. Returns [(p0, p1, shade)] for the lighting step."""
    out = []
    for _ in range(r.i(1, 3)):
        pos = r.pick((0.5, 1 / 3, 2 / 3, 0.25, 0.75)) + r.u(-0.03, 0.03)
        tilt = r.u(-0.01, 0.01) if r.p(0.85) else r.u(-0.2, 0.2)
        if r.p(0.5):
            ends = np.array([[pos - tilt, 0.0], [pos + tilt, 1.0]])  # vertical fold
        else:
            ends = np.array([[0.0, pos - tilt], [1.0, pos + tilt]])  # horizontal fold
        depth = int(r.u(10.0, 55.0) * min(s, 1.3))
        light = int(r.u(0.0, 28.0) * min(s, 1.3)) if r.p(0.6) else 0
        shade = r.u(0.0, 0.07) * s if r.p(0.5) else 0.0
        p0, p1 = _to_frame_points(ends, m, size)
        box = _roi(frame, np.stack([p0, p1]), 4)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        view = frame[y0:y1, x0:x1]
        a = (int(round((p0[0] - x0) * 16)), int(round((p0[1] - y0) * 16)))
        b = (int(round((p1[0] - x0) * 16)), int(round((p1[1] - y0) * 16)))
        dark = np.zeros(view.shape, np.uint8)
        cv2.line(dark, a, b, (depth, depth, depth), 1, cv2.LINE_AA, 4)
        cv2.subtract(view, dark, dst=view)
        if light:
            nx, ny = p1[1] - p0[1], -(p1[0] - p0[0])
            norm = math.hypot(nx, ny) or 1.0
            ox, oy = int(round(nx / norm * 24)), int(round(ny / norm * 24))  # 1.5 px to one side
            glow = np.zeros(view.shape, np.uint8)
            cv2.line(glow, (a[0] + ox, a[1] + oy), (b[0] + ox, b[1] + oy), (light, light, light), 1, cv2.LINE_AA, 4)
            cv2.add(view, glow, dst=view)
        out.append((p0, p1, shade))
    return out


def _stains(frame: np.ndarray, m: np.ndarray, size: tuple[int, int], r: Rand, s: float) -> None:
    """Soft blobs that darken the paper: coffee rings, smudges, yellowing."""
    fw = frame.shape[1]
    for _ in range(r.i(1, 2)):
        center = _to_frame_points(np.array([[r.u(0.05, 0.95), r.u(0.05, 0.95)]]), m, size)[0]
        radius = r.u(0.02, 0.08) * fw
        axes = (max(int(radius), 3), max(int(radius * r.u(0.6, 1.0)), 3))
        k = r.u(0.35, 1.0) * min(s, 1.3)
        tint = r.pick(((18, 32, 58), (30, 30, 30), (8, 16, 48), (22, 22, 26)), (0.45, 0.25, 0.2, 0.1))
        color = tuple(int(c * k) for c in tint)
        ring, angle = r.p(0.5), r.u(0.0, 180.0)
        pad = int(radius) + 8
        box = _roi(frame, center[None, :], pad)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        view = frame[y0:y1, x0:x1]
        blob = np.zeros(view.shape, np.uint8)
        c = (int(round(center[0] - x0)), int(round(center[1] - y0)))
        if ring:
            cv2.ellipse(blob, c, axes, angle, 0, 360, tuple(v // 3 for v in color), -1, cv2.LINE_AA)
            cv2.ellipse(blob, c, axes, angle, 0, 360, color, max(int(radius * 0.12), 2), cv2.LINE_AA)
            soft = max(int(radius * 0.12), 2)
        else:
            cv2.ellipse(blob, c, axes, angle, 0, 360, color, -1, cv2.LINE_AA)
            soft = max(int(radius * 0.5), 3)
        for _ in range(2):  # two box passes: a cheap soft edge whatever the blob size
            cv2.blur(blob, (soft, soft), dst=blob)
        cv2.subtract(view, blob, dst=view)


_PEN_WORDS = ("OK", "old", "copy", "#2", "pre", "post", "file", "seen", "STAT", "?", "!!", "repeat", "x2", "am", "pm", "ref", "1/2", "CP", "2nd", "N")


def _pen_marks(frame: np.ndarray, m: np.ndarray, size: tuple[int, int], r: Rand) -> None:
    """Handwriting-like marks: scribbles, circles, underlines, ticks, and short notes."""
    fw = frame.shape[1]
    for _ in range(r.i(1, 3)):
        ink = r.pick((r.rgb((15, 60), (35, 90), (140, 225)), r.rgb((15, 50), (15, 50), (20, 60)), r.rgb((185, 235), (25, 65), (35, 75))), (0.55, 0.3, 0.15))
        thick = 2 if (fw > 900 and r.p(0.5)) else 1
        # Most notes sit in the header or margins; some cross the tracing.
        cu, cv_ = (r.u(0.03, 0.97), r.u(0.02, 0.2)) if r.p(0.6) else (r.u(0.05, 0.95), r.u(0.05, 0.95))
        kind = r.pick(("scribble", "circle", "line", "tick", "note"), (0.3, 0.2, 0.2, 0.1, 0.2))
        aspect = size[0] / max(size[1], 1)  # v spans less distance than u on a landscape page
        if kind == "scribble":
            n = r.i(5, 12)
            ctrl = np.cumsum(r.rng.standard_normal((n, 2)) * r.u(0.008, 0.03), axis=0)
            ctrl[:, 0] += np.linspace(0.0, r.u(0.02, 0.15), n)  # handwriting drifts to the right
            t = np.linspace(0, n - 1, n * 8)
            pts = np.stack([np.interp(t, np.arange(n), ctrl[:, k]) for k in range(2)], axis=1)
            k5 = np.ones(5) / 5.0
            pts = np.stack([np.convolve(pts[:, k], k5, mode="valid") for k in range(2)], axis=1)
        elif kind == "circle":
            ang = np.linspace(0.0, 2.0 * math.pi * r.u(0.95, 1.15), 48) + r.u(0.0, 6.28)
            ru, rv = r.u(0.02, 0.09), r.u(0.02, 0.07)
            wob = 1.0 + 0.06 * np.sin(ang * r.u(1.5, 3.5) + r.u(0.0, 6.28)) + np.linspace(0.0, r.u(-0.1, 0.1), 48)
            pts = np.stack([ru * wob * np.cos(ang), rv * wob * np.sin(ang)], axis=1)
        elif kind == "line":
            n = 24
            length, slope = r.u(0.05, 0.3), r.u(-0.08, 0.08)
            xs = np.linspace(0.0, length, n)
            pts = np.stack([xs, xs * slope + 0.002 * np.sin(xs * r.u(40.0, 120.0))], axis=1)
        elif kind == "tick":
            d = r.u(0.01, 0.03)
            pts = np.array([[0.0, 0.0], [d * 0.5, d], [d * 2.0, -d * 1.4]])
        else:
            pts = np.zeros((1, 2))
        pts[:, 1] *= aspect
        px = _to_frame_points(pts + np.array([cu, cv_]), m, size)
        if kind == "note":
            word = r.pick(_PEN_WORDS) if r.p(0.6) else str(r.i(1, 999))
            scale = r.u(0.5, 1.1) * fw / 1000.0
            cv2.putText(frame, word, (int(px[0, 0]), int(px[0, 1])), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX | cv2.FONT_ITALIC, max(scale, 0.35), ink, thick, cv2.LINE_AA)
        else:
            cv2.polylines(frame, [np.rint(px * 16).astype(np.int32).reshape(-1, 1, 2)], False, ink, thick, cv2.LINE_AA, 4)


# ---------------------------------------------------------------------------------------------
# Light, optics, sensor, file
# ---------------------------------------------------------------------------------------------
def _illumination(frame: np.ndarray, r: Rand, s: float, creases: list[tuple[np.ndarray, np.ndarray, float]]) -> None:
    """Multiply the frame by a smooth light field: gradient, vignette, soft shadows, fold shading."""
    xx, yy = _field_grid()
    field = np.ones(_FIELD_SHAPE, np.float32)
    used = False
    if r.p(0.6):
        ang, g = r.u(0.0, 2.0 * math.pi), r.u(0.05, 0.30) * s
        field *= 1.0 + g * (xx * math.cos(ang) + yy * math.sin(ang))
        used = True
    if r.p(0.3):
        field *= 1.0 - r.u(0.05, 0.25) * s * (xx * xx + yy * yy) / 2.0
        used = True
    if r.p(0.3):  # shadow of a hand, phone, or page edge: a soft-edged half plane
        ang, off, soft, depth = r.u(0.0, 2.0 * math.pi), r.u(-0.7, 0.7), r.u(0.04, 0.4), r.u(0.10, 0.40) * min(s, 1.4)
        d = (xx * math.cos(ang) + yy * math.sin(ang) - off) / soft
        field *= 1.0 - depth / (1.0 + np.exp(-d))
        used = True
    if r.p(0.2):
        for _ in range(r.i(1, 2)):
            cx, cy, sx, sy, depth = r.u(-1.0, 1.0), r.u(-1.0, 1.0), r.u(0.15, 0.7), r.u(0.15, 0.7), r.u(0.08, 0.30) * min(s, 1.4)
            field *= 1.0 - depth * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        used = True
    h, w = frame.shape[:2]
    for p0, p1, shade in creases:
        if shade > 0:  # the two sides of a fold face the light differently
            fx, fy = (xx + 1.0) * 0.5 * (w - 1), (yy + 1.0) * 0.5 * (h - 1)
            side = (fx - p0[0]) * (p1[1] - p0[1]) - (fy - p0[1]) * (p1[0] - p0[0])
            field *= 1.0 - shade * (side > 0)
            used = True
    if not used:
        return
    low = np.clip(field * 128.0, 45.0, 143.0).astype(np.uint8)  # 128 encodes a factor of 1; at most 1.12x brighter
    cv2.multiply(frame, _to_frame(low, w, h, "light"), dst=frame, scale=1.0 / 128.0)


def _glare(frame: np.ndarray, r: Rand, s: float) -> None:
    """Additive highlight from glossy paper or a screen: washes out a limited area."""
    xx, yy = _field_grid()
    cx, cy, sx, sy = r.u(-0.8, 0.8), r.u(-0.8, 0.8), r.u(0.1, 0.35), r.u(0.1, 0.35)
    amp = r.u(30.0, 90.0) * min(s, 1.2)
    low = (amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))).astype(np.uint8)
    h, w = frame.shape[:2]
    cv2.add(frame, _to_frame(low, w, h, "light"), dst=frame)


def _moire(frame: np.ndarray, r: Rand, s: float) -> None:
    """Fine periodic interference, as when photographing a screen or a halftone print."""
    h, w = frame.shape[:2]
    period, ang, amp = r.u(2.5, 6.0), r.u(0.0, math.pi), r.u(0.03, 0.10) * min(s, 1.3)
    kx, ky = 2.0 * math.pi * math.cos(ang) / period, 2.0 * math.pi * math.sin(ang) / period
    phase = np.arange(w, dtype=np.float32)[None, :] * np.float32(kx) + np.arange(h, dtype=np.float32)[:, None] * np.float32(ky)
    plane = (128.0 * (1.0 + amp * np.sin(phase))).astype(np.uint8)
    cv2.multiply(frame, cv2.cvtColor(plane, cv2.COLOR_GRAY2RGB, dst=_scratch("light3", (h, w, 3))), dst=frame, scale=1.0 / 128.0)


def _motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Normalized line kernel for motion blur, float32 [k, k]."""
    k = max(int(math.ceil(length)) | 1, 3)
    kern = np.zeros((k, k), np.float32)
    c = (k - 1) / 2.0
    dx, dy = math.cos(math.radians(angle_deg)) * length / 2.0, math.sin(math.radians(angle_deg)) * length / 2.0
    cv2.line(kern, (int(round((c - dx) * 16)), int(round((c - dy) * 16))), (int(round((c + dx) * 16)), int(round((c + dy) * 16))), 1.0, 1, cv2.LINE_AA, 4)
    return kern / max(float(kern.sum()), 1e-6)


def _gaussian_blur(frame: np.ndarray, sigma: float) -> None:
    """In-place Gaussian blur with a kernel cut at 2.5 sigma (the OpenCV default of 3 sigma is slower)."""
    if sigma < 0.25:
        return
    k = 2 * int(math.ceil(2.5 * sigma)) + 1
    cv2.GaussianBlur(frame, (k, k), sigma, dst=frame)


def _sensor_noise(frame: np.ndarray, r: Rand, amp: int) -> None:
    """Add zero-mean noise of half range amp gray levels (uniform sum, per channel, tiled)."""
    h, w = frame.shape[:2]
    t = _NOISE_TILE
    tile = r.rng.integers(0, amp + 1, size=(t, t, 3), dtype=np.uint8) + r.rng.integers(0, amp + 1, size=(t, t, 3), dtype=np.uint8)
    ny, nx = h // t + 2, w // t + 2
    full = cv2.repeat(tile, ny, nx, dst=_scratch("noise", (ny * t, nx * t, 3)))
    oy, ox = r.i(0, t - 1), r.i(0, t - 1)
    cv2.subtract(frame, (amp, amp, amp, 0), dst=frame)
    cv2.add(frame, full[oy : oy + h, ox : ox + w], dst=frame)


def _color_lut(r: Rand, s: float) -> np.ndarray:
    """Per-channel tone curve [256, 1, 3] uint8: gamma, contrast, brightness, color temperature.

    The curve is pulled toward identity until a mid-dark tracing (30 percent gray) stays clearly
    darker than paper (92 percent) and highlights keep at least 60 percent of their separation.
    The second rule matters for thin traces that blur or downsampling has already made pale:
    without it, overexposure erases them.
    """
    log_gamma = min(max(r.n(0.22 * s), -0.45), 0.6)
    log_contrast = min(max(r.n(0.18 * s), -0.7), 0.4)
    log_brightness = min(max(r.n(0.20 * s), -0.7), 0.4)
    temp = min(max(r.n(0.07 * s), -0.2), 0.2)
    tint = min(max(r.n(0.02 * s), -0.06), 0.06)
    x = np.linspace(0.0, 1.0, 256)
    for _ in range(4):
        y = ((x ** math.exp(log_gamma) - 0.5) * math.exp(log_contrast) + 0.5) * math.exp(log_brightness)
        ink, pale, paper = (min(max(float(y[k]), 0.0), 1.0) for k in (77, 191, 242))
        if paper - ink >= 0.3 and ink <= 0.6 and paper - pale >= 0.12:
            break
        log_gamma, log_contrast, log_brightness = log_gamma / 2.0, log_contrast / 2.0, log_brightness / 2.0
    lut = np.stack([y * (1.0 + temp), y * (1.0 + tint), y * (1.0 - temp)], axis=1)
    return np.clip(np.rint(lut * 255.0), 0, 255).astype(np.uint8).reshape(256, 1, 3)


def _photocopy(frame: np.ndarray, r: Rand) -> None:
    """Black and white copier look: a steep tone curve around a threshold between paper and ink."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY, dst=_scratch("gray", (h, w)))
    k, soft = r.u(0.42, 0.62), r.u(6.0, 20.0)
    sample = gray[::4, ::4]
    paper, ink = np.percentile(sample, 75), np.percentile(sample, 0.5)
    if paper < 110 or paper - ink < 40:  # dark (monitor style) or blank page: a copier would not help
        return
    thr = paper - k * (paper - ink)
    x = np.arange(256, dtype=np.float64)
    lut = np.clip(np.rint(255.0 / (1.0 + np.exp(-(x - thr) / soft))), 0, 255).astype(np.uint8)
    cv2.LUT(gray, lut, dst=gray)
    cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB, dst=frame)


def _jpeg(frame: np.ndarray, quality: int) -> np.ndarray:
    """Round trip through JPEG at the given quality. Returns a new RGB uint8 array."""
    h, w = frame.shape[:2]
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR, dst=_scratch("bgr", (h, w, 3)))
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return frame
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB, dst=out)


def augment_photo(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Make a page image look photographed, scanned, or screenshotted.

    img: RGB uint8 [H, W, 3] (not modified). rng: the only source of randomness.
    strength: scales effect magnitudes; 0 returns a copy, 1 is the training default, 0.7 is
    "moderate" (used by the eval_photo profile). Each effect has its own probability.
    Returns RGB uint8 [H2, W2, 3]; the size usually changes (framing, camera resolution).
    """
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected RGB uint8 [H, W, 3], got shape {img.shape} dtype {img.dtype}")
    s = float(min(max(strength, 0.0), 2.0))
    if s == 0.0:
        return img.copy()
    r = Rand(rng)
    photocopy = r.p(0.04)
    frame, m, size, mode = _place_page(np.ascontiguousarray(img), r, s, scan_like=photocopy)

    paper = mode != "screen"  # a screenshot has no folds or coffee stains
    creases = _creases(frame, m, size, r, s) if (r.p(0.12) and paper) else []
    if r.p(0.06) and paper:
        _stains(frame, m, size, r, s)
    if r.p(0.15):
        _pen_marks(frame, m, size, r)
    if photocopy:
        _photocopy(frame, r)

    _illumination(frame, r, s, creases)
    if r.p(0.04):
        _glare(frame, r, s)
    if r.p(0.03):
        _moire(frame, r, s)

    # At most one resolution-reducing effect per image, so the tracing stays readable.
    # Blur is specified for a 1000 px frame and scaled with the frame. A one pixel trace keeps
    # only about 0.4 / sigma of its contrast under a Gaussian, which bounds the usable range.
    soften = r.pick(("none", "gauss", "motion", "defocus", "resample"), (0.40, 0.28, 0.10, 0.05, 0.17))
    rel = max(frame.shape[:2]) / 1000.0
    if soften == "gauss":
        _gaussian_blur(frame, r.u(0.35, 1.0) * math.sqrt(s) * rel)
    elif soften == "motion":
        cv2.filter2D(frame, -1, _motion_kernel(max(r.u(2.5, 6.0) * min(s, 1.3) * rel, 2.0), r.u(0.0, 180.0)), dst=frame)
    elif soften == "defocus":
        _gaussian_blur(frame, r.u(1.0, 1.5) * math.sqrt(s) * rel)

    if r.p(0.5):
        _sensor_noise(frame, r, max(int(round(r.u(2.0, 12.0) * s)), 1))
    cv2.LUT(frame, _color_lut(r, s), dst=frame)
    if (not photocopy) and r.p(0.15):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY, dst=_scratch("gray", (h, w)))
        cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB, dst=frame)

    if soften == "resample":  # low resolution screenshot or messenger downsizing
        h, w = frame.shape[:2]
        f = max(r.u(0.45, 0.85), _MIN_LONG_SIDE / max(h, w))
        down = r.pick((cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST), (0.6, 0.3, 0.1))
        up = r.pick((None, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST), (0.5, 0.25, 0.15, 0.1))
        if f < 1.0:
            small = cv2.resize(frame, (max(int(w * f), 8), max(int(h * f), 8)), interpolation=down)
            frame = small if up is None else cv2.resize(small, (w, h), interpolation=up)
    if r.p(0.55):
        quality = r.u(25.0, 95.0) if r.p(0.9) else r.u(10.0, 25.0)
        frame = _jpeg(frame, int(round(100.0 - (100.0 - quality) * min(s, 1.0))))
    return frame
