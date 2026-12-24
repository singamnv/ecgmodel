"""Photo style augmentation: make a rendered ECG page look like a phone photo, scan, or screenshot.

Models trained on clean renders collapse on phone photos (PhysioNet Challenge 2024), so most
training images pass through augment_photo. The order of effects follows the physical chain:

    paper (creases, stains, pen marks, photocopy) -> scene (desk background or screenshot
    bars, camera rotation and tilt, page curl, shadows, glare) -> optics (blur, moire)
    -> sensor (noise, color, gamma) -> file (downsampling, JPEG)

Camera geometry of a photo: the page is rotated by up to MAX_ROTATION_DEG, seen by a phone
tilted by up to MAX_TILT_DEG (the far edge then looks up to MAX_EDGE_RATIO times shorter than
the near one), and in a minority of photos the paper is curled. Pages turned by 90 or 180
degrees are NOT produced: the model expects an upright page.

All randomness comes from the generator argument. Magnitudes are kept in a range where a
cardiologist can still read the tracing; `strength` scales them.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

RGB = tuple[int, int, int]

_FIELD_SHAPE = (24, 32)  # low resolution grid for smooth illumination fields (rows, cols)
_NOISE_TILE = 128  # sensor noise is generated once per call on a small tile and repeated
_MIN_LONG_SIDE = 480  # never downsample an image below this long side
_OUT_LONG_SIDE = (560.0, 1120.0)  # px range of the photographed frame; the model reads 448 by 320

# Camera geometry of a photo taken by hand (mode "desk"). The limits were chosen so that the page
# stays readable after the letterbox to 448 by 320 (checked by eye on letterboxed samples).
MAX_ROTATION_DEG = 15.0  # in-plane rotation of the page in the frame
MAX_TILT_DEG = 30.0  # angle between the phone and the page plane
MAX_EDGE_RATIO = 1.3  # far page edge over near page edge; the tilt is lowered for a close camera to keep this
_CAMERA_DISTANCE = (1.2, 2.5)  # camera distance in units of the long page side (about 35 to 70 cm)
_CURL_PROB = 0.22  # share of desk photos with a curled (not flat) page
_CURL_MAX = 0.04  # largest bend: a straight line moves by this fraction of the page side
_MAP_STEP = 8  # the curl remap is computed on a coarse grid with this spacing (px)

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


@dataclass
class Placement:
    """Where the page sits in the photographed frame.

    A page point (u, v) in [0, 1] (u right, v down) is first moved by the curl (if any), then
    scaled to source px by `size`, then mapped to frame px by the homography `m`.
    """

    m: np.ndarray  # float64 [3, 3], source px to frame px
    size: tuple[int, int]  # (w, h) of the source image the homography refers to
    curl: tuple[int, str, float, float] | None = None  # (axis, shape, shift, zoom), see _curl

    def to_frame(self, points_uv: np.ndarray) -> np.ndarray:
        """Page-relative points [n, 2] to frame px [n, 2]."""
        uv = np.asarray(points_uv, np.float64).reshape(-1, 2)
        if self.curl is not None:
            uv = _curl(uv[:, 0], uv[:, 1], self.curl, inverse=False)
        src = (uv * np.array(self.size, np.float64)).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(src, self.m).reshape(-1, 2)


def _curl_profile(a: np.ndarray, shape: str) -> np.ndarray:
    """Bend profile in [-1, 1] along the page coordinate a in [0, 1]."""
    if shape == "both":  # both ends lift (paper from a roll)
        return (2.0 * a - 1.0) ** 2
    if shape == "start":  # one end lifts
        return (1.0 - a) ** 2
    if shape == "end":
        return a**2
    return 0.5 * np.sin(math.pi * (2.0 * a - 1.0))  # "wave": wavy paper


def _curl(u: np.ndarray, v: np.ndarray, curl: tuple[int, str, float, float], inverse: bool) -> np.ndarray:
    """Page curl as a map of page-relative coordinates. Returns [..., 2] (u, v).

    A page bent like part of a cylinder and seen at an angle shows straight lines as arcs. This
    is modelled in the page plane: along the bend axis nothing moves; across it a point is
    shifted by shift * f and stretched about the page middle by (1 + zoom * f), where f is the
    bend profile along the axis. axis 0: f varies with u and moves v (horizontal lines bend);
    axis 1: f varies with v and moves u (vertical lines bend).
    """
    axis, shape, shift, zoom = curl
    a, b = (u, v) if axis == 0 else (v, u)
    f = _curl_profile(a, shape)
    if inverse:
        b2 = (b - shift * f + 0.5 * zoom * f) / (1.0 + zoom * f)
    else:
        b2 = b + shift * f + zoom * f * (b - 0.5)
    return np.stack([a, b2] if axis == 0 else [b2, a], axis=-1)


def _camera_quad(w: float, h: float, angle_deg: float, tilt_deg: float, far_deg: float, distance: float) -> np.ndarray:
    """Corners of a w by h page as a pinhole camera sees it, float64 [4, 2] in source px units.

    The page is tilted by tilt_deg so that the side in direction far_deg (0 = right, 90 = down,
    -90 = up) is farther from the camera, then the image is rotated by angle_deg. distance is
    the camera distance in units of the long page side. The result is scaled so that the nearest
    corner keeps its size (no part of the page is magnified) and centered on the page center.
    """
    corners = np.array([[-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], [-w / 2.0, h / 2.0]])
    tilt = math.radians(tilt_deg)
    far = np.array([math.cos(math.radians(far_deg)), math.sin(math.radians(far_deg))])
    along = corners @ far  # signed distance toward the far side
    flat = corners - np.outer(along * (1.0 - math.cos(tilt)), far)  # foreshortening along the tilt direction
    depth = distance * max(w, h) + along * math.sin(tilt)  # distance of each corner from the camera
    mag = depth.min() / depth  # 1 at the nearest corner, smaller farther away
    quad = flat * mag[:, None]
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return quad @ rot.T + np.array([w / 2.0, h / 2.0])


_BORDER_UV = np.array(
    [[k / 8.0, 0.0] for k in range(9)] + [[k / 8.0, 1.0] for k in range(9)] + [[0.0, k / 8.0] for k in range(1, 8)] + [[1.0, k / 8.0] for k in range(1, 8)]
)  # points on the page outline, to bound a curled page


def _place_page(img: np.ndarray, r: Rand, s: float, scan_like: bool, min_long_side: int | None = None) -> tuple[np.ndarray, Placement, str]:
    """Rotate, tilt, curl, and frame the page as a camera (or a screenshot) would show it.

    Modes: "desk" (photo of the page lying on a surface: rotation up to MAX_ROTATION_DEG, camera
    tilt up to MAX_TILT_DEG, sometimes a curled page), "tight" (scan or cropped photo, the page
    fills the frame, small angles only), "screen" (unrotated screenshot with viewer bars around
    the page). Returns (frame RGB uint8 [oh, ow, 3], placement, mode). The crop never removes
    more than about 2 percent of the page on any side. With min_long_side the frame is at least
    that long on its long side (the caller renders the page large enough for that).
    """
    h, w = img.shape[:2]
    mode = "tight" if scan_like else r.pick(("desk", "tight", "screen"), (0.46, 0.42, 0.12))
    k = min(s, 1.0)
    # In-plane rotation: mostly small, sometimes a carelessly held phone.
    u = r.rng.random()
    if u < 0.12:
        angle = 0.0
    elif u < 0.62:
        angle = min(max(r.n(1.5), -4.0), 4.0)
    elif u < 0.85:
        angle = r.u(-8.0, 8.0)
    else:
        angle = r.u(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)
    angle *= k
    # Camera tilt: the phone is rarely parallel to the page. Most photos are taken from the bottom
    # edge of the page, so the top edge is the far one.
    u = r.rng.random()
    if u < 0.25:
        tilt = 0.0
    elif u < 0.65:
        tilt = r.u(2.0, 12.0)
    elif u < 0.90:
        tilt = r.u(12.0, 22.0)
    else:
        tilt = r.u(22.0, MAX_TILT_DEG)
    tilt *= k
    far = r.pick((-90.0, 90.0, 0.0, 180.0), (0.55, 0.15, 0.15, 0.15)) + r.u(-25.0, 25.0)
    distance = r.u(*_CAMERA_DISTANCE)
    # How much shorter the far edge looks depends on the tilt and on how close the camera is.
    # Lower the tilt where needed so that the near to far size ratio stays below MAX_EDGE_RATIO.
    reach = (abs(math.cos(math.radians(far))) * w + abs(math.sin(math.radians(far))) * h) / (2.0 * max(w, h))
    tilt = min(tilt, math.degrees(math.asin(min(distance * (MAX_EDGE_RATIO - 1.0) / (MAX_EDGE_RATIO + 1.0) / reach, 1.0))))
    jitter = (r.rng.random((4, 2)) * 2.0 - 1.0) * (r.u(0.0, 0.006) * min(s, 1.5) * min(w, h))
    curl = None
    if r.p(_CURL_PROB):
        amount = r.u(0.012, _CURL_MAX) * min(s, 1.2) * (1.0 if r.p(0.5) else -1.0)
        curl = (0 if r.p(0.7) else 1, r.pick(("both", "start", "end", "wave"), (0.4, 0.2, 0.2, 0.2)), amount, r.u(-0.03, 0.03) * min(s, 1.2))
    if mode == "desk":
        # A photographer who turns or tilts the phone still fills the frame with the page, so the
        # desk border shrinks with the angles. This also keeps the page large at the model input.
        room = 1.0 - 0.7 * min(abs(angle) / MAX_ROTATION_DEG + tilt / MAX_TILT_DEG, 1.0)
        margins = [r.u(0.0, 0.14) * room for _ in range(4)]
    elif mode == "tight":
        margins = [r.u(-0.012, 0.02) for _ in range(4)]
        angle = min(max(angle, -4.0), 4.0)
        tilt = min(tilt, 22.0) * 0.3 if r.p(0.3) else 0.0  # a flat scan, or a photo taken almost from above
        curl = None
    else:  # left panel, title bar, right edge, status bar
        margins = [r.u(0.03, 0.16) if r.p(0.35) else r.u(0.0, 0.02), r.u(0.03, 0.10), r.u(0.0, 0.03), r.u(0.02, 0.06) if r.p(0.5) else r.u(0.0, 0.02)]
        angle, tilt, curl, jitter = 0.0, 0.0, None, jitter * 0.0
    target_long = r.u(*_OUT_LONG_SIDE)
    if min_long_side:
        target_long = max(target_long, float(min_long_side))
    border_kind = r.pick(("white", "dark", "page"), (0.5, 0.25, 0.25))
    border_level = r.i(232, 255) if border_kind == "white" else r.i(0, 50)

    quad = _camera_quad(w, h, angle, tilt, far, distance) + jitter
    full = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    if curl is None:
        outline = quad
    else:  # a curled page bulges past the straight lines between its corners
        m0 = cv2.getPerspectiveTransform(full.astype(np.float32), quad.astype(np.float32)).astype(np.float64)
        outline = Placement(m0, (w, h), curl).to_frame(_BORDER_UV)
    x0 = outline[:, 0].min() - margins[0] * w
    y0 = outline[:, 1].min() - margins[1] * h
    x1 = outline[:, 0].max() + margins[2] * w
    y1 = outline[:, 1].max() + margins[3] * h
    scale = min(1.0, target_long / max(x1 - x0, y1 - y0))
    if min_long_side:  # rare: a strongly tilted small page; enlarge a little rather than break the promise
        scale = max(scale, (min_long_side + 0.5) / max(x1 - x0, y1 - y0))
    ow, oh = max(int(round((x1 - x0) * scale)), 8), max(int(round((y1 - y0) * scale)), 8)
    dst = ((quad - np.array([x0, y0])) * scale).astype(np.float32)

    # Bilinear warping aliases when it shrinks by more than about 1.6x: halve first (exact area mean).
    src, remaining = img, scale
    while remaining < 0.6 and min(src.shape[:2]) >= 400:
        src = cv2.resize(src, (src.shape[1] // 2, src.shape[0] // 2), interpolation=cv2.INTER_AREA)
        remaining *= 2.0
    sh, sw = src.shape[:2]
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32), dst)
    place = Placement(m.astype(np.float64), (sw, sh), curl)
    if mode == "desk":
        frame = _desk_background(oh, ow, r)
        if curl is None:
            cv2.warpPerspective(src, m, (ow, oh), dst=frame, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        else:
            map_x, map_y = _curl_maps(place, ow, oh)
            cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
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
    return frame, place, mode


def _curl_maps(place: Placement, ow: int, oh: int) -> tuple[np.ndarray, np.ndarray]:
    """Lookup maps for cv2.remap: for every frame pixel the source pixel of a curled page.

    Frame px go back through the homography to the curled page plane and then through the
    inverse curl to the flat page. The maps are smooth, so they are computed every _MAP_STEP px
    and enlarged linearly. Returns (map_x, map_y), float32 [oh, ow] each.
    """
    step = _MAP_STEP
    nx, ny = -(-ow // step) + 2, -(-oh // step) + 2
    # Sample positions are the centers of step-sized blocks, one extra block on every side, so that
    # the linear enlargement reproduces them exactly and never extrapolates inside the frame.
    xs = (np.arange(nx) - 0.5) * step - 0.5
    ys = (np.arange(ny) - 0.5) * step - 0.5
    gx, gy = np.meshgrid(xs, ys)
    inv = np.linalg.inv(place.m)
    den = inv[2, 0] * gx + inv[2, 1] * gy + inv[2, 2]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    sw, sh = place.size
    u = (inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]) / den / sw
    v = (inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]) / den / sh
    # The bend profile is defined on the page only: outside it, continue with the edge value.
    flat = _curl(np.clip(u, -0.5, 1.5), np.clip(v, -0.5, 1.5), place.curl, inverse=True)
    coarse_x = (flat[..., 0] * sw).astype(np.float32)
    coarse_y = (flat[..., 1] * sh).astype(np.float32)
    big_x = cv2.resize(coarse_x, (nx * step, ny * step), interpolation=cv2.INTER_LINEAR)
    big_y = cv2.resize(coarse_y, (nx * step, ny * step), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(big_x[step : step + oh, step : step + ow]), np.ascontiguousarray(big_y[step : step + oh, step : step + ow])


def _to_frame_points(points_uv: np.ndarray, place: Placement) -> np.ndarray:
    """Map page-relative points [n, 2] in [0, 1] (u right, v down) to frame px [n, 2]."""
    return place.to_frame(points_uv)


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


def _creases(frame: np.ndarray, place: Placement, r: Rand, s: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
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
        p0, p1 = _to_frame_points(ends, place)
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


def _stains(frame: np.ndarray, place: Placement, r: Rand, s: float) -> None:
    """Soft blobs that darken the paper: coffee rings, smudges, yellowing."""
    fw = frame.shape[1]
    for _ in range(r.i(1, 2)):
        center = _to_frame_points(np.array([[r.u(0.05, 0.95), r.u(0.05, 0.95)]]), place)[0]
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


def _pen_marks(frame: np.ndarray, place: Placement, r: Rand) -> None:
    """Handwriting-like marks: scribbles, circles, underlines, ticks, and short notes."""
    fw = frame.shape[1]
    for _ in range(r.i(1, 3)):
        ink = r.pick((r.rgb((15, 60), (35, 90), (140, 225)), r.rgb((15, 50), (15, 50), (20, 60)), r.rgb((185, 235), (25, 65), (35, 75))), (0.55, 0.3, 0.15))
        thick = 2 if (fw > 900 and r.p(0.5)) else 1
        # Most notes sit in the header or margins; some cross the tracing.
        cu, cv_ = (r.u(0.03, 0.97), r.u(0.02, 0.2)) if r.p(0.6) else (r.u(0.05, 0.95), r.u(0.05, 0.95))
        kind = r.pick(("scribble", "circle", "line", "tick", "note"), (0.3, 0.2, 0.2, 0.1, 0.2))
        aspect = place.size[0] / max(place.size[1], 1)  # v spans less distance than u on a landscape page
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
        px = _to_frame_points(pts + np.array([cu, cv_]), place)
        if kind == "note":
            word = r.pick(_PEN_WORDS) if r.p(0.6) else str(r.i(1, 999))
            scale = r.u(0.5, 1.1) * fw / 1000.0
            cv2.putText(frame, word, (int(px[0, 0]), int(px[0, 1])), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX | cv2.FONT_ITALIC, max(scale, 0.35), ink, thick, cv2.LINE_AA)
        else:
            cv2.polylines(frame, [np.rint(px * 16).astype(np.int32).reshape(-1, 1, 2)], False, ink, thick, cv2.LINE_AA, 4)


# ---------------------------------------------------------------------------------------------
# Things that cover part of the page (training only)
# ---------------------------------------------------------------------------------------------
_SKIN = ((236, 188, 160), (222, 170, 135), (198, 140, 105), (160, 108, 78), (112, 74, 54), (84, 56, 42))
_NOTE_COLORS = ((250, 236, 120), (255, 244, 150), (250, 190, 205), (180, 228, 170), (170, 214, 245), (250, 250, 248), (255, 196, 110))
COVER_KINDS: tuple[str, ...] = ("finger", "note", "box")


def add_cover(frame: np.ndarray, r: Rand, photo: bool = True, kind: str | None = None) -> str:
    """Cover a small patch of the image, in place: a finger, a sticky note, or a window box.

    frame: RGB uint8 [H, W, 3]. photo: True for a photographed page (finger from the frame edge
    or a paper note), False for a screenshot (a dialog or tooltip box). The patch covers at most
    about 8 percent of the frame, so most of the page stays visible. Returns the kind drawn.
    """
    h, w = frame.shape[:2]
    short = min(h, w)
    if kind is None:
        kind = r.pick(("finger", "note"), (0.55, 0.45)) if photo else "box"
    if kind == "finger":
        # A thick rounded stroke that enters from a frame edge, with a soft shadow and a nail.
        side = r.pick(("bottom", "left", "right", "top"), (0.45, 0.2, 0.2, 0.15))
        along, reach, thick = r.u(0.1, 0.9), r.u(0.12, 0.30) * short, r.u(0.07, 0.12) * short
        lean = r.u(-0.5, 0.5)
        if side in ("bottom", "top"):
            sy, d = (h + thick, -1.0) if side == "bottom" else (-thick, 1.0)
            start, tip = (along * w, sy), (along * w + lean * reach, sy + d * (reach + thick))
        else:
            sx, d = (-thick, 1.0) if side == "left" else (w + thick, -1.0)
            start, tip = (sx, along * h), (sx + d * (reach + thick), along * h + lean * reach)
        skin = np.array(r.pick(_SKIN), np.float64) * r.u(0.85, 1.08)
        color = tuple(int(min(max(c, 0), 255)) for c in skin)
        box = _roi(frame, np.array([start, tip]), int(thick) + 6)
        if box is None:
            return kind
        x0, y0, x1, y1 = box
        view = frame[y0:y1, x0:x1]
        a = (int(round(start[0] - x0)), int(round(start[1] - y0)))
        b = (int(round(tip[0] - x0)), int(round(tip[1] - y0)))
        shadow = np.zeros(view.shape, np.uint8)
        off = max(int(thick * 0.12), 2)
        cv2.line(shadow, (a[0] + off, a[1] + off), (b[0] + off, b[1] + off), (45, 45, 45), int(thick), cv2.LINE_AA)
        cv2.blur(shadow, (2 * off + 1, 2 * off + 1), dst=shadow)
        cv2.subtract(view, shadow, dst=view)
        cv2.line(view, a, b, color, int(thick), cv2.LINE_AA)
        if r.p(0.6):  # nail: a lighter ellipse near the tip
            nail = tuple(int(min(c * 1.12 + 14, 255)) for c in color)
            ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            cv2.ellipse(view, b, (max(int(thick * 0.42), 2), max(int(thick * 0.30), 2)), ang, 0, 360, nail, -1, cv2.LINE_AA)
        soft = max(int(short * 0.004), 1) * 2 + 1  # a finger near the lens is never sharp
        cv2.blur(view, (soft, soft), dst=view)
        return kind
    if kind == "note":
        side_px = r.u(0.12, 0.26) * short
        cx, cy = r.u(0.1, 0.9) * w, r.u(0.1, 0.9) * h
        ang = math.radians(r.u(-25.0, 25.0))
        ca, sa = math.cos(ang), math.sin(ang)
        hw, hh = side_px / 2.0, side_px * r.u(0.7, 1.0) / 2.0
        pts = np.array([[cx + dx * ca - dy * sa, cy + dx * sa + dy * ca] for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))])
        color = tuple(int(c * r.u(0.9, 1.0)) for c in r.pick(_NOTE_COLORS))
        poly = np.rint(pts * 16).astype(np.int32)
        cv2.fillConvexPoly(frame, poly + np.array([24, 32], np.int32), tuple(int(c * 0.35) for c in color), cv2.LINE_AA, 4)  # shadow
        cv2.fillConvexPoly(frame, poly, color, cv2.LINE_AA, 4)
        if r.p(0.6):  # a few handwritten strokes on the note
            ink = r.pick(((30, 40, 150), (25, 25, 30), (170, 30, 40)))
            for k in range(r.i(1, 3)):
                t = (k + 1.0) / 4.5
                xs = np.linspace(-0.75, r.u(0.1, 0.75), 14) * hw
                ys = (2.0 * t - 1.0) * hh * 0.8 + np.sin(np.linspace(0.0, r.u(6.0, 20.0), 14)) * hh * 0.07
                line = np.stack([cx + xs * ca - ys * sa, cy + xs * sa + ys * ca], axis=1)
                cv2.polylines(frame, [np.rint(line * 16).astype(np.int32).reshape(-1, 1, 2)], False, ink, 1, cv2.LINE_AA, 4)
        return kind
    # "box": a dialog, menu, or tooltip of the viewer program, or a solid redaction bar.
    bw, bh = r.u(0.12, 0.34) * w, r.u(0.08, 0.22) * h
    x0, y0 = int(r.u(0.02, 0.98) * (w - bw)), int(r.u(0.02, 0.98) * (h - bh))
    x1, y1 = int(x0 + bw), int(y0 + bh)
    if r.p(0.25):
        v = r.pick((0, 20, 255))
        cv2.rectangle(frame, (x0, y0), (x1, y1), (v, v, v), -1)
        return kind
    v = r.i(225, 255) if r.p(0.75) else r.i(35, 70)
    ink = (40, 40, 40) if v > 128 else (225, 225, 225)
    cv2.rectangle(frame, (x0 + 3, y0 + 3), (x1 + 3, y1 + 3), tuple(int(c * 0.5) for c in frame[min(y1, h - 1), min(x1, w - 1)].tolist()), -1)  # drop shadow
    cv2.rectangle(frame, (x0, y0), (x1, y1), (v, v, v), -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (128, 128, 128), 1)
    bar = max(int(bh * 0.2), 6)
    if r.p(0.6):
        tone = r.pick(((60, 110, 190), (90, 90, 96), (200, 200, 205)))
        cv2.rectangle(frame, (x0, y0), (x1, y0 + bar), tone, -1)
    size = max(bar * 0.5, 5.0) / 21.0
    for k in range(r.i(1, 3)):
        y = y0 + bar + int((k + 1) * (bh - bar) / 4.0)
        cv2.putText(frame, r.pick(_CHROME_WORDS), (x0 + 6, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)
    return kind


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


def augment_photo(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0, cover: bool = False, min_long_side: int | None = None) -> np.ndarray:
    """Make a page image look photographed, scanned, or screenshotted.

    img: RGB uint8 [H, W, 3] (not modified). rng: the only source of randomness.
    strength: scales effect magnitudes; 0 returns a copy, 1 is the training default, 0.7 is
    "moderate" (used by the eval_photo profile). Each effect has its own probability.
    cover: also put a finger, a sticky note, or a window box over a small patch (training only).
    min_long_side: if given, the result is at least this many px on its long side. The input
    should then be about 1.2 times that long, or it has to be enlarged in rare cases.
    Returns RGB uint8 [H2, W2, 3]; the size usually changes (framing, camera resolution).
    """
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected RGB uint8 [H, W, 3], got shape {img.shape} dtype {img.dtype}")
    s = float(min(max(strength, 0.0), 2.0))
    if s == 0.0:
        return img.copy()
    r = Rand(rng)
    photocopy = r.p(0.04)
    frame, place, mode = _place_page(np.ascontiguousarray(img), r, s, scan_like=photocopy, min_long_side=min_long_side)

    paper = mode != "screen"  # a screenshot has no folds or coffee stains
    creases = _creases(frame, place, r, s) if (r.p(0.12) and paper) else []
    if r.p(0.06) and paper:
        _stains(frame, place, r, s)
    if r.p(0.15):
        _pen_marks(frame, place, r)
    if cover:
        add_cover(frame, r, photo=paper)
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
        f = max(r.u(0.45, 0.85), max(_MIN_LONG_SIDE, min_long_side or 0) / max(h, w))
        down = r.pick((cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST), (0.6, 0.3, 0.1))
        up = r.pick((None, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST), (0.5, 0.25, 0.15, 0.1))
        if f < 1.0:
            small = cv2.resize(frame, (max(int(math.ceil(w * f)), 8), max(int(math.ceil(h * f)), 8)), interpolation=down)
            frame = small if up is None else cv2.resize(small, (w, h), interpolation=up)
    if r.p(0.55):
        quality = r.u(25.0, 95.0) if r.p(0.9) else r.u(10.0, 25.0)
        frame = _jpeg(frame, int(round(100.0 - (100.0 - quality) * min(s, 1.0))))
    return frame
