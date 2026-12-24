"""Generate the test images for web/tests/e2e.mjs into web/tests/fixtures/.

    .venv/bin/python web/tests/make_fixtures.py [--out web/tests/fixtures]

Each image is an ECG-like line drawing on a grid (synthetic beats, not patient data). The set
covers every branch of the preprocessing: large (area downscale), small (bilinear upscale),
very wide and very tall (letterbox padding on each axis), transparency (RGBA with soft edges
and a palette PNG with a transparent color), JPEG (lossy decode, plus one with an EXIF
rotation), and the other accepted containers (WebP, GIF, BMP). Output is deterministic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
GRID_MINOR = (250, 215, 215)
GRID_MAJOR = (240, 170, 170)
INK = (20, 20, 30)


def _beat(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One synthetic P-QRS-T complex over t in [0, 1), amplitude roughly -0.3 to 1."""
    def bump(center: float, width: float, height: float) -> np.ndarray:
        return height * np.exp(-0.5 * ((t - center) / width) ** 2)

    r = rng.uniform(0.6, 1.0)
    return (
        bump(0.18, 0.025, 0.10)
        + bump(0.36, 0.008, -0.12)
        + bump(0.39, 0.010, r)
        + bump(0.42, 0.009, -0.22)
        + bump(0.62, 0.045, rng.uniform(0.15, 0.3))
    )


def _trace(n: int, beats: float, rng: np.random.Generator) -> np.ndarray:
    """A lead of n samples with `beats` complexes plus a little baseline wander and noise."""
    t = (np.arange(n) / n * beats) % 1.0
    y = _beat(t, rng) * rng.choice([1.0, 1.0, -0.6])
    y += 0.03 * np.sin(np.arange(n) / n * 2 * np.pi * rng.uniform(0.5, 1.5))
    return y + rng.normal(0, 0.006, n)


def draw_ecg(width: int, height: int, seed: int, *, background: tuple | None = (255, 255, 255), supersample: int = 1) -> Image.Image:
    """Draw a 12-lead page (3 rows of 4 leads and a rhythm strip) on a grid.

    Returns RGB, or RGBA with a transparent background when background is None. With
    supersample > 1 the page is drawn larger and reduced, which gives soft (partly
    transparent or gray) edges like a real export.
    """
    rng = np.random.default_rng(seed)
    s = supersample
    w, h = width * s, height * s
    mode = "RGBA" if background is None else "RGB"
    fill = (255, 255, 255, 0) if background is None else background
    img = Image.new(mode, (w, h), fill)
    d = ImageDraw.Draw(img)
    opaque = (lambda c: c + (255,)) if background is None else (lambda c: c)

    minor = max(4 * s, round(min(w, h) / 60))
    for x in range(0, w, minor):
        d.line([(x, 0), (x, h)], fill=opaque(GRID_MAJOR if (x // minor) % 5 == 0 else GRID_MINOR), width=max(1, s * (2 if (x // minor) % 5 == 0 else 1)))
    for y in range(0, h, minor):
        d.line([(0, y), (w, y)], fill=opaque(GRID_MAJOR if (y // minor) % 5 == 0 else GRID_MINOR), width=max(1, s * (2 if (y // minor) % 5 == 0 else 1)))

    rows, cols = 4, 4
    row_h = h / rows
    amp = row_h * 0.33
    line_w = max(1, round(min(w, h) / 500))
    for r in range(rows):
        base = row_h * (r + 0.6)
        segments = 1 if r == rows - 1 else cols  # the last row is one long rhythm strip
        for c in range(segments):
            x0 = w * c / segments
            x1 = w * (c + 1) / segments
            n = max(8, int(x1 - x0))
            y = _trace(n, beats=2.5 * cols / segments, rng=rng)
            pts = [(x0 + i * (x1 - x0) / n, base - amp * v) for i, v in enumerate(y)]
            d.line(pts, fill=opaque(INK), width=line_w, joint="curve")
            label = "II" if r == rows - 1 else LEADS[c * 3 + r]
            d.text((x0 + 4 * s, base - row_h * 0.45), label, fill=opaque(INK))
    if s > 1:
        img = img.resize((width, height), Image.Resampling.LANCZOS)
    return img


def _shade(img: Image.Image, seed: int) -> Image.Image:
    """Uneven lighting and a slight tint, like a phone photo of a printout."""
    rng = np.random.default_rng(seed)
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    light = 0.78 + 0.22 * (xx / w) * (1 - 0.5 * yy / h)
    a = a * light[..., None] * np.array([1.0, 0.97, 0.9], np.float32)
    a += rng.normal(0, 3.0, a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGB")


def make_fixtures(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(name: str, img: Image.Image, **kwargs) -> None:
        img.save(out / name, **kwargs)
        written.append(out / name)

    save("large.png", draw_ecg(3000, 2200, seed=1), optimize=True)
    save("small.png", draw_ecg(300, 200, seed=2))
    save("wide.png", draw_ecg(4000, 500, seed=3), optimize=True)
    save("tall.png", draw_ecg(600, 3000, seed=4), optimize=True)
    # Transparent background, soft partly transparent edges.
    save("rgba.png", draw_ecg(1400, 1000, seed=5, background=None, supersample=2), optimize=True)
    # Palette PNG whose background color is marked transparent (a tRNS chunk).
    pal = draw_ecg(1000, 700, seed=6).quantize(colors=16, dither=Image.Dither.NONE)
    background_index = int(np.bincount(np.asarray(pal).ravel()).argmax())
    save("palette.png", pal, transparency=background_index)
    photo = _shade(draw_ecg(2400, 1800, seed=7, supersample=2), seed=7)
    save("photo.jpg", photo, quality=85, subsampling="4:2:0")
    # Stored sideways with EXIF orientation 6, the way phone cameras store portrait shots.
    exif = Image.Exif()
    exif[0x0112] = 6
    save("exif6.jpg", _shade(draw_ecg(1600, 1200, seed=8), seed=8).rotate(90, expand=True), quality=90, subsampling="4:4:4", exif=exif)
    base = draw_ecg(1200, 900, seed=9)
    save("lossless.webp", base, lossless=True)
    save("lossy.webp", _shade(base, seed=9), quality=80)
    save("screen.gif", base.quantize(colors=64, dither=Image.Dither.NONE))
    save("screen.bmp", draw_ecg(640, 480, seed=10))
    # An empty page: the app must warn that the input looks blank.
    save("blank.png", Image.new("RGB", (800, 600), (252, 252, 250)))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate e2e test images.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "fixtures")
    args = parser.parse_args()
    for path in make_fixtures(args.out):
        with Image.open(path) as img:
            print(f"{path.name:14s} {img.size[0]:5d} x {img.size[1]:5d}  {img.mode:5s} {path.stat().st_size:9d} bytes")


if __name__ == "__main__":
    main()
