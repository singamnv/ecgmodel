"""Generate the test images for web/tests/e2e.mjs into web/tests/fixtures/.

    .venv/bin/python web/tests/make_fixtures.py [--out web/tests/fixtures]

Each image is an ECG-like line drawing on a grid (synthetic beats, not patient data). The set
covers every branch of the preprocessing: large (area downscale), small (bilinear upscale),
very wide and very tall (letterbox padding on each axis), transparency (RGBA with soft edges
and a palette PNG with a transparent color), JPEG (lossy decode, plus one with an EXIF
rotation), and the other accepted containers (WebP, GIF, BMP).

It also holds the cases where decoders are known to disagree unless both sides follow the
contract in ecgai/preprocess.py:
  - 16-bit samples (gray16.png) and PNG color keys at several bit depths (gray16_key.png,
    gray4_key.png, rgb_key.png, rgb16_key.png). In the 16-bit key files a dark block uses a
    sample value that differs from the key only in its low byte, so it must stay visible.
  - orientation metadata: EXIF in a PNG is applied (exif6.png), EXIF in a WebP (exif6.webp)
    and orientation stored only in XMP (xmp6.jpg) are ignored, so those two stay sideways.
  - EXIF blocks that do not follow the standard, where Pillow's own reader and browsers
    disagree: the orientation written with type LONG (exif_long.jpg) or with two values
    (exif_count2.jpg) is ignored, so both stay sideways; of two eXIf chunks in a PNG the first
    one counts (exif_two.png holds 6 and then 3, and comes out upright).
  - bmp16.bmp, a BMP with 16 bits per pixel. Both sides refuse this format, so it is not in
    the list of images that must give the same result.
  - blank.png (an empty page) and not_ecg.png (a dark picture that is not an ECG) for the
    input check.
  - dark_screen.png, a monitor screenshot with thin blue traces on black. After the downscale
    the traces are only a few gray levels brighter than the screen, so the blank rule applies.
    dark_screen_crop.png (a tighter crop of the same picture) and dark_screen_bright.png (the
    same traces in a bright color) pass the rule, as the note on the page promises.

Output is deterministic for a given Pillow and zlib version.
"""
from __future__ import annotations

import argparse
import io
import struct
import zlib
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


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def raw_png(samples: np.ndarray, bit_depth: int, color_key=None) -> bytes:
    """Write a gray or RGB PNG by hand, so the bit depth and the color key are exactly as wanted.

    samples: [H, W] gray or [H, W, 3] RGB, integers that fit the bit depth (4, 8 or 16).
    color_key: None, one gray sample, or three RGB samples marked transparent (tRNS chunk).
    Pillow cannot write 16-bit RGB, and it does not let the caller choose the stored depth.
    """
    h, w = samples.shape[:2]
    color_type = 2 if samples.ndim == 3 else 0
    if bit_depth == 16:
        rows = [samples[y].astype(">u2").tobytes() for y in range(h)]
    elif bit_depth == 8:
        rows = [samples[y].astype(np.uint8).tobytes() for y in range(h)]
    elif bit_depth == 4 and color_type == 0:
        padded = np.pad(samples.astype(np.uint8), ((0, 0), (0, w % 2)))
        rows = [((padded[y, 0::2] << 4) | padded[y, 1::2]).tobytes() for y in range(h)]
    else:
        raise ValueError(f"unsupported bit depth {bit_depth}")
    body = _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0))
    if color_key is not None:
        key = [color_key] if color_type == 0 else list(color_key)
        body += _chunk(b"tRNS", struct.pack(f">{len(key)}H", *key))
    raw = b"".join(b"\x00" + row for row in rows)
    return b"\x89PNG\r\n\x1a\n" + body + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")


def _low_bytes(h: int, w: int) -> np.ndarray:
    """A fixed pattern [h, w] of low bytes 0..255, so 16-bit samples are not just copies of 8-bit ones."""
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx * 7 + yy * 13) % 256).astype(np.uint16)


def _key_fixtures() -> dict[str, bytes]:
    """PNG files with 16-bit samples and with color keys, written by hand."""
    files: dict[str, bytes] = {}
    page = np.asarray(draw_ecg(900, 640, seed=11))  # white background, pink grid, dark trace
    gray = np.asarray(Image.fromarray(page).convert("L"))
    background = gray == 255
    h, w = gray.shape
    block = np.zeros((h, w), bool)
    block[20:60, 20:120] = True  # a rectangle that must stay dark: its samples are one step away from the key

    # 16-bit gray without a key: the high byte is the picture, the low byte is a pattern.
    files["gray16.png"] = raw_png((gray.astype(np.uint16) << 8) | _low_bytes(h, w), 16)

    # 16-bit gray with a key: the background equals the key (turns white), the block is key + 1 (stays dark).
    key16 = 0x5060
    g16 = (gray.astype(np.uint16) << 8) | _low_bytes(h, w)
    g16[g16 == key16] += 1  # no accidental matches in the drawing
    g16[background] = key16
    g16[block] = key16 + 1
    files["gray16_key.png"] = raw_png(g16, 16, color_key=key16)

    # 4-bit gray with a key: Pillow reports this key unscaled (9) while the pixels are scaled (153).
    g4 = (gray >> 4).astype(np.uint8)
    g4[g4 == 9] = 8
    g4[background] = 9
    files["gray4_key.png"] = raw_png(g4, 4, color_key=9)

    # 8-bit RGB with a key: the green background turns white.
    rgb = page.copy()
    rgb[background] = (0, 255, 0)
    files["rgb_key.png"] = raw_png(rgb, 8, color_key=(0, 255, 0))

    # 16-bit RGB with a key, and a block that differs from the key in one low byte only.
    key_rgb = (0x2040, 0x6080, 0xA0C0)
    low = _low_bytes(h, w)
    rgb16 = (page.astype(np.uint16) << 8) | low[..., None]
    rgb16[(rgb16 == np.array(key_rgb, np.uint16)).all(axis=-1)] += 1
    rgb16[background] = key_rgb
    rgb16[block] = (key_rgb[0] + 1, key_rgb[1], key_rgb[2])
    files["rgb16_key.png"] = raw_png(rgb16, 16, color_key=key_rgb)
    return files


XMP_ORIENTATION_6 = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
)


def dark_screen(width: int, height: int, color: tuple, seed: int = 16) -> Image.Image:
    """Traces one pixel wide in one color on a black screen, like a screenshot of a monitor."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), (0, 0, 0))
    d = ImageDraw.Draw(img)
    rows = 4
    row_h = height / rows
    for r in range(rows):
        base = row_h * (r + 0.6)
        y = _trace(width, beats=10.0, rng=rng)
        d.line([(i, base - row_h * 0.33 * v) for i, v in enumerate(y)], fill=color, width=1)
    return img


def tiff_orientation(value: int, kind: int = 3, count: int = 1) -> bytes:
    """A TIFF block (little-endian) with one orientation entry. The standard form is kind 3 (SHORT), count 1."""
    packed = struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)
    return b"II*\x00" + struct.pack("<IH", 8, 1) + struct.pack("<HHI", 0x0112, kind, count) + packed + struct.pack("<I", 0)


def jpeg_bytes(img: Image.Image, *tiff_blocks: bytes, **kwargs) -> bytes:
    """`img` as JPEG, with one Exif segment per TIFF block right behind the start marker."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", **kwargs)
    data = buf.getvalue()
    segments = b"".join(b"\xff\xe1" + struct.pack(">H", len(block) + 8) + b"Exif\x00\x00" + block for block in tiff_blocks)
    return data[:2] + segments + data[2:]


def png_bytes(img: Image.Image, *tiff_blocks: bytes, **kwargs) -> bytes:
    """`img` as PNG, with one eXIf chunk per TIFF block right behind the header chunk."""
    buf = io.BytesIO()
    img.save(buf, "PNG", **kwargs)
    data = buf.getvalue()
    header_end = 8 + 12 + 13  # signature, then the IHDR chunk with its 13 data bytes
    assert data[12:16] == b"IHDR"
    return data[:header_end] + b"".join(_chunk(b"eXIf", block) for block in tiff_blocks) + data[header_end:]


def bmp16_bytes(img: Image.Image) -> bytes:
    """`img` as a BMP with 16 bits per pixel (5 bits per channel). Pillow reads this format but does not write it."""
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    r, g, b = (rgb[..., i].astype(np.uint16) >> 3 for i in range(3))
    pixels = ((r << 10) | (g << 5) | b).astype("<u2")
    row_bytes = (w * 2 + 3) // 4 * 4
    rows = b"".join(pixels[y].tobytes().ljust(row_bytes, b"\x00") for y in range(h - 1, -1, -1))  # stored bottom row first
    header = struct.pack("<2sIHHI", b"BM", 54 + len(rows), 0, 0, 54)
    return header + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 16, 0, len(rows), 2835, 2835, 0, 0) + rows


def _not_ecg(width: int = 640, height: int = 480, seed: int = 12) -> Image.Image:
    """A dark picture with plenty of contrast and no ECG in it (mean gray level about 80)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    hills = 70 + 45 * np.sin(xx / 37.0) * np.cos(yy / 53.0) + 30 * (yy / height)
    tiles = 25 * (((xx // 64) + (yy // 64)) % 2)
    picture = hills + tiles + rng.normal(0, 4.0, (height, width))
    rgb = np.stack([picture * 0.9, picture, picture * 1.1], axis=-1)
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8), "RGB")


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
    # An empty page: the app must say that the input looks blank and show no numbers.
    save("blank.png", Image.new("RGB", (800, 600), (252, 252, 250)))

    # 16-bit samples and color keys (see the module docstring).
    for name, data in _key_fixtures().items():
        (out / name).write_bytes(data)
        written.append(out / name)
    # Orientation metadata. Each of the three is stored sideways with "orientation 6".
    sideways = draw_ecg(1200, 900, seed=13).rotate(90, expand=True)
    save("exif6.png", sideways, exif=exif, optimize=True)  # EXIF in a PNG: applied, comes out upright
    save("exif6.webp", sideways, lossless=True, exif=exif)  # EXIF in a WebP: ignored, stays sideways
    save("xmp6.jpg", sideways, quality=90, subsampling="4:4:4", xmp=XMP_ORIENTATION_6)  # XMP only: ignored
    # A picture that is not an ECG, for the input check of the placeholder model.
    save("not_ecg.png", _not_ecg(), optimize=True)

    def write(name: str, data: bytes) -> None:
        (out / name).write_bytes(data)
        written.append(out / name)

    # EXIF blocks that do not follow the standard (see the module docstring). Stored sideways.
    sideways = draw_ecg(1200, 900, seed=14).rotate(90, expand=True)
    write("exif_long.jpg", jpeg_bytes(sideways, tiff_orientation(6, kind=4), quality=90, subsampling="4:4:4"))  # type LONG: ignored
    write("exif_count2.jpg", jpeg_bytes(sideways, tiff_orientation(6, count=2), quality=90, subsampling="4:4:4"))  # two values: ignored
    write("exif_two.png", png_bytes(sideways, tiff_orientation(6), tiff_orientation(3), optimize=True))  # the first chunk counts: upright
    # 16 bits per pixel: refused by the page and by the server.
    write("bmp16.bmp", bmp16_bytes(draw_ecg(640, 480, seed=15)))
    # Very low contrast after the downscale (blank rule), and two ways to get past it.
    screen = dark_screen(1920, 1080, (0, 0, 255))
    save("dark_screen.png", screen, optimize=True)
    save("dark_screen_crop.png", screen.crop((0, 0, 560, 400)), optimize=True)
    save("dark_screen_bright.png", dark_screen(1920, 1080, (0, 255, 0)), optimize=True)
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
