"""Image preprocessing shared by training, the Python server, and the browser app.

The browser implementation in web/preprocess.js mirrors this file step by step. If you change
anything here, change it there too and rerun the parity tests (web/tests/preprocess_parity.mjs
and web/tests/e2e.mjs).

Pipeline (the "preprocess contract"):
  1. Decode to RGB uint8 (decode_image).
     - 16-bit samples are reduced to 8 bits by keeping the high byte (no rescaling). This is
       what Chromium does and what Pillow does for 16-bit RGB.
     - Transparent pixels are composited on white: an alpha channel, a palette with transparent
       entries, and a PNG color key (tRNS chunk) on gray or RGB images of any bit depth.
     - Orientation metadata: only EXIF orientation is applied, and only for JPEG (Exif APP1
       segment) and PNG (eXIf chunk before the image data). That is what Chromium does. EXIF
       inside WebP and orientation stored only in XMP are ignored on both sides.
       The EXIF block is read by hand (exif_orientation), with the rules Chromium was measured
       to follow, so that files with unusual EXIF come out the same way on both sides:
         JPEG: the first APP1 segment before the image data whose content starts with "Exif"
               and a zero byte and is longer than 6 bytes. Later Exif segments are not read.
         PNG:  the first eXIf chunk before the first IDAT chunk, whatever it holds. Later eXIf
               chunks are not read.
         TIFF block: header "II*\0" or "MM\0*", then the first image directory (IFD0). Its
               entries are read in file order. The orientation is the first entry with tag
               0x0112, type SHORT (3), count 1 and a value from 1 to 8. An entry with tag
               0x8769 (type LONG, count 1) points to the Exif sub-directory, which is searched
               at that point in the same way (one level only). Entries with another type or
               count, or a value outside 1 to 8, are skipped. A directory that is cut off is
               read as far as its entries are complete. At most 1024 entries are read per
               block, main and sub-directories together; a block with more counts as having
               no orientation (real files hold fewer than 100, and the limit keeps a crafted
               file from keeping the reader busy).
     - 16-bit BMP files (5-5-5 and 5-6-5 pixels) are refused with UnsupportedImageError on both
       sides: decoders widen the 5 and 6 bit channels to 8 bits in different ways, so the two
       sides would not see the same picture.
  1b. Optional rotation chosen by the user: 0, 90, 180 or 270 degrees clockwise (rotate_image).
  2. Grayscale, 8-bit, with fixed-point luminance (integer arithmetic, max 255):
       gray = (R * 4899 + G * 9617 + B * 1868 + 8192) >> 14
     The model sees one channel so that grid color, trace color, and lighting tint carry no signal.
  3. Letterbox: scale uniformly so the image fits inside (height, width), then center it on a
     canvas filled with pad_value. Aspect ratio is preserved because amplitude and time scales
     on an ECG must stay proportional.
       scale = min(height / h, width / w)
       new_h = clamp(round_half_up(h * scale), 1, height); new_w likewise with width
       downscale (scale < 1): area averaging (cv2.INTER_AREA)
       upscale  (scale >= 1): bilinear with half-pixel centers (cv2.INTER_LINEAR)
       top = (height - new_h) // 2; left = (width - new_w) // 2
  4. Normalize: (gray / 255 - mean) / std, layout [1, height, width] float32.

Blank rule (is_blank), part of the same contract and used for the "input" object of a result
(see ecgai.meta). It looks only at the picture inside the letterbox, not at the padding:
       hist[g] = number of pixels with gray level g, for the new_h x new_w picture
       tail    = (new_h * new_w) // 1000
       lo      = smallest g with hist[0] + ... + hist[g] > tail
       hi      = largest g with hist[g] + ... + hist[255] > tail
       blank   = (hi - lo) < 16
All integers. The tail lets up to 0.1% stray pixels at each end go uncounted.
"""
from __future__ import annotations

import io
import math
import struct
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image

# Mean and std of ImageNet averaged over RGB, so ImageNet-pretrained backbones adapted to one
# input channel (timm in_chans=1 sums the first conv over RGB) see familiar statistics.
GRAY_MEAN = 0.449
GRAY_STD = 0.226

# Blank rule constants (see the module docstring). web/preprocess.js has the same two numbers.
BLANK_TAIL_DIVISOR = 1000
BLANK_MAX_SPREAD = 16

# Rotations the user may ask for, in degrees clockwise.
ROTATIONS = (0, 90, 180, 270)

# EXIF orientation is applied for JPEG and PNG only. The TIFF tags and types the rule uses:
_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_SUB_IFD_TAG = 0x8769
_TIFF_SHORT = 3
_TIFF_LONG = 4
_EXIF_MAX_ENTRIES = 1024  # directory entries read per TIFF block; the same number in web/preprocess.js
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Same words as BMP16_ERROR in web/preprocess.js.
BMP16_ERROR = "This BMP file stores 16 bits per pixel, which is not supported. Save the image as PNG or as a 24-bit BMP and try again."
_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

# to_gray works on this many pixels at a time, so its temporary arrays stay at a few megabytes
# whatever the image size.
_GRAY_BLOCK_PIXELS = 1 << 20


@dataclass(frozen=True)
class PreprocessSpec:
    height: int = 320
    width: int = 448
    mean: float = GRAY_MEAN
    std: float = GRAY_STD
    pad_value: int = 255

    def to_dict(self) -> dict:
        d = asdict(self)
        d["channels"] = 1
        d["letterbox"] = True
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessSpec":
        if int(d.get("channels", 1)) != 1:
            raise ValueError("only single-channel (grayscale) preprocessing is supported")
        return cls(
            height=int(d["height"]),
            width=int(d["width"]),
            mean=float(d["mean"]),
            std=float(d["std"]),
            pad_value=int(d.get("pad_value", 255)),
        )


# ---- step 1: decode -----------------------------------------------------------------------


class UnsupportedImageError(ValueError):
    """The file is an image, but of a kind the contract refuses. The message is worded for the user."""


def bmp_bits_per_pixel(data: bytes) -> int | None:
    """Bits per pixel from the header of a BMP file, or None when `data` is not a BMP file.

    Mirrors bmpBitsPerPixel in web/preprocess.js.
    """
    if len(data) < 30 or data[:2] != b"BM":
        return None
    header_size = struct.unpack_from("<I", data, 14)[0]
    # The old 12-byte header has 16-bit width and height fields, so the bit count sits earlier.
    return struct.unpack_from("<H", data, 24 if header_size == 12 else 28)[0]


def _ifd_orientation(tiff: bytes, order: str, offset: int, root: bool, budget: list[int]) -> int | None:
    """Orientation from the image directory at `offset` of a TIFF block, or None. See the module docstring.

    budget[0] is the number of entries that may still be read in this block. Without it a small
    crafted file, whose entries all point back to their own directory, costs entries squared.
    """
    if offset + 2 > len(tiff):
        return None
    count = struct.unpack_from(order + "H", tiff, offset)[0]
    count = min(count, (len(tiff) - offset - 2) // 12)  # only entries that are complete
    for i in range(count):
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        entry = offset + 2 + 12 * i
        tag, kind, n = struct.unpack_from(order + "HHI", tiff, entry)
        if tag == _EXIF_ORIENTATION_TAG and kind == _TIFF_SHORT and n == 1:
            value = struct.unpack_from(order + "H", tiff, entry + 8)[0]
            if 1 <= value <= 8:
                return value
        elif tag == _EXIF_SUB_IFD_TAG and kind == _TIFF_LONG and n == 1 and root:
            found = _ifd_orientation(tiff, order, struct.unpack_from(order + "I", tiff, entry + 8)[0], False, budget)
            if found is not None:
                return found
    return None


def tiff_orientation(tiff: bytes) -> int:
    """EXIF orientation (1..8) of a TIFF block (the payload of an EXIF segment), 1 when there is none.

    Mirrors tiffOrientation in web/preprocess.js.
    """
    if len(tiff) < 8:
        return 1
    if tiff[:4] == b"II*\x00":
        order = "<"
    elif tiff[:4] == b"MM\x00*":
        order = ">"
    else:
        return 1
    return _ifd_orientation(tiff, order, struct.unpack_from(order + "I", tiff, 4)[0], True, [_EXIF_MAX_ENTRIES]) or 1


def jpeg_exif_orientation(data: bytes) -> int:
    """EXIF orientation (1..8) of a JPEG file, 1 when there is none. Mirrors jpegExifOrientation in web/preprocess.js.

    Walks the segments in front of the image data. Orientation stored only in XMP is not read.
    """
    n = len(data)
    if n < 4 or data[:2] != b"\xff\xd8":
        return 1
    pos = 2
    while pos < n:
        if data[pos] != 0xFF:
            return 1
        while pos < n and data[pos] == 0xFF:  # a marker may be preceded by any number of 0xFF fill bytes
            pos += 1
        if pos >= n:
            return 1
        marker = data[pos]
        pos += 1
        if marker in (0xDA, 0xD9):  # image data starts, or the file ends: no EXIF before the pixels
            return 1
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # markers without a length field
            continue
        if pos + 2 > n:
            return 1
        size = struct.unpack_from(">H", data, pos)[0]
        if size < 2:
            return 1
        content = data[pos + 2 : pos + size]
        if marker == 0xE1 and len(content) > 6 and content[:5] == b"Exif\x00":
            return tiff_orientation(content[6:])
        pos += size
    return 1


def png_exif_orientation(data: bytes) -> int:
    """EXIF orientation (1..8) of a PNG file from its first eXIf chunk in front of the image data, 1 when there is none.

    Mirrors pngExifOrientation in web/preprocess.js.
    """
    n = len(data)
    if n < 16 or data[:8] != _PNG_SIGNATURE:
        return 1
    pos = 8
    while pos + 8 <= n:
        size = struct.unpack_from(">I", data, pos)[0]
        kind = data[pos + 4 : pos + 8]
        if kind in (b"IDAT", b"IEND"):
            return 1
        if kind == b"eXIf":
            return tiff_orientation(data[pos + 8 : pos + 8 + size])
        pos += 12 + size
    return 1


def exif_orientation(data: bytes, image_format: str | None) -> int:
    """EXIF orientation (1..8) of an encoded image under the contract rule, 1 when there is none.

    data: the whole file. image_format: the Pillow format name ("JPEG", "MPO", "PNG", ...).
    Pillow's own EXIF reader is not used: it accepts more encodings than browsers do (other
    TIFF types, several values, the last of several eXIf chunks, orientation from XMP).
    """
    if image_format in ("JPEG", "MPO"):  # MPO is the multi-picture JPEG of phone cameras
        return jpeg_exif_orientation(data)
    if image_format == "PNG":
        return png_exif_orientation(data)
    return 1


def _png_sample_depth(img: Image.Image) -> int:
    """Bits per sample of a PNG as stored in the file (1, 2, 4, 8 or 16); 8 for other formats.

    Read from the decoder's raw mode ("L;2", "I;16B", "RGB;16B", ...), which is only available
    before the pixels are loaded.
    """
    if img.format != "PNG":
        return 8
    tile = getattr(img, "tile", None) or []
    args = tile[0].args if tile else ""
    raw = args if isinstance(args, str) else (args[0] if args else "")
    if not isinstance(raw, str):
        return 8
    if "16" in raw:
        return 16
    if raw.endswith(";2"):
        return 2
    if raw.endswith(";4"):
        return 4
    if raw == "1" or raw.startswith("1;"):
        return 1
    return 8


def _color_key_mask(rgb: np.ndarray, mode: str, depth: int, key) -> np.ndarray | None:
    """Pixels made transparent by a PNG color key, as a bool array [H, W], or None.

    rgb is the 8-bit RGB image [H, W, 3]; mode is the Pillow mode it came from ("1", "L" or
    "RGB"); depth is the bit depth of the stored samples; key is info["transparency"].
    """
    try:
        if mode in ("1", "L"):
            k = int(key)
            top = (1 << depth) - 1
            # Pillow reports the key of 2-bit and 4-bit gray images as the stored sample
            # (0..3 or 0..15) while the pixels are already scaled to 0..255.
            if depth < 8 and k <= top:
                k *= 255 // top
            return rgb[..., 0] == k
        if mode == "RGB":
            k = [int(v) for v in key]
            if len(k) != 3:
                return None
            if depth == 16:
                # Fallback only: _open_oriented normally resolves this case exactly with
                # _rgb16_key_mask and removes the key. Here the pixels are down to their high
                # bytes, so the key is compared on the high bytes too, and a pixel that shares
                # all three high bytes with the key but differs in a low byte also turns white.
                k = [v >> 8 for v in k]
            return (rgb == np.array(k, dtype=np.int64)).all(axis=-1)
    except (TypeError, ValueError):
        return None
    return None


def _strips(height: int, width: int):
    """Row ranges (y0, y1) that cover an image in blocks of about _GRAY_BLOCK_PIXELS pixels."""
    rows = max(1, _GRAY_BLOCK_PIXELS // max(width, 1))
    for y in range(0, height, rows):
        yield y, min(height, y + rows)


def _rgb16_key_mask(data: bytes, img: Image.Image, key: tuple) -> Image.Image | None:
    """Exact color key mask of a 16-bit RGB PNG: mode "L" image, 255 where the pixel is transparent.

    A pixel is transparent only when all three 16-bit samples equal the key (the rule of libpng
    and of browsers). Pillow keeps only the high byte of 16-bit RGB samples, so the file is
    decoded a second time with the raw mode "RGB;16L", which reads the other byte of every
    sample. The two decodes together give the full comparison. Works in strips of rows; the
    second decode is released before the caller goes on.

    data: the PNG file. img: the same file opened by Pillow, mode "RGB". key: info["transparency"].
    Returns None when this Pillow version does not open the file the expected way; the caller
    then falls back to comparing high bytes only.
    """
    try:
        k = [int(v) for v in key]
        low_img = Image.open(io.BytesIO(data))
        tile = low_img.tile
        if len(k) != 3 or low_img.mode != "RGB" or len(tile) != 1 or tile[0].args != "RGB;16B":
            return None
        low_img.tile = [tile[0]._replace(args="RGB;16L")]  # big-endian samples read as little-endian: the low bytes
        low_img.load()
    except Exception:
        return None
    w, h = img.size
    high_key = np.array([v >> 8 for v in k], dtype=np.uint8)
    low_key = np.array([v & 255 for v in k], dtype=np.uint8)
    mask = np.empty((h, w), dtype=np.uint8)
    for y0, y1 in _strips(h, w):
        low = np.asarray(low_img.crop((0, y0, w, y1)))
        mask[y0:y1] = (low == low_key).all(axis=-1)
    del low_img
    for y0, y1 in _strips(h, w):
        high = np.asarray(img.crop((0, y0, w, y1)))
        mask[y0:y1] &= (high == high_key).all(axis=-1)
    mask *= 255
    return Image.fromarray(mask, "L")


def _open_oriented(data: bytes) -> tuple[Image.Image, int]:
    """Open an image and apply its EXIF orientation. Returns (image, PNG sample depth)."""
    img = Image.open(io.BytesIO(data))
    if img.format == "BMP" and bmp_bits_per_pixel(data) == 16:
        raise UnsupportedImageError(BMP16_ERROR)
    orientation = exif_orientation(data, img.format)
    depth = _png_sample_depth(img)  # must be read before the pixels are loaded
    key = img.info.get("transparency")
    if img.format == "PNG" and depth == 16 and img.mode == "RGB" and isinstance(key, tuple):
        mask = _rgb16_key_mask(data, img, key)
        if mask is not None:
            img.paste((255, 255, 255), mask=mask)  # composite the keyed pixels on white now
            img.info.pop("transparency", None)  # done, so _to_rgb must not apply the key again
    if orientation in _TRANSPOSE:
        img = img.transpose(_TRANSPOSE[orientation])
    return img, depth


def _to_rgb(img: Image.Image, depth: int) -> np.ndarray:
    """A Pillow image (a whole picture or a strip of rows) to RGB uint8 [H, W, 3], composited on white.

    Every step works pixel by pixel, so converting a picture strip by strip gives the same
    result as converting it at once.
    """
    key = img.info.get("transparency") if img.mode != "P" else None

    if img.mode == "I" or img.mode.startswith("I;16"):
        # 16-bit grayscale. Image.convert("RGB") would clip every sample above 255 to white.
        samples = np.asarray(img)
        gray = (np.clip(samples, 0, 65535).astype(np.uint16) >> 8).astype(np.uint8)
        if isinstance(key, int):
            gray[samples == key] = 255  # the color key is matched on the full 16-bit sample
        return np.repeat(gray[:, :, None], 3, axis=2)

    if key is not None and img.mode in ("1", "L", "RGB"):
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        mask = _color_key_mask(rgb, img.mode, depth, key)
        if mask is not None:
            rgb[mask] = 255
        return rgb

    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def decode_image(data: bytes) -> np.ndarray:
    """Decode encoded image bytes to an RGB uint8 array [H, W, 3]. See step 1 of the contract."""
    img, depth = _open_oriented(data)
    return _to_rgb(img, depth)


def decode_gray(data: bytes) -> np.ndarray:
    """Steps 1 and 2 together: encoded image bytes to gray uint8 [H, W].

    Same result as to_gray(decode_image(data)), but the picture is converted in strips of rows,
    so a large upload never exists as a full RGB array. Peak memory is the decoded Pillow image
    plus one byte per pixel.
    """
    img, depth = _open_oriented(data)
    w, h = img.size
    out = np.empty((h, w), dtype=np.uint8)
    for y0, y1 in _strips(h, w):
        out[y0:y1] = to_gray(_to_rgb(img.crop((0, y0, w, y1)), depth))
    return out


def rotate_image(img: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate an image [H, W] or [H, W, C] clockwise by 0, 90, 180 or 270 degrees (exact)."""
    if degrees not in ROTATIONS:
        raise ValueError(f"rotation must be one of {ROTATIONS}, got {degrees!r}")
    if degrees == 0:
        return img
    return np.ascontiguousarray(np.rot90(img, k=-(degrees // 90)))


# ---- step 2: grayscale --------------------------------------------------------------------


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB uint8 [H, W, 3] (or already-gray [H, W]) to gray uint8 [H, W]."""
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {img.dtype}")
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        # Explicit integer arithmetic (not cv2.cvtColor, whose rounding differs between OpenCV
        # builds) so the browser can reproduce it bit for bit. Done in blocks of rows: the
        # 32-bit temporaries then need a few megabytes instead of 12 bytes per pixel.
        h, w = img.shape[:2]
        out = np.empty((h, w), dtype=np.uint8)
        for y0, y1 in _strips(h, w):
            block = img[y0:y1]
            acc = block[..., 0].astype(np.uint32)
            acc *= 4899
            acc += block[..., 1].astype(np.uint32) * np.uint32(9617)
            acc += block[..., 2].astype(np.uint32) * np.uint32(1868)
            acc += 8192
            acc >>= 14
            out[y0:y1] = acc
        return out
    raise ValueError(f"expected [H, W, 3] or [H, W], got shape {img.shape}")


# ---- step 3: letterbox --------------------------------------------------------------------


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def letterbox_box(h: int, w: int, height: int, width: int) -> tuple[int, int, int, int]:
    """Where an h x w image lands on the (height, width) canvas: (top, left, new_h, new_w)."""
    scale = min(height / h, width / w)
    new_h = min(max(_round_half_up(h * scale), 1), height)
    new_w = min(max(_round_half_up(w * scale), 1), width)
    return (height - new_h) // 2, (width - new_w) // 2, new_h, new_w


def letterbox(gray: np.ndarray, height: int, width: int, pad_value: int = 255) -> np.ndarray:
    """Resize a gray uint8 image to fit (height, width) keeping aspect ratio, padded with pad_value."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"expected gray uint8 [H, W], got shape {gray.shape} dtype {gray.dtype}")
    h, w = gray.shape
    scale = min(height / h, width / w)
    top, left, new_h, new_w = letterbox_box(h, w, height, width)
    if (new_h, new_w) != (h, w):
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)
    canvas = np.full((height, width), pad_value, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = gray
    return canvas


def is_blank(canvas: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """The blank rule of the contract (module docstring) on a letterboxed gray image.

    canvas: gray uint8 [height, width] from letterbox(). box: (top, left, new_h, new_w) from
    letterbox_box() for the same source size. True for a blank page, a failed capture, or a
    picture with almost no contrast.
    """
    top, left, new_h, new_w = box
    region = canvas[top : top + new_h, left : left + new_w]
    hist = np.bincount(region.reshape(-1), minlength=256)
    tail = (new_h * new_w) // BLANK_TAIL_DIVISOR
    lo = int(np.argmax(np.cumsum(hist) > tail))
    hi = 255 - int(np.argmax(np.cumsum(hist[::-1]) > tail))
    return (hi - lo) < BLANK_MAX_SPREAD


# ---- step 4: normalize --------------------------------------------------------------------


def to_tensor(gray: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Gray uint8 [H, W] to normalized float32 [1, H, W]."""
    x = gray.astype(np.float32) / 255.0
    x = (x - np.float32(spec.mean)) / np.float32(spec.std)
    return np.ascontiguousarray(x[None])


# ---- full pipeline ------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInput:
    """Everything the server needs about one prepared image."""

    tensor: np.ndarray  # [1, 1, height, width] float32, the model input
    gray: np.ndarray  # [height, width] uint8, the same picture before normalization
    box: tuple[int, int, int, int]  # (top, left, new_h, new_w) of the picture inside the canvas
    blank: bool  # result of the blank rule


def model_input(img: np.ndarray, spec: PreprocessSpec, rotate: int = 0) -> ModelInput:
    """RGB (or gray) uint8 image of any size to the model input, its gray picture, and the blank flag."""
    gray = to_gray(rotate_image(img, rotate))
    box = letterbox_box(gray.shape[0], gray.shape[1], spec.height, spec.width)
    canvas = letterbox(gray, spec.height, spec.width, spec.pad_value)
    return ModelInput(tensor=to_tensor(canvas, spec)[None], gray=canvas, box=box, blank=is_blank(canvas, box))


def model_input_from_bytes(data: bytes, spec: PreprocessSpec, rotate: int = 0) -> ModelInput:
    return model_input(decode_gray(data), spec, rotate)


def preprocess(img: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """RGB (or gray) uint8 image of any size to a model input batch [1, 1, height, width] float32."""
    return to_tensor(letterbox(to_gray(img), spec.height, spec.width, spec.pad_value), spec)[None]


def preprocess_bytes(data: bytes, spec: PreprocessSpec, rotate: int = 0) -> np.ndarray:
    return preprocess(rotate_image(decode_gray(data), rotate), spec)
