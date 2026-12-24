"""Image preprocessing shared by training, the Python server, and the browser app.

The browser implementation in web/preprocess.js mirrors this file step by step. If you change
anything here, change it there too and rerun the parity test (web/tests/e2e.mjs).

Pipeline (the "preprocess contract"):
  1. Decode to RGB uint8. Transparent pixels are composited on white. EXIF orientation is applied.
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
"""
from __future__ import annotations

import io
import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

# Mean and std of ImageNet averaged over RGB, so ImageNet-pretrained backbones adapted to one
# input channel (timm in_chans=1 sums the first conv over RGB) see familiar statistics.
GRAY_MEAN = 0.449
GRAY_STD = 0.226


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


def decode_image(data: bytes) -> np.ndarray:
    """Decode encoded image bytes to an RGB uint8 array [H, W, 3]."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB uint8 [H, W, 3] (or already-gray [H, W]) to gray uint8 [H, W]."""
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {img.dtype}")
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        # Explicit integer arithmetic (not cv2.cvtColor, whose rounding differs between OpenCV
        # builds) so the browser can reproduce it bit for bit.
        x = img.astype(np.uint32)
        gray = (x[..., 0] * 4899 + x[..., 1] * 9617 + x[..., 2] * 1868 + 8192) >> 14
        return gray.astype(np.uint8)
    raise ValueError(f"expected [H, W, 3] or [H, W], got shape {img.shape}")


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def letterbox(gray: np.ndarray, height: int, width: int, pad_value: int = 255) -> np.ndarray:
    """Resize a gray uint8 image to fit (height, width) keeping aspect ratio, padded with pad_value."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"expected gray uint8 [H, W], got shape {gray.shape} dtype {gray.dtype}")
    h, w = gray.shape
    scale = min(height / h, width / w)
    new_h = min(max(_round_half_up(h * scale), 1), height)
    new_w = min(max(_round_half_up(w * scale), 1), width)
    if (new_h, new_w) != (h, w):
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)
    canvas = np.full((height, width), pad_value, dtype=np.uint8)
    top = (height - new_h) // 2
    left = (width - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = gray
    return canvas


def to_tensor(gray: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Gray uint8 [H, W] to normalized float32 [1, H, W]."""
    x = gray.astype(np.float32) / 255.0
    x = (x - np.float32(spec.mean)) / np.float32(spec.std)
    return np.ascontiguousarray(x[None])


def preprocess(img: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """RGB (or gray) uint8 image of any size to a model input batch [1, 1, height, width] float32."""
    return to_tensor(letterbox(to_gray(img), spec.height, spec.width, spec.pad_value), spec)[None]


def preprocess_bytes(data: bytes, spec: PreprocessSpec) -> np.ndarray:
    return preprocess(decode_image(data), spec)
