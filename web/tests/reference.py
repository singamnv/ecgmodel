"""Reference outputs from ecgai/preprocess.py and ecgai/meta.py for the JavaScript parity tests.

Run from the repository root with the project interpreter. Two subcommands:

    .venv/bin/python web/tests/reference.py cases --out DIR [--seed 0] [--count 120]
        Random and hand-picked inputs with the Python results, read by preprocess_parity.mjs.

    .venv/bin/python web/tests/reference.py gray --out DIR IMAGE [IMAGE ...]
        The letterboxed gray model input of each image file (full decode pipeline), written as
        raw uint8 [height * width] to DIR/<file name>.gray, plus DIR/decoded.json with a digest
        of the decoded gray image at native size. Read by e2e.mjs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ecgai.meta import ModelMeta  # noqa: E402
from ecgai.preprocess import PreprocessSpec, decode_image, letterbox, preprocess_bytes, to_gray, to_tensor  # noqa: E402

# (width, height) pairs that hit every branch of the resize code for the default 448 x 320 target.
FIXED_SIZES = [
    (448, 320),  # no resize
    (896, 640),  # exactly 2x: OpenCV's (a + b + c + d + 2) >> 2 path
    (1344, 960),  # exactly 3x: integer-scale path with float rounding
    (1792, 1280),  # exactly 4x
    (2240, 1600),  # exactly 5x
    (1344, 900),  # integer scale on one axis only
    (896, 600),
    (449, 321), (447, 319), (448, 319), (449, 320), (448, 321), (450, 320),
    (1, 1), (2, 1), (1, 2), (3, 2), (1, 500), (500, 1), (7, 5), (14, 10),
    (300, 200), (224, 160), (100, 400), (400, 100), (447, 10), (10, 319),
    (4000, 30), (30, 4000), (3000, 2200), (2200, 3000), (4032, 3024), (1170, 2532),
    (1024, 768), (1920, 1080), (2550, 3300), (640, 480), (800, 600), (449, 1), (1, 321),
]
OTHER_SPECS = [(224, 224), (384, 512), (512, 384), (64, 96), (1, 1), (333, 77)]


def _content(rng: np.random.Generator, w: int, h: int, kind: int) -> np.ndarray:
    """Gray uint8 [h, w] test content: noise, gradient, or an ECG-like line drawing."""
    if kind == 0:
        return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    if kind == 1:
        yy, xx = np.mgrid[0:h, 0:w]
        return ((xx * 3 + yy * 5 + rng.integers(0, 256)) % 256).astype(np.uint8)
    img = np.full((h, w), 255, np.uint8)
    img[:, :: max(2, w // 40)] = 200
    img[:: max(2, h // 30), :] = 200
    x = np.arange(w)
    y = (h / 2 + (h / 4) * np.sin(x / max(w, 1) * 40) * (rng.random(w) > 0.02)).astype(int).clip(0, h - 1)
    img[y, x] = 0
    return img


def write_cases(out: Path, seed: int, count: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cases = []

    def add_letterbox(w: int, h: int, th: int, tw: int, kind: int, pad: int = 255) -> None:
        gray = _content(rng, w, h, kind)
        ref = letterbox(gray, th, tw, pad)
        i = len(cases)
        (out / f"lb{i}.in").write_bytes(gray.tobytes())
        (out / f"lb{i}.out").write_bytes(ref.tobytes())
        cases.append({"id": i, "w": w, "h": h, "height": th, "width": tw, "pad_value": pad, "kind": kind})

    for w, h in FIXED_SIZES:
        add_letterbox(w, h, 320, 448, 0)
    for _ in range(count):
        # Log-uniform sizes from 1 to about 3000 so both tiny and large images are covered.
        w = int(np.exp(rng.uniform(0, np.log(3000))))
        h = int(np.exp(rng.uniform(0, np.log(3000))))
        add_letterbox(max(w, 1), max(h, 1), 320, 448, int(rng.integers(0, 3)))
    for th, tw in OTHER_SPECS:
        for _ in range(4):
            w = int(np.exp(rng.uniform(0, np.log(1500))))
            h = int(np.exp(rng.uniform(0, np.log(1500))))
            add_letterbox(max(w, 1), max(h, 1), th, tw, int(rng.integers(0, 3)), pad=int(rng.integers(0, 256)))

    # Normalization table: every gray value through to_tensor, compared bit for bit.
    specs = [PreprocessSpec(), PreprocessSpec(mean=0.5, std=0.25), PreprocessSpec(mean=0.123, std=0.987)]
    tensors = []
    for k, spec in enumerate(specs):
        x = to_tensor(np.arange(256, dtype=np.uint8).reshape(16, 16), spec)
        (out / f"tensor{k}.f32").write_bytes(x.astype("<f4").tobytes())
        tensors.append({"id": k, "mean": spec.mean, "std": spec.std})

    # Alpha compositing and luminance: every (color, alpha) pair through the real PNG decode path.
    c, a = np.meshgrid(np.arange(256), np.arange(256))
    rgba = np.stack([c, (c * 7 + a * 3) % 256, 255 - c, a], axis=-1).astype(np.uint8)
    png = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(png, "PNG")
    (out / "alpha.rgba").write_bytes(rgba.tobytes())
    (out / "alpha.gray").write_bytes(to_gray(decode_image(png.getvalue())).tobytes())
    opaque = rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    opaque[..., 3] = 255
    (out / "opaque.rgba").write_bytes(opaque.tobytes())
    (out / "opaque.gray").write_bytes(to_gray(np.ascontiguousarray(opaque[..., :3])).tobytes())

    # EXIF orientation: the JPEG header parser and the eight transforms.
    base = rng.integers(0, 256, size=(5, 7), dtype=np.uint8)
    (out / "orient.in").write_bytes(base.tobytes())
    orient = []
    for o in range(1, 9):
        exif = Image.Exif()
        exif[0x0112] = o
        jpg = io.BytesIO()
        Image.fromarray(base, "L").save(jpg, "JPEG", exif=exif)
        (out / f"orient{o}.jpg").write_bytes(jpg.getvalue())
        # Transform the raw array, not the lossy JPEG, by giving PIL a lossless image with the same tag.
        tagged = Image.fromarray(base, "L")
        tagged.getexif()[0x0112] = o
        ref = np.asarray(ImageOps.exif_transpose(tagged))
        (out / f"orient{o}.out").write_bytes(ref.tobytes())
        orient.append({"orientation": o, "w": 7, "h": 5, "out_w": int(ref.shape[1]), "out_h": int(ref.shape[0])})

    # predict_response for random logits against the shipped model metadata.
    meta_path = ROOT / "web" / "model" / "model_meta.json"
    responses = []
    if meta_path.exists():
        meta = ModelMeta.load(meta_path)
        for scale in (0.5, 2.0, 6.0, 40.0):
            logits = (rng.standard_normal(len(meta.tasks)) * scale).astype(np.float32)
            responses.append({"logits": [float(v) for v in logits], "response": meta.predict_response(logits)})

    (out / "cases.json").write_text(
        json.dumps({"letterbox": cases, "tensors": tensors, "orient": orient, "responses": responses}, allow_nan=False)
    )


def _all_alpha_png() -> bytes:
    """A 256 x 256 RGBA PNG holding every (color, alpha) pair once."""
    c, a = np.meshgrid(np.arange(256), np.arange(256))
    rgba = np.stack([c, (c * 7 + a * 3) % 256, 255 - c, a], axis=-1).astype(np.uint8)
    png = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(png, "PNG")
    return png.getvalue()


def write_gray(out: Path, images: list[Path]) -> None:
    """Model inputs (DIR/<name>.gray) and native-size decode digests (DIR/decoded.json).

    decoded.json maps each file name to the width, height, and SHA-256 of to_gray(decode_image())
    at native resolution, before any resize. It also covers DIR/alpha_all.png, written here.
    """
    out.mkdir(parents=True, exist_ok=True)
    spec = ModelMeta.load(ROOT / "web" / "model" / "model_meta.json").spec
    (out / "alpha_all.png").write_bytes(_all_alpha_png())
    decoded = {}
    for path in [*images, out / "alpha_all.png"]:
        data = path.read_bytes()
        native = to_gray(decode_image(data))
        decoded[path.name] = {
            "width": int(native.shape[1]),
            "height": int(native.shape[0]),
            "sha256": hashlib.sha256(native.tobytes()).hexdigest(),
        }
        x = preprocess_bytes(data, spec)[0, 0]
        gray = np.rint((x.astype(np.float64) * spec.std + spec.mean) * 255.0).astype(np.uint8)
        (out / f"{path.name}.gray").write_bytes(gray.tobytes())
    (out / "decoded.json").write_text(json.dumps(decoded))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_cases = sub.add_parser("cases")
    p_cases.add_argument("--out", type=Path, required=True)
    p_cases.add_argument("--seed", type=int, default=0)
    p_cases.add_argument("--count", type=int, default=120)
    p_gray = sub.add_parser("gray")
    p_gray.add_argument("--out", type=Path, required=True)
    p_gray.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "cases":
        write_cases(args.out, args.seed, args.count)
    else:
        write_gray(args.out, args.images)


if __name__ == "__main__":
    main()
