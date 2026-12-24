"""Run an exported model on every image of a folder and print the input verdict and the top estimates.

    .venv/bin/python scripts/predict_folder.py FOLDER [--model-dir web/model] [--csv OUT.csv] [--rotate 0] [--top 5]

FOLDER holds pictures of ECG pages (PNG, JPEG, WebP, GIF or BMP; other files are skipped,
subfolders are not read). --model-dir is a folder with model.onnx and model_meta.json as written
by ecgai.train.export (default: web/model, the model the web app ships).

Every picture goes the way an upload goes through the server (ecgai.serve): the bytes are decoded
and preprocessed by ecgai.preprocess.model_input_from_bytes, the ONNX file runs in onnxruntime on
the CPU, and ecgai.meta.ModelMeta.predict_response turns the logits into the result. So the
numbers are the ones the page and the API show for the same file. The picture is only decoded,
never executed or written anywhere. A file over 15 MB or over 60 megapixels is refused, as the
server refuses it.

Printed per picture: whether the input is usable (not blank, and an ECG page according to the
input check), the probability the input check gives, and the --top estimates with the highest
probability (probability and risk band; an estimate that does not apply to this ECG, such as new
AF on an ECG read as atrial fibrillation, is marked). Estimates of a picture that is not usable
mean nothing; they are printed in brackets so a wrong verdict of the input check can be studied.

--csv OUT.csv also writes one row per picture: file, status ("ok" or why the file was not read),
usable, blank, ecg_page, ecg_page_probability, does_not_apply (the keys of the estimates that do
not apply to this ECG, joined by ";"), and for every shown head its probability and band
(columns KEY and KEY_band).

This is a tool for looking at what the model does with a set of pictures. It is not a medical
device; see the disclaimer in model_meta.json.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.meta import ModelMeta, parse_meta_json  # noqa: E402
from ecgai.preprocess import ROTATIONS, model_input_from_bytes  # noqa: E402
from ecgai.tasks import INPUT_CHECK_TASK  # noqa: E402

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
# The limits of the server (MAX_UPLOAD_BYTES and MAX_PIXELS in ecgai/serve/app.py).
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 60_000_000


def load_model(model_dir: str | Path, threads: int = 1) -> tuple[ModelMeta, ort.InferenceSession]:
    """The metadata and the ONNX session of an exported model, loaded as the server loads them.

    Raises FileNotFoundError when a file is missing and ValueError when the metadata breaks the
    contract or the model does not have the input and output the metadata names.
    """
    model_dir = Path(model_dir)
    meta_path, onnx_path = model_dir / "model_meta.json", model_dir / "model.onnx"
    for path in (meta_path, onnx_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Export a model, or create a placeholder with scripts/make_dummy_model.py.")
    meta = ModelMeta.from_dict(parse_meta_json(meta_path.read_bytes()))
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    session = ort.InferenceSession(onnx_path.read_bytes(), options, providers=["CPUExecutionProvider"])
    inputs, outputs = [i.name for i in session.get_inputs()], [o.name for o in session.get_outputs()]
    if meta.input_name not in inputs or meta.output_name not in outputs:
        raise ValueError(f"{onnx_path}: expected input {meta.input_name!r} and output {meta.output_name!r}, found inputs {inputs} and outputs {outputs}")
    return meta, session


def image_files(folder: str | Path) -> list[Path]:
    """The image files directly in a folder, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a folder")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def check_size(data: bytes) -> None:
    """Raise ValueError for a file the server would refuse for its size (bytes or pixels). Only the header is read."""
    if not data:
        raise ValueError("the file is empty")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"the file has {len(data) / 1e6:.1f} MB, the limit is {MAX_FILE_BYTES // (1024 * 1024)} MB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
    except Exception:
        raise ValueError("not a supported image") from None
    if width * height > MAX_PIXELS:
        raise ValueError(f"the image has {width} x {height} pixels, the limit is {MAX_PIXELS // 1_000_000} megapixels")


def predict_bytes(data: bytes, meta: ModelMeta, session: ort.InferenceSession, rotate: int = 0) -> dict:
    """Encoded image bytes to the result object of ModelMeta.predict_response.

    rotate turns the decoded picture clockwise by 0, 90, 180 or 270 degrees first, as the Rotate
    button of the page does. Raises ValueError for a file that cannot be used.
    """
    if rotate not in ROTATIONS:
        raise ValueError(f"rotate must be one of {ROTATIONS}")
    check_size(data)
    try:
        prepared = model_input_from_bytes(data, meta.spec, rotate)
    except Exception as exc:
        raise ValueError(f"the image could not be decoded ({type(exc).__name__})") from None
    (logits,) = session.run([meta.output_name], {meta.input_name: prepared.tensor})
    logits = np.asarray(logits, dtype=np.float32)[0]
    if not np.isfinite(logits).all():
        raise ValueError("the model returned values that are not numbers")
    return meta.predict_response(logits, blank=prepared.blank)


def shown_keys(meta: ModelMeta) -> list[str]:
    """Keys of the heads a result lists under "predictions": trained, not auxiliary, not the input check."""
    return [t.key for t in meta.tasks if t.trained and t.group != "aux" and t.key != INPUT_CHECK_TASK]


def csv_columns(meta: ModelMeta) -> list[str]:
    columns = ["file", "status", "usable", "blank", "ecg_page", "ecg_page_probability", "does_not_apply"]
    for key in shown_keys(meta):
        columns += [key, f"{key}_band"]
    return columns


def csv_row(name: str, response: dict | None, status: str = "ok") -> dict:
    """One CSV row (csv_columns) for a file: its result, or only the status when it was not read."""
    row: dict = {"file": name, "status": status}
    if response is None:
        return row
    row.update({k: response["input"].get(k) for k in ("usable", "blank", "ecg_page", "ecg_page_probability")})
    row["does_not_apply"] = ";".join(p["key"] for p in response["predictions"] if p.get("applies") is False)
    for p in response["predictions"]:
        row[p["key"]] = f"{p['probability']:.6f}"
        row[f"{p['key']}_band"] = p["band"] or ""
    return row


def summary_line(name: str, response: dict, top: int = 5) -> str:
    """One printed line for a picture: the input verdict and the `top` estimates with the highest probability."""
    status = response["input"]
    page = status.get("ecg_page_probability")
    verdict = "blank" if status.get("blank") else ("usable" if status.get("usable") else "not an ECG page")
    head = f"{name[:48]:<48} {verdict:<15} page p {'n/a' if page is None else f'{page:.3f}'}"
    best = sorted(response["predictions"], key=lambda p: -p["probability"])[: max(0, int(top))]
    parts = []
    for p in best:
        text = f"{p['key']} {100 * p['probability']:.0f}%" + (f" {p['band']}" if p["band"] else "")
        parts.append(text + (" (does not apply)" if p.get("applies") is False else ""))
    estimates = ", ".join(parts)
    return f"{head} | " + (estimates if status.get("usable") else f"[{estimates}]")


def run(folder: str | Path, model_dir: str | Path = "web/model", csv_path: str | Path | None = None, rotate: int = 0, top: int = 5, threads: int = 1, out=print) -> list[dict]:
    """Predict every image of the folder, print one line each, and return the CSV rows."""
    meta, session = load_model(model_dir, threads)
    files = image_files(folder)
    out(f"model: {meta.model_name} ({model_dir}), {len(files)} image file(s) in {folder}" + (f", turned by {rotate} degrees" if rotate else ""))
    rows = []
    for path in files:
        try:
            response = predict_bytes(path.read_bytes(), meta, session, rotate)
        except (ValueError, OSError) as exc:
            out(f"{path.name[:48]:<48} not read: {exc}")
            rows.append(csv_row(path.name, None, f"not read: {exc}"))
            continue
        out(summary_line(path.name, response, top))
        rows.append(csv_row(path.name, response))
    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_columns(meta), restval="", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        out(f"wrote {csv_path} ({len(rows)} rows)")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", metavar="FOLDER", type=Path, help="folder with the pictures")
    ap.add_argument("--model-dir", metavar="MODEL_DIR", type=Path, default=Path("web/model"), help="folder with model.onnx and model_meta.json (default: web/model)")
    ap.add_argument("--csv", metavar="OUT", type=Path, default=None, help="also write one row per picture to this CSV file")
    ap.add_argument("--rotate", type=int, default=0, choices=ROTATIONS, help="turn every picture clockwise by this many degrees first (default: 0)")
    ap.add_argument("--top", type=int, default=5, help="estimates printed per picture (default: 5)")
    ap.add_argument("--threads", type=int, default=1, help="onnxruntime CPU threads (default: 1)")
    args = ap.parse_args(argv)
    try:
        rows = run(args.folder, args.model_dir, args.csv, args.rotate, args.top, args.threads)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not rows:
        print(f"no image files ({', '.join(IMAGE_SUFFIXES)}) in {args.folder}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
