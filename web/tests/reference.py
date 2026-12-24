"""Reference outputs from ecgai/preprocess.py and ecgai/meta.py for the JavaScript parity tests.

Run from the repository root with the project interpreter. Four subcommands:

    .venv/bin/python web/tests/reference.py cases --out DIR [--seed 0] [--count 120]
        Random and hand-picked inputs with the Python results, read by preprocess_parity.mjs.

    .venv/bin/python web/tests/reference.py gray --out DIR [--rotate NAME ...] IMAGE [IMAGE ...]
        The letterboxed gray model input of each image file (full decode pipeline), written as
        raw uint8 [height * width] to DIR/<file name>.gray, plus DIR/decoded.json with a digest
        of the decoded gray image at native size and the result of the blank rule. For the
        files named with --rotate, also DIR/<file name>.rot90.gray, .rot180.gray and
        .rot270.gray (the model input after a clockwise rotation). Also DIR/exif/ with the
        hand-made EXIF files of exif_variants.py and DIR/exif_variants.json with the picture
        Python decodes from each. Read by e2e.mjs.

    .venv/bin/python web/tests/reference.py nan-model --out FILE
        A copy of the placeholder model.onnx that returns NaN for its first task, for the test
        of the error message in e2e.mjs (it changes the tensor "head.bias").

    .venv/bin/python web/tests/reference.py sinus-rule --out DIR
        One model folder per case of sinus_rule_metas() (DIR/<case>/model.onnx and
        model_meta.json) and DIR/cases.json with {"<case>": {"fires": bool}}: the placeholder
        model with metadata in which the rule "the new AF estimates apply only to sinus rhythm
        ECGs" fires or does not fire, whatever the picture. Read by e2e.mjs.

All four work on the PLACEHOLDER model of scripts/make_dummy_model.py and never read
web/model/, so the tests give the same result whatever model is shipped there. Every
subcommand takes --model-dir DIR, a directory that scripts/make_dummy_model.py --out DIR
has written. Without it the placeholder is generated into a temporary directory.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import struct
import sys
import tempfile
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exif_variants  # noqa: E402
from ecgai.meta import APPLIES_NOTE, RHYTHM_GATE_TASKS, SINUS_ONLY_TASKS, ModelMeta, risk_band, sigmoid  # noqa: E402
from ecgai.preprocess import (  # noqa: E402
    ROTATIONS,
    PreprocessSpec,
    decode_gray,
    decode_image,
    is_blank,
    jpeg_exif_orientation,
    letterbox,
    letterbox_box,
    model_input_from_bytes,
    png_exif_orientation,
    rotate_image,
    to_gray,
    to_tensor,
)
from ecgai.tasks import INPUT_CHECK_TASK  # noqa: E402


@contextlib.contextmanager
def placeholder_model(model_dir: Path | None) -> Iterator[Path]:
    """Yield a directory that holds the placeholder model.onnx and model_meta.json.

    model_dir: a directory written by scripts/make_dummy_model.py --out, or None to generate
    the placeholder into a temporary directory that is removed afterwards. web/model/ is never
    used: it may hold a real model, and these tests are written for the placeholder.
    """
    if model_dir is not None:
        for name in ("model.onnx", "model_meta.json"):
            if not (model_dir / name).is_file():
                raise SystemExit(f"{model_dir / name} not found. Write the placeholder with: scripts/make_dummy_model.py --out {model_dir}")
        yield model_dir
        return
    spec = importlib.util.spec_from_file_location("make_dummy_model", ROOT / "scripts" / "make_dummy_model.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    with tempfile.TemporaryDirectory(prefix="ecgai-placeholder-") as tmp:
        builder.build_dummy(tmp)
        yield Path(tmp)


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


def _thresholds(sens90: float, spec90: float) -> dict:
    return {
        "sens90": {"threshold": sens90, "sensitivity": 0.9, "specificity": 0.6},
        "spec90": {"threshold": spec90, "sensitivity": 0.7, "specificity": 0.9},
    }


def _band_cases() -> list[dict]:
    """risk_band for usual, inverted, equal and tiny thresholds, at and around both cuts.

    Probabilities that are not finite are written as the strings "nan", "inf" and "-inf"
    (JSON has no such numbers); the JavaScript side turns them back.
    """
    cases = []
    sets = [_thresholds(0.1, 0.4), _thresholds(0.4, 0.1), _thresholds(0.3, 0.3), _thresholds(0.00415, 0.01285), None]
    for thresholds in sets:
        cuts = sorted({thresholds[k]["threshold"] for k in ("sens90", "spec90")}) if thresholds else [0.5]
        probes = [0.0, 1.0, 0.25, "nan", "inf", "-inf", None]
        for c in cuts:
            probes += [c, float(np.nextafter(c, 0.0)), float(np.nextafter(c, 1.0))]
        for p in probes:
            value = float(p) if isinstance(p, str) else p
            cases.append({"p": p, "thresholds": thresholds, "band": risk_band(value, thresholds)})
    return cases


def _decode_special(value):
    """Turn the stand-ins "__nan__", "__inf__" and "__-inf__" inside a JSON value back into numbers."""
    if isinstance(value, dict):
        return {k: _decode_special(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_special(v) for v in value]
    return _SPECIAL.get(value, value) if isinstance(value, str) else value


def _malformed_band_cases() -> list[dict]:
    """risk_band for thresholds objects that are not well formed: the answer is always null.

    A threshold that is not a finite number is written as "__nan__", "__inf__" or "__-inf__";
    the JavaScript side turns these back (the string "0.1" stays a string: it is a case too).
    """
    good = _thresholds(0.1, 0.4)
    sets: list = []
    for point in ("sens90", "spec90"):
        for value in ("__nan__", "__inf__", "__-inf__", None, "0.1", True, [0.1], {}):
            changed = copy.deepcopy(good)
            changed[point]["threshold"] = value
            sets.append(changed)
        missing = copy.deepcopy(good)
        del missing[point]["threshold"]
        sets.append(missing)
        for entry in (None, 0.1, [0.1, 0.9, 0.6], "0.1"):
            sets.append({**good, point: entry})
        sets.append({k: v for k, v in good.items() if k != point})
    sets += [{}, [0.1, 0.4], "thresholds", 0.4, True]
    cases = []
    for thresholds in sets:
        for p in (0.05, 0.25, 0.9, "nan"):
            band = risk_band(float(p) if isinstance(p, str) else p, _decode_special(thresholds))
            assert band is None, (p, thresholds, band)
            cases.append({"p": p, "thresholds": thresholds, "band": band})
    return cases


_DELETE = "__delete__"
_SPECIAL = {"__nan__": float("nan"), "__inf__": float("inf"), "__-inf__": float("-inf")}


def _validation_cases(meta_dict: dict) -> list[dict]:
    """Changes to the shipped metadata, with whether ModelMeta accepts the result.

    Each change is {"path": [...], "value": ...}. The value "__delete__" removes the entry,
    "__nan__" and "__inf__" stand for the numbers JSON cannot carry. web/meta.js must accept and
    reject exactly the same files. The one check that only Python has (a task key that is not
    in the registry) is marked "python_only": web/meta.js must accept that file.
    A rejection must be a ValueError: any other exception fails this script.
    """
    tasks = meta_dict["tasks"]
    banded = next(i for i, t in enumerate(tasks) if t["thresholds"] and t["thresholds"]["test"])
    calibrated = next(i for i, t in enumerate(tasks) if t["trained"])
    untrained = next(i for i, t in enumerate(tasks) if not t["trained"])
    with_metrics = next(i for i, t in enumerate(tasks) if t["metrics"])
    condition = next(iter(tasks[with_metrics]["metrics"]))
    th = ["tasks", banded, "thresholds"]
    pre = ["preprocess"]
    python_only = [
        (["tasks", untrained, "key"], "not_a_task"),  # a string, but not a key of ecgai.tasks
    ]
    changes = [
        ([], None),  # the file as shipped
        *python_only,
        # Keys: unknown ones are refused, required ones must be there, the others have defaults.
        (["extra"], 1),
        *[([key], _DELETE) for key in ("model_name", "created_utc", "backbone", "preprocess", "tasks", "schema_version")],
        *[([key], _DELETE) for key in ("datasets", "notes", "disclaimer", "input_name", "output_name", "input_check")],
        (["tasks"], None),
        (["tasks"], {"omi": 1}),
        (["tasks"], "omi"),
        (["tasks", 0], None),
        (["tasks", 0], [1]),
        (["tasks", 0], "omi"),
        (["tasks", 0, "extra"], 1),
        *[(["tasks", untrained, key], _DELETE) for key in ("key", "name", "group", "kind", "description")],
        *[(["tasks", untrained, key], _DELETE) for key in ("trained", "calibration", "metrics", "thresholds", "train_sources")],
        (["tasks", calibrated, "trained"], _DELETE),
        (["tasks", untrained, "key"], 5),
        (["tasks", untrained, "key"], None),
        (["tasks", untrained, "key"], ""),
        (["tasks", untrained, "key"], ["omi"]),
        (["tasks", untrained, "trained"], None),
        (["tasks", untrained, "trained"], 0),
        (["tasks", calibrated, "trained"], 1),
        (["tasks", calibrated, "trained"], "true"),
        (["tasks", calibrated, "train_sources"], None),
        (["tasks", calibrated, "train_sources"], "ptbxl"),
        (["tasks", calibrated, "calibration"], [1.0, 0.0]),
        # No number that is not finite anywhere, also where nothing else looks.
        (["tasks", with_metrics, "metrics", condition, "auroc"], "__nan__"),
        (["tasks", with_metrics, "metrics", condition, "auroc"], None),
        (["datasets", 0, "n_train"], "__inf__"),
        (["notes"], "__-inf__"),
        # The preprocess block.
        (pre, None),
        (pre, [320, 448]),
        ([*pre, "extra"], 1),
        *[([*pre, "height"], v) for v in (0, -320, 320.5, "320", None, True, _DELETE, "__inf__", 1)],
        *[([*pre, "width"], v) for v in (0, 448.25, "448", None, _DELETE, 1)],
        *[([*pre, "mean"], v) for v in (None, "0.449", "__nan__", True, _DELETE, 0, -0.5)],
        *[([*pre, "std"], v) for v in (0, -0.226, None, "0.226", "__inf__", "__nan__", True, _DELETE, 1e-9)],
        *[([*pre, "pad_value"], v) for v in (_DELETE, 0, 256, -1, 1.5, None, "255", True)],
        *[([*pre, "channels"], v) for v in (_DELETE, 3, "1", None, True, 0)],
        *[([*pre, "letterbox"], v) for v in (_DELETE, False, None, 1, "true")],
        # Tasks, calibration, thresholds and the input check.
        (["schema_version"], 1),
        (["schema_version"], 3),
        (["tasks"], []),
        (["tasks", 1, "key"], tasks[0]["key"]),  # duplicate key
        (["tasks", calibrated, "calibration"], None),
        (["tasks", calibrated, "calibration", "a"], "1.0"),
        (["tasks", calibrated, "calibration", "b"], "__nan__"),
        (["tasks", calibrated, "calibration", "a"], _DELETE),
        (th, None),
        ([*th, "test"], None),
        ([*th, "test"], _DELETE),
        ([*th, "bands"], _DELETE),
        ([*th, "n_pos"], _DELETE),
        ([*th, "sens90", "threshold"], "__nan__"),
        ([*th, "spec90", "threshold"], "__inf__"),
        ([*th, "sens90", "threshold"], None),
        ([*th, "sens90", "threshold"], "0.1"),
        ([*th, "sens90", "threshold"], True),
        ([*th, "spec90", "sensitivity"], "__nan__"),
        ([*th, "spec90", "specificity"], _DELETE),
        ([*th, "sens90"], _DELETE),
        ([*th, "spec90"], [0.4, 0.7, 0.9]),
        ([*th, "n_pos"], -1),
        ([*th, "n_neg"], 1.5),
        ([*th, "bands", "high"], _DELETE),
        ([*th, "bands", "low", "n_pos"], 10**9),
        ([*th, "bands", "low", "n"], "__nan__"),
        ([*th, "bands"], [1, 2, 3]),
        ([*th, "test", "sens90", "sensitivity"], "__nan__"),
        ([*th, "test", "spec90"], _DELETE),
        ([*th, "test", "bands", "intermediate", "n"], "12"),
        ([*th, "test"], [1, 2]),
        ([*th, "test", "n_pos"], 2.5),
        (["input_check"], None),
        (["input_check", "task"], "omi"),
        (["input_check", "task"], _DELETE),
        (["input_check", "threshold"], 0),
        (["input_check", "threshold"], 1),
        (["input_check", "threshold"], 0.999),
        (["input_check", "threshold"], "__nan__"),
        (["input_check", "threshold"], "0.5"),
        (["input_check", "threshold"], _DELETE),
        (["input_check", "ecg_pass_rate"], 1.2),
        (["input_check", "ecg_pass_rate"], _DELETE),
        (["input_check", "non_ecg_reject_rate"], "__nan__"),
        (["input_check", "n_ecg"], -3),
        (["input_check", "n_non_ecg"], 2.5),
        (["input_check"], [1]),
    ]
    cases = []
    for path, value in changes:
        changed = copy.deepcopy(meta_dict)
        if path:
            node = changed
            for key in path[:-1]:
                node = node[key]
            if value == _DELETE:
                del node[path[-1]]
            else:
                node[path[-1]] = _SPECIAL.get(value, value) if isinstance(value, str) else value
        try:
            ModelMeta.from_dict(changed)
            ok = True
        except ValueError:
            ok = False
        case = {"path": path, "value": value, "ok": ok}
        if (path, value) in python_only:
            assert not ok, f"{path} = {value!r} should be refused by Python"
            case["python_only"] = True
        cases.append(case)
    return cases


def _exif_header_cases(out: Path) -> list[dict]:
    """The hand-made EXIF files of exif_variants.py, written to out/exif/, with their orientation.

    The Python header readers must give the number of the table; preprocess_parity.mjs then
    requires the same number from the JavaScript header readers.
    """
    folder = out / "exif"
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, data, orientation in exif_variants.variants():
        kind = "jpeg" if name.endswith(".jpg") else "png"
        got = jpeg_exif_orientation(data) if kind == "jpeg" else png_exif_orientation(data)
        assert got == orientation, f"{name}: the Python header reader gives {got}, the table says {orientation}"
        (folder / name).write_bytes(data)
        cases.append({"name": name, "format": kind, "orientation": orientation})
    return cases


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _png_with_exif(gray: np.ndarray, orientation: int, late: bool = False) -> bytes:
    """A gray PNG with an eXIf orientation chunk, placed before the image data or (late) after it."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[y].tobytes() for y in range(h))
    head = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    payload = exif.tobytes()
    if payload.startswith(b"Exif\x00\x00"):
        payload = payload[6:]  # the PNG chunk holds the TIFF block alone, without the JPEG marker text
    exif_chunk = _chunk(b"eXIf", payload)
    idat = _chunk(b"IDAT", zlib.compress(raw))
    return head + (idat + exif_chunk if late else exif_chunk + idat) + _chunk(b"IEND", b"")


# The cases of sinus_rule_metas(): what the two gate heads are set to, and whether the rule fires.
# "high", "intermediate" and "low" are bands of a gate head with thresholds; "no_bands" is a
# trained gate head without thresholds, and "untrained" a gate head that is not trained.
SINUS_RULE_CASES = {
    "afib": {"afib_flutter": "high", "paced": "low", "fires": True},
    "paced": {"afib_flutter": "low", "paced": "high", "fires": True},
    "sinus": {"afib_flutter": "low", "paced": "low", "fires": False},
    "intermediate": {"afib_flutter": "intermediate", "paced": "intermediate", "fires": False},
    "no_bands": {"afib_flutter": "no_bands", "paced": "no_bands", "fires": False},
    "untrained": {"afib_flutter": "untrained", "paced": "untrained", "fires": False},
}
# Platt offsets b that put a head with the borrowed cuts (about 0.09 and 0.56) into a band when
# the slope a is 0: sigmoid(5) = 0.993, sigmoid(-1) = 0.269, sigmoid(-5) = 0.007.
_GATE_OFFSET = {"high": 5.0, "intermediate": -1.0, "low": -5.0, "no_bands": 5.0}


def sinus_rule_metas(raw: dict) -> dict[str, dict]:
    """Changed copies of the placeholder metadata for the rule about sinus rhythm ECGs.

    raw: the content of the placeholder model_meta.json. In it the two AF risk heads
    (SINUS_ONLY_TASKS) are not trained and afib_flutter has no thresholds, so the rule of
    ecgai.meta.sinus_only_rule_fires can never fire. Every copy marks the AF risk heads as
    trained, with metrics and thresholds borrowed from the head "paced", and sets the gate
    heads (RHYTHM_GATE_TASKS) as SINUS_RULE_CASES says. A gate head gets the Platt slope a = 0,
    so its probability is the constant sigmoid(b) and its band does not depend on the picture
    or on the random weights of the placeholder. The first AF risk head is fixed in its high
    band the same way (a summary of the result would name it if it were not left out); the
    second one keeps the output of the model.
    Returns {case name: {"fires": bool, "meta": dict}}.
    """
    donor = next(t for t in raw["tasks"] if t["key"] == "paced")
    assert donor["trained"] and donor["thresholds"], "the placeholder head 'paced' has no thresholds to borrow"
    out = {}
    for name, case in SINUS_RULE_CASES.items():
        meta = copy.deepcopy(raw)
        for t in meta["tasks"]:
            if t["key"] in SINUS_ONLY_TASKS:
                t.update(
                    trained=True,
                    calibration={"a": 0.0, "b": _GATE_OFFSET["high"]} if t["key"] == SINUS_ONLY_TASKS[0] else {"a": 1.0, "b": 0.0},
                    metrics=copy.deepcopy(donor["metrics"]),
                    thresholds=copy.deepcopy(donor["thresholds"]),
                    train_sources=list(donor["train_sources"]),
                )
            elif t["key"] in RHYTHM_GATE_TASKS:
                state = case[t["key"]]
                if state == "untrained":
                    t.update(trained=False, calibration=None, metrics=None, thresholds=None, train_sources=[])
                    continue
                t.update(
                    trained=True,
                    calibration={"a": 0.0, "b": _GATE_OFFSET[state]},
                    metrics=copy.deepcopy(donor["metrics"]),
                    thresholds=None if state == "no_bands" else copy.deepcopy(donor["thresholds"]),
                    train_sources=list(donor["train_sources"]),
                )
        ModelMeta.from_dict(meta)  # the changed metadata must still be valid
        out[name] = {"fires": case["fires"], "meta": meta}
    return out


def _sinus_rule_cases(raw: dict, rng: np.random.Generator) -> dict:
    """The constants of the rule and predict_response for every case of sinus_rule_metas().

    Returns {"tasks", "gates", "note", "cases": [{"name", "fires", "meta", "logits", "blank",
    "response"}]}. preprocess_parity.mjs compares the constants with web/meta.js and the
    responses with predictResponse.
    """
    page = next((i for i, t in enumerate(raw["tasks"]) if t["key"] == INPUT_CHECK_TASK), None)
    cases = []
    for name, case in sinus_rule_metas(raw).items():
        meta = ModelMeta.from_dict(case["meta"])
        # The input check passing and failing: the rule reads the bands only, so it is the same.
        for page_logit in (4.0, -4.0):
            logits = (rng.standard_normal(len(meta.tasks)) * 2.0).astype(np.float32)
            if page is not None:
                logits[page] = page_logit
            response = meta.predict_response(logits, blank=False)
            rows = {p["key"]: p for p in response["predictions"]}
            for key in SINUS_ONLY_TASKS:  # the cases must say what their names promise
                assert rows[key]["applies"] is (not case["fires"]), (name, key)
                assert (rows[key].get("applies_note") == APPLIES_NOTE) is case["fires"], (name, key)
            assert all(p["applies"] for p in response["predictions"] if p["key"] not in SINUS_ONLY_TASKS), name
            cases.append(
                {"name": name, "fires": case["fires"], "meta": case["meta"], "logits": [float(v) for v in logits], "blank": False, "response": response}
            )
    return {"tasks": list(SINUS_ONLY_TASKS), "gates": list(RHYTHM_GATE_TASKS), "note": APPLIES_NOTE, "cases": cases}


def write_cases(out: Path, seed: int, count: int, model_dir: Path) -> None:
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
        # The same tag in a PNG (eXIf chunk), for the PNG header parser.
        (out / f"orient{o}.png").write_bytes(_png_with_exif(base, o))
        np.testing.assert_array_equal(decode_gray(_png_with_exif(base, o)), ref)  # Python applies it too
    # Orientation the contract ignores: an eXIf chunk after the image data, and XMP without EXIF.
    (out / "orient_late.png").write_bytes(_png_with_exif(base, 6, late=True))
    np.testing.assert_array_equal(decode_gray(_png_with_exif(base, 6, late=True)), base)
    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
    )
    jpg = io.BytesIO()
    Image.fromarray(base, "L").save(jpg, "JPEG", xmp=xmp)
    (out / "orient_xmp.jpg").write_bytes(jpg.getvalue())
    assert decode_gray(jpg.getvalue()).shape == base.shape  # not turned

    # User rotation: 0, 90, 180 and 270 degrees clockwise.
    rotations = []
    for degrees in ROTATIONS:
        turned = rotate_image(base, degrees)
        (out / f"rotate{degrees}.out").write_bytes(turned.tobytes())
        rotations.append({"degrees": degrees, "w": 7, "h": 5, "out_w": int(turned.shape[1]), "out_h": int(turned.shape[0])})

    # Blank rule: letterboxed pictures with little contrast, around both limits of the rule.
    blank = []

    def add_blank(gray: np.ndarray, th: int = 320, tw: int = 448) -> None:
        canvas = letterbox(gray, th, tw, 255)
        box = letterbox_box(gray.shape[0], gray.shape[1], th, tw)
        i = len(blank)
        (out / f"blank{i}.in").write_bytes(gray.tobytes())
        blank.append({"id": i, "w": int(gray.shape[1]), "h": int(gray.shape[0]), "height": th, "width": tw, "blank": bool(is_blank(canvas, box))})

    for w, h in [(448, 320), (896, 640), (300, 200), (4000, 500), (100, 400), (1, 1), (3, 2), (31, 33)]:
        level = int(rng.integers(20, 236))
        flat = np.full((h, w), level, np.uint8)
        add_blank(flat)
        for spread in (15, 16):
            two = flat.copy()
            two[:, ::2] = level + spread
            add_blank(two)
        for stray in (0.0005, 0.002):  # share of stray dark and bright pixels, below and above the 0.1% tail
            noisy = flat.copy().reshape(-1)
            n = int(round(noisy.size * stray))
            index = rng.permutation(noisy.size)[: 2 * n]
            noisy[index[:n]] = 0
            noisy[index[n:]] = 255
            add_blank(noisy.reshape(h, w))
    for kind in (0, 1, 2):
        add_blank(_content(rng, 640, 480, kind))
    for _ in range(12):  # low-contrast noise with a random spread around the limit
        w = int(np.exp(rng.uniform(0, np.log(1500))))
        h = int(np.exp(rng.uniform(0, np.log(1500))))
        lo = int(rng.integers(0, 200))
        add_blank(rng.integers(lo, lo + int(rng.integers(1, 40)), size=(max(h, 1), max(w, 1)), dtype=np.uint8))

    # Sigmoid: the reference values of ecgai.meta.sigmoid. Hand-picked values, then a few thousand
    # random ones from its own seeded generator: most where probabilities are neither 0 nor 1,
    # some far out in both tails.
    zs = [-800.0, -745.2, -40.0, -6.0, -1.5, -1e-9, 0.0, 1e-9, 0.3, 2.0, 6.0, 36.9, 40.0, 800.0] + [float(v) for v in rng.uniform(-12, 12, 40)]
    sigmoid_rng = np.random.default_rng([seed, 11])
    zs += [float(v) for v in sigmoid_rng.uniform(-12, 12, 3000)]
    zs += [float(v) for v in sigmoid_rng.uniform(-40, 40, 1000)]
    zs += [float(v) for v in sigmoid_rng.uniform(-750, 750, 500)]
    sigmoids = [{"z": z, "p": sigmoid(z)} for z in zs]

    # predict_response for random logits against the placeholder metadata (model_dir, never
    # web/model/), with the page check passing and failing and with the blank flag set and unset.
    meta_path = model_dir / "model_meta.json"
    responses = []
    meta = ModelMeta.load(meta_path)
    page = next((i for i, t in enumerate(meta.tasks) if t.key == INPUT_CHECK_TASK), None)
    for scale in (0.5, 2.0, 6.0, 40.0):
        for page_logit, blank_flag in ((4.0, False), (-4.0, False), (4.0, True), (-4.0, True)):
            logits = (rng.standard_normal(len(meta.tasks)) * scale).astype(np.float32)
            if page is not None:
                logits[page] = page_logit
            responses.append(
                {"logits": [float(v) for v in logits], "blank": blank_flag, "response": meta.predict_response(logits, blank=blank_flag)}
            )
    validation = _validation_cases(json.loads(meta_path.read_text()))
    # Its own seeded generator, so that the cases above stay the same.
    sinus_rule = _sinus_rule_cases(json.loads(meta_path.read_text()), np.random.default_rng([seed, 23]))

    (out / "cases.json").write_text(
        json.dumps(
            {
                "letterbox": cases,
                "tensors": tensors,
                "orient": orient,
                "exif_headers": _exif_header_cases(out),
                "rotations": rotations,
                "blank": blank,
                "bands": _band_cases(),
                "bands_malformed": _malformed_band_cases(),
                "sigmoid": sigmoids,
                "responses": responses,
                "sinus_rule": sinus_rule,
                "validation": validation,
            },
            allow_nan=False,
        )
    )


def _all_alpha_png() -> bytes:
    """A 256 x 256 RGBA PNG holding every (color, alpha) pair once."""
    c, a = np.meshgrid(np.arange(256), np.arange(256))
    rgba = np.stack([c, (c * 7 + a * 3) % 256, 255 - c, a], axis=-1).astype(np.uint8)
    png = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(png, "PNG")
    return png.getvalue()


def write_gray(out: Path, images: list[Path], rotate: list[str], model_dir: Path) -> None:
    """Model inputs (DIR/<name>.gray) and native-size decode digests (DIR/decoded.json).

    decoded.json maps each file name to the width, height, and SHA-256 of the decoded gray image
    at native resolution, before any resize, and to "blank", the result of the blank rule on
    the model input. It also covers two files written here: DIR/alpha_all.png (every color and
    alpha pair) and DIR/exif_late.png (an eXIf orientation chunk after the image data, which
    the contract ignores). For the file names in `rotate`, the model input after each
    clockwise rotation is written to DIR/<name>.rot<degrees>.gray.

    DIR/exif/ gets the hand-made EXIF files of exif_variants.py, and DIR/exif_variants.json a
    list of {"name", "type", "width", "height", "quadrants"}: the picture ecgai.preprocess
    decodes from each file (its size and the mean gray level of its four quadrants).

    The model input size comes from the metadata in model_dir (the placeholder model).
    """
    out.mkdir(parents=True, exist_ok=True)
    spec = ModelMeta.load(model_dir / "model_meta.json").spec
    (out / "alpha_all.png").write_bytes(_all_alpha_png())
    yy, xx = np.mgrid[0:60, 0:90]
    (out / "exif_late.png").write_bytes(_png_with_exif(((xx * 3 + yy * 5) % 256).astype(np.uint8), 6, late=True))
    decoded = {}
    for path in [*images, out / "alpha_all.png", out / "exif_late.png"]:
        data = path.read_bytes()
        native = decode_gray(data)
        prepared = model_input_from_bytes(data, spec)
        decoded[path.name] = {
            "width": int(native.shape[1]),
            "height": int(native.shape[0]),
            "sha256": hashlib.sha256(native.tobytes()).hexdigest(),
            "blank": bool(prepared.blank),
        }
        (out / f"{path.name}.gray").write_bytes(prepared.gray.tobytes())
        if path.name in rotate:
            for degrees in ROTATIONS[1:]:
                (out / f"{path.name}.rot{degrees}.gray").write_bytes(model_input_from_bytes(data, spec, degrees).gray.tobytes())
    (out / "decoded.json").write_text(json.dumps(decoded))

    folder = out / "exif"
    folder.mkdir(exist_ok=True)
    variants = []
    for name, data, orientation in exif_variants.variants():
        native = decode_gray(data)
        want = exif_variants.oriented(exif_variants.base_picture(), orientation)
        levels = exif_variants.quadrants(native)
        # Flat quadrants 60 levels apart: a few levels of JPEG loss cannot hide a wrong turn.
        assert native.shape == want.shape and all(abs(a - b) <= 6 for a, b in zip(levels, exif_variants.quadrants(want))), (
            f"{name}: ecgai.preprocess did not apply orientation {orientation}"
        )
        (folder / name).write_bytes(data)
        variants.append(
            {"name": name, "type": "image/jpeg" if name.endswith(".jpg") else "image/png", "width": int(native.shape[1]), "height": int(native.shape[0]), "quadrants": levels}
        )
    (out / "exif_variants.json").write_text(json.dumps(variants))


def write_nan_model(out: Path, model_dir: Path) -> None:
    """A copy of the placeholder model.onnx in model_dir whose first output is always NaN, for the error path tests."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(model_dir / "model.onnx")
    bias = next(t for t in model.graph.initializer if t.name == "head.bias")
    values = numpy_helper.to_array(bias).copy()
    values[0] = np.nan
    bias.CopyFrom(numpy_helper.from_array(values, "head.bias"))
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)


def write_sinus_rule_models(out: Path, model_dir: Path) -> None:
    """One model folder per case of sinus_rule_metas(): out/<case>/model.onnx and model_meta.json.

    model.onnx is the placeholder of model_dir, unchanged; only the metadata differs.
    out/cases.json lists {"<case>": {"fires": bool}}.
    """
    raw = json.loads((model_dir / "model_meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    listing = {}
    for name, case in sinus_rule_metas(raw).items():
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.onnx").write_bytes((model_dir / "model.onnx").read_bytes())
        (folder / "model_meta.json").write_text(json.dumps(case["meta"], indent=2, allow_nan=False))
        listing[name] = {"fires": case["fires"]}
    (out / "cases.json").write_text(json.dumps(listing))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_cases = sub.add_parser("cases")
    p_cases.add_argument("--out", type=Path, required=True)
    p_cases.add_argument("--seed", type=int, default=0)
    p_cases.add_argument("--count", type=int, default=120)
    p_gray = sub.add_parser("gray")
    p_gray.add_argument("--out", type=Path, required=True)
    p_gray.add_argument("--rotate", action="append", default=[], metavar="NAME", help="file name to write rotated model inputs for")
    p_gray.add_argument("images", type=Path, nargs="+")
    p_nan = sub.add_parser("nan-model")
    p_nan.add_argument("--out", type=Path, required=True)
    p_rule = sub.add_parser("sinus-rule")
    p_rule.add_argument("--out", type=Path, required=True)
    for p in (p_cases, p_gray, p_nan, p_rule):
        p.add_argument(
            "--model-dir",
            type=Path,
            default=None,
            help="directory with the placeholder model (scripts/make_dummy_model.py --out DIR); default: generate it into a temporary directory",
        )
    args = parser.parse_args()
    with placeholder_model(args.model_dir) as model_dir:
        if args.command == "cases":
            write_cases(args.out, args.seed, args.count, model_dir)
        elif args.command == "gray":
            write_gray(args.out, args.images, args.rotate, model_dir)
        elif args.command == "sinus-rule":
            write_sinus_rule_models(args.out, model_dir)
        else:
            write_nan_model(args.out, model_dir)


if __name__ == "__main__":
    main()
