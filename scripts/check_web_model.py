"""Check an exported model in the web app: Python, the server and the page in a browser must agree.

    .venv/bin/python scripts/check_web_model.py [MODEL_DIR] [--export-report FILE] [--keep DIR] [--skip-browser]

MODEL_DIR holds model.onnx and model_meta.json (default: web/model). Run this after every
export, before the model goes online. The end-to-end test of the web app (web/tests/e2e.mjs)
always uses a placeholder model, so this script is the check of the real one.

What it does

0. It checks that model.onnx and model_meta.json come from the same export, by their SHA-256
   in export_report.json (the one next to the model, or the file named with --export-report).
   All three paths below read the same two files, so they would agree with each other even
   if the metadata belonged to another model. Without a report this is said and not checked.
   The placeholder model of scripts/make_dummy_model.py is refused unless --allow-placeholder
   is given.
1. It draws a fixed set of pictures into a temporary folder: 13 ECGs of the PTB-XL test split
   (normal, atrial fibrillation, left and right bundle branch block, myocardial infarction, left
   ventricular hypertrophy, paced rhythm), each as a clean page, a simulated photo and a page in a varied
   layout, and one picture of every kind that is not a 12-lead ECG page
   (ecgai.render.render_non_ecg). 56 pictures, the same ones on every run. The sample
   ECGs of the page (web/samples) are added when they are there.
2. Every picture goes through three paths:
     Python    ecgai.preprocess, onnxruntime and ecgai.meta, called directly
     server    POST /api/predict of ecgai.serve, started here with MODEL_DIR
     browser   the page in Chromium, in browser mode: the picture is dropped or pasted, the
               model runs in the browser, and the result is read from the page
               (web/tests/real_model.mjs)
   Required: the same input verdict on all three (blank, ECG page or not, usable), the same
   probability for every trained head within 0.001, and the same rows marked as not
   applicable ("applies" in the result object: the new AF estimates do not apply when a
   rhythm head reads the ECG as atrial fibrillation, flutter or paced rhythm, see
   ecgai/meta.py). The page must also show what the result says: numbers for a usable
   picture, the note and no numbers otherwise, and for a row that does not apply no number,
   no band and no bar, with the text that says why.
3. It reports, without requiring anything: how many ECG pages pass the input check and how
   many of the other pictures are turned away, next to the rates in model_meta.json; how many
   of the clean ECG pages the input check turns away when they are turned by 90, 180 and 270
   degrees; for every head the page shows, the mean probability on the ECGs that the
   cardiologist labeled positive and on those labeled negative; and what the model says about
   each sample ECG of the page. These numbers come from about 50 pictures. They show whether
   the model behaves sensibly in the app; they are not a measurement of its quality.

Exit code: 0 when the three paths agree, 1 when they do not (or the model cannot be loaded),
2 when the check could not run (no signal store, no Node, no Playwright).

Needs the PTB-XL signal store (data/processed/ptbxl, written by ecgai.data.ptbxl), and Node
with Playwright and Chromium for the browser path. Nothing here depends on the model
architecture or on its name: everything is read from model_meta.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.meta import ModelMeta  # noqa: E402
from ecgai.preprocess import ROTATIONS, model_input_from_bytes  # noqa: E402
from ecgai.render import NON_ECG_KINDS, render_non_ecg, render_training_image  # noqa: E402

TOLERANCE = 1e-3  # largest allowed difference of a probability between two paths
SEED = 7
# Which ECGs are drawn: (label in the manifest, how many). One ECG counts for one label only.
PLAN = (("normal_ecg", 3), ("afib_flutter", 2), ("lbbb", 2), ("rbbb", 2), ("mi_any", 2), ("lvh", 1), ("paced", 1))
# Page styles of ecgai.render, with the words used in the report and the file format.
PROFILES = (("clean", "clean page", "png"), ("eval_photo", "simulated photo", "jpg"), ("eval_varied", "varied page", "png"))
NON_ECG_PROFILES = ("clean", "eval_photo")
MIME = {"png": "image/png", "jpg": "image/jpeg"}
EXIT_DISAGREE, EXIT_CANNOT_RUN = 1, 2
PLACEHOLDER_NAME = "dummy-untrained"  # the model name that scripts/make_dummy_model.py writes
NOT_SHOWN_START = "Not shown. "  # how the page starts the text of a row that does not apply (web/app.js NOT_SHOWN_NOTE)


class CannotRun(Exception):
    """The check could not be carried out (exit code 2)."""


class Disagree(Exception):
    """The model cannot be used as it is (exit code 1)."""


# ---------------------------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------------------------


def load_store(store: Path) -> tuple[list[dict], np.ndarray]:
    """The manifest rows of the test split and the signals [N, 12, 2500] int16 microvolts (memory mapped)."""
    manifest, signals = store / "manifest.csv", store / "signals.npy"
    if not manifest.is_file() or not signals.is_file():
        raise CannotRun(
            f"The PTB-XL signal store is not on this disk: {manifest} and {signals} are needed.\n"
            "The check draws its pictures from PTB-XL test ECGs. Build the store with ecgai.data.ptbxl (see README.md), or pass its place with --store."
        )
    with open(manifest, newline="") as f:
        rows = [row for row in csv.DictReader(f) if row.get("split") == "test"]
    if not rows:
        raise CannotRun(f"{manifest} has no ECG in the test split.")
    return rows, np.load(signals, mmap_mode="r")


def label(row: dict, key: str) -> float | None:
    """The label of one ECG for one head: 1.0, 0.0, or None when the manifest has none."""
    value = row.get(f"y_{key}", "")
    return float(value) if value not in ("", None) else None


def choose_ecgs(rows: list[dict], seed: int) -> list[dict]:
    """The ECGs of PLAN, the same for the same store and seed. Adds row["finding"]."""
    findings = [c[2:] for c in rows[0] if c.startswith("y_") and not c.startswith("y_aux_")]
    chosen: list[dict] = []
    taken: set[str] = set()
    for finding, count in PLAN:
        if finding not in findings:
            print(f"note: the manifest has no label {finding}; no ECG is drawn for it")
            continue
        positive = sorted((r for r in rows if label(r, finding) == 1.0 and r["ecg_uid"] not in taken), key=lambda r: r["ecg_uid"])
        # Prefer ECGs with this finding alone, so that the table below is easy to read.
        alone = [r for r in positive if all(label(r, other) != 1.0 for other in findings if other != finding)]
        pool = alone if len(alone) >= count else positive
        if not pool:
            print(f"note: no test ECG is labeled {finding}; no ECG is drawn for it")
            continue
        rng = np.random.default_rng([seed, zlib.crc32(finding.encode())])
        for i in sorted(rng.choice(len(pool), size=min(count, len(pool)), replace=False)):
            row = dict(pool[int(i)], finding=finding)
            chosen.append(row)
            taken.add(row["ecg_uid"])
    if len(chosen) < 4:
        raise CannotRun(f"Only {len(chosen)} suitable test ECGs were found in the store; the check needs at least 4.")
    return chosen


def encode(img: np.ndarray, ext: str) -> bytes:
    buf = io.BytesIO()
    if ext == "png":
        Image.fromarray(img).save(buf, "PNG")
    else:
        Image.fromarray(img).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def draw_pictures(ecgs: list[dict], signals: np.ndarray, out: Path, min_long_side: int, seed: int, samples_dir: Path | None) -> list[dict]:
    """Write the pictures and pictures.json into `out`. Returns one dict per picture.

    picture["group"] is "ecg" (a drawn page of a test ECG), "other" (not a 12-lead ECG page) or
    "sample" (a sample ECG of the page, copied from samples_dir).
    """
    pictures = []
    for n, row in enumerate(ecgs):
        sig_mv = np.asarray(signals[int(row["sig_index"])], dtype=np.float32) / 1000.0  # microvolts to millivolts
        uid = re.sub(r"[^A-Za-z0-9]+", "_", row["ecg_uid"])
        for p, (profile, style, ext) in enumerate(PROFILES):
            img = render_training_image(sig_mv, np.random.default_rng([seed, n, p]), profile, min_long_side=min_long_side)
            name = f"ecg_{uid}_{profile}.{ext}"
            (out / name).write_bytes(encode(img, ext))
            pictures.append({"file": name, "group": "ecg", "ecg": n, "ecg_uid": row["ecg_uid"], "profile": profile, "style": style, "width": int(img.shape[1]), "height": int(img.shape[0])})
    for k, kind in enumerate(NON_ECG_KINDS):
        profile = NON_ECG_PROFILES[k % len(NON_ECG_PROFILES)]
        sig_mv = np.asarray(signals[int(ecgs[k % len(ecgs)]["sig_index"])], dtype=np.float32) / 1000.0
        gray = render_non_ecg(np.random.default_rng([seed, 1000 + k]), profile, min_long_side=min_long_side, sig_mv=sig_mv, kind=kind)
        name = f"other_{k:02d}_{kind}.png"
        (out / name).write_bytes(encode(gray, "png"))
        pictures.append({"file": name, "group": "other", "kind": kind, "profile": profile, "style": dict((a, b) for a, b, _ in PROFILES)[profile], "width": int(gray.shape[1]), "height": int(gray.shape[0])})
    index = samples_dir / "samples.json" if samples_dir else None
    if index and index.is_file():
        for sample in json.loads(index.read_text()).get("samples", []):
            source = samples_dir / str(sample.get("file", ""))
            if source.is_file() and source.suffix.lstrip(".") in MIME:
                name = f"sample_{source.name}"
                shutil.copyfile(source, out / name)
                pictures.append({"file": name, "group": "sample", "sample": sample})
    (out / "pictures.json").write_text(json.dumps({"pictures": pictures}, indent=1) + "\n")
    return pictures


# ---------------------------------------------------------------------------------------------
# The three paths
# ---------------------------------------------------------------------------------------------


def fnv1a_32(data: bytes) -> str:
    """32-bit FNV-1a hash as 8 hex digits: the hash of the model input picture that the server and the page report."""
    h = 0x811C9DC5
    for byte in data:
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def summary(response: dict) -> dict:
    """The parts of a result object that are compared.

    "applies" is false for a row whose estimate does not apply to the ECG (ecgai/meta.py), and
    None when the path did not send the field at all.
    """
    return {
        "input": response["input"],
        "predictions": [{"key": p["key"], "probability": p["probability"], "band": p.get("band"), "applies": p.get("applies")} for p in response["predictions"]],
    }


def not_applicable(result: dict) -> list[str]:
    """Keys of the rows that do not apply to the ECG, in the order of the result."""
    return [p["key"] for p in result["predictions"] if p.get("applies") is False]


def open_session(model_dir: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # a small job; leave the other cores alone
    try:
        # From bytes, as the server and the page load it: a model with a separate weights file must fail here.
        return ort.InferenceSession((model_dir / "model.onnx").read_bytes(), options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise Disagree(f"{model_dir / 'model.onnx'} could not be loaded as a single file: {str(exc)[:300]}") from exc


def run_python(model_dir: Path, meta: ModelMeta, pictures: list[dict], folder: Path) -> list[dict]:
    session = open_session(model_dir)
    results = []
    for picture in pictures:
        prepared = model_input_from_bytes((folder / picture["file"]).read_bytes(), meta.spec)
        try:
            (logits,) = session.run([meta.output_name], {meta.input_name: prepared.tensor})
        except Exception as exc:
            raise Disagree(f"model.onnx does not run on the input that model_meta.json describes: {str(exc)[:300]}") from exc
        logits = np.asarray(logits, dtype=np.float32)[0]
        if logits.shape[0] != len(meta.tasks):
            raise Disagree(f"model.onnx returns {logits.shape[0]} values, model_meta.json lists {len(meta.tasks)} heads")
        if not np.isfinite(logits).all():
            results.append({"error": "the model returned a value that is not a finite number"})
            continue
        results.append({"error": None, "logits": [float(v) for v in logits], "inputHash": fnv1a_32(prepared.gray.tobytes()), **summary(meta.predict_response(logits, blank=prepared.blank))})
    return results


def run_turned(model_dir: Path, meta: ModelMeta, pictures: list[dict], folder: Path) -> dict | None:
    """The clean ECG pages turned by 90, 180 and 270 degrees clockwise, through the Python path.

    A turned page is not what the model was built for, so the input check should turn it away.
    Returns {"pages": N, "turned_away": {"90": n, "180": n, "270": n}, "passed": [[file, degrees], ...]},
    or None when the model has no trained input check. Reported only: nothing is required.
    """
    check = meta.input_check
    if not check or not any(t.key == check.get("task") and t.trained for t in meta.tasks):
        return None
    session = open_session(model_dir)
    pages = [p for p in pictures if p["group"] == "ecg" and p["profile"] == PROFILES[0][0]]
    out = {"pages": len(pages), "turned_away": {}, "passed": []}
    for degrees in [d for d in ROTATIONS if d]:
        away = 0
        for picture in pages:
            prepared = model_input_from_bytes((folder / picture["file"]).read_bytes(), meta.spec, degrees)
            (logits,) = session.run([meta.output_name], {meta.input_name: prepared.tensor})
            logits = np.asarray(logits, dtype=np.float32)[0]
            usable = bool(np.isfinite(logits).all()) and meta.predict_response(logits, blank=prepared.blank)["input"]["usable"]
            away += not usable
            if usable:
                out["passed"].append([picture["file"], degrees])
        out["turned_away"][str(degrees)] = away
    return out


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the server is local: never through a proxy


def http_get(url: str, timeout: float = 10.0) -> bytes:
    with _OPENER.open(url, timeout=timeout) as r:
        return r.read()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_server(model_dir: Path, log_path: Path, timeout: float = 300.0) -> tuple[subprocess.Popen, str]:
    """Start ecgai.serve with the model and wait until it answers. Returns (process, base URL)."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "ecgai.serve", "--host", "127.0.0.1", "--port", str(port), "--model-dir", str(model_dir), "--web-dir", str(ROOT / "web"), "--no-access-log"]
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace").strip().splitlines()[-6:]
            raise Disagree("The server does not start with this model:\n  " + "\n  ".join(tail))
        try:
            http_get(f"{base}/api/health", timeout=2.0)
            return proc, base
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    stop_server(proc)
    raise CannotRun(f"The server did not answer within {timeout:.0f} seconds.")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_server(base: str, pictures: list[dict], folder: Path) -> list[dict]:
    results = []
    for picture in pictures:
        name = picture["file"]
        boundary = "ecgai" + secrets.token_hex(12)
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: {MIME[name.rsplit(".", 1)[1]]}\r\n\r\n'
        body = head.encode() + (folder / name).read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(f"{base}/api/predict?debug=1", data=body, method="POST", headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with _OPENER.open(request, timeout=300) as r:
                response = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            results.append({"error": f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}"})
            continue
        results.append({"error": None, "logits": response["debug"]["logits"], "inputHash": response["debug"]["input_hash"], **summary(response)})
    return results


def run_browser(base: str, folder: Path, out: Path) -> dict:
    """Run web/tests/real_model.mjs. Returns its report."""
    node = shutil.which("node")
    if not node:
        raise CannotRun("Node was not found, so the page cannot be checked in a browser. Install Node and Playwright, or pass --skip-browser to check Python and the server only.")
    done = subprocess.run([node, str(ROOT / "web" / "tests" / "real_model.mjs"), "--base", base, "--dir", str(folder), "--out", str(out)], cwd=ROOT / "web", capture_output=True, text=True)
    report = json.loads(out.read_text()) if out.is_file() else {}
    if done.returncode != 0:
        if report.get("startError"):
            raise Disagree(f"The page does not start with this model. It says: {report['startError']}")
        raise CannotRun(f"The browser part did not run: {(report.get('failure') or done.stderr.strip() or done.stdout.strip())[:600]}")
    return report


# ---------------------------------------------------------------------------------------------
# Comparison and report
# ---------------------------------------------------------------------------------------------


def verdict(result: dict) -> tuple:
    i = result["input"]
    return (bool(i["blank"]), i["ecg_page"], bool(i["usable"]))


def verdict_text(v: tuple) -> str:
    blank, ecg_page, usable = v
    return "blank" if blank else ("usable" if usable else "not an ECG page") + ("" if ecg_page is not None else " (no input check)")


def compare(meta: ModelMeta, pictures: list[dict], paths: dict[str, list[dict]]) -> tuple[list[str], dict]:
    """Compare every path with Python. Returns (problems, numbers for the report)."""
    trained = [i for i, t in enumerate(meta.tasks) if t.trained]
    problems: list[str] = []
    stats = {"verdict_same": 0, "input_same": 0, "applies_same": 0, "rule_fired": {}, "largest": {name: (0.0, "", "") for name in paths if name != "Python"}}
    for n, picture in enumerate(pictures):
        name = picture["file"]
        ref = paths["Python"][n]
        errors = {path: results[n]["error"] for path, results in paths.items() if results[n]["error"]}
        if errors:
            problems.append(f"{name}: " + "; ".join(f"{path} failed ({text})" for path, text in errors.items()))
            continue
        ref_probs = meta.probabilities(np.asarray(ref["logits"]))
        same_verdict, same_input, same_applies = True, True, True
        if not_applicable(ref):  # counted by picture group: "ecg", "other" or "sample"
            stats["rule_fired"][picture.get("group", "")] = stats["rule_fired"].get(picture.get("group", ""), 0) + 1
        for path, results in paths.items():
            if path == "Python":
                continue
            got = results[n]
            if verdict(got) != verdict(ref):
                same_verdict = False
                problems.append(f"{name}: input verdict is '{verdict_text(verdict(ref))}' in Python and '{verdict_text(verdict(got))}' in the {path}")
            same_input = same_input and got["inputHash"] == ref["inputHash"]
            # Every trained head, from the raw model output of this path.
            probs = meta.probabilities(np.asarray(got["logits"]))
            diffs = np.abs(probs[trained] - ref_probs[trained])
            worst = int(np.argmax(diffs))
            if float(diffs[worst]) > stats["largest"][path][0]:
                stats["largest"][path] = (float(diffs[worst]), meta.tasks[trained[worst]].key, name)
            for j in np.flatnonzero(diffs > TOLERANCE):
                key = meta.tasks[trained[int(j)]].key
                problems.append(f"{name}: head {key} is {ref_probs[trained[int(j)]]:.5f} in Python and {probs[trained[int(j)]]:.5f} in the {path}" + ("" if got["inputHash"] == ref["inputHash"] else " (the model input picture differs too)"))
            # The result object as this path built it: the calibration and the bands of its own code.
            want = {p["key"]: p for p in ref["predictions"]}
            have = {p["key"]: p for p in got["predictions"]}
            if list(want) != list(have):
                problems.append(f"{name}: the {path} lists other heads than Python ({sorted(set(want) ^ set(have))})")
                continue
            for key, p in want.items():
                if abs(p["probability"] - have[key]["probability"]) > TOLERANCE:
                    problems.append(f"{name}: head {key} is shown as {have[key]['probability']:.5f} by the {path}, Python says {p['probability']:.5f}")
                elif p["band"] != have[key]["band"]:
                    problems.append(f"{name}: head {key} has band {have[key]['band']} in the {path} and {p['band']} in Python (probability {p['probability']:.5f})")
            # Which rows apply to this ECG: every path must send the field and say the same.
            missing = [key for key, q in have.items() if not isinstance(q.get("applies"), bool)]
            if missing:
                same_applies = False
                problems.append(f"{name}: the {path} does not say whether these rows apply: {missing}")
            elif not_applicable(got) != not_applicable(ref):
                same_applies = False
                problems.append(f"{name}: rows that do not apply are {not_applicable(ref) or 'none'} in Python and {not_applicable(got) or 'none'} in the {path}")
            a, b = ref["input"]["ecg_page_probability"], got["input"]["ecg_page_probability"]
            if (a is None) != (b is None) or (a is not None and abs(a - b) > TOLERANCE):
                problems.append(f"{name}: the probability of an ECG page is {a} in Python and {b} in the {path}")
        stats["verdict_same"] += same_verdict
        stats["input_same"] += same_input
        stats["applies_same"] += same_applies
    return problems, stats


def check_shown(pictures: list[dict], python: list[dict], browser: list[dict]) -> list[str]:
    """What the page shows must follow the result.

    Usable picture: no note, and a number in every row that applies. A row that does not apply
    (Python's "applies" is false) shows no number, no band and no bar, and its text starts with
    NOT_SHOWN_START. Picture that is not usable: the note and no number in any row.
    """
    problems = []
    for picture, ref, got in zip(pictures, python, browser):
        if ref["error"] or got["error"]:
            continue
        blank, _, usable = verdict(ref)
        shown, name = got["shown"], picture["file"]
        keys = [p["key"] for p in ref["predictions"]]
        if [r["key"] for r in shown["rows"]] != keys:
            problems.append(f"{name}: the page shows rows for {[r['key'] for r in shown['rows']]}, the result has {keys}")
        with_number = [r["key"] for r in shown["rows"] if re.search(r"\d", r["percent"])]
        if not usable:
            if shown["note"] != ("blank" if blank else "notEcg") or with_number:
                problems.append(f"{name}: not usable ({verdict_text(verdict(ref))}), but the page shows the note '{shown['note']}' and a number in {len(with_number)} rows")
            continue
        out = not_applicable(ref)
        want_number = [key for key in keys if key not in out]
        if shown["note"] != "" or with_number != want_number:
            problems.append(f"{name}: usable, but the page shows the note '{shown['note']}' and a number in {len(with_number)} of the {len(want_number)} rows that apply")
        marked = [r["key"] for r in shown["rows"] if r.get("applies") is False]
        if marked != out:
            problems.append(f"{name}: rows that do not apply are {out or 'none'} in Python, the page draws {marked or 'none'} as not shown")
        for r in shown["rows"]:
            if r["key"] in out and (r["percent"] != "" or r["band"] is not None or r.get("bar") or not str(r.get("text", "")).startswith(NOT_SHOWN_START)):
                problems.append(f"{name}: row {r['key']} does not apply, but the page shows percent '{r['percent']}', band {r['band']}, bar {r.get('bar')} and the text '{str(r.get('text', ''))[:60]}'")
    return problems


def percent(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def rate_text(value) -> str:
    return percent(float(value)) if isinstance(value, (int, float)) and math.isfinite(float(value)) else "not given"


def report_input_check(meta: ModelMeta, pictures: list[dict], python: list[dict], turned: dict | None = None) -> None:
    """turned: the result of run_turned (clean ECG pages turned by 90, 180 and 270 degrees), or None."""
    check = meta.input_check
    print("\nInput check (reported, not required)")
    if not check:
        print("  This model has no input check (input_check is null in model_meta.json): every picture that is not blank counts as usable.")
    else:
        print(f"  head {check.get('task')}, a picture passes from a probability of {float(check['threshold']):.3f}")
    ok = [(p, r) for p, r in zip(pictures, python) if not r["error"]]
    pages = [(p, verdict(r)) for p, r in ok if p["group"] == "ecg"]
    others = [(p, verdict(r)) for p, r in ok if p["group"] == "other"]
    passed = sum(v[2] for _, v in pages)
    print(f"  ECG pages that pass:          {passed} of {len(pages)} ({percent(passed / max(1, len(pages)))})" + (f"   model_meta.json: {rate_text(check.get('ecg_pass_rate'))} of {check.get('n_ecg', '?')}" if check else ""))
    by_style = []
    for _, style, _ in PROFILES:
        group = [v for p, v in pages if p["style"] == style]
        by_style.append(f"{style} {sum(v[2] for v in group)} of {len(group)}")
    print("    " + ", ".join(by_style) + (f"; {sum(v[0] for _, v in pages)} counted as blank" if any(v[0] for _, v in pages) else ""))
    for p, v in pages:
        if not v[2]:
            print(f"    turned away: {p['ecg_uid']} as {p['style']} ({verdict_text(v)})")
    rejected = sum(not v[2] for _, v in others)
    print(f"  other pictures turned away:   {rejected} of {len(others)} ({percent(rejected / max(1, len(others)))})" + (f"   model_meta.json: {rate_text(check.get('non_ecg_reject_rate'))} of {check.get('n_non_ecg', '?')}" if check else ""))
    through = [f"{p['kind']} ({p['style']})" for p, v in others if v[2]]
    if through:
        print(f"    let through as an ECG page: {', '.join(through)}")
    if turned is not None:
        total = turned["pages"] * len(turned["turned_away"])
        away = sum(turned["turned_away"].values())
        by_turn = ", ".join(f"{degrees} degrees {n} of {turned['pages']}" for degrees, n in turned["turned_away"].items())
        print(f"  turned ECG pages turned away: {away} of {total} ({percent(away / max(1, total))})   the {turned['pages']} clean pages, turned clockwise: {by_turn}")
        if away < total:
            print("    A turned page that passes gets estimates that mean nothing. The page asks the user to turn it with the Rotate button.")
    print(f"  With {len(pages)} and {len(others)} pictures these are rough rates: one picture is {100 / max(1, len(pages)):.1f} and {100 / max(1, len(others)):.1f} percentage points.")


def report_table(meta: ModelMeta, ecgs: list[dict], pictures: list[dict], python: list[dict]) -> None:
    pages = [(p, r) for p, r in zip(pictures, python) if p["group"] == "ecg" and not r["error"]]
    print(f"\nMean probability on the {len(pages)} ECG pages ({len(ecgs)} ECGs, {len(PROFILES)} pages each), by the cardiologist label in the manifest")
    print("(all pages, also those the input check turns away; a rough look, not a measurement)")
    shown = [t for t in meta.tasks if t.trained and t.group != "aux" and t.key != (meta.input_check or {}).get("task")]
    width = min(60, max([len(t.name) for t in shown] + [4]))
    print(f"  {'head':<{width}}  {'labeled positive':<18}  labeled negative")
    for task in shown:
        cells = []
        for wanted in (1.0, 0.0):
            values = [next(q["probability"] for q in r["predictions"] if q["key"] == task.key) for p, r in pages if label(ecgs[p["ecg"]], task.key) == wanted]
            cells.append(f"{percent(float(np.mean(values))):>6} ({len(values)} pages)" if values else "no such ECG")
        name = task.name if len(task.name) <= width else task.name[: width - 3] + "..."
        line = "no label in this store" if cells == ["no such ECG"] * 2 else f"{cells[0]:<18}  {cells[1]}"
        print(f"  {name:<{width}}  {line}")


def report_samples(meta: ModelMeta, pictures: list[dict], python: list[dict]) -> None:
    """What the model says about the sample ECGs that the page offers under "Try a sample ECG"."""
    samples = [(p, r) for p, r in zip(pictures, python) if p["group"] == "sample" and not r["error"]]
    if not samples:
        return
    print("\nSample ECGs of the page (web/samples), as this model sees them (reported, not required)")
    for picture, result in samples:
        sample = picture["sample"]
        v = verdict(result)
        head = next((q for q in result["predictions"] if q["key"] == sample.get("label_key")), None)
        if head:
            task = next(t for t in meta.tasks if t.key == head["key"])
            says = f"{task.name} {percent(head['probability'])}" + (f", band {head['band']}" if head["band"] else "")
        else:
            says = "this model has no head for the label"
        print(f"  {sample['file']:<12} {sample.get('caption', '')}, {sample.get('style', '')}: {verdict_text(v)}; {says}")
        if not v[2]:
            print("    WARNING: the page turns this sample away, so a user who clicks it sees no estimates.")
        elif not_applicable(result):
            print(f"    rows not shown, because they do not apply to this ECG: {', '.join(not_applicable(result))}")
    print("  The caption is the cardiologist's label. The model may disagree; look at these lines before the samples go online.")


def check_pairing(model_dir: Path, meta: ModelMeta, report_path: Path | None, allow_placeholder: bool) -> None:
    """model.onnx and model_meta.json must come from the same export.

    All three paths read the same two files, so they agree with each other even when the metadata
    belongs to another model (one file not copied, or an old file left behind). The page would
    then show the outputs of one model with the calibration and cuts of another. The export writes
    the SHA-256 of both files into export_report.json; this compares them.
    """
    if meta.model_name == PLACEHOLDER_NAME and not allow_placeholder:
        raise Disagree(
            f"{model_dir / 'model_meta.json'} is the placeholder written by scripts/make_dummy_model.py (model name {PLACEHOLDER_NAME!r}), "
            "not the metadata of a trained model. Copy model.onnx and model_meta.json from the same export folder. "
            "To run the check on the placeholder anyway, add --allow-placeholder."
        )
    explicit = report_path is not None
    report_path = report_path if explicit else model_dir / "export_report.json"
    if not report_path.is_file():
        if explicit:
            raise CannotRun(f"{report_path} was not found.")
        print(
            "pairing: NOT checked. There is no export_report.json next to the model. Pass --export-report FILE (the report that "
            "ecgai.train.export wrote) to confirm that model.onnx and model_meta.json come from the same export."
        )
        return
    try:
        recorded = json.loads(report_path.read_text())["sha256"]
        recorded = {"model.onnx": str(recorded["onnx"]), "model_meta.json": str(recorded["meta"])}
    except (ValueError, KeyError, TypeError) as exc:
        raise CannotRun(f"{report_path} is not an export report with the hashes of both files: {exc!r}") from exc
    wrong = [name for name, digest in recorded.items() if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != digest]
    if wrong:
        raise Disagree(
            f"{' and '.join(wrong)} in {model_dir} {'differs' if len(wrong) == 1 else 'differ'} from what the export recorded in {report_path}. "
            "Copy both files again from the export folder."
        )
    print(f"pairing: model.onnx and model_meta.json are the two files recorded in {report_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check an exported model in the web app: Python, the server and the page in a browser must agree.")
    parser.add_argument("model_dir", nargs="?", type=Path, default=ROOT / "web" / "model", help="directory with model.onnx and model_meta.json (default: web/model)")
    parser.add_argument("--store", type=Path, default=ROOT / "data" / "processed" / "ptbxl", help="PTB-XL signal store (default: data/processed/ptbxl)")
    parser.add_argument("--keep", type=Path, default=None, help="keep the pictures and results.json in this directory (default: a temporary folder that is removed)")
    parser.add_argument("--seed", type=int, default=SEED, help=f"seed of the picture set (default: {SEED})")
    parser.add_argument("--min-long-side", type=int, default=None, help="draw every picture at least this large (default: the long side of the model input, as the export does)")
    parser.add_argument("--skip-browser", action="store_true", help="check Python and the server only (the check is then incomplete)")
    parser.add_argument(
        "--export-report", type=Path, default=None,
        help="export_report.json of the export the two files come from; their hashes must match it (default: export_report.json next to the model, if there is one)",
    )
    parser.add_argument("--allow-placeholder", action="store_true", help="accept the placeholder model of scripts/make_dummy_model.py (for tests)")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    model_dir = args.model_dir.resolve()
    folder = args.keep.resolve() if args.keep else Path(tempfile.mkdtemp(prefix="ecgai-check-"))
    server = None
    try:
        for name in ("model.onnx", "model_meta.json"):
            if not (model_dir / name).is_file():
                raise CannotRun(f"{model_dir / name} was not found. Pass the directory with model.onnx and model_meta.json.")
        try:
            meta = ModelMeta.load(model_dir / "model_meta.json")
        except (ValueError, KeyError, TypeError) as exc:
            raise Disagree(f"{model_dir / 'model_meta.json'} cannot be used: {exc}") from exc
        check_pairing(model_dir, meta, args.export_report.resolve() if args.export_report else None, args.allow_placeholder)
        rows, signals = load_store(args.store)
        folder.mkdir(parents=True, exist_ok=True)
        spec = meta.spec
        trained = [t for t in meta.tasks if t.trained]
        print(f"model: {meta.model_name} in {model_dir}  (input {spec.width} x {spec.height}, {len(trained)} of {len(meta.tasks)} heads trained)")

        ecgs = choose_ecgs(rows, args.seed)
        pictures = draw_pictures(ecgs, signals, folder, args.min_long_side or max(spec.height, spec.width), args.seed, ROOT / "web" / "samples")
        count = {g: sum(p["group"] == g for p in pictures) for g in ("ecg", "other", "sample")}
        print(
            f"pictures: {len(pictures)} ({count['ecg']} pages of {len(ecgs)} PTB-XL test ECGs, {count['other']} pictures that are not a 12-lead ECG page"
            + (f", {count['sample']} sample ECGs of the page" if count["sample"] else "")
            + f"), seed {args.seed}"
        )
        print("  ECGs: " + ", ".join(f"{r['ecg_uid']} ({r['finding']})" for r in ecgs))

        paths = {"Python": run_python(model_dir, meta, pictures, folder)}
        turned = run_turned(model_dir, meta, pictures, folder)
        server, base = start_server(model_dir, folder / "server.log")
        health = json.loads(http_get(f"{base}/api/health"))
        if health.get("model") != meta.model_name or http_get(f"{base}/model/model_meta.json") != (model_dir / "model_meta.json").read_bytes():
            raise Disagree(f"The server at {base} does not serve the model in {model_dir} (it reports {health.get('model')!r}).")
        paths["server API"] = run_server(base, pictures, folder)
        browser_report = None
        if not args.skip_browser:
            browser_report = run_browser(base, folder, folder / "browser.json")
            paths["page in the browser"] = browser_report["results"]
        stop_server(server)
        server = None

        problems, stats = compare(meta, pictures, paths)
        if browser_report is not None:
            if browser_report.get("model") != meta.model_name:
                problems.append(f"the page loaded the model {browser_report.get('model')!r}, not {meta.model_name!r}")
            shown_problems = check_shown(pictures, paths["Python"], paths["page in the browser"])
            problems += shown_problems
            if browser_report["uploads"] or browser_report["otherOrigins"]:
                problems.append(f"in browser mode the page sent requests that it must not send: {(browser_report['uploads'] + browser_report['otherOrigins'])[:5]}")
            if browser_report["consoleErrors"]:
                problems.append(f"the page logged errors: {browser_report['consoleErrors'][:3]}")
        (folder / "results.json").write_text(json.dumps({"model": meta.model_name, "pictures": pictures, "paths": paths, "turned": turned, "problems": problems}, indent=1))

        total = len(pictures)
        print(f"\nAgreement of {' / '.join(paths)} on {total} pictures")
        print(f"  input verdict (blank, ECG page or not, usable): the same on every path for {stats['verdict_same']} of {total} pictures")
        print(f"  model input picture: identical on every path for {stats['input_same']} of {total} pictures")
        for path, (diff, key, name) in stats["largest"].items():
            print(f"  probabilities of all {len(trained)} trained heads, Python against the {path}: largest difference {diff:.1e}" + (f" ({key}, {name})" if key else "") + f", limit {TOLERANCE:g}")
        fired = stats["rule_fired"]
        words = {"ecg": "ECG pages", "other": "other pictures", "sample": "sample ECGs"}
        print(
            f"  rows that apply to the ECG (\"applies\"): the same on every path for {stats['applies_same']} of {total} pictures;"
            f" the rule about sinus rhythm takes rows out on {sum(fired.values())} of them"
            + (f" ({', '.join(f'{words.get(group, group)} {n}' for group, n in fired.items())})" if fired else "")
        )
        if browser_report is not None:
            print(f"  what the page shows (numbers, the note and no numbers, or 'Not shown' in a row that does not apply): as the result says for {total - len({p.split(':')[0] for p in shown_problems})} of {total} pictures")
            print(f"  browser: {browser_report['browser']}, {browser_report['threads']} threads; no picture left the browser: {'yes' if not browser_report['uploads'] and not browser_report['otherOrigins'] else 'NO'}")
        else:
            print("  The page in the browser was NOT checked (--skip-browser). Run the check again without it before the model goes online.")

        report_input_check(meta, pictures, paths["Python"], turned)
        report_table(meta, ecgs, pictures, paths["Python"])
        report_samples(meta, pictures, paths["Python"])
        if args.keep:
            print(f"\nThe pictures and results.json are in {folder}")

        if problems:
            print(f"\nFAIL: {len(problems)} differences between the paths")
            for line in problems[:20]:
                print(f"  {line}")
            if len(problems) > 20:
                print(f"  ... and {len(problems) - 20} more (run with --keep DIR and read results.json)")
            return EXIT_DISAGREE
        print("\nOK: Python, the server and the page agree on every picture" if browser_report is not None else "\nOK so far: Python and the server agree on every picture; the page was not checked")
        return 0
    except Disagree as exc:
        print(f"\nFAIL: {exc}")
        return EXIT_DISAGREE
    except CannotRun as exc:
        print(f"\nThe check could not run: {exc}")
        return EXIT_CANNOT_RUN
    finally:
        if server is not None:
            stop_server(server)
        if not args.keep:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
