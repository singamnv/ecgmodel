"""Render the sample ECG pages of the web app (web/samples/).

    .venv/bin/python scripts/make_web_samples.py [--store data/processed/ptbxl] [--out web/samples]

Writes four pictures and samples.json. The page shows one button per sample under "Try a sample
ECG"; a click loads the picture like a pasted one. The set is fixed (the ECG ids and the random
seeds are written below), so a second run gives the same pictures.

    normal.png   PTB-XL 473    normal ECG, clean page
    afib.png     PTB-XL 8215   atrial fibrillation, clean page
    lbbb.jpg     PTB-XL 10130  left bundle branch block, simulated photo
    old_mi.jpg   PTB-XL 4576   old anteroseptal myocardial infarction, simulated photo

How the ECGs were chosen. All four are in the PTB-XL TEST split (fold 10), so the model never
saw them in training. Each has exactly one positive finding in the manifest (for the normal ECG:
only "normal"), a single diagnostic statement with likelihood 100 in PTB-XL, a report that was
validated by a cardiologist, and no noise or electrode flag. They were picked by their labels
and by how readable the page is, not by what a model says about them. The PTB-XL statements:

    473     NORM 100, SR     "sinus rhythm. normal ecg."
    8215    AFIB 100         "normokardes vorhofflimmern, linkstyp" (atrial fibrillation, normal rate)
    10130   CLBBB 100, SR    "sinus rhythm. left bundle branch block ..."
    4576    ASMI 100, SR     infarction stadium III (old): "qs complexes in v2,3 consistent with
                             old anteroseptal myocardial infarction", and non-specific ST depression

The script checks what the store can confirm (test split, the wanted label positive, every other
finding label negative) and stops when the manifest disagrees.

The photo pages. The page style of the photo profile is drawn at random and can print made-up
header text (measurements, statements) that has nothing to do with the ECG. On a sample that a
cardiologist reads, such text would mislead. So the two seeds below were picked for a page with
no header and no footer text, the standard layout (3 rows of 4 leads and a rhythm strip) and
the standard scale (25 mm/s, 10 mm/mV). The script checks this before it draws, and stops when a
change in ecgai.render gives the seed another style.

License. PTB-XL is published under CC BY 4.0 (Wagner P, et al. Sci Data 2020;7:154), so pages
drawn from it may be shipped with attribution; samples.json carries the attribution, the
license, and a note on what was changed. Do not add pages drawn from MIMIC-IV-ECG or from the
Chongqing dataset here.

Needs the PTB-XL signal store (signals.npy and manifest.csv, written by ecgai.data.ptbxl).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.data.cards import CARDS  # noqa: E402
from ecgai.preprocess import PreprocessSpec, model_input_from_bytes  # noqa: E402
from ecgai.render import render_training_image, sample_params  # noqa: E402

LONG_SIDE = 1400  # px, the long side of every picture (about)
MAX_BYTES = 400 * 1024  # per picture
JPEG_QUALITY = 82
PHOTO_PROFILE = "eval_photo"
ATTRIBUTION = "Sample pages are drawn from PTB-XL recordings (Wagner et al., Sci Data 2020, CC BY 4.0)."

# file, PTB-XL ecg_id, the one label that must be positive, the short name on the button, the
# caption, the page style (profile and seed of ecgai.render.render_training_image).
SAMPLES = (
    {"file": "normal.png", "ecg_id": 473, "positive": "normal_ecg", "label": "Normal ECG", "caption": "Normal ECG (cardiologist label)", "profile": "clean", "seed": 1},
    {"file": "afib.png", "ecg_id": 8215, "positive": "afib_flutter", "label": "Atrial fibrillation", "caption": "Atrial fibrillation (cardiologist label)", "profile": "clean", "seed": 1},
    {"file": "lbbb.jpg", "ecg_id": 10130, "positive": "lbbb", "label": "Left bundle branch block", "caption": "Left bundle branch block (cardiologist label)", "profile": PHOTO_PROFILE, "seed": 50},
    {
        "file": "old_mi.jpg",
        "ecg_id": 4576,
        "positive": "mi_any",
        "label": "Old myocardial infarction",
        "caption": "Old anteroseptal myocardial infarction (cardiologist label)",
        "profile": PHOTO_PROFILE,
        "seed": 16,
    },
)
STYLE_TEXT = {"clean": "clean page", PHOTO_PROFILE: "simulated photo"}
# The finding labels of PTB-XL in the manifest. Exactly one of them is positive for a sample.
FINDINGS = ("acute_mi_pattern", "afib_flutter", "av_block_1", "ischemic_sttc", "lbbb", "low_voltage", "lvh", "mi_any", "normal_ecg", "paced", "rbbb")


def load_store(store: Path) -> tuple[dict[str, dict], np.ndarray]:
    """The manifest rows by ecg_uid and the signals [N, 12, 2500] int16 microvolts (memory mapped)."""
    manifest, signals = store / "manifest.csv", store / "signals.npy"
    if not manifest.is_file() or not signals.is_file():
        raise SystemExit(
            f"The PTB-XL signal store was not found: {manifest} and {signals} are needed.\n"
            "It is written by ecgai.data.ptbxl from the PTB-XL download (see README.md). Pass another place with --store."
        )
    with open(manifest, newline="") as f:
        rows = {row["ecg_uid"]: row for row in csv.DictReader(f)}
    return rows, np.load(signals, mmap_mode="r")


def check_labels(row: dict, sample: dict) -> None:
    """Stop unless the ECG is in the test split and has exactly the wanted finding."""
    uid = row["ecg_uid"]
    if row["split"] != "test":
        raise SystemExit(f"{uid} is in the {row['split']} split, not in the test split. Samples must be test ECGs.")
    for key in FINDINGS:
        value = row.get(f"y_{key}", "")
        want = "1.0" if key == sample["positive"] else "0.0"
        if value == "" or float(value) != float(want):
            raise SystemExit(f"{uid}: label {key} is {value or 'unknown'} in the manifest, expected {want}. The sample set needs unambiguous labels.")
    if row.get("y_omi", "") not in ("", "0.0"):
        raise SystemExit(f"{uid}: label omi is {row['y_omi']} in the manifest, expected 0 or unknown.")


def check_photo_style(seed: int) -> None:
    """Stop unless the photo page of this seed is a standard page without made-up text.

    The first two lines repeat how render_training_image derives the page style from its
    generator. The style does not depend on the signal.
    """
    seeds = np.random.default_rng(seed).integers(0, 2**63 - 1, size=3)
    p = sample_params(np.random.default_rng(int(seeds[0])), PHOTO_PROFILE)
    problems = []
    if p.header != () or p.footer != ("", ""):
        problems.append(f"it prints text (header {p.header}, footer {p.footer})")
    if p.layout != "3x4_1r":
        problems.append(f"its layout is {p.layout}")
    if p.speed_mm_per_s != 25.0 or p.gain_mm_per_mv != 10.0:
        problems.append(f"its scale is {p.speed_mm_per_s:g} mm/s and {p.gain_mm_per_mv:g} mm/mV")
    if not p.photo:
        problems.append("it has no photo effects")
    if problems:
        raise SystemExit(f"The photo page of seed {seed} is not usable as a sample: {'; '.join(problems)}. Pick another seed (see the module text).")


def render(sig_mv: np.ndarray, sample: dict) -> np.ndarray:
    """RGB uint8 page for one sample, with the long side at about LONG_SIDE."""
    if sample["profile"] == PHOTO_PROFILE:
        check_photo_style(sample["seed"])
    img = render_training_image(sig_mv, np.random.default_rng(sample["seed"]), profile=sample["profile"], min_long_side=LONG_SIDE)
    h, w = img.shape[:2]
    if max(h, w) > LONG_SIDE * 1.02:  # a few pixels more are kept as drawn: a resize would only blur the grid
        k = LONG_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    return img


def encode(img: np.ndarray, name: str) -> bytes:
    """PNG (lossless) for a clean page, JPEG for a photo, by the file name."""
    buf = io.BytesIO()
    if name.endswith(".png"):
        Image.fromarray(img).save(buf, "PNG", optimize=True)
    else:
        Image.fromarray(img).save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the sample ECG pages of the web app from PTB-XL test ECGs.")
    parser.add_argument("--store", type=Path, default=ROOT / "data" / "processed" / "ptbxl", help="PTB-XL signal store (default: data/processed/ptbxl)")
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "samples", help="output directory (default: web/samples)")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    rows, signals = load_store(args.store)
    args.out.mkdir(parents=True, exist_ok=True)
    listed = []
    for sample in SAMPLES:
        uid = f"ptbxl:{sample['ecg_id']}"
        if uid not in rows:
            raise SystemExit(f"{uid} is not in {args.store / 'manifest.csv'}.")
        row = rows[uid]
        check_labels(row, sample)
        sig_mv = np.asarray(signals[int(row["sig_index"])], dtype=np.float32) / 1000.0  # microvolts to millivolts
        img = render(sig_mv, sample)
        data = encode(img, sample["file"])
        if len(data) > MAX_BYTES:
            raise SystemExit(f"{sample['file']} is {len(data) // 1024} kB, the limit is {MAX_BYTES // 1024} kB.")
        # The file must go through the decoder of the app, and must not count as blank.
        if model_input_from_bytes(data, PreprocessSpec()).blank:
            raise SystemExit(f"{sample['file']} counts as a blank picture after preprocessing.")
        (args.out / sample["file"]).write_bytes(data)
        listed.append(
            {
                "file": sample["file"],
                "label": sample["label"],
                "caption": sample["caption"],
                "style": STYLE_TEXT[sample["profile"]],
                "label_key": sample["positive"],  # the model head this label belongs to (scripts/check_web_model.py reports it)
                "ecg_id": sample["ecg_id"],
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "bytes": len(data),
            }
        )
        print(f"wrote {args.out / sample['file']}  {img.shape[1]} x {img.shape[0]} px, {len(data) // 1024} kB  ({sample['caption']}, {STYLE_TEXT[sample['profile']]})")

    card = CARDS["ptbxl"]
    index = {
        "attribution": ATTRIBUTION,
        "source": {
            "dataset": card.name,
            "citation": card.citation,
            "license": card.license,
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "url": card.url,
            "split": "test (fold 10)",
            "changes": "The recordings were drawn as ECG pages with ecgai.render. Pages listed as simulated photo also got generated photo effects. Captions give the cardiologist's label from PTB-XL.",
        },
        "samples": listed,
    }
    (args.out / "samples.json").write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.out / 'samples.json'}  ({len(listed)} samples)")


if __name__ == "__main__":
    main()
