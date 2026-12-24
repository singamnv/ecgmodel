"""Write sample rendered images and a contact sheet, for visual inspection.

Usage:
    python -m ecgai.render.demo --store data/processed/ptbxl --out DIR --n 16 --profile train --seed 0
    python -m ecgai.render.demo --store data/processed/ptbxl --out DIR --n 34 --profile train --non-ecg
    python -m ecgai.render.demo --store data/processed/ptbxl --out DIR --all

ECG pages: writes DIR/<profile>_<index>_<ecg uid>.png and DIR/contact_<profile>.png.
Image i is rendered with np.random.default_rng([seed, i]), so a single image can be reproduced.

--non-ecg: draws images that are NOT a full 12-lead ECG page (ecgai.render.negatives), going
through all kinds in turn, and writes DIR/non_ecg_<profile>_<index>_<kind>.png and
DIR/contact_non_ecg_<profile>.png. The recordings of the store are passed in as sig_mv, as the
training loader does.

--model-view: the contact sheet shows every image as the model sees it: gray and letterboxed
to --model-size (default 448x320) with ecgai.preprocess. Look at this sheet to judge whether a
page is still readable.

--all: one sheet per profile (ECG pages) plus one sheet of non-ECG images, each also as a
model view.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ecgai.core import SignalStore
from ecgai.preprocess import letterbox, to_gray
from ecgai.render.negatives import NON_ECG_KINDS, render_non_ecg
from ecgai.render.renderer import PROFILES, render_training_image


def contact_sheet(images: list[np.ndarray], cell_w: int = 448, cell_h: int = 320, cols: int = 4, pad: int = 6) -> np.ndarray:
    """Tile RGB or gray uint8 images into one RGB sheet; each image is scaled to fit its cell, aspect preserved."""
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * (cell_h + pad) + pad, cols * (cell_w + pad) + pad, 3), 70, np.uint8)
    for k, img in enumerate(images):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        h, w = img.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        thumb = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        y = pad + (k // cols) * (cell_h + pad) + (cell_h - nh) // 2
        x = pad + (k % cols) * (cell_w + pad) + (cell_w - nw) // 2
        sheet[y : y + nh, x : x + nw] = thumb
    return sheet


def model_view(img: np.ndarray, width: int = 448, height: int = 320) -> np.ndarray:
    """The image as the model sees it: gray uint8 [height, width], letterboxed by ecgai.preprocess."""
    return letterbox(to_gray(img), height, width)


def _write(path: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def run(store: SignalStore, out: Path, n: int, profile: str, seed: int, non_ecg: bool, cols: int, view: tuple[int, int] | None, min_long_side: int | None, files: bool = True) -> Path:
    """Render n images, write them (unless files is False) and their contact sheet. Returns the sheet path."""
    out.mkdir(parents=True, exist_ok=True)
    rows = np.random.default_rng(seed).choice(len(store.manifest), size=n, replace=n > len(store.manifest))
    images, elapsed = [], 0.0
    for i, row in enumerate(rows):
        rec = store.manifest.iloc[int(row)]
        sig = store.signal_mv(int(rec["sig_index"]))
        rng = np.random.default_rng([seed, i])
        t0 = time.perf_counter()
        if non_ecg:
            kind = NON_ECG_KINDS[i % len(NON_ECG_KINDS)]
            img = render_non_ecg(rng, profile, min_long_side, sig_mv=sig, kind=kind)
            name = f"non_ecg_{profile}_{i:03d}_{kind}.png"
        else:
            img = render_training_image(sig, rng, profile, min_long_side)
            name = f"{profile}_{i:03d}_{str(rec['ecg_uid']).replace(':', '-')}.png"
        elapsed += time.perf_counter() - t0
        images.append(img)
        if files:
            _write(out / name, img)
    tag = ("non_ecg_" if non_ecg else "") + profile
    if view is None:
        sheet_path = out / f"contact_{tag}.png"
        sheet = contact_sheet(images, cols=cols)
    else:
        sheet_path = out / f"contact_{tag}_model_{view[0]}x{view[1]}.png"
        sheet = contact_sheet([model_view(im, *view) for im in images], cell_w=view[0], cell_h=view[1], cols=cols)
    _write(sheet_path, sheet)
    print(f"wrote {len(images)} images and {sheet_path} ({1000 * elapsed / max(len(images), 1):.1f} ms per image)")
    return sheet_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="signal store directory (see ecgai.core)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n", type=int, default=16, help="number of images")
    ap.add_argument("--profile", default="train", choices=PROFILES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cols", type=int, default=4, help="contact sheet columns")
    ap.add_argument("--non-ecg", action="store_true", help="draw images that are not a 12-lead ECG page")
    ap.add_argument("--model-view", action="store_true", help="contact sheet of the gray, letterboxed model inputs")
    ap.add_argument("--model-size", default="448x320", help="model input as WIDTHxHEIGHT for --model-view")
    ap.add_argument("--min-long-side", type=int, default=None, help="passed to the renderer (see render_training_image)")
    ap.add_argument("--all", action="store_true", help="sheets for every profile and for the non-ECG images")
    args = ap.parse_args(argv)

    store = SignalStore.open(args.store)
    out = Path(args.out)
    width, height = (int(v) for v in args.model_size.lower().split("x"))
    if args.all:
        for profile in PROFILES:
            n = 4 if profile == "clean" else args.n
            run(store, out, n, profile, args.seed, False, args.cols, None, args.min_long_side)
            run(store, out, n, profile, args.seed, False, args.cols, (width, height), args.min_long_side, files=False)
        n = 2 * len(NON_ECG_KINDS)
        run(store, out, n, "train", args.seed, True, args.cols, None, args.min_long_side)
        run(store, out, n, "train", args.seed, True, args.cols, (width, height), args.min_long_side, files=False)
        return
    view = (width, height) if args.model_view else None
    run(store, out, args.n, args.profile, args.seed, args.non_ecg, args.cols, view, args.min_long_side)


if __name__ == "__main__":
    main()
