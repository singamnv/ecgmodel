"""Write sample rendered ECG pages and a contact sheet, for visual inspection.

Usage:
    python -m ecgai.render.demo --store data/processed/ptbxl --out DIR --n 16 --profile train --seed 0

Writes DIR/<profile>_<index>_<ecg uid>.png for each sample and DIR/contact_<profile>.png.
Image i is rendered with np.random.default_rng([seed, i]), so a single image can be reproduced.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ecgai.core import SignalStore
from ecgai.render.renderer import PROFILES, render_training_image


def contact_sheet(images: list[np.ndarray], cell_w: int = 448, cell_h: int = 320, cols: int = 4, pad: int = 6) -> np.ndarray:
    """Tile RGB uint8 images into one sheet; each image is scaled to fit its cell, aspect preserved."""
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * (cell_h + pad) + pad, cols * (cell_w + pad) + pad, 3), 70, np.uint8)
    for k, img in enumerate(images):
        h, w = img.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        thumb = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        y = pad + (k // cols) * (cell_h + pad) + (cell_h - nh) // 2
        x = pad + (k % cols) * (cell_w + pad) + (cell_w - nw) // 2
        sheet[y : y + nh, x : x + nw] = thumb
    return sheet


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="signal store directory (see ecgai.core)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n", type=int, default=16, help="number of images")
    ap.add_argument("--profile", default="train", choices=PROFILES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cols", type=int, default=4, help="contact sheet columns")
    args = ap.parse_args(argv)

    store = SignalStore.open(args.store)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = np.random.default_rng(args.seed).choice(len(store.manifest), size=args.n, replace=args.n > len(store.manifest))
    images, elapsed = [], 0.0
    for i, row in enumerate(rows):
        rec = store.manifest.iloc[int(row)]
        sig = store.signal_mv(int(rec["sig_index"]))
        t0 = time.perf_counter()
        img = render_training_image(sig, np.random.default_rng([args.seed, i]), args.profile)
        elapsed += time.perf_counter() - t0
        images.append(img)
        name = f"{args.profile}_{i:03d}_{str(rec['ecg_uid']).replace(':', '-')}.png"
        cv2.imwrite(str(out / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    sheet_path = out / f"contact_{args.profile}.png"
    cv2.imwrite(str(sheet_path), cv2.cvtColor(contact_sheet(images, cols=args.cols), cv2.COLOR_RGB2BGR))
    print(f"wrote {len(images)} images and {sheet_path} ({1000 * elapsed / max(len(images), 1):.1f} ms per image)")


if __name__ == "__main__":
    main()
