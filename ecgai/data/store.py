"""Write side of the signal store contract described in ecgai.core."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ecgai.core import BASE_COLUMNS, LABEL_PREFIX, N_LEADS, N_SAMPLES, SignalStore
from ecgai.tasks import TASK_KEYS


def create_signal_array(root: str | Path, n: int) -> np.ndarray:
    """Create <root>/signals.npy as a writable int16 memmap [n, 12, N_SAMPLES] filled with zeros."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(root / "signals.npy", mode="w+", dtype=np.int16, shape=(n, N_LEADS, N_SAMPLES))
    return arr


def write_manifest(root: str | Path, manifest: pd.DataFrame) -> SignalStore:
    """Validate and write <root>/manifest.csv, then reopen the store to run all contract checks."""
    root = Path(root)
    missing = [c for c in BASE_COLUMNS if c not in manifest.columns]
    if missing:
        raise ValueError(f"manifest is missing columns {missing}")
    label_cols = [c for c in manifest.columns if c.startswith(LABEL_PREFIX)]
    unknown = [c for c in label_cols if c[len(LABEL_PREFIX):] not in TASK_KEYS]
    if unknown:
        raise ValueError(f"label columns not in the task registry: {unknown}")
    for c in label_cols:
        vals = manifest[c].dropna().unique()
        if not set(np.asarray(vals, dtype=float).tolist()) <= {0.0, 1.0}:
            raise ValueError(f"{c} must contain only 0, 1, or NaN")
    ordered = list(BASE_COLUMNS) + sorted(label_cols) + [c for c in manifest.columns if c not in BASE_COLUMNS and c not in label_cols]
    manifest = manifest[ordered]
    signals = np.load(root / "signals.npy", mmap_mode="r")
    SignalStore(root=root, manifest=manifest, signals=signals).validate()
    tmp = root / "manifest.csv.tmp"
    manifest.to_csv(tmp, index=False)
    tmp.replace(root / "manifest.csv")  # atomic: readers never see a half-written manifest
    return SignalStore.open(root)
