"""Shared constants and data contracts.

Every other module imports from here. Do not duplicate these values elsewhere.

Signal store contract
---------------------
A processed dataset lives in one directory ("store"):

    <store>/signals.npy    int16 array, shape [N, 12, N_SAMPLES], microvolts (1 LSB = 1 uV),
                           lead order = LEADS, sampling rate = FS, missing samples = 0.
                           Written with numpy.lib.format.open_memmap, read with np.load(mmap_mode="r").
    <store>/manifest.csv   one row per ECG, columns described below.

Manifest columns
----------------
    ecg_uid      str    "<dataset>:<native ecg id>", globally unique
    dataset      str    short dataset key, for example "ptbxl"
    patient_uid  str    "<dataset>:<native patient id>"; splits are made on this, never on ecg_uid
    split        str    "train" | "val" | "test"
    sig_index    int    row index into signals.npy
    age          float  years, NaN if unknown
    sex          str    "M" | "F" | "" if unknown
    y_<task>     float  1.0 positive, 0.0 negative, NaN = not labeled for this task (masked in the loss)

Only tasks listed in ecgai.tasks.TASKS may appear as y_<task> columns. A store does not need
a column for every task; missing columns are treated as all-NaN.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Canonical 12-lead order used everywhere (signals, renderer, tests).
LEADS: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
N_LEADS = 12

# Canonical stored signal: 10 s at 250 Hz, int16 microvolts.
FS = 250
DURATION_S = 10
N_SAMPLES = FS * DURATION_S
UV_PER_MV = 1000.0

SPLITS = ("train", "val", "test")
LABEL_PREFIX = "y_"
BASE_COLUMNS = ("ecg_uid", "dataset", "patient_uid", "split", "sig_index", "age", "sex")


def label_col(task_key: str) -> str:
    return f"{LABEL_PREFIX}{task_key}"


@dataclass
class SignalStore:
    """Read access to one processed dataset directory."""

    root: Path
    manifest: pd.DataFrame
    signals: np.ndarray  # memmap, int16 [N, 12, N_SAMPLES]

    @classmethod
    def open(cls, root: str | Path) -> "SignalStore":
        root = Path(root)
        manifest = pd.read_csv(root / "manifest.csv", dtype={"ecg_uid": str, "dataset": str, "patient_uid": str, "split": str, "sex": str})
        manifest["sex"] = manifest["sex"].fillna("")
        signals = np.load(root / "signals.npy", mmap_mode="r")
        store = cls(root=root, manifest=manifest, signals=signals)
        store.validate()
        return store

    def validate(self) -> None:
        m, s = self.manifest, self.signals
        missing = [c for c in BASE_COLUMNS if c not in m.columns]
        if missing:
            raise ValueError(f"{self.root}: manifest is missing columns {missing}")
        if s.ndim != 3 or s.shape[1] != N_LEADS or s.shape[2] != N_SAMPLES:
            raise ValueError(f"{self.root}: signals.npy has shape {s.shape}, expected [N, {N_LEADS}, {N_SAMPLES}]")
        if s.dtype != np.int16:
            raise ValueError(f"{self.root}: signals.npy dtype is {s.dtype}, expected int16 microvolts")
        if len(m) and (m["sig_index"].min() < 0 or m["sig_index"].max() >= s.shape[0]):
            raise ValueError(f"{self.root}: sig_index out of range")
        if m["ecg_uid"].duplicated().any():
            raise ValueError(f"{self.root}: duplicate ecg_uid")
        bad = set(m["split"].unique()) - set(SPLITS)
        if bad:
            raise ValueError(f"{self.root}: unknown split values {bad}")
        # Patient-level leakage check: one patient must live in exactly one split.
        per_patient = m.groupby("patient_uid")["split"].nunique()
        if (per_patient > 1).any():
            raise ValueError(f"{self.root}: {int((per_patient > 1).sum())} patients appear in more than one split")

    def signal_mv(self, sig_index: int) -> np.ndarray:
        """Return one ECG as float32 millivolts, shape [12, N_SAMPLES]."""
        return np.asarray(self.signals[int(sig_index)], dtype=np.float32) / UV_PER_MV

    def label_columns(self) -> list[str]:
        return [c for c in self.manifest.columns if c.startswith(LABEL_PREFIX)]
