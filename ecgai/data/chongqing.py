"""Chongqing ACS 12-lead ECG dataset (Du et al., Sci Data 2026; Figshare, CC0) to a signal store.

Download: https://doi.org/10.6084/m9.figshare.29925314 (CSV.zip and ECG_row_data.zip), unzip both
into one folder so that it contains csv/CSV/train.csv and row_data/NNNNN.{hea,dat}.

Usage:
    python -m ecgai.data.chongqing --src data/raw/chongqing --out data/processed/chongqing

What the dataset is
-------------------
19,955 ten-second 500 Hz ECGs from 18,909 patients who ALL underwent coronary angiography at one
centre. Labels are published for 17,960 ECGs (train.csv); the authors keep the labels of the other
1,995 (test.csv) hidden behind a scoring server, so those ECGs are not used here.

Label rules
-----------
omi       OMI column: acute culprit occlusion with TIMI flow 0 to 1 before PCI.
          positive  OMI == 1 and the ECG was recorded within 24 h before angiography
          masked    OMI == 1 but the ECG precedes angiography by more than 24 h (the artery may
                    not have been occluded yet when the ECG was taken)
          negative  OMI == 0 (includes chronic total occlusions and non-occlusive MI: these are
                    the hard negatives the definition is meant to separate)
          Validation and test use the same 24 h window for both classes, so metrics and
          calibration describe one population: ECGs taken within 24 h before angiography
          (OMI prevalence about 10%). Negatives recorded 1 to 7 days before angiography, mostly
          elective cases, are kept for training only.
acute_mi  AMI column: clinical diagnosis of STEMI or NSTEMI for this presentation.
aux_*     sex and age bands (gender is coded 1 = male, 0 = female; about 60% are male).

The unstable angina column is deliberately not used: in this angiography-selected cohort it is
inversely related to risk (Schubert et al., arXiv 2611.11063).

Splits are assigned per patient from a hash of Patient_id (80% train, 10% val, 10% test), so they
are stable across runs and machines.
"""
from __future__ import annotations

import argparse
import hashlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ecgai.core import label_col
from ecgai.data.signal_utils import read_wfdb, to_canonical
from ecgai.data.store import create_signal_array, write_manifest

DATASET = "chongqing"
MAX_MINUTES_BEFORE_ANGIO = 24 * 60


def patient_split(patient_id: str) -> str:
    """Deterministic patient-level split from a hash of the id."""
    bucket = int(hashlib.sha1(f"{DATASET}:{patient_id}".encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else ("val" if bucket == 1 else "train")


def build_labels(df: pd.DataFrame, split: pd.Series | None = None) -> pd.DataFrame:
    """Label columns. `split` (one value per row) applies the 24 h window to negatives outside train."""
    out = pd.DataFrame(index=df.index)
    omi = df["OMI"].astype(float)
    late = df["Time_Interval"] > MAX_MINUTES_BEFORE_ANGIO
    masked = late & (df["OMI"] == 1)
    if split is not None:
        masked = masked | (late & (np.asarray(split) != "train"))
    out[label_col("omi")] = omi.mask(masked, np.nan)
    out[label_col("acute_mi")] = df["AMI"].astype(float)
    age = df["age"].astype(float)
    out[label_col("aux_male")] = (df["gender"] == 1).astype(float)
    for thr in (40, 60, 75):
        out[label_col(f"aux_age_gt{thr}")] = (age > thr).astype(float)
    return out


def build_manifest(df: pd.DataFrame) -> pd.DataFrame:
    stems = df["ecg_row_record"].str.replace(".dat", "", regex=False)
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{DATASET}:{s}" for s in stems],
            "dataset": DATASET,
            "patient_uid": [f"{DATASET}:{p}" for p in df["Patient_id"]],
            "split": [patient_split(p) for p in df["Patient_id"]],
            "sig_index": np.arange(len(df)),
            "age": df["age"].astype(float).values,
            "sex": np.where(df["gender"].values == 1, "M", "F"),
        },
        index=df.index,
    )
    return pd.concat([manifest, build_labels(df, manifest["split"])], axis=1).reset_index(drop=True)


def _read_record(path: str) -> np.ndarray | None:
    """Canonical signal, or None when the record cannot be read (two published .dat files are truncated)."""
    try:
        sig, fs, names = read_wfdb(path)
    except ValueError:
        return None
    return to_canonical(sig, fs, names)


def convert(src: Path, out: Path, labels_only: bool = False, workers: int = 4) -> None:
    df = pd.read_csv(src / "csv" / "CSV" / "train.csv", dtype={"Patient_id": str, "ecg_row_record": str})
    df = df.sort_values("ecg_row_record").reset_index(drop=True)
    unreadable_file = out / "unreadable_records.txt"
    if not labels_only:
        paths = [str(src / "row_data" / name.replace(".dat", "")) for name in df["ecg_row_record"]]
        arr = create_signal_array(out, len(df))
        unreadable = []
        with Pool(workers) as pool:
            for i, sig in enumerate(pool.imap(_read_record, paths, chunksize=64)):
                if sig is None:
                    unreadable.append(df["ecg_row_record"].iloc[i])
                else:
                    arr[i] = sig
                if (i + 1) % 2000 == 0:
                    print(f"  converted {i + 1}/{len(paths)}", flush=True)
        arr.flush()
        del arr
        unreadable_file.write_text("".join(f"{name}\n" for name in unreadable))
    # Unreadable records keep their (all zero) row in signals.npy but are left out of the manifest.
    unreadable = set(unreadable_file.read_text().split()) if unreadable_file.exists() else set()
    manifest = build_manifest(df)
    manifest = manifest[~df["ecg_row_record"].isin(unreadable).values].reset_index(drop=True)
    if unreadable:
        print(f"  excluded {len(unreadable)} unreadable records: {sorted(unreadable)}")
    store = write_manifest(out, manifest)
    m = store.manifest
    print(f"wrote {out}: {len(m)} ECGs, {m.patient_uid.nunique()} patients, splits {m.split.value_counts().to_dict()}")
    for c in store.label_columns():
        v = m[c]
        by_split = {s: int((v[m.split == s] == 1).sum()) for s in ("train", "val", "test")}
        print(f"  {c:20s} pos={int((v == 1).sum()):6d} neg={int((v == 0).sum()):6d} masked={int(v.isna().sum()):6d} pos by split {by_split}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder with csv/CSV/train.csv and row_data/")
    ap.add_argument("--out", required=True, type=Path, help="output store directory")
    ap.add_argument("--labels-only", action="store_true", help="rebuild manifest.csv without reconverting signals")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    convert(args.src, args.out, labels_only=args.labels_only, workers=args.workers)


if __name__ == "__main__":
    main()
