"""EchoNext v1.1.1 (PhysioNet, restricted access) to a signal store with echo-derived labels.

Source: https://physionet.org/content/echonext/ (100,000 ECGs from 36,286 adults at Columbia).
A positive ECG was recorded within one year before an echocardiogram showing the disease; a
negative ECG is any ECG before the patient's most recent echocardiogram without it. Access needs a PhysioNet
account and a signed data use agreement, and the licence is research use only, so this adapter
was written from the published file description and tested on synthetic files only. Check the
printed sanity numbers the first time it runs on the real data.

Usage:
    python -m ecgai.data.echonext --src data/raw/echonext --out data/processed/echonext

Expected files in --src (names from the PhysioNet data description):
    EchoNext_metadata_100k.csv
    EchoNext_<split>_waveforms.npy   for split in train, val, test (no_split is not used)

Waveforms are stored as float arrays [N, 1, 2500, 12] at 250 Hz in the lead order I, II, III,
aVR, aVL, aVF, V1 to V6. Rows of each split file follow the order of that split's rows in the
metadata file.

Undoing the published normalization
-----------------------------------
The released waveforms are not in millivolts. The authors' public preprocessing code removes
baseline wander with a median filter, clips every lead to fixed bounds and z-scores it with fixed
per-lead constants (waveform_normalization_params.json in their IntroECG repository). The raw
unit is the GE MUSE sample value, which is 4.88 microvolts per unit on standard MUSE exports.
This adapter inverts the z-score with the same constants (NORM_MEAN, NORM_STD below) and applies
4.88 microvolts per unit. The clipping cannot be undone: the tallest R and deepest S waves are
flattened at roughly the 0.1 and 99.9 percentiles, which matters for voltage criteria.
Pass --uv-per-unit if your copy uses another amplitude resolution.

Label rules
-----------
lvsd           lvef_lte_45_flag               LVEF at or below 45%
lv_wall_thick  lvwt_gte_13_flag               septum or posterior wall at or above 1.3 cm
shd            shd_moderate_or_greater_flag   any moderate or greater structural disease
aux_*          sex and age bands
A missing flag stays missing (masked). Splits are the authors' own (patient level).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecgai.core import N_LEADS, N_SAMPLES, label_col
from ecgai.data.store import create_signal_array, write_manifest

DATASET = "echonext"
METADATA_FILE = "EchoNext_metadata_100k.csv"
USED_SPLITS = ("train", "val", "test")
MUSE_UV_PER_UNIT = 4.88

# Per-lead constants published with the EchoNext mini-model (lead order I, II, III, aVR, aVL, aVF, V1..V6).
NORM_MEAN = np.array(
    [5.438902932045533, 4.386144027595723, -0.8828521117626768, -4.901228423594343, 3.179303315626078,
     1.718962497412901, -4.3853678923766815, -1.4991789389444636, -0.2390101635046568, 3.622168549154881,
     5.396823627457744, 5.660982479475681]
)
NORM_STD = np.array(
    [32.4283237955487, 31.37262367036232, 30.155474930762434, 28.126380180199195, 27.097711990189254,
     26.148743373957526, 37.739210938823206, 52.792504469040814, 56.75138860280555, 49.90223860158139,
     45.001427330308026, 39.06606103398455]
)

LABEL_FLAGS = {
    "lvsd": "lvef_lte_45_flag",
    "lv_wall_thick": "lvwt_gte_13_flag",
    "shd": "shd_moderate_or_greater_flag",
}


def waveform_file(split: str) -> str:
    return f"EchoNext_{split}_waveforms.npy"


def denormalize(block: np.ndarray, uv_per_unit: float = MUSE_UV_PER_UNIT) -> np.ndarray:
    """Released waveforms [n, 1, 2500, 12] (z-scored) to int16 microvolts [n, 12, 2500]."""
    x = np.asarray(block, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (1, N_SAMPLES, N_LEADS):
        raise ValueError(f"expected [n, 1, {N_SAMPLES}, {N_LEADS}], got {x.shape}")
    units = x[:, 0] * NORM_STD.astype(np.float32) + NORM_MEAN.astype(np.float32)
    uv = np.clip(np.rint(units * uv_per_unit), -32768, 32767).astype(np.int16)
    return np.ascontiguousarray(uv.transpose(0, 2, 1))


def _flag(series: pd.Series) -> pd.Series:
    """0/1 flag column to float with missing values kept as NaN."""
    v = pd.to_numeric(series, errors="coerce").astype(float)
    return v.where(v.isin([0.0, 1.0]))


def build_labels(meta: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=meta.index)
    for key, col in LABEL_FLAGS.items():
        out[label_col(key)] = _flag(meta[col])
    sex = meta["sex"].astype(str).str.strip().str.lower()
    male = pd.Series(np.nan, index=meta.index)
    male[sex.isin(["male", "m", "1"])] = 1.0
    male[sex.isin(["female", "f", "0"])] = 0.0
    out[label_col("aux_male")] = male
    age = pd.to_numeric(meta["age_at_ecg"], errors="coerce").astype(float)
    for thr in (40, 60, 75):
        out[label_col(f"aux_age_gt{thr}")] = (age > thr).astype(float).where(age.notna())
    return out


def build_manifest(meta: pd.DataFrame) -> pd.DataFrame:
    """Manifest for metadata rows of the used splits. `row_in_split` is the row in that split's array."""
    meta = meta[meta["split"].isin(USED_SPLITS)].copy()
    meta["row_in_split"] = meta.groupby("split").cumcount()
    labels = build_labels(meta)
    sex = meta["sex"].astype(str).str.strip().str.lower()
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{DATASET}:{s}:{i}" for s, i in zip(meta["split"], meta["row_in_split"])],
            "dataset": DATASET,
            "patient_uid": [f"{DATASET}:{p}" for p in meta["patient_key"]],
            "split": meta["split"].values,
            "sig_index": np.arange(len(meta)),
            "age": pd.to_numeric(meta["age_at_ecg"], errors="coerce").astype(float).values,
            "sex": np.where(sex.isin(["male", "m", "1"]), "M", np.where(sex.isin(["female", "f", "0"]), "F", "")),
        },
        index=meta.index,
    )
    manifest = pd.concat([manifest, labels], axis=1)
    manifest["row_in_split"] = meta["row_in_split"].values
    return manifest.reset_index(drop=True)


def drop_leaking_patients(manifest: pd.DataFrame) -> pd.DataFrame:
    """Keep each patient in one split only (test first, then val), in case the release overlaps."""
    rank = manifest["split"].map({"test": 0, "val": 1, "train": 2})
    best = rank.groupby(manifest["patient_uid"]).transform("min")
    return manifest[rank == best]


def convert(src: Path, out: Path, uv_per_unit: float = MUSE_UV_PER_UNIT, chunk: int = 2000) -> None:
    meta = pd.read_csv(src / METADATA_FILE, low_memory=False)
    manifest = build_manifest(meta)
    arr = create_signal_array(out, len(manifest))
    for split in USED_SPLITS:
        rows = manifest[manifest["split"] == split]
        wave = np.load(src / waveform_file(split), mmap_mode="r", allow_pickle=False)
        if wave.shape[0] != len(rows):
            raise ValueError(f"{waveform_file(split)} has {wave.shape[0]} rows, metadata has {len(rows)} {split} rows")
        sig_index = rows["sig_index"].to_numpy()
        for start in range(0, len(rows), chunk):
            stop = min(start + chunk, len(rows))
            arr[sig_index[start:stop]] = denormalize(wave[start:stop], uv_per_unit)
        print(f"  {split}: {len(rows)} ECGs", flush=True)
    arr.flush()
    sample = np.asarray(arr[: min(len(manifest), 2000)], dtype=np.float32) / 1000.0
    del arr
    kept = drop_leaking_patients(manifest)
    if len(kept) != len(manifest):
        print(f"  dropped {len(manifest) - len(kept)} ECGs of patients listed in more than one split")
    store = write_manifest(out, kept.reset_index(drop=True))
    m = store.manifest
    print(f"wrote {len(m)} ECGs from {m['patient_uid'].nunique()} patients to {out}")
    print(m["split"].value_counts().to_string())
    for c in store.label_columns():
        print(f"  {c}: pos {int((m[c] == 1).sum())}, neg {int((m[c] == 0).sum())}, masked {int(m[c].isna().sum())}")
    # Sanity numbers: a typical adult ECG has a lead II peak-to-peak near 1 to 2 mV.
    p2p = np.median(sample.max(axis=2) - sample.min(axis=2), axis=0)
    print("  median peak-to-peak per lead (mV): " + ", ".join(f"{v:.2f}" for v in p2p))
    print("  expect about 1 to 2 mV in lead II. Very different values mean --uv-per-unit is wrong.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uv-per-unit", type=float, default=MUSE_UV_PER_UNIT)
    a = ap.parse_args()
    convert(a.src, a.out, a.uv_per_unit)


if __name__ == "__main__":
    main()
