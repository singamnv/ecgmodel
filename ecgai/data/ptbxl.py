"""PTB-XL (open access, CC BY 4.0) to the canonical signal store, with task labels.

Usage:
    python -m ecgai.data.ptbxl --src <ptb-xl root> --out data/processed/ptbxl
    python -m ecgai.data.ptbxl --src <ptb-xl root> --out data/processed/ptbxl --labels-only

Label rules
-----------
PTB-XL annotates each ECG with SCP statements and a likelihood (0 to 100). Diagnostic statements
carry likelihoods of 15, 35, 50, 80, or 100. Rhythm and form statements carry 0, which means
"stated, likelihood not given".

For a task defined by a set of diagnostic codes:
    positive  any code stated with likelihood >= 50, or stated with likelihood 0
    unknown   no positive code, but a code stated with likelihood 15 or 35 (masked, NaN)
    negative  none of the codes stated

Splits follow the dataset's recommended patient-stratified folds: 1 to 8 train, 9 val, 10 test.

OMI negatives
-------------
PTB-XL has no angiography, so it cannot supply OMI positives. Training rows with no infarction of
any age, no acute MI pattern and no ischemic ST-T statement are used as OMI negatives (normal ECGs
and non-ischemic abnormal ECGs such as bundle branch block, hypertrophy and pacing), so the OMI head
also sees a second ECG source. Validation and test rows stay unlabeled for OMI: OMI metrics and
calibration come only from the angiography cohort.
"""
from __future__ import annotations

import argparse
import ast
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ecgai.core import label_col
from ecgai.data.signal_utils import read_wfdb, remove_held_tail, to_canonical
from ecgai.data.store import create_signal_array, write_manifest

DATASET = "ptbxl"

MI_CODES = ("IMI", "ASMI", "ILMI", "AMI", "ALMI", "LMI", "IPLMI", "IPMI", "PMI")
INJURY_CODES = ("INJAS", "INJAL", "INJIN", "INJLA", "INJIL")
ISCHEMIC_CODES = ("ISC_", "ISCAL", "ISCIN", "ISCIL", "ISCAS", "ISCLA", "ISCAN") + INJURY_CODES
ACUTE_STAGES = ("Stadium I", "Stadium I-II")
SUBACUTE_OR_UNKNOWN_STAGES = ("Stadium II", "unknown")


def _state(codes: dict[str, float], wanted: tuple[str, ...]) -> float:
    """1.0 positive, NaN uncertain, 0.0 absent, following the module docstring."""
    uncertain = False
    for c in wanted:
        if c in codes:
            lik = float(codes[c])
            if lik >= 50 or lik == 0:
                return 1.0
            uncertain = True
    return float("nan") if uncertain else 0.0


def build_labels(db: pd.DataFrame) -> pd.DataFrame:
    """Compute y_<task> columns for every PTB-XL row. db is ptbxl_database.csv with parsed scp codes."""
    codes = db["scp"]
    out = pd.DataFrame(index=db.index)

    out[label_col("normal_ecg")] = codes.map(lambda d: _state(d, ("NORM",)))
    out[label_col("lbbb")] = codes.map(lambda d: _state(d, ("CLBBB",)))
    out[label_col("rbbb")] = codes.map(lambda d: _state(d, ("CRBBB",)))
    out[label_col("afib_flutter")] = codes.map(lambda d: _state(d, ("AFIB", "AFLT")))
    out[label_col("low_voltage")] = codes.map(lambda d: _state(d, ("LVOLT",)))
    out[label_col("ischemic_sttc")] = codes.map(lambda d: _state(d, ISCHEMIC_CODES))

    # MI of any age. Subendocardial injury statements alone are not counted as infarction: masked.
    mi = codes.map(lambda d: _state(d, MI_CODES))
    injury_only = codes.map(lambda d: _state(d, INJURY_CODES) == 1.0) & (mi == 0.0)
    mi = mi.mask(injury_only, np.nan)
    out[label_col("mi_any")] = mi

    # Acute MI pattern: acute stage on either infarction stadium field AND a confirmed MI statement.
    # The stadium fields are parsed from report text, including unconfirmed device reports, and
    # without the MI requirement they label WPW and LBBB tracings as acute MI. Acute stage without
    # a confirmed MI code, subacute or unstaged MI, and isolated injury statements are masked.
    s1 = db["infarction_stadium1"].fillna("")
    s2 = db["infarction_stadium2"].fillna("")
    acute_stage = s1.isin(ACUTE_STAGES) | s2.isin(ACUTE_STAGES)
    acute = acute_stage & (mi == 1.0)
    ambiguous = (
        s1.isin(SUBACUTE_OR_UNKNOWN_STAGES) | s2.isin(SUBACUTE_OR_UNKNOWN_STAGES) | injury_only | mi.isna() | acute_stage
    ) & ~acute
    y_acute = pd.Series(0.0, index=db.index)
    y_acute[ambiguous] = np.nan
    y_acute[acute] = 1.0
    out[label_col("acute_mi_pattern")] = y_acute

    # LVH: voltage criteria alone (a form statement) is not a diagnosis of LVH, so mask it.
    lvh = codes.map(lambda d: _state(d, ("LVH",)))
    voltage_only = codes.map(lambda d: ("VCLVH" in d) or ("HVOLT" in d)) & (lvh == 0.0)
    out[label_col("lvh")] = lvh.mask(voltage_only, np.nan)

    # First degree AV block: a bare "prolonged PR" form statement is masked.
    avb = codes.map(lambda d: _state(d, ("1AVB",)))
    pr_only = codes.map(lambda d: "LPR" in d) & (avb == 0.0)
    out[label_col("av_block_1")] = avb.mask(pr_only, np.nan)

    paced = codes.map(lambda d: _state(d, ("PACE",)))
    pm_text = db["pacemaker"].fillna("").str.strip().str.lower()
    pm_field = pm_text.str.contains("pacemaker") | pm_text.str.startswith("ja")
    out[label_col("paced")] = paced.where(~pm_field, 1.0)

    # Normal ECG: in PTB-XL the NORM statement describes morphology and can sit next to a rhythm or
    # form finding (AF, first degree block, low voltage). Those ECGs are not "normal" for a reader,
    # so the label is masked whenever another finding head of the same ECG is positive.
    other = ["afib_flutter", "low_voltage", "ischemic_sttc", "mi_any", "acute_mi_pattern", "lvh", "av_block_1", "lbbb", "rbbb", "paced"]
    any_other = pd.concat([out[label_col(k)] == 1.0 for k in other], axis=1).any(axis=1)
    normal = out[label_col("normal_ecg")]
    out[label_col("normal_ecg")] = normal.mask((normal == 1.0) & any_other, np.nan)

    # Auxiliary heads. PTB-XL codes sex as 0 = male, 1 = female, and ages above 89 as 300.
    age = db["age"].astype(float).mask(db["age"] >= 200, 90.0)
    out[label_col("aux_male")] = (db["sex"] == 0).astype(float)
    for thr in (40, 60, 75):
        out[label_col(f"aux_age_gt{thr}")] = (age > thr).astype(float).where(age.notna(), np.nan)
    return out


def _read_record(path: str) -> np.ndarray:
    sig, fs, names = read_wfdb(path)
    sig, _ = remove_held_tail(sig)  # every PTB-XL record ends with about 0.1 s of a repeated sample
    return to_canonical(sig, fs, names)


def load_database(src: Path) -> pd.DataFrame:
    db = pd.read_csv(src / "ptbxl_database.csv", index_col="ecg_id")
    db["scp"] = db["scp_codes"].map(ast.literal_eval)
    return db.sort_index()


def build_manifest(db: pd.DataFrame) -> pd.DataFrame:
    age = db["age"].astype(float).mask(db["age"] >= 200, 90.0)
    split = db["strat_fold"].map(lambda f: "test" if f == 10 else ("val" if f == 9 else "train"))
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{DATASET}:{i}" for i in db.index],
            "dataset": DATASET,
            "patient_uid": [f"{DATASET}:{int(p)}" for p in db["patient_id"]],
            "split": split.values,
            "sig_index": np.arange(len(db)),
            "age": age.values,
            "sex": np.where(db["sex"].values == 0, "M", "F"),
        },
        index=db.index,
    )
    labels = build_labels(db)
    labels[label_col("omi")] = omi_negatives(labels, split)
    return pd.concat([manifest, labels], axis=1).reset_index(drop=True)


def omi_negatives(labels: pd.DataFrame, split: pd.Series) -> pd.Series:
    """0.0 for training rows that are clean non-ischemic ECGs, NaN everywhere else (see module docstring)."""
    clean = (
        (labels[label_col("mi_any")] == 0.0)
        & (labels[label_col("acute_mi_pattern")] == 0.0)
        & (labels[label_col("ischemic_sttc")] == 0.0)
    )
    y = pd.Series(np.nan, index=labels.index)
    y[clean.values & (split.values == "train")] = 0.0
    return y


def convert(src: Path, out: Path, labels_only: bool = False, workers: int = 4) -> None:
    db = load_database(src)
    if not labels_only:
        arr = create_signal_array(out, len(db))
        paths = [str(src / f) for f in db["filename_hr"]]
        with Pool(workers) as pool:
            for i, sig in enumerate(pool.imap(_read_record, paths, chunksize=64)):
                arr[i] = sig
                if (i + 1) % 2000 == 0:
                    print(f"  converted {i + 1}/{len(paths)}", flush=True)
        arr.flush()
        del arr
    store = write_manifest(out, build_manifest(db))
    m = store.manifest
    print(f"wrote {out}: {len(m)} ECGs, {m.patient_uid.nunique()} patients, splits {m.split.value_counts().to_dict()}")
    for c in store.label_columns():
        v = m[c]
        print(f"  {c:24s} pos={int((v == 1).sum()):6d} neg={int((v == 0).sum()):6d} masked={int(v.isna().sum()):6d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="PTB-XL root directory (contains ptbxl_database.csv)")
    ap.add_argument("--out", required=True, type=Path, help="output store directory")
    ap.add_argument("--labels-only", action="store_true", help="rebuild manifest.csv without reconverting signals")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    convert(args.src, args.out, labels_only=args.labels_only, workers=args.workers)


if __name__ == "__main__":
    main()
