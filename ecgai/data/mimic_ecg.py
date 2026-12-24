"""MIMIC-IV-ECG v1.0 (PhysioNet, open access, ODbL) to a signal store with future-AF labels.

Source: https://physionet.org/content/mimic-iv-ecg/1.0/ (800,035 ten-second 500 Hz 12-lead ECGs
from 161,352 patients). The open release has waveforms, ECG times and the ECG machine's own
statements. It has no diagnoses, age or sex (those need credentialed MIMIC-IV), so every label
here comes from the machine statements and the timing of a patient's ECGs.

Three steps, each restartable:

    python -m ecgai.data.mimic_ecg plan     --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg
    python -m ecgai.data.mimic_ecg download --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg
    python -m ecgai.data.mimic_ecg convert  --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg

`plan` needs machine_measurements.csv and record_list.csv in --src. It labels all ECGs, picks a
subset and writes <out>/selection.csv. `download` fetches only the selected waveforms into
<src>/files/. `convert` writes the signal store from whatever has been downloaded.

ECG times
---------
Times are taken from record_list.csv, which agrees with the waveform headers. The ecg_time column
of machine_measurements.csv must not be used: for about 2% of ECGs its date is shifted by a
different offset than the rest of the patient's ECGs, which breaks intervals within a patient.
MIMIC dates are shifted per patient, so only intervals within a patient mean anything.

Label rules
-----------
Each ECG is classified from its machine statements:
    AF, definite   a statement names atrial fibrillation or flutter with no qualifier
    AF, uncertain  the statement is qualified ("possible", "probable", "consider", "?")
    sinus          a sinus rhythm, bradycardia, tachycardia or arrhythmia statement
    paced          any pacing statement
    poor quality   unsuitable or faulty leads, lead reversal, missing leads, quality warnings

af_risk_1y, af_risk_5y  (H = 1 or 5 years)
    Index ECGs are sinus ECGs with no AF statement, no pacing and no quality warning, recorded
    strictly before the patient's first AF statement of any kind. Positives and negatives are held
    to the same follow-up rule: the patient must have an ECG at or beyond H after the index ECG.
    positive  first definite AF ECG more than 30 days and at most H after the index ECG
    negative  no AF statement (definite or uncertain) up to H
    masked    follow-up shorter than H; any AF statement within 30 days (a blanking window: AF
              that soon is usually paroxysmal AF already present, not future AF); or only
              uncertain AF inside the horizon
afib_flutter  1 definite AF, masked when uncertain or poor quality, else 0

Known limits (also in the dataset card): AF is defined by the ECG machine, not a cardiologist;
"no earlier AF" only means no AF on an earlier ECG in this hospital system; follow-up exists only
through later ECGs, so the labelled population is patients who kept returning to this hospital.

Sampling
--------
Validation and test: one randomly chosen labelled index ECG per patient, so both splits have the
natural label prevalence and need no weights for metrics or calibration.
Training: positives are oversampled (at most `cap` index ECGs per patient per stratum).
All splits also get ECGs in AF for the current-rhythm head.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ecgai.core import label_col
from ecgai.data.signal_utils import read_wfdb, to_canonical
from ecgai.data.store import create_signal_array, write_manifest

DATASET = "mimic_iv_ecg"
BASE_URL = "https://physionet.org/files/mimic-iv-ecg/1.0/"
N_REPORTS = 18
REPORT_COLS = [f"report_{i}" for i in range(N_REPORTS)]
HORIZONS_DAYS = {"af_risk_1y": 365.25, "af_risk_5y": 5 * 365.25}
BLANKING_DAYS = 30.0
MAX_SPAN_YEARS = 12.0  # record_list.csv spans at most about 11 years per patient
EXPECTED_DAT_BYTES = 12 * 5000 * 2

_AF = re.compile(r"atrial fib|atrial flutter|afib|a-flutter|\bflutter|\baf\b")
_NOT_AF = re.compile(r"ventricular flutter")
_QUALIFIER = re.compile(r"possible|probable|consider|\?|cannot rule out|suspect|questionable")
_SINUS = re.compile(r"^(normal |marked |irregular |slow |fast )?sinus (rhythm|bradycardia|tachycardia|arrhythmia)")
_PACED = re.compile(r"pacing|paced|pacemaker")
_NOT_PACED = re.compile(r"wandering atrial pacemaker")
_POOR = re.compile(
    r"unsuitable for analysis|data quality|poor quality|lead reversal|electrode reversal|leads reversed"
    r"|leads are missing|missing lead|missing data|not enough leads|pacer detection suspended|artifact"
    r"|analysis error|measurement error|sequence error|technical error|technically unsatisfactory"
    r"|faulty v|omitted from analysis|dextrocardia"
)


def normalize_statement(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip().rstrip(".").strip()


def classify_statement(text: str) -> dict[str, bool]:
    """Flags for one machine statement."""
    s = normalize_statement(text)
    af = bool(_AF.search(s)) and not _NOT_AF.search(s)
    uncertain = af and bool(_QUALIFIER.search(s))
    return {
        "af_definite": af and not uncertain,
        "af_uncertain": uncertain,
        "sinus": bool(_SINUS.match(s)),
        "paced": bool(_PACED.search(s)) and not _NOT_PACED.search(s),
        "poor_quality": bool(_POOR.search(s)),
    }


FLAGS = ("af_definite", "af_uncertain", "sinus", "paced", "poor_quality")


def classify_reports(reports: pd.DataFrame) -> pd.DataFrame:
    """Per-ECG flags from the report_* columns. Classifies each distinct statement once."""
    cols = [c for c in REPORT_COLS if c in reports.columns]
    values = pd.unique(reports[cols].values.ravel())
    table = {v: classify_statement(v) for v in values if isinstance(v, str)}
    out = pd.DataFrame({f: np.zeros(len(reports), dtype=bool) for f in FLAGS}, index=reports.index)
    for c in cols:
        col = reports[c]
        for f in FLAGS:
            hit = {v for v, flags in table.items() if flags[f]}
            out[f] |= col.isin(hit).values
    return out


def patient_split(subject_id) -> str:
    """Deterministic patient-level split from a hash of the id (80% train, 10% val, 10% test)."""
    bucket = int(hashlib.sha1(f"{DATASET}:{subject_id}".encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else ("val" if bucket == 1 else "train")


def build_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add label columns to a frame with subject_id, ecg_time (datetime) and the FLAGS columns.

    Returns a copy with y_af_risk_1y, y_af_risk_5y, y_afib_flutter, plus `index_eligible`,
    `days_to_af` (to the first definite AF ECG) and `followup_days` (to the patient's last ECG).
    """
    d = df.copy()
    t = d["ecg_time"]
    any_af = d["af_definite"] | d["af_uncertain"]
    by = d["subject_id"]
    first_any = t.where(any_af).groupby(by).transform("min")
    first_def = t.where(d["af_definite"]).groupby(by).transform("min")
    last = t.groupby(by).transform("max")
    first = t.groupby(by).transform("min")
    span_years = ((last - first) / pd.Timedelta(days=365.25)).max()
    if span_years > MAX_SPAN_YEARS:
        raise ValueError(
            f"a patient's ECGs span {span_years:.1f} years. ECG times must come from record_list.csv, "
            "not from machine_measurements.csv (see the module docstring)."
        )
    day = pd.Timedelta(days=1)
    d["days_to_af"] = (first_def - t) / day
    days_to_any = (first_any - t) / day
    d["followup_days"] = (last - t) / day
    eligible = d["sinus"] & ~any_af & ~d["paced"] & ~d["poor_quality"] & (first_any.isna() | (t < first_any))
    d["index_eligible"] = eligible
    blanked = days_to_any <= BLANKING_DAYS
    for key, horizon in HORIZONS_DAYS.items():
        followed = eligible & (d["followup_days"] >= horizon) & ~blanked
        pos = followed & (d["days_to_af"] > BLANKING_DAYS) & (d["days_to_af"] <= horizon)
        neg = followed & (days_to_any.isna() | (days_to_any > horizon))
        y = pd.Series(np.nan, index=d.index)
        y[neg] = 0.0
        y[pos] = 1.0
        d[label_col(key)] = y
    af = pd.Series(0.0, index=d.index)
    af[d["poor_quality"] | d["af_uncertain"]] = np.nan
    af[d["af_definite"]] = 1.0
    d[label_col("afib_flutter")] = af
    return d


def _cap_per_subject(d: pd.DataFrame, cap: int, rng: np.random.Generator) -> pd.DataFrame:
    """At most `cap` rows per subject, chosen at random."""
    order = rng.permutation(len(d))
    shuffled = d.iloc[order]
    return shuffled[shuffled.groupby("subject_id").cumcount() < cap]


def select_subset(
    labelled: pd.DataFrame,
    n_pos: int = 9000,
    n_neg: int = 11000,
    n_eval: int = 5000,
    n_af: int = 2000,
    cap: int = 3,
    seed: int = 0,
) -> pd.DataFrame:
    """Pick the ECGs to download. Needs a `split` column (patient level).

    val, test  up to `n_eval` patients each, one random labelled index ECG per patient (natural prevalence)
    train      positives share `n_pos` and negatives share `n_neg`, split over the (1 year, 5 year)
               label strata in proportion to their size, at most `cap` ECGs per patient per stratum
    all        `n_af` ECGs in definite AF (one per patient) for the current-rhythm head, stratum "af"
    """
    rng = np.random.default_rng(seed)
    y1, y5 = labelled[label_col("af_risk_1y")], labelled[label_col("af_risk_5y")]
    has_label = y1.notna() | y5.notna()
    pool = labelled[has_label].copy()
    pool["stratum"] = (
        y1[has_label].map({0.0: "n", 1.0: "p"}).fillna("u") + y5[has_label].map({0.0: "n", 1.0: "p"}).fillna("u")
    )
    picks = []
    for split in ("val", "test"):
        part = _cap_per_subject(pool[pool["split"] == split], 1, rng)
        picks.append(part.iloc[:n_eval])
    train = pool[pool["split"] == "train"]
    positive = train["stratum"].str.contains("p")
    for is_pos, budget in ((True, n_pos), (False, n_neg)):
        part = train[positive == is_pos]
        sizes = part["stratum"].value_counts()
        for stratum, size in sizes.items():
            want = int(round(budget * size / sizes.sum()))
            cand = _cap_per_subject(part[part["stratum"] == stratum], cap, rng)
            picks.append(cand.iloc[: min(want, len(cand))])
    selected = pd.concat(picks)
    af = labelled[(labelled[label_col("afib_flutter")] == 1.0) & ~labelled["poor_quality"]]
    af = af[~af.index.isin(selected.index)]
    af = _cap_per_subject(af, 1, rng).iloc[:n_af].copy()
    af["stratum"] = "af"
    selected = pd.concat([selected, af])
    return selected.sort_values(["subject_id", "ecg_time"]).reset_index(drop=True)


def load_tables(src: Path) -> pd.DataFrame:
    """Machine statements joined with record_list.csv (times and paths), with flags, labels and splits."""
    mm = pd.read_csv(
        src / "machine_measurements.csv",
        usecols=["subject_id", "study_id"] + REPORT_COLS,
        dtype={c: str for c in REPORT_COLS},
        low_memory=False,
    )
    flags = classify_reports(mm)
    df = pd.concat([mm[["subject_id", "study_id"]], flags], axis=1)
    rec = pd.read_csv(src / "record_list.csv", usecols=["study_id", "ecg_time", "path"])
    rec["ecg_time"] = pd.to_datetime(rec["ecg_time"])
    df = df.merge(rec, on="study_id", how="inner", validate="one_to_one")
    df = build_labels(df)
    split_of = {s: patient_split(s) for s in df["subject_id"].unique()}
    df["split"] = df["subject_id"].map(split_of)
    return df


def plan(src: Path, out: Path, n_pos: int, n_neg: int, n_eval: int, n_af: int, cap: int, seed: int) -> pd.DataFrame:
    labelled = load_tables(src)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(labelled)} ECGs, {labelled['subject_id'].nunique()} patients")
    for f in FLAGS:
        print(f"  {f:13s} {int(labelled[f].sum())}")
    print(f"  index eligible {int(labelled['index_eligible'].sum())}")
    for key in HORIZONS_DAYS:
        y = labelled[label_col(key)]
        subj = labelled.loc[y == 1, "subject_id"].nunique()
        n_pos_all, n_neg_all = int((y == 1).sum()), int((y == 0).sum())
        print(
            f"  {key}: pos {n_pos_all} ({subj} patients), neg {n_neg_all}, "
            f"prevalence {100 * n_pos_all / max(n_pos_all + n_neg_all, 1):.1f}%, masked {int(y.isna().sum())}"
        )
    selected = select_subset(labelled, n_pos=n_pos, n_neg=n_neg, n_eval=n_eval, n_af=n_af, cap=cap, seed=seed)
    selected.to_csv(out / "selection.csv", index=False)
    print(f"selected {len(selected)} ECGs from {selected['subject_id'].nunique()} patients -> {out / 'selection.csv'}")
    print(pd.crosstab(selected["stratum"], selected["split"]).to_string())
    return selected


def _fetch_one(args) -> tuple[str, bool, str]:
    import requests

    rel, dst, session_box = args
    session = session_box.setdefault("s", requests.Session())
    for ext, want in ((".hea", None), (".dat", EXPECTED_DAT_BYTES)):
        target = dst / (rel + ext)
        if target.exists() and target.stat().st_size > 0 and (want is None or target.stat().st_size == want):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        err = ""
        for attempt in range(5):
            try:
                r = session.get(BASE_URL + rel + ext, timeout=60)
                if r.status_code == 200 and len(r.content) > 0:
                    tmp = target.with_suffix(target.suffix + ".part")
                    tmp.write_bytes(r.content)
                    tmp.replace(target)
                    err = ""
                    break
                err = f"HTTP {r.status_code}"
                if r.status_code == 404:
                    break
            except Exception as e:  # network errors are retried
                err = type(e).__name__
            time.sleep(2 * (attempt + 1))
        if err:
            return rel, False, err
    return rel, True, ""


def download(src: Path, out: Path, workers: int = 12, limit: int | None = None) -> None:
    """Fetch the .hea and .dat of every selected record into <src>/<path>. Safe to rerun."""
    import threading

    selected = pd.read_csv(out / "selection.csv")
    rels = selected["path"].tolist()[:limit]
    local = threading.local()

    def job(rel):
        return _fetch_one((rel, src, local.__dict__))

    failed, done, start = [], 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        for rel, ok, err in pool.map(job, rels):
            done += 1
            if not ok:
                failed.append(f"{rel}\t{err}")
            if done % 500 == 0 or done == len(rels):
                rate = done / max(time.time() - start, 1e-6)
                print(f"  {done}/{len(rels)} records, {len(failed)} failed, {rate:.1f}/s", flush=True)
    (out / "download_failed.txt").write_text("".join(f"{line}\n" for line in failed))
    print(f"download finished: {len(rels) - len(failed)} ok, {len(failed)} failed")


def _read_record(path: str) -> np.ndarray | None:
    try:
        sig, fs, names = read_wfdb(path)
        return to_canonical(sig, fs, names)
    except Exception:
        return None


def build_manifest(selected: pd.DataFrame) -> pd.DataFrame:
    """Manifest rows for selected ECGs (sig_index is filled by the caller)."""
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{DATASET}:{s}" for s in selected["study_id"]],
            "dataset": DATASET,
            "patient_uid": [f"{DATASET}:{s}" for s in selected["subject_id"]],
            "split": [patient_split(s) for s in selected["subject_id"]],
            "sig_index": np.arange(len(selected)),
            "age": np.nan,
            "sex": "",
        }
    )
    # The pacing flag is not exported as a label: paced ECGs are never index ECGs, so in this subset
    # pacing would only ever appear together with AF.
    for key in ("af_risk_1y", "af_risk_5y", "afib_flutter"):
        manifest[label_col(key)] = selected[label_col(key)].astype(float).values
    for extra in ("days_to_af", "followup_days", "stratum"):
        manifest[extra] = selected[extra].values
    return manifest


def convert(src: Path, out: Path, workers: int = 4) -> None:
    selected = pd.read_csv(out / "selection.csv")
    have = [
        (src / (p + ".hea")).exists() and (src / (p + ".dat")).exists() and (src / (p + ".dat")).stat().st_size == EXPECTED_DAT_BYTES
        for p in selected["path"]
    ]
    selected = selected[have].reset_index(drop=True)
    print(f"{len(selected)} selected records are on disk")
    arr = create_signal_array(out, len(selected))
    paths = [str(src / p) for p in selected["path"]]
    bad = []
    with Pool(workers) as pool:
        for i, sig in enumerate(pool.imap(_read_record, paths, chunksize=64)):
            if sig is None:
                bad.append(i)
            else:
                arr[i] = sig
            if (i + 1) % 2000 == 0:
                print(f"  converted {i + 1}/{len(paths)}", flush=True)
    arr.flush()
    del arr
    manifest = build_manifest(selected)
    if bad:
        print(f"  excluded {len(bad)} unreadable records")
        manifest = manifest.drop(index=bad).reset_index(drop=True)
    store = write_manifest(out, manifest)
    m = store.manifest
    print(f"wrote {len(m)} ECGs from {m['patient_uid'].nunique()} patients to {out}")
    print(m["split"].value_counts().to_string())
    for c in store.label_columns():
        print(f"  {c}: pos {int((m[c] == 1).sum())}, neg {int((m[c] == 0).sum())}, masked {int(m[c].isna().sum())}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "download", "convert"):
        p = sub.add_parser(name)
        p.add_argument("--src", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "plan":
            p.add_argument("--n-pos", type=int, default=9000, help="training positives")
            p.add_argument("--n-neg", type=int, default=11000, help="training negatives")
            p.add_argument("--n-eval", type=int, default=5000, help="patients in each of val and test")
            p.add_argument("--n-af", type=int, default=2000, help="ECGs in AF for the current-rhythm head")
            p.add_argument("--cap", type=int, default=3, help="max training ECGs per patient per stratum")
            p.add_argument("--seed", type=int, default=0)
        if name == "download":
            p.add_argument("--workers", type=int, default=12)
            p.add_argument("--limit", type=int, default=None)
        if name == "convert":
            p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a.src, a.out, a.n_pos, a.n_neg, a.n_eval, a.n_af, a.cap, a.seed)
    elif a.cmd == "download":
        download(a.src, a.out, a.workers, a.limit)
    else:
        convert(a.src, a.out, a.workers)


if __name__ == "__main__":
    main()
