"""Dataset adapter tests on synthetic inputs (no downloads needed)."""
import numpy as np
import pandas as pd
import pytest

from ecgai.core import N_LEADS, N_SAMPLES, SignalStore, label_col
from ecgai.data import chongqing, echonext, mimic_ecg


# ---------------------------------------------------------------- Chongqing

def test_chongqing_labels_mask_late_omi():
    df = pd.DataFrame(
        {
            "OMI": [1, 1, 0, 0],
            "AMI": [1, 1, 1, 0],
            "Time_Interval": [30, 3000, 5000, 10],
            "age": [39, 61, 80, 55],
            "gender": [1, 0, 1, 0],
        }
    )
    y = chongqing.build_labels(df)
    omi = y[label_col("omi")].tolist()
    assert omi[0] == 1.0 and np.isnan(omi[1]) and omi[2] == 0.0 and omi[3] == 0.0
    assert y[label_col("acute_mi")].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert y[label_col("aux_male")].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert y[label_col("aux_age_gt60")].tolist() == [0.0, 1.0, 1.0, 0.0]
    # Outside the training split the 24 h window applies to negatives as well.
    y_eval = chongqing.build_labels(df, pd.Series(["val", "test", "val", "test"]))[label_col("omi")].tolist()
    assert y_eval[0] == 1.0 and np.isnan(y_eval[1]) and np.isnan(y_eval[2]) and y_eval[3] == 0.0
    y_train = chongqing.build_labels(df, pd.Series(["train"] * 4))[label_col("omi")].tolist()
    assert y_train[2] == 0.0 and np.isnan(y_train[1])


def test_patient_splits_are_deterministic_and_roughly_80_10_10():
    for mod in (chongqing, mimic_ecg):
        splits = pd.Series([mod.patient_split(str(i)) for i in range(5000)])
        assert splits.tolist() == [mod.patient_split(str(i)) for i in range(5000)]
        frac = splits.value_counts(normalize=True)
        assert 0.75 < frac["train"] < 0.85 and 0.07 < frac["val"] < 0.13 and 0.07 < frac["test"] < 0.13


# ---------------------------------------------------------------- MIMIC-IV-ECG

@pytest.mark.parametrize(
    "text, flag",
    [
        ("Atrial fibrillation with rapid ventricular response.", "af_definite"),
        ("Atrial flutter with 4:1 A-V block", "af_definite"),
        ("Afib/flut and V-paced complexes", "af_definite"),
        ("Possible atrial flutter", "af_uncertain"),
        ("Probable atrial fibrillation with PVC(s)", "af_uncertain"),
        ("Probable sinus tachycardia.consider flutter and/or 2:1 A-V block", "af_uncertain"),
        ("Sinus rhythm.", "sinus"),
        ("Sinus bradycardia with 1st degree A-V block", "sinus"),
        ("Pacemaker rhythm - no further analysis", "paced"),
        ("Ventricular pacing", "paced"),
        ("Lead(s) unsuitable for analysis: V1", "poor_quality"),
        ("Analysis error", "poor_quality"),
        ("Possible faulty V2 - omitted from analysis", "poor_quality"),
        ("Faulty V2 - omitted from analysis", "poor_quality"),
        ("Possible sequence error: V2,V3 omitted", "poor_quality"),
        ("Suggests dextrocardia", "poor_quality"),
        ("Poor quality data, interpretation may be affected", "poor_quality"),
        ("Limb leads reversed. The report below takes this into account", "poor_quality"),
        ("A-V dual-paced complexes, A-noncapt due to AF", "af_definite"),
        ("--- Warning: Data quality may affect interpretation ---", "poor_quality"),
        ("--- Suspect arm lead reversal - only aVF, V1-V6 analyzed ---", "poor_quality"),
    ],
)
def test_mimic_statement_flags(text, flag):
    assert mimic_ecg.classify_statement(text)[flag]


def test_mimic_statement_negatives():
    c = mimic_ecg.classify_statement
    assert not any(c("Sinus rhythm").get(k) for k in ("af_definite", "af_uncertain", "paced", "poor_quality"))
    assert not c("Sinus or ectopic atrial rhythm")["sinus"]
    assert not c("Probable sinus tachycardia")["sinus"]
    assert not c("Wandering atrial pacemaker")["paced"]
    assert not c("Possible atrial flutter")["af_definite"]
    assert not c("Inferior ST elevation - repeat if myocardial injury is suspected")["poor_quality"]
    assert not c("Ventricular flutter")["af_definite"]


def _mimic_frame(rows):
    """rows: (subject, day, statement)."""
    reports = pd.DataFrame({"report_0": [r[2] for r in rows]})
    flags = mimic_ecg.classify_reports(reports)
    base = pd.DataFrame(
        {
            "subject_id": [r[0] for r in rows],
            "study_id": np.arange(len(rows)),
            "ecg_time": [pd.Timestamp("2150-01-01") + pd.Timedelta(days=r[1]) for r in rows],
        }
    )
    return mimic_ecg.build_labels(pd.concat([base, flags], axis=1))


def test_mimic_af_risk_labels():
    d = _mimic_frame(
        [
            # Patient 1: sinus, AF at day 200, later ECG at day 400 (follow-up beyond 1 year only).
            (1, 0, "Sinus rhythm"),
            (1, 200, "Atrial fibrillation"),
            (1, 400, "Sinus rhythm"),
            # Patient 2: sinus ECGs spanning 6 years, never AF.
            (2, 0, "Sinus rhythm"),
            (2, 500, "Sinus bradycardia"),
            (2, 2200, "Sinus rhythm"),
            # Patient 3: sinus, AF at day 1000, last ECG at day 2000.
            (3, 0, "Sinus rhythm"),
            (3, 1000, "Atrial flutter"),
            (3, 2000, "Atrial fibrillation"),
            # Patient 4: sinus, only an uncertain statement at day 100, follow-up to day 3000.
            (4, 0, "Sinus rhythm"),
            (4, 100, "Possible atrial flutter"),
            (4, 3000, "Sinus rhythm"),
            # Patient 5: paced and poor quality ECGs are never index ECGs.
            (5, 0, "Ventricular pacing"),
            (5, 10, "Lead(s) unsuitable for analysis: V1"),
            (5, 3000, "Sinus rhythm"),
            # Patient 6: AF 10 days after the index ECG (inside the blanking window), then follow-up.
            (6, 0, "Sinus rhythm"),
            (6, 10, "Atrial fibrillation"),
            (6, 2500, "Atrial fibrillation"),
            # Patient 7: AF at day 200 and no later ECG: follow-up never reaches 1 year.
            (7, 0, "Sinus rhythm"),
            (7, 200, "Atrial fibrillation"),
        ]
    )
    y1, y5 = d[label_col("af_risk_1y")].tolist(), d[label_col("af_risk_5y")].tolist()
    # Patient 1: positive at 1 year (follow-up 400 days), 5 year label unknown (follow-up too short).
    assert y1[0] == 1.0 and np.isnan(y5[0])
    assert np.isnan(y1[1]) and np.isnan(y5[1])  # the AF ECG itself
    assert np.isnan(y1[2]) and np.isnan(y5[2])  # sinus after AF is not an index ECG
    assert d["days_to_af"].iloc[0] == 200
    # Patient 2
    assert y1[3] == 0.0 and y5[3] == 0.0
    assert y1[4] == 0.0 and np.isnan(y5[4])  # 1700 days of follow-up: enough for 1 year only
    assert np.isnan(y1[5]) and np.isnan(y5[5])  # last ECG has no follow-up
    # Patient 3: negative at 1 year, positive at 5 years (follow-up 2000 days).
    assert y1[6] == 0.0 and y5[6] == 1.0
    # Patient 4: uncertain AF inside both horizons masks the index ECG
    assert np.isnan(y1[9]) and np.isnan(y5[9])
    assert np.isnan(y1[11])
    # Patient 5
    assert np.isnan(y1[12]) and np.isnan(y1[13])
    # Patient 6: blanked, although follow-up is long
    assert np.isnan(y1[15]) and np.isnan(y5[15])
    # Patient 7: an event without follow-up to the horizon is not a positive
    assert np.isnan(y1[18]) and np.isnan(y5[18])
    # Current rhythm label
    af = d[label_col("afib_flutter")].tolist()
    assert af[1] == 1.0 and af[0] == 0.0 and np.isnan(af[10]) and np.isnan(af[13])


def test_mimic_rejects_inconsistent_times():
    with pytest.raises(ValueError, match="record_list"):
        _mimic_frame([(1, 0, "Sinus rhythm"), (1, 365 * 40, "Sinus rhythm")])


def test_mimic_selection_eval_splits_are_one_per_patient_at_natural_prevalence():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(3000):
        rows.append((s, 0, "Sinus rhythm"))
        rows.append((s, 20, "Sinus rhythm"))
        if rng.random() < 0.2:
            rows.append((s, int(rng.integers(60, 300)), "Atrial fibrillation"))
        rows.append((s, 2500, "Sinus rhythm"))
    d = _mimic_frame(rows)
    d["path"] = [f"files/x/{i}" for i in range(len(d))]
    d["split"] = [mimic_ecg.patient_split(s) for s in d["subject_id"]]
    sel = mimic_ecg.select_subset(d, n_pos=100, n_neg=100, n_eval=10_000, n_af=20, cap=2, seed=1)
    assert not sel["study_id"].duplicated().any()
    y1 = label_col("af_risk_1y")
    for split in ("val", "test"):
        part = sel[(sel["split"] == split) & (sel["stratum"] != "af")]
        assert not part["subject_id"].duplicated().any()
        population = d[(d["split"] == split) & d[y1].notna()].groupby("subject_id")[y1].first()
        assert len(part) == len(population)
        assert part[y1].mean() == pytest.approx(population.mean(), abs=1e-9)
    train = sel[(sel["split"] == "train") & (sel["stratum"] != "af")]
    assert train[y1].mean() > 0.35  # positives are oversampled in training
    assert train.groupby(["subject_id", "stratum"]).size().max() <= 2
    assert (sel["stratum"] == "af").sum() <= 20


# ---------------------------------------------------------------- EchoNext

def _fake_echonext(root, n_by_split):
    rng = np.random.default_rng(0)
    rows = []
    patient = 0
    for split, n in n_by_split.items():
        for i in range(n):
            rows.append(
                {
                    "patient_key": f"p{patient}",
                    "split": split,
                    "sex": "male" if i % 2 else "female",
                    "age_at_ecg": 30 + 10 * (i % 6),
                    "lvef_lte_45_flag": i % 2,
                    "lvwt_gte_13_flag": (i % 3 == 0) * 1,
                    "shd_moderate_or_greater_flag": 1 if i % 2 else 0,
                }
            )
            patient += 1
    meta = pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)  # interleave the splits
    meta.to_csv(root / echonext.METADATA_FILE, index=False)
    truth = {}
    for split, n in n_by_split.items():
        if split == "no_split":
            continue
        mv = rng.normal(0, 0.2, size=(n, N_LEADS, N_SAMPLES)).astype(np.float32)
        units = mv * 1000.0 / echonext.MUSE_UV_PER_UNIT
        z = (units.transpose(0, 2, 1) - echonext.NORM_MEAN) / echonext.NORM_STD
        np.save(root / echonext.waveform_file(split), z[:, None].astype(np.float32))
        truth[split] = mv
    return meta, truth


def test_echonext_denormalize_restores_millivolts():
    mv = np.random.default_rng(1).normal(0, 0.3, size=(3, N_LEADS, N_SAMPLES)).astype(np.float32)
    z = ((mv * 1000.0 / echonext.MUSE_UV_PER_UNIT).transpose(0, 2, 1) - echonext.NORM_MEAN) / echonext.NORM_STD
    uv = echonext.denormalize(z[:, None])
    assert uv.shape == (3, N_LEADS, N_SAMPLES) and uv.dtype == np.int16
    assert np.abs(uv / 1000.0 - mv).max() < 0.002
    with pytest.raises(ValueError):
        echonext.denormalize(np.zeros((2, N_LEADS, N_SAMPLES)))


def test_echonext_convert_synthetic(tmp_path):
    src, out = tmp_path / "raw", tmp_path / "store"
    src.mkdir()
    meta, truth = _fake_echonext(src, {"train": 7, "val": 3, "test": 4, "no_split": 5})
    echonext.convert(src, out)
    store = SignalStore.open(out)
    m = store.manifest
    assert len(m) == 14 and set(m["split"]) == {"train", "val", "test"}
    # Row order inside each split follows the metadata order of that split.
    for split in ("train", "val", "test"):
        rows = m[m["split"] == split].sort_values("row_in_split")
        expected = meta[meta["split"] == split].reset_index(drop=True)
        for k, (_, row) in enumerate(rows.iterrows()):
            assert np.abs(store.signal_mv(row["sig_index"]) - truth[split][k]).max() < 0.002
            assert row[label_col("lvsd")] == expected["lvef_lte_45_flag"].iloc[k]
            assert row[label_col("lv_wall_thick")] == expected["lvwt_gte_13_flag"].iloc[k]
            assert row[label_col("shd")] == expected["shd_moderate_or_greater_flag"].iloc[k]
            assert row["sex"] == ("M" if expected["sex"].iloc[k] == "male" else "F")
    assert set(m[label_col("aux_age_gt60")].unique()) <= {0.0, 1.0}


def test_echonext_missing_flags_are_masked_and_leaks_dropped():
    meta = pd.DataFrame(
        {
            "patient_key": ["a", "a", "b"],
            "split": ["train", "test", "val"],
            "sex": ["female", "female", "unknown"],
            "age_at_ecg": [50, 51, np.nan],
            "lvef_lte_45_flag": [1, 0, np.nan],
            "lvwt_gte_13_flag": [0, 0, 1],
            "shd_moderate_or_greater_flag": [1, 0, 1],
        }
    )
    m = echonext.build_manifest(meta)
    assert np.isnan(m[label_col("lvsd")].iloc[2]) and np.isnan(m[label_col("aux_male")].iloc[2])
    assert np.isnan(m[label_col("aux_age_gt40")].iloc[2])
    kept = echonext.drop_leaking_patients(m)
    assert kept["split"].tolist() == ["test", "val"]


# ---------------------------------------------------------------- PTB-XL

def test_ptbxl_omi_negatives_are_train_only_and_clean():
    from ecgai.data import ptbxl

    labels = pd.DataFrame(
        {
            label_col("mi_any"): [0.0, 0.0, 1.0, 0.0, np.nan, 0.0],
            label_col("acute_mi_pattern"): [0.0, 0.0, 0.0, np.nan, 0.0, 0.0],
            label_col("ischemic_sttc"): [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        }
    )
    split = pd.Series(["train", "val", "train", "train", "train", "train"])
    y = ptbxl.omi_negatives(labels, split).tolist()
    assert y[0] == 0.0
    assert all(np.isnan(v) for v in y[1:])
