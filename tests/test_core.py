import numpy as np
import pandas as pd
import pytest

from ecgai.core import FS, LEADS, N_SAMPLES, SignalStore, label_col
from ecgai.data import ptbxl
from ecgai.data.signal_utils import normalize_lead_name, to_canonical
from ecgai.data.store import create_signal_array, write_manifest
from ecgai.meta import ModelMeta, TaskMeta, risk_band
from ecgai.preprocess import PreprocessSpec, decode_image, letterbox, preprocess, to_gray
from ecgai.tasks import TASK_KEYS, TASKS


def test_task_registry_is_consistent():
    assert len(set(TASK_KEYS)) == len(TASKS)
    assert {t.group for t in TASKS} <= {"target", "finding", "aux"}
    assert {t.kind for t in TASKS} <= {"diagnosis", "risk"}


def test_to_canonical_resamples_reorders_and_pads():
    fs = 500
    t = np.arange(0, 8 * fs) / fs  # 8 s, shorter than the canonical 10 s
    names = ["V6", "AVR", "I"]
    sig = np.stack([0.5 * np.sin(2 * np.pi * 5 * t), np.full_like(t, -1.0), 1.5 * np.sin(2 * np.pi * 1 * t)], axis=1)
    out = to_canonical(sig, fs, names)
    assert out.shape == (12, N_SAMPLES) and out.dtype == np.int16
    n = 8 * FS
    # I: 1 Hz sine, 1.5 mV amplitude, in microvolts
    expected = 1500 * np.sin(2 * np.pi * 1 * np.arange(n) / FS)
    assert np.abs(out[LEADS.index("I"), 50 : n - 50] - expected[50 : n - 50]).max() < 15
    assert abs(out[LEADS.index("aVR"), 100 : n - 100].mean() + 1000) < 5
    assert np.abs(out[LEADS.index("V6"), 100 : n - 100]).max() == pytest.approx(500, abs=10)
    assert not out[LEADS.index("II")].any()  # absent lead stays zero
    assert not out[:, n + 5 :].any()  # padded tail is zero


def test_to_canonical_clips_and_handles_nan():
    sig = np.full((N_SAMPLES, 1), 100.0)  # 100 mV, far outside int16 microvolts
    sig[10, 0] = np.nan
    out = to_canonical(sig, FS, ["II"])
    assert out[LEADS.index("II")].max() == 32767
    assert out[LEADS.index("II"), 10] == 0


def test_normalize_lead_name():
    assert normalize_lead_name("AVF") == "aVF"
    assert normalize_lead_name(" v3 ") == "V3"
    assert normalize_lead_name("ii") == "II"


def test_to_gray_matches_documented_fixed_point_formula():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    r, g, b = (img[..., i].astype(np.int64) for i in range(3))
    expected = ((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14).astype(np.uint8)
    np.testing.assert_array_equal(to_gray(img), expected)
    assert to_gray(expected) is expected  # gray input passes through


def test_letterbox_preserves_aspect_and_pads():
    img = np.zeros((100, 400), np.uint8)  # wide black image
    out = letterbox(img, 320, 448, pad_value=255)
    assert out.shape == (320, 448)
    new_h = 112  # round_half_up(100 * 448 / 400)
    top = (320 - new_h) // 2
    assert (out[:top] == 255).all() and (out[top + new_h :] == 255).all()
    assert (out[top : top + new_h] == 0).all()
    # tall image pads left and right
    out2 = letterbox(np.zeros((400, 100), np.uint8), 320, 448)
    assert (out2[:, :100] == 255).all() and (out2[:, 224] == 0).all()


def test_letterbox_upscales_small_images():
    out = letterbox(np.full((10, 14), 7, np.uint8), 320, 448)
    assert out.shape == (320, 448) and (out == 7).all()


def test_preprocess_shape_and_normalization():
    spec = PreprocessSpec(height=64, width=96)
    x = preprocess(np.full((64, 96, 3), 255, np.uint8), spec)
    assert x.shape == (1, 1, 64, 96) and x.dtype == np.float32
    assert np.allclose(x, (1.0 - spec.mean) / spec.std, atol=1e-5)
    assert PreprocessSpec.from_dict(spec.to_dict()) == spec
    assert spec.to_dict()["channels"] == 1


def test_decode_image_composites_alpha_on_white():
    import io

    from PIL import Image

    rgba = np.zeros((4, 4, 4), np.uint8)  # fully transparent black
    rgba[0, 0] = (10, 20, 30, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    out = decode_image(buf.getvalue())
    assert out.shape == (4, 4, 3)
    assert tuple(out[0, 0]) == (10, 20, 30) and tuple(out[1, 1]) == (255, 255, 255)


def test_model_meta_roundtrip_and_response(tmp_path):
    tasks = [TaskMeta.from_registry(k) for k in ("omi", "lvh", "aux_male", "amyloid")]
    tasks[0].trained = True
    tasks[0].calibration = {"a": 2.0, "b": -1.0}
    tasks[0].thresholds = {"sens90": {"threshold": 0.1, "sensitivity": 0.9, "specificity": 0.6}, "spec90": {"threshold": 0.4, "sensitivity": 0.7, "specificity": 0.9}}
    tasks[1].trained = True
    tasks[1].calibration = {"a": 1.0, "b": 0.0}
    tasks[2].trained = True
    tasks[2].calibration = {"a": 1.0, "b": 0.0}
    meta = ModelMeta(model_name="t", created_utc="2026-01-01T00:00:00Z", backbone="x", preprocess=PreprocessSpec().to_dict(), tasks=tasks)
    path = tmp_path / "model_meta.json"
    meta.save(path)
    loaded = ModelMeta.load(path)
    assert loaded.to_dict() == meta.to_dict()

    logits = np.array([1.0, 0.0, 3.0, 5.0])
    probs = loaded.probabilities(logits)
    assert probs[0] == pytest.approx(1 / (1 + np.exp(-1.0)))  # sigmoid(2 * 1 - 1)
    assert probs[1] == pytest.approx(0.5) and np.isnan(probs[3])

    resp = loaded.predict_response(logits)
    assert [p["key"] for p in resp["predictions"]] == ["omi", "lvh"]  # aux hidden, untrained excluded
    assert resp["predictions"][0]["band"] == "high" and resp["predictions"][1]["band"] is None
    assert [u["key"] for u in resp["unavailable"]] == ["amyloid"]
    assert risk_band(0.2, tasks[0].thresholds) == "intermediate" and risk_band(0.05, tasks[0].thresholds) == "low"

    tasks[1].calibration = None  # trained without calibration is invalid
    with pytest.raises(ValueError, match="calibration"):
        meta.validate()


def _ptbxl_row(scp, s1=None, s2=None, age=60, sex=0, pacemaker=None, fold=1, patient=1):
    return dict(scp=scp, infarction_stadium1=s1, infarction_stadium2=s2, age=age, sex=sex, pacemaker=pacemaker, strat_fold=fold, patient_id=patient)


def test_ptbxl_label_rules():
    rows = [
        _ptbxl_row({"NORM": 100.0, "SR": 0.0}),  # 0 normal
        _ptbxl_row({"IMI": 100.0}, s1="Stadium I"),  # 1 acute MI
        _ptbxl_row({"ASMI": 80.0}, s1="Stadium III"),  # 2 old MI: negative for acute
        _ptbxl_row({"IMI": 35.0}),  # 3 uncertain MI: masked
        _ptbxl_row({"INJAS": 100.0}),  # 4 injury only: masked for MI and acute, positive ischemic
        _ptbxl_row({"AFIB": 0.0, "VCLVH": 0.0}),  # 5 AF with voltage criteria only
        _ptbxl_row({"ASMI": 100.0}, s1="unknown"),  # 6 unstaged MI: masked for acute
        _ptbxl_row({"LVH": 100.0, "1AVB": 100.0}, age=300, sex=1, pacemaker="ja, pacemaker"),  # 7
        _ptbxl_row({"WPW": 100.0}, s1="Stadium I"),  # 8 acute stage from report text, no MI code: masked
        _ptbxl_row({"NORM": 100.0, "AFIB": 0.0}),  # 9 NORM next to AF: not a normal ECG
        _ptbxl_row({"NORM": 80.0}, pacemaker="ja, nan"),  # 10 pacemaker noted without the word
    ]
    db = pd.DataFrame(rows)
    y = ptbxl.build_labels(db)

    def col(task):
        return y[label_col(task)].tolist()

    nan = float("nan")
    assert col("normal_ecg")[:2] == [1.0, 0.0]
    np.testing.assert_array_equal(col("mi_any"), [0.0, 1.0, 1.0, nan, nan, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(col("acute_mi_pattern"), [0.0, 1.0, 0.0, nan, nan, 0.0, nan, 0.0, nan, 0.0, 0.0])
    assert np.isnan(col("normal_ecg")[9]) and col("afib_flutter")[9] == 1.0
    assert col("paced")[10] == 1.0 and np.isnan(col("normal_ecg")[10])
    assert col("ischemic_sttc")[4] == 1.0 and col("ischemic_sttc")[0] == 0.0
    assert col("afib_flutter")[5] == 1.0 and col("afib_flutter")[0] == 0.0
    assert np.isnan(col("lvh")[5]) and col("lvh")[7] == 1.0 and col("lvh")[0] == 0.0
    assert col("av_block_1")[7] == 1.0
    assert col("paced")[7] == 1.0 and col("paced")[0] == 0.0
    assert col("aux_male")[0] == 1.0 and col("aux_male")[7] == 0.0
    assert col("aux_age_gt75")[7] == 1.0 and col("aux_age_gt75")[0] == 0.0  # age 300 means over 89


def test_store_roundtrip_and_leakage_check(tmp_path):
    arr = create_signal_array(tmp_path, 3)
    arr[1, 0, :] = 1234
    arr.flush()
    del arr
    manifest = pd.DataFrame(
        {
            "ecg_uid": ["t:1", "t:2", "t:3"],
            "dataset": "t",
            "patient_uid": ["t:a", "t:a", "t:b"],
            "split": ["train", "train", "test"],
            "sig_index": [0, 1, 2],
            "age": [50.0, np.nan, 70.0],
            "sex": ["M", "", "F"],
            label_col("lvh"): [1.0, 0.0, np.nan],
        }
    )
    store = write_manifest(tmp_path, manifest)
    assert isinstance(store, SignalStore)
    assert store.signal_mv(1)[0, 0] == pytest.approx(1.234)
    assert store.label_columns() == [label_col("lvh")]
    assert store.manifest["sex"].tolist() == ["M", "", "F"]

    leaky = manifest.copy()
    leaky.loc[1, "split"] = "test"  # patient t:a now in two splits
    with pytest.raises(ValueError, match="more than one split"):
        write_manifest(tmp_path, leaky)

    bad = manifest.copy()
    bad[label_col("not_a_task")] = 0.0
    with pytest.raises(ValueError, match="task registry"):
        write_manifest(tmp_path, bad)


def test_remove_held_tail_stretches_only_padded_records():
    from ecgai.data.signal_utils import remove_held_tail

    t = np.arange(5000) / 500.0
    clean = np.stack([np.sin(2 * np.pi * 1.3 * t), 0.5 * np.cos(2 * np.pi * 7.0 * t)], axis=1)
    same, removed = remove_held_tail(clean)
    assert removed == 0 and same is not None and np.array_equal(same, clean)

    padded = clean.copy()
    padded[-52:] = padded[-53]  # the last 52 samples repeat the last real one
    fixed, removed = remove_held_tail(padded)
    assert removed == 52 and fixed.shape == padded.shape
    # No frozen tail is left, the start is untouched, and the result is the real part stretched by about 1%.
    assert not np.all(fixed[-10:] == fixed[-1])
    np.testing.assert_allclose(fixed[0], clean[0], atol=1e-9)
    np.testing.assert_allclose(fixed[-1], padded[-53], atol=1e-9)
    stretched_t = np.linspace(0.0, (5000 - 52 - 1) / 500.0, 5000)
    expected = np.stack([np.sin(2 * np.pi * 1.3 * stretched_t), 0.5 * np.cos(2 * np.pi * 7.0 * stretched_t)], axis=1)
    np.testing.assert_allclose(fixed, expected, atol=2e-4)

    flat = np.zeros((5000, 2))
    assert remove_held_tail(flat)[1] == 0
