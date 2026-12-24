"""Write a dummy model for developing and testing the web app and the server.

    .venv/bin/python scripts/make_dummy_model.py [--out web/model] [--seed 0]

Creates two files that follow the same contract as a real export (ecgai/meta.py):

    model.onnx        a tiny convolutional network with RANDOM weights
                      input  "image"  float32 [N, 1, 320, 448]   (N is dynamic)
                      output "logits" float32 [N, T]             (T = number of registry tasks)
    model_meta.json   ModelMeta (schema version 2) with model_name "dummy-untrained": every
                      registry task in TASK_KEYS order, with a mix of states so the UI can be
                      built against all of them (thresholds with band counts and held-out test
                      rates, thresholds without test rates, inverted thresholds of a strong
                      head, a rare finding whose "high" band holds few positives, no thresholds,
                      no metrics, metrics with missing values, untrained), and an input_check
                      block.

The numbers this model produces have no meaning. All metrics, thresholds, counts, and dataset
sizes in the metadata are made up. The output is deterministic for a given seed and needs
neither torch nor timm: the graph is assembled with onnx.helper from numpy weights.

Input check head (ecgai.tasks.INPUT_CHECK_TASK). So that the interface can be tested in all
three states (usable image, blank image, image flagged as not an ECG), this one head is not
random. It is a fixed rule on the mean brightness of the model input: a bright picture (mean
gray level above about 160 of 255, like paper with thin traces) passes, a darker picture is
flagged as "not an ECG page". The rule knows nothing about ECGs.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.data.cards import CARDS  # noqa: E402
from ecgai.meta import INPUT_NAME, OUTPUT_NAME, ModelMeta, TaskMeta  # noqa: E402
from ecgai.preprocess import PreprocessSpec  # noqa: E402
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS  # noqa: E402

MODEL_NAME = "dummy-untrained"
CREATED_UTC = "2026-01-01T00:00:00Z"  # fixed so the output is reproducible
OPSET = 17
IR_VERSION = 8  # the ONNX IR version that introduced opset 17; readable by every recent runtime

# (out_channels, kernel, stride) of the three conv layers.
_LAYERS = ((8, 7, 4), (16, 3, 2), (24, 3, 2))

# Tasks left untrained in the dummy. The clinical targets here need credentialed or private
# labels in reality; low_voltage is included so the UI also sees an untrained finding.
UNTRAINED = ("lv_wall_thick", "hcm", "amyloid", "af_risk_1y", "af_risk_5y", "low_voltage")

# The input check head of the dummy: logit = gain * (mean of the normalized input - cut).
# The cut is the normalized value of gray level 160: (160 / 255 - 0.449) / 0.226.
INPUT_CHECK_GAIN = 6.0
INPUT_CHECK_CUT = 0.79
INPUT_CHECK = {
    "task": INPUT_CHECK_TASK,
    "threshold": 0.5,
    "ecg_pass_rate": 0.991,
    "non_ecg_reject_rate": 0.968,
    "n_ecg": 4000,
    "n_non_ecg": 4000,
}

# Which made-up datasets "trained" each task (keys of ecgai.data.cards.CARDS).
_SOURCES = {
    "omi": ["chongqing"],
    "acute_mi": ["chongqing"],
    "lvsd": ["echonext"],
    "shd": ["echonext"],
    "afib_flutter": ["ptbxl"],
    "aux_male": ["ptbxl", "chongqing", "echonext"],
    "aux_age_gt40": ["ptbxl", "chongqing", "echonext"],
    "aux_age_gt60": ["ptbxl", "chongqing", "echonext"],
    "aux_age_gt75": ["ptbxl", "chongqing", "echonext"],
}
_N_TRAIN = {"ptbxl": 17400, "chongqing": 14000, "echonext": 72000}

NOTES = (
    "Placeholder for interface development. The network has random weights and was never trained, "
    "so every number it produces is meaningless. All metrics, thresholds, counts, and dataset sizes "
    "shown for this model are invented. The input check of this placeholder is a fixed brightness "
    "rule (bright pictures pass, dark pictures are flagged) and does not recognise ECGs. "
    "A trained export replaces model.onnx and model_meta.json."
)


def build_onnx(n_tasks: int, spec: PreprocessSpec, seed: int) -> onnx.ModelProto:
    """Random conv net: 3 x (Conv, Relu), global average pool, linear head with n_tasks outputs.

    The head also sees one extra feature, the mean of the input picture. Only the input check
    head uses it (and uses nothing else), see the module docstring.
    """
    rng = np.random.default_rng(seed)
    nodes, initializers = [], []
    prev, in_ch = INPUT_NAME, 1
    for i, (out_ch, k, stride) in enumerate(_LAYERS):
        # He initialization keeps activations at a sensible scale through the ReLUs.
        w = rng.standard_normal((out_ch, in_ch, k, k)) * np.sqrt(2.0 / (in_ch * k * k))
        b = rng.standard_normal(out_ch) * 0.1
        initializers += [
            numpy_helper.from_array(w.astype(np.float32), f"conv{i}.weight"),
            numpy_helper.from_array(b.astype(np.float32), f"conv{i}.bias"),
        ]
        nodes.append(
            helper.make_node(
                "Conv", [prev, f"conv{i}.weight", f"conv{i}.bias"], [f"conv{i}"],
                kernel_shape=[k, k], strides=[stride, stride], pads=[k // 2] * 4, name=f"conv{i}",
            )
        )
        nodes.append(helper.make_node("Relu", [f"conv{i}"], [f"relu{i}"], name=f"relu{i}"))
        prev, in_ch = f"relu{i}", out_ch
    nodes.append(helper.make_node("GlobalAveragePool", [prev], ["pooled"], name="pool"))
    nodes.append(helper.make_node("Flatten", ["pooled"], ["conv_features"], axis=1, name="flatten"))
    nodes.append(helper.make_node("GlobalAveragePool", [INPUT_NAME], ["input_mean"], name="input_mean"))
    nodes.append(helper.make_node("Flatten", ["input_mean"], ["brightness"], axis=1, name="flatten_mean"))
    nodes.append(helper.make_node("Concat", ["conv_features", "brightness"], ["features"], axis=1, name="concat"))
    # Head: a gain above 1 makes the logits respond visibly to the picture; the bias spreads the
    # tasks over the probability range so a typical image shows low, intermediate, and high rows.
    # The last weight column belongs to the brightness feature and is zero for the random heads.
    head_w = np.zeros((n_tasks, in_ch + 1))
    head_w[:, :in_ch] = rng.standard_normal((n_tasks, in_ch)) * (4.0 / np.sqrt(in_ch))
    head_b = rng.uniform(-3.0, 3.0, size=n_tasks)
    check = TASK_KEYS.index(INPUT_CHECK_TASK)
    head_w[check, :] = 0.0
    head_w[check, in_ch] = INPUT_CHECK_GAIN
    head_b[check] = -INPUT_CHECK_GAIN * INPUT_CHECK_CUT
    initializers += [
        numpy_helper.from_array(head_w.astype(np.float32), "head.weight"),
        numpy_helper.from_array(head_b.astype(np.float32), "head.bias"),
    ]
    nodes.append(helper.make_node("Gemm", ["features", "head.weight", "head.bias"], [OUTPUT_NAME], transB=1, name="head"))

    graph = helper.make_graph(
        nodes,
        "dummy_ecg_image_model",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, ["batch", 1, spec.height, spec.width])],
        [helper.make_tensor_value_info(OUTPUT_NAME, TensorProto.FLOAT, ["batch", n_tasks])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="ecgai.make_dummy_model")
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    return model


def _metric(rng: np.random.Generator, auroc: float, n: int, prevalence: float, interval: bool = True) -> dict:
    """One made-up metric block in the shape documented in ecgai/meta.py."""
    n_pos = max(int(round(n * prevalence)), 1)
    out = {"auroc": round(auroc, 3)}
    if interval:
        half = 1.2 / np.sqrt(n_pos) * 0.5
        out["auroc_lo"] = round(max(auroc - half, 0.5), 3)
        out["auroc_hi"] = round(min(auroc + half, 0.999), 3)
    out["auprc"] = round(float(np.clip(prevalence + (auroc - 0.5) * 1.2 * (1 - prevalence) * rng.uniform(0.6, 0.9), 0, 1)), 3)
    out["n"] = int(n)
    out["n_pos"] = int(n_pos)
    return out


def _split_block(n_pos: int, n_neg: int, sens90: dict, spec90: dict) -> dict:
    """Band counts for one data split, and the rates at the two cuts that follow from them.

    sens90 and spec90 hold "threshold" and the wanted "sensitivity" and "specificity". The
    point with the lower threshold bounds the low band, the other one bounds the high band
    (the rule of ecgai.meta.risk_band). The wanted rates are turned into whole counts, and
    the returned rates are computed back from those counts, so counts and rates always agree.

    Returns {"sens90": {"sensitivity", "specificity"}, "spec90": {...}, "n_pos", "n_neg", "bands"}.
    """
    lo, hi = sorted((sens90, spec90), key=lambda point: point["threshold"])
    low_pos = int(round(n_pos * (1.0 - lo["sensitivity"])))
    low_neg = int(round(n_neg * lo["specificity"]))
    high_pos = min(int(round(n_pos * hi["sensitivity"])), n_pos - low_pos)
    high_neg = min(int(round(n_neg * (1.0 - hi["specificity"]))), n_neg - low_neg)
    mid_pos = n_pos - low_pos - high_pos
    mid_neg = n_neg - low_neg - high_neg
    rates = {
        id(lo): {"sensitivity": round(1.0 - low_pos / n_pos, 4), "specificity": round(low_neg / n_neg, 4)},
        id(hi): {"sensitivity": round(high_pos / n_pos, 4), "specificity": round(1.0 - high_neg / n_neg, 4)},
    }
    return {
        "sens90": rates[id(sens90)],
        "spec90": rates[id(spec90)],
        "n_pos": n_pos,
        "n_neg": n_neg,
        "bands": {
            "low": {"n": low_pos + low_neg, "n_pos": low_pos},
            "intermediate": {"n": mid_pos + mid_neg, "n_pos": mid_pos},
            "high": {"n": high_pos + high_neg, "n_pos": high_pos},
        },
    }


def _thresholds(
    sens90: float,
    spec90: float,
    spec_at_sens90: float,
    sens_at_spec90: float,
    n_pos: int,
    n_neg: int,
    test: tuple[int, int] | None = None,
) -> dict:
    """A made-up thresholds object in the shape documented in ecgai/meta.py.

    sens90, spec90: the two thresholds. spec_at_sens90, sens_at_spec90: the other rate at each.
    n_pos, n_neg: validation counts. test: (n_pos, n_neg) of a held-out test split, or None for
    "test": null. Test rates are set a little below the validation rates, as they would be.
    """
    # The smallest rates of at least 90% that the counts allow, as the real threshold search gives.
    a = {"threshold": sens90, "sensitivity": math.ceil(0.9 * n_pos) / n_pos, "specificity": spec_at_sens90}
    b = {"threshold": spec90, "sensitivity": sens_at_spec90, "specificity": math.ceil(0.9 * n_neg) / n_neg}
    val = _split_block(n_pos, n_neg, a, b)
    out = {
        "sens90": {"threshold": sens90, **val["sens90"]},
        "spec90": {"threshold": spec90, **val["spec90"]},
        "n_pos": n_pos,
        "n_neg": n_neg,
        "bands": val["bands"],
        "test": None,
    }
    if test is not None:
        t_pos, t_neg = test
        ta = {"threshold": sens90, "sensitivity": a["sensitivity"] - 0.027, "specificity": spec_at_sens90 - 0.012}
        tb = {"threshold": spec90, "sensitivity": sens_at_spec90 - 0.031, "specificity": b["specificity"] - 0.014}
        out["test"] = _split_block(t_pos, t_neg, ta, tb)
    return out


def build_meta(spec: PreprocessSpec, seed: int) -> ModelMeta:
    """Metadata covering every UI state. All numbers are invented."""
    rng = np.random.default_rng(seed + 1)
    tasks: list[TaskMeta] = []
    for key in TASK_KEYS:
        t = TaskMeta.from_registry(key)
        if key in UNTRAINED:
            tasks.append(t)
            continue
        t.trained = True
        # The input check head learns from generated pictures, as in a real export ("synthetic").
        t.train_sources = ["synthetic"] if key == INPUT_CHECK_TASK else list(_SOURCES.get(key, ["ptbxl"]))
        if key == INPUT_CHECK_TASK:
            # The hidden input check head: calibration only (see INPUT_CHECK for its threshold).
            t.calibration = {"a": 1.0, "b": 0.0}
            tasks.append(t)
            continue
        t.calibration = {"a": round(float(rng.uniform(0.8, 1.3)), 4), "b": round(float(rng.uniform(-0.6, 0.2)), 4)}
        n = int(rng.integers(1500, 9000))
        prevalence = float(rng.uniform(0.03, 0.3))
        auroc = float(rng.uniform(0.78, 0.96))
        # Same condition names as a real export (ecgai.train.export): held-out test ECGs
        # rendered as clean pages and as simulated photos.
        t.metrics = {
            "test_clean": _metric(rng, auroc, n, prevalence),
            "test_photo": _metric(rng, auroc - float(rng.uniform(0.01, 0.05)), n, prevalence),
        }
        lo = round(round(float(rng.uniform(0.05, 0.2)), 4) + 0.00005, 5)  # not a round number, like a midpoint
        hi = round(round(float(rng.uniform(0.35, 0.6)), 4) + 0.00005, 5)
        n_val = int(rng.integers(1500, 9000))
        val_pos = max(int(round(n_val * prevalence)), 20)
        n_pos = t.metrics["test_clean"]["n_pos"]
        t.thresholds = _thresholds(
            lo,
            hi,
            round(float(rng.uniform(0.45, 0.8)), 3),
            round(float(rng.uniform(0.5, 0.85)), 3),
            val_pos,
            n_val - val_pos,
            test=(n_pos, n - n_pos),
        )
        tasks.append(t)

    by_key = {t.key: t for t in tasks}
    # A strong head: the 90% sensitivity threshold sits above the 90% specificity threshold.
    # Under the band rule the lower one bounds "low" and the higher one bounds "high".
    by_key["shd"].thresholds = _thresholds(0.41235, 0.22415, 0.95, 0.96, 640, 2360, test=(310, 1190))
    # A rare finding with a good head: both thresholds are tiny, so "high" starts below 2% and
    # most ECGs in the high band do not have the finding.
    by_key["acute_mi_pattern"].thresholds = _thresholds(0.00415, 0.01285, 0.71, 0.82, 26, 2154, test=(22, 1978))
    # A single metric condition without a confidence interval and with few positives.
    by_key["acute_mi_pattern"].metrics = {"test_clean": _metric(rng, 0.91, 2000, 0.011, interval=False)}
    # Thresholds from validation only: no held-out test rates ("test": null).
    lvh = by_key["lvh"].thresholds
    by_key["lvh"].thresholds = {**lvh, "test": None}
    # Calibrated but without thresholds (too few validation positives): the band is null.
    by_key["afib_flutter"].thresholds = None
    # Trained with neither metrics nor thresholds.
    by_key["av_block_1"].metrics = None
    by_key["av_block_1"].thresholds = None
    # Metric values that could not be computed are null (no positives in that condition).
    by_key["paced"].metrics["test_photo"] = {"auroc": None, "auroc_lo": None, "auroc_hi": None, "auprc": None, "n": 37, "n_pos": 0}

    used = sorted({s for t in tasks if t.trained for s in t.train_sources})
    datasets = [{**CARDS[k].to_dict(), "n_train": _N_TRAIN[k]} for k in ("ptbxl", "chongqing", "echonext") if k in used]
    return ModelMeta(
        model_name=MODEL_NAME,
        created_utc=CREATED_UTC,
        backbone="dummy convnet (3 conv layers, random weights)",
        preprocess=spec.to_dict(),
        tasks=tasks,
        datasets=datasets,
        notes=NOTES,
        input_check=dict(INPUT_CHECK),
    )


def build_dummy(out_dir: str | Path = ROOT / "web" / "model", seed: int = 0) -> tuple[Path, Path]:
    """Write model.onnx and model_meta.json into out_dir and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = PreprocessSpec()
    meta = build_meta(spec, seed)
    model = build_onnx(len(meta.tasks), spec, seed)
    onnx_path, meta_path = out_dir / "model.onnx", out_dir / "model_meta.json"
    onnx_path.write_bytes(model.SerializeToString(deterministic=True))
    meta.save(meta_path)
    return onnx_path, meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a dummy model.onnx and model_meta.json.")
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "model", help="output directory (default: web/model)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    onnx_path, meta_path = build_dummy(args.out, args.seed)
    meta = ModelMeta.load(meta_path)
    trained = [t.key for t in meta.tasks if t.trained]
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size} bytes)")
    print(f"wrote {meta_path} ({len(meta.tasks)} tasks, {len(trained)} trained, {len(meta.tasks) - len(trained)} untrained)")


if __name__ == "__main__":
    main()
