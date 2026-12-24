"""Write a dummy model for developing and testing the web app and the server.

    .venv/bin/python scripts/make_dummy_model.py [--out web/model] [--seed 0]

Creates two files that follow the same contract as a real export (ecgai/meta.py):

    model.onnx        a tiny convolutional network with RANDOM weights
                      input  "image"  float32 [N, 1, 320, 448]   (N is dynamic)
                      output "logits" float32 [N, T]             (T = number of registry tasks)
    model_meta.json   ModelMeta with model_name "dummy-untrained": every registry task in
                      TASK_KEYS order, with a mix of states so the UI can be built against all
                      of them (trained with full metrics, trained without thresholds, trained
                      without metrics, a strong model with no intermediate band, untrained).

The numbers this model produces have no meaning. All metrics, thresholds, and dataset sizes in
the metadata are made up. The output is deterministic for a given seed and needs neither torch
nor timm: the graph is assembled with onnx.helper from numpy weights.
"""
from __future__ import annotations

import argparse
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
from ecgai.tasks import TASK_KEYS  # noqa: E402

MODEL_NAME = "dummy-untrained"
CREATED_UTC = "2026-01-01T00:00:00Z"  # fixed so the output is reproducible
OPSET = 17
IR_VERSION = 8  # the ONNX IR version that introduced opset 17; readable by every recent runtime

# (out_channels, kernel, stride) of the three conv layers.
_LAYERS = ((8, 7, 4), (16, 3, 2), (24, 3, 2))

# Tasks left untrained in the dummy. The clinical targets here need credentialed or private
# labels in reality; low_voltage is included so the UI also sees an untrained finding.
UNTRAINED = ("lv_wall_thick", "hcm", "amyloid", "af_risk_1y", "af_risk_5y", "low_voltage")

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
    "so every number it produces is meaningless. All metrics, thresholds, and dataset sizes shown "
    "for this model are invented. A trained export replaces model.onnx and model_meta.json."
)


def build_onnx(n_tasks: int, spec: PreprocessSpec, seed: int) -> onnx.ModelProto:
    """Random conv net: 3 x (Conv, Relu), global average pool, linear head with n_tasks outputs."""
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
    nodes.append(helper.make_node("Flatten", ["pooled"], ["features"], axis=1, name="flatten"))
    # Head: a gain above 1 makes the logits respond visibly to the picture; the bias spreads the
    # tasks over the probability range so a typical image shows low, intermediate, and high rows.
    head_w = rng.standard_normal((n_tasks, in_ch)) * (4.0 / np.sqrt(in_ch))
    head_b = rng.uniform(-3.0, 3.0, size=n_tasks)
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
    """One made-up validation metric block in the shape documented in ecgai/meta.py."""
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


def _thresholds(sens90: float, spec90: float, spec_at_sens90: float, sens_at_spec90: float) -> dict:
    return {
        "sens90": {"threshold": sens90, "sensitivity": 0.9, "specificity": spec_at_sens90},
        "spec90": {"threshold": spec90, "sensitivity": sens_at_spec90, "specificity": 0.9},
    }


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
        t.calibration = {"a": round(float(rng.uniform(0.8, 1.3)), 4), "b": round(float(rng.uniform(-0.6, 0.2)), 4)}
        t.train_sources = list(_SOURCES.get(key, ["ptbxl"]))
        n = int(rng.integers(1500, 9000))
        prevalence = float(rng.uniform(0.03, 0.3))
        auroc = float(rng.uniform(0.78, 0.96))
        t.metrics = {
            "clean": _metric(rng, auroc, n, prevalence),
            "photo": _metric(rng, auroc - float(rng.uniform(0.01, 0.05)), n, prevalence),
        }
        lo = round(float(rng.uniform(0.05, 0.2)), 3)
        hi = round(float(rng.uniform(0.35, 0.6)), 3)
        t.thresholds = _thresholds(lo, hi, round(float(rng.uniform(0.45, 0.8)), 3), round(float(rng.uniform(0.5, 0.85)), 3))
        tasks.append(t)

    by_key = {t.key: t for t in tasks}
    # A strong model: the 90% sensitivity threshold sits above the 90% specificity threshold,
    # so there is no intermediate band.
    by_key["shd"].thresholds = _thresholds(0.41, 0.22, 0.95, 0.96)
    # Calibrated but without thresholds: the band is null and the chip is hidden.
    by_key["afib_flutter"].thresholds = None
    # Trained with neither metrics nor thresholds.
    by_key["av_block_1"].metrics = None
    by_key["av_block_1"].thresholds = None
    # A single metric condition without a confidence interval and with few positives.
    by_key["acute_mi_pattern"].metrics = {"clean": _metric(rng, 0.91, 2180, 0.012, interval=False)}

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
