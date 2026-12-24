"""Model metadata contract: the model_meta.json file that ships next to model.onnx.

Producers: ecgai.train.export. Consumers: ecgai.serve (Python) and web/app.js (browser).
The ONNX model has one input "image" [N, 1, H, W] float32 (see ecgai.preprocess) and one output
"logits" [N, T] float32, where column t belongs to meta.tasks[t].

Probability for a task:   p = sigmoid(a * logit + b)   with (a, b) from Platt scaling on the
validation split. Untrained tasks have trained = false and must never be shown as predictions.

Risk band for a trained task with thresholds:
    "high"          p >= thresholds.spec90.threshold  (threshold where validation specificity is 90%)
    "intermediate"  p >= thresholds.sens90.threshold  (threshold where validation sensitivity is 90%)
    "low"           otherwise
If sens90.threshold > spec90.threshold (a strong model), there is no intermediate band: p at or
above spec90 is "high", everything else is "low". Without thresholds the band is null.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ecgai.preprocess import PreprocessSpec
from ecgai.tasks import TASK_KEYS, get_task

SCHEMA_VERSION = 1
INPUT_NAME = "image"
OUTPUT_NAME = "logits"

DISCLAIMER = (
    "Research and education use only. Not a medical device and not cleared by any regulator. "
    "Outputs are statistical estimates from an experimental model trained on public datasets and "
    "must not be used to diagnose, treat, or triage patients."
)


@dataclass
class TaskMeta:
    key: str
    name: str
    group: str
    kind: str
    description: str
    trained: bool = False
    calibration: dict | None = None  # {"a": float, "b": float}
    metrics: dict | None = None  # {"<condition>": {"auroc", "auroc_lo", "auroc_hi", "auprc", "n", "n_pos"}}
    thresholds: dict | None = None  # {"sens90": {"threshold","sensitivity","specificity"}, "spec90": {...}}
    train_sources: list[str] = field(default_factory=list)

    @classmethod
    def from_registry(cls, key: str) -> "TaskMeta":
        t = get_task(key)
        return cls(key=t.key, name=t.name, group=t.group, kind=t.kind, description=t.description)


@dataclass
class ModelMeta:
    model_name: str
    created_utc: str
    backbone: str
    preprocess: dict
    tasks: list[TaskMeta]
    datasets: list[dict] = field(default_factory=list)  # {"key","name","license","n_train","citation"}
    notes: str = ""
    disclaimer: str = DISCLAIMER
    schema_version: int = SCHEMA_VERSION
    input_name: str = INPUT_NAME
    output_name: str = OUTPUT_NAME

    # ---- io ---------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n")

    @classmethod
    def from_dict(cls, d: dict) -> "ModelMeta":
        d = dict(d)
        d["tasks"] = [TaskMeta(**t) for t in d["tasks"]]
        meta = cls(**d)
        meta.validate()
        return meta

    @classmethod
    def load(cls, path: str | Path) -> "ModelMeta":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---- checks -----------------------------------------------------------------------
    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")
        PreprocessSpec.from_dict(self.preprocess)
        keys = [t.key for t in self.tasks]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate task keys in meta")
        for t in self.tasks:
            if t.key not in TASK_KEYS:
                raise ValueError(f"task {t.key!r} is not in the registry")
            if t.trained:
                c = t.calibration
                if not c or not all(math.isfinite(float(c[k])) for k in ("a", "b")):
                    raise ValueError(f"trained task {t.key!r} needs a finite Platt calibration")

    # ---- inference helpers ------------------------------------------------------------
    @property
    def spec(self) -> PreprocessSpec:
        return PreprocessSpec.from_dict(self.preprocess)

    def probabilities(self, logits: np.ndarray) -> np.ndarray:
        """Calibrated probabilities [T] from raw logits [T]. Untrained tasks give NaN."""
        logits = np.asarray(logits, dtype=np.float64).reshape(-1)
        if logits.shape[0] != len(self.tasks):
            raise ValueError(f"expected {len(self.tasks)} logits, got {logits.shape[0]}")
        out = np.full(len(self.tasks), np.nan)
        for i, t in enumerate(self.tasks):
            if t.trained:
                z = float(t.calibration["a"]) * logits[i] + float(t.calibration["b"])
                out[i] = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        return out

    def predict_response(self, logits: np.ndarray) -> dict:
        """The JSON-serializable result object shared by the Python API and the browser app."""
        probs = self.probabilities(logits)
        predictions, unavailable = [], []
        for i, t in enumerate(self.tasks):
            if t.group == "aux":
                continue
            if not t.trained:
                unavailable.append({"key": t.key, "name": t.name, "group": t.group, "description": t.description})
                continue
            predictions.append(
                {
                    "key": t.key,
                    "name": t.name,
                    "group": t.group,
                    "kind": t.kind,
                    "description": t.description,
                    "probability": float(probs[i]),
                    "band": risk_band(float(probs[i]), t.thresholds),
                    "metrics": t.metrics,
                    "thresholds": t.thresholds,
                    "train_sources": t.train_sources,
                }
            )
        return {
            "model": {"name": self.model_name, "created_utc": self.created_utc, "backbone": self.backbone},
            "predictions": predictions,
            "unavailable": unavailable,
            "disclaimer": self.disclaimer,
        }


def risk_band(p: float, thresholds: dict | None) -> str | None:
    """See the module docstring."""
    if not thresholds or "spec90" not in thresholds or "sens90" not in thresholds:
        return None
    hi = float(thresholds["spec90"]["threshold"])
    lo = float(thresholds["sens90"]["threshold"])
    if p >= hi:
        return "high"
    if p >= lo:
        return "intermediate"
    return "low"
