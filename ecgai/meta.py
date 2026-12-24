"""Model metadata contract: the model_meta.json file that ships next to model.onnx.

Producers: ecgai.train.export. Consumers: ecgai.serve (Python) and web/app.js (browser).
web/meta.js mirrors this file: same checks, same numbers, same result object, same key order.
The ONNX model has one input "image" [N, 1, H, W] float32 (see ecgai.preprocess) and one output
"logits" [N, T] float32, where column t belongs to meta.tasks[t].

File format
    model_meta.json is strict JSON. NaN, Infinity and -Infinity are not JSON and are refused
    when the file is read (parse_meta_json), as is a number too large for a float, and
    validate() refuses any number that is not finite. Browsers refuse such files as well.
    from_dict() refuses unknown keys and missing keys, at the top level and in every task, with
    a ValueError that names the key. Top level keys are the fields of ModelMeta (all but
    datasets, notes, disclaimer, input_name, output_name and input_check are required), task
    keys the fields of TaskMeta (key, name, group, kind and description are required).
    "preprocess" is PreprocessSpec.to_dict(): height and width are whole numbers of 1 or more,
    mean is a finite number, std a finite number above 0; pad_value (0 to 255), channels (1)
    and letterbox (true) are checked when present.
    web/meta.js makes the same checks, with one exception: it cannot tell whether a task key
    is in the registry (ecgai.tasks), so only this side checks that.

Probability
    p = sigmoid(a * logit + b)   with (a, b) from Platt scaling on the validation split.
    sigmoid() below is the reference formula. Every implementation of it, web/meta.js and
    this file on another platform included, can differ from another one by a few units in the
    last place of the result, because exp() is not rounded the same way by every math library.
    This is harmless: a threshold is the midpoint between two neighbouring observed values (see
    below), so a difference that small does not move a probability across a cut.
    Untrained tasks have trained = false and must never be shown as predictions.

Thresholds (TaskMeta.thresholds, written by ecgai.train.metrics.operating_thresholds on the
validation split; null when validation has fewer than 20 positives or fewer than 20 negatives)
    {
      "sens90": {"threshold": float, "sensitivity": float, "specificity": float},
      "spec90": {"threshold": float, "sensitivity": float, "specificity": float},
      "n_pos": int, "n_neg": int,
      "bands": {"low": {"n": int, "n_pos": int}, "intermediate": {...}, "high": {...}},
      "test": null or {"sens90": {"sensitivity": float, "specificity": float},
                       "spec90": {"sensitivity": float, "specificity": float},
                       "n_pos": int, "n_neg": int, "bands": {same shape as above}}
    }
    sens90 is the highest threshold with at least 90% sensitivity on validation, spec90 the
    lowest with at least 90% specificity. A threshold is never equal to an observed probability:
    it is the midpoint between two neighbouring distinct observed values. "bands" counts the
    labelled validation entries per band under the rule below, "test" holds the same thresholds
    applied to the held-out test split. The exporter counts ECGs: the thresholds are chosen on
    one image per ECG (the clean page or the simulated photo, picked by a fixed hash of the
    ECG id).
    validate() requires sens90 and spec90 with finite numbers; "n_pos", "n_neg", "bands" and
    "test" are checked when present.

Risk band (risk_band is the single definition)
    lo = min(sens90.threshold, spec90.threshold);  hi = max(of the same two)
    "high"          p >= hi
    "low"           p <  lo
    "intermediate"  otherwise
    null            thresholds is null, or p is not finite, or one of the two thresholds is
                    missing or not a finite number
    So "low" always keeps at least 90% of validation positives at or above its cut, and "high"
    always has at least 90% specificity on validation, also when the two thresholds are inverted
    (sens90.threshold > spec90.threshold, which happens for strong heads). A band describes a
    position relative to these two cuts. It does not say that the finding is probable: for a
    rare finding most ECGs in the "high" band do not have it. "bands" gives the actual counts.

Input check (ModelMeta.input_check, optional)
    null or {"task": "aux_ecg_page", "threshold": float, "ecg_pass_rate": float,
             "non_ecg_reject_rate": float, "n_ecg": int, "n_non_ecg": int}
    The task (ecgai.tasks.INPUT_CHECK_TASK) is a hidden head: the probability that the image is
    a full 12-lead ECG page. The threshold is on its calibrated probability; an image passes
    when p >= threshold. The head is never listed as a prediction or as unavailable.
    The two rates and counts say how the check did on held-out test images (the exporter
    always measures them there; export_report.json repeats this as rates_measured_on). The
    non-ECG images are generated, so the rates are not rates on real photos.

Result object (ModelMeta.predict_response, and predictResponse in web/meta.js)
    {"model": {...}, "input": {...}, "predictions": [...], "unavailable": [...], "disclaimer": str}
    "input": {"blank": bool, "ecg_page": true | false | null,
              "ecg_page_probability": float | null, "usable": bool}
      blank     the blank rule of ecgai.preprocess.is_blank on the model input
      ecg_page  result of the input check; null when input_check is null or its head is not trained
      usable    not blank and ecg_page is not false
    When usable is false the predictions are still listed, but they describe an image the model
    was not built for. Clients must check "usable" before they show or use any prediction.
    One entry of "predictions":
      {"key", "name", "group", "kind", "description", "probability": float,
       "band": "low" | "intermediate" | "high" | null, "applies": bool,
       "applies_note": str (only when applies is false),
       "metrics", "thresholds", "train_sources"}

Estimates that do not apply to the ECG ("applies", the single definition is sinus_only_rule_fires)
    The heads in SINUS_ONLY_TASKS (new atrial fibrillation within 1 and 5 years) are defined
    only for ECGs in sinus rhythm without pacing. On an ECG that is in atrial fibrillation or
    paced they return the high band in more than 9 of 10 cases, and that output means nothing.
    Rule: when, in the same result, a head in RHYTHM_GATE_TASKS (atrial fibrillation or flutter
    now, paced rhythm) is in its "high" band, every head in SINUS_ONLY_TASKS gets
    "applies": false and "applies_note": APPLIES_NOTE. Its "probability" and "band" stay in
    the result as the model returned them, but clients must not show or use them. Every other
    entry has "applies": true and no "applies_note".
    A gate head that is not trained, or that has no thresholds (band null), never fires the rule.
    The rule reads the bands only, so it is the same for an image that is not usable.
    "applies": true does not confirm sinus rhythm. The rule uses the model's own rhythm heads:
    an ECG in atrial fibrillation or with pacing that neither head puts in its high band keeps
    "applies": true, and a sinus rhythm ECG loses the estimates when a head is high by mistake.
"""
from __future__ import annotations

import json
import math
import numbers
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from ecgai.preprocess import PreprocessSpec
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS, get_task

SCHEMA_VERSION = 2
INPUT_NAME = "image"
OUTPUT_NAME = "logits"
BANDS = ("low", "intermediate", "high")

DISCLAIMER = (
    "Research and education use only. Not a medical device and not cleared by any regulator. "
    "Outputs are statistical estimates from an experimental model trained on public datasets and "
    "must not be used to diagnose, treat, or triage patients."
)

# Estimates that are defined only for ECGs in sinus rhythm without pacing, and the heads that
# tell that the ECG is not one (module docstring, "Estimates that do not apply to the ECG").
# web/meta.js holds the same three values; tests/test_serve.py and
# web/tests/preprocess_parity.mjs compare the two files.
SINUS_ONLY_TASKS = ("af_risk_1y", "af_risk_5y")
RHYTHM_GATE_TASKS = ("afib_flutter", "paced")
APPLIES_NOTE = (
    "This estimate is defined only for sinus rhythm ECGs. "
    "The model flags this ECG for atrial fibrillation, flutter, or paced rhythm."
)


def sigmoid(z: float) -> float:
    """Logistic function, the reference formula of the contract.

        z >= 0:  1 / (1 + exp(-z))
        z <  0:  exp(z) / (1 + exp(z))

    Both branches avoid overflow. web/meta.js uses the same two branches. The two can still
    differ by a few units in the last place (math.exp and Math.exp are different library
    functions); web/tests/preprocess_parity.mjs measures the largest difference. The midpoint
    thresholds make this harmless, see the module docstring.
    """
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _is_number(v) -> bool:
    """A real, finite number (bool does not count)."""
    if not isinstance(v, numbers.Real) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:  # a whole number too large for a float, for example 1 followed by 400 zeros
        return False


def _is_count(v) -> bool:
    """A whole number of zero or more."""
    return _is_number(v) and float(v) >= 0 and float(v) == math.floor(float(v))


def _refuse_constant(name: str):
    raise ValueError(f"model metadata contains {name}, which is not valid JSON: every number must be finite")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"model metadata contains the number {text}, which is too large: every number must be finite")
    return value


def parse_meta_json(text: str | bytes) -> dict:
    """Parse the text of a model_meta.json file.

    Like json.loads, but NaN, Infinity and -Infinity (which json.loads accepts although they
    are not JSON) and numbers too large for a float raise ValueError. A browser cannot read a
    file with such values, so the server must not start with one either.
    """
    return json.loads(text, parse_constant=_refuse_constant, parse_float=_finite_float)


def _check_finite(value, where: str) -> None:
    """Raise ValueError when a number anywhere inside `value` is not finite."""
    if isinstance(value, dict):
        for k, v in value.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_finite(v, f"{where}[{i}]")
    elif isinstance(value, numbers.Real) and not isinstance(value, bool) and not _is_number(value):
        raise ValueError(f"{where} is not a finite number")


def _check_keys(obj: dict, required: tuple, known: tuple, where: str) -> None:
    """Raise ValueError for a key that is not known or a required key that is missing."""
    for key in obj:
        if key not in known:
            raise ValueError(f"{where}: unknown key {key!r}")
    for key in required:
        if key not in obj:
            raise ValueError(f"{where}: missing key {key!r}")


def check_preprocess(preprocess) -> None:
    """Raise ValueError unless `preprocess` is a well-formed preprocess block. Mirrors checkPreprocess in web/meta.js."""
    if not isinstance(preprocess, dict):
        raise ValueError("preprocess must be an object")
    for name in ("height", "width"):
        v = preprocess.get(name)
        if not _is_count(v) or v < 1:
            raise ValueError(f"preprocess.{name} must be a whole number of 1 or more")
    if not _is_number(preprocess.get("mean")):
        raise ValueError("preprocess.mean must be a finite number")
    std = preprocess.get("std")
    if not _is_number(std) or not float(std) > 0:
        raise ValueError("preprocess.std must be a finite number above 0")
    if "pad_value" in preprocess and (not _is_count(preprocess["pad_value"]) or preprocess["pad_value"] > 255):
        raise ValueError("preprocess.pad_value must be a whole number from 0 to 255")
    if "channels" in preprocess and (not _is_number(preprocess["channels"]) or preprocess["channels"] != 1):
        raise ValueError("preprocess.channels must be 1 (grayscale)")
    if "letterbox" in preprocess and preprocess["letterbox"] is not True:
        raise ValueError("preprocess.letterbox must be true")


def _check_bands(bands, where: str) -> None:
    if not isinstance(bands, dict):
        raise ValueError(f"{where}: bands must be an object")
    for name in BANDS:
        b = bands.get(name)
        if not isinstance(b, dict) or not _is_count(b.get("n")) or not _is_count(b.get("n_pos")) or b["n_pos"] > b["n"]:
            raise ValueError(f"{where}: bands.{name} needs whole numbers n and n_pos with n_pos <= n")


def _check_counts(obj: dict, where: str) -> None:
    for name in ("n_pos", "n_neg"):
        if obj.get(name) is not None and not _is_count(obj[name]):
            raise ValueError(f"{where}: {name} must be a whole number")
    if obj.get("bands") is not None:
        _check_bands(obj["bands"], where)


def check_thresholds(thresholds, where: str = "thresholds") -> None:
    """Raise ValueError unless `thresholds` is null or a well-formed thresholds object."""
    if thresholds is None:
        return
    if not isinstance(thresholds, dict):
        raise ValueError(f"{where}: must be an object or null")
    for point in ("sens90", "spec90"):
        entry = thresholds.get(point)
        if not isinstance(entry, dict) or not all(_is_number(entry.get(k)) for k in ("threshold", "sensitivity", "specificity")):
            raise ValueError(f"{where}: {point} needs finite numbers threshold, sensitivity and specificity")
    _check_counts(thresholds, where)
    test = thresholds.get("test")
    if test is not None:
        if not isinstance(test, dict):
            raise ValueError(f"{where}: test must be an object or null")
        for point in ("sens90", "spec90"):
            entry = test.get(point)
            if not isinstance(entry, dict) or not all(_is_number(entry.get(k)) for k in ("sensitivity", "specificity")):
                raise ValueError(f"{where}: test.{point} needs finite numbers sensitivity and specificity")
        _check_counts(test, f"{where}: test")


def check_input_check(input_check) -> None:
    """Raise ValueError unless `input_check` is null or a well-formed input check block."""
    if input_check is None:
        return
    if not isinstance(input_check, dict):
        raise ValueError("input_check must be an object or null")
    if input_check.get("task") != INPUT_CHECK_TASK:
        raise ValueError(f"input_check.task must be {INPUT_CHECK_TASK!r}")
    t = input_check.get("threshold")
    if not _is_number(t) or not 0.0 < float(t) < 1.0:
        raise ValueError("input_check.threshold must be a finite number between 0 and 1 (both excluded)")
    for name in ("ecg_pass_rate", "non_ecg_reject_rate"):
        v = input_check.get(name)
        if v is not None and (not _is_number(v) or not 0.0 <= float(v) <= 1.0):
            raise ValueError(f"input_check.{name} must be a number from 0 to 1")
    for name in ("n_ecg", "n_non_ecg"):
        if input_check.get(name) is not None and not _is_count(input_check[name]):
            raise ValueError(f"input_check.{name} must be a whole number")


@dataclass
class TaskMeta:
    key: str
    name: str
    group: str
    kind: str
    description: str
    trained: bool = False
    calibration: dict | None = None  # {"a": float, "b": float}
    metrics: dict | None = None  # {"<condition>": {"auroc", "auroc_lo", "auroc_hi", "auprc", "n", "n_pos"}}, values may be null
    thresholds: dict | None = None  # the thresholds object of the module docstring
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
    input_check: dict | None = None  # the input check block of the module docstring

    # ---- io ---------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n")

    @classmethod
    def from_dict(cls, d: dict) -> "ModelMeta":
        """Build the metadata from a parsed model_meta.json and validate it.

        A file that does not fit the schema raises ValueError (never TypeError or KeyError),
        and the message names the key.
        """
        if not isinstance(d, dict):
            raise ValueError("model metadata must be a JSON object")
        _check_keys(d, _META_REQUIRED, _META_KEYS, "model metadata")
        if not isinstance(d["tasks"], list):
            raise ValueError("model metadata: tasks must be a list")
        tasks = []
        for i, t in enumerate(d["tasks"]):
            if not isinstance(t, dict):
                raise ValueError(f"model metadata: tasks[{i}] must be an object")
            _check_keys(t, _TASK_REQUIRED, _TASK_KEYS, f"model metadata: tasks[{i}]")
            tasks.append(TaskMeta(**t))
        meta = cls(**{**d, "tasks": tasks})
        meta.validate()
        return meta

    @classmethod
    def load(cls, path: str | Path) -> "ModelMeta":
        """Read and validate a model_meta.json file. Raises ValueError for a file that breaks the contract."""
        return cls.from_dict(parse_meta_json(Path(path).read_text()))

    # ---- checks -----------------------------------------------------------------------
    def validate(self) -> None:
        """Raise ValueError unless the metadata follows the contract. validateMeta in web/meta.js mirrors this."""
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version} (this code reads version {SCHEMA_VERSION})")
        check_preprocess(self.preprocess)
        PreprocessSpec.from_dict(self.preprocess)
        if not isinstance(self.tasks, (list, tuple)):
            raise ValueError("model metadata: tasks must be a list")
        if not self.tasks:
            raise ValueError("model metadata lists no tasks")
        for i, t in enumerate(self.tasks):
            if not isinstance(t.key, str) or not t.key:
                raise ValueError(f"model metadata: tasks[{i}].key must be a string")
            if not isinstance(t.trained, bool):
                raise ValueError(f"task {t.key!r}: trained must be true or false")
            if not isinstance(t.train_sources, (list, tuple)):
                raise ValueError(f"task {t.key!r}: train_sources must be a list")
        keys = [t.key for t in self.tasks]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate task keys in meta")
        for t in self.tasks:
            if t.key not in TASK_KEYS:
                raise ValueError(f"task {t.key!r} is not in the registry")
            if t.trained:
                c = t.calibration
                if not isinstance(c, dict) or not all(_is_number(c.get(k)) for k in ("a", "b")):
                    raise ValueError(f"trained task {t.key!r} needs a finite Platt calibration")
            check_thresholds(t.thresholds, f"task {t.key!r} thresholds")
        check_input_check(self.input_check)
        _check_finite(self.to_dict(), "model metadata")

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
                out[i] = sigmoid(float(t.calibration["a"]) * float(logits[i]) + float(t.calibration["b"]))
        return out

    def input_status(self, probs: np.ndarray, blank: bool) -> dict:
        """The "input" object of the result (module docstring) from probabilities [T] and the blank flag."""
        ecg_page: bool | None = None
        probability: float | None = None
        check = self.input_check
        if check:
            for i, t in enumerate(self.tasks):
                if t.key == check["task"] and t.trained and math.isfinite(float(probs[i])):
                    probability = float(probs[i])
                    ecg_page = probability >= float(check["threshold"])
        return {
            "blank": bool(blank),
            "ecg_page": ecg_page,
            "ecg_page_probability": probability,
            "usable": (not blank) and ecg_page is not False,
        }

    def predict_response(self, logits: np.ndarray, blank: bool = False) -> dict:
        """The JSON-serializable result object shared by the Python API and the browser app.

        blank is ecgai.preprocess.is_blank for the image the logits came from (ModelInput.blank).
        Every prediction carries "applies" (module docstring): false for the new AF estimates
        when a rhythm head reads the ECG as atrial fibrillation, flutter or paced rhythm.
        """
        probs = self.probabilities(logits)
        shown, unavailable = [], []
        for i, t in enumerate(self.tasks):
            if t.group == "aux" or t.key == INPUT_CHECK_TASK:
                continue
            if not t.trained:
                unavailable.append({"key": t.key, "name": t.name, "group": t.group, "description": t.description})
                continue
            shown.append((t, float(probs[i]), risk_band(float(probs[i]), t.thresholds)))
        # The new AF estimates do not apply to an ECG that a rhythm head reads as AF, flutter or paced.
        gate = sinus_only_rule_fires([{"key": t.key, "band": band} for t, _, band in shown])
        predictions = []
        for t, probability, band in shown:
            applies = not (gate and t.key in SINUS_ONLY_TASKS)
            entry = {
                "key": t.key,
                "name": t.name,
                "group": t.group,
                "kind": t.kind,
                "description": t.description,
                "probability": probability,
                "band": band,
                "applies": applies,
            }
            if not applies:
                entry["applies_note"] = APPLIES_NOTE
            entry.update({"metrics": t.metrics, "thresholds": t.thresholds, "train_sources": t.train_sources})
            predictions.append(entry)
        return {
            "model": {"name": self.model_name, "created_utc": self.created_utc, "backbone": self.backbone},
            "input": self.input_status(probs, blank),
            "predictions": predictions,
            "unavailable": unavailable,
            "disclaimer": self.disclaimer,
        }


# Keys of model_meta.json: the dataclass fields. Required are the fields without a default,
# and schema_version, without which a file cannot be told from another schema.
_META_KEYS = tuple(f.name for f in fields(ModelMeta))
_META_REQUIRED = tuple(f.name for f in fields(ModelMeta) if f.default is MISSING and f.default_factory is MISSING) + ("schema_version",)
_TASK_KEYS = tuple(f.name for f in fields(TaskMeta))
_TASK_REQUIRED = tuple(f.name for f in fields(TaskMeta) if f.default is MISSING and f.default_factory is MISSING)


def sinus_only_rule_fires(predictions: list[dict]) -> bool:
    """True when the estimates in SINUS_ONLY_TASKS do not apply to this result.

    predictions: entries with "key" and "band" (the predictions of one result object).
    The rule fires when a head in RHYTHM_GATE_TASKS is in its "high" band. A gate head that is
    missing (not trained) or has band None (no thresholds) does not fire it.
    sinusOnlyRuleFires in web/meta.js does the same.
    """
    return any(p.get("key") in RHYTHM_GATE_TASKS and p.get("band") == "high" for p in predictions)


def risk_band(p: float | None, thresholds: dict | None) -> str | None:
    """Risk band of a calibrated probability. The single definition; see the module docstring.

    Returns None when there are no thresholds, when p is not a finite number, and when either
    threshold is missing or not a finite number (riskBand in web/meta.js does the same).
    """
    if not isinstance(thresholds, dict):
        return None
    cuts = []
    for point in ("sens90", "spec90"):
        entry = thresholds.get(point)
        value = entry.get("threshold") if isinstance(entry, dict) else None
        if not _is_number(value):
            return None
        cuts.append(float(value))
    if p is None or not math.isfinite(p):
        return None
    a, b = cuts
    lo, hi = min(a, b), max(a, b)
    if p >= hi:
        return "high"
    if p < lo:
        return "low"
    return "intermediate"
