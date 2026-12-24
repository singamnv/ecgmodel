"""Shared training utilities: combined data access, config, seeding, EMA, checkpoints.

Used by both trainers (ecgai.train.train_signal and the image trainer), so that data handling,
model selection, and the checkpoint format are identical for the teacher and the student.

Checkpoint format (torch.save of a dict that holds only tensors and plain Python types, so it
loads with torch.load(path, weights_only=True)):
    kind          "signal" | "image"
    model_state   state dict of the raw (last step) weights
    ema_state     state dict of the EMA weights, same keys as model_state, or None
    config        the training config dict
    task_keys     list[str], the meaning of the output columns
    trained_mask  list[bool] per task, True where the head actually received supervision
    epoch         int, number of completed epochs
    val_metrics   {task_key: metrics dict} from ecgai.train.metrics.evaluate_tasks on the val split
    extra         optional dict with anything else (optimizer state for --resume, and so on)
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from ecgai.core import BASE_COLUMNS, LABEL_PREFIX, SPLITS, SignalStore, label_col
from ecgai.tasks import TASK_KEYS

INDEX_COLUMNS: tuple[str, ...] = ("ecg_uid", "dataset", "patient_uid", "split", "store_id", "sig_index", "age", "sex")
# A task needs at least this many positives and negatives in val, otherwise its validation AUROC
# (and therefore model selection and calibration) would be noise.
MIN_VAL_PER_CLASS = 5
CHECKPOINT_KINDS = ("signal", "image")
CHECKPOINT_KEYS = ("kind", "model_state", "ema_state", "config", "task_keys", "trained_mask", "epoch", "val_metrics")


# ---- data ------------------------------------------------------------------------------------


@dataclass(eq=False, repr=False)
class CombinedData:
    """Several signal stores viewed as one dataset with a single label matrix.

    stores:    the opened stores; index["store_id"] points into this list.
    index:     one row per ECG over all stores, RangeIndex 0..N-1, columns INDEX_COLUMNS.
    labels:    float32 [N, T], columns in task_keys order, 1.0 / 0.0 / NaN = unlabeled.
               A task that a store has no column for is all NaN for that store's rows.
    task_keys: names of the label columns (ecgai.tasks.TASK_KEYS).

    Row positions (0..N-1) are the handle used everywhere: signal_mv(i), labels[i], index.iloc[i].
    The object can be pickled (DataLoader workers with the spawn start method): the memory maps
    are reopened on the other side instead of being copied.
    """

    stores: list[SignalStore]
    index: pd.DataFrame
    labels: np.ndarray
    task_keys: tuple[str, ...] = TASK_KEYS

    def __post_init__(self) -> None:
        if self.labels.ndim != 2 or self.labels.shape != (len(self.index), len(self.task_keys)):
            raise ValueError(f"labels have shape {self.labels.shape}, expected ({len(self.index)}, {len(self.task_keys)})")
        # Plain arrays for the per-sample hot path; pandas lookups are far slower.
        self._store_id = self.index["store_id"].to_numpy(dtype=np.int64)
        self._sig_index = self.index["sig_index"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __repr__(self) -> str:
        roots = [str(s.root) for s in self.stores]
        return f"CombinedData({len(self)} ECGs, {len(self.task_keys)} tasks, stores={roots})"

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # Pickling a numpy memmap would copy the whole signal array into the pickle.
        state["stores"] = [(str(s.root), s.manifest) for s in self.stores]
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        state["stores"] = [
            SignalStore(root=Path(root), manifest=manifest, signals=np.load(Path(root) / "signals.npy", mmap_mode="r"))
            for root, manifest in state["stores"]
        ]
        self.__dict__.update(state)

    def signal_mv(self, i: int) -> np.ndarray:
        """Row position i -> one ECG as float32 [12, N_SAMPLES] in millivolts."""
        return self.stores[self._store_id[i]].signal_mv(self._sig_index[i])

    def split_indices(self, split: str) -> np.ndarray:
        """Row positions (int64, ascending) of the ECGs in "train", "val", or "test"."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
        return np.flatnonzero(self.index["split"].to_numpy() == split)

    def label_counts(self) -> pd.DataFrame:
        """Labeled positives and negatives per task and split.

        Returns a frame indexed by task key with columns train_pos, train_neg, val_pos, val_neg,
        test_pos, test_neg.
        """
        counts = {}
        for split in SPLITS:
            y = self.labels[self.split_indices(split)]
            counts[f"{split}_pos"] = (y == 1.0).sum(axis=0)
            counts[f"{split}_neg"] = (y == 0.0).sum(axis=0)
        return pd.DataFrame(counts, index=pd.Index(self.task_keys, name="task"))

    def trainable_mask(self, min_pos: int = 20, min_neg: int = 20) -> np.ndarray:
        """bool [T]: tasks with enough labels to train and to validate.

        A task is trainable when the TRAIN split has at least min_pos labeled positives and
        min_neg labeled negatives, and the val split has at least MIN_VAL_PER_CLASS (5) of each.
        """
        c = self.label_counts()
        return (
            (c["train_pos"] >= min_pos)
            & (c["train_neg"] >= min_neg)
            & (c["val_pos"] >= MIN_VAL_PER_CLASS)
            & (c["val_neg"] >= MIN_VAL_PER_CLASS)
        ).to_numpy(dtype=bool)

    def train_sources(self, positives_only: bool = False) -> dict[str, list[str]]:
        """For every task, the dataset keys that contribute labeled TRAIN rows (sorted).

        positives_only=True counts only datasets with at least one labeled POSITIVE train row.
        The difference matters for a task such as omi: PTB-XL supplies presumptive negatives
        only, so it is a source of labels but not a place where the task was learned to be found.
        """
        train = self.split_indices("train")
        datasets = self.index["dataset"].to_numpy()[train]
        labels = self.labels[train]
        used = labels == 1.0 if positives_only else ~np.isnan(labels)
        return {key: sorted({str(d) for d in datasets[used[:, t]]}) for t, key in enumerate(self.task_keys)}


def load_data(store_dirs: Sequence[str | Path]) -> CombinedData:
    """Open signal stores and combine them into one CombinedData.

    Beyond the per-store contract checks of SignalStore.open, this verifies that ecg_uid is unique
    across stores, that no patient_uid appears in more than one split across stores, and that
    label columns belong to the task registry and hold only 0, 1, or NaN.

    A manifest with a sample_weight column is refused: nothing downstream applies weights, so
    such a store would be calibrated to its sampling scheme instead of the real prevalence.
    """
    if isinstance(store_dirs, (str, Path)):
        store_dirs = [store_dirs]
    if len(store_dirs) == 0:
        raise ValueError("no stores given")
    stores = [SignalStore.open(d) for d in store_dirs]
    frames, label_blocks = [], []
    for store_id, store in enumerate(stores):
        m = store.manifest
        unknown = [c for c in store.label_columns() if c[len(LABEL_PREFIX):] not in TASK_KEYS]
        if unknown:
            raise ValueError(f"{store.root}: label columns not in the task registry: {unknown}")
        if "sample_weight" in m.columns:
            raise ValueError(
                f"{store.root}: the manifest has a sample_weight column, and sample weights are not supported. "
                "Calibration, metrics and thresholds count every row once, so a weighted (oversampled) validation "
                "or test split would give wrong probabilities. Rebuild the store so that val and test are sampled "
                "at natural prevalence and the column is gone."
            )
        frame = m[list(BASE_COLUMNS)].copy()
        frame["store_id"] = store_id
        frames.append(frame[list(INDEX_COLUMNS)])
        block = np.full((len(m), len(TASK_KEYS)), np.nan, dtype=np.float32)
        for t, key in enumerate(TASK_KEYS):
            if label_col(key) in m.columns:
                block[:, t] = m[label_col(key)].to_numpy(dtype=np.float32)
        bad = ~(np.isnan(block) | (block == 0.0) | (block == 1.0))
        if bad.any():
            cols = [label_col(TASK_KEYS[t]) for t in np.flatnonzero(bad.any(axis=0))]
            raise ValueError(f"{store.root}: label columns {cols} hold values other than 0, 1, or NaN")
        label_blocks.append(block)

    index = pd.concat(frames, ignore_index=True)
    dup = index["ecg_uid"].duplicated()
    if dup.any():
        raise ValueError(f"{int(dup.sum())} ecg_uid values appear in more than one store, for example {index.loc[dup, 'ecg_uid'].iloc[0]!r}")
    splits_per_patient = index.groupby("patient_uid")["split"].nunique()
    if (splits_per_patient > 1).any():
        leaky = splits_per_patient[splits_per_patient > 1]
        raise ValueError(f"{len(leaky)} patients appear in more than one split across stores, for example {leaky.index[0]!r}")
    return CombinedData(stores=stores, index=index, labels=np.concatenate(label_blocks, axis=0), task_keys=TASK_KEYS)


# ---- teacher logits file ---------------------------------------------------------------------


def save_teacher_logits(
    path: str | Path,
    ecg_uid: Sequence[str],
    logits: np.ndarray,
    task_keys: Sequence[str],
    trained_mask: Sequence[bool],
) -> None:
    """Write teacher predictions as an .npz that loads without pickle.

    Arrays: ecg_uid (str [N]), logits (float32 [N, T]), task_keys (str [T]), trained_mask (bool [T]).
    Columns of tasks the teacher did not train are stored as NaN, so they cannot be mistaken for
    predictions.
    """
    logits = np.array(logits, dtype=np.float32)
    trained = np.asarray(trained_mask, dtype=bool)
    if logits.shape != (len(ecg_uid), len(task_keys)) or trained.shape != (len(task_keys),):
        raise ValueError(f"logits {logits.shape} do not match {len(ecg_uid)} ECGs and {len(task_keys)} tasks")
    logits[:, ~trained] = np.nan
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, ecg_uid=np.asarray(list(ecg_uid), dtype=str), logits=logits, task_keys=np.asarray(list(task_keys), dtype=str), trained_mask=trained)
    os.replace(tmp, path)


def teacher_coverage(logits: np.ndarray, data: CombinedData) -> dict:
    """Share of ECGs that have a teacher prediction, overall and per dataset.

    logits: float [N, T] aligned to the rows of data (as returned by load_teacher_logits). A row
    counts as covered when at least one of its logits is finite.
    Returns {"overall": float, "by_dataset": {dataset: {"n": int, "covered": int, "share": float}}}.
    """
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[0] != len(data):
        raise ValueError(f"logits have shape {logits.shape}, expected ({len(data)}, T)")
    covered = np.isfinite(logits).any(axis=1)
    datasets = data.index["dataset"].to_numpy()
    by_dataset = {}
    for name in sorted({str(d) for d in pd.unique(datasets)}):
        rows = datasets == name
        n, hit = int(rows.sum()), int(covered[rows].sum())
        by_dataset[name] = {"n": n, "covered": hit, "share": hit / n if n else 0.0}
    return {"overall": float(covered.mean()) if len(covered) else 0.0, "by_dataset": by_dataset}


def load_teacher_logits(path: str | Path, data: CombinedData, *, min_coverage: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Read a teacher logits file and align it to the rows of data.

    Returns (logits float32 [N, T] in data.index row order, trained_mask bool [T]). ECGs that the
    file does not contain, and tasks the teacher did not train, are NaN
    (ecgai.train.losses.kd_bce_with_logits skips NaN entries).

    Coverage: a file written for other stores still loads, it just leaves those ECGs without a
    teacher, and distillation would then quietly cover only part of the data. So the share of
    covered ECGs is checked per dataset (teacher_coverage):
      * a dataset below min_coverage (a share between 0 and 1) raises ValueError. The default 0
        never raises; a trainer that expects a complete teacher should pass about 0.99.
      * otherwise a dataset that is not fully covered gives a UserWarning with the shares.
    """
    if not 0.0 <= float(min_coverage) <= 1.0:
        raise ValueError("min_coverage must be between 0 and 1")
    with np.load(path, allow_pickle=False) as z:
        uids, logits = z["ecg_uid"], z["logits"]
        file_keys = tuple(str(k) for k in z["task_keys"]) if "task_keys" in z.files else tuple(data.task_keys)
        trained = z["trained_mask"].astype(bool) if "trained_mask" in z.files else ~np.isnan(logits).all(axis=0)
    if file_keys != tuple(data.task_keys):
        raise ValueError(f"{path}: task_keys differ from the task registry; retrain the teacher")
    if logits.shape != (len(uids), len(file_keys)):
        raise ValueError(f"{path}: logits have shape {logits.shape}, expected ({len(uids)}, {len(file_keys)})")
    row_of = pd.Series(np.arange(len(uids)), index=uids)
    if row_of.index.has_duplicates:
        raise ValueError(f"{path}: duplicate ecg_uid")
    rows = row_of.reindex(data.index["ecg_uid"].to_numpy()).to_numpy()
    out = np.full((len(data), len(file_keys)), np.nan, dtype=np.float32)
    found = ~np.isnan(rows)
    out[found] = logits[rows[found].astype(np.int64)]

    coverage = teacher_coverage(out, data)
    shares = ", ".join(f"{name} {c['covered']} of {c['n']} ({c['share']:.1%})" for name, c in coverage["by_dataset"].items())
    low = [name for name, c in coverage["by_dataset"].items() if c["share"] < float(min_coverage)]
    if low:
        raise ValueError(
            f"{path}: teacher predictions cover too few ECGs of {low} (min_coverage {float(min_coverage):.0%}). "
            f"ECGs with a teacher prediction per dataset: {shares}. Was the teacher run on the same stores?"
        )
    if any(c["share"] < 1.0 for c in coverage["by_dataset"].values()):
        warnings.warn(f"{path}: not every ECG has a teacher prediction. Covered per dataset: {shares}", UserWarning, stacklevel=2)
    return out, trained


# ---- config ----------------------------------------------------------------------------------


class _ConfigLoader(yaml.SafeLoader):
    """SafeLoader that also reads 1e-3 as a float (plain YAML 1.1 needs the dot, as in 1.0e-3)."""


_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
        |[-+]?\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _parse_yaml(text: str) -> Any:
    return yaml.load(text, Loader=_ConfigLoader)


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> dict:
    """Read a YAML config and apply "key=value" overrides.

    Override values are parsed as YAML, so epochs=3, lr=1e-3, augment=false, and
    stores=[data/processed/a, data/processed/b] give an int, a float, a bool, and a list.
    A dotted key (aug.shift=10) sets a nested entry. Overrides may add keys the file lacks;
    it is the trainer's job to reject keys it does not know.
    """
    cfg = _parse_yaml(Path(path).read_text()) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: the top level of a config must be a mapping")
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"override {item!r} is not of the form key=value")
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[leaf] = _parse_yaml(raw)
    return cfg


# ---- reproducibility, optimization helpers ---------------------------------------------------


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 0, final_fraction: float = 0.0) -> float:
    """Learning rate at optimizer step `step` (0-based): linear warmup, then cosine decay.

    Rises linearly to base_lr over warmup_steps, then follows half a cosine down to
    base_lr * final_fraction at total_steps. A pure function of the step, so resuming needs no
    scheduler state.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (final_fraction + (1.0 - final_fraction) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def weight_decay_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Optimizer parameter groups: weight decay on weight matrices and kernels only.

    Biases and normalization scales and shifts (all parameters with fewer than 2 dimensions) are
    not decayed.
    """
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class ModelEMA:
    """Exponential moving average of a model's weights.

    ema.module is a frozen copy of the model in eval mode; call update(model) after every
    optimizer step. Floating point entries of the state dict (parameters and BatchNorm running
    statistics) are averaged, integer buffers are copied.

    The decay warms up as min(decay, (1 + n) / (10 + n)) with n the number of updates, so the
    average tracks the model closely at the start and is usable after a few hundred steps, even
    with a long final horizon such as decay = 0.999.

    State in a checkpoint: store ema.state_dict() as "ema_state" (loads directly into a model of
    the same class) and ema.num_updates if training should be resumable.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)
        self.decay = float(decay)
        self.num_updates = 0

    def current_decay(self) -> float:
        """Decay that the next update will use."""
        n = self.num_updates + 1
        return min(self.decay, (1.0 + n) / (10.0 + n))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = self.current_decay()
        self.num_updates += 1
        source = model.state_dict()
        for name, ema_value in self.module.state_dict().items():
            value = source[name].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.lerp_(value.to(ema_value.dtype), 1.0 - decay)
            else:
                ema_value.copy_(value)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.module.state_dict()

    def load_state_dict(self, state: Mapping[str, torch.Tensor], num_updates: int | None = None) -> None:
        self.module.load_state_dict(state)
        if num_updates is not None:
            self.num_updates = int(num_updates)


# ---- plain data, logging, checkpoints --------------------------------------------------------


def _plain(obj: Any, keep_tensors: bool, nan_to_none: bool) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if nan_to_none and not math.isfinite(value) else value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        if keep_tensors:
            return obj
        return _plain(obj.detach().cpu().tolist(), keep_tensors, nan_to_none)
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist(), keep_tensors, nan_to_none)
    if isinstance(obj, Mapping):
        out = {}
        for key, value in obj.items():
            key = _plain(key, False, False)
            if not isinstance(key, (str, int, float, bool)) and key is not None:
                raise TypeError(f"unsupported dict key {key!r}")
            out[key] = _plain(value, keep_tensors, nan_to_none)
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj) if isinstance(obj, (set, frozenset)) else obj
        return [_plain(v, keep_tensors, nan_to_none) for v in items]
    raise TypeError(f"cannot store an object of type {type(obj).__name__} in a checkpoint or log")


def json_safe(obj: Any) -> Any:
    """Convert nested data to types json.dumps accepts under allow_nan=False.

    NumPy scalars and arrays, tensors, tuples, and Paths become plain Python; NaN and infinity
    become None.
    """
    return _plain(obj, keep_tensors=False, nan_to_none=True)


def logged_epochs(path: str | Path) -> set[int]:
    """Epoch numbers that already have a line in a log.jsonl (empty when the file is missing)."""
    path = Path(path)
    if not path.exists():
        return set()
    epochs = set()
    for line in path.read_text().splitlines():
        try:
            epochs.add(int(json.loads(line)["epoch"]))
        except (ValueError, KeyError, TypeError):
            continue  # a line cut off by a kill
    return epochs


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one record as a single JSON line (strict JSON, NaN written as null)."""
    with open(path, "a") as f:
        f.write(json.dumps(json_safe(record), allow_nan=False) + "\n")


def save_checkpoint(
    path: str | Path,
    *,
    kind: str,
    model_state: Mapping[str, torch.Tensor],
    ema_state: Mapping[str, torch.Tensor] | None,
    config: Mapping[str, Any],
    task_keys: Sequence[str],
    trained_mask: Sequence[bool],
    epoch: int,
    val_metrics: Mapping[str, Any] | None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write a checkpoint in the format described in the module docstring.

    Everything except tensors is converted to plain Python types (NumPy values, tuples, and Paths
    included), so the file loads with weights_only=True. The file is written to a temporary name
    and renamed, so an interrupted save never leaves a truncated checkpoint behind.
    """
    if kind not in CHECKPOINT_KINDS:
        raise ValueError(f"kind must be one of {CHECKPOINT_KINDS}, got {kind!r}")
    task_keys = [str(k) for k in task_keys]
    trained_mask = [bool(v) for v in np.asarray(trained_mask).reshape(-1)]
    if len(trained_mask) != len(task_keys):
        raise ValueError(f"trained_mask has {len(trained_mask)} entries for {len(task_keys)} tasks")
    ckpt = {
        "kind": kind,
        "model_state": {k: v.detach() for k, v in model_state.items()},
        "ema_state": None if ema_state is None else {k: v.detach() for k, v in ema_state.items()},
        "config": _plain(config, keep_tensors=False, nan_to_none=False),
        "task_keys": task_keys,
        "trained_mask": trained_mask,
        "epoch": int(epoch),
        "val_metrics": _plain(val_metrics, keep_tensors=False, nan_to_none=False),
        "extra": _plain(extra or {}, keep_tensors=True, nan_to_none=False),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    """Load a checkpoint written by save_checkpoint (weights_only=True, no arbitrary pickles)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    missing = [k for k in CHECKPOINT_KEYS if k not in ckpt]
    if missing:
        raise ValueError(f"{path}: not a training checkpoint, missing keys {missing}")
    if ckpt["kind"] not in CHECKPOINT_KINDS:
        raise ValueError(f"{path}: unknown checkpoint kind {ckpt['kind']!r}")
    ckpt.setdefault("extra", {})
    return ckpt
