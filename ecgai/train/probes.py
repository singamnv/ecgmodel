"""Per-dataset reporting and shortcut probes for a trained multi-task model.

Every dataset labels only some tasks and has its own patients, devices and prevalence. A head
can therefore score well on pooled data by learning "which dataset is this ECG from" instead of
the condition, and pooled metrics cannot show it. The functions here make it visible:

    evaluate_by_dataset  the usual metrics per dataset, for tasks labeled by two or more datasets
    source_probe         can a head's logit tell the datasets apart among label-negative rows?
    omi_probe            what the OMI head does on PTB-XL validation ECGs, which never take part
                         in OMI metrics or calibration
    train_gap            metrics on a sample of train rows next to the validation metrics
    run_probes           all of the above in one call

They work on plain arrays, so the signal teacher and the image model can both call them:

    data          CombinedData (ecgai.train.common).
    logits        float [N, T], raw logits for the rows of data, columns in data.task_keys order.
                  Only the val rows, the test rows and the rows of
                  train_sample_rows(data, max_train_rows, train_sample_seed) are read. All other
                  rows may be NaN, so a model that is expensive to run (the image model) does
                  not have to predict every train ECG. Pass the same max_train_rows and
                  train_sample_seed to train_sample_rows and to run_probes (the defaults agree).
    calibrations  Platt parameters per task, either {task_key: {"a", "b"}} or a sequence aligned
                  with data.task_keys (None for untrained tasks).
    thresholds    thresholds objects per task (ecgai.train.metrics.operating_thresholds), in
                  either of the same two forms; None where a task has no risk bands.
    trained_mask  bool [T], the heads that received supervision. Other heads are skipped.

All results are plain Python (dict, list, str, int, float, bool, None) and can be written as
strict JSON. A flag raised by a probe is a reason to look closer, not proof of a shortcut:
negatives of two datasets can differ for real (Chongqing negatives are patients referred for
angiography, PTB-XL negatives are mostly routine ECGs).
"""
from __future__ import annotations

from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from ecgai.train.calibration import apply_platt
from ecgai.train.common import CombinedData
from ecgai.train.metrics import band_shares, binary_metrics, evaluate_tasks

# A source probe above this value is flagged (0.5 means the logit cannot tell the datasets apart).
SOURCE_FLAG_AUROC = 0.7
# A dataset needs this many label-negative rows to take part in a source probe.
MIN_PROBE_ROWS = 20
# Size of the fixed random sample of train rows used by train_gap.
TRAIN_SAMPLE_ROWS = 5000
# summary_lines names the head with the largest train gap only among heads that have this many
# positives and negatives in the train sample and in val.
MIN_GAP_PER_CLASS = 50

# The OMI probe. PTB-XL has no angiography: its train rows that match PRESUMPTIVE_NEGATIVE_RULE
# are used as OMI negatives (ecgai.data.ptbxl.omi_negatives), its val and test rows have no OMI
# label and never enter OMI metrics, calibration or thresholds. Chongqing is the angiography
# cohort that supplies all OMI positives and the validation negatives used as the reference.
OMI_TASK = "omi"
OMI_PROBE_DATASET = "ptbxl"
OMI_REFERENCE_DATASET = "chongqing"
PRESUMPTIVE_NEGATIVE_RULE: dict[str, float] = {"mi_any": 0.0, "acute_mi_pattern": 0.0, "ischemic_sttc": 0.0}
ACUTE_PATTERN_TASK = "acute_mi_pattern"
# The acute MI pattern group needs this many rows before it can raise a flag, and it raises one
# when its AUROC against the reference negatives stays below ACUTE_MIN_AUROC. A head without any
# information lands near 0.5, so asking only for "above 0.5" would pass it half of the time.
MIN_ACUTE_ROWS = 5
ACUTE_MIN_AUROC = 0.7


def _per_task(values: Mapping | Sequence, task_keys: Sequence[str], what: str) -> dict:
    """{task_key: value} from a mapping by task key or from a sequence aligned with task_keys."""
    if isinstance(values, Mapping):
        return dict(values)
    values = list(values)
    if len(values) != len(task_keys):
        raise ValueError(f"{what} has {len(values)} entries for {len(task_keys)} tasks")
    return dict(zip(task_keys, values))


def _checked(data: CombinedData, logits: np.ndarray, trained_mask: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(logits)
    trained = np.asarray(trained_mask, dtype=bool).reshape(-1)
    if logits.shape != (len(data), len(data.task_keys)):
        raise ValueError(f"logits have shape {logits.shape}, expected ({len(data)}, {len(data.task_keys)})")
    if trained.shape != (len(data.task_keys),):
        raise ValueError(f"trained_mask has {trained.shape[0]} entries for {len(data.task_keys)} tasks")
    return logits, trained


def _datasets(data: CombinedData, rows: np.ndarray) -> np.ndarray:
    return data.index["dataset"].to_numpy()[rows].astype(str)


def _bce(y: np.ndarray, logit: np.ndarray) -> float | None:
    """Mean binary cross-entropy of logits against 0/1 labels, None without labels."""
    if y.size == 0:
        return None
    y, z = y.astype(np.float64), logit.astype(np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


# ---- (a) metrics per dataset -------------------------------------------------------------------


def evaluate_by_dataset(
    data: CombinedData,
    logits: np.ndarray,
    trained_mask: Sequence[bool],
    split: str,
    with_ci: bool = False,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, dict[str, dict]]:
    """Metrics per dataset for every trained task that two or more datasets label in a split.

    Returns {task_key: {dataset: {"auroc", "auprc", "n", "n_pos"}}}; with with_ci=True each entry
    also has "auroc_lo" and "auroc_hi" (bootstrap over patients). A task labeled by a single
    dataset in this split is left out: its pooled metrics already are its per-dataset metrics.
    A dataset whose labeled rows hold only one class gets auroc None with its counts.

    Read it next to the pooled metrics: a pooled AUROC far above every per-dataset AUROC means
    the head separates the datasets (which differ in prevalence), not the patients within them.
    """
    logits, trained = _checked(data, logits, trained_mask)
    rows = data.split_indices(split)
    labels, scores, datasets = data.labels[rows], logits[rows], _datasets(data, rows)
    patients = data.index["patient_uid"].to_numpy()[rows]
    out: dict[str, dict[str, dict]] = {}
    for t in np.flatnonzero(trained):
        key = data.task_keys[t]
        labeled = ~np.isnan(labels[:, t])
        names = sorted(str(name) for name in set(datasets[labeled]))
        if len(names) < 2:
            continue
        out[key] = {}
        for name in names:
            sel = labeled & (datasets == name)
            one = evaluate_tasks(labels[sel][:, [t]], scores[sel][:, [t]], [key], with_ci=with_ci, n_boot=n_boot, seed=seed, groups=patients[sel])
            out[key][name] = one[key]
    return out


# ---- (b) source probe --------------------------------------------------------------------------


def source_probe(
    data: CombinedData,
    logits: np.ndarray,
    trained_mask: Sequence[bool],
    split: str = "val",
    flag_above: float = SOURCE_FLAG_AUROC,
    min_rows: int = MIN_PROBE_ROWS,
) -> dict:
    """Does a head's logit tell the datasets apart among rows that are all label-negative?

    For every trained task, the rows of the split whose label for that task is 0 are grouped by
    dataset. For every pair of datasets with at least min_rows such rows each, the AUROC of the
    logit for "this row is from the second dataset" is computed. All these rows have the same
    label, so a head that only reads the condition gives about 0.5.

    Returns {
        "split", "flag_above", "min_rows",
        "tasks": {task_key: [{"datasets": [a, b], "n": [n_a, n_b],
                              "auroc": P(logit of a row from b > logit of a row from a),
                              "separation": max(auroc, 1 - auroc), "flag": separation > flag_above}]},
        "flagged": [{"task", "datasets", "separation"}],
    }
    Tasks without such a pair are left out of "tasks".
    """
    logits, trained = _checked(data, logits, trained_mask)
    rows = data.split_indices(split)
    labels, scores, datasets = data.labels[rows], logits[rows], _datasets(data, rows)
    tasks: dict[str, list[dict]] = {}
    flagged: list[dict] = []
    for t in np.flatnonzero(trained):
        key = data.task_keys[t]
        negative = labels[:, t] == 0.0
        names = [name for name in sorted(str(d) for d in set(datasets[negative])) if int((negative & (datasets == name)).sum()) >= min_rows]
        pairs = []
        for a, b in combinations(names, 2):
            s_a, s_b = scores[negative & (datasets == a), t], scores[negative & (datasets == b), t]
            auroc = binary_metrics(np.r_[np.zeros(s_a.size), np.ones(s_b.size)], np.r_[s_a, s_b])["auroc"]
            separation = max(auroc, 1.0 - auroc)
            pair = {"datasets": [a, b], "n": [int(s_a.size), int(s_b.size)], "auroc": auroc, "separation": separation, "flag": bool(separation > flag_above)}
            pairs.append(pair)
            if pair["flag"]:
                flagged.append({"task": key, "datasets": [a, b], "separation": separation})
        if pairs:
            tasks[key] = pairs
    return {"split": split, "flag_above": float(flag_above), "min_rows": int(min_rows), "tasks": tasks, "flagged": flagged}


# ---- (c) OMI probe -----------------------------------------------------------------------------


def _probability_summary(prob: np.ndarray, thresholds: Mapping | None) -> dict:
    return {
        "n": int(prob.size),
        "median_probability": float(np.median(prob)) if prob.size else None,
        "band_share": band_shares(prob, thresholds),
    }


def omi_probe(
    data: CombinedData,
    logits: np.ndarray,
    calibrations: Mapping | Sequence,
    thresholds: Mapping | Sequence,
    trained_mask: Sequence[bool],
    split: str = "val",
) -> dict | None:
    """What the OMI head says about PTB-XL ECGs that never enter OMI metrics or calibration.

    OMI positives come only from Chongqing, while a large part of the OMI training negatives are
    PTB-XL ECGs. A head could learn "PTB-XL means negative", and the OMI validation numbers
    (Chongqing only) would not show it. This probe looks at PTB-XL rows of the split that have
    no OMI label, in two groups:
        ptbxl_presumptive_negative  rows matching the rule used for the PTB-XL training
                                    negatives (mi_any = 0, acute_mi_pattern = 0, ischemic_sttc = 0)
        ptbxl_acute_mi_pattern      rows with acute_mi_pattern = 1. They look like an acute
                                    infarction on the ECG, so a head that reads the ECG should
                                    score them clearly higher than negatives.
    and compares them with the reference group:
        reference_negative          Chongqing rows of the split labeled OMI negative.

    Returns None when the OMI head is not trained. Otherwise {
        "task", "split", "probe_dataset", "reference_dataset",
        "groups": {name: {"n", "median_probability", "band_share": {"low", "intermediate", "high"} or None,
                          "auroc_vs_reference": P(logit of a group row > logit of a reference row)}},
        "flags": [str], "how_to_read": str,
    }
    The reference group has no "auroc_vs_reference". median_probability is the calibrated
    probability; band_share is None when the task has no thresholds; values are None for empty
    groups.

    Flags:
        "presumptive negatives are separated from the reference"  auroc_vs_reference of the
            presumptive negatives is above SOURCE_FLAG_AUROC or below 1 minus that: the logit
            tells PTB-XL negatives from Chongqing negatives.
        "acute MI pattern rows do not score clearly above the reference"  at least
            MIN_ACUTE_ROWS rows and auroc_vs_reference below ACUTE_MIN_AUROC: the head does not
            react to an acute pattern on PTB-XL. PTB-XL validation has only about a dozen such
            rows, so this number is rough.
    """
    logits, trained = _checked(data, logits, trained_mask)
    keys = list(data.task_keys)
    if OMI_TASK not in keys or not trained[keys.index(OMI_TASK)]:
        return None
    t = keys.index(OMI_TASK)
    calibration = _per_task(calibrations, keys, "calibrations").get(OMI_TASK)
    if calibration is None:
        raise ValueError("the OMI head is trained but has no calibration")
    task_thresholds = _per_task(thresholds, keys, "thresholds").get(OMI_TASK)

    rows = data.split_indices(split)
    labels, datasets, logit = data.labels[rows], _datasets(data, rows), logits[rows, t]
    omi_label = labels[:, t]
    # Rows with an OMI label take part in metrics and calibration; the probe must not use them.
    unused = (datasets == OMI_PROBE_DATASET) & np.isnan(omi_label)

    def label_is(task: str, value: float) -> np.ndarray:
        return labels[:, keys.index(task)] == value if task in keys else np.zeros(len(rows), dtype=bool)

    presumptive = unused.copy()
    for task, value in PRESUMPTIVE_NEGATIVE_RULE.items():
        presumptive &= label_is(task, value)
    acute = unused & label_is(ACUTE_PATTERN_TASK, 1.0)
    reference = (datasets == OMI_REFERENCE_DATASET) & (omi_label == 0.0)

    def summary(mask: np.ndarray, against_reference: bool) -> dict:
        out = _probability_summary(apply_platt(logit[mask], calibration), task_thresholds)
        if against_reference:
            n_group, n_ref = int(mask.sum()), int(reference.sum())
            out["auroc_vs_reference"] = (
                binary_metrics(np.r_[np.zeros(n_ref), np.ones(n_group)], np.r_[logit[reference], logit[mask]])["auroc"] if n_group and n_ref else None
            )
        return out

    groups = {
        "ptbxl_presumptive_negative": summary(presumptive, True),
        "ptbxl_acute_mi_pattern": summary(acute, True),
        "reference_negative": summary(reference, False),
    }
    flags = []
    a = groups["ptbxl_presumptive_negative"]["auroc_vs_reference"]
    if a is not None and max(a, 1.0 - a) > SOURCE_FLAG_AUROC:
        flags.append("presumptive negatives are separated from the reference")
    a = groups["ptbxl_acute_mi_pattern"]["auroc_vs_reference"]
    if a is not None and groups["ptbxl_acute_mi_pattern"]["n"] >= MIN_ACUTE_ROWS and a < ACUTE_MIN_AUROC:
        flags.append("acute MI pattern rows do not score clearly above the reference")
    return {
        "task": OMI_TASK,
        "split": split,
        "probe_dataset": OMI_PROBE_DATASET,
        "reference_dataset": OMI_REFERENCE_DATASET,
        "groups": groups,
        "flags": flags,
        "how_to_read": (
            "PTB-XL rows here have no OMI label and are not part of OMI metrics, calibration or thresholds. "
            "If the head reads the ECG, PTB-XL acute MI pattern rows score clearly above the Chongqing negatives "
            "(auroc_vs_reference well above 0.5, a visible share in the high band) and PTB-XL presumptive negatives "
            "score about like the Chongqing negatives. If the head learned that PTB-XL means negative, both PTB-XL "
            "groups sit in the low band whatever the ECG shows. Some difference is real: Chongqing negatives are "
            "patients referred for angiography, PTB-XL presumptive negatives are mostly routine ECGs."
        ),
    }


# ---- (d) train sample next to validation -------------------------------------------------------


def train_sample_rows(data: CombinedData, max_rows: int = TRAIN_SAMPLE_ROWS, seed: int = 0) -> np.ndarray:
    """Row positions (ascending) of a fixed random sample of at most max_rows train ECGs.

    The sample depends only on the data and the seed, so a model that cannot afford to predict
    every train ECG can predict exactly these rows before calling train_gap.
    """
    train = data.split_indices("train")
    if len(train) <= max_rows:
        return train
    return np.sort(np.random.default_rng(seed).choice(train, size=int(max_rows), replace=False))


def train_gap(
    data: CombinedData,
    logits: np.ndarray,
    trained_mask: Sequence[bool],
    max_rows: int = TRAIN_SAMPLE_ROWS,
    train_sample_seed: int = 0,
) -> dict:
    """Metrics on a sample of train rows next to the validation metrics, per trained head.

    The train rows are train_sample_rows(data, max_rows, train_sample_seed). This seed is
    separate from any bootstrap seed on purpose: a caller that predicted only the sample must
    get the same sample here. Rows of the sample (or of val) without a prediction raise a
    ValueError that names the rows that need predictions.

    The model was fitted on the train labels, so its train predictions are in-sample. The gap to
    validation shows how far the model has moved toward memorizing them. This matters for
    distillation: the student is trained toward the teacher's in-sample logits on train rows.

    Returns {
        "train_rows": rows in the sample, "seed" (the train_sample_seed),
        "tasks": {task_key: {"train": {"auroc", "n", "n_pos", "loss"}, "val": {the same},
                             "auroc_gap": train AUROC minus val AUROC,
                             "loss_gap": val loss minus train loss}},
        "mean_auroc_gap": mean of auroc_gap over the heads where it is defined,
    }
    loss is the mean binary cross-entropy of the raw logit over labeled rows. Both gaps are
    positive when the model does better on the rows it was trained on. With rare findings the
    sample holds few positives (see n_pos), so single gaps are noisy.
    """
    logits, trained = _checked(data, logits, trained_mask)
    parts = {"train": train_sample_rows(data, max_rows, train_sample_seed), "val": data.split_indices("val")}
    for name, rows in parts.items():
        # A row is missing when a trained head has a label there and no finite logit.
        needed = ~np.isnan(data.labels[rows][:, trained])
        missing = (needed & ~np.isfinite(logits[rows][:, trained])).any(axis=1)
        if missing.any():
            which = (
                f"probes.train_sample_rows(data, max_rows={int(max_rows)}, seed={int(train_sample_seed)})" if name == "train" else 'data.split_indices("val")'
            )
            raise ValueError(
                f"train_gap: {int(missing.sum())} of the {len(rows)} {name} rows it reads have a label but no finite logit. "
                f"Predict the rows {which} before calling it, with the same max_rows and train_sample_seed in both calls."
            )
    tasks: dict[str, dict] = {}
    gaps = []
    for t in np.flatnonzero(trained):
        entry: dict = {}
        for name, rows in parts.items():
            y, s = data.labels[rows, t], logits[rows, t]
            labeled = ~np.isnan(y)
            m = binary_metrics(y[labeled], s[labeled])
            entry[name] = {"auroc": m["auroc"], "n": m["n"], "n_pos": m["n_pos"], "loss": _bce(y[labeled], s[labeled])}
        tr, va = entry["train"], entry["val"]
        entry["auroc_gap"] = None if tr["auroc"] is None or va["auroc"] is None else tr["auroc"] - va["auroc"]
        entry["loss_gap"] = None if tr["loss"] is None or va["loss"] is None else va["loss"] - tr["loss"]
        if entry["auroc_gap"] is not None:
            gaps.append(entry["auroc_gap"])
        tasks[data.task_keys[t]] = entry
    return {
        "train_rows": int(len(parts["train"])),
        "seed": int(train_sample_seed),
        "tasks": tasks,
        "mean_auroc_gap": float(np.mean(gaps)) if gaps else None,
    }


# ---- everything in one call --------------------------------------------------------------------


def run_probes(
    data: CombinedData,
    logits: np.ndarray,
    calibrations: Mapping | Sequence,
    thresholds: Mapping | Sequence,
    trained_mask: Sequence[bool],
    n_boot: int = 200,
    seed: int = 0,
    max_train_rows: int = TRAIN_SAMPLE_ROWS,
    train_sample_seed: int = 0,
) -> dict:
    """Run all probes. See the module docstring for the arguments.

    seed is the bootstrap seed of the test intervals. train_sample_seed picks the train rows of
    train_gap and is separate from it, so changing the bootstrap seed never changes which train
    rows need predictions.

    Returns {
        "val_by_dataset":  evaluate_by_dataset on val,
        "test_by_dataset": evaluate_by_dataset on test, with bootstrap intervals over patients,
        "probes": {"source": source_probe on val, "omi": omi_probe on val (None when OMI is not
                   trained), "train_gap": train_gap},
    }
    Calibration, thresholds and every flag use the validation split only. The test split is used
    for nothing except the per-dataset test metrics.
    """
    return {
        "val_by_dataset": evaluate_by_dataset(data, logits, trained_mask, "val"),
        "test_by_dataset": evaluate_by_dataset(data, logits, trained_mask, "test", with_ci=True, n_boot=n_boot, seed=seed),
        "probes": {
            "source": source_probe(data, logits, trained_mask, "val"),
            "omi": omi_probe(data, logits, calibrations, thresholds, trained_mask, "val"),
            "train_gap": train_gap(data, logits, trained_mask, max_train_rows, train_sample_seed),
        },
    }


def summary_lines(result: Mapping) -> list[str]:
    """A few plain text lines about the result of run_probes, for the training log."""
    probes = result["probes"]
    lines = []
    flagged = probes["source"]["flagged"]
    n_pairs = sum(len(pairs) for pairs in probes["source"]["tasks"].values())
    if flagged:
        items = ", ".join(f"{f['task']} ({f['datasets'][0]} vs {f['datasets'][1]}: {f['separation']:.2f})" for f in flagged)
        lines.append(f"source probe: {len(flagged)} of {n_pairs} dataset pairs above {probes['source']['flag_above']}: {items}")
    else:
        lines.append(f"source probe: none of {n_pairs} dataset pairs above {probes['source']['flag_above']}")
    omi = probes["omi"]
    if omi is not None:
        parts = []
        for name, group in omi["groups"].items():
            median = "n/a" if group["median_probability"] is None else f"{group['median_probability']:.3f}"
            high = "" if group["band_share"] is None else f", {group['band_share']['high']:.0%} high band"
            parts.append(f"{name} n={group['n']} median p {median}{high}")
        lines.append("OMI probe: " + "; ".join(parts) + (f". Flags: {'; '.join(omi['flags'])}" if omi["flags"] else ". No flag"))
    gap = probes["train_gap"]
    if gap["mean_auroc_gap"] is not None:
        line = f"train gap ({gap['train_rows']} train rows): mean AUROC train minus val {gap['mean_auroc_gap']:+.3f}"

        def enough(part: Mapping) -> bool:
            return min(part["n_pos"], part["n"] - part["n_pos"]) >= MIN_GAP_PER_CLASS

        # Name the largest gap only among heads with enough labels on both sides; with a dozen
        # positives a gap of 0.1 is noise.
        solid = [k for k, v in gap["tasks"].items() if v["auroc_gap"] is not None and enough(v["train"]) and enough(v["val"])]
        if solid:
            worst = max(solid, key=lambda k: gap["tasks"][k]["auroc_gap"])
            line += f", largest {worst} {gap['tasks'][worst]['auroc_gap']:+.3f} (heads with at least {MIN_GAP_PER_CLASS} positives and negatives)"
        lines.append(line)
    return lines
