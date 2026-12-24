"""Evaluation metrics for partially labeled binary tasks.

Conventions used everywhere in this module:
  y      labels, 1.0 positive, 0.0 negative, NaN = not labeled (dropped before any computation).
  score  any real-valued score where higher means more likely positive (logits or probabilities).
  A prediction is positive when score >= threshold.
Undefined results are None (never NaN), so metric dicts can be written as strict JSON.

Risk bands (shared contract, the single definition is ecgai.meta.risk_band):
    lo = min(sens90.threshold, spec90.threshold), hi = max(of the same two)
    "high" when p >= hi, "low" when p < lo, "intermediate" otherwise.
So "low" always keeps at least 90% validation sensitivity above it and "high" always has at
least 90% validation specificity, also when the two thresholds are inverted (strong heads).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ecgai.tasks import get_task

# Sensitivity and specificity level of the two operating points (the "90" in sens90 and spec90).
TARGET_RATE = 0.90
# Validation positives and negatives a task needs before thresholds (and so risk bands) are
# produced. With fewer, the 90% points are set by one or two ECGs and mean little.
MIN_BAND_PER_CLASS = 20
BANDS: tuple[str, ...] = ("low", "intermediate", "high")
OPERATING_POINTS: tuple[str, ...] = ("sens90", "spec90")
# A threshold keeps more than this many float steps (units in the last place) of distance from
# both neighbouring observed probabilities. The largest difference measured between
# scipy.special.expit (used here) and the sigmoid of ecgai/meta.py and web/meta.js (used when
# serving) is 4 steps, so 64 leaves a wide margin. Two different float32 logits give
# probabilities thousands of steps apart, except deep in saturation where bands do not matter.
THRESHOLD_MARGIN_STEPS = 64.0
# Patient-level bootstrap: share of the resamples that must hold both classes before an interval
# is reported (see bootstrap_auroc_ci).
MIN_USABLE_RESAMPLES = 0.8


def labeled_pairs(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop unlabeled entries and validate the rest.

    y, score: arrays [N]. Returns (is_positive bool [n], score float64 [n]) for the n labeled entries.
    Raises ValueError for labels other than 0, 1, or NaN and for non-finite scores of labeled entries.
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    if y.shape != score.shape:
        raise ValueError(f"y has {y.shape[0]} entries, score has {score.shape[0]}")
    keep = ~np.isnan(y)
    y, score = y[keep], score[keep]
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0, 1, or NaN")
    if not np.isfinite(score).all():
        raise ValueError("scores of labeled entries must be finite")
    return y == 1.0, score


def binary_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    """AUROC and AUPRC of one task.

    y, score: arrays [N]. Returns {"auroc", "auprc", "n", "n_pos"} where n counts labeled entries.
    auroc and auprc are None when the labeled entries do not contain both classes.
    """
    pos, score = labeled_pairs(y, score)
    n, n_pos = int(pos.size), int(pos.sum())
    if n_pos == 0 or n_pos == n:
        return {"auroc": None, "auprc": None, "n": n, "n_pos": n_pos}
    return {
        "auroc": float(roc_auc_score(pos, score)),
        "auprc": float(average_precision_score(pos, score)),
        "n": n,
        "n_pos": n_pos,
    }


def _weighted_auroc(pos_sorted: np.ndarray, group_starts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC for one or many weightings of the same samples, without re-sorting.

    pos_sorted:   bool [n], labels in ascending score order.
    group_starts: int [g], first index of every run of tied scores in that order.
    weights:      float [..., n], non-negative sample weights in the same order.
    Returns float [...]; NaN where a weighting leaves no positive or no negative weight.

    Mann-Whitney form: P(score_pos > score_neg) + 0.5 * P(tie).
    """
    w_pos = np.add.reduceat(weights * pos_sorted, group_starts, axis=-1)
    w_neg = np.add.reduceat(weights * ~pos_sorted, group_starts, axis=-1)
    neg_below = np.cumsum(w_neg, axis=-1) - w_neg
    wins = (w_pos * (neg_below + 0.5 * w_neg)).sum(axis=-1)
    pairs = w_pos.sum(axis=-1) * w_neg.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pairs > 0, wins / pairs, np.nan)


def _group_codes(groups: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Group ids [n] (for example patient ids) -> (integer code per entry, number of groups)."""
    groups = np.asarray(groups).reshape(-1)
    if groups.shape[0] != n:
        raise ValueError(f"groups has {groups.shape[0]} entries, expected {n}")
    codes, uniques = pd.factorize(groups)
    if (codes < 0).any():
        raise ValueError("groups must not be missing for labeled entries")
    return codes.astype(np.int64), int(len(uniques))


def bootstrap_auroc_ci(
    y: np.ndarray,
    score: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
    level: float = 0.95,
    groups: np.ndarray | None = None,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap confidence interval of the AUROC.

    y, score: arrays [N]. groups: optional array [N] of group ids (patient ids), aligned with y.

    Without groups, rows are resampled with replacement n_boot times, which treats rows as
    independent. With several ECGs per patient that interval is too narrow. With groups, whole
    patients are resampled (as many draws as there are patients among the labeled rows) and
    every ECG of a drawn patient comes along, so ECGs of one patient stay together.

    Resamples that miss one of the classes are discarded. Returns (lo, hi) at the given
    two-sided level, or (None, None) when the AUROC is undefined or fewer than two resamples
    were usable.

    With groups, (None, None) is also returned when no honest interval exists:
      * fewer than 2 groups among the labeled rows (every resample would be the same data, so
        the interval would have zero width), or
      * fewer than MIN_USABLE_RESAMPLES (80%) of the resamples hold both classes. That happens
        when one class sits in very few patients; the resamples that survive all contain those
        patients, and the interval from them alone would be too narrow.
    """
    labeled = ~np.isnan(np.asarray(y, dtype=np.float64).reshape(-1))
    pos, score = labeled_pairs(y, score)
    n, n_pos = int(pos.size), int(pos.sum())
    if n_pos == 0 or n_pos == n or n_boot < 2:
        return None, None
    order = np.argsort(score, kind="stable")
    pos_sorted, score_sorted = pos[order], score[order]
    group_starts = np.flatnonzero(np.r_[True, score_sorted[1:] != score_sorted[:-1]])
    if groups is not None:
        groups = np.asarray(groups).reshape(-1)
        if groups.shape[0] != labeled.shape[0]:
            raise ValueError(f"groups has {groups.shape[0]} entries, y has {labeled.shape[0]}")
        codes, n_groups = _group_codes(groups[labeled], n)
        if n_groups < 2:
            return None, None
        group_of_sorted = codes[order]

    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_boot, 4_000_000 // n))  # bounds memory at about 32 MB of counts
    aurocs = []
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        if groups is None:
            counts = rng.multinomial(n, np.full(n, 1.0 / n), size=size)  # [chunk, n]
        else:
            # How often each patient was drawn, copied to every row of that patient.
            drawn = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=size)  # [chunk, G]
            counts = drawn[:, group_of_sorted]  # [chunk, n]
        aurocs.append(_weighted_auroc(pos_sorted, group_starts, counts))
    values = np.concatenate(aurocs)
    n_drawn = values.size
    values = values[~np.isnan(values)]
    if values.size < 2:
        return None, None
    if groups is not None and values.size < MIN_USABLE_RESAMPLES * n_drawn:
        return None, None
    tail = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return float(lo), float(hi)


def evaluate_tasks(
    labels: np.ndarray,
    scores: np.ndarray,
    task_keys: Sequence[str],
    with_ci: bool = False,
    n_boot: int = 200,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, dict]:
    """Per-task metrics for a multi-task prediction matrix.

    labels: float [N, T] with NaN = unlabeled. scores: float [N, T]. task_keys: T names.
    groups: optional array [N] of patient ids. When given, the bootstrap intervals resample
            patients instead of rows (see bootstrap_auroc_ci). It has no effect on the point
            estimates.
    Returns {task_key: {"auroc", "auprc", "n", "n_pos"}} with an entry for every task (tasks
    without labels get auroc None and n 0). With with_ci=True each entry also has "auroc_lo" and
    "auroc_hi" (95% percentile bootstrap, None when undefined), matching ecgai.meta.TaskMeta.metrics.

    A task whose scores are not finite on ALL of its labeled rows has no predictions (an untrained
    head stored as NaN, as in teacher_logits.npz); it gets auroc None with its label counts.
    Scores that are missing on only some labeled rows are an error.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 2 or labels.shape != scores.shape or labels.shape[1] != len(task_keys):
        raise ValueError(f"labels {labels.shape} and scores {scores.shape} must both be [N, {len(task_keys)}]")
    if groups is not None:
        groups = np.asarray(groups).reshape(-1)
        if groups.shape[0] != labels.shape[0]:
            raise ValueError(f"groups has {groups.shape[0]} entries, labels have {labels.shape[0]} rows")
    out: dict[str, dict] = {}
    for t, key in enumerate(task_keys):
        y = labels[:, t]
        labeled = ~np.isnan(y)
        # Index first so that scores of unlabeled rows (which may be NaN) are never inspected.
        y, s = y[labeled], scores[labeled, t]
        if y.size and not np.isfinite(s).any():
            m = {"auroc": None, "auprc": None, "n": int(y.size), "n_pos": int((y == 1.0).sum())}
            lo, hi = None, None
        else:
            m = binary_metrics(y, s)
            lo, hi = (None, None)
            if with_ci:
                lo, hi = bootstrap_auroc_ci(y, s, n_boot=n_boot, seed=seed, groups=None if groups is None else groups[labeled])
        if with_ci:
            m["auroc_lo"], m["auroc_hi"] = lo, hi
        out[key] = m
    return out


# ---- operating thresholds and risk bands -------------------------------------------------------


def _band_limits(thresholds: Mapping) -> tuple[float, float]:
    """(lo, hi): the smaller and the larger of the two operating thresholds."""
    a, b = (float(thresholds[point]["threshold"]) for point in OPERATING_POINTS)
    return min(a, b), max(a, b)


def _band_codes(prob: np.ndarray, thresholds: Mapping) -> np.ndarray:
    """Band of every entry as an index into BANDS (0 low, 1 intermediate, 2 high).

    prob: float array of any shape. Entries that are not finite get -1.
    """
    prob = np.asarray(prob, dtype=np.float64)
    lo, hi = _band_limits(thresholds)
    with np.errstate(invalid="ignore"):
        codes = np.where(prob >= hi, 2, np.where(prob < lo, 0, 1))
    return np.where(np.isfinite(prob), codes, -1).astype(np.int8)


def _risk_band(p: float, thresholds: Mapping | None) -> str | None:
    """Risk band of one probability, the same rule as ecgai.meta.risk_band (see module docstring).

    Returns "low", "intermediate" or "high"; None without thresholds or when p is not finite.
    Kept here only so that band counts do not depend on the order in which changes to
    ecgai.meta land; a test checks that the two functions agree.
    """
    if not thresholds or any(point not in thresholds for point in OPERATING_POINTS):
        return None
    code = int(_band_codes(np.array([p], dtype=np.float64), thresholds)[0])
    return BANDS[code] if code >= 0 else None


def band_counts(y: np.ndarray, prob: np.ndarray, thresholds: Mapping) -> dict:
    """Labeled entries per risk band.

    y, prob: arrays [N] (unlabeled entries are dropped). thresholds: a thresholds object.
    Returns {"low": {"n", "n_pos"}, "intermediate": {...}, "high": {...}}: how many labeled
    entries fall in each band and how many of them are positive.
    """
    pos, prob = labeled_pairs(y, prob)
    codes = _band_codes(prob, thresholds)
    return {band: {"n": int((codes == i).sum()), "n_pos": int((pos & (codes == i)).sum())} for i, band in enumerate(BANDS)}


def band_shares(prob: np.ndarray, thresholds: Mapping | None) -> dict | None:
    """Share of entries per risk band, labels not needed: {"low", "intermediate", "high"}.

    prob: array [N] of finite probabilities. Returns None without thresholds or without entries.
    """
    prob = np.asarray(prob, dtype=np.float64).reshape(-1)
    if not thresholds or prob.size == 0:
        return None
    if not np.isfinite(prob).all():
        raise ValueError("probabilities must be finite")
    codes = _band_codes(prob, thresholds)
    return {band: float(np.mean(codes == i)) for i, band in enumerate(BANDS)}


def _gap_midpoint(lower: float, upper: float) -> float | None:
    """The midpoint between two observed values, or None when they are too close together.

    "Too close" means that the midpoint is within THRESHOLD_MARGIN_STEPS (64) float steps of
    one of them: a threshold between them might not survive the rounding differences between two
    implementations of the sigmoid.
    """
    mid = lower + (upper - lower) / 2.0
    margin = THRESHOLD_MARGIN_STEPS * float(np.spacing(max(abs(lower), abs(upper))))
    return float(mid) if (mid - lower > margin and upper - mid > margin) else None


def _threshold_below(observed: np.ndarray, value: float) -> float:
    """A threshold just below an observed value: `value` and everything above it is called positive.

    observed: the distinct observed probabilities in ascending order; value is one of them.
    Returns the midpoint between value and its lower neighbour. If the two are too close
    (_gap_midpoint), the next gap further down is used, which only raises sensitivity. Below the
    smallest observed value the neighbour is taken to be 0; such a threshold calls everything
    positive.
    """
    j = int(np.searchsorted(observed, value))
    while j > 0:
        mid = _gap_midpoint(float(observed[j - 1]), float(observed[j]))
        if mid is not None:
            return mid
        j -= 1
    lowest = float(observed[0])
    mid = _gap_midpoint(0.0, lowest) if lowest > 0.0 else None
    return mid if mid is not None else float(np.nextafter(min(lowest, 0.0), -np.inf))


def _threshold_above(observed: np.ndarray, value: float) -> float:
    """A threshold just above an observed value: `value` and everything below it is called negative.

    Mirror image of _threshold_below: the midpoint between value and its upper neighbour, moving
    further up over gaps that are too small (which only raises specificity). Above the largest
    observed value the neighbour is taken to be 1; such a threshold calls nothing positive.
    """
    j = int(np.searchsorted(observed, value))
    while j < observed.size - 1:
        mid = _gap_midpoint(float(observed[j]), float(observed[j + 1]))
        if mid is not None:
            return mid
        j += 1
    highest = float(observed[-1])
    mid = _gap_midpoint(highest, 1.0) if highest < 1.0 else None
    return mid if mid is not None else float(np.nextafter(max(highest, 1.0), np.inf))


def _rates(pos_scores: np.ndarray, neg_scores: np.ndarray, threshold: float) -> dict:
    return {
        "sensitivity": float(np.mean(pos_scores >= threshold)),
        "specificity": float(np.mean(neg_scores < threshold)),
    }


def operating_thresholds(y: np.ndarray, prob: np.ndarray, min_per_class: int = MIN_BAND_PER_CLASS) -> dict | None:
    """The thresholds object of a task (ecgai.meta.TaskMeta.thresholds), from the validation split.

    y, prob: arrays [N]; prob is the calibrated probability. A case is called positive when
    prob >= threshold.

    Returns None when there are fewer than min_per_class (20) labeled positives or negatives:
    the task then has no risk bands and the app shows the probability alone. Otherwise:
        {
          "sens90": {"threshold", "sensitivity", "specificity"},
          "spec90": {"threshold", "sensitivity", "specificity"},
          "n_pos": int, "n_neg": int,
          "bands": {"low": {"n", "n_pos"}, "intermediate": {"n", "n_pos"}, "high": {"n", "n_pos"}},
          "test": None,
        }
      sens90  the highest threshold whose sensitivity is at least 90%.
      spec90  the lowest threshold whose specificity is at least 90%.
      bands   the labeled rows per risk band (band_counts), so a reader can see for example
              that 12 of 240 validation ECGs in the high band had the finding.
      test    filled in by the caller with thresholds_on_split on the held-out test split.

    Threshold values are never equal to an observed probability. Each one is the midpoint
    between two neighbouring distinct observed values, so a tiny rounding difference between two
    implementations of the sigmoid (Python, the browser) cannot move an ECG across a threshold.
    If no threshold between observed values reaches 90% specificity (heavy ties at the top), the
    spec90 threshold lies above every observed value and calls nothing positive: halfway between
    the top value and 1, and just above 1 only when the top value is 1 itself. In the same way
    the sens90 threshold can lie below every observed value (just below 0 when the lowest value
    is 0) and then calls everything positive. So a threshold can be slightly outside 0 to 1;
    that means "no ECG can reach this side of the cut".

    The sensitivity and specificity stored next to each threshold are measured on the same rows
    the thresholds were chosen on, so they are at least 90% by construction. The "test" block
    holds the honest, out-of-sample rates.
    """
    pos, prob = labeled_pairs(y, prob)
    pos_scores, neg_scores = np.sort(prob[pos]), np.sort(prob[~pos])
    if min(pos_scores.size, neg_scores.size) < max(1, int(min_per_class)):
        return None
    observed = np.unique(prob)
    eps = 1e-9  # guards the ceil against products such as 0.9 * 10 = 9.000000000000002

    # Sensitivity at threshold t is the share of positives with prob >= t. The k-th largest
    # positive score with k = ceil(0.9 * n_pos) must still count as positive, so the threshold
    # goes just below it.
    k = max(1, math.ceil(TARGET_RATE * pos_scores.size - eps))
    sens_threshold = _threshold_below(observed, float(pos_scores[pos_scores.size - k]))

    # Specificity at threshold t is the share of negatives with prob < t. The m-th smallest
    # negative score with m = ceil(0.9 * n_neg) must still count as negative, so the threshold
    # goes just above it.
    m = max(1, math.ceil(TARGET_RATE * neg_scores.size - eps))
    spec_threshold = _threshold_above(observed, float(neg_scores[m - 1]))

    out = {
        "sens90": {"threshold": sens_threshold, **_rates(pos_scores, neg_scores, sens_threshold)},
        "spec90": {"threshold": spec_threshold, **_rates(pos_scores, neg_scores, spec_threshold)},
        "n_pos": int(pos_scores.size),
        "n_neg": int(neg_scores.size),
    }
    out["bands"] = band_counts(pos, prob, out)
    out["test"] = None
    return out


def thresholds_on_split(y: np.ndarray, prob: np.ndarray, thresholds: Mapping | None) -> dict | None:
    """Apply existing thresholds to another split: the "test" block of a thresholds object.

    y, prob: labels and calibrated probabilities [N] of the other split (normally test).
    thresholds: the object returned by operating_thresholds on the validation split.

    Returns {"sens90": {"sensitivity", "specificity"}, "spec90": {"sensitivity", "specificity"},
    "n_pos", "n_neg", "bands": {...}} measured on the given rows. These are out-of-sample rates:
    the thresholds were not chosen on these rows. Returns None when thresholds is None or the
    split does not have both classes (the rates would be undefined).
    """
    pos, prob = labeled_pairs(y, prob)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if not thresholds or n_pos == 0 or n_neg == 0:
        return None
    out: dict = {point: _rates(prob[pos], prob[~pos], float(thresholds[point]["threshold"])) for point in OPERATING_POINTS}
    out["n_pos"], out["n_neg"] = n_pos, n_neg
    out["bands"] = band_counts(pos, prob, thresholds)
    return out


# ---- model selection ---------------------------------------------------------------------------

# Task groups that take part in model selection. Auxiliary heads never do.
SELECTION_GROUPS: tuple[str, ...] = ("target", "finding")


def summary_score(metrics: dict[str, dict], task_keys: Sequence[str], trainable_mask: Sequence[bool]) -> float:
    """Model selection score: clinical targets and ECG findings count the same.

    metrics: output of evaluate_tasks. trainable_mask: bool [T] aligned with task_keys.

    The mean AUROC is taken over the trainable "target" heads and, separately, over the trainable
    "finding" heads (ecgai.tasks groups); the score is the mean of those two numbers. A plain
    mean over all heads would let the many findings outvote the few clinical targets. When only
    one of the groups has a trainable head with a defined AUROC, the score is that group's mean.
    Auxiliary heads and tasks whose AUROC is None are skipped. Returns 0.0 when no task
    qualifies, so comparisons such as "score > best" stay well defined.
    """
    if len(task_keys) != len(trainable_mask):
        raise ValueError("task_keys and trainable_mask differ in length")
    values: dict[str, list[float]] = {group: [] for group in SELECTION_GROUPS}
    for key, trainable in zip(task_keys, trainable_mask):
        group = get_task(key).group
        if not trainable or group not in values:
            continue
        auroc = metrics.get(key, {}).get("auroc")
        if auroc is not None:
            values[group].append(float(auroc))
    group_means = [float(np.mean(v)) for v in values.values() if v]
    return float(np.mean(group_means)) if group_means else 0.0
