"""Evaluation metrics for partially labeled binary tasks.

Conventions used everywhere in this module:
  y      labels, 1.0 positive, 0.0 negative, NaN = not labeled (dropped before any computation).
  score  any real-valued score where higher means more likely positive (logits or probabilities).
  A prediction is positive when score >= threshold, the same rule as ecgai.meta.risk_band.
Undefined results are None (never NaN), so metric dicts can be written as strict JSON.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ecgai.tasks import get_task

# Sensitivity and specificity level of the two operating points (the "90" in sens90 and spec90).
TARGET_RATE = 0.90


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


def bootstrap_auroc_ci(
    y: np.ndarray,
    score: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap confidence interval of the AUROC.

    y, score: arrays [N]. Rows are resampled with replacement n_boot times; resamples that miss
    one of the classes are discarded. Returns (lo, hi) at the given two-sided level, or
    (None, None) when the AUROC is undefined or fewer than two resamples were usable.

    Rows are treated as independent. With several ECGs per patient the interval is somewhat too
    narrow (a patient-level bootstrap would be needed to account for that).
    """
    pos, score = labeled_pairs(y, score)
    n, n_pos = int(pos.size), int(pos.sum())
    if n_pos == 0 or n_pos == n or n_boot < 2:
        return None, None
    order = np.argsort(score, kind="stable")
    pos_sorted, score_sorted = pos[order], score[order]
    group_starts = np.flatnonzero(np.r_[True, score_sorted[1:] != score_sorted[:-1]])

    rng = np.random.default_rng(seed)
    pvals = np.full(n, 1.0 / n)
    chunk = max(1, min(n_boot, 4_000_000 // n))  # bounds memory at about 32 MB of counts
    aurocs = []
    for start in range(0, n_boot, chunk):
        counts = rng.multinomial(n, pvals, size=min(chunk, n_boot - start))  # [chunk, n]
        aurocs.append(_weighted_auroc(pos_sorted, group_starts, counts))
    values = np.concatenate(aurocs)
    values = values[~np.isnan(values)]
    if values.size < 2:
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
) -> dict[str, dict]:
    """Per-task metrics for a multi-task prediction matrix.

    labels: float [N, T] with NaN = unlabeled. scores: float [N, T]. task_keys: T names.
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
            lo, hi = bootstrap_auroc_ci(y, s, n_boot=n_boot, seed=seed) if with_ci else (None, None)
        if with_ci:
            m["auroc_lo"], m["auroc_hi"] = lo, hi
        out[key] = m
    return out


def _rates(pos_scores: np.ndarray, neg_scores: np.ndarray, threshold: float) -> dict:
    return {
        "threshold": float(threshold),
        "sensitivity": float(np.mean(pos_scores >= threshold)),
        "specificity": float(np.mean(neg_scores < threshold)),
    }


def operating_thresholds(y: np.ndarray, prob: np.ndarray) -> dict | None:
    """Two operating points for the risk bands in ecgai.meta.

    y, prob: arrays [N]; prob is normally the calibrated probability. A case is called positive
    when prob >= threshold.

    Returns {"sens90": {"threshold", "sensitivity", "specificity"}, "spec90": {...}}:
      sens90  the highest threshold whose sensitivity is at least 90%.
      spec90  the lowest threshold whose specificity is at least 90%. Candidate thresholds are
              the observed values of prob; if even the largest one is not specific enough (heavy
              ties at the top), the threshold is the next float above it, which calls nothing positive.
    The reported sensitivity and specificity are measured on the same data.
    Returns None when the labeled entries do not contain both classes.
    """
    pos, prob = labeled_pairs(y, prob)
    pos_scores, neg_scores = np.sort(prob[pos]), np.sort(prob[~pos])
    if pos_scores.size == 0 or neg_scores.size == 0:
        return None
    eps = 1e-9  # guards the ceil against products such as 0.9 * 10 = 9.000000000000002

    # Sensitivity at threshold t is the share of positives with prob >= t, so the highest
    # admissible threshold is the k-th largest positive score with k = ceil(0.9 * n_pos).
    k = max(1, math.ceil(TARGET_RATE * pos_scores.size - eps))
    sens_threshold = pos_scores[pos_scores.size - k]

    # Specificity at threshold t is the share of negatives with prob < t. At least m negatives
    # must lie strictly below t, so t must exceed the m-th smallest negative score.
    m = max(1, math.ceil(TARGET_RATE * neg_scores.size - eps))
    floor = neg_scores[m - 1]
    candidates = np.unique(prob)
    above = candidates[candidates > floor]
    spec_threshold = above[0] if above.size else np.nextafter(candidates[-1], np.inf)

    return {
        "sens90": _rates(pos_scores, neg_scores, sens_threshold),
        "spec90": _rates(pos_scores, neg_scores, spec_threshold),
    }


def summary_score(metrics: dict[str, dict], task_keys: Sequence[str], trainable_mask: Sequence[bool]) -> float:
    """Model selection score: mean AUROC over the trainable tasks that are not auxiliary heads.

    metrics: output of evaluate_tasks. trainable_mask: bool [T] aligned with task_keys.
    Tasks whose AUROC is None are skipped. Returns 0.0 when no task qualifies, so comparisons
    such as "score > best" stay well defined.
    """
    if len(task_keys) != len(trainable_mask):
        raise ValueError("task_keys and trainable_mask differ in length")
    values = []
    for key, trainable in zip(task_keys, trainable_mask):
        if not trainable or get_task(key).group == "aux":
            continue
        auroc = metrics.get(key, {}).get("auroc")
        if auroc is not None:
            values.append(float(auroc))
    return float(np.mean(values)) if values else 0.0
