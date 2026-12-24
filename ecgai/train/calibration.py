"""Platt scaling: map a raw logit to a calibrated probability, p = sigmoid(a * logit + b).

The pair (a, b) is fitted per task on the validation split and stored in model_meta.json
(ecgai.meta.TaskMeta.calibration); the browser applies exactly this formula.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit

from ecgai.train.metrics import labeled_pairs

# Below this many positives or negatives a slope cannot be estimated reliably.
MIN_PER_CLASS = 10
# Lower bound of the slope, in units of "per standard deviation of the logit".
_MIN_SLOPE = 1e-6


def _prior_correction(logit: np.ndarray, n_pos: int) -> float:
    """Offset b such that mean(sigmoid(logit + b)) equals the smoothed prevalence (n_pos + 1) / (n + 2).

    The add-one smoothing keeps b finite when a class is absent. Returns 0 without data.
    """
    n = logit.size
    if n == 0:
        return 0.0
    target = (n_pos + 1.0) / (n + 2.0)
    lo, hi = -40.0 - float(logit.max()), 40.0 - float(logit.min())
    return float(brentq(lambda b: float(expit(logit + b).mean()) - target, lo, hi, xtol=1e-10))


def fit_platt(y: np.ndarray, logit: np.ndarray, min_per_class: int = MIN_PER_CLASS) -> dict[str, float]:
    """Fit p = sigmoid(a * logit + b) by logistic regression of the label on the logit.

    y:     labels [N], 1.0 / 0.0 / NaN (NaN entries are dropped).
    logit: raw model logits [N].
    Returns {"a": float, "b": float} with a > 0, always finite.

    Targets are smoothed as in Platt (1999): (n_pos + 1) / (n_pos + 2) for positives and
    1 / (n_neg + 2) for negatives. This keeps the fit finite when the classes are perfectly
    separated and has no visible effect once there are a few hundred labels.

    Fallback: with fewer than min_per_class positives or negatives (or a constant logit) the slope
    is left at a = 1 and only the offset is corrected so that the mean predicted probability
    matches the (smoothed) prevalence of the labels. With no labels at all the result is the
    identity, a = 1 and b = 0.
    """
    pos, logit = labeled_pairs(y, logit)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    scale = float(logit.std()) if logit.size else 0.0
    if n_pos < min_per_class or n_neg < min_per_class or scale < 1e-12:
        return {"a": 1.0, "b": _prior_correction(logit, n_pos)}

    # Standardize the logit so the optimizer sees a well conditioned problem whatever its range.
    center = float(logit.mean())
    x = (logit - center) / scale
    target = np.where(pos, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

    def nll(params: np.ndarray) -> tuple[float, np.ndarray]:
        z = params[0] * x + params[1]
        loss = float(np.mean(np.logaddexp(0.0, z) - target * z))
        residual = expit(z) - target
        return loss, np.array([np.mean(residual * x), np.mean(residual)])

    start = np.array([1.0, np.log(target.mean() / (1.0 - target.mean()))])
    result = minimize(nll, start, jac=True, method="L-BFGS-B", bounds=[(_MIN_SLOPE, None), (None, None)])
    slope, offset = float(result.x[0]), float(result.x[1])
    if not (np.isfinite(slope) and np.isfinite(offset)):
        return {"a": 1.0, "b": _prior_correction(logit, n_pos)}
    a = slope / scale
    return {"a": a, "b": offset - a * center}


def apply_platt(logit: np.ndarray, calibration: dict[str, float]) -> np.ndarray:
    """Calibrated probabilities sigmoid(a * logit + b), same shape as logit (float64).

    This uses scipy's expit. The serving code (ecgai.meta, web/meta.js) writes the sigmoid out
    by hand, and the two can differ in the last bit. That cannot move an ECG into another risk
    band, because ecgai.train.metrics.operating_thresholds never puts a threshold on (or right
    next to) an observed probability.
    """
    z = float(calibration["a"]) * np.asarray(logit, dtype=np.float64) + float(calibration["b"])
    return expit(z)
