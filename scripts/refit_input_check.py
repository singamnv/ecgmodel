"""Refit the input check head of an image checkpoint so it also rejects turned pages.

    .venv/bin/python scripts/refit_input_check.py \
        --checkpoint runs/NAME/best.pt --out runs/NAME/best_refit.pt [--n-ecgs 3000] [--seed 0] [--workers 1]

Why. The input check head (ecgai.tasks.INPUT_CHECK_TASK, "is this a full 12-lead ECG page?") was
trained on upright ECG pages against generated non-ECG images only. It therefore lets a page that
lies on its side or upside down pass, and a picture that shows two ECGs, and the other heads then
give confident numbers that mean nothing. This script fits that one head again on the frozen
network and leaves every other number of the model untouched. By default it fits against turned
pages and non-ECG images only (--two-ecg-weight 0); see below why the two-ECG pictures are left
out unless asked for.

What it does.
  1. Loads the checkpoint the way ecgai.train.export does (the EMA weights when the checkpoint
     has them, ecgai.train.evaluate.load_image_checkpoint).
  2. Samples --n-ecgs ECGs of the TRAIN split, the same number from every dataset of the stores
     in the checkpoint config. Validation and test ECGs are never used for the fit. For every
     ECG it draws, with the renderer calls of training (ecgai.train.export.InputCheckPictures):
         1 upright page (profile "clean" for every third ECG, the training profile otherwise),
         3 copies of that page turned clockwise by 90, 180 and 270 degrees (turned before
           preprocessing, as the rotate argument of ecgai.preprocess does),
         2 pictures with this ECG and another one (one above the other, and side by side;
           they count in the fit only with --two-ecg-weight above 0),
         --non-ecg-per-ecg generated non-ECG images (ecgai.render.render_non_ecg).
     The upright page is the positive, everything else is a negative.
  3. Runs the frozen network in eval mode and keeps the pooled features [pictures, D], the
     input of the linear head.
  4. Fits a logistic regression on standardized features (fit_logistic). Two settings are
     chosen on a held-out part of the sampled TRAIN ECGs, split by patient (choose_settings):
     the regularization strength, and how many times a non-ECG image counts in the fit. The
     held-out ECGs are drawn the way the export draws its pictures (clean page and simulated
     photo, all seven kinds), the candidates are fitted on the other ECGs, and the best
     candidate rejects most of its worst kind of negative at the cut that lets 99% of the
     held-out upright pages pass. The final fit uses all sampled ECGs. The scaling is folded
     into the weights (fold_scaling), so the head stays one linear layer on the raw features.
  5. Writes a checkpoint that differs from the input only in the row of that head in
     head.weight and head.bias, in every state dict the checkpoint holds (replace_head_row). The
     row was fitted on the features of the weights export uses; a second state dict (the raw
     last-step weights next to the EMA weights) gets the same row. What was done is recorded
     under extra["input_check_refit"]. The script then loads the written file with
     ecgai.train.common.load_checkpoint and asserts that every other tensor is identical and
     that the logits of all other heads on a few pictures are identical, bit for bit.
  6. Prints, for the old row and the new row, on VALIDATION ECGs the fit never saw (each as a
     clean page and as a simulated photo): the pass rate of upright pages and the reject rate
     of turned pages, two-ECG pictures and non-ECG images, at the cut that lets 99% of the
     upright validation pages pass.

One linear layer cannot do everything at once. Pages with only a few leads (a kind of non-ECG
image) show less than a page and two-ECG pictures show more, and the frozen features do not
separate both from a full page equally well. Measured on validation for
runs/image_cpu_convnext_atto/best.pt: with the two-ECG pictures in the fit the head rejects
about 95% of the non-ECG images, 98% of the pages turned by 180 degrees and 97% to 99% of the
two-ECG pictures. With --two-ecg-weight 0 (the default) it rejects about 98% of the non-ECG
images and nearly all turned pages, and fewer than a quarter of the two-ECG pictures.
--non-ecg-weight and --c set the other two settings by hand.

A side effect of the two-ECG pictures in the fit, measured in review on 210 TEST ECGs with
pictures drawn apart from this script (cut that lets 99% of the upright pages pass): the head
then also rejects single upright pages that fill only part of the picture. It rejected 21% of
pages that take 71% of the picture width (old row 4%), 7% of pages tilted by 10 degrees (old
row 2%) and 96% of landscape pages inside a portrait picture (old row 28%). The other heads
read the first two kinds nearly like the full page, so these rejections are a loss. They read
the page inside a portrait picture (half the input width) much less like the full page, so
that rejection may be wanted. With --two-ecg-weight 0 all three stay at the level of the old
row, which is why 0 is the default: a page with margins is a common picture and two ECGs in one
picture is a rare one. With either setting the left half of a page passes more often than with the old row
(about 63% against 14%). The export does not report these kinds of pictures.

The logit of the new row has another scale than the old one. That does not matter: the export
calibrates the head and sets its threshold again (ecgai.train.export.fit_input_check).

Run time on 2 CPU threads: about 20 pictures per second, so about 32 minutes with the defaults
(3,000 train ECGs x 8 pictures, 600 held-out train ECGs x 14 pictures, 300 validation ECGs x 14
pictures). --cache DIR keeps the extracted features, so a second run with other fit settings
needs seconds. Cached features are reused only for the same checkpoint file (sha256), the same
ECGs, pictures and seed; anything else is extracted again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecgai.render import PROFILES  # noqa: E402
from ecgai.tasks import INPUT_CHECK_TASK  # noqa: E402
from ecgai.train.common import CombinedData, load_checkpoint, load_data, save_checkpoint  # noqa: E402
from ecgai.train.dataset import EVAL_SEED  # noqa: E402
from ecgai.train.evaluate import load_image_checkpoint  # noqa: E402
from ecgai.train.export import NON_ECG_KIND, TURNED_KINDS, TWO_ECG_KINDS, UPRIGHT_KIND, InputCheckPictures, predict_pictures  # noqa: E402

HEAD_WEIGHT, HEAD_BIAS = "head.weight", "head.bias"
PASS_RATE = 0.99  # share of upright pages the cut must let pass
C_GRID: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 0.3)  # inverse regularization strengths tried
# How many times a generated non-ECG image counts in the fit, values tried. Pages with only a few
# leads are the non-ECG images closest to a full page; more weight keeps the head rejecting them
# while it learns to reject turned pages and two-ECG pictures.
NON_ECG_WEIGHT_GRID: tuple[float, ...] = (1.0, 2.0, 4.0)
VAL_PROFILES: tuple[str, ...] = ("clean", "eval_photo")  # the renderings the export measures the input check on
N_CHECK_ECGS = 4  # validation ECGs behind the "other heads are identical" check


def picture_kinds(non_ecg_per_ecg: int) -> tuple[str, ...]:
    """The pictures drawn per ECG, in order: upright, three turns, two two-ECG layouts, non-ECG images."""
    if int(non_ecg_per_ecg) < 1:
        raise ValueError("at least one non-ECG image per ECG is needed")
    return (UPRIGHT_KIND,) + TURNED_KINDS + TWO_ECG_KINDS + (NON_ECG_KIND,) * int(non_ecg_per_ecg)


def sample_train_rows(data: CombinedData, n_ecgs: int, seed: int) -> np.ndarray:
    """Row positions of about n_ecgs TRAIN split ECGs, the same number from every dataset, in random order.

    A dataset with fewer train ECGs than its share gives all it has. The order is shuffled, so
    neighbours (the partners of the two-ECG pictures) come from any dataset.
    """
    rows = data.split_indices("train")
    if len(rows) == 0:
        raise ValueError("the stores hold no train rows")
    rng = np.random.default_rng([int(seed), 11])
    datasets = data.index["dataset"].to_numpy().astype(str)[rows]
    names = sorted(set(datasets.tolist()))
    share = max(1, int(n_ecgs) // len(names))
    picked = [rng.choice(rows[datasets == name], size=min(share, int((datasets == name).sum())), replace=False) for name in names]
    return rng.permutation(np.concatenate(picked))


def patient_holdout(patients: Sequence, share: float, seed: int) -> np.ndarray:
    """Bool [n]: True for the items of a random part of the patients, about `share` of the patients.

    All items of one patient fall on the same side, so the held-out part shares no patient with
    the rest.
    """
    if not 0.0 < float(share) < 1.0:
        raise ValueError("the held-out share must lie between 0 and 1")
    patients = np.asarray(patients).astype(str)
    unique = np.unique(patients)
    if len(unique) < 2:
        raise ValueError("a held-out part needs at least two patients")
    rng = np.random.default_rng([int(seed), 12])
    n_out = min(len(unique) - 1, max(1, int(round(float(share) * len(unique)))))
    return np.isin(patients, rng.permutation(unique)[:n_out])


def picture_weights(kinds: np.ndarray, non_ecg_weight: float = 1.0, two_ecg_weight: float = 1.0) -> np.ndarray:
    """One weight per picture for fit_logistic: float64 [n], summing to n.

    kinds: str [n], "upright" for a positive. The upright pages together weigh as much as the
    negatives together, however many pictures each side has. Within the negatives every
    picture counts once, a generated non-ECG image ("non_ecg") counts non_ecg_weight times and
    a two-ECG picture two_ecg_weight times (0 leaves the two-ECG pictures out of the fit).
    """
    kinds = np.asarray(kinds).astype(str).reshape(-1)
    if not float(non_ecg_weight) > 0.0:
        raise ValueError("non_ecg_weight must be positive")
    if float(two_ecg_weight) < 0.0:
        raise ValueError("two_ecg_weight must not be negative")
    positive = kinds == UPRIGHT_KIND
    if not positive.any() or positive.all():
        raise ValueError("the fit needs upright pages and negatives")
    factor = np.where(kinds == NON_ECG_KIND, float(non_ecg_weight), np.where(np.isin(kinds, TWO_ECG_KINDS), float(two_ecg_weight), 1.0))
    negative = factor * ~positive
    return 0.5 * kinds.size * (positive / positive.sum() + negative / negative.sum())


def fit_logistic(features: np.ndarray, y: np.ndarray, c: float, weights: np.ndarray | None = None, max_iter: int = 5000) -> tuple[np.ndarray, float]:
    """A logistic regression on standardized features, returned for the RAW features: (weight [D] float64, bias).

    features: [n, D]. y: [n] with 1 for a positive and 0 for a negative. c: inverse strength of
    the L2 penalty on the standardized weights (smaller is stronger). weights: one weight per
    picture [n] (picture_weights); they are scaled to sum to n. Default: the two classes get the
    same total weight, however many pictures each has (n / (2 * size of the picture's class)).
    With picture weights s it minimizes
        c * sum_i s_i * log(1 + exp(-t_i * (z_i @ coef + intercept))) + 0.5 * |coef|^2
    over the standardized features z, with t = +1 for a positive and -1 for a negative (with
    the default weights this is the objective of scikit-learn's LogisticRegression(C=c,
    class_weight="balanced"); solved here with L-BFGS so the result does not depend on the
    installed scikit-learn). The intercept is not penalized. The standardization (mean and
    standard deviation of every feature over these pictures, unweighted) is folded into the
    result (fold_scaling), so logit = features @ weight + bias.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(y).astype(int).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("features must be [n, D] with one label per row")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("the fit needs positives (1) and negatives (0)")
    if not float(c) > 0.0:
        raise ValueError("c must be positive")
    n, d = x.shape
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = (x - mean) / sd
    sign = np.where(y == 1, 1.0, -1.0)
    if weights is None:
        weights = np.where(y == 1, n / (2.0 * int((y == 1).sum())), n / (2.0 * int((y == 0).sum())))
    else:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if weights.shape[0] != n or not (weights >= 0.0).all() or not weights.sum() > 0.0:
            raise ValueError("weights must hold one number per picture, none negative")
        weights = weights * (n / weights.sum())
    penalty = 1.0 / (float(c) * n)  # the objective above, divided by c * n

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        coef, intercept = params[:d], params[d]
        margin = sign * (z @ coef + intercept)
        value = float(np.sum(weights * np.logaddexp(0.0, -margin)) / n + 0.5 * penalty * float(coef @ coef))
        slope = -sign * weights * expit(-margin) / n
        return value, np.r_[z.T @ slope + penalty * coef, slope.sum()]

    result = minimize(objective, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": int(max_iter), "maxfun": 4 * int(max_iter), "ftol": 1e-12, "gtol": 1e-7})
    if not result.success:
        warnings.warn(f"the logistic fit with c = {c:g} stopped before it converged: {result.message}", RuntimeWarning, stacklevel=2)
    return fold_scaling(result.x[:d], float(result.x[d]), mean, sd)


def fold_scaling(coef: np.ndarray, intercept: float, mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, float]:
    """Weights for raw features from weights for standardized features: (weight [D] float64, bias).

    ((x - mean) / sd) @ coef + intercept equals x @ weight + bias for every x.
    """
    coef, mean, sd = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (coef, mean, sd))
    weight = coef / sd
    return weight, float(intercept) - float(np.dot(weight, mean))


def rates_at_cut(logit: np.ndarray, kinds: np.ndarray, cut: float | None = None) -> dict:
    """Pass rate of upright pages and reject rate per kind of negative at a cut on the logit.

    logit: [n]. kinds: str [n] with "upright" for the positives and any other name for a kind
    of negative. cut: a picture passes when its logit is at or above it. Default: the highest cut
    that lets at least PASS_RATE (99%) of the upright pages pass.
    Returns {"cut", "n_upright", "upright_pass_rate", "reject": {kind: {"n", "n_rejected",
    "reject_rate"}}, "worst_reject_rate", "mean_reject_rate"} (the last two over the kinds).
    """
    logit = np.asarray(logit, dtype=np.float64).reshape(-1)
    kinds = np.asarray(kinds).astype(str).reshape(-1)
    upright = np.sort(logit[kinds == UPRIGHT_KIND])
    if upright.size == 0:
        raise ValueError("no upright pages")
    if cut is None:
        cut = float(upright[int(np.floor((1.0 - PASS_RATE) * upright.size + 1e-9))])
    reject = {}
    for kind in sorted(set(kinds.tolist()) - {UPRIGHT_KIND}):
        values = logit[kinds == kind]
        n_rejected = int(np.sum(values < cut))
        reject[kind] = {"n": int(values.size), "n_rejected": n_rejected, "reject_rate": n_rejected / values.size}
    shares = [r["reject_rate"] for r in reject.values()]
    return {
        "cut": float(cut),
        "n_upright": int(upright.size),
        "upright_pass_rate": float(np.mean(upright >= cut)),
        "reject": reject,
        "worst_reject_rate": min(shares) if shares else None,
        "mean_reject_rate": float(np.mean(shares)) if shares else None,
    }


def choose_settings(
    fit_features: np.ndarray,
    fit_kinds: np.ndarray,
    held_features: np.ndarray,
    held_kinds: np.ndarray,
    c_grid: Sequence[float] = C_GRID,
    weight_grid: Sequence[float] = NON_ECG_WEIGHT_GRID,
    two_ecg_weight: float = 1.0,
) -> tuple[float, float, list[dict]]:
    """The fit settings that do best on held-out pictures: (c, non_ecg_weight, one result per candidate).

    fit_features [n, D] and fit_kinds str [n]: the pictures the candidates are fitted on.
    held_features [m, D] and held_kinds str [m]: pictures of other ECGs, which only score them.
    A candidate is a regularization strength c and a weight of the non-ECG images
    (picture_weights; two_ecg_weight is the same for all candidates). It is fitted with
    fit_logistic and scored with rates_at_cut on the held-out pictures. The best candidate has
    the highest reject rate of its worst kind of negative; ties go to the higher mean reject
    rate, then to the weight nearest 1, then to the smaller c. With two_ecg_weight 0 the
    two-ECG pictures are not in the fit, and they do not count for the choice either.
    Every result holds "c", "non_ecg_weight", the entries of rates_at_cut, and "score": the
    (worst, mean) reject rates the choice went by.
    """
    fit_kinds = np.asarray(fit_kinds).astype(str).reshape(-1)
    y = (fit_kinds == UPRIGHT_KIND).astype(int)
    held = np.asarray(held_features, dtype=np.float64)
    results = []
    for non_ecg_weight in sorted(float(v) for v in weight_grid):
        weights = picture_weights(fit_kinds, non_ecg_weight, two_ecg_weight)
        for c in sorted(float(v) for v in c_grid):
            weight, bias = fit_logistic(fit_features, y, c, weights)
            rates = rates_at_cut(held @ weight + bias, held_kinds)
            counted = [r["reject_rate"] for kind, r in rates["reject"].items() if float(two_ecg_weight) > 0.0 or kind not in TWO_ECG_KINDS]
            results.append({"c": c, "non_ecg_weight": non_ecg_weight, **rates, "score": [min(counted), float(np.mean(counted))]})
    best = max(results, key=lambda r: (round(r["score"][0], 6), round(r["score"][1], 6), -abs(r["non_ecg_weight"] - 1.0), -r["c"]))
    return float(best["c"]), float(best["non_ecg_weight"]), results


def replace_head_row(state: Mapping[str, torch.Tensor], column: int, weight: np.ndarray, bias: float) -> dict[str, torch.Tensor]:
    """A copy of a model state dict with one row of the linear head replaced.

    state: a state dict with "head.weight" [T, D] and "head.bias" [T]. column: the head to
    replace. weight: [D], bias: a number. The result holds new tensors for head.weight and
    head.bias, which differ from the old ones in that row only, and the very same tensor
    objects for everything else. The input is not changed.
    """
    old_weight, old_bias = state[HEAD_WEIGHT], state[HEAD_BIAS]
    row = torch.as_tensor(np.asarray(weight, dtype=np.float64).reshape(-1))
    if not 0 <= int(column) < old_weight.shape[0]:
        raise ValueError(f"the head has {old_weight.shape[0]} rows, there is no row {column}")
    if row.shape[0] != old_weight.shape[1]:
        raise ValueError(f"the row has {row.shape[0]} weights, the head expects {old_weight.shape[1]}")
    if not (bool(torch.isfinite(row).all()) and np.isfinite(float(bias))):
        raise ValueError("the new row holds values that are not finite")
    new_weight, new_bias = old_weight.clone(), old_bias.clone()
    new_weight[int(column)] = row.to(dtype=old_weight.dtype, device=old_weight.device)
    new_bias[int(column)] = float(bias)
    out = dict(state)
    out[HEAD_WEIGHT], out[HEAD_BIAS] = new_weight, new_bias
    return out


def assert_only_row_changed(old: Mapping[str, torch.Tensor], new: Mapping[str, torch.Tensor], column: int) -> None:
    """Raise AssertionError unless two state dicts are identical except for one row of the head."""
    assert list(old.keys()) == list(new.keys()), "the state dicts have different entries"
    others = [t for t in range(old[HEAD_WEIGHT].shape[0]) if t != int(column)]
    for name in old:
        if name == HEAD_WEIGHT or name == HEAD_BIAS:
            assert old[name].shape == new[name].shape and old[name].dtype == new[name].dtype, f"{name} changed its shape or type"
            assert torch.equal(old[name][others], new[name][others]), f"{name} changed outside row {column}"
        else:
            assert old[name].dtype == new[name].dtype and torch.equal(old[name], new[name]), f"{name} changed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(model, data: CombinedData, rows: np.ndarray, spec, profile, kinds: Sequence[str], seed: int, *, batch_size: int, workers: int, cache: Path | None, tag: str, log, source: str = "") -> np.ndarray:
    """Pooled features of the pictures of the given rows: float32 [len(rows), len(kinds), D].

    source: a text that names the weights and the input size the features come from (run() passes
    the sha256 of the checkpoint file, the state dict used and the model input size).
    With a cache folder the result is kept in DIR/tag.npz together with the ecg_uids, the
    profiles, the kinds, the seed and the source, and read from there only when all of them
    match. So features of another checkpoint are never reused: a file without a source (written
    by an earlier version of this script) or with another one is extracted again and replaced.
    """
    profiles = [profile] * len(rows) if isinstance(profile, str) else list(profile)
    uids = data.index["ecg_uid"].to_numpy().astype(str)[rows]
    path = None if cache is None else Path(cache) / f"{tag}.npz"
    if path is not None and path.exists():
        with np.load(path) as saved:
            same = (
                "source" in saved.files and str(saved["source"]) == str(source)
                and saved["ecg_uid"].tolist() == uids.tolist() and saved["profile"].tolist() == profiles
                and saved["kinds"].tolist() == list(kinds) and int(saved["seed"]) == int(seed)
            )
            if same:
                log(f"  {tag}: features of {len(rows)} ECGs read from {path}")
                return saved["features"]
        log(f"  {tag}: {path} holds features of other pictures or of another checkpoint; extracting again")
    start = time.time()
    features = predict_pictures(model, InputCheckPictures(data, rows, spec, profiles, kinds, seed=seed), batch_size=batch_size, num_workers=workers, features=True)
    seconds = time.time() - start
    log(f"  {tag}: {features.shape[0] * features.shape[1]} pictures of {len(rows)} ECGs in {seconds:.0f} s ({features.shape[0] * features.shape[1] / max(seconds, 1e-9):.1f} pictures per second)")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, features=features, ecg_uid=uids, profile=np.asarray(profiles), kinds=np.asarray(list(kinds)), seed=int(seed), source=str(source))
    return features


def flat(features: np.ndarray, kinds: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[items, K, D] features as one row per picture: (features [items * K, D], kinds str, item index int)."""
    n, k, d = features.shape
    return features.reshape(n * k, d), np.tile(np.asarray(list(kinds)), n), np.repeat(np.arange(n), k)


def rates_line(name: str, rates: Mapping) -> str:
    parts = [f"upright pass {100 * rates['upright_pass_rate']:.1f}% of {rates['n_upright']}"]
    parts += [f"{kind} rejected {100 * r['reject_rate']:.1f}% of {r['n']}" for kind, r in rates["reject"].items()]
    return f"  {name}: " + ", ".join(parts)


def run(args: argparse.Namespace, log=print) -> dict:
    """Do the refit described in the module docstring and return what was recorded in the checkpoint."""
    checkpoint, out = Path(args.checkpoint), Path(args.out)
    if out.resolve() == checkpoint.resolve():
        raise ValueError("--out must not be the input checkpoint")
    torch.manual_seed(int(args.seed))
    model, ckpt, spec = load_image_checkpoint(checkpoint, device="cpu")
    task_keys = list(ckpt["task_keys"])
    if INPUT_CHECK_TASK not in task_keys or not ckpt["trained_mask"][task_keys.index(INPUT_CHECK_TASK)]:
        raise ValueError(f"{checkpoint} has no trained {INPUT_CHECK_TASK} head; there is nothing to refit")
    column = task_keys.index(INPUT_CHECK_TASK)
    used_state = "ema_state" if ckpt["ema_state"] is not None else "model_state"
    source_sha256 = sha256_file(checkpoint)
    # What cached features must come from to be reused: this file, these weights, this input size.
    source = f"{source_sha256}:{used_state}:{spec.height}x{spec.width}"
    stores = list(args.stores) if args.stores else list(ckpt["config"]["stores"])
    data = load_data(stores)
    if list(data.task_keys) != task_keys:
        raise ValueError("the task list of the stores differs from the checkpoint")
    train_profile = str(ckpt["config"].get("train_profile", "train"))
    kinds = picture_kinds(args.non_ecg_per_ecg)
    log(f"checkpoint {checkpoint} (epoch {ckpt['epoch']}, weights from {used_state}), head {INPUT_CHECK_TASK} is row {column} of {len(task_keys)}")

    # ---- train pictures and features
    train_rows = sample_train_rows(data, args.n_ecgs, args.seed)
    splits = data.index["split"].to_numpy().astype(str)
    assert (splits[train_rows] == "train").all(), "the fit must use train ECGs only"
    profiles = ["clean" if j % 3 == 0 else train_profile for j in range(len(train_rows))]
    datasets = data.index["dataset"].to_numpy().astype(str)
    per_dataset = {name: int((datasets[train_rows] == name).sum()) for name in sorted(set(datasets[train_rows].tolist()))}
    log(f"fit on {len(train_rows)} train ECGs ({', '.join(f'{k} {v}' for k, v in per_dataset.items())}), {len(kinds)} pictures each: {', '.join(kinds)}")
    features = extract(model, data, train_rows, spec, profiles, kinds, int(args.seed), batch_size=args.batch_size, workers=args.workers, cache=args.cache, tag=f"train_{len(train_rows)}_seed{args.seed}_n{args.non_ecg_per_ecg}", log=log, source=source)
    x, kind_of, item_of = flat(features, kinds)
    y = (kind_of == UPRIGHT_KIND).astype(int)

    # ---- settings chosen on a held-out part of the train ECGs, then the final fit
    patients = data.index["patient_uid"].to_numpy().astype(str)[train_rows]
    held_ecgs = patient_holdout(patients, args.holdout_share, args.seed)  # bool per sampled ECG
    held_rows = train_rows[held_ecgs]
    assert (splits[held_rows] == "train").all()
    # The second ECG of a two-ECG picture is the next sampled ECG. A candidate must not be fitted
    # on a picture that shows a held-out ECG, so those two-ECG pictures are left out here.
    shows_held_out = np.roll(held_ecgs, -1) & ~held_ecgs
    fit_part = ~held_ecgs[item_of] & ~(shows_held_out[item_of] & np.isin(kind_of, TWO_ECG_KINDS))
    # The held-out ECGs are scored on pictures drawn as the export draws them.
    held_kinds = picture_kinds(1)
    held_features = {
        p: extract(model, data, held_rows, spec, p, held_kinds, int(args.seed), batch_size=args.batch_size, workers=args.workers, cache=args.cache, tag=f"heldout_{len(held_rows)}_seed{args.seed}_{p}", log=log, source=source)
        for p in VAL_PROFILES
    }
    hx = np.concatenate([flat(held_features[p], held_kinds)[0] for p in VAL_PROFILES]).astype(np.float64)
    hkind = np.concatenate([flat(held_features[p], held_kinds)[1] for p in VAL_PROFILES])
    old_weight = ckpt[used_state][HEAD_WEIGHT][column].double().numpy()
    old_bias = float(ckpt[used_state][HEAD_BIAS][column])
    c_grid = [float(args.c)] if args.c is not None else list(C_GRID)
    weight_grid = [float(args.non_ecg_weight)] if args.non_ecg_weight is not None else list(NON_ECG_WEIGHT_GRID)
    best_c, best_weight, tried = choose_settings(x[fit_part], kind_of[fit_part], hx, hkind, c_grid, weight_grid, args.two_ecg_weight)
    log(
        f"settings chosen on {len(held_rows)} held-out train ECGs, each as {' and '.join(VAL_PROFILES)} ({len(hkind)} pictures); "
        f"candidates fitted on {int(fit_part.sum())} pictures of the other {len(train_rows) - len(held_rows)} train ECGs (no patient shared):"
    )
    for r in tried:
        chosen = "  <- chosen" if r["c"] == best_c and r["non_ecg_weight"] == best_weight else ""
        log(f"  non-ECG weight {r['non_ecg_weight']:g}, C {r['c']:g}: worst kind rejected {100 * r['score'][0]:.1f}%, mean {100 * r['score'][1]:.1f}%{chosen}")
    held_old = rates_at_cut(hx @ old_weight + old_bias, hkind)
    held_new = next(r for r in tried if r["c"] == best_c and r["non_ecg_weight"] == best_weight)
    log("held-out train ECGs, at the cut that lets 99% of their upright pages pass:")
    log(rates_line("old row", held_old))
    log(rates_line("new row", held_new))
    weight, bias = fit_logistic(x, y, best_c, picture_weights(kind_of, best_weight, args.two_ecg_weight))
    log(
        f"final fit on all {len(train_rows)} train ECGs ({int(y.sum())} upright pages, {int((1 - y).sum())} negatives) with C {best_c:g} and non-ECG weight {best_weight:g}"
        + ("; two-ECG pictures are left out of the fit" if args.two_ecg_weight == 0.0 else f"; a two-ECG picture counts {args.two_ecg_weight:g} times")
    )

    # ---- validation ECGs the fit never saw
    val_all = data.split_indices("val")
    val_rows = val_all[np.unique(np.linspace(0, len(val_all) - 1, min(int(args.n_val_ecgs), len(val_all))).astype(np.int64))]
    assert (splits[val_rows] == "val").all()
    val_kinds = picture_kinds(1)
    val_features = {p: extract(model, data, val_rows, spec, p, val_kinds, EVAL_SEED, batch_size=args.batch_size, workers=args.workers, cache=args.cache, tag=f"val_{len(val_rows)}_{p}", log=log, source=source) for p in VAL_PROFILES}
    vx = np.concatenate([flat(val_features[p], val_kinds)[0] for p in VAL_PROFILES]).astype(np.float64)
    vkind = np.concatenate([flat(val_features[p], val_kinds)[1] for p in VAL_PROFILES])
    val_old, val_new = rates_at_cut(vx @ old_weight + old_bias, vkind), rates_at_cut(vx @ weight + bias, vkind)
    log(f"VALIDATION, {len(val_rows)} ECGs the fit never saw, each as {' and '.join(VAL_PROFILES)}, at the cut that lets 99% of the upright validation pages pass:")
    log(rates_line("old row", val_old))
    log(rates_line("new row", val_new))
    by_profile = {}
    for p in VAL_PROFILES:
        px, pk, _ = flat(val_features[p], val_kinds)
        by_profile[p] = {"old": rates_at_cut(px.astype(np.float64) @ old_weight + old_bias, pk, val_old["cut"]), "new": rates_at_cut(px.astype(np.float64) @ weight + bias, pk, val_new["cut"])}
        log(f" {p} pictures only, same cuts:")
        log(rates_line("old row", by_profile[p]["old"]))
        log(rates_line("new row", by_profile[p]["new"]))

    # ---- write the checkpoint: only that row changes, in every state dict
    record = {
        "what": f"the {INPUT_CHECK_TASK} row of head.weight and head.bias was refitted on frozen features by scripts/refit_input_check.py; nothing else changed",
        "source_checkpoint": str(checkpoint),
        "source_sha256": source_sha256,
        "fitted_on_state": used_state,
        "row_written_to": [name for name in ("model_state", "ema_state") if ckpt[name] is not None],
        "note": "val_metrics of this checkpoint were measured in training, with the old row",
        "settings": {
            "n_ecgs": int(len(train_rows)), "seed": int(args.seed), "stores": stores, "train_ecgs_per_dataset": per_dataset,
            "pictures_per_ecg": list(kinds), "profiles": {"clean": profiles.count("clean"), train_profile: len(profiles) - profiles.count("clean")},
            "holdout_share": float(args.holdout_share), "c_grid": c_grid, "non_ecg_weight_grid": weight_grid, "c": best_c, "non_ecg_weight": best_weight,
            "two_ecg_weight": float(args.two_ecg_weight),
            "class_weight": "upright pages and negatives weigh the same in total", "pass_rate": PASS_RATE,
        },
        "counts": {"pictures": int(len(y)), "upright": int(y.sum()), "negatives": {k: int((kind_of == k).sum()) for k in sorted(set(kind_of.tolist()) - {UPRIGHT_KIND})}},
        "held_out_train": {
            "n_ecgs": int(len(held_rows)), "profiles": list(VAL_PROFILES), "old_row": held_old,
            "new_row": {k: v for k, v in held_new.items() if k not in ("c", "non_ecg_weight", "score")},
            "candidates": [{"c": r["c"], "non_ecg_weight": r["non_ecg_weight"], "worst_reject_rate": r["score"][0], "mean_reject_rate": r["score"][1]} for r in tried],
        },
        "validation": {"n_ecgs": int(len(val_rows)), "profiles": list(VAL_PROFILES), "old_row": val_old, "new_row": val_new, "by_profile": by_profile},
    }
    new_states = {name: (None if ckpt[name] is None else replace_head_row(ckpt[name], column, weight, bias)) for name in ("model_state", "ema_state")}
    for name, state in new_states.items():
        if state is not None:
            assert_only_row_changed(ckpt[name], state, column)
    save_checkpoint(
        out, kind=ckpt["kind"], model_state=new_states["model_state"], ema_state=new_states["ema_state"], config=ckpt["config"], task_keys=task_keys,
        trained_mask=ckpt["trained_mask"], epoch=ckpt["epoch"], val_metrics=ckpt["val_metrics"], extra={**ckpt["extra"], "input_check_refit": record},
    )

    # ---- check the written file: loads with weights_only, same everything except that row
    written = load_checkpoint(out)
    for name in ("model_state", "ema_state"):
        assert (written[name] is None) == (ckpt[name] is None), f"{name} appeared or vanished"
        if ckpt[name] is not None:
            assert_only_row_changed(ckpt[name], written[name], column)
            assert not torch.equal(ckpt[name][HEAD_WEIGHT][column], written[name][HEAD_WEIGHT][column]), "the row did not change"
    for key in ("kind", "config", "task_keys", "trained_mask", "epoch", "val_metrics"):
        assert written[key] == ckpt[key], f"{key} changed"
    # The record of this run replaces the record of an earlier run when the input was a refit already.
    without_record = [{k: v for k, v in extra.items() if k != "input_check_refit"} for extra in (written["extra"], ckpt["extra"])]
    assert without_record[0] == without_record[1], "extra lost or changed an entry"
    n_tensors = sum(len(ckpt[name]) for name in ("model_state", "ema_state") if ckpt[name] is not None)
    log(f"wrote {out}: {n_tensors} tensors compared with the input, all identical except row {column} of {HEAD_WEIGHT} and {HEAD_BIAS}")

    refit_model, _, _ = load_image_checkpoint(out, device="cpu")
    check_rows = val_rows[np.unique(np.linspace(0, len(val_rows) - 1, min(N_CHECK_ECGS, len(val_rows))).astype(np.int64))]
    pictures = InputCheckPictures(data, check_rows, spec, "eval_photo", val_kinds)
    old_logits = predict_pictures(model, pictures, batch_size=args.batch_size).reshape(-1, len(task_keys))
    new_logits = predict_pictures(refit_model, pictures, batch_size=args.batch_size).reshape(-1, len(task_keys))
    others = [t for t in range(len(task_keys)) if t != column]
    assert np.array_equal(old_logits[:, others], new_logits[:, others]), "the logits of another head changed"
    assert not np.array_equal(old_logits[:, column], new_logits[:, column]), "the input check logits did not change"
    log(
        f"logits of the other {len(others)} heads on {old_logits.shape[0]} pictures ({len(check_rows)} validation ECGs x {len(val_kinds)} kinds) are bit identical "
        f"to the input checkpoint; largest difference {float(np.abs(old_logits[:, others] - new_logits[:, others]).max()):.1f}"
    )
    return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="image checkpoint, for example runs/NAME/best.pt")
    ap.add_argument("--out", required=True, help="the checkpoint to write, for example runs/NAME/best_refit.pt")
    ap.add_argument("--n-ecgs", type=int, default=3000, help="train ECGs to draw pictures from, split evenly over the datasets")
    ap.add_argument("--non-ecg-per-ecg", type=int, default=2, help="generated non-ECG images per train ECG")
    ap.add_argument("--n-val-ecgs", type=int, default=300, help="validation ECGs for the printed rates")
    ap.add_argument(
        "--two-ecg-weight", type=float, default=0.0,
        help="how many times a two-ECG picture counts in the fit; 0 (the default) leaves them out; with 1 the head also rejects two-ECG pictures, but then also many single pages with margins or a tilt",
    )
    ap.add_argument("--holdout-share", type=float, default=0.2, help="share of the sampled train patients held out to choose the fit settings")
    ap.add_argument("--c", type=float, default=None, help=f"fix the inverse regularization strength instead of choosing it from {C_GRID}")
    ap.add_argument("--non-ecg-weight", type=float, default=None, help=f"fix how many times a non-ECG image counts in the fit instead of choosing it from {NON_ECG_WEIGHT_GRID}")
    ap.add_argument("--seed", type=int, default=0, help="seed of the ECG sample, the pictures and the held-out split")
    ap.add_argument("--stores", nargs="+", default=None, help="signal stores (default: the stores in the checkpoint config)")
    ap.add_argument("--workers", type=int, default=1, help="DataLoader workers that draw the pictures")
    ap.add_argument("--batch-size", type=int, default=64, help="pictures per forward pass")
    ap.add_argument("--torch-threads", type=int, default=None, help="PyTorch CPU threads (default: leave as is)")
    ap.add_argument("--cache", type=Path, default=None, help="folder that keeps the extracted features between runs (reused only for the same checkpoint file)")
    ap.add_argument("--json", type=Path, default=None, help="also write what is recorded in the checkpoint to this JSON file")
    args = ap.parse_args(argv)
    if args.n_ecgs < 10 or args.n_val_ecgs < 1:
        ap.error("--n-ecgs must be at least 10 and --n-val-ecgs at least 1")
    if args.two_ecg_weight < 0:
        ap.error("--two-ecg-weight must not be negative")
    if args.torch_threads:
        torch.set_num_threads(int(args.torch_threads))
    assert set(VAL_PROFILES) <= set(PROFILES)
    start = time.time()
    record = run(args)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2) + "\n")
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
