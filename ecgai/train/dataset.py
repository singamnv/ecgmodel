"""On-the-fly image dataset: waveform -> rendered ECG page -> preprocessed model input.

Nothing is cached on disk. Every item is drawn by ecgai.render.render_training_image and then
passed through the exact functions of the preprocess contract (ecgai.preprocess.to_gray,
letterbox, to_tensor), so a training tensor is built the same way as an inference tensor.

Image size
----------
Every image is rendered at least as large as the model input (min_long_side = the longer side of
the input), so the letterbox step only ever reduces an image. Without this, small images (mostly
non-ECG strips and page parts, at a large model input also real pages) would be enlarged, and
the softness of an enlarged image would be a cue that has nothing to do with the content.

Randomness
----------
Each item has its own generator, so the images do not depend on batch order, on the number of
DataLoader workers, or on what was rendered before.
  training (epoch given):  rng = default_rng([seed, epoch, key, k])
  evaluation (epoch None): rng = default_rng([seed, key])
key is a 63-bit hash of the ECG's ecg_uid (not its row position, so an ECG keeps its
evaluation image when other stores are added to a run). k counts how often the same ECG was
already drawn earlier in this epoch: the weighted sampler draws with replacement, and a rare
positive that is drawn five times in an epoch should give five different pages, not five copies.
A non-ECG image uses the same words plus NON_ECG_STREAM.

Render failures
---------------
If drawing an item raises an exception, the item is drawn again with another generator (the
same words plus RETRY_STREAM and the attempt number), up to RENDER_TRIES attempts in total.
This is still a pure function of the item, so a resumed run repeats it exactly. The number of
retries is returned with the item so that the trainer can count and log them; only when every
attempt fails is the error raised. Without this, one bad page in a few hundred thousand would
stop a long run, and --resume would hit the same page again.

Sampling
--------
A training epoch is a fixed number of weighted draws with replacement (draw_epoch_rows), not a
pass over the data. The weights (sampling_weights) give every dataset a configurable share of
the draws and, within a dataset, favor ECGs that carry rare positive labels.
"""
from __future__ import annotations

import hashlib
import multiprocessing
import warnings
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ecgai.preprocess import PreprocessSpec, letterbox, to_gray, to_tensor
from ecgai.render import PROFILES, configure_worker, render_non_ecg, render_training_image
from ecgai.tasks import INPUT_CHECK_TASK, get_task
from ecgai.train.common import CombinedData

# Seed of every evaluation image. A constant, not the training seed, so that validation and test
# images are the same for all runs and their metrics can be compared directly.
EVAL_SEED = 0


def ecg_keys(ecg_uids: Sequence[str]) -> np.ndarray:
    """Stable 63-bit integer per ecg_uid (int64 [n]); the same on every machine and run."""
    keys = [int.from_bytes(hashlib.blake2b(str(u).encode("utf-8"), digest_size=8).digest(), "little") >> 1 for u in ecg_uids]
    return np.asarray(keys, dtype=np.int64)


def occurrence_index(rows: np.ndarray) -> np.ndarray:
    """For every position j, how many earlier positions hold the same value: int64 [n].

    Example: rows [7, 3, 7, 7, 3] -> [0, 0, 1, 2, 1].
    """
    rows = np.asarray(rows)
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    starts = np.flatnonzero(np.r_[True, sorted_rows[1:] != sorted_rows[:-1]]) if len(rows) else np.zeros(0, dtype=np.int64)
    run_lengths = np.diff(np.r_[starts, len(rows)])
    within_run = np.arange(len(rows)) - np.repeat(starts, run_lengths)
    out = np.empty(len(rows), dtype=np.int64)
    out[order] = within_run
    return out


# Extra seed word of everything that concerns non-ECG images, so that turning them on changes
# neither the row draws nor the ECG pages.
NON_ECG_STREAM = 1
# Extra seed word of a repeated attempt after a render failure. It must differ from
# NON_ECG_STREAM: [*words, 1] is the non-ECG image of the same item.
RETRY_STREAM = 2
# Attempts per item (the first one plus up to three retries) before the error is raised.
RENDER_TRIES = 4


class ECGImageDataset(Dataset):
    """Rendered and preprocessed ECG images for the given row positions of a CombinedData.

    data:           the combined signal stores.
    rows:           int row positions into data, one per item (repeats allowed, any order).
    spec:           the preprocess contract (model input height, width, mean, std, pad value).
    profile:        render profile, one of ecgai.render.PROFILES ("train", "clean", "eval_photo", "eval_varied").
    seed:           base seed (use EVAL_SEED for evaluation).
    epoch:          epoch number for training randomness; None selects evaluation randomness
                    (the same image for an ECG every time, see the module docstring).
    teacher_logits: optional float32 [len(data), T] aligned to data rows
                    (ecgai.train.common.load_teacher_logits); NaN where the teacher has nothing.
    non_ecg:        optional bool [len(rows)] for the input check head (ecgai.tasks.INPUT_CHECK_TASK).
                    Where it is True the item is an image that is NOT a full 12-lead ECG page
                    (ecgai.render.render_non_ecg; the row's recording is only used for the strips
                    and few-lead pages among them): its input check label is 0 and every other
                    label and teacher logit is NaN. Where it is False the item is the ECG page as
                    usual, with input check label 1. None (default) leaves that label as stored
                    (NaN), so the head gets no supervision.

    Item: (image float32 [1, H, W],
           labels float32 [T] with NaN = not labeled,
           teacher logits float32 [T], all NaN when no teacher was given,
           row position int,
           retries int: how many render attempts failed before this image was drawn, normally 0).
    """

    def __init__(
        self,
        data: CombinedData,
        rows: np.ndarray,
        spec: PreprocessSpec,
        profile: str = "train",
        seed: int = 0,
        epoch: int | None = None,
        teacher_logits: np.ndarray | None = None,
        non_ecg: np.ndarray | None = None,
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"unknown render profile {profile!r}, expected one of {PROFILES}")
        if int(seed) < 0 or (epoch is not None and int(epoch) < 0):
            raise ValueError("seed and epoch must not be negative")
        self.data = data
        self.rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if len(self.rows) and (self.rows.min() < 0 or self.rows.max() >= len(data)):
            raise ValueError("rows hold positions outside the data")
        self.spec = spec
        self.profile = profile
        self.seed = int(seed)
        self.epoch = None if epoch is None else int(epoch)
        n_tasks = data.labels.shape[1]
        if teacher_logits is not None and teacher_logits.shape != (len(data), n_tasks):
            raise ValueError(f"teacher_logits have shape {teacher_logits.shape}, expected ({len(data)}, {n_tasks})")
        self.teacher_logits = teacher_logits
        self._no_teacher = np.full(n_tasks, np.nan, dtype=np.float32)
        if non_ecg is not None:
            non_ecg = np.asarray(non_ecg, dtype=bool).reshape(-1)
            if non_ecg.shape != self.rows.shape:
                raise ValueError(f"non_ecg has {non_ecg.shape[0]} entries, expected one per row ({len(self.rows)})")
        self.non_ecg = non_ecg
        self._check_col = list(data.task_keys).index(INPUT_CHECK_TASK) if non_ecg is not None else -1
        unique_rows, inverse = np.unique(self.rows, return_inverse=True)
        self._keys = ecg_keys(data.index["ecg_uid"].to_numpy()[unique_rows])[inverse] if len(self.rows) else np.zeros(0, dtype=np.int64)
        self._occurrence = occurrence_index(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def min_long_side(self) -> int:
        """Smallest long side every rendered image must have: the longer side of the model input."""
        return max(int(self.spec.height), int(self.spec.width))

    def _words(self, j: int) -> list[int]:
        """Seed words of item j (see the module docstring)."""
        if self.epoch is None:
            return [self.seed, int(self._keys[j])]
        return [self.seed, self.epoch, int(self._keys[j]), int(self._occurrence[j])]

    def item_rng(self, j: int, attempt: int = 0) -> np.random.Generator:
        """The generator that draws the ECG page of item j; attempt > 0 is a retry after a failure."""
        words = self._words(j)
        return np.random.default_rng(words if attempt == 0 else [*words, RETRY_STREAM, int(attempt)])

    def non_ecg_rng(self, j: int, attempt: int = 0) -> np.random.Generator:
        """The generator that draws the non-ECG image of item j."""
        words = [*self._words(j), NON_ECG_STREAM]
        return np.random.default_rng(words if attempt == 0 else [*words, RETRY_STREAM, int(attempt)])

    def render(self, j: int, attempt: int = 0) -> np.ndarray:
        """Item j as the rendered page before preprocessing: RGB uint8 [h, w, 3], size varies."""
        return render_training_image(self.data.signal_mv(int(self.rows[j])), self.item_rng(j, attempt), self.profile, min_long_side=self.min_long_side)

    def is_non_ecg(self, j: int) -> bool:
        """True when item j is drawn as a non-ECG image."""
        return self.non_ecg is not None and bool(self.non_ecg[j])

    def gray(self, j: int, attempt: int = 0) -> np.ndarray:
        """Item j before letterboxing: gray uint8 [h, w], size varies (an ECG page or a non-ECG image).

        A non-ECG image gets the real recording of its row, so strips and pages with few leads
        among the negatives show real signals.
        """
        if not self.is_non_ecg(j):
            return to_gray(self.render(j, attempt))
        return render_non_ecg(self.non_ecg_rng(j, attempt), self.profile, min_long_side=self.min_long_side, sig_mv=self.data.signal_mv(int(self.rows[j])))

    def model_input(self, j: int) -> tuple[np.ndarray, int]:
        """(letterboxed gray uint8 [H, W], number of failed attempts) for item j.

        Retries a failed render with another generator (module docstring, "Render failures").
        """
        spec = self.spec
        error: Exception | None = None
        for attempt in range(RENDER_TRIES):
            try:
                return letterbox(self.gray(j, attempt), spec.height, spec.width, spec.pad_value), attempt
            except Exception as caught:  # noqa: BLE001 - any failure of one image must not end a long run
                error = caught
                warnings.warn(
                    f"rendering item {j} (ECG {self.data.index['ecg_uid'].iloc[int(self.rows[j])]}, profile {self.profile}, "
                    f"{'non-ECG image' if self.is_non_ecg(j) else 'ECG page'}) failed on attempt {attempt + 1} of {RENDER_TRIES}: {caught!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        raise RuntimeError(
            f"rendering failed {RENDER_TRIES} times for ECG {self.data.index['ecg_uid'].iloc[int(self.rows[j])]} "
            f"(row {int(self.rows[j])}, profile {self.profile}, {'non-ECG image' if self.is_non_ecg(j) else 'ECG page'}); last error: {error!r}"
        ) from error

    def __getitem__(self, j: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        row = int(self.rows[j])
        spec = self.spec
        gray, retries = self.model_input(j)
        image = torch.from_numpy(to_tensor(gray, spec))
        labels = np.array(self.data.labels[row], dtype=np.float32)
        source = self._no_teacher if self.teacher_logits is None else self.teacher_logits[row]
        if self.non_ecg is not None:
            if self.non_ecg[j]:
                labels[:] = np.nan  # the diagnoses of the recording say nothing about this image
                labels[self._check_col] = 0.0
                source = self._no_teacher
            else:
                labels[self._check_col] = 1.0
        return image, torch.from_numpy(labels), torch.from_numpy(np.array(source, dtype=np.float32)), row, retries


def worker_init(worker_id: int) -> None:
    """DataLoader worker_init_fn: one thread per worker for OpenCV and PyTorch.

    The workers only render and resize; extra threads there would fight the training threads.
    """
    configure_worker(cv_threads=1)
    torch.set_num_threads(1)


# A worker that produces nothing for this long is treated as hung (the loader raises).
WORKER_TIMEOUT_S = 600


def worker_context() -> multiprocessing.context.BaseContext:
    """Start method for render workers: forkserver (spawn where it does not exist), never fork.

    A forked worker inherits OpenCV's thread pool bookkeeping without the threads. If the parent
    has already run a multi-threaded OpenCV call (it renders images itself whenever a loader
    with num_workers = 0 was used before), the first cv2.setNumThreads in the child waits for
    those threads forever. Workers started from the fork server begin with a clean state. The
    server imports this module once, so later workers start in a fraction of a second.
    """
    if "forkserver" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(["ecgai.train.dataset"])  # no effect once the server runs
        return context
    return multiprocessing.get_context("spawn")


def make_loader(dataset: Dataset, batch_size: int, num_workers: int = 0, drop_last: bool = False, pin_memory: bool = False) -> DataLoader:
    """DataLoader over an ECGImageDataset (or a Subset of one) in the given order, never shuffled.

    num_workers = 0 renders in the calling process; otherwise that many render processes are
    started (see worker_context) and stopped again when the iteration ends.
    """
    if int(num_workers) <= 0:
        return DataLoader(dataset, batch_size=int(batch_size), shuffle=False, drop_last=drop_last, pin_memory=pin_memory)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=drop_last,
        pin_memory=pin_memory,
        num_workers=int(num_workers),
        worker_init_fn=worker_init,
        multiprocessing_context=worker_context(),
        timeout=WORKER_TIMEOUT_S,
    )


# ---- sampling --------------------------------------------------------------------------------


def task_prevalence(labels: np.ndarray) -> np.ndarray:
    """Share of positives among the labeled entries of every task: float64 [T], NaN without labels."""
    labels = np.asarray(labels)
    n_pos = (labels == 1.0).sum(axis=0).astype(np.float64)
    n_labeled = (~np.isnan(labels)).sum(axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_labeled > 0, n_pos / n_labeled, np.nan)


def sampling_weights(
    labels: np.ndarray,
    datasets: Sequence[str],
    task_keys: Sequence[str],
    trainable_mask: Sequence[bool],
    dataset_weights: Mapping[str, float] | None = None,
    pos_boost: float = 0.5,
    pos_cap: float = 10.0,
) -> np.ndarray:
    """Probability of drawing each training ECG: float64 [n], sums to 1.

    labels:          float [n, T] of the TRAIN rows, 1.0 / 0.0 / NaN.
    datasets:        dataset key of every row, [n].
    task_keys:       T task keys; trainable_mask: bool [T] (ecgai.train.common trainable_mask).
    dataset_weights: {dataset key: relative share of the draws}; datasets not listed get 1.0.
    pos_boost, pos_cap: strength and ceiling of the oversampling of rare positives.

    Within a dataset an ECG is drawn in proportion to
        u = 1 + pos_boost * sum over trainable, non-aux tasks t of min(pos_cap, 1 / prevalence_t) * [label_t is positive]
    where prevalence_t is the share of positives among all labeled train rows of task t.
    An ECG whose only positive is a 2% finding gets u = 1 + pos_boost * min(pos_cap, 50); a
    positive of a common label (prevalence 50%) adds only pos_boost * 2.

    Across datasets, u is normalized so that dataset d receives the share
    dataset_weights[d] / sum of all dataset weights of the draws, whatever its size and however
    many positives it holds. So pos_boost = 0 is plain dataset-balanced sampling: datasets get
    their shares and every ECG within a dataset is equally likely.

    The model therefore sees more positives than the population has. That shifts its raw
    probabilities upward; ranking (AUROC) is unaffected, and the Platt calibration fitted on the
    naturally distributed validation split (ecgai.train.export) removes the shift.
    """
    labels = np.asarray(labels)
    datasets = np.asarray(datasets)
    trainable = np.asarray(trainable_mask, dtype=bool)
    if labels.ndim != 2 or labels.shape != (len(datasets), len(task_keys)) or trainable.shape != (len(task_keys),):
        raise ValueError("labels must be [n, T] with one dataset key per row and one mask entry per task")
    if len(datasets) == 0:
        raise ValueError("no training rows to sample from")
    if pos_boost < 0 or pos_cap <= 0:
        raise ValueError("pos_boost must be >= 0 and pos_cap > 0")
    present = sorted({str(d) for d in datasets})
    dataset_weights = dict(dataset_weights or {})
    unknown = sorted(set(dataset_weights) - set(present))
    if unknown:
        raise ValueError(f"dataset_weights names datasets that are not in the training data: {unknown} (present: {present})")
    if any(float(w) < 0 for w in dataset_weights.values()):
        raise ValueError("dataset_weights must not be negative")

    boost_tasks = np.array([m and get_task(k).group != "aux" for k, m in zip(task_keys, trainable)], dtype=bool)
    prevalence = task_prevalence(labels)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(boost_tasks & (prevalence > 0), np.minimum(pos_cap, 1.0 / prevalence), 0.0)
    u = 1.0 + pos_boost * ((labels == 1.0) * gain[None, :]).sum(axis=1)

    weights = np.zeros(len(datasets), dtype=np.float64)
    for d in present:
        member = datasets == d
        weights[member] = float(dataset_weights.get(d, 1.0)) * u[member] / u[member].sum()
    total = weights.sum()
    if total <= 0:
        raise ValueError("all dataset weights are zero")
    return weights / total


def draw_non_ecg(n: int, share: float, seed: int, epoch: int) -> np.ndarray:
    """Which of the n items of a training epoch become non-ECG images: bool [n].

    Every item is one with probability share. A pure function of (seed, epoch) that does not
    touch the row draws (draw_epoch_rows), so a resumed run repeats it exactly.
    """
    if not 0.0 <= float(share) < 1.0:
        raise ValueError("share must be at least 0 and below 1")
    return np.random.default_rng([int(seed), int(epoch), NON_ECG_STREAM]).random(int(n)) < float(share)


def draw_epoch_rows(rows: np.ndarray, weights: np.ndarray, n: int, seed: int, epoch: int) -> np.ndarray:
    """The n row positions of one training epoch: weighted draws with replacement, int64 [n].

    rows: candidate row positions [m]; weights: their probabilities [m] (sampling_weights).
    A pure function of (seed, epoch), so a resumed run draws the same epoch again.
    """
    rows = np.asarray(rows, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if rows.shape != weights.shape:
        raise ValueError("rows and weights differ in length")
    rng = np.random.default_rng([int(seed), int(epoch)])
    return rows[rng.choice(len(rows), size=int(n), replace=True, p=weights / weights.sum())]


def sampled_prevalence(labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Expected share of positives per task among labeled draws under the sampler: float64 [T].

    labels: float [n, T]; weights: draw probabilities [n]. NaN for tasks without labels.
    Used to start the head biases at the base rates the model will actually see.
    """
    labels = np.asarray(labels)
    w = np.asarray(weights, dtype=np.float64)[:, None]
    pos = ((labels == 1.0) * w).sum(axis=0)
    labeled = ((~np.isnan(labels)) * w).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(labeled > 0, pos / labeled, np.nan)


def limit_rows(rows: np.ndarray, limit: int | None, seed: int = EVAL_SEED, keep: np.ndarray | None = None) -> np.ndarray:
    """A reproducible subset of about `limit` rows, in ascending order (all rows when limit is None).

    Without keep: a plain random subset of exactly `limit` rows.
    keep: optional bool [len(rows)]. Rows marked True are always in the subset, and the subset is
    filled up to `limit` with a random sample of the other rows. More marked rows than `limit`
    raise ValueError (the caller decides what to do then). The trainer marks the validation ECGs
    that are positive for a clinical target, so a small validation subset does not lose the few
    positives that model selection depends on.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if keep is not None:
        keep = np.asarray(keep, dtype=bool).reshape(-1)
        if keep.shape != rows.shape:
            raise ValueError(f"keep has {keep.shape[0]} entries, expected one per row ({len(rows)})")
    if limit is None or int(limit) >= len(rows):
        return rows
    if int(limit) < 1:
        raise ValueError("limit must be at least 1")
    if keep is None or not keep.any():
        chosen = np.random.default_rng([int(seed), len(rows)]).choice(len(rows), size=int(limit), replace=False)
        return rows[np.sort(chosen)]
    always, others = np.flatnonzero(keep), np.flatnonzero(~keep)
    if len(always) > int(limit):
        raise ValueError(f"keep marks {len(always)} rows, more than limit {int(limit)}")
    n_fill = int(limit) - len(always)
    fill = np.random.default_rng([int(seed), len(rows), len(always)]).choice(len(others), size=n_fill, replace=False)
    return rows[np.sort(np.r_[always, others[fill]])]


def spread_rows(rows: np.ndarray, n: int) -> np.ndarray:
    """At most n of the given rows, evenly spread over their order (all rows when there are fewer).

    Rows are ordered by store. Taking the first n would take them all from the first store;
    an even spread takes them from every store in proportion to its size. Used for the recordings
    behind the non-ECG evaluation images (strips and pages with few leads).
    """
    rows = np.asarray(rows, dtype=np.int64)
    if int(n) < 1:
        raise ValueError("n must be at least 1")
    if len(rows) <= int(n):
        return rows
    return rows[np.unique(np.linspace(0, len(rows) - 1, int(n)).astype(np.int64))]


def target_positive(data: CombinedData, rows: np.ndarray) -> np.ndarray:
    """bool [len(rows)]: ECGs that are labeled positive for at least one task of group "target"."""
    columns = [t for t, key in enumerate(data.task_keys) if get_task(key).group == "target"]
    return (data.labels[np.asarray(rows, dtype=np.int64)][:, columns] == 1.0).any(axis=1)
