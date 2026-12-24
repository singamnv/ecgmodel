"""On-the-fly image dataset: waveform -> rendered ECG page -> preprocessed model input.

Nothing is cached on disk. Every item is drawn by ecgai.render.render_training_image and then
passed through the exact functions of the preprocess contract (ecgai.preprocess.to_gray,
letterbox, to_tensor), so a training tensor is built the same way as an inference tensor.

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

Sampling
--------
A training epoch is a fixed number of weighted draws with replacement (draw_epoch_rows), not a
pass over the data. The weights (sampling_weights) give every dataset a configurable share of
the draws and, within a dataset, favor ECGs that carry rare positive labels.
"""
from __future__ import annotations

import hashlib
import multiprocessing
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ecgai.preprocess import PreprocessSpec, letterbox, to_gray, to_tensor
from ecgai.render import PROFILES, configure_worker, render_training_image
from ecgai.tasks import get_task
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


class ECGImageDataset(Dataset):
    """Rendered and preprocessed ECG images for the given row positions of a CombinedData.

    data:           the combined signal stores.
    rows:           int row positions into data, one per item (repeats allowed, any order).
    spec:           the preprocess contract (model input height, width, mean, std, pad value).
    profile:        render profile, one of ecgai.render.PROFILES ("train", "clean", "eval_photo").
    seed:           base seed (use EVAL_SEED for evaluation).
    epoch:          epoch number for training randomness; None selects evaluation randomness
                    (the same image for an ECG every time, see the module docstring).
    teacher_logits: optional float32 [len(data), T] aligned to data rows
                    (ecgai.train.common.load_teacher_logits); NaN where the teacher has nothing.

    Item: (image float32 [1, H, W],
           labels float32 [T] with NaN = not labeled,
           teacher logits float32 [T], all NaN when no teacher was given,
           row position int).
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
        unique_rows, inverse = np.unique(self.rows, return_inverse=True)
        self._keys = ecg_keys(data.index["ecg_uid"].to_numpy()[unique_rows])[inverse] if len(self.rows) else np.zeros(0, dtype=np.int64)
        self._occurrence = occurrence_index(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def item_rng(self, j: int) -> np.random.Generator:
        """The generator that draws item j (see the module docstring)."""
        if self.epoch is None:
            return np.random.default_rng([self.seed, int(self._keys[j])])
        return np.random.default_rng([self.seed, self.epoch, int(self._keys[j]), int(self._occurrence[j])])

    def render(self, j: int) -> np.ndarray:
        """Item j as the rendered page before preprocessing: RGB uint8 [h, w, 3], size varies."""
        return render_training_image(self.data.signal_mv(int(self.rows[j])), self.item_rng(j), self.profile)

    def __getitem__(self, j: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        row = int(self.rows[j])
        spec = self.spec
        gray = letterbox(to_gray(self.render(j)), spec.height, spec.width, spec.pad_value)
        image = torch.from_numpy(to_tensor(gray, spec))
        labels = torch.from_numpy(np.array(self.data.labels[row], dtype=np.float32))
        source = self._no_teacher if self.teacher_logits is None else self.teacher_logits[row]
        return image, labels, torch.from_numpy(np.array(source, dtype=np.float32)), row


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


def limit_rows(rows: np.ndarray, limit: int | None, seed: int = EVAL_SEED) -> np.ndarray:
    """A reproducible random subset of at most `limit` rows, in ascending order (all rows when limit is None)."""
    rows = np.asarray(rows, dtype=np.int64)
    if limit is None or int(limit) >= len(rows):
        return rows
    if int(limit) < 1:
        raise ValueError("limit must be at least 1")
    keep = np.random.default_rng([int(seed), len(rows)]).choice(len(rows), size=int(limit), replace=False)
    return rows[np.sort(keep)]
