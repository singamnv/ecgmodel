"""Tests for the image model, the on-the-fly image dataset, the image trainer, evaluation, and export."""
import hashlib
import importlib.util
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import timm
import torch

from ecgai.core import FS, N_SAMPLES, label_col
from ecgai.data.store import create_signal_array, write_manifest
from ecgai.meta import INPUT_NAME, OUTPUT_NAME, ModelMeta, check_input_check, check_thresholds
from ecgai.models.image_model import ECGImageModel, count_parameters
from ecgai.preprocess import PreprocessSpec, preprocess
from ecgai.render import render_non_ecg, render_training_image
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS, task_index
from ecgai.train import dataset as dataset_module
from ecgai.train import evaluate, export, train_image
from ecgai.train.common import json_safe, load_checkpoint, load_config, load_data, save_teacher_logits
from ecgai.train.dataset import (
    EVAL_SEED,
    NON_ECG_STREAM,
    RENDER_TRIES,
    RETRY_STREAM,
    ECGImageDataset,
    draw_epoch_rows,
    draw_non_ecg,
    ecg_keys,
    limit_rows,
    make_loader,
    occurrence_index,
    sampled_prevalence,
    sampling_weights,
    spread_rows,
    target_positive,
    task_prevalence,
)

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")
SMALL = PreprocessSpec(height=96, width=128)
# A very small timm network keeps the end-to-end test fast; the real backbones are covered by
# the forward-shape tests.
TINY_BACKBONE = "test_resnet"


# ---- model -----------------------------------------------------------------------------------


@pytest.mark.parametrize("backbone", ["convnext_atto", "resnet18"])
def test_model_forward_shapes(backbone):
    model = ECGImageModel(backbone, n_tasks=len(TASK_KEYS), drop_rate=0.2, drop_path_rate=0.1).eval()
    x = torch.randn(2, 1, 64, 96)
    with torch.inference_mode():
        logits, features = model(x), model.features(x)
    assert logits.shape == (2, len(TASK_KEYS)) and logits.dtype == torch.float32
    assert features.shape == (2, model.feature_dim) and torch.isfinite(logits).all()
    assert model.n_tasks == len(TASK_KEYS) and count_parameters(model) > 1e6
    # Another input size works without rebuilding the model (global pooling).
    with torch.inference_mode():
        assert model(torch.randn(1, 1, 96, 160)).shape == (1, len(TASK_KEYS))


def test_model_is_differentiable_and_dropout_only_acts_in_training():
    torch.manual_seed(0)
    model = ECGImageModel(TINY_BACKBONE, n_tasks=3, drop_rate=0.5)
    x = torch.randn(4, 1, 64, 96)
    model.train()
    assert not torch.equal(model(x), model(x))  # dropout draws a new mask
    model(x).sum().backward()
    assert all(p.grad is not None for p in model.head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters())
    model.eval()
    with torch.inference_mode():
        assert torch.equal(model(x), model(x))


def test_model_head_bias_init():
    model = ECGImageModel(TINY_BACKBONE, n_tasks=4)
    model.init_head_bias(torch.tensor([0.5, 0.1, NAN, 0.0]))
    bias = model.head.bias.detach()
    assert bias[0].item() == pytest.approx(0.0, abs=1e-6)
    assert bias[1].item() == pytest.approx(math.log(0.1 / 0.9), rel=1e-5)
    assert bias[2].item() == 0.0  # unknown prevalence keeps a zero bias
    assert bias[3].item() == pytest.approx(math.log(1e-4 / (1 - 1e-4)), rel=1e-4)  # clamped, finite
    with pytest.raises(ValueError, match="entries"):
        model.init_head_bias(torch.tensor([0.5]))


def test_model_loads_local_pretrained_file_and_adapts_to_one_channel(tmp_path):
    torch.manual_seed(1)
    source = timm.create_model("resnet18", pretrained=False, in_chans=3, num_classes=1000)
    path = tmp_path / "resnet18_fake.safe.pth"
    torch.save(source.state_dict(), path)
    model = ECGImageModel("resnet18", n_tasks=5, pretrained_file=str(path))
    # timm sums the first convolution over RGB, which is exact for a gray image repeated 3 times.
    torch.testing.assert_close(model.backbone.conv1.weight, source.conv1.weight.sum(dim=1, keepdim=True))
    torch.testing.assert_close(model.backbone.layer3[0].conv1.weight, source.layer3[0].conv1.weight)
    gray = torch.randn(2, 1, 64, 96)
    with torch.inference_mode():
        expected = source.eval().forward_head(source.forward_features(gray.expand(-1, 3, -1, -1)), pre_logits=True)
        torch.testing.assert_close(model.eval().features(gray), expected, rtol=1e-4, atol=1e-5)
    with pytest.raises(FileNotFoundError, match="fetch_pretrained"):
        ECGImageModel("resnet18", n_tasks=5, pretrained_file=str(tmp_path / "missing.pth"))


# ---- synthetic stores ------------------------------------------------------------------------


def _write_visual_store(root, name, n, tasks, rng):
    """ECGs whose label is visible on a page: positives are a 1.2 mV 6 Hz wave, negatives are nearly flat."""
    y = (np.arange(n) % 2).astype(float)
    t = np.arange(N_SAMPLES) / FS
    wave = 1200.0 * np.sin(2 * np.pi * 6.0 * t)[None, None, :] * y[:, None, None]
    arr = create_signal_array(root, n)
    arr[:] = (wave + rng.normal(0, 20, size=(n, 12, N_SAMPLES))).astype(np.int16)
    arr.flush()
    del arr
    n_train, n_val = n * 6 // 10, n * 2 // 10
    manifest = pd.DataFrame(
        {
            "ecg_uid": [f"{name}:{i}" for i in range(n)],
            "dataset": name,
            "patient_uid": [f"{name}:p{i}" for i in range(n)],
            "split": ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val),
            "sig_index": np.arange(n),
            "age": 50.0,
            "sex": "F",
        }
    )
    for task in tasks:
        manifest[label_col(task)] = y
    write_manifest(root, manifest)


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """Two small stores: "sa" labels lvh and afib_flutter, "sb" labels lvh only."""
    root = tmp_path_factory.mktemp("stores")
    rng = np.random.default_rng(0)
    _write_visual_store(root / "a", "sa", 100, ["lvh", "afib_flutter"], rng)
    _write_visual_store(root / "b", "sb", 60, ["lvh"], rng)
    return root / "a", root / "b"


@pytest.fixture()
def restore_torch_threads():
    """The trainer sets the global torch thread count; put it back for the tests that follow."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


# ---- dataset ---------------------------------------------------------------------------------


def test_dataset_item_contract(stores):
    data = load_data(stores)
    teacher = np.full((len(data), len(TASK_KEYS)), NAN, dtype=np.float32)
    teacher[5, task_index("lvh")] = 1.5
    ds = ECGImageDataset(data, np.array([5, 130]), SMALL, profile="clean", teacher_logits=teacher)
    image, labels, t, row, retries = ds[0]
    assert image.shape == (1, 96, 128) and image.dtype == torch.float32 and row == 5 and retries == 0
    assert labels.shape == (len(TASK_KEYS),) and labels.dtype == torch.float32
    assert labels[task_index("lvh")].item() == 1.0 and labels[task_index("afib_flutter")].item() == 1.0
    assert torch.isnan(labels[task_index("omi")])
    assert t[task_index("lvh")].item() == 1.5 and torch.isnan(t).sum().item() == len(TASK_KEYS) - 1
    # Store b has no afib_flutter column: NaN, not zero.
    labels_b = ds[1][1]
    assert labels_b[task_index("lvh")].item() == 0.0 and torch.isnan(labels_b[task_index("afib_flutter")])
    # The tensor is exactly the preprocess contract applied to the rendered page.
    np.testing.assert_array_equal(image.numpy(), preprocess(ds.render(0), SMALL)[0])
    # Without a teacher, every teacher entry is NaN.
    assert torch.isnan(ECGImageDataset(data, np.array([5]), SMALL, profile="clean")[0][2]).all()
    with pytest.raises(ValueError, match="profile"):
        ECGImageDataset(data, np.array([5]), SMALL, profile="nope")
    with pytest.raises(ValueError, match="outside"):
        ECGImageDataset(data, np.array([len(data)]), SMALL)


def test_dataset_non_ecg_items_supervise_only_the_input_check(stores):
    data = load_data(stores)
    check = task_index(INPUT_CHECK_TASK)
    rows = np.array([5, 5, 130])
    teacher = np.zeros((len(data), len(TASK_KEYS)), dtype=np.float32)
    plain = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=1, teacher_logits=teacher)
    mixed = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=1, teacher_logits=teacher, non_ecg=np.array([False, True, True]))
    # Without flags the head has no label; with flags a page is a positive and keeps its image and labels.
    assert torch.isnan(plain[0][1][check])
    page_image, page_labels, page_teacher, _, _ = mixed[0]
    assert torch.equal(page_image, plain[0][0]) and page_labels[check].item() == 1.0
    assert page_labels[task_index("lvh")].item() == 1.0 and torch.isfinite(page_teacher).all()
    # A non-ECG item: another image, input check label 0, nothing else supervised, no teacher.
    image, labels, t, row, retries = mixed[1]
    assert mixed.is_non_ecg(1) and not mixed.is_non_ecg(0) and row == 5 and retries == 0
    assert image.shape == (1, 96, 128) and image.dtype == torch.float32 and not torch.equal(image, plain[1][0])
    assert labels[check].item() == 0.0 and torch.isnan(labels).sum().item() == len(TASK_KEYS) - 1 and torch.isnan(t).all()
    # Deterministic, different between repeats of an ECG, epochs and seeds; fixed in evaluation.
    again = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=1, non_ecg=np.ones(3, dtype=bool))
    assert torch.equal(again[1][0], image) and not torch.equal(again[0][0], image)
    assert not torch.equal(ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=2, non_ecg=np.ones(3, dtype=bool))[1][0], image)
    fixed_a = ECGImageDataset(data, np.array([130, 5]), SMALL, profile="clean", non_ecg=np.ones(2, dtype=bool))
    fixed_b = ECGImageDataset(data, np.array([5]), SMALL, profile="clean", non_ecg=np.ones(1, dtype=bool))
    assert torch.equal(fixed_a[1][0], fixed_b[0][0])
    with pytest.raises(ValueError, match="one per row"):
        ECGImageDataset(data, rows, SMALL, non_ecg=np.array([True]))

    flags = draw_non_ecg(4000, 0.25, seed=1, epoch=2)
    assert flags.dtype == bool and abs(flags.mean() - 0.25) < 0.03
    assert np.array_equal(flags, draw_non_ecg(4000, 0.25, seed=1, epoch=2)) and not np.array_equal(flags, draw_non_ecg(4000, 0.25, seed=1, epoch=3))
    assert not draw_non_ecg(100, 0.0, seed=1, epoch=2).any()
    with pytest.raises(ValueError, match="share"):
        draw_non_ecg(10, 1.0, seed=0, epoch=0)


def test_dataset_evaluation_images_are_fixed(stores):
    data = load_data(stores)
    rows = np.array([3, 40, 120])
    a = ECGImageDataset(data, rows, SMALL, profile="eval_photo", seed=EVAL_SEED)
    b = ECGImageDataset(data, rows[::-1].copy(), SMALL, profile="eval_photo", seed=EVAL_SEED)
    for j in range(3):
        assert torch.equal(a[j][0], a[j][0])  # the same item twice
        assert torch.equal(a[j][0], b[2 - j][0])  # independent of position in the dataset
    # The image follows the ECG, not its row position: reversing the store order moves every row.
    swapped = load_data(stores[::-1])
    uid = data.index["ecg_uid"].iloc[120]
    row_swapped = int(np.flatnonzero(swapped.index["ecg_uid"].to_numpy() == uid)[0])
    assert row_swapped != 120
    c = ECGImageDataset(swapped, np.array([row_swapped]), SMALL, profile="eval_photo", seed=EVAL_SEED)
    assert torch.equal(a[2][0], c[0][0])
    # Another seed gives another photo; the clean profile ignores the seed altogether.
    other = ECGImageDataset(data, rows, SMALL, profile="eval_photo", seed=EVAL_SEED + 1)
    assert not torch.equal(a[0][0], other[0][0])
    clean0 = ECGImageDataset(data, rows, SMALL, profile="clean", seed=0)
    clean1 = ECGImageDataset(data, rows, SMALL, profile="clean", seed=7)
    assert torch.equal(clean0[1][0], clean1[1][0])


def test_dataset_training_randomness_depends_on_seed_epoch_ecg_and_repeat(stores):
    data = load_data(stores)
    rows = np.array([10, 11, 10, 10])
    e1 = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=1)
    again = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=1)
    for j in range(4):
        assert torch.equal(e1[j][0], again[j][0])  # reproducible for (seed, epoch)
    # A repeated draw of the same ECG within an epoch is a new page, not a copy.
    assert not torch.equal(e1[0][0], e1[2][0]) and not torch.equal(e1[2][0], e1[3][0])
    # Another epoch or another seed changes the page.
    e2 = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=2)
    s4 = ECGImageDataset(data, rows, SMALL, profile="train", seed=4, epoch=1)
    assert not torch.equal(e1[1][0], e2[1][0]) and not torch.equal(e1[1][0], s4[1][0])
    # The page of an ECG does not depend on where it sits in the epoch's list.
    moved = ECGImageDataset(data, np.array([11, 10]), SMALL, profile="train", seed=3, epoch=1)
    assert torch.equal(e1[1][0], moved[0][0]) and torch.equal(e1[0][0], moved[1][0])
    # Evaluation randomness (epoch None) is a different stream from any training epoch.
    ev = ECGImageDataset(data, rows, SMALL, profile="train", seed=3)
    assert torch.equal(ev[0][0], ev[2][0]) and not torch.equal(ev[0][0], e1[0][0])
    # The generator is the documented one.
    key = int(ecg_keys([data.index["ecg_uid"].iloc[10]])[0])
    expected = render_training_image(data.signal_mv(10), np.random.default_rng([3, 1, key, 2]), "train", min_long_side=128)
    np.testing.assert_array_equal(e1.render(3), expected)


def test_dataset_renders_at_least_as_large_as_the_model_input(stores):
    data = load_data(stores)
    big = PreprocessSpec(height=320, width=448)
    key = int(ecg_keys([data.index["ecg_uid"].iloc[10]])[0])
    for profile in ("clean", "train", "eval_photo", "eval_varied"):
        pages = ECGImageDataset(data, np.full(6, 10), big, profile=profile, seed=3, epoch=1)
        other = ECGImageDataset(data, np.full(6, 10), big, profile=profile, seed=3, epoch=1, non_ecg=np.ones(6, dtype=bool))
        assert pages.min_long_side == 448
        for j in range(6):
            # The letterbox step never has to enlarge an image, whatever it shows.
            assert max(pages.gray(j).shape) >= 448, (profile, j, pages.gray(j).shape)
            assert max(other.gray(j).shape) >= 448, (profile, j, other.gray(j).shape)
    # A non-ECG image is drawn with the documented generator, the same size rule and the row's recording.
    one = ECGImageDataset(data, np.array([10]), big, profile="train", seed=3, epoch=1, non_ecg=np.ones(1, dtype=bool))
    expected = render_non_ecg(np.random.default_rng([3, 1, key, 0, NON_ECG_STREAM]), "train", min_long_side=448, sig_mv=data.signal_mv(10))
    np.testing.assert_array_equal(one.gray(0), expected)


def test_dataset_repeats_a_failed_render_with_another_draw(stores, monkeypatch):
    data = load_data(stores)
    rows = np.array([10, 11])
    ds = ECGImageDataset(data, rows, SMALL, profile="train", seed=3, epoch=1)
    reference = [ds[0], ds[1]]
    assert RETRY_STREAM != NON_ECG_STREAM and RENDER_TRIES >= 2
    real, calls = dataset_module.render_training_image, {"n": 0}

    def fail_first(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("bad page")
        return real(*args, **kwargs)

    monkeypatch.setattr(dataset_module, "render_training_image", fail_first)
    with pytest.warns(RuntimeWarning, match=r"sa:10.*failed on attempt 1 of"):
        image, labels, _, row, retries = ds[0]
    # The item survives: same labels, one retry reported, and the page of the documented retry generator.
    assert retries == 1 and row == 10 and not torch.equal(image, reference[0][0])
    assert torch.equal(torch.nan_to_num(labels), torch.nan_to_num(reference[0][1]))
    key = int(ecg_keys([data.index["ecg_uid"].iloc[10]])[0])
    expected = real(data.signal_mv(10), np.random.default_rng([3, 1, key, 0, RETRY_STREAM, 1]), "train", min_long_side=128)
    np.testing.assert_array_equal(image.numpy(), preprocess(expected, SMALL)[0])
    # Other items are untouched, and the default collate carries the retry counts to the trainer.
    assert ds[1][4] == 0 and torch.equal(ds[1][0], reference[1][0])
    calls["n"] = 0
    with pytest.warns(RuntimeWarning):
        batch = next(iter(make_loader(ds, batch_size=2)))
    assert batch[4].tolist() == [1, 0]

    def always_fail(*args, **kwargs):
        raise ValueError("bad page")

    monkeypatch.setattr(dataset_module, "render_training_image", always_fail)
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match=rf"rendering failed {RENDER_TRIES} times for ECG sa:10"):
        ds[0]


def test_loader_with_render_workers_matches_the_single_process_loader(stores):
    data = load_data(stores)
    ds = ECGImageDataset(data, np.arange(20, 28), SMALL, profile="train", seed=0, epoch=1)
    # The parent has rendered images by now (multi-threaded OpenCV calls). Workers forked from it
    # would hang in cv2.setNumThreads; make_loader starts them from a clean fork server instead.
    ds[0]
    single = next(iter(make_loader(ds, batch_size=8)))
    loader = make_loader(ds, batch_size=8, num_workers=2)
    assert loader.multiprocessing_context.get_start_method() != "fork" and loader.timeout > 0
    workers = next(iter(loader))
    assert single[0].shape == (8, 1, 96, 128) and single[1].shape == (8, len(TASK_KEYS)) and single[3].tolist() == list(range(20, 28))
    for s, w in zip(single, workers):
        assert torch.equal(torch.nan_to_num(s.float(), nan=-9.0), torch.nan_to_num(w.float(), nan=-9.0))


def test_ecg_keys_occurrence_index_and_limit_rows():
    keys = ecg_keys(["ptbxl:1", "ptbxl:2", "ptbxl:1"])
    assert keys.dtype == np.int64 and keys[0] == keys[2] != keys[1] and (keys >= 0).all()
    assert keys[0] == 1365245242624190009  # stable across runs and machines (blake2b, not hash())
    assert occurrence_index(np.array([7, 3, 7, 7, 3])).tolist() == [0, 0, 1, 2, 1]
    assert occurrence_index(np.array([], dtype=np.int64)).tolist() == []
    rows = np.arange(100, 200)
    assert limit_rows(rows, None) is not None and limit_rows(rows, 500).tolist() == rows.tolist()
    subset = limit_rows(rows, 10)
    assert len(subset) == 10 and np.all(np.diff(subset) > 0) and set(subset) <= set(rows)
    assert subset.tolist() == limit_rows(rows, 10).tolist()
    # keep: marked rows are always in the subset, the rest is a random fill up to the limit.
    keep = np.zeros(100, dtype=bool)
    keep[[3, 50, 99]] = True
    kept = limit_rows(rows, 10, keep=keep)
    assert len(kept) == 10 and np.all(np.diff(kept) > 0) and {103, 150, 199} <= set(kept) and kept.tolist() == limit_rows(rows, 10, keep=keep).tolist()
    assert limit_rows(rows, 10, keep=np.zeros(100, dtype=bool)).tolist() == subset.tolist()  # nothing marked: the plain sample
    assert limit_rows(rows, 500, keep=keep).tolist() == rows.tolist()
    with pytest.raises(ValueError, match="more than limit"):
        limit_rows(rows, 2, keep=keep)
    with pytest.raises(ValueError, match="one per row"):
        limit_rows(rows, 10, keep=keep[:5])
    # spread_rows: an even spread over the order instead of the first n rows.
    assert spread_rows(rows, 500).tolist() == rows.tolist()
    spread = spread_rows(rows, 5)
    assert spread.tolist() == [100, 124, 149, 174, 199]
    assert len(spread_rows(np.arange(1000), 256)) == 256


# ---- sampler ---------------------------------------------------------------------------------


def _toy():
    """6 ECGs in two datasets; tasks: lbbb (boosted), aux_male (aux), lvh (not trainable)."""
    keys = ("lbbb", "aux_male", "lvh")
    labels = np.array(
        [
            [1.0, 1.0, 1.0],  # A
            [0.0, 1.0, 1.0],  # A
            [0.0, 0.0, NAN],  # A
            [0.0, 1.0, NAN],  # A
            [NAN, 0.0, 1.0],  # B: lbbb not labeled
            [NAN, 1.0, 0.0],  # B
        ]
    )
    datasets = np.array(["A", "A", "A", "A", "B", "B"])
    trainable = np.array([True, True, False])
    return labels, datasets, keys, trainable


def test_sampling_weights_toy_matrix():
    labels, datasets, keys, trainable = _toy()
    assert task_prevalence(labels) == pytest.approx([0.25, 4 / 6, 0.75])
    # lbbb prevalence is 1/4 among its labeled rows, so its positive gets 1 + boost * min(cap, 4).
    w = sampling_weights(labels, datasets, keys, trainable, pos_boost=1.0, pos_cap=10.0)
    assert w.sum() == pytest.approx(1.0)
    # Within A: u = [5, 1, 1, 1]; each dataset receives half of the draws.
    assert w[:4] == pytest.approx(np.array([5, 1, 1, 1]) / 8 * 0.5)
    # Positives of an aux task or of an untrainable task are not boosted: B is uniform.
    assert w[4:] == pytest.approx([0.25, 0.25])

    capped = sampling_weights(labels, datasets, keys, trainable, pos_boost=1.0, pos_cap=2.0)
    assert capped[:4] == pytest.approx(np.array([3, 1, 1, 1]) / 6 * 0.5)
    half = sampling_weights(labels, datasets, keys, trainable, pos_boost=0.5, pos_cap=10.0)
    assert half[:4] == pytest.approx(np.array([3, 1, 1, 1]) / 6 * 0.5)


def test_sampling_weights_boost_zero_is_dataset_balanced():
    labels, datasets, keys, trainable = _toy()
    w = sampling_weights(labels, datasets, keys, trainable, pos_boost=0.0)
    assert w == pytest.approx([0.125] * 4 + [0.25] * 2)
    # Configured shares: A gets 3 of every 4 draws, whatever its size or its positives.
    w = sampling_weights(labels, datasets, keys, trainable, dataset_weights={"A": 3.0, "B": 1.0}, pos_boost=1.0)
    assert w[:4].sum() == pytest.approx(0.75) and w[4:].sum() == pytest.approx(0.25)
    w = sampling_weights(labels, datasets, keys, trainable, dataset_weights={"B": 0.0})
    assert w[4:].sum() == 0.0 and w[:4].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="not in the training data"):
        sampling_weights(labels, datasets, keys, trainable, dataset_weights={"ptbxl": 1.0})
    with pytest.raises(ValueError, match="pos_boost"):
        sampling_weights(labels, datasets, keys, trainable, pos_boost=-1.0)


def test_draw_epoch_rows_and_sampled_prevalence():
    labels, datasets, keys, trainable = _toy()
    w = sampling_weights(labels, datasets, keys, trainable, pos_boost=1.0)
    rows = np.array([10, 11, 12, 13, 20, 21])
    drawn = draw_epoch_rows(rows, w, 20000, seed=0, epoch=1)
    assert drawn.shape == (20000,) and set(drawn) <= set(rows)
    assert drawn.tolist() == draw_epoch_rows(rows, w, 20000, seed=0, epoch=1).tolist()
    assert drawn.tolist() != draw_epoch_rows(rows, w, 20000, seed=0, epoch=2).tolist()
    assert drawn.tolist() != draw_epoch_rows(rows, w, 20000, seed=1, epoch=1).tolist()
    freq = np.array([(drawn == r).mean() for r in rows])
    assert freq == pytest.approx(w, abs=0.012)  # about 3.5 standard errors at n = 20000
    # Under the sampler the model sees lbbb positives 5/8 of the time instead of 1/4.
    seen = sampled_prevalence(labels, w)
    assert seen[0] == pytest.approx(5 / 8) and seen[2] == pytest.approx((5 / 16 + 1 / 16 + 1 / 4) / (5 / 16 + 1 / 16 + 1 / 2))
    assert np.isnan(sampled_prevalence(np.full((6, 1), NAN), w)[0])


# ---- configs ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["image_baseline_cpu.yaml", "image_gpu.yaml"])
def test_shipped_image_configs_are_valid(name):
    cfg = train_image.resolve_config(load_config(ROOT / "configs" / name))
    assert cfg["out_dir"] == f"runs/{cfg['name']}" and cfg["backbone"] in timm.list_models()
    assert cfg["height"] % 32 == 0 and cfg["width"] % 32 == 0
    steps_per_epoch, total, warmup = train_image.plan_steps(cfg, n_train=52236)
    assert steps_per_epoch == cfg["samples_per_epoch"] // cfg["batch_size"] and total == steps_per_epoch * cfg["epochs"]
    assert train_image.MIN_SAFE_WARMUP <= warmup < total / 10
    # Decisions that a real run depends on: all three stores (OMI labels are only in chongqing,
    # AF risk labels only in mimic_iv_ecg), a complete teacher, and a learning rate that the
    # learning check (scripts/overfit_check.py) passes without warmup.
    assert cfg["stores"] == ["data/processed/ptbxl", "data/processed/chongqing", "data/processed/mimic_iv_ecg"]
    assert cfg["teacher_logits"] == "runs/signal_teacher/teacher_logits.npz" and cfg["teacher_min_coverage"] == 0.99
    assert cfg["kd_labeled_weight"] == 0.5 and cfg["kd_home_only"] == ["omi"] and cfg["kd_weight"] == 1.0
    assert cfg["lr"] <= 2e-4 and cfg["val_profile"] == "clean" and cfg["val_keep_positives"] is True and cfg["non_ecg_share"] == 0.05
    if name == "image_baseline_cpu.yaml":
        assert cfg["limit_val"] == 2000 and cfg["bf16"] is False and cfg["channels_last"] is False
        assert 180_000 <= total * cfg["batch_size"] <= 200_000  # about 5 hours on the 4-core machine


def test_trainer_defaults_cover_all_three_stores():
    cfg = train_image.resolve_config({})
    assert cfg["stores"] == ["data/processed/ptbxl", "data/processed/chongqing", "data/processed/mimic_iv_ecg"]
    assert cfg["bf16"] is False and cfg["channels_last"] is False and cfg["val_keep_positives"] is True and cfg["kd_home_only"] == []


def test_config_checks_and_step_plan():
    with pytest.raises(ValueError, match="unknown config keys"):
        train_image.resolve_config({"lerning_rate": 1e-3})
    with pytest.raises(ValueError, match="val_profile"):
        train_image.resolve_config({"val_profile": "photo"})
    with pytest.raises(ValueError, match="kd_labeled_weight"):
        train_image.resolve_config({"kd_labeled_weight": -0.5})
    with pytest.raises(ValueError, match="teacher_min_coverage"):
        train_image.resolve_config({"teacher_min_coverage": 1.5})
    with pytest.raises(ValueError, match="bf16 must be true or false"):
        train_image.resolve_config({"bf16": "yes"})
    with pytest.raises(ValueError, match="kd_home_only names tasks"):
        train_image.resolve_config({"kd_home_only": ["omi", "not_a_task"]})
    assert train_image.resolve_config({"kd_home_only": "omi"})["kd_home_only"] == ["omi"]
    assert train_image.resolve_config({"kd_home_only": None})["kd_home_only"] == []
    cfg = train_image.resolve_config({"samples_per_epoch": 100, "batch_size": 8, "epochs": 3, "warmup_steps": 300})
    assert train_image.plan_steps(cfg, n_train=999) == (12, 36, 18)  # warmup capped at half the run
    cfg = train_image.resolve_config({"samples_per_epoch": None, "batch_size": 10, "epochs": 2, "max_steps": 7, "warmup_steps": 2})
    assert train_image.plan_steps(cfg, n_train=55) == (5, 7, 2)  # max_steps shortens the whole schedule


# ---- end to end: train, interrupt, resume, evaluate, export -----------------------------------


def _strict_json(path):
    def refuse(constant):
        raise AssertionError(f"{path} contains the non-JSON constant {constant}")

    return json.loads(Path(path).read_text(), parse_constant=refuse)


def test_train_resume_evaluate_export_end_to_end(stores, tmp_path, monkeypatch, restore_torch_threads):
    data = load_data(stores)
    lvh, afib = task_index("lvh"), task_index("afib_flutter")
    # A teacher that knows lvh everywhere and nothing else (its other columns are NaN).
    teacher = np.full((len(data), len(TASK_KEYS)), NAN, dtype=np.float32)
    teacher[:, lvh] = np.where(data.labels[:, lvh] == 1.0, 3.0, -3.0)
    teacher_mask = np.zeros(len(TASK_KEYS), dtype=bool)
    teacher_mask[lvh] = True
    save_teacher_logits(tmp_path / "teacher.npz", data.index["ecg_uid"].tolist(), teacher, TASK_KEYS, teacher_mask)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"name: tiny\nstores: [{stores[0]}, {stores[1]}]\nbackbone: {TINY_BACKBONE}\nheight: 96\nwidth: 128\n"
        "epochs: 3\nsamples_per_epoch: 64\nbatch_size: 8\nlr: 3e-3\nwarmup_steps: 3\nema_decay: 0.8\nmin_pos: 5\n"
        "num_workers: 0\ntorch_threads: 1\nlog_every: 4\nsave_every: 3\neval_batch_size: 16\n"
        f"teacher_logits: {tmp_path / 'teacher.npz'}\nkd_weight: 0.5\nkd_labeled_weight: 0.5\nteacher_min_coverage: 0.99\n"
    )

    # ---- run A: uninterrupted
    out_a = tmp_path / "run_a"
    summary = train_image.run(load_config(cfg_path, [f"out_dir={out_a}"]))
    assert summary["epochs_completed"] == 3 and summary["global_step"] == 24 and summary["images_per_s"] > 0
    assert summary["trained_tasks"] == ["lvh", "afib_flutter"]
    for name in ("log.jsonl", "train.log", "last.pt", "best.pt"):
        assert (out_a / name).exists(), name
    log = [_strict_json_line(line) for line in (out_a / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2, 3] and [r["step"] for r in log] == [8, 16, 24]
    assert set(log[0]["val_auroc"]) == {"lvh", "afib_flutter"} and log[0]["n_val"] == 32
    assert all(math.isfinite(r[k]) and r[k] > 0 for r in log for k in ("train_loss", "train_bce", "train_kd", "val_loss", "images_per_s"))
    assert log[0]["train_loss"] == pytest.approx(log[0]["train_bce"] + 0.5 * log[0]["train_kd"], rel=1e-5)
    assert log[-1]["train_loss"] < log[0]["train_loss"]
    train_log = (out_a / "train.log").read_text()
    assert "epoch 1 step 4/8" in train_log
    # The go/stop lines of a real run: stores, teacher coverage per dataset, schedule.
    assert "160 ECGs from 2 store(s): train 96, val 32 of 32 used for validation" in train_log
    assert "distilling 1 tasks, 100.0% of all ECGs have teacher predictions" in train_log
    assert "teacher predictions per dataset: sa 100 of 100 (100.0%), sb 60 of 60 (100.0%)" in train_log
    assert "trainable tasks without a teacher head (hard labels only): afib_flutter" in train_log
    assert "8 steps per epoch x batch 8, 24 steps in total, 3 warmup steps, peak lr 3.00e-03" in train_log
    assert "epoch 1 done:" in train_log

    # A second start in the same folder without --resume is refused; nothing is deleted.
    with pytest.raises(FileExistsError, match="already holds a run.*--resume.*--overwrite"):
        train_image.run(load_config(cfg_path, [f"out_dir={out_a}"]))
    assert (out_a / "log.jsonl").read_text().count("\n") == 3

    last = load_checkpoint(out_a / "last.pt")
    assert last["kind"] == "image" and last["epoch"] == 3 and last["task_keys"] == list(TASK_KEYS)
    assert {k for k, m in zip(TASK_KEYS, last["trained_mask"]) if m} == {"lvh", "afib_flutter"}
    assert last["extra"]["run_state"]["global_step"] == 24 and last["extra"]["ema_updates"] == 24
    assert last["extra"]["preprocess"]["height"] == 96 and set(last["val_metrics"]) == set(TASK_KEYS)
    assert last["val_metrics"]["omi"]["auroc"] is None  # an untrained head reports no metric
    best = load_checkpoint(out_a / "best.pt")
    assert best["epoch"] == summary["best_epoch"] and best["extra"]["val_summary"] == pytest.approx(summary["best_score"])
    # The page shows the label plainly; even this tiny network picks it up in 24 steps.
    assert summary["best_score"] > 0.8

    # ---- run B: killed right after the second mid-epoch checkpoint, then resumed
    out_b = tmp_path / "run_b"
    real_save, calls = train_image.save_checkpoint, {"n": 0}

    def save_then_die(path, **kwargs):
        real_save(path, **kwargs)
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(train_image, "save_checkpoint", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_image.run(load_config(cfg_path, [f"out_dir={out_b}"]))
    monkeypatch.setattr(train_image, "save_checkpoint", real_save)
    interrupted = load_checkpoint(out_b / "last.pt")
    assert interrupted["epoch"] == 0 and interrupted["extra"]["run_state"]["step_in_epoch"] == 6 and interrupted["val_metrics"] is None
    assert not (out_b / "log.jsonl").exists()

    train_image.main(["--config", str(cfg_path), "--set", f"out_dir={out_b}", "--resume"])
    resumed = load_checkpoint(out_b / "last.pt")
    assert resumed["epoch"] == 3 and resumed["extra"]["run_state"]["global_step"] == 24 and resumed["extra"]["ema_updates"] == 24
    log_b = [_strict_json_line(line) for line in (out_b / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log_b] == [1, 2, 3] and log_b[0]["train_images"] == 64
    # Exact resume: the interrupted run ends with the weights of the uninterrupted one.
    for key in ("model_state", "ema_state"):
        for name, value in last[key].items():
            torch.testing.assert_close(resumed[key][name], value, rtol=1e-5, atol=1e-6, msg=f"{key}.{name}")
    assert [r["val_summary"] for r in log_b] == pytest.approx([r["val_summary"] for r in log], abs=1e-6)
    assert [r["train_loss"] for r in log_b] == pytest.approx([r["train_loss"] for r in log], rel=1e-5)
    # Resuming a finished run does nothing.
    assert train_image.run(load_config(cfg_path, [f"out_dir={out_b}"]), resume=True)["global_step"] == 24
    # Settings that would change the model or the batches cannot be changed on resume.
    for override, word in (("batch_size=4", "batch_size"), ("height=64", "height"), ("backbone=resnet18", "backbone")):
        with pytest.raises(ValueError, match=f"cannot resume.*{word} is"):
            train_image.run(load_config(cfg_path, [f"out_dir={out_b}", override]), resume=True)

    # ---- run C: killed at the end of epoch 1 between the write of best.pt and the write of last.pt
    out_c = tmp_path / "run_c"

    def die_after_best(path, **kwargs):
        real_save(path, **kwargs)
        if Path(path).name == "best.pt":
            raise KeyboardInterrupt

    monkeypatch.setattr(train_image, "save_checkpoint", die_after_best)
    with pytest.raises(KeyboardInterrupt):
        train_image.run(load_config(cfg_path, [f"out_dir={out_c}"]))
    monkeypatch.setattr(train_image, "save_checkpoint", real_save)
    # last.pt is the state before the validation of epoch 1 (every step done), best.pt is epoch 1.
    stopped = load_checkpoint(out_c / "last.pt")
    assert stopped["epoch"] == 0 and stopped["extra"]["run_state"]["step_in_epoch"] == 8 and load_checkpoint(out_c / "best.pt")["epoch"] == 1
    assert not (out_c / "log.jsonl").exists()

    # Then killed again at the end of epoch 2, after last.pt was written and before the log line.
    real_append = train_image.append_jsonl

    def append_then_die(path, record):
        if record["epoch"] == 2:
            raise KeyboardInterrupt
        real_append(path, record)

    monkeypatch.setattr(train_image, "append_jsonl", append_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_image.run(load_config(cfg_path, [f"out_dir={out_c}"]), resume=True)
    monkeypatch.setattr(train_image, "append_jsonl", real_append)
    assert [json.loads(line)["epoch"] for line in (out_c / "log.jsonl").read_text().splitlines()] == [1]
    assert load_checkpoint(out_c / "last.pt")["extra"]["log_record"]["epoch"] == 2

    # A stale best score inside last.pt must not matter: the score to beat comes from best.pt.
    tampered = torch.load(out_c / "last.pt", weights_only=True)
    tampered["extra"]["run_state"]["best_score"], tampered["extra"]["run_state"]["best_epoch"] = 99.0, 7
    torch.save(tampered, out_c / "last.pt")
    summary_c = train_image.run(load_config(cfg_path, [f"out_dir={out_c}"]), resume=True)
    log_c = [_strict_json_line(line) for line in (out_c / "log.jsonl").read_text().splitlines()]
    # Both kills are invisible in the result: every epoch has its log line, epoch 1 is marked best
    # although its validation ran twice, and the numbers are those of the uninterrupted run.
    assert [r["epoch"] for r in log_c] == [1, 2, 3] and [r["is_best"] for r in log_c] == [r["is_best"] for r in log]
    assert [r["val_summary"] for r in log_c] == pytest.approx([r["val_summary"] for r in log], abs=1e-6)
    assert [r["train_loss"] for r in log_c] == pytest.approx([r["train_loss"] for r in log], rel=1e-5)
    assert summary_c["best_epoch"] == summary["best_epoch"] and summary_c["best_score"] == pytest.approx(summary["best_score"], abs=1e-6)
    train_log_c = (out_c / "train.log").read_text()
    assert "log.jsonl had no line for epoch 2; wrote it from last.pt" in train_log_c
    assert "computed again from the validation metrics stored in best.pt" in train_log_c
    finished_c = load_checkpoint(out_c / "last.pt")
    for name, value in last["ema_state"].items():
        torch.testing.assert_close(finished_c["ema_state"][name], value, rtol=1e-5, atol=1e-6, msg=f"ema_state.{name}")
    assert load_checkpoint(out_c / "best.pt")["epoch"] == summary["best_epoch"]

    # --resume with only best.pt in the folder is refused (nothing to continue, something to lose);
    # --overwrite starts from scratch and removes the old checkpoints first.
    (out_c / "last.pt").unlink()
    with pytest.raises(FileExistsError, match="cannot resume.*best.pt"):
        train_image.run(load_config(cfg_path, [f"out_dir={out_c}"]), resume=True)
    fresh = train_image.run(load_config(cfg_path, [f"out_dir={out_c}", "max_steps=2", "limit_val=8"]), overwrite=True)
    assert fresh["global_step"] == 2 and fresh["best_epoch"] == 1 and load_checkpoint(out_c / "best.pt")["epoch"] == 1
    assert len((out_c / "log.jsonl").read_text().splitlines()) == 1

    # ---- evaluate
    metrics_path = tmp_path / "metrics_test.json"
    evaluate.main(
        ["--checkpoint", str(out_a / "best.pt"), "--split", "test", "--profiles", "clean", "eval_photo", "--out", str(metrics_path), "--num-workers", "0", "--n-boot", "20"]
    )
    metrics = _strict_json(metrics_path)
    assert metrics["split"] == "test" and metrics["n_ecgs"] == 32 and set(metrics["profiles"]) == {"clean", "eval_photo"}
    assert metrics["profiles"]["clean"]["n_non_ecg"] is None  # this run has no input check head
    assert evaluate.DEFAULT_PROFILES == ("clean", "eval_photo", "eval_varied")
    lvh_clean = metrics["profiles"]["clean"]["tasks"]["lvh"]
    assert set(lvh_clean) == {"auroc", "auroc_lo", "auroc_hi", "auprc", "n", "n_pos"} and lvh_clean["n"] == 32 and lvh_clean["n_pos"] == 16
    assert lvh_clean["auroc_lo"] <= lvh_clean["auroc"] <= lvh_clean["auroc_hi"] and lvh_clean["auroc"] > 0.8
    assert metrics["profiles"]["clean"]["tasks"]["afib_flutter"]["n"] == 20  # only store "sa" labels it
    assert metrics["profiles"]["clean"]["tasks"]["omi"] == {"auroc": None, "auprc": None, "n": 0, "n_pos": 0, "auroc_lo": None, "auroc_hi": None}

    # The library entry point returns the same logits again (evaluation images are fixed).
    model, ckpt, spec = evaluate.load_image_checkpoint(out_a / "best.pt")
    assert spec == SMALL
    logits, labels, rows = evaluate.predict_split(model, data, "test", spec, "eval_photo")
    again = evaluate.predict_split(model, data, "test", spec, "eval_photo", batch_size=5)[0]
    assert logits.shape == (32, len(TASK_KEYS)) and labels.shape == logits.shape and rows.tolist() == data.split_indices("test").tolist()
    np.testing.assert_allclose(logits, again, rtol=1e-4, atol=1e-5)

    # ---- export
    out_model = tmp_path / "model"
    # This tiny network reads clean pages only; its photo AUROC is below the bar for shown heads,
    # so the main export switches the bar off (the notes record that) and a second one tests it.
    export.main(["--checkpoint", str(out_a / "best.pt"), "--out", str(out_model), "--name", "tiny-test", "--num-workers", "0", "--n-boot", "20", "--no-quality-bar"])
    # Only the three deliverables land in the model folder (no temporary files, no logits).
    assert sorted(p.name for p in out_model.iterdir()) == ["export_report.json", "model.onnx", "model_meta.json"]
    _strict_json(out_model / "model_meta.json")
    meta = ModelMeta.load(out_model / "model_meta.json")
    assert meta.model_name == "tiny-test" and meta.backbone == TINY_BACKBONE and meta.spec == SMALL
    assert [t.key for t in meta.tasks] == list(TASK_KEYS)
    assert {t.key for t in meta.tasks if t.trained} == {"lvh", "afib_flutter"}
    by_key = {t.key: t for t in meta.tasks}
    lvh_meta, omi_meta = by_key["lvh"], by_key["omi"]
    assert lvh_meta.calibration["a"] > 0 and math.isfinite(lvh_meta.calibration["b"])
    # Two renderings behind calibration, a third that is only reported, and one row per dataset
    # for a head that two datasets label.
    assert set(lvh_meta.metrics) == {"test_clean", "test_photo", "test_varied", "test_clean_sa", "test_clean_sb"}
    assert set(by_key["afib_flutter"].metrics) == {"test_clean", "test_photo", "test_varied"}
    assert set(lvh_meta.metrics["test_clean"]) == {"auroc", "auroc_lo", "auroc_hi", "auprc", "n", "n_pos"}
    assert set(lvh_meta.metrics["test_clean_sa"]) == set(lvh_meta.metrics["test_clean"])
    assert lvh_meta.metrics["test_clean_sa"]["n"] == 20 and lvh_meta.metrics["test_clean_sb"]["n"] == 12
    assert lvh_meta.metrics["test_clean"] == lvh_clean  # the same numbers the evaluate CLI reports
    assert lvh_meta.metrics["test_varied"]["n"] == 32 and lvh_meta.metrics["test_varied"]["auroc"] is not None
    # 32 validation ECGs cannot hold 20 positives and 20 negatives, so no task gets risk bands;
    # and without a trained input check head the metadata has no input check.
    assert lvh_meta.thresholds is None and meta.input_check is None and "no usable input check" in meta.notes
    assert "one image per ECG" in meta.notes and "every count is a number of ECGs" in meta.notes and "test_varied" in meta.notes
    assert "quality bar for shown predictions was switched off" in meta.notes and "limited to" not in meta.notes
    assert "overridden" not in meta.notes and "Withheld" not in meta.notes
    assert lvh_meta.train_sources == ["sa", "sb"] and by_key["afib_flutter"].train_sources == ["sa"]
    assert not omi_meta.trained and omi_meta.calibration is None and omi_meta.metrics is None and omi_meta.train_sources == []
    assert [(d["key"], d["n_train"]) for d in meta.datasets] == [("sa", 60), ("sb", 36)]
    assert "No real photographed" in meta.notes

    report = _strict_json(out_model / "export_report.json")
    assert report["onnx"]["max_abs_diff"] < 1e-3 and report["onnx"]["opset"] >= 17 and report["n_val"] == 32 and report["n_test"] == 32
    assert set(report["calibration"]) == {"lvh", "afib_flutter"} and set(report["val"]) == {"val_clean", "val_photo"}
    assert set(report["test"]) == {"test_clean", "test_photo", "test_varied"} and report["withheld"] == {} and not report["stores_overridden"]
    assert report["quality_bar"] is False and report["limit"] is None
    assert report["val"]["val_clean"]["lvh"]["auroc_lo"] is not None  # the quality bar reads validation intervals
    assert report["sha256"]["onnx"] == hashlib.sha256((out_model / "model.onnx").read_bytes()).hexdigest()
    assert report["sha256"]["checkpoint"] == hashlib.sha256((out_a / "best.pt").read_bytes()).hexdigest()
    # Reporting only: how calibration and (absent here) thresholds hold per rendering.
    check = report["calibration_check"]["lvh"]
    assert set(check) == {"val_clean", "val_photo", "test_clean", "test_photo", "test_varied"}
    assert check["test_clean"]["n"] == 32 and check["test_clean"]["observed_rate"] == 0.5 and 0.0 < check["test_clean"]["mean_predicted"] < 1.0
    assert check["test_clean"]["recalibration"]["a"] > 0 and check["test_clean"]["at_thresholds"] is None
    # The probes ran on the clean rendering; the OMI probe has nothing to say without an OMI head.
    probes = report["probes"]
    assert probes["rendering"] == "clean" and set(probes["test_by_dataset"]) == {"lvh"} and set(probes["test_by_dataset"]["lvh"]) == {"sa", "sb"}
    assert probes["probes"]["omi"] is None and probes["probes"]["omi_photo"] is None and probes["probes"]["train_gap"]["train_rows"] == 96
    assert probes["probes"]["omi_test"] is None and probes["probes"]["omi_photo_test"] is None  # the same probe on the test split
    # Report only: nothing to say about OMI or the new AF heads here, and no clinical target has thresholds.
    assert report["omi_by_acute_mi"] is None and report["af_outside_definition"] is None
    assert report["low_cut_intervals"]["tasks"] == {} and "Clopper-Pearson" in report["low_cut_intervals"]["method"]
    assert export.extra_report_lines(report) == []
    assert set(probes["probes"]["train_gap"]["tasks"]) == {"lvh", "afib_flutter"}
    # The raw logits are kept next to the checkpoint, not in the model folder.
    assert report["files"]["logits"] == str(out_a / "export_logits.npz")
    with np.load(out_a / "export_logits.npz") as saved:
        assert {"val_ecg_uid", "test_ecg_uid", "val_clean", "val_photo", "test_clean", "test_photo", "test_varied", "task_keys", "trained_mask"} <= set(saved.files)
        assert saved["test_varied"].shape == (32, len(TASK_KEYS)) and saved["train_sample_clean"].shape == (96, len(TASK_KEYS))
        assert saved["test_ecg_uid"].tolist() == data.index["ecg_uid"].to_numpy()[data.split_indices("test")].tolist()
        np.testing.assert_allclose(saved["test_photo"], logits, rtol=1e-4, atol=1e-5)

    # With the quality bar (the default) a head that is weak on one validation rendering is not
    # shown: it is exported as not trained, named in the notes, and its numbers stay in the report.
    out_strict = tmp_path / "model_strict"
    strict = export.export_model(out_a / "best.pt", out_strict, num_workers=0, n_boot=20, save_logits=False)
    strict_meta = ModelMeta.load(out_strict / "model_meta.json")
    weak = {key for key in ("lvh", "afib_flutter") if export.quality_verdict(key, strict["val"]) is not None}
    assert weak and set(strict["withheld"]) == weak and {t.key for t in strict_meta.tasks if t.trained} == {"lvh", "afib_flutter"} - weak
    assert "Withheld" in strict_meta.notes and all(key in strict_meta.notes for key in weak) and "SMOKE" not in strict_meta.notes
    assert set(strict["calibration"]) == {"lvh", "afib_flutter"} and strict["test"]["test_clean"]["lvh"]["auroc"] > 0.8
    for key in weak:
        withheld_task = {t.key: t for t in strict_meta.tasks}[key]
        assert withheld_task.calibration is None and withheld_task.metrics is None and withheld_task.train_sources == []
    unavailable = {u["key"] for u in strict_meta.predict_response(np.zeros(len(TASK_KEYS)))["unavailable"]}
    assert weak <= unavailable

    # A smoke export with other stores: recorded in notes and report, probes skipped, and the head
    # that has no validation labels in those stores (afib_flutter, labeled by "sa" only) is withheld.
    out_smoke = tmp_path / "model_smoke"
    smoke = export.export_model(out_a / "best.pt", out_smoke, stores=[str(stores[1])], limit=30, num_workers=0, n_boot=0, save_logits=False, quality_bar=False)
    smoke_meta = ModelMeta.load(out_smoke / "model_meta.json")
    assert smoke["stores_overridden"] and smoke["probes"] is None and "--limit" in smoke["probes_note"] and smoke["files"]["logits"] is None
    assert set(smoke["withheld"]) == {"afib_flutter"} and "no validation AUROC" in smoke["withheld"]["afib_flutter"]
    assert {t.key for t in smoke_meta.tasks if t.trained} == {"lvh"} and any("WITHHELD afib_flutter" in n for n in smoke["notices"])
    assert "stores were overridden at export" in smoke_meta.notes and "SMOKE EXPORT" in smoke_meta.notes and "afib_flutter" in smoke_meta.notes
    assert set({t.key: t for t in smoke_meta.tasks}["lvh"].metrics) == {"test_clean", "test_photo", "test_varied"}
    assert not list(out_a.glob("export_logits_limit*"))

    # ---- the ONNX file, run the way the server runs it
    session = ort.InferenceSession(str(out_model / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == [INPUT_NAME] and [o.name for o in session.get_outputs()] == [OUTPUT_NAME]
    assert session.get_inputs()[0].shape[1:] == [1, 96, 128] and not isinstance(session.get_inputs()[0].shape[0], int)
    test_rows = data.split_indices("test")
    pages = [render_training_image(data.signal_mv(int(r)), np.random.default_rng(0), "clean") for r in test_rows[:3]]
    batch = np.concatenate([preprocess(page, meta.spec) for page in pages], axis=0)
    onnx_logits = session.run([OUTPUT_NAME], {INPUT_NAME: batch})[0]
    assert onnx_logits.shape == (3, len(TASK_KEYS))
    with torch.inference_mode():
        torch_logits = model(torch.from_numpy(batch)).numpy()
    np.testing.assert_allclose(onnx_logits, torch_logits, atol=1e-3)
    np.testing.assert_allclose(session.run([OUTPUT_NAME], {INPUT_NAME: batch[:1]})[0], onnx_logits[:1], atol=1e-4)
    response = meta.predict_response(onnx_logits[0])
    assert {p["key"] for p in response["predictions"]} == {"lvh", "afib_flutter"}
    assert all(0.0 <= p["probability"] <= 1.0 and p["band"] is None for p in response["predictions"])
    assert response["input"] == {"blank": False, "ecg_page": None, "ecg_page_probability": None, "usable": True}
    probabilities = np.stack([meta.probabilities(row) for row in onnx_logits])
    positive = data.labels[test_rows[:3], lvh] == 1.0
    assert positive.any() and not positive.all()
    assert probabilities[positive, lvh].min() > probabilities[~positive, lvh].max()
    assert np.isfinite(probabilities[:, afib]).all() and np.isnan(probabilities[:, task_index("omi")]).all()


def _strict_json_line(line):
    assert "NaN" not in line and "Infinity" not in line
    return json.loads(line)


def test_fit_calibration_counts_ecgs_and_carries_a_test_block():
    rng = np.random.default_rng(0)

    def split(ecgs_per_class: int) -> tuple[np.ndarray, list[np.ndarray]]:
        """Labels [2 * ecgs_per_class, 2] and the logits of two renderings of every ECG, two tasks."""
        y = np.r_[np.ones(ecgs_per_class), np.zeros(ecgs_per_class)]
        logits = []
        for _ in range(2):
            logit = 2.0 * y - 1.0 + rng.normal(0.0, 1.0, y.size)
            logits.append(np.stack([logit, logit], axis=1).astype(np.float32))
        return np.stack([y, y], axis=1).astype(np.float32), logits

    def fit(val, test=None, trained=np.array([True, False])):
        (val_y, val_s), choice = val, export.rendering_choice([f"v{i}" for i in range(len(val[0]))], 2)
        kwargs = {}
        if test is not None:
            test_y, test_s = test
            kwargs = {"test_labels": test_y, "test_logits": export.one_per_ecg(test_s, export.rendering_choice([f"t{i}" for i in range(len(test_y))], 2))}
        return export.fit_calibration(
            np.concatenate([val_y, val_y]), np.concatenate(val_s), trained, renderings=2,
            threshold_labels=val_y, threshold_logits=export.one_per_ecg(val_s, choice), **kwargs,
        )

    calibrations, thresholds = fit(split(30), split(25))
    assert calibrations[1] is None and thresholds[1] is None  # the untrained head
    assert calibrations[0]["a"] > 0 and math.isfinite(calibrations[0]["b"])
    found = thresholds[0]
    assert found["n_pos"] == 30 and found["n_neg"] == 30  # ECGs, although the fit saw 120 images
    assert found["sens90"]["sensitivity"] >= 0.9 and found["spec90"]["specificity"] >= 0.9
    assert sum(band["n"] for band in found["bands"].values()) == 60
    # The test block holds out-of-sample rates of the same thresholds, again one image per test ECG.
    assert found["test"]["n_pos"] == 25 and found["test"]["n_neg"] == 25
    assert sum(band["n"] for band in found["test"]["bands"].values()) == 50
    assert 0.5 < found["test"]["sens90"]["sensitivity"] <= 1.0 and "threshold" not in found["test"]["sens90"]
    check_thresholds(json_safe(found))

    # 15 ECGs per class are 30 images per class: enough images, but not enough ECGs for bands.
    calibrations, thresholds = fit(split(15))
    assert thresholds[0] is None and calibrations[0]["a"] > 0
    # 20 ECGs per class are exactly enough, and without test arrays the block stays empty.
    exact = fit(split(20))[1][0]
    assert exact is not None and exact["n_pos"] == 20 and exact["test"] is None
    # The Platt slope needs 10 ECGs per class as well, not 10 images: 8 ECGs (16 images) leave a = 1.
    assert fit(split(8))[0][0]["a"] == 1.0 and fit(split(12))[0][0]["a"] != 1.0
    # One rendering per ECG needs no separate threshold arrays; pooled renderings must pass them.
    val_y, val_s = split(25)
    single = export.fit_calibration(val_y, val_s[0], np.array([True, False]))
    assert single[1][0]["n_pos"] == 25
    with pytest.raises(ValueError, match="one row per ECG"):
        export.fit_calibration(np.concatenate([val_y, val_y]), np.concatenate(val_s), np.array([True, False]), renderings=2)


def test_rendering_choice_is_a_stable_even_split():
    uids = [f"ptbxl:{i}" for i in range(4000)]
    choice = export.rendering_choice(uids, 2)
    assert choice.dtype == np.int64 and set(choice.tolist()) == {0, 1} and abs(choice.mean() - 0.5) < 0.03
    assert choice[:8].tolist() == export.rendering_choice(uids[:8], 2).tolist()  # depends on the id only
    assert export.rendering_choice(["ptbxl:1", "ptbxl:2", "chongqing:7"], 2).tolist() == [int(v) for v in export.rendering_choice(["ptbxl:1", "ptbxl:2", "chongqing:7"], 2)]
    # Unrelated to the hash that seeds the evaluation image of the ECG.
    assert abs(np.corrcoef(choice, ecg_keys(uids) % 2)[0, 1]) < 0.05
    a, b = np.arange(12, dtype=np.float32).reshape(4, 3), -np.arange(12, dtype=np.float32).reshape(4, 3)
    picked = export.one_per_ecg([a, b], np.array([0, 1, 1, 0]))
    assert picked.tolist() == [a[0].tolist(), b[1].tolist(), b[2].tolist(), a[3].tolist()]
    with pytest.raises(ValueError, match="one rendering index per ECG"):
        export.one_per_ecg([a, b], np.array([0, 2, 0, 0]))


def test_quality_verdict_and_input_check_verdict():
    def val(clean, photo, lo_clean=None, lo_photo=None, key="lvh"):
        return {"val_clean": {key: {"auroc": clean, "auroc_lo": lo_clean}}, "val_photo": {key: {"auroc": photo, "auroc_lo": lo_photo}}}

    assert export.quality_verdict("lvh", val(0.80, 0.75, 0.70, 0.66)) is None
    assert export.quality_verdict("lvh", val(0.80, 0.75)) is None  # no intervals computed: the AUROC rule alone
    assert "0.590 on val_photo is below 0.60" in export.quality_verdict("lvh", val(0.80, 0.59, 0.70, 0.56))
    assert "lower bound 0.550" in export.quality_verdict("lvh", val(0.80, 0.70, 0.70, 0.55))
    assert "no validation AUROC" in export.quality_verdict("lvh", val(0.80, None))
    assert "no validation AUROC" in export.quality_verdict("lvh", {"val_clean": {}})
    # A clinical target is judged like a finding; hidden auxiliary heads only need validation labels.
    assert export.quality_verdict("omi", val(0.55, 0.70, key="omi")) is not None
    assert export.quality_verdict("aux_male", val(0.52, 0.51, key="aux_male")) is None
    assert "no validation AUROC" in export.quality_verdict("aux_male", val(None, None, key="aux_male"))

    assert export.input_check_verdict([0.99, 0.97], 0.95) == (True, None)
    keep, message = export.input_check_verdict([0.99, 0.97], 0.80)
    assert keep and "WEAK INPUT CHECK" in message
    keep, message = export.input_check_verdict([0.99, 0.85], 0.95)
    assert not keep and "DROPPED" in message and "0.850" in message
    keep, message = export.input_check_verdict([0.99, 0.97], 0.40)
    assert not keep and "DROPPED" in message
    assert export.input_check_verdict([None, None], 0.9)[0] is False


def test_calibration_check_reports_rates_and_recalibration():
    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.2).astype(np.float32)
    logit = (2.0 * y - 2.0 + rng.normal(0.0, 1.0, y.size)).astype(np.float32)
    calibration = export.fit_calibration(y[:, None], logit[:, None], np.array([True]))[0][0]
    thresholds = export.fit_calibration(y[:, None], logit[:, None], np.array([True]))[1][0]
    same = export.calibration_check(y, logit, calibration, thresholds)
    # On the data the calibration was fitted on, it holds: rates agree, refitting changes nothing.
    assert same["n"] == 4000 and same["n_pos"] == int(y.sum()) and same["mean_predicted"] == pytest.approx(same["observed_rate"], abs=0.005)
    assert same["recalibration"]["a"] == pytest.approx(1.0, abs=0.02) and same["recalibration"]["b"] == pytest.approx(0.0, abs=0.05)
    assert same["at_thresholds"]["n_pos"] == same["n_pos"] and same["sensitivity_at_low_cut"] >= 0.9
    # A rendering whose logits are shifted down shows up in every number.
    shifted = export.calibration_check(y, logit - 1.5, calibration, thresholds)
    assert shifted["mean_predicted"] < 0.6 * shifted["observed_rate"] and shifted["recalibration"]["b"] > 0.5
    assert shifted["sensitivity_at_low_cut"] < 0.85
    # Too few positives for a refit, no thresholds: the fields are None, nothing fails.
    few = export.calibration_check(np.r_[np.ones(3), np.zeros(50)], rng.normal(size=53), calibration, None)
    assert few["recalibration"] is None and few["at_thresholds"] is None and few["sensitivity_at_low_cut"] is None
    empty = export.calibration_check(np.full(5, NAN), np.zeros(5), calibration, None)
    assert empty["n"] == 0 and empty["observed_rate"] is None and empty["mean_predicted"] is None


def test_fit_input_check_threshold_and_rates():
    rng = np.random.default_rng(1)
    val_pages, val_non = rng.normal(4.0, 1.0, 400), rng.normal(-4.0, 1.0, 300)
    test_pages, test_non = rng.normal(4.0, 1.0, 200), rng.normal(-4.0, 1.0, 150)
    calibration, block, val_rates = export.fit_input_check(val_pages, val_non, test_pages, test_non)
    assert calibration["a"] > 0 and block["task"] == INPUT_CHECK_TASK and 0.0 < block["threshold"] < 1.0
    assert val_rates["ecg_pass_rate"] >= 0.99 and val_rates["n_ecg"] == 400 and val_rates["n_non_ecg"] == 300
    # The block reports the held-out test images; well separated classes pass and fail almost entirely.
    assert block["n_ecg"] == 200 and block["n_non_ecg"] == 150 and block["ecg_pass_rate"] > 0.97 and block["non_ecg_reject_rate"] > 0.97
    check_input_check(json_safe(block))
    # Separated classes: the threshold sits between them, not at the edge of the pages.
    page_probs = 1.0 / (1.0 + np.exp(-(calibration["a"] * val_pages + calibration["b"])))
    assert block["threshold"] < np.quantile(page_probs, 0.01)

    # Overlapping classes: the rule still lets 99% of the validation pages pass.
    calibration, block, val_rates = export.fit_input_check(rng.normal(0.5, 1.0, 400), rng.normal(-0.5, 1.0, 300), np.zeros(0), np.zeros(0))
    assert 0.99 <= val_rates["ecg_pass_rate"] < 1.0 and val_rates["non_ecg_reject_rate"] < 0.5
    assert block["n_ecg"] == 400 and block["ecg_pass_rate"] == val_rates["ecg_pass_rate"]  # no test images: validation rates
    with pytest.raises(ValueError, match="needs validation"):
        export.fit_input_check(np.zeros(0), val_non, test_pages, test_non)


def test_input_check_pictures_are_the_evaluation_pictures(stores):
    data = load_data(stores)
    rows = data.split_indices("val")[[0, 5, 21, 31]]
    torch.manual_seed(0)
    model = ECGImageModel(TINY_BACKBONE, n_tasks=len(TASK_KEYS)).eval()
    for profile in ("clean", "eval_photo"):
        # The upright picture of an ECG is the page the evaluation scores for it.
        pages = ECGImageDataset(data, rows, SMALL, profile=profile, seed=EVAL_SEED, epoch=None)
        pictures = export.InputCheckPictures(data, rows, SMALL, profile, ("upright", "turned_180"))
        for j in range(len(rows)):
            images, row = pictures[j]
            assert row == rows[j] and torch.equal(images[0], pages[j][0]) and not torch.equal(images[1], pages[j][0])
        # The non-ECG pictures and their logits are the ones of the evaluation, with the kind that was drawn.
        logits, kinds = export.predict_non_ecg(model, data, rows, SMALL, profile, batch_size=3)
        np.testing.assert_allclose(logits, evaluate.predict_rows(model, data, rows, SMALL, profile, batch_size=3, non_ecg=True), rtol=1e-5, atol=1e-6)
        assert kinds.shape == (4,) and set(kinds.tolist()) <= set(export.NON_ECG_KINDS)
        non_ecg = ECGImageDataset(data, rows, SMALL, profile=profile, seed=EVAL_SEED, epoch=None, non_ecg=np.ones(len(rows), dtype=bool))
        for j in range(len(rows)):
            named = render_non_ecg(non_ecg.non_ecg_rng(j), profile, min_long_side=non_ecg.min_long_side, sig_mv=data.signal_mv(int(rows[j])), kind=str(kinds[j]))
            assert torch.equal(non_ecg[j][0], torch.from_numpy(preprocess(named, SMALL)[0]))
    empty_logits, empty_kinds = export.predict_non_ecg(model, data, rows[:0], SMALL, "clean")
    assert empty_logits.shape == (0, len(TASK_KEYS)) and empty_kinds.shape == (0,)


def test_training_with_non_ecg_images_exports_an_input_check(stores, tmp_path, monkeypatch, restore_torch_threads):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"name: gate\nout_dir: {tmp_path / 'run'}\nstores: [{stores[0]}, {stores[1]}]\nbackbone: {TINY_BACKBONE}\nheight: 96\nwidth: 128\n"
        "epochs: 2\nsamples_per_epoch: 64\nbatch_size: 8\nlr: 3e-3\nwarmup_steps: 2\nema_decay: 0.8\nmin_pos: 5\n"
        "num_workers: 0\ntorch_threads: 1\nlog_every: 8\neval_batch_size: 16\nnon_ecg_share: 0.4\n"
    )
    summary = train_image.run(load_config(cfg_path))
    assert summary["trained_tasks"] == ["lvh", "afib_flutter", INPUT_CHECK_TASK]
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    gate_auroc = log[-1]["val_auroc"][INPUT_CHECK_TASK]
    assert gate_auroc is not None and 0.0 <= gate_auroc <= 1.0
    assert "40% of the training images are non-ECG images" in (tmp_path / "run" / "train.log").read_text()

    # The evaluate module reports the hidden head too: pages against non-ECG images.
    result = evaluate.evaluate_checkpoint(tmp_path / "run" / "best.pt", split="val", profiles=("clean",), num_workers=0, n_boot=0)
    gate_metrics = result["profiles"]["clean"]["tasks"][INPUT_CHECK_TASK]
    assert result["profiles"]["clean"]["n_non_ecg"] == 32 and gate_metrics["n"] == 64 and gate_metrics["n_pos"] == 32
    assert gate_metrics["auroc"] == pytest.approx(gate_auroc, abs=1e-6)  # the number the trainer logged for this epoch

    out_model = tmp_path / "model"
    # A weak gate must not make this test depend on how well 16 steps train it.
    monkeypatch.setattr(export, "MIN_CHECK_AUROC", 0.0)
    monkeypatch.setattr(export, "MIN_CHECK_REJECT", 0.0)
    report = export.export_model(tmp_path / "run" / "best.pt", out_model, num_workers=0, n_boot=0, quality_bar=False)
    meta = ModelMeta.load(out_model / "model_meta.json")
    _strict_json(out_model / "model_meta.json")
    gate = meta.input_check
    assert gate["task"] == INPUT_CHECK_TASK and 0.0 < gate["threshold"] < 1.0 and gate == report["input_check"]
    assert gate["n_ecg"] == 64 and gate["n_non_ecg"] == 64  # 32 test ECGs, clean and photo
    assert report["input_check_val"]["ecg_pass_rate"] >= 0.99
    # The report says where the rates come from, per rendering, and how varied test pages fare.
    gate_report = report["input_check_report"]
    assert gate_report["kept"] and gate_report["rates_measured_on"] == "test" and gate_report["block"] == gate
    assert set(gate_report["by_rendering"]) == {"val_clean", "val_photo", "test_clean", "test_photo", "test_varied"}
    assert gate_report["by_rendering"]["test_varied"]["n_ecg"] == 32 and gate_report["varied_test_pass_rate"] == gate_report["by_rendering"]["test_varied"]["ecg_pass_rate"]
    # Per kind of picture that must not pass. The non-ECG kinds add up to the images behind the block.
    by_kind = gate_report["by_kind"]
    assert by_kind["n_ecgs_turned_and_two_ecg"] == {"val": 32, "test": 32} and by_kind["renderings"] == ["clean", "photo"]
    for split, rates in (("val", report["input_check_val"]), ("test", gate)):
        kinds = by_kind[split]
        assert tuple(kinds["non_ecg"]) == export.NON_ECG_KINDS and kinds["non_ecg_all"]["n"] == 64
        assert sum(r["n"] for r in kinds["non_ecg"].values()) == 64 and len([r for r in kinds["non_ecg"].values() if r["n"]]) >= 4
        assert sum(r["n_rejected"] for r in kinds["non_ecg"].values()) == kinds["non_ecg_all"]["n_rejected"]
        assert kinds["non_ecg_all"]["reject_rate"] == pytest.approx(rates["non_ecg_reject_rate"])
        assert set(kinds["turned"]) == {"turned_90", "turned_180", "turned_270"} and set(kinds["two_ecg"]) == {"two_ecg_stacked", "two_ecg_side_by_side"}
        for wrong in (*kinds["turned"].values(), *kinds["two_ecg"].values()):
            assert wrong["n"] == 64 and 0.0 <= wrong["reject_rate"] <= 1.0 and set(wrong["by_rendering"]) == {"clean", "photo"}
            assert wrong["by_rendering"]["clean"]["n"] == 32 and wrong["n_rejected"] == sum(r["n_rejected"] for r in wrong["by_rendering"].values())
    lines = export.extra_report_lines(report)
    assert len(lines) == 4 and lines[0].startswith("input check, val, pictures with ECG traces that must not pass (32 ECGs, clean and photo rendering): turned_90 ")
    assert lines[3].startswith("input check, test, non-ECG images rejected by kind: ") and lines[3].endswith(f"of {gate['n_non_ecg']}")
    # None of this enters the metadata: the block has the keys it always had.
    assert set(json.loads((out_model / "model_meta.json").read_text())["input_check"]) == {"task", "threshold", "ecg_pass_rate", "non_ecg_reject_rate", "n_ecg", "n_non_ecg"}
    # Fewer ECGs behind the turned pages: only those pictures change.
    fewer = export.export_model(tmp_path / "run" / "best.pt", tmp_path / "model_fewer", num_workers=0, n_boot=0, quality_bar=False, save_logits=False, turned_ecgs=8)
    assert fewer["input_check_report"]["by_kind"]["n_ecgs_turned_and_two_ecg"] == {"val": 8, "test": 8}
    assert fewer["input_check_report"]["by_kind"]["test"]["turned"]["turned_180"]["n"] == 16
    assert {k: r["n"] for k, r in fewer["input_check_report"]["by_kind"]["test"]["non_ecg"].items()} == {k: r["n"] for k, r in by_kind["test"]["non_ecg"].items()}
    with pytest.raises(ValueError, match="turned_ecgs"):
        export.export_model(tmp_path / "run" / "best.pt", tmp_path / "model_fewer", num_workers=0, n_boot=0, turned_ecgs=0)
    assert "quality bar for shown predictions was switched off" in meta.notes
    head = {t.key: t for t in meta.tasks}[INPUT_CHECK_TASK]
    assert head.trained and head.calibration["a"] > 0 and head.thresholds is None and head.train_sources == ["synthetic"]
    assert head.metrics["test_clean"]["n"] == 64 and head.metrics["test_clean"]["n_pos"] == 32
    assert head.metrics["test_varied"]["n"] == 64
    assert "input check threshold" in meta.notes
    # The hidden head gates the result but is never listed as a prediction or as unavailable.
    response = meta.predict_response(np.zeros(len(TASK_KEYS)))
    assert isinstance(response["input"]["ecg_page"], bool) and response["input"]["usable"] == response["input"]["ecg_page"]
    listed = {p["key"] for p in response["predictions"]} | {u["key"] for u in response["unavailable"]}
    assert INPUT_CHECK_TASK not in listed and {"lvh", "afib_flutter"} <= listed

    # A gate that is clearly useless on validation is dropped: no block, the head is not trained,
    # and the report says why. The two model files of the earlier export are replaced together.
    monkeypatch.setattr(export, "MIN_CHECK_AUROC", 1.01)
    dropped = export.export_model(tmp_path / "run" / "best.pt", out_model, num_workers=0, n_boot=0, quality_bar=False, save_logits=False)
    dropped_meta = ModelMeta.load(out_model / "model_meta.json")
    assert dropped["input_check"] is None and dropped_meta.input_check is None and "no usable input check" in dropped_meta.notes
    assert not {t.key: t for t in dropped_meta.tasks}[INPUT_CHECK_TASK].trained and INPUT_CHECK_TASK in dropped["withheld"]
    assert dropped["input_check_report"]["kept"] is False and any("INPUT CHECK DROPPED" in n for n in dropped["notices"])
    assert sorted(p.name for p in out_model.iterdir()) == ["export_report.json", "model.onnx", "model_meta.json"]


def test_export_keeps_the_old_model_files_when_it_fails(stores, tmp_path, monkeypatch, restore_torch_threads):
    cfg = {
        "name": "atomic", "out_dir": str(tmp_path / "run"), "stores": [str(s) for s in stores], "backbone": TINY_BACKBONE, "height": 96, "width": 128,
        "epochs": 1, "samples_per_epoch": 16, "batch_size": 8, "warmup_steps": 1, "min_pos": 5, "num_workers": 0, "torch_threads": 1, "limit_val": 8, "val_keep_positives": False,
    }
    train_image.run(cfg)
    out_model = tmp_path / "model"
    out_model.mkdir()
    (out_model / "model.onnx").write_bytes(b"old graph")
    (out_model / "model_meta.json").write_text("old metadata")

    # The metadata step fails after the ONNX graph was written and checked: both old files stay.
    def broken(*args, **kwargs):
        raise RuntimeError("metadata step failed")

    monkeypatch.setattr(export, "dataset_entries", broken)
    with pytest.raises(RuntimeError, match="metadata step failed"):
        export.export_model(tmp_path / "run" / "best.pt", out_model, limit=8, num_workers=0, n_boot=0, quality_bar=False, save_logits=False)
    assert (out_model / "model.onnx").read_bytes() == b"old graph" and (out_model / "model_meta.json").read_text() == "old metadata"
    assert sorted(p.name for p in out_model.iterdir()) == ["model.onnx", "model_meta.json"]  # no temporary file left behind

    # An ONNX graph that does not match PyTorch stops the export before any prediction is made.
    monkeypatch.undo()
    predicted = {"n": 0}
    real_predict = export.predict_rows

    def counting(*args, **kwargs):
        predicted["n"] += 1
        return real_predict(*args, **kwargs)

    def bad_check(*args, **kwargs):
        raise RuntimeError("ONNX output differs from PyTorch by 1 (limit 0.001)")

    monkeypatch.setattr(export, "predict_rows", counting)
    monkeypatch.setattr(export, "check_onnx", bad_check)
    with pytest.raises(RuntimeError, match="differs from PyTorch"):
        export.export_model(tmp_path / "run" / "best.pt", out_model, limit=8, num_workers=0, n_boot=0, save_logits=False)
    assert predicted["n"] == 0 and (out_model / "model.onnx").read_bytes() == b"old graph"
    assert sorted(p.name for p in out_model.iterdir()) == ["model.onnx", "model_meta.json"]


@pytest.mark.parametrize("setting", ["bf16", "channels_last"])
def test_one_training_step_with_bf16_and_with_channels_last(stores, tmp_path, setting, restore_torch_threads):
    cfg = {
        "name": setting, "out_dir": str(tmp_path / "run"), "stores": [str(s) for s in stores], "backbone": TINY_BACKBONE, "height": 96, "width": 128,
        "epochs": 1, "samples_per_epoch": 8, "batch_size": 8, "warmup_steps": 0, "lr": 1e-3, "min_pos": 5, "num_workers": 0, "torch_threads": 1,
        "limit_val": 8, "val_keep_positives": False, "non_ecg_share": 0.25, setting: True,
    }
    summary = train_image.run(cfg)
    assert summary["global_step"] == 1 and summary["epochs_completed"] == 1 and summary["render_retries"] == 0
    record = json.loads((tmp_path / "run" / "log.jsonl").read_text())
    assert math.isfinite(record["train_loss"]) and record["train_loss"] > 0 and math.isfinite(record["val_loss"])
    text = (tmp_path / "run" / "train.log").read_text()
    assert ("bfloat16 autocast for training steps, float32 loss and validation" in text) == (setting == "bf16")
    assert ("memory layout channels_last" in text) == (setting == "channels_last")
    # The step changed the weights, and they are ordinary float32 tensors whatever the forward pass used.
    ckpt = load_checkpoint(tmp_path / "run" / "last.pt")
    assert all(v.dtype == torch.float32 for v in ckpt["model_state"].values() if v.is_floating_point())
    assert all(torch.isfinite(v).all() for v in ckpt["model_state"].values() if v.is_floating_point())
    torch.manual_seed(0)
    start = train_image.build_model(train_image.resolve_config(cfg), len(TASK_KEYS))
    moved = [k for k, v in start.state_dict().items() if v.is_floating_point() and "head" not in k and not torch.equal(v, ckpt["model_state"][k].reshape(v.shape))]
    assert moved  # (the start weights are random and differ anyway; the dtype and finiteness checks above carry the test)

    # forward_logits gives float32 logits on both paths, and the same numbers up to bf16 rounding.
    model = ECGImageModel(TINY_BACKBONE, n_tasks=3).eval()
    x = torch.randn(2, 1, 64, 96)
    plain = train_image.forward_logits(model, x, {"bf16": False, "channels_last": False})
    fast = train_image.forward_logits(model, x, {"bf16": setting == "bf16", "channels_last": setting == "channels_last"})
    assert fast.dtype == torch.float32 and fast.shape == plain.shape
    torch.testing.assert_close(fast, plain, rtol=0.05, atol=0.05)


def test_validation_subset_keeps_target_positives(stores):
    data = load_data(stores)
    val = data.split_indices("val")
    # The fixture has no clinical target labels: mark some validation ECGs as OMI positives.
    omi = task_index("omi")
    marked = data.labels.copy()
    marked[val[[1, 7, 20, 31]], omi] = 1.0
    marked[val[[2, 3]], omi] = 0.0
    data.labels = marked
    assert target_positive(data, val).nonzero()[0].tolist() == [1, 7, 20, 31]
    cfg = train_image.resolve_config({"limit_val": 10})
    rows = train_image.validation_rows(data, cfg)
    assert len(rows) == 10 and set(val[[1, 7, 20, 31]]) <= set(rows) and np.all(np.diff(rows) > 0)
    assert rows.tolist() == train_image.validation_rows(data, cfg).tolist()
    # Switched off, or with no limit, it is the plain subset or the whole split.
    plain = train_image.validation_rows(data, train_image.resolve_config({"limit_val": 10, "val_keep_positives": False}))
    assert plain.tolist() == limit_rows(val, 10).tolist()
    assert train_image.validation_rows(data, train_image.resolve_config({"limit_val": None})).tolist() == val.tolist()
    # A tiny limit (smoke runs): positives alone would fill the subset, so it is a plain sample.
    assert train_image.validation_rows(data, train_image.resolve_config({"limit_val": 6})).tolist() == limit_rows(val, 6).tolist()


def test_teacher_loading_logs_coverage_and_applies_kd_home_only(stores, tmp_path):
    data = load_data(stores)
    lvh, afib = task_index("lvh"), task_index("afib_flutter")
    teacher = np.full((len(data), len(TASK_KEYS)), NAN, dtype=np.float32)
    teacher[:, lvh], teacher[:, afib] = 1.0, -1.0  # the teacher predicts afib_flutter everywhere, also for store "sb"
    mask = np.zeros(len(TASK_KEYS), dtype=bool)
    mask[[lvh, afib]] = True
    path = tmp_path / "teacher.npz"
    save_teacher_logits(path, data.index["ecg_uid"].tolist(), teacher, TASK_KEYS, mask)
    trainable = np.array(data.trainable_mask(5, 5), dtype=bool)
    lines: list[str] = []

    cfg = train_image.resolve_config({"teacher_logits": str(path), "teacher_min_coverage": 0.99})
    logits, kd_tasks = train_image._load_teacher(cfg, data, trainable, lines.append)
    assert kd_tasks.sum() == 2 and np.isfinite(logits[:, afib]).all()
    assert any("distilling 2 tasks, 100.0% of all ECGs have teacher predictions" in line for line in lines)
    assert any("teacher predictions per dataset: sa 100 of 100 (100.0%), sb 60 of 60 (100.0%)" in line for line in lines)

    # afib_flutter has positive train labels in "sa" only: its teacher values on "sb" are dropped.
    # lvh has positives in both stores and keeps everything. Hard labels are not touched.
    lines.clear()
    cfg = train_image.resolve_config({"teacher_logits": str(path), "kd_home_only": ["afib_flutter", "lvh", "omi"]})
    logits, kd_tasks = train_image._load_teacher(cfg, data, trainable, lines.append)
    is_sb = data.index["dataset"].to_numpy() == "sb"
    assert np.isnan(logits[is_sb, afib]).all() and np.isfinite(logits[~is_sb, afib]).all() and np.isfinite(logits[:, lvh]).all()
    assert any("kd_home_only: afib_flutter is distilled only on ECGs of sa" in line and "100 teacher values kept, 60 on other datasets not used" in line for line in lines)
    assert any("kd_home_only: lvh is distilled only on ECGs of sa, sb" in line and "160 teacher values kept, 0 on other" in line for line in lines)
    assert any("kd_home_only: omi is not distilled at all" in line for line in lines)

    # A teacher that misses a store stops the run when full coverage is required.
    save_teacher_logits(path, data.index["ecg_uid"].tolist()[:100], teacher[:100], TASK_KEYS, mask)
    with pytest.raises(ValueError, match="cover too few ECGs of \\['sb'\\]"):
        train_image._load_teacher(train_image.resolve_config({"teacher_logits": str(path), "teacher_min_coverage": 0.99}), data, trainable, lines.append)
    # No teacher configured: said once in the log, nothing distilled.
    lines.clear()
    assert train_image._load_teacher(train_image.resolve_config({"teacher_logits": None}), data, trainable, lines.append)[0] is None
    assert any("no teacher" in line for line in lines)


def test_export_falls_back_to_the_dynamo_exporter_and_rejects_a_wrong_graph(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ECGImageModel(TINY_BACKBONE, n_tasks=4).eval()
    spec = PreprocessSpec(height=64, width=96)
    images = np.random.default_rng(0).normal(size=(3, 1, 64, 96)).astype(np.float32)

    path = tmp_path / "legacy.onnx"
    assert export.export_onnx(model, spec, path) == "torchscript"
    check = export.check_onnx(model, path, images, n_tasks=4)
    assert check["max_abs_diff"] < 1e-4 and check["opset"] == 17 and check["n_images"] == 3

    # A different model behind the same interface must be caught by the comparison.
    other = ECGImageModel(TINY_BACKBONE, n_tasks=4).eval()
    with pytest.raises(RuntimeError, match="differs from PyTorch"):
        export.check_onnx(other, path, images, n_tasks=4)

    # If the TorchScript exporter is gone (a future PyTorch), the dynamo exporter takes over.
    real_export = torch.onnx.export

    def no_torchscript(*args, **kwargs):
        if kwargs.get("dynamo") is False:
            raise RuntimeError("TorchScript exporter removed")
        return real_export(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", no_torchscript)
    path2 = tmp_path / "dynamo.onnx"
    assert export.export_onnx(model, spec, path2) == "dynamo"
    check2 = export.check_onnx(model, path2, images, n_tasks=4)
    assert check2["max_abs_diff"] < 1e-4 and check2["opset"] >= 18
    assert not list(tmp_path.glob("*.data"))  # weights are inside the single .onnx file


# ---- scripts/fetch_pretrained.py (no network) -------------------------------------------------


@pytest.fixture(scope="module")
def fetch_pretrained():
    spec = importlib.util.spec_from_file_location("fetch_pretrained", ROOT / "scripts" / "fetch_pretrained.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is created
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def test_fetch_pretrained_resolves_only_hashed_apache_github_releases(fetch_pretrained):
    source = fetch_pretrained.resolve_source("convnext_atto")
    assert source.model == "convnext_atto.d2_in1k" and source.file_name == "convnext_atto_d2-01bb0f51.pth"
    assert source.sha256_prefix == "01bb0f51" and source.url.startswith("https://github.com/")
    # The default convnext_nano weights live on the Hugging Face hub only; another tag has a release file.
    assert fetch_pretrained.resolve_source("convnext_nano").model == "convnext_nano.d1h_in1k"
    with pytest.raises(ValueError, match="no apache-2.0 weights"):
        fetch_pretrained.resolve_source("resnet18.tv_in1k")  # BSD weights on download.pytorch.org
    with pytest.raises(ValueError, match="unknown timm model"):
        fetch_pretrained.resolve_source("not_a_model")


def test_fetch_pretrained_converts_legacy_files_and_refuses_code(fetch_pretrained, tmp_path):
    torch.manual_seed(0)
    state = {"conv.weight": torch.randn(4, 3, 3, 3), "bn.num_batches_tracked": torch.tensor(7)}
    legacy = tmp_path / "weights-00000000.pth"
    torch.save(state, legacy, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(legacy, weights_only=True)  # why the conversion exists: PyTorch refuses this format

    n, how = fetch_pretrained.convert(legacy, tmp_path / "weights.safe.pth")
    assert n == 2 and "allowlist" in how
    converted = torch.load(tmp_path / "weights.safe.pth", weights_only=True)
    assert list(converted) == list(state) and all(torch.equal(converted[k], state[k]) for k in state)
    assert fetch_pretrained.sha256_of(legacy) == hashlib.sha256(legacy.read_bytes()).hexdigest()

    # A pickle that would run code on a plain torch.load is refused, and the code does not run.
    marker = tmp_path / "executed"

    class Evil:
        def __reduce__(self):
            return (os.mkdir, (str(marker),))

    for name, zip_format in (("evil_legacy.pth", False), ("evil_zip.pth", True)):
        torch.save({"w": torch.zeros(1), "x": Evil()}, tmp_path / name, _use_new_zipfile_serialization=zip_format)
        with pytest.raises(pickle.UnpicklingError):
            fetch_pretrained.convert(tmp_path / name, tmp_path / "evil.safe.pth")
        assert not marker.exists() and not (tmp_path / "evil.safe.pth").exists()

    # Not a flat tensor dict: refused as well.
    torch.save({"w": torch.zeros(1), "epoch": 3}, tmp_path / "mixed.pth")
    with pytest.raises(ValueError, match="not a tensor"):
        fetch_pretrained.convert(tmp_path / "mixed.pth", tmp_path / "mixed.safe.pth")
