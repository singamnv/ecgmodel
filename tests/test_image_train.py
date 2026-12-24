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
from ecgai.meta import INPUT_NAME, OUTPUT_NAME, ModelMeta
from ecgai.models.image_model import ECGImageModel, count_parameters
from ecgai.preprocess import PreprocessSpec, preprocess
from ecgai.render import render_training_image
from ecgai.tasks import TASK_KEYS, task_index
from ecgai.train import evaluate, export, train_image
from ecgai.train.common import load_checkpoint, load_config, load_data, save_teacher_logits
from ecgai.train.dataset import (
    EVAL_SEED,
    ECGImageDataset,
    draw_epoch_rows,
    ecg_keys,
    limit_rows,
    make_loader,
    occurrence_index,
    sampled_prevalence,
    sampling_weights,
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
    image, labels, t, row = ds[0]
    assert image.shape == (1, 96, 128) and image.dtype == torch.float32 and row == 5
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
    expected = render_training_image(data.signal_mv(10), np.random.default_rng([3, 1, key, 2]), "train")
    np.testing.assert_array_equal(e1.render(3), expected)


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
    steps_per_epoch, total, warmup = train_image.plan_steps(cfg, n_train=17418)
    assert steps_per_epoch == cfg["samples_per_epoch"] // cfg["batch_size"] and total == steps_per_epoch * cfg["epochs"]
    assert 0 < warmup < total / 10


def test_config_checks_and_step_plan():
    with pytest.raises(ValueError, match="unknown config keys"):
        train_image.resolve_config({"lerning_rate": 1e-3})
    with pytest.raises(ValueError, match="val_profile"):
        train_image.resolve_config({"val_profile": "photo"})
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
        f"teacher_logits: {tmp_path / 'teacher.npz'}\nkd_weight: 0.5\n"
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
    assert "epoch 1 step 4/8" in (out_a / "train.log").read_text()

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

    # ---- evaluate
    metrics_path = tmp_path / "metrics_test.json"
    evaluate.main(
        ["--checkpoint", str(out_a / "best.pt"), "--split", "test", "--profiles", "clean", "eval_photo", "--out", str(metrics_path), "--num-workers", "0", "--n-boot", "20"]
    )
    metrics = _strict_json(metrics_path)
    assert metrics["split"] == "test" and metrics["n_ecgs"] == 32 and set(metrics["profiles"]) == {"clean", "eval_photo"}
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
    export.main(["--checkpoint", str(out_a / "best.pt"), "--out", str(out_model), "--name", "tiny-test", "--num-workers", "0", "--n-boot", "20"])
    assert sorted(p.name for p in out_model.iterdir()) == ["export_report.json", "model.onnx", "model_meta.json"]
    _strict_json(out_model / "model_meta.json")
    meta = ModelMeta.load(out_model / "model_meta.json")
    assert meta.model_name == "tiny-test" and meta.backbone == TINY_BACKBONE and meta.spec == SMALL
    assert [t.key for t in meta.tasks] == list(TASK_KEYS)
    assert {t.key for t in meta.tasks if t.trained} == {"lvh", "afib_flutter"}
    by_key = {t.key: t for t in meta.tasks}
    lvh_meta, omi_meta = by_key["lvh"], by_key["omi"]
    assert lvh_meta.calibration["a"] > 0 and math.isfinite(lvh_meta.calibration["b"])
    assert set(lvh_meta.metrics) == {"test_clean", "test_photo"}
    assert set(lvh_meta.metrics["test_clean"]) == {"auroc", "auroc_lo", "auroc_hi", "auprc", "n", "n_pos"}
    assert lvh_meta.metrics["test_clean"] == lvh_clean  # the same numbers the evaluate CLI reports
    assert set(lvh_meta.thresholds) == {"sens90", "spec90"} and lvh_meta.thresholds["sens90"]["sensitivity"] >= 0.9
    assert lvh_meta.train_sources == ["sa", "sb"] and by_key["afib_flutter"].train_sources == ["sa"]
    assert not omi_meta.trained and omi_meta.calibration is None and omi_meta.metrics is None and omi_meta.train_sources == []
    assert [(d["key"], d["n_train"]) for d in meta.datasets] == [("sa", 60), ("sb", 36)]
    assert "No real photographed" in meta.notes

    report = _strict_json(out_model / "export_report.json")
    assert report["onnx"]["max_abs_diff"] < 1e-3 and report["onnx"]["opset"] >= 17 and report["n_val"] == 32 and report["n_test"] == 32
    assert set(report["calibration"]) == {"lvh", "afib_flutter"} and set(report["val"]) == {"val_clean", "val_photo"}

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
    assert all(0.0 <= p["probability"] <= 1.0 and p["band"] in ("low", "intermediate", "high") for p in response["predictions"])
    probabilities = np.stack([meta.probabilities(row) for row in onnx_logits])
    positive = data.labels[test_rows[:3], lvh] == 1.0
    assert positive.any() and not positive.all()
    assert probabilities[positive, lvh].min() > probabilities[~positive, lvh].max()
    assert np.isfinite(probabilities[:, afib]).all() and np.isnan(probabilities[:, task_index("omi")]).all()


def _strict_json_line(line):
    assert "NaN" not in line and "Infinity" not in line
    return json.loads(line)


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
