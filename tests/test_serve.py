"""Tests for the inference server (ecgai.serve) against a generated dummy model."""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ecgai.meta import ModelMeta
from ecgai.preprocess import PreprocessSpec, preprocess_bytes
from ecgai.serve import create_app
from ecgai.serve.app import MAX_PIXELS, MAX_UPLOAD_BYTES, fnv1a_32
from ecgai.tasks import TASK_KEYS, get_task

ROOT = Path(__file__).resolve().parents[1]


def _load_dummy_builder():
    spec = importlib.util.spec_from_file_location("make_dummy_model", ROOT / "scripts" / "make_dummy_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ecg_like(width: int = 640, height: int = 480, seed: int = 0) -> np.ndarray:
    """RGB uint8 [height, width, 3]: a pink grid with a dark trace, enough structure to resize."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 255, np.uint8)
    img[::20, :] = (240, 180, 180)
    img[:, ::20] = (240, 180, 180)
    x = np.arange(width)
    y = (height / 2 + height / 4 * np.sin(x / 15.0) + rng.normal(0, 2, width)).astype(int).clip(0, height - 1)
    img[y, x] = (20, 20, 30)
    return img


def _encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("model")
    _load_dummy_builder().build_dummy(out)
    return out


@pytest.fixture(scope="module")
def web_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("web")
    (out / "index.html").write_text("<!doctype html><title>test app</title>")
    (out / "app.js").write_text("export const x = 1;\n")
    (out / "tests").mkdir()
    (out / "tests" / "secret.txt").write_text("development file")
    (out / "README.md").write_text("developer notes")
    return out


@pytest.fixture(scope="module")
def client(model_dir, web_dir) -> TestClient:
    return TestClient(create_app(model_dir=model_dir, web_dir=web_dir))


@pytest.fixture(scope="module")
def meta(model_dir) -> ModelMeta:
    return ModelMeta.load(model_dir / "model_meta.json")


def _predict(client: TestClient, data: bytes, name: str = "ecg.png", mime: str = "image/png", debug: bool = False):
    return client.post("/api/predict" + ("?debug=1" if debug else ""), files={"image": (name, data, mime)})


# ---- dummy model ------------------------------------------------------------------------


def test_dummy_model_follows_the_contract(model_dir, meta):
    assert meta.model_name == "dummy-untrained"
    assert [t.key for t in meta.tasks] == list(TASK_KEYS)
    assert meta.spec == PreprocessSpec()  # default 320 x 448
    trained = [t for t in meta.tasks if t.trained]
    untrained = [t for t in meta.tasks if not t.trained]
    assert trained and untrained
    # every UI state is present
    assert any(t.thresholds is None for t in trained)
    assert any(t.metrics is None for t in trained)
    assert any(t.thresholds and t.thresholds["sens90"]["threshold"] > t.thresholds["spec90"]["threshold"] for t in trained)
    assert any(t.metrics and "auroc_lo" not in next(iter(t.metrics.values())) for t in trained)
    assert all(t.train_sources for t in trained)
    assert {t.group for t in untrained} >= {"target", "finding"}
    assert {d["key"] for d in meta.datasets} >= {s for t in trained for s in t.train_sources}

    model = onnx.load(model_dir / "model.onnx")
    assert model.opset_import[0].version >= 17
    session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    (inp,) = session.get_inputs()
    (out,) = session.get_outputs()
    assert inp.name == "image" and inp.type == "tensor(float)" and inp.shape[1:] == [1, 320, 448]
    assert out.name == "logits" and out.shape[1] == len(TASK_KEYS)
    assert isinstance(inp.shape[0], str) and isinstance(out.shape[0], str)  # dynamic batch axis
    y = session.run(None, {"image": np.random.default_rng(0).normal(size=(3, 1, 320, 448)).astype(np.float32)})[0]
    assert y.shape == (3, len(TASK_KEYS)) and y.dtype == np.float32 and np.isfinite(y).all()


def test_dummy_model_is_deterministic(model_dir, tmp_path):
    _load_dummy_builder().build_dummy(tmp_path)
    for name in ("model.onnx", "model_meta.json"):
        assert (tmp_path / name).read_bytes() == (model_dir / name).read_bytes()


# ---- basic endpoints --------------------------------------------------------------------


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "dummy-untrained"}


def test_meta_returns_the_file_content(client, model_dir):
    r = client.get("/api/meta")
    assert r.status_code == 200
    assert r.json() == json.loads((model_dir / "model_meta.json").read_text())


def test_static_app_and_model_files(client, model_dir):
    r = client.get("/")
    assert r.status_code == 200 and "test app" in r.text and r.headers["content-type"].startswith("text/html")
    r = client.get("/app.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    r = client.get("/model/model.onnx")
    assert r.status_code == 200 and r.content == (model_dir / "model.onnx").read_bytes()
    assert client.get("/model/model_meta.json").json()["model_name"] == "dummy-untrained"
    # development files inside the web folder are not served
    assert client.get("/tests/secret.txt").status_code == 404
    assert client.get("/README.md").status_code == 404
    assert client.get("/missing.html").status_code == 404


def test_security_headers_and_no_cors_by_default(client):
    r = client.get("/", headers={"Origin": "https://elsewhere.example"})
    assert "access-control-allow-origin" not in r.headers
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cross-origin-opener-policy"] == "same-origin"
    assert r.headers["cross-origin-embedder-policy"] == "require-corp"
    r = client.options("/api/predict", headers={"Origin": "https://elsewhere.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_only_for_configured_origins(model_dir):
    c = TestClient(create_app(model_dir=model_dir, web_dir=None, cors_origins=["https://app.example"]))
    assert c.get("/api/health", headers={"Origin": "https://app.example"}).headers["access-control-allow-origin"] == "https://app.example"
    assert "access-control-allow-origin" not in c.get("/api/health", headers={"Origin": "https://elsewhere.example"}).headers
    assert c.get("/").status_code == 404  # web_dir=None serves the API only


def test_missing_model_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_dummy_model"):
        create_app(model_dir=tmp_path, web_dir=None)


def test_model_with_external_data_fails_at_startup(model_dir, tmp_path):
    """The browser downloads model.onnx alone, so weights in a side file must be refused."""
    onnx.save(
        onnx.load(model_dir / "model.onnx"),
        tmp_path / "model.onnx",
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    (tmp_path / "model_meta.json").write_bytes((model_dir / "model_meta.json").read_bytes())
    assert (tmp_path / "model.onnx.data").is_file()
    with pytest.raises(ValueError, match="single file"):
        create_app(model_dir=tmp_path, web_dir=None)


def test_model_and_metadata_must_agree(model_dir, tmp_path):
    (tmp_path / "model.onnx").write_bytes((model_dir / "model.onnx").read_bytes())
    meta = json.loads((model_dir / "model_meta.json").read_text())
    meta["tasks"] = meta["tasks"][:-1]
    (tmp_path / "model_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        create_app(model_dir=tmp_path, web_dir=None)


def test_only_the_two_model_files_are_served(model_dir, tmp_path):
    for name in ("model.onnx", "model_meta.json"):
        (tmp_path / name).write_bytes((model_dir / name).read_bytes())
    (tmp_path / "checkpoint.pt").write_bytes(b"training artifact")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "model.onnx").write_bytes(b"x")
    c = TestClient(create_app(model_dir=tmp_path, web_dir=None))
    assert c.get("/model/model.onnx").status_code == 200
    assert c.get("/model/model_meta.json").status_code == 200
    assert c.get("/model/checkpoint.pt").status_code == 404
    assert c.get("/model/sub/model.onnx").status_code == 404
    assert c.get("/model/").status_code == 404


# ---- predict ----------------------------------------------------------------------------


def test_predict_png_matches_direct_inference(client, meta, model_dir):
    data = _encode(Image.fromarray(_ecg_like()), "PNG")
    r = _predict(client, data, debug=True)
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-store"
    body = r.json()
    debug = body.pop("debug")

    x = preprocess_bytes(data, meta.spec)
    session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    logits = session.run(None, {"image": x})[0][0]
    assert body == json.loads(json.dumps(meta.predict_response(logits)))
    np.testing.assert_allclose(debug["logits"], logits, rtol=0, atol=1e-6)
    assert debug["input_shape"] == [1, 1, 320, 448]
    assert debug["input_mean"] == pytest.approx(float(x.astype(np.float64).mean()), abs=1e-12)
    assert debug["input_checksum"] == pytest.approx(float(x.astype(np.float64).sum()), abs=1e-9)
    gray = np.rint((x.astype(np.float64) * meta.spec.std + meta.spec.mean) * 255).astype(np.uint8)
    assert debug["input_hash"] == fnv1a_32(gray.tobytes())


def test_predict_response_shape(client, meta):
    body = _predict(client, _encode(Image.fromarray(_ecg_like()), "PNG")).json()
    assert set(body) == {"model", "predictions", "unavailable", "disclaimer"}  # no debug unless asked
    assert body["model"]["name"] == "dummy-untrained"
    assert body["disclaimer"] == meta.disclaimer
    shown = [p["key"] for p in body["predictions"]]
    missing = [u["key"] for u in body["unavailable"]]
    assert shown == [t.key for t in meta.tasks if t.trained and t.group != "aux"]
    assert missing == [t.key for t in meta.tasks if not t.trained and t.group != "aux"]
    assert not any(get_task(k).group == "aux" for k in shown + missing)
    for p in body["predictions"]:
        assert 0.0 <= p["probability"] <= 1.0
        assert p["band"] in (None, "low", "intermediate", "high")
        assert (p["band"] is None) == (p["thresholds"] is None)


def test_predict_jpeg(client, meta):
    data = _encode(Image.fromarray(_ecg_like(800, 600, seed=1)), "JPEG", quality=85)
    r = _predict(client, data, "ecg.jpg", "image/jpeg", debug=True)
    assert r.status_code == 200
    x = preprocess_bytes(data, meta.spec)
    assert r.json()["debug"]["input_checksum"] == pytest.approx(float(x.astype(np.float64).sum()), abs=1e-9)


@pytest.mark.parametrize("fmt,kwargs", [("WEBP", {"lossless": True}), ("GIF", {}), ("BMP", {})])
def test_predict_other_formats(client, fmt, kwargs):
    r = _predict(client, _encode(Image.fromarray(_ecg_like(320, 240)), fmt, **kwargs), f"ecg.{fmt.lower()}", "application/octet-stream")
    assert r.status_code == 200 and len(r.json()["predictions"]) > 0


def test_rgba_is_composited_on_white(client):
    rgb = _ecg_like(400, 300)
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    # Make the white background fully transparent with an arbitrary hidden color underneath.
    background = (rgb == 255).all(axis=-1)
    rgba[background] = (0, 90, 200, 0)
    opaque = _predict(client, _encode(Image.fromarray(rgb), "PNG"), debug=True).json()["debug"]
    transparent = _predict(client, _encode(Image.fromarray(rgba, "RGBA"), "PNG"), debug=True).json()["debug"]
    assert transparent["input_hash"] == opaque["input_hash"]
    assert transparent["logits"] == opaque["logits"]


def test_palette_images(client):
    rgb = Image.fromarray(_ecg_like(400, 300))
    pal = rgb.quantize(colors=8, dither=Image.Dither.NONE)
    assert pal.mode == "P"
    expected = _predict(client, _encode(pal.convert("RGB"), "PNG"), debug=True).json()["debug"]
    got = _predict(client, _encode(pal, "PNG"), debug=True)
    assert got.status_code == 200
    assert got.json()["debug"]["input_hash"] == expected["input_hash"]
    # Palette entry marked transparent: that color is replaced by white.
    index = int(np.bincount(np.asarray(pal).ravel()).argmax())
    with_trns = _predict(client, _encode(pal, "PNG", transparency=index), debug=True)
    assert with_trns.status_code == 200
    reference = np.asarray(pal.convert("RGB")).copy()
    reference[np.asarray(pal) == index] = 255
    expected_white = _predict(client, _encode(Image.fromarray(reference), "PNG"), debug=True).json()["debug"]
    assert with_trns.json()["debug"]["input_hash"] == expected_white["input_hash"]


def test_exif_orientation_is_applied(client):
    upright = Image.fromarray(_ecg_like(400, 300))
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated; viewers turn it 90 degrees clockwise
    stored = upright.rotate(90, expand=True)
    a = _predict(client, _encode(stored, "PNG", exif=exif), debug=True).json()["debug"]
    b = _predict(client, _encode(upright, "PNG"), debug=True).json()["debug"]
    assert a["input_hash"] == b["input_hash"]


def test_grayscale_and_tiny_images(client):
    assert _predict(client, _encode(Image.fromarray(_ecg_like()).convert("L"), "PNG")).status_code == 200
    assert _predict(client, _encode(Image.new("RGB", (1, 1), (10, 20, 30)), "PNG")).status_code == 200
    assert _predict(client, _encode(Image.new("L", (3000, 2), 128), "PNG")).status_code == 200


# ---- bad input --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [b"this is not an image", b"", b"%PDF-1.7 fake", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, b"<svg xmlns='http://www.w3.org/2000/svg'/>"],
    ids=["text", "empty", "pdf", "broken-png", "svg"],
)
def test_non_image_upload_is_rejected(client, data):
    r = _predict(client, data, "file.bin", "application/octet-stream")
    assert r.status_code == 400
    assert isinstance(r.json()["detail"], str) and r.json()["detail"]


def test_unsupported_image_format_is_rejected(client):
    r = _predict(client, _encode(Image.fromarray(_ecg_like(64, 48)), "TIFF"), "ecg.tiff", "image/tiff")
    assert r.status_code == 400 and "supported image" in r.json()["detail"]


def test_truncated_image_is_rejected(client):
    data = _encode(Image.fromarray(_ecg_like()), "PNG")
    r = _predict(client, data[: len(data) // 2])
    assert r.status_code == 400 and "decoded" in r.json()["detail"]


def test_wrong_field_or_content_type(client):
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")
    r = client.post("/api/predict", files={"file": ("ecg.png", data, "image/png")})
    assert r.status_code == 400 and '"image"' in r.json()["detail"]
    r = client.post("/api/predict", data={"image": "a text field, not a file"}, files={"other": ("x.png", data, "image/png")})
    assert r.status_code == 400
    r = client.post("/api/predict", content=data, headers={"content-type": "image/png"})
    assert r.status_code == 400 and "multipart" in r.json()["detail"]
    assert client.get("/api/predict").status_code in (404, 405)  # predictions are POST only


def test_oversize_upload_is_rejected(client):
    assert MAX_UPLOAD_BYTES == 15 * 1024 * 1024
    data = b"\x89PNG\r\n\x1a\n" + b"\x00" * (MAX_UPLOAD_BYTES + 1 - 8)
    r = _predict(client, data)
    assert r.status_code == 413 and "15 MB" in r.json()["detail"]


def test_oversize_upload_without_content_length_is_cut_off(client):
    """A chunked body carries no Content-Length, so the limit must hold while streaming."""
    boundary = "testboundary"
    head = f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="big.png"\r\nContent-Type: image/png\r\n\r\n'.encode()
    sent = {"bytes": 0}

    def body():
        yield head
        chunk = b"\x00" * (1024 * 1024)
        for _ in range(64):  # 64 MB if nobody stops reading
            sent["bytes"] += len(chunk)
            yield chunk
        yield f"\r\n--{boundary}--\r\n".encode()

    r = client.post("/api/predict", content=body(), headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413


def test_upload_at_the_limit_reaches_the_decoder(client):
    """Exactly 15 MB passes the size check (and then fails as a non-image, with 400 not 413)."""
    r = _predict(client, b"\x00" * MAX_UPLOAD_BYTES)
    assert r.status_code == 400


def test_decompression_bomb_is_rejected_before_decoding(client):
    side = int(MAX_PIXELS**0.5) + 200  # just over 60 megapixels, a few kilobytes as a 1-bit PNG
    data = _encode(Image.new("1", (side, side), 1), "PNG")
    assert len(data) < 200_000
    r = _predict(client, data)
    assert r.status_code == 400 and "megapixels" in r.json()["detail"]
    # far beyond PIL's own limit as well
    huge = _encode(Image.new("1", (20000, 20000), 1), "PNG")
    r = _predict(client, huge)
    assert r.status_code == 400 and "megapixels" in r.json()["detail"]


def test_uploads_are_not_written_to_disk(client, monkeypatch, tmp_path):
    """A file larger than Starlette's default 1 MB spool limit must still stay in memory."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    rolled = []
    original = tempfile.SpooledTemporaryFile.rollover

    def spy(self):
        rolled.append(True)
        return original(self)

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", spy)
    rng = np.random.default_rng(0)
    noisy = Image.fromarray(rng.integers(0, 256, size=(900, 1200, 3), dtype=np.uint8))
    data = _encode(noisy, "PNG")
    assert len(data) > 2 * 1024 * 1024
    assert _predict(client, data).status_code == 200
    assert not rolled
    assert list(tmp_path.iterdir()) == []


# ---- deployment -------------------------------------------------------------------------


def test_server_imports_without_training_dependencies():
    """The container installs only onnxruntime and friends: importing the server must not pull torch."""
    code = (
        "import sys, ecgai.serve, ecgai.serve.__main__\n"
        "heavy = [m for m in ('torch', 'timm', 'torchvision', 'pandas', 'scipy', 'sklearn', 'wfdb') if m in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""


def test_shipped_web_model_is_loadable_if_present():
    """web/model is what the browser and the default server use; when present it must be consistent."""
    model_dir = ROOT / "web" / "model"
    if not (model_dir / "model.onnx").is_file():
        pytest.skip("web/model/model.onnx not generated yet")
    external = [
        t.name
        for t in onnx.load(model_dir / "model.onnx", load_external_data=False).graph.initializer
        if t.data_location == onnx.TensorProto.EXTERNAL
    ]
    assert not external, f"model.onnx must be a single file, but {len(external)} tensors are in an external data file"
    app = create_app(model_dir=model_dir, web_dir=ROOT / "web" if (ROOT / "web" / "index.html").is_file() else None)
    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    r = _predict(c, _encode(Image.fromarray(_ecg_like()), "PNG"))
    assert r.status_code == 200
