"""Tests for the inference server (ecgai.serve) against a generated dummy model."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import re
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import httpx
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import ecgai.serve.app as serve_app
from ecgai.meta import APPLIES_NOTE, RHYTHM_GATE_TASKS, SCHEMA_VERSION, SINUS_ONLY_TASKS, ModelMeta, risk_band, sinus_only_rule_fires
from ecgai.preprocess import BMP16_ERROR, PreprocessSpec, model_input_from_bytes, preprocess_bytes
from ecgai.serve import create_app
from ecgai.serve.app import BUSY_ERROR, MAX_PIXELS, MAX_UPLOAD_BYTES, NON_FINITE_ERROR, ROTATE_ERROR, fnv1a_32
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS, get_task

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


def _predict(client: TestClient, data: bytes, name: str = "ecg.png", mime: str = "image/png", debug: bool = False, rotate=None):
    params = {}
    if debug:
        params["debug"] = 1
    if rotate is not None:
        params["rotate"] = rotate
    return client.post("/api/predict", params=params, files={"image": (name, data, mime)})


def _raw_get(app, raw_path: str, method: str = "GET") -> tuple[int, bytes]:
    """Send one request with the path exactly as given and return (status, body).

    Test clients tidy a URL before sending it (they resolve "/./" and "/../" and merge slashes).
    A real client does not have to, so the tests for odd spellings build the request by hand.
    """
    path = raw_path.split("?", 1)[0]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": httpx.URL("http://x" + path).path if "%" in path else path,  # servers hand the app the decoded path
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    sent: list[dict] = []

    async def run() -> None:
        answered = asyncio.Event()
        waiting = [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            if waiting:
                return waiting.pop()
            await answered.wait()  # like a server: nothing more arrives until the client goes away
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                answered.set()

        await app(scope, receive, send)

    asyncio.run(run())
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body


# ---- dummy model ------------------------------------------------------------------------


def test_dummy_model_follows_the_contract(model_dir, meta):
    assert meta.model_name == "dummy-untrained"
    assert [t.key for t in meta.tasks] == list(TASK_KEYS)
    assert meta.spec == PreprocessSpec()  # default 320 x 448
    assert json.loads((model_dir / "model_meta.json").read_text())["schema_version"] == SCHEMA_VERSION == 2
    assert len(meta.tasks) == 25
    trained = [t for t in meta.tasks if t.trained]
    untrained = [t for t in meta.tasks if not t.trained]
    assert trained and untrained
    # every UI state is present
    shown = [t for t in trained if t.group != "aux"]
    assert any(t.thresholds is None for t in shown)
    assert any(t.metrics is None for t in shown)
    assert any(t.thresholds and t.thresholds["sens90"]["threshold"] > t.thresholds["spec90"]["threshold"] for t in shown)
    assert any(t.metrics and "auroc_lo" not in next(iter(t.metrics.values())) for t in shown)
    assert any(t.metrics and any(m["auroc"] is None for m in t.metrics.values()) for t in shown)  # a metric that could not be computed
    assert any(t.thresholds and t.thresholds["test"] is None for t in shown)  # validation rates only
    assert any(t.thresholds and t.thresholds["test"] for t in shown)  # held-out test rates
    assert any(t.thresholds and max(t.thresholds[k]["threshold"] for k in ("sens90", "spec90")) < 0.02 for t in shown)  # "high" under 2%
    assert all(t.train_sources for t in trained)
    assert {t.group for t in untrained} >= {"target", "finding"}
    assert {d["key"] for d in meta.datasets} >= {s for t in shown for s in t.train_sources}
    # The hidden input check head learns from generated pictures, which have no dataset card.
    assert {t.key: t for t in meta.tasks}[INPUT_CHECK_TASK].train_sources == ["synthetic"]

    # Thresholds follow the shared shape, and the band counts agree with the rates next to them.
    for t in shown:
        th = t.thresholds
        if th is None:
            continue
        assert set(th) == {"sens90", "spec90", "n_pos", "n_neg", "bands", "test"}
        blocks = [th] + ([th["test"]] if th["test"] else [])
        for block in blocks:
            bands = block["bands"]
            assert set(bands) == {"low", "intermediate", "high"}
            assert sum(b["n"] for b in bands.values()) == block["n_pos"] + block["n_neg"]
            assert sum(b["n_pos"] for b in bands.values()) == block["n_pos"]
            lo, hi = sorted(("sens90", "spec90"), key=lambda k: th[k]["threshold"])
            # sensitivity at the lower cut = share of positives that are not in the low band
            assert 1 - bands["low"]["n_pos"] / block["n_pos"] == pytest.approx(block[lo]["sensitivity"], abs=0.01)
            # specificity at the upper cut = share of negatives that are not in the high band
            high_neg = bands["high"]["n"] - bands["high"]["n_pos"]
            assert 1 - high_neg / block["n_neg"] == pytest.approx(block[hi]["specificity"], abs=0.01)
        assert th["sens90"]["sensitivity"] >= 0.9 and th["spec90"]["specificity"] >= 0.9
        assert th["n_pos"] >= 20 and th["n_neg"] >= 20  # the exporter writes no thresholds below that

    # The input check: a trained hidden head plus its block.
    check = meta.input_check
    assert check["task"] == INPUT_CHECK_TASK and 0 < check["threshold"] < 1
    assert set(check) == {"task", "threshold", "ecg_pass_rate", "non_ecg_reject_rate", "n_ecg", "n_non_ecg"}
    head = next(t for t in meta.tasks if t.key == INPUT_CHECK_TASK)
    assert head.trained and head.group == "aux" and head.thresholds is None
    assert "brightness" in meta.notes and "does not recognise ECGs" in meta.notes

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


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_metadata_with_a_number_that_is_not_finite_fails_at_startup(model_dir, tmp_path, literal):
    """NaN and Infinity are not JSON. A browser cannot read such a file, so the server must not start with it."""
    (tmp_path / "model.onnx").write_bytes((model_dir / "model.onnx").read_bytes())
    text = (model_dir / "model_meta.json").read_text()
    meta = json.loads(text)
    key = next(t["key"] for t in meta["tasks"] if t["metrics"])
    # In a place no other check looks at (a metric), written the way json.dumps would write it.
    task = next(t for t in meta["tasks"] if t["key"] == key)
    condition = next(iter(task["metrics"]))
    task["metrics"][condition]["auroc"] = "@@"
    changed = json.dumps(meta, indent=2).replace('"@@"', literal)
    assert literal in changed
    (tmp_path / "model_meta.json").write_text(changed)
    with pytest.raises(ValueError, match="every number must be finite") as err:
        create_app(model_dir=tmp_path, web_dir=None)
    assert "model_meta.json" in str(err.value)  # the message names the file
    # The unchanged file is fine.
    (tmp_path / "model_meta.json").write_text(text)
    assert TestClient(create_app(model_dir=tmp_path, web_dir=None)).get("/api/health").status_code == 200


def test_metadata_with_an_unknown_key_fails_at_startup_with_a_clear_error(model_dir, tmp_path):
    (tmp_path / "model.onnx").write_bytes((model_dir / "model.onnx").read_bytes())
    meta = json.loads((model_dir / "model_meta.json").read_text())
    meta["tasks"][0]["threshold"] = 0.5  # a misspelt "thresholds"
    (tmp_path / "model_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r"tasks\[0\]: unknown key 'threshold'"):
        create_app(model_dir=tmp_path, web_dir=None)


def test_web_directory_must_not_be_the_model_directory_or_inside_it(model_dir, tmp_path):
    """Nothing but the two model files is served from the model directory, so such a setup could not show the app."""
    for name in ("model.onnx", "model_meta.json"):
        (tmp_path / name).write_bytes((model_dir / name).read_bytes())
    (tmp_path / "index.html").write_text("<!doctype html><title>test app</title>")
    with pytest.raises(ValueError, match="is the model directory .* or lies inside it"):
        create_app(model_dir=tmp_path, web_dir=tmp_path)
    inside = tmp_path / "site" / "app"
    inside.mkdir(parents=True)
    (inside / "index.html").write_text("<!doctype html><title>test app</title>")
    with pytest.raises(ValueError, match="is the model directory .* or lies inside it"):
        create_app(model_dir=tmp_path, web_dir=inside)
    # The same folder under another spelling, and through a link.
    with pytest.raises(ValueError, match="lies inside it"):
        create_app(model_dir=tmp_path, web_dir=tmp_path / "site" / ".." / "site" / "app")
    try:
        (tmp_path.parent / f"{tmp_path.name}-link").symlink_to(inside, target_is_directory=True)
    except OSError:
        pass  # this file system does not allow links
    else:
        with pytest.raises(ValueError, match="lies inside it"):
            create_app(model_dir=tmp_path, web_dir=tmp_path.parent / f"{tmp_path.name}-link")
    # The usual layout, with the model directory inside the web directory, still works, and so
    # do two folders side by side.
    web = tmp_path / "web"
    (web / "model").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>test app</title>")
    for name in ("model.onnx", "model_meta.json"):
        (web / "model" / name).write_bytes((model_dir / name).read_bytes())
    assert TestClient(create_app(model_dir=web / "model", web_dir=web)).get("/").status_code == 200
    other = tmp_path.parent / f"{tmp_path.name}-web"
    other.mkdir()
    (other / "index.html").write_text("<!doctype html><title>test app</title>")
    assert TestClient(create_app(model_dir=tmp_path, web_dir=other)).get("/").status_code == 200


def test_model_directory_inside_the_web_directory_is_not_served_by_other_spellings(model_dir, tmp_path):
    """web/model sits inside the served folder. Only /model/<two names> may reach it, however the path is spelled."""
    web = tmp_path / "web"
    (web / "model" / "sub").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>test app</title>")
    (web / "app.js").write_text("export const x = 1;\n")
    for name in ("model.onnx", "model_meta.json"):
        (web / "model" / name).write_bytes((model_dir / name).read_bytes())
    for name in ("checkpoint.pt", "model.onnx.data", "sub/notes.txt", "index.html"):
        (web / "model" / name).write_bytes(b"training artifact, not for download")
    app = create_app(model_dir=web / "model", web_dir=web)

    assert _raw_get(app, "/model/model.onnx") == (200, (model_dir / "model.onnx").read_bytes())
    assert _raw_get(app, "/model/model_meta.json")[0] == 200
    assert _raw_get(app, "/app.js")[0] == 200  # the app itself is still served
    assert _raw_get(app, "//app.js")[0] == 200  # an odd spelling of a public file is harmless
    spellings = ("/model/{}", "//model/{}", "/./model/{}", "/x/../model/{}", "/%2Fmodel/{}", "/model//{}", "/model/./{}", "/%2e/model/{}", "/model%2F{}")
    for name in ("checkpoint.pt", "model.onnx.data", "sub/notes.txt", "index.html", ""):
        for spelling in spellings:
            status, body = _raw_get(app, spelling.format(name))
            assert status == 404 and b"training artifact" not in body, spelling.format(name)
    # The two public files are not handed out through the static file path either, so there is
    # one way to get them (the route that serves the bytes checked at startup).
    for spelling in spellings[1:-1]:
        for name in ("model.onnx", "model_meta.json"):
            assert _raw_get(app, spelling.format(name))[0] == 404, spelling.format(name)
    # "/model%2Fmodel.onnx" is the same address as "/model/model.onnx" once decoded, and gets the same bytes.
    assert _raw_get(app, "/model%2Fmodel.onnx") == (200, (model_dir / "model.onnx").read_bytes())


def test_model_directory_reached_through_a_link_is_not_served(model_dir, tmp_path):
    """A link inside the web folder that points at the model folder gives nothing away."""
    models = tmp_path / "models"
    models.mkdir()
    for name in ("model.onnx", "model_meta.json"):
        (models / name).write_bytes((model_dir / name).read_bytes())
    (models / "checkpoint.pt").write_bytes(b"training artifact, not for download")
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>test app</title>")
    try:
        (web / "files").symlink_to(models, target_is_directory=True)
    except OSError:
        pytest.skip("this file system does not allow links")
    app = create_app(model_dir=models, web_dir=web)
    assert _raw_get(app, "/model/model.onnx")[0] == 200
    for path in ("/files/checkpoint.pt", "/files/model.onnx", "//files/checkpoint.pt"):
        status, body = _raw_get(app, path)
        assert status == 404 and b"training artifact" not in body, path


def test_model_files_come_from_the_bytes_checked_at_startup(model_dir, tmp_path):
    """Replacing the files on disk while the server runs must not give the browser a mixed pair."""
    for name in ("model.onnx", "model_meta.json"):
        (tmp_path / name).write_bytes((model_dir / name).read_bytes())
    onnx_bytes = (tmp_path / "model.onnx").read_bytes()
    meta_bytes = (tmp_path / "model_meta.json").read_bytes()
    c = TestClient(create_app(model_dir=tmp_path, web_dir=None))

    # A new export lands in the folder (here: fewer tasks and other bytes) while the server keeps running.
    changed = json.loads(meta_bytes)
    changed["model_name"] = "newer-export"
    changed["tasks"] = changed["tasks"][:-1]
    (tmp_path / "model_meta.json").write_text(json.dumps(changed))
    (tmp_path / "model.onnx").write_bytes(b"not the model that was loaded")

    r = c.get("/model/model.onnx")
    assert r.status_code == 200 and r.content == onnx_bytes
    assert r.headers["content-type"] == "application/octet-stream" and int(r.headers["content-length"]) == len(onnx_bytes)
    m = c.get("/model/model_meta.json")
    assert m.status_code == 200 and m.content == meta_bytes and m.headers["content-type"].startswith("application/json")
    assert c.get("/api/meta").json() == json.loads(meta_bytes)
    assert c.get("/api/health").json()["model"] == "dummy-untrained"
    assert _predict(c, _encode(Image.fromarray(_ecg_like()), "PNG")).status_code == 200

    # The page revalidates with the ETag; unchanged bytes are not sent again.
    etag = r.headers["etag"]
    assert etag and etag != m.headers["etag"]
    assert c.get("/model/model.onnx", headers={"If-None-Match": etag}).status_code == 304
    assert c.get("/model/model.onnx", headers={"If-None-Match": '"something-else"'}).status_code == 200
    head = c.head("/model/model.onnx")
    assert head.status_code == 200 and head.content == b"" and int(head.headers["content-length"]) == len(onnx_bytes)
    assert c.post("/model/model.onnx").status_code == 405

    # A restart picks up the new files, and refuses this broken pair.
    with pytest.raises(Exception):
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
    assert body == json.loads(json.dumps(meta.predict_response(logits, blank=False)))
    assert debug["rotate"] == 0
    np.testing.assert_allclose(debug["logits"], logits, rtol=0, atol=1e-6)
    assert debug["input_shape"] == [1, 1, 320, 448]
    assert debug["input_mean"] == pytest.approx(float(x.astype(np.float64).mean()), abs=1e-12)
    assert debug["input_checksum"] == pytest.approx(float(x.astype(np.float64).sum()), abs=1e-9)
    gray = np.rint((x.astype(np.float64) * meta.spec.std + meta.spec.mean) * 255).astype(np.uint8)
    assert debug["input_hash"] == fnv1a_32(gray.tobytes())


def test_predict_response_shape(client, meta):
    body = _predict(client, _encode(Image.fromarray(_ecg_like()), "PNG")).json()
    assert list(body) == ["model", "input", "predictions", "unavailable", "disclaimer"]  # no debug unless asked
    assert set(body["input"]) == {"blank", "ecg_page", "ecg_page_probability", "usable"}
    assert body["model"]["name"] == "dummy-untrained"
    assert body["disclaimer"] == meta.disclaimer
    shown = [p["key"] for p in body["predictions"]]
    missing = [u["key"] for u in body["unavailable"]]
    assert shown == [t.key for t in meta.tasks if t.trained and t.group != "aux"]
    assert missing == [t.key for t in meta.tasks if not t.trained and t.group != "aux"]
    assert not any(get_task(k).group == "aux" for k in shown + missing)
    assert INPUT_CHECK_TASK not in shown + missing  # the hidden input check head is never listed
    for p in body["predictions"]:
        assert 0.0 <= p["probability"] <= 1.0
        assert p["band"] in (None, "low", "intermediate", "high")
        assert (p["band"] is None) == (p["thresholds"] is None)
        assert p["band"] == risk_band(p["probability"], p["thresholds"])
        # In the placeholder the AF risk heads are not trained, so every listed estimate applies.
        assert list(p) == ["key", "name", "group", "kind", "description", "probability", "band", "applies", "metrics", "thresholds", "train_sources"]
        assert p["applies"] is True


def _sinus_rule_meta(raw: dict, afib_flutter: str, paced: str) -> dict:
    """The placeholder metadata with the AF risk heads trained and the two rhythm heads set.

    raw: content of the placeholder model_meta.json. afib_flutter and paced say what the gate
    head is: "high", "intermediate" or "low" (a head with thresholds whose probability is fixed
    in that band), "no_bands" (trained, high probability, no thresholds) or "untrained".
    A gate head gets the Platt slope 0, so its probability is sigmoid(b) for every picture:
    0.993, 0.269 and 0.007 against the borrowed cuts of about 0.09 and 0.56.
    """
    meta = json.loads(json.dumps(raw))
    donor = next(t for t in raw["tasks"] if t["key"] == "paced")
    offsets = {"high": 5.0, "intermediate": -1.0, "low": -5.0, "no_bands": 5.0}
    states = {"afib_flutter": afib_flutter, "paced": paced}
    for t in meta["tasks"]:
        if t["key"] in SINUS_ONLY_TASKS:
            t.update(trained=True, calibration={"a": 1.0, "b": 0.0}, metrics=donor["metrics"], thresholds=donor["thresholds"], train_sources=donor["train_sources"])
        elif t["key"] in states and states[t["key"]] == "untrained":
            t.update(trained=False, calibration=None, metrics=None, thresholds=None, train_sources=[])
        elif t["key"] in states:
            state = states[t["key"]]
            t.update(
                trained=True,
                calibration={"a": 0.0, "b": offsets[state]},
                metrics=donor["metrics"],
                thresholds=None if state == "no_bands" else donor["thresholds"],
                train_sources=donor["train_sources"],
            )
    return meta


def test_sinus_only_constants_are_the_same_in_python_and_javascript():
    """One place per language: ecgai/meta.py and web/meta.js hold the same tasks, gates and note."""
    assert SINUS_ONLY_TASKS == ("af_risk_1y", "af_risk_5y")
    assert RHYTHM_GATE_TASKS == ("afib_flutter", "paced")
    for key in SINUS_ONLY_TASKS + RHYTHM_GATE_TASKS:
        assert key in TASK_KEYS
    js = (ROOT / "web" / "meta.js").read_text()

    def js_list(name: str) -> tuple:
        return tuple(json.loads(re.search(rf"^export const {name} = (\[[^\]]*\]);$", js, re.M).group(1)))

    assert js_list("SINUS_ONLY_TASKS") == SINUS_ONLY_TASKS
    assert js_list("RHYTHM_GATE_TASKS") == RHYTHM_GATE_TASKS
    assert json.loads(re.search(r'^export const APPLIES_NOTE = ("[^"\n]*");$', js, re.M).group(1)) == APPLIES_NOTE
    # The constants are defined once per language: no second copy of a key list in the page code.
    for name in ("app.js", "format.js"):
        text = (ROOT / "web" / name).read_text()
        assert '"af_risk_1y"' not in text and '"afib_flutter"' not in text, name
    # The page prints the note behind "Not shown." (web/app.js builds it from the constant).
    assert "`Not shown. ${APPLIES_NOTE}`" in (ROOT / "web" / "app.js").read_text()


def test_sinus_only_rule_reads_the_bands_of_the_gate_heads():
    rows = lambda afib, paced: [{"key": "afib_flutter", "band": afib}, {"key": "paced", "band": paced}, {"key": "normal_ecg", "band": "high"}]  # noqa: E731
    assert sinus_only_rule_fires(rows("high", "low")) is True
    assert sinus_only_rule_fires(rows("low", "high")) is True
    assert sinus_only_rule_fires(rows("high", "high")) is True
    assert sinus_only_rule_fires(rows("intermediate", "intermediate")) is False
    assert sinus_only_rule_fires(rows("low", None)) is False
    assert sinus_only_rule_fires(rows(None, None)) is False  # gates without thresholds never fire
    assert sinus_only_rule_fires([{"key": "normal_ecg", "band": "high"}, {"key": "af_risk_1y", "band": "high"}]) is False  # no gate head listed
    assert sinus_only_rule_fires([]) is False


@pytest.mark.parametrize(
    "afib_flutter,paced,fires",
    [
        ("high", "low", True),
        ("low", "high", True),
        ("high", "high", True),
        ("low", "low", False),
        ("intermediate", "intermediate", False),
        ("no_bands", "no_bands", False),
        ("untrained", "untrained", False),
        ("untrained", "high", True),
    ],
)
def test_predict_response_says_which_estimates_apply(model_dir, afib_flutter, paced, fires):
    """ModelMeta.predict_response: the AF risk rows do not apply when a rhythm head is in its high band."""
    raw = json.loads((model_dir / "model_meta.json").read_text())
    meta = ModelMeta.from_dict(_sinus_rule_meta(raw, afib_flutter, paced))
    rng = np.random.default_rng(3)
    for page_logit in (4.0, -4.0):  # the rule is the same for an image the input check turns away
        logits = rng.standard_normal(len(meta.tasks)).astype(np.float32) * 3
        logits[[t.key for t in meta.tasks].index(INPUT_CHECK_TASK)] = page_logit
        response = meta.predict_response(logits)
        assert response["input"]["usable"] is (page_logit > 0)
        probs = meta.probabilities(logits)
        rows = {p["key"]: p for p in response["predictions"]}
        assert set(SINUS_ONLY_TASKS) <= set(rows)
        for i, t in enumerate(meta.tasks):
            if t.key not in rows:
                continue
            p = rows[t.key]
            # Probability and band are the raw values of the model, whether the row applies or not.
            assert p["probability"] == float(probs[i]) and p["band"] == risk_band(float(probs[i]), t.thresholds)
            if fires and t.key in SINUS_ONLY_TASKS:
                assert p["applies"] is False and p["applies_note"] == APPLIES_NOTE
                assert list(p) == ["key", "name", "group", "kind", "description", "probability", "band", "applies", "applies_note", "metrics", "thresholds", "train_sources"]
            else:
                assert p["applies"] is True and "applies_note" not in p
                assert list(p) == ["key", "name", "group", "kind", "description", "probability", "band", "applies", "metrics", "thresholds", "train_sources"]
        json.dumps(response, allow_nan=False)


def test_predict_api_says_which_estimates_apply(model_dir, tmp_path):
    """/api/predict: "applies" and "applies_note" for the AF risk rows, raw probability and band kept."""
    raw = json.loads((model_dir / "model_meta.json").read_text())
    picture = _encode(Image.fromarray(_ecg_like()), "PNG")
    answers = {}
    for name, (afib_flutter, paced) in {"afib": ("high", "low"), "paced": ("low", "high"), "sinus": ("low", "low"), "no_bands": ("no_bands", "no_bands")}.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "model.onnx").write_bytes((model_dir / "model.onnx").read_bytes())
        (folder / "model_meta.json").write_text(json.dumps(_sinus_rule_meta(raw, afib_flutter, paced)))
        r = _predict(TestClient(create_app(model_dir=folder, web_dir=None)), picture, debug=True)
        assert r.status_code == 200, r.text
        answers[name] = r.json()
        # The answer is predict_response of the same logits, as for every other model.
        meta = ModelMeta.load(folder / "model_meta.json")
        direct = meta.predict_response(np.asarray(answers[name]["debug"]["logits"], np.float32), blank=False)
        assert {k: v for k, v in answers[name].items() if k != "debug"} == json.loads(json.dumps(direct))

    for name in ("afib", "paced"):
        rows = {p["key"]: p for p in answers[name]["predictions"]}
        gate = "afib_flutter" if name == "afib" else "paced"
        assert rows[gate]["band"] == "high" and rows[gate]["applies"] is True
        for key in SINUS_ONLY_TASKS:
            p = rows[key]
            assert p["applies"] is False
            assert p["applies_note"] == "This estimate is defined only for sinus rhythm ECGs. The model flags this ECG for atrial fibrillation, flutter, or paced rhythm."
            assert 0.0 <= p["probability"] <= 1.0 and p["band"] == risk_band(p["probability"], p["thresholds"]) and p["band"] is not None
        assert [k for k, p in rows.items() if not p["applies"]] == list(SINUS_ONLY_TASKS)
    for name in ("sinus", "no_bands"):
        assert all(p["applies"] is True and "applies_note" not in p for p in answers[name]["predictions"]), name
        assert set(SINUS_ONLY_TASKS) <= {p["key"] for p in answers[name]["predictions"]}
    # The gate decides, not the picture: the AF risk numbers are the same in all four answers.
    risk = lambda body: [p["probability"] for p in body["predictions"] if p["key"] in SINUS_ONLY_TASKS]  # noqa: E731
    assert risk(answers["afib"]) == risk(answers["paced"]) == risk(answers["sinus"]) == risk(answers["no_bands"])


def _dark_picture(width: int = 640, height: int = 480) -> np.ndarray:
    """RGB uint8: a dark picture with plenty of contrast. Not blank, and nothing like a bright ECG page."""
    yy, xx = np.mgrid[0:height, 0:width]
    gray = (40 + 60 * ((xx // 40 + yy // 40) % 2) + 30 * (xx / width)).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def test_input_object_for_a_usable_a_blank_and_a_rejected_image(client, meta):
    """The placeholder model lets every state of the input check be reached (its page check is a brightness rule)."""
    threshold = meta.input_check["threshold"]

    usable = _predict(client, _encode(Image.fromarray(_ecg_like()), "PNG")).json()["input"]
    assert usable["blank"] is False and usable["ecg_page"] is True and usable["usable"] is True
    assert usable["ecg_page_probability"] >= threshold

    blank = _predict(client, _encode(Image.new("RGB", (800, 600), (252, 252, 250)), "PNG")).json()
    assert blank["input"]["blank"] is True and blank["input"]["usable"] is False
    assert len(blank["predictions"]) > 0  # still listed; the client must look at "usable"

    rejected = _predict(client, _encode(Image.fromarray(_dark_picture()), "PNG")).json()["input"]
    assert rejected["blank"] is False and rejected["ecg_page"] is False and rejected["usable"] is False
    assert rejected["ecg_page_probability"] < threshold

    # A dark page with no contrast is both: blank, and rejected by the page check.
    both = _predict(client, _encode(Image.new("L", (300, 200), 30), "PNG")).json()["input"]
    assert both["blank"] is True and both["ecg_page"] is False and both["usable"] is False


def test_rotate_parameter_turns_the_image_clockwise(client):
    upright = Image.fromarray(_ecg_like(400, 300))
    data = _encode(upright, "PNG")
    plain = _predict(client, data, debug=True).json()["debug"]
    assert _predict(client, data, debug=True, rotate=0).json()["debug"]["input_hash"] == plain["input_hash"]
    for degrees in (90, 180, 270):
        turned = _encode(upright.rotate(-degrees, expand=True), "PNG")  # PIL turns counter-clockwise, so minus is clockwise
        expected = _predict(client, turned, debug=True).json()["debug"]
        got = _predict(client, data, debug=True, rotate=degrees).json()["debug"]
        assert got["rotate"] == degrees and got["input_hash"] == expected["input_hash"] and got["logits"] == expected["logits"]
        assert got["input_hash"] != plain["input_hash"]
    # A sideways photo is repaired by turning it back.
    sideways = _encode(upright.rotate(90, expand=True), "PNG")
    assert _predict(client, sideways, debug=True, rotate=90).json()["debug"]["input_hash"] == plain["input_hash"]
    for bad in (45, 360, -90, 1):
        r = _predict(client, data, rotate=bad)
        assert r.status_code == 400 and r.json()["detail"] == "rotate must be 0, 90, 180 or 270."


@pytest.mark.parametrize(
    "query",
    ["rotate=abc", "rotate=", "rotate", "rotate=sideways", "rotate=90.0", "rotate=9e1", "rotate=+90", "rotate=%2090", "rotate=090", "rotate=-0", "rotate=450", "rotate=91",
     "rotate=true", "rotate=null", "rotate=90,180", "rotate=90&rotate=90", "rotate=0&rotate=180", "rotate=%EF%BC%99%EF%BC%90"],
)
def test_rotate_values_other_than_the_four_are_answered_with_400(client, query):
    """Anything that is not exactly 0, 90, 180 or 270 gets the documented error text, never a 422 or a guess."""
    assert ROTATE_ERROR == "rotate must be 0, 90, 180 or 270."
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")
    r = client.post(f"/api/predict?{query}", files={"image": ("ecg.png", data, "image/png")})
    assert r.status_code == 400 and r.json() == {"detail": ROTATE_ERROR}, query
    # Also together with debug, and without any upload at all: the parameter is checked first.
    r = client.post(f"/api/predict?debug=1&{query}", files={"image": ("ecg.png", data, "image/png")})
    assert r.status_code == 400 and r.json() == {"detail": ROTATE_ERROR}, query
    assert client.post(f"/api/predict?{query}").json() == {"detail": ROTATE_ERROR}


@pytest.mark.parametrize("query,degrees", [("", 0), ("rotate=0", 0), ("rotate=90", 90), ("rotate=180", 180), ("rotate=270", 270), ("debug=1&rotate=270", 270)])
def test_the_four_rotate_values_are_accepted_as_written(client, query, degrees):
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")
    r = client.post(f"/api/predict?debug=1&{query}", files={"image": ("ecg.png", data, "image/png")})
    assert r.status_code == 200 and r.json()["debug"]["rotate"] == degrees


def test_non_finite_model_output_is_an_error_for_the_whole_image(model_dir, tmp_path):
    """One NaN logit fails the request with a fixed message (the browser app uses the same words)."""
    model = onnx.load(model_dir / "model.onnx")
    bias = next(t for t in model.graph.initializer if t.name == "head.bias")
    values = onnx.numpy_helper.to_array(bias).copy()
    values[0] = np.nan
    bias.CopyFrom(onnx.numpy_helper.from_array(values, "head.bias"))
    onnx.save(model, tmp_path / "model.onnx")
    (tmp_path / "model_meta.json").write_bytes((model_dir / "model_meta.json").read_bytes())
    c = TestClient(create_app(model_dir=tmp_path, web_dir=None))
    r = _predict(c, _encode(Image.fromarray(_ecg_like()), "PNG"))
    assert r.status_code == 500 and r.json() == {"detail": NON_FINITE_ERROR}
    assert NON_FINITE_ERROR == "The model returned a non-finite output for this image."
    assert f'"{NON_FINITE_ERROR}"' in (ROOT / "web" / "app.js").read_text()  # same words on both sides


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
    # EXIF inside WebP is not applied (the browser does not apply it either): the image stays as stored.
    webp = _predict(client, _encode(stored, "WEBP", lossless=True, exif=exif), "ecg.webp", "image/webp", debug=True).json()["debug"]
    as_stored = _predict(client, _encode(stored, "PNG"), debug=True).json()["debug"]
    assert webp["input_hash"] == as_stored["input_hash"] != a["input_hash"]


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _tiff_orientation(value: int, kind: int = 3, count: int = 1) -> bytes:
    """A TIFF block with one orientation entry. The valid form is kind 3 (SHORT) with count 1."""
    packed = struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)
    return b"II*\x00" + struct.pack("<IH", 8, 1) + struct.pack("<HHI", 0x0112, kind, count) + packed + struct.pack("<I", 0)


def test_exif_orientation_in_an_unusual_form_is_read_like_a_browser_reads_it(client):
    """Off-spec EXIF: the server must turn the picture exactly when Chromium does (the page checks its side)."""
    upright = Image.fromarray(_ecg_like(400, 300))
    stored = upright.rotate(90, expand=True)
    hash_of = lambda data, name="ecg.png", mime="image/png": _predict(client, data, name, mime, debug=True).json()["debug"]["input_hash"]  # noqa: E731
    turned, as_stored = hash_of(_encode(upright, "PNG")), hash_of(_encode(stored, "PNG"))
    assert turned != as_stored

    def png_with(*tiff_blocks: bytes) -> bytes:
        plain = _encode(stored, "PNG")
        return plain[:33] + b"".join(_png_chunk(b"eXIf", block) for block in tiff_blocks) + plain[33:]  # right behind IHDR

    assert hash_of(png_with(_tiff_orientation(6))) == turned  # the valid form
    assert hash_of(png_with(_tiff_orientation(6, kind=4))) == as_stored  # type LONG: ignored
    assert hash_of(png_with(_tiff_orientation(6, count=2))) == as_stored  # two values: ignored
    assert hash_of(png_with(_tiff_orientation(6), _tiff_orientation(3))) == turned  # two eXIf chunks: the first one counts
    assert hash_of(png_with(_tiff_orientation(1), _tiff_orientation(6))) == as_stored
    assert hash_of(png_with(b"", _tiff_orientation(6))) == as_stored  # also when the first one is empty

    def jpeg_with(*tiff_blocks: bytes) -> bytes:
        plain = _encode(stored, "JPEG", quality=95)
        segments = b"".join(b"\xff\xe1" + struct.pack(">H", len(block) + 8) + b"Exif\x00\x00" + block for block in tiff_blocks)
        return plain[:2] + segments + plain[2:]

    jpeg_turned = hash_of(_encode(upright, "JPEG", quality=95), "e.jpg", "image/jpeg")
    jpeg_stored = hash_of(jpeg_with(), "e.jpg", "image/jpeg")
    got = hash_of(jpeg_with(_tiff_orientation(6)), "e.jpg", "image/jpeg")
    assert got != jpeg_stored  # turned (the JPEG of the turned picture is another file, so no exact hash to compare with)
    assert hash_of(jpeg_with(_tiff_orientation(6, kind=4)), "e.jpg", "image/jpeg") == jpeg_stored
    assert hash_of(jpeg_with(_tiff_orientation(6, count=2)), "e.jpg", "image/jpeg") == jpeg_stored
    assert hash_of(jpeg_with(_tiff_orientation(6), _tiff_orientation(3)), "e.jpg", "image/jpeg") == got  # the first Exif segment counts
    assert jpeg_turned != jpeg_stored


def _bmp16(rgb: np.ndarray) -> bytes:
    """A 16-bit BMP (5 bits per channel), written by hand: Pillow reads this format but does not write it."""
    h, w = rgb.shape[:2]
    r, g, b = (rgb[..., i].astype(np.uint16) >> 3 for i in range(3))
    pixels = ((r << 10) | (g << 5) | b).astype("<u2")
    row_bytes = (w * 2 + 3) // 4 * 4
    rows = b"".join(pixels[y].tobytes().ljust(row_bytes, b"\x00") for y in range(h - 1, -1, -1))
    return struct.pack("<2sIHHI", b"BM", 54 + len(rows), 0, 0, 54) + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 16, 0, len(rows), 2835, 2835, 0, 0) + rows


def test_16_bit_bmp_is_refused_with_a_clear_message(client):
    """Decoders widen 5-bit channels to 8 bits in different ways, so the page and the server would not agree."""
    rgb = _ecg_like(320, 240)
    data = _bmp16(rgb)
    with Image.open(io.BytesIO(data)) as img:  # a real BMP that Pillow can read
        assert img.format == "BMP" and img.size == (320, 240)
    r = _predict(client, data, "ecg.bmp", "image/bmp")
    assert r.status_code == 400 and r.json() == {"detail": BMP16_ERROR}
    assert "16 bits per pixel" in BMP16_ERROR and "PNG" in BMP16_ERROR
    assert f'"{BMP16_ERROR}"' in (ROOT / "web" / "preprocess.js").read_text()  # same words on both sides
    # The usual 24-bit BMP is accepted.
    assert _predict(client, _encode(Image.fromarray(rgb), "BMP"), "ecg.bmp", "image/bmp").status_code == 200


def test_16_bit_gray_png_is_not_read_as_a_white_page(client):
    """A 16-bit grayscale PNG once decoded to pure white (every sample above 255 was clipped)."""
    gray8 = np.asarray(Image.fromarray(_ecg_like(400, 300)).convert("L"))
    gray16 = gray8.astype(np.uint16) * 257  # the same picture with 16 bits per sample
    sixteen = _predict(client, _encode(Image.fromarray(gray16), "PNG"), debug=True).json()
    eight = _predict(client, _encode(Image.fromarray(gray8), "PNG"), debug=True).json()
    assert sixteen["debug"]["input_hash"] == eight["debug"]["input_hash"]
    assert sixteen["input"]["blank"] is False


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


# ---- load limits ------------------------------------------------------------------------


def _many_uploads(app, count: int, data: bytes) -> list[int]:
    """Send `count` uploads at the same time and return their status codes."""

    async def run() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            answers = await asyncio.gather(*(c.post("/api/predict", files={"image": ("ecg.png", data, "image/png")}) for _ in range(count)))
        return [a.status_code for a in answers]

    return asyncio.run(run())


def test_number_of_buffered_uploads_is_bounded(model_dir, monkeypatch):
    """No more than MAX_BUFFERED_UPLOADS request bodies are read into memory at the same time."""
    assert serve_app.MAX_BUFFERED_UPLOADS >= serve_app.MAX_CONCURRENT_PREDICTIONS
    monkeypatch.setattr(serve_app, "MAX_BUFFERED_UPLOADS", 2)
    monkeypatch.setattr(serve_app, "UPLOAD_SLOT_WAIT_S", 120.0)  # here every client waits for its turn
    active = {"now": 0, "peak": 0}
    original = serve_app.read_upload

    async def counting_read_upload(request):
        active["now"] += 1
        active["peak"] = max(active["peak"], active["now"])
        try:
            await asyncio.sleep(0.05)  # a slow client: the body takes a while to arrive
            return await original(request)
        finally:
            active["now"] -= 1

    monkeypatch.setattr(serve_app, "read_upload", counting_read_upload)
    app = create_app(model_dir=model_dir, web_dir=None)
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")
    assert _many_uploads(app, 7, data) == [200] * 7
    assert active["peak"] == 2  # seven clients sent at once, two bodies were being read at any time


def test_slow_upload_times_out(model_dir, monkeypatch):
    """A client that holds a buffer slot without sending its body is cut off."""
    monkeypatch.setattr(serve_app, "UPLOAD_READ_TIMEOUT_S", 0.05)
    original = serve_app.read_upload

    async def stalled_read_upload(request):
        await asyncio.sleep(1.0)
        return await original(request)

    monkeypatch.setattr(serve_app, "read_upload", stalled_read_upload)
    app = create_app(model_dir=model_dir, web_dir=None)
    assert _many_uploads(app, 1, _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")) == [408]


def _multipart(data: bytes, boundary: str = "testboundary") -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """A multipart body with one file field "image", and the request headers that go with it."""
    head = f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="ecg.png"\r\nContent-Type: image/png\r\n\r\n'.encode()
    body = head + data + f"\r\n--{boundary}--\r\n".encode()
    headers = [(b"host", b"testserver"), (b"content-type", f"multipart/form-data; boundary={boundary}".encode()), (b"content-length", str(len(body)).encode())]
    return body, headers


def _with_stalled_uploads(app, stalled: int, data: bytes, normal: int = 1) -> dict:
    """One run of _stalled_scenario in an event loop of its own."""
    return asyncio.run(asyncio.wait_for(_stalled_scenario(app, stalled, data, normal), timeout=60))


async def _stalled_scenario(app, stalled: int, data: bytes, normal: int = 1) -> dict:
    """Start `stalled` uploads that send half their body and then nothing, then send `normal` complete uploads at once.

    Returns the answers to the normal uploads ("answers": a list of dicts with "status",
    "retry_after", "detail" and "seconds"; the first one is also at the top level), what
    became of the stalled ones ("stalled": a list of (status, seconds)), and the status of one
    more normal upload sent after the stalled ones were cut off ("afterwards").
    """
    body, headers = _multipart(data)
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/api/predict", "raw_path": b"/api/predict", "query_string": b"", "root_path": "",
        "headers": headers, "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
    }  # fmt: skip

    waiting: set[int] = set()

    async def stalled_client(number: int) -> tuple[int, float]:
        sent: list[dict] = []
        answered = asyncio.Event()
        first = [{"type": "http.request", "body": body[: len(body) // 2], "more_body": True}]
        started = time.monotonic()

        async def receive():
            if first:
                return first.pop()
            waiting.add(number)  # the server now waits for the rest of the body, which never comes
            await answered.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                answered.set()

        await app(dict(scope), receive, send)
        return next(m["status"] for m in sent if m["type"] == "http.response.start"), time.monotonic() - started

    clients = [asyncio.create_task(stalled_client(i)) for i in range(stalled)]
    while len(waiting) < stalled:
        await asyncio.sleep(0.01)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:

        async def normal_client() -> dict:
            started = time.monotonic()
            answer = await c.post("/api/predict", files={"image": ("ecg.png", data, "image/png")})
            return {
                "status": answer.status_code,
                "retry_after": answer.headers.get("retry-after"),
                "detail": answer.json().get("detail"),
                "seconds": time.monotonic() - started,
            }

        answers = await asyncio.gather(*(normal_client() for _ in range(normal)))
        ended = await asyncio.gather(*clients)
        afterwards = await c.post("/api/predict", files={"image": ("ecg.png", data, "image/png")})
    return {**answers[0], "answers": answers, "stalled": ended, "afterwards": afterwards.status_code}


def test_stalled_uploads_do_not_block_other_requests(model_dir, monkeypatch):
    """Eight clients stop sending in the middle of their upload and so hold every buffer slot.

    Another request must still get an answer quickly: 503 with Retry-After, not a wait until the
    stalled uploads are given up. The stalled ones are cut off after the idle limit (408), and
    then the server works as before.
    """
    assert serve_app.MAX_BUFFERED_UPLOADS == 8
    assert serve_app.UPLOAD_SLOT_WAIT_S <= 5 and serve_app.UPLOAD_IDLE_TIMEOUT_S <= 15  # the real limits are short
    monkeypatch.setattr(serve_app, "UPLOAD_SLOT_WAIT_S", 0.2)
    monkeypatch.setattr(serve_app, "UPLOAD_IDLE_TIMEOUT_S", 3.0)
    app = create_app(model_dir=model_dir, web_dir=None)
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")
    got = _with_stalled_uploads(app, 8, data)
    assert got["status"] == 503 and got["detail"] == BUSY_ERROR
    assert got["retry_after"] == str(serve_app.UPLOAD_RETRY_AFTER_S) and int(got["retry_after"]) >= 1
    # Answered after the short wait for a slot, well before the stalled uploads were given up.
    assert got["seconds"] < 2.0, f"the request waited {got['seconds']:.2f} s behind the stalled uploads"
    assert [status for status, _ in got["stalled"]] == [408] * 8
    assert all(2.5 < seconds < 20 for _, seconds in got["stalled"]), got["stalled"]  # cut off by the idle limit of 3 s
    assert got["afterwards"] == 200  # the slots are free again


def test_requests_turned_away_as_busy_do_not_use_up_upload_slots(model_dir, monkeypatch):
    """Many requests give up waiting at the same time. Afterwards all eight slots must still exist."""
    monkeypatch.setattr(serve_app, "UPLOAD_SLOT_WAIT_S", 0.2)
    monkeypatch.setattr(serve_app, "UPLOAD_IDLE_TIMEOUT_S", 1.5)
    app = create_app(model_dir=model_dir, web_dir=None)
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")

    async def phases() -> list[dict]:  # one event loop for all three, as in a running server
        return [await _stalled_scenario(app, 8, data, normal=12), await _stalled_scenario(app, 8, data), await _stalled_scenario(app, 7, data)]

    got, again, last = asyncio.run(asyncio.wait_for(phases(), timeout=90))
    assert [a["status"] for a in got["answers"]] == [503] * 12
    assert all(a["retry_after"] == str(serve_app.UPLOAD_RETRY_AFTER_S) and a["detail"] == BUSY_ERROR for a in got["answers"])
    assert [status for status, _ in got["stalled"]] == [408] * 8 and got["afterwards"] == 200
    # Eight uploads can be held again (the helper waits until all eight are being read), and a
    # ninth is turned away: no slot was lost and none was added.
    assert again["status"] == 503 and [status for status, _ in again["stalled"]] == [408] * 8
    # With seven held, the eighth slot serves a normal request.
    assert last["status"] == 200 and last["afterwards"] == 200


def test_a_free_upload_slot_is_used_at_once_while_other_uploads_stall(model_dir, monkeypatch):
    """Seven stalled uploads leave one slot: a normal request is answered with 200 without waiting for them."""
    monkeypatch.setattr(serve_app, "UPLOAD_SLOT_WAIT_S", 0.2)
    monkeypatch.setattr(serve_app, "UPLOAD_IDLE_TIMEOUT_S", 3.0)
    app = create_app(model_dir=model_dir, web_dir=None)
    got = _with_stalled_uploads(app, 7, _encode(Image.fromarray(_ecg_like(64, 48)), "PNG"))
    assert got["status"] == 200 and got["retry_after"] is None
    assert got["seconds"] < 2.0
    assert [status for status, _ in got["stalled"]] == [408] * 7 and got["afterwards"] == 200


def test_upload_that_trickles_in_is_not_cut_off_by_the_idle_limit(model_dir, monkeypatch):
    """The idle limit is per chunk: a slow but steady upload gets through, and the total limit still holds."""
    monkeypatch.setattr(serve_app, "UPLOAD_IDLE_TIMEOUT_S", 0.5)
    app = create_app(model_dir=model_dir, web_dir=None)
    data = _encode(Image.fromarray(_ecg_like(64, 48)), "PNG")
    body, headers = _multipart(data)

    def slow_upload(pause: float) -> int:
        async def chunks():
            step = max(1, len(body) // 8)
            for i in range(0, len(body), step):
                await asyncio.sleep(pause)  # every pause is shorter than the idle limit, the sum is longer
                yield body[i : i + step]

        async def run() -> int:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as c:
                r = await c.post("/api/predict", content=chunks(), headers={"content-type": headers[1][1].decode()})
            return r.status_code

        return asyncio.run(run())

    assert slow_upload(0.12) == 200  # about 1 s in total, twice the idle limit
    monkeypatch.setattr(serve_app, "UPLOAD_READ_TIMEOUT_S", 0.4)
    assert slow_upload(0.12) == 408  # the limit for the whole body


# ---- deployment -------------------------------------------------------------------------


def test_dockerfile_copies_every_file_the_page_loads():
    """The image copies the app file by file, so a new script must be added to the Dockerfile too."""
    web = ROOT / "web"
    dockerfile = (ROOT / "Dockerfile").read_text()
    copied = set(re.findall(r"web/([\w.\-]+)", " ".join(line for line in dockerfile.splitlines() if line.startswith("COPY web/"))))
    needed = set(re.findall(r'(?:src|href)="([\w.\-]+)"', (web / "index.html").read_text())) | {"index.html"}
    queue = [name for name in needed if name.endswith(".js")]
    while queue:  # follow the imports of the scripts, as the browser does
        for imported in re.findall(r'(?:from|import)\s*\(?\s*"\./([\w.\-]+)"', (web / queue.pop()).read_text()):
            if imported not in needed:
                needed.add(imported)
                queue.append(imported)
    assert {"app.js", "meta.js", "preprocess.js", "format.js", "startup-check.js", "styles.css"} <= needed
    assert needed <= copied, f"not copied into the image: {sorted(needed - copied)}"
    assert all((web / name).is_file() for name in needed)


def test_sample_ecgs_are_complete_and_served(model_dir):
    """web/samples: what the page offers under "Try a sample ECG" (scripts/make_web_samples.py writes it)."""
    web = ROOT / "web"
    samples_dir = web / "samples"
    index = json.loads((samples_dir / "samples.json").read_text())
    credit = "Sample pages are drawn from PTB-XL recordings (Wagner et al., Sci Data 2020, CC BY 4.0)."
    assert index["attribution"] == credit
    assert credit in (web / "index.html").read_text()  # the page shows the same sentence under the buttons
    assert index["source"]["license"] == "CC BY 4.0" and "PTB-XL" in index["source"]["dataset"] and index["source"]["changes"]
    listed = index["samples"]
    assert len(listed) == 4 and len({s["file"] for s in listed}) == 4
    # Only what samples.json lists is in the folder: nothing else is shipped by accident.
    assert {p.name for p in samples_dir.iterdir()} == {"samples.json"} | {s["file"] for s in listed}
    assert sorted(s["style"] for s in listed) == ["clean page", "clean page", "simulated photo", "simulated photo"]
    for s in listed:
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(png|jpe?g)", s["file"]), s["file"]  # a plain file name, as app.js requires
        assert s["caption"].endswith("(cardiologist label)") and s["label"]
        data = (samples_dir / s["file"]).read_bytes()
        assert len(data) == s["bytes"] <= 400 * 1024
        with Image.open(io.BytesIO(data)) as img:
            assert img.size == (s["width"], s["height"]) and 1300 <= max(img.size) <= 1450
        page = model_input_from_bytes(data, PreprocessSpec())  # the decoder of the server reads it
        assert not page.blank and 40 < page.gray.mean() < 250 and page.gray.std() > 8  # a page with content

    # The Docker image copies the folder, and the server hands it out like the other static files.
    assert "COPY web/samples/ web/samples/" in (ROOT / "Dockerfile").read_text().splitlines()
    c = TestClient(create_app(model_dir=model_dir, web_dir=web))
    r = c.get("/samples/samples.json")
    assert r.status_code == 200 and r.json() == index and "default-src 'self'" in r.headers["content-security-policy"]
    for s in listed:
        r = c.get(f"/samples/{s['file']}")
        assert r.status_code == 200 and r.content == (samples_dir / s["file"]).read_bytes()
        assert r.headers["content-type"] == ("image/png" if s["file"].endswith(".png") else "image/jpeg")
        assert r.headers["x-content-type-options"] == "nosniff"


def _run_script(name: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_scripts_that_need_the_signal_store_say_so_when_it_is_missing(model_dir, tmp_path):
    """scripts/check_web_model.py and scripts/make_web_samples.py draw PTB-XL ECGs: without the store they stop with a clear message."""
    done = _run_script("check_web_model.py", model_dir, "--store", tmp_path / "no_store", "--skip-browser", "--allow-placeholder")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "The PTB-XL signal store is not on this disk" in done.stdout and "Traceback" not in done.stderr
    done = _run_script("check_web_model.py", tmp_path / "no_model")
    assert done.returncode == 2 and "model.onnx was not found" in done.stdout
    done = _run_script("make_web_samples.py", "--store", tmp_path / "no_store", "--out", tmp_path / "samples")
    assert done.returncode == 1 and "The PTB-XL signal store was not found" in done.stderr and "Traceback" not in done.stderr
    assert not (tmp_path / "samples").exists()


def test_static_host_headers_file_matches_the_server(model_dir, tmp_path):
    """web/_headers gives a static host (Cloudflare Pages, Netlify) the headers that ecgai.serve sends."""
    lines = [line for line in (ROOT / "web" / "_headers").read_text().splitlines() if line.strip() and not line.startswith("#")]
    assert lines[0] == "/*" and all(line.startswith("  ") for line in lines[1:])
    listed = dict(line.strip().split(": ", 1) for line in lines[1:])
    assert listed.pop("Cache-Control") == "no-cache"
    assert listed == serve_app._SECURITY_HEADERS
    # The file is for the host, not for visitors: this server does not hand it out.
    assert "_headers" in serve_app._UNSERVED_TOP_LEVEL
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>")
    (tmp_path / "_headers").write_text("/*\n  X-Test: 1\n")
    c = TestClient(create_app(model_dir=model_dir, web_dir=tmp_path))
    assert c.get("/").status_code == 200 and c.get("/_headers").status_code == 404


def test_check_web_model_requires_files_from_one_export(model_dir, tmp_path):
    """All three paths read the same two files, so a metadata file of another model must be caught by the hashes of the export report."""
    no_store = ("--store", tmp_path / "no_store", "--skip-browser")
    done = _run_script("check_web_model.py", model_dir, *no_store)
    assert done.returncode == 1 and "is the placeholder written by scripts/make_dummy_model.py" in done.stdout, done.stdout + done.stderr

    folder = tmp_path / "export"
    folder.mkdir()
    for name in ("model.onnx", "model_meta.json"):
        (folder / name).write_bytes((model_dir / name).read_bytes())
    digest = {key: hashlib.sha256((folder / name).read_bytes()).hexdigest() for key, name in (("onnx", "model.onnx"), ("meta", "model_meta.json"))}
    (folder / "export_report.json").write_text(json.dumps({"sha256": digest}))
    # Matching hashes: the check goes on (and then stops because this test has no signal store).
    done = _run_script("check_web_model.py", folder, *no_store, "--allow-placeholder")
    assert done.returncode == 2 and "pairing: model.onnx and model_meta.json are the two files recorded in" in done.stdout, done.stdout + done.stderr
    # The same folder without a report: said, not failed.
    done = _run_script("check_web_model.py", model_dir, *no_store, "--allow-placeholder")
    assert done.returncode == 2 and "pairing: NOT checked" in done.stdout
    # A metadata file that is not the one of the export (here one changed calibration slope).
    changed = json.loads((folder / "model_meta.json").read_text())
    changed["tasks"][0]["calibration"]["a"] *= 0.5
    (folder / "model_meta.json").write_text(json.dumps(changed))
    done = _run_script("check_web_model.py", folder, *no_store, "--allow-placeholder")
    assert done.returncode == 1 and "model_meta.json in" in done.stdout and "differs from what the export recorded" in done.stdout, done.stdout + done.stderr
    # The report can also be named: this is how web/model is checked after the copy.
    done = _run_script("check_web_model.py", model_dir, *no_store, "--allow-placeholder", "--export-report", folder / "export_report.json")
    assert done.returncode == 2 and "pairing: model.onnx and model_meta.json are the two files recorded in" in done.stdout
    done = _run_script("check_web_model.py", model_dir, *no_store, "--allow-placeholder", "--export-report", tmp_path / "missing.json")
    assert done.returncode == 2 and "missing.json was not found" in done.stdout


def test_check_web_model_agrees_on_the_placeholder(model_dir, meta, tmp_path):
    """The real-model check, without its browser part, on the placeholder: Python and the server agree on every picture."""
    if not (ROOT / "data" / "processed" / "ptbxl" / "manifest.csv").is_file():
        pytest.skip("the PTB-XL signal store is not on this disk")
    done = _run_script("check_web_model.py", model_dir, "--skip-browser", "--allow-placeholder", "--keep", tmp_path / "kept")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "OK so far: Python and the server agree on every picture" in done.stdout
    kept = json.loads((tmp_path / "kept" / "results.json").read_text())
    assert kept["problems"] == [] and set(kept["paths"]) == {"Python", "server API"}
    groups = [p["group"] for p in kept["pictures"]]
    assert groups.count("ecg") == 39 and groups.count("other") == 17 and groups.count("sample") == 4
    # The same pictures on every run: two runs can only be compared when the set is fixed.
    spec = importlib.util.spec_from_file_location("check_web_model", ROOT / "scripts" / "check_web_model.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    rows, signals = check.load_store(ROOT / "data" / "processed" / "ptbxl")
    (tmp_path / "again").mkdir()
    long_side = max(meta.spec.height, meta.spec.width)
    again = check.draw_pictures(check.choose_ecgs(rows, check.SEED), signals, tmp_path / "again", long_side, check.SEED, ROOT / "web" / "samples")
    assert [p["file"] for p in again] == [p["file"] for p in kept["pictures"]]
    assert all((tmp_path / "again" / p["file"]).read_bytes() == (tmp_path / "kept" / p["file"]).read_bytes() for p in again)


def test_check_web_model_fails_when_the_paths_disagree_on_which_rows_apply(model_dir):
    """compare() and check_shown() of the real-model check: a difference in "applies" is a problem."""
    spec = importlib.util.spec_from_file_location("check_web_model", ROOT / "scripts" / "check_web_model.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    raw = json.loads((model_dir / "model_meta.json").read_text())
    meta = ModelMeta.from_dict(_sinus_rule_meta(raw, "high", "low"))
    logits = np.random.default_rng(5).standard_normal(len(meta.tasks)).astype(np.float32)
    logits[[t.key for t in meta.tasks].index(INPUT_CHECK_TASK)] = 4.0  # a usable picture

    def result() -> dict:
        return {"error": None, "logits": [float(v) for v in logits], "inputHash": "0badc0de", **check.summary(meta.predict_response(logits))}

    def shown(res: dict) -> dict:
        rows = []
        for q in res["predictions"]:
            if q["applies"]:
                rows.append({"key": q["key"], "percent": "12%", "band": "Low" if q["band"] else None, "applies": True, "bar": True, "text": "Low: below the cut."})
            else:
                rows.append({"key": q["key"], "percent": "", "band": None, "applies": False, "bar": False, "text": "Not shown. This estimate is defined only for sinus rhythm ECGs."})
        return {**res, "shown": {"note": "", "rows": rows}}

    pictures = [{"file": "page.png", "group": "ecg"}]
    assert check.not_applicable(result()) == list(SINUS_ONLY_TASKS)

    # The three paths say the same: no problem, and the rule is counted once.
    problems, stats = check.compare(meta, pictures, {"Python": [result()], "server API": [result()], "page in the browser": [shown(result())]})
    assert problems == [] and stats["applies_same"] == 1 and stats["rule_fired"] == {"ecg": 1}
    assert check.check_shown(pictures, [result()], [shown(result())]) == []

    # The server says that every row applies.
    other = result()
    for q in other["predictions"]:
        q["applies"] = True
    problems, stats = check.compare(meta, pictures, {"Python": [result()], "server API": [other]})
    assert stats["applies_same"] == 0 and len(problems) == 1
    assert "rows that do not apply are ['af_risk_1y', 'af_risk_5y'] in Python and none in the server API" in problems[0]

    # A path that does not send the field at all (an old server or an old page).
    old = result()
    for q in old["predictions"]:
        q["applies"] = None
    problems, stats = check.compare(meta, pictures, {"Python": [result()], "page in the browser": [old]})
    assert stats["applies_same"] == 0 and len(problems) == 1 and "does not say whether these rows apply" in problems[0]

    # The page computes the right result but still prints the number of a row that does not apply.
    page = shown(result())
    row = next(r for r in page["shown"]["rows"] if r["key"] == "af_risk_1y")
    row.update(percent="93%", band="High", applies=True, bar=True, text="High: at or above the cut.")
    problems = check.check_shown(pictures, [result()], [page])
    assert len(problems) == 3, problems
    assert any("a number in" in line for line in problems)
    assert any("the page draws ['af_risk_5y'] as not shown" in line for line in problems)
    assert any("row af_risk_1y does not apply, but the page shows percent '93%'" in line for line in problems)

    # The page marks the row but leaves the bar on screen, or leaves out the reason.
    for change in ({"bar": True}, {"text": ""}, {"band": "High"}):
        page = shown(result())
        next(r for r in page["shown"]["rows"] if r["key"] == "af_risk_5y").update(change)
        problems = check.check_shown(pictures, [result()], [page])
        assert len(problems) == 1 and "row af_risk_5y does not apply" in problems[0], (change, problems)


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
