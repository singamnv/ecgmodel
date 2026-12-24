"""Small inference server: the same model and preprocessing as the browser app, behind an HTTP API.

    GET  /api/health    {"status": "ok", "model": <model name>}
    GET  /api/meta      the content of model_meta.json
    POST /api/predict   multipart form with one file field "image"; returns
                        ModelMeta.predict_response(logits). With ?debug=1 the response also
                        carries "debug" (raw logits and statistics of the preprocessed input),
                        which the browser parity test compares against its own tensor.
    GET  /              the static web app (web/index.html and its assets)
    GET  /model/...     model.onnx and model_meta.json for in-browser inference

Runtime dependencies are deliberately small: fastapi, uvicorn, python-multipart, onnxruntime,
numpy, pillow, opencv-python-headless. Nothing here imports torch, timm, or pandas.

Privacy: uploads are read into memory, decoded, and discarded. They are never written to disk
(multipart parsing is configured to stay in memory) and never logged.
"""
from __future__ import annotations

import asyncio
import io
import json
import mimetypes
import time
import warnings
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ecgai.meta import ModelMeta
from ecgai.preprocess import preprocess_bytes

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # largest accepted image file
_MULTIPART_OVERHEAD = 64 * 1024  # boundaries and part headers around the file
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + _MULTIPART_OVERHEAD
MAX_PIXELS = 60_000_000  # decompression bomb guard: width * height of the decoded image
# Decoders PIL may use for uploads. The JPEG decoder also reads MPO, the multi-picture JPEG
# container that many phone cameras write.
ALLOWED_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
UPLOAD_FIELD = "image"
# At most this many uploads are decoded at once. A 60 megapixel image needs several hundred
# megabytes while it is being decoded, so unbounded concurrency could exhaust memory.
MAX_CONCURRENT_PREDICTIONS = 2

# Paths under the web directory that are development files, not part of the served app.
_UNSERVED_TOP_LEVEL = frozenset({"tests", "scripts", "node_modules", "package.json", "package-lock.json", "README.md"})
# The only files served from the model directory, whatever else an export run left there.
_MODEL_FILES = frozenset({"model.onnx", "model_meta.json"})

# The app loads only its own files: no CDN, no fonts, no third-party requests. The policy
# enforces that in the browser, so an uploaded or pasted image cannot be sent anywhere else.
# 'wasm-unsafe-eval' lets onnxruntime-web compile its WebAssembly module; blob: workers are how
# it starts threads.
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; "
    "img-src 'self' blob: data:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
_SECURITY_HEADERS = {
    "Content-Security-Policy": _CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # Cross-origin isolation makes SharedArrayBuffer available, which lets onnxruntime-web use
    # several threads. Safe here because every resource is same-origin.
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
}

# Slim container images ship a minimal MIME table; module scripts and WebAssembly are refused
# by browsers unless served with exactly these types.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".onnx")

# Image.open(formats=...) only considers decoders that are already registered, and PIL
# registers WebP lazily. Load every plugin once, then keep the names this Pillow build has
# (a name that is not registered would raise KeyError inside Image.open).
Image.init()
_OPEN_FORMATS = tuple(name for name in ALLOWED_FORMATS if name in Image.OPEN)


def fnv1a_32(data: bytes) -> str:
    """32-bit FNV-1a hash as 8 hex digits. Same function as fnv1a in web/preprocess.js."""
    h = 0x811C9DC5
    for byte in data:
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def check_image_header(data: bytes) -> tuple[int, int]:
    """Validate an upload without decoding its pixels and return (width, height).

    Raises HTTPException 400 for data that is not a supported image or whose decoded size
    would exceed MAX_PIXELS. Only the header is parsed here, so a small file that claims an
    enormous canvas is rejected before any large allocation.
    """
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=_OPEN_FORMATS) as img:
                width, height = img.size
    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=400, detail=f"The image has too many pixels. The limit is {MAX_PIXELS // 1_000_000} megapixels."
        ) from None
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="The upload is not a supported image. Send a PNG, JPEG, WebP, GIF, or BMP file.",
        ) from None
    if width <= 0 or height <= 0:
        raise HTTPException(status_code=400, detail="The image is empty.")
    if width * height > MAX_PIXELS:
        raise HTTPException(
            status_code=400,
            detail=f"The image is too large ({width} x {height} pixels). The limit is {MAX_PIXELS // 1_000_000} megapixels.",
        )
    return width, height


class Predictor:
    """The ONNX model, its metadata, and the shared preprocessing, loaded once."""

    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        meta_path, onnx_path = model_dir / "model_meta.json", model_dir / "model.onnx"
        for path in (meta_path, onnx_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} not found. Export a model, or create a placeholder with scripts/make_dummy_model.py."
                )
        self.meta_dict: dict = json.loads(meta_path.read_text())
        self.meta = ModelMeta.from_dict(self.meta_dict)
        self.spec = self.meta.spec
        # Load from bytes, as the browser does: the web app downloads model.onnx alone, so a model
        # that keeps its weights in a separate external data file must fail here too.
        try:
            self.session = ort.InferenceSession(onnx_path.read_bytes(), providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError(
                f"{onnx_path} could not be loaded as a single file ({str(exc)[:200]}). If it was exported with an "
                "external data file (model.onnx.data), export it again with the weights inside model.onnx."
            ) from exc
        inputs = [i.name for i in self.session.get_inputs()]
        outputs = [o.name for o in self.session.get_outputs()]
        if self.meta.input_name not in inputs or self.meta.output_name not in outputs:
            raise ValueError(
                f"{onnx_path}: expected input {self.meta.input_name!r} and output {self.meta.output_name!r}, "
                f"found inputs {inputs} and outputs {outputs}"
            )
        # Fail at startup, not on the first upload, if model and metadata disagree.
        probe = np.zeros((1, 1, self.spec.height, self.spec.width), dtype=np.float32)
        n_out = self._run(probe).shape[0]
        if n_out != len(self.meta.tasks):
            raise ValueError(f"{onnx_path} returns {n_out} logits but the metadata lists {len(self.meta.tasks)} tasks")

    def _run(self, x: np.ndarray) -> np.ndarray:
        """Model input [1, 1, H, W] float32 to logits [T] float32."""
        (logits,) = self.session.run([self.meta.output_name], {self.meta.input_name: x})
        return np.asarray(logits, dtype=np.float32)[0]

    def predict(self, data: bytes, debug: bool = False) -> dict:
        """Encoded image bytes to the predict_response dict. Raises HTTPException on bad input."""
        check_image_header(data)
        t0 = time.perf_counter()
        try:
            x = preprocess_bytes(data, self.spec)
        except Exception:
            # Truncated or corrupt files fail here. The message never echoes file content.
            raise HTTPException(
                status_code=400, detail="The image could not be decoded. The file may be truncated or corrupt."
            ) from None
        t1 = time.perf_counter()
        logits = self._run(x)
        t2 = time.perf_counter()
        if not np.isfinite(logits).all():
            raise HTTPException(status_code=500, detail="The model returned a non-finite output for this image.")
        response = self.meta.predict_response(logits)
        if debug:
            x64 = x.astype(np.float64)
            # The 8-bit gray image is recovered exactly from the normalized tensor.
            gray = np.rint((x64 * self.spec.std + self.spec.mean) * 255.0).astype(np.uint8)
            response["debug"] = {
                "logits": [float(v) for v in logits],
                "input_shape": [int(n) for n in x.shape],
                "input_mean": float(x64.mean()),
                "input_checksum": float(x64.sum()),
                "input_hash": fnv1a_32(gray.tobytes()),
                "timing_ms": {"preprocess": (t1 - t0) * 1000.0, "inference": (t2 - t1) * 1000.0},
            }
        return response


class _SecurityHeaders:
    """Add fixed response headers to every HTTP response (pure ASGI, no body buffering)."""

    def __init__(self, app: ASGIApp, headers: dict[str, str]) -> None:
        self.app = app
        self.headers = headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in self.headers.items():
                    headers.setdefault(name, value)
                # Always revalidate, so a newly exported model or app file is picked up at once.
                headers.setdefault("Cache-Control", "no-cache")
            await send(message)

        await self.app(scope, receive, send_with_headers)


class _AppFiles(StaticFiles):
    """Static files of the web app, without development files and dotfiles."""

    async def get_response(self, path: str, scope: Scope):  # type: ignore[override]
        parts = Path(path).parts
        if parts and (parts[0] in _UNSERVED_TOP_LEVEL or any(p.startswith(".") for p in parts)):
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


class _ModelFiles(StaticFiles):
    """model.onnx and model_meta.json, and nothing else from the model directory."""

    async def get_response(self, path: str, scope: Scope):  # type: ignore[override]
        if path not in _MODEL_FILES:
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


async def _capped_stream(request: Request, limit: int) -> AsyncGenerator[bytes, None]:
    """Yield the request body, failing with 413 as soon as more than `limit` bytes arrive."""
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            raise HTTPException(
                status_code=413, detail=f"The upload is too large. The limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            )
        yield chunk


async def read_upload(request: Request) -> bytes:
    """Read the "image" file field of a multipart request into memory, enforcing the size limits."""
    too_large = HTTPException(
        status_code=413, detail=f"The upload is too large. The limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
    )
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(
            status_code=400, detail=f'Send the image as multipart/form-data in a file field named "{UPLOAD_FIELD}".'
        )
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise too_large  # reject before reading anything
    parser = MultiPartParser(request.headers, _capped_stream(request, MAX_BODY_BYTES), max_files=1, max_fields=8)
    # Starlette spools file parts to a temporary file on disk once they exceed spool_max_size.
    # Raising it above the body limit keeps uploads in memory only.
    parser.spool_max_size = MAX_BODY_BYTES + 1
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        raise HTTPException(status_code=400, detail=f"Malformed multipart upload: {exc.message}") from None
    except ClientDisconnect:
        raise HTTPException(status_code=400, detail="The client disconnected during the upload.") from None
    try:
        upload = form.get(UPLOAD_FIELD)
        if upload is None or isinstance(upload, str):
            raise HTTPException(status_code=400, detail=f'The form has no file field named "{UPLOAD_FIELD}".')
        data = await upload.read()
    finally:
        await form.close()
    if len(data) > MAX_UPLOAD_BYTES:
        raise too_large
    return data


def create_app(
    model_dir: str | Path = "web/model",
    web_dir: str | Path | None = "web",
    cors_origins: Sequence[str] = (),
) -> FastAPI:
    """Build the server.

    model_dir     directory with model_meta.json and a single-file model.onnx (weights inside the
                  file); these two files are also served at /model/ for the browser
    web_dir       directory with the static web app, served at /; None serves the API only
    cors_origins  origins allowed to call the API from another site. Empty (the default) sends
                  no CORS headers, so browsers allow same-origin use only.
    """
    predictor = Predictor(model_dir)
    slots = asyncio.Semaphore(MAX_CONCURRENT_PREDICTIONS)
    # Interactive docs are off: their pages load scripts from a CDN, which this app never does.
    app = FastAPI(title="ecgai inference server", version="0.1.0", docs_url=None, redoc_url=None, openapi_url="/api/openapi.json")
    app.state.predictor = predictor
    app.add_middleware(_SecurityHeaders, headers=_SECURITY_HEADERS)
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"])

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model": predictor.meta.model_name}

    @app.get("/api/meta")
    def meta() -> dict:
        return predictor.meta_dict

    @app.post(
        "/api/predict",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": [UPLOAD_FIELD],
                            "properties": {UPLOAD_FIELD: {"type": "string", "format": "binary"}},
                        }
                    }
                },
            }
        },
    )
    async def predict(request: Request, debug: int = 0) -> JSONResponse:
        """Predict from one ECG image (PNG, JPEG, WebP, GIF, or BMP, at most 15 MB)."""
        data = await read_upload(request)
        async with slots:
            result = await run_in_threadpool(predictor.predict, data, bool(debug))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    app.mount("/model", _ModelFiles(directory=Path(model_dir)), name="model")
    if web_dir is not None:
        if not (Path(web_dir) / "index.html").is_file():
            raise FileNotFoundError(f"{Path(web_dir) / 'index.html'} not found: web_dir must contain the web app")
        app.mount("/", _AppFiles(directory=Path(web_dir), html=True), name="web")
    return app
