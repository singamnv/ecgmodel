"""Small inference server: the same model and preprocessing as the browser app, behind an HTTP API.

    GET  /api/health    {"status": "ok", "model": <model name>}
    GET  /api/meta      the content of model_meta.json
    POST /api/predict   multipart form with one file field "image"; returns
                        ModelMeta.predict_response(logits, blank). The "input" object of the
                        result says whether the image is usable (not blank, and an ECG page
                        according to the input check); clients must read input.usable before
                        they use any prediction. A prediction with "applies": false carries
                        "applies_note" with the reason and must not be shown or used either
                        (the new AF estimates on an ECG that the model reads as atrial
                        fibrillation, flutter or paced rhythm; see ecgai/meta.py).
                        ?rotate=90|180|270 turns the decoded image clockwise first. Any
                        other value than 0, 90, 180 or 270 is answered with 400.
                        With ?debug=1 the response also carries "debug" (raw logits and
                        statistics of the preprocessed input), which the browser parity test
                        compares against its own tensor.
                        Errors are {"detail": "<text for the user>"}: 400 for a file that is
                        not a usable image, 413 for a file over 15 MB, 408 when the upload
                        stops or takes too long, and 503 with a Retry-After header when the
                        server already holds as many uploads as it allows (try again later).
    GET  /              the static web app (web/index.html and its assets)
    GET  /model/...     model.onnx and model_meta.json for in-browser inference, served from
                        the bytes that were loaded and checked at startup

The model is read once, at startup. After replacing model.onnx or model_meta.json the server
must be restarted; until then the API and the /model/ files both keep the old model, so the
page and the API can never disagree.

Runtime dependencies are deliberately small: fastapi, uvicorn, python-multipart, onnxruntime,
numpy, pillow, opencv-python-headless. Nothing here imports torch, timm, or pandas.

Privacy: uploads are read into memory, decoded, and discarded. They are never written to disk
(multipart parsing is configured to stay in memory) and never logged.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import mimetypes
import os
import time
import warnings
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ecgai.meta import ModelMeta, parse_meta_json
from ecgai.preprocess import BMP16_ERROR, ROTATIONS, UnsupportedImageError, bmp_bits_per_pixel, model_input_from_bytes

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # largest accepted image file
_MULTIPART_OVERHEAD = 64 * 1024  # boundaries and part headers around the file
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + _MULTIPART_OVERHEAD
MAX_PIXELS = 60_000_000  # decompression bomb guard: width * height of the decoded image
# Decoders PIL may use for uploads. The JPEG decoder also reads MPO, the multi-picture JPEG
# container that many phone cameras write.
ALLOWED_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
UPLOAD_FIELD = "image"
# At most this many uploads are decoded at once. Decoding is the expensive step. Measured peak
# memory above the idle process for one image at the MAX_PIXELS limit (Pillow 13, files of 59.3
# megapixels): about 130 MB for a 1-bit or gray PNG (2.2 bytes per pixel), about 300 MB for an
# RGB or RGBA PNG (5.3 bytes per pixel), and about 455 MB for an RGB JPEG with an EXIF rotation
# (8 bytes per pixel, because the rotated copy comes on top). A 16-bit RGB PNG with a color key
# is decoded twice and needs about 7 bytes per pixel. Two uploads at once need twice that.
# tests/test_core.py::test_decode_memory_stays_bounded guards the bytes-per-pixel figure.
MAX_CONCURRENT_PREDICTIONS = 2
# At most this many request bodies are held in memory at once (being received, waiting for a
# decode slot, or being decoded). A body is up to MAX_BODY_BYTES and is copied once while the
# form is parsed, so the buffered uploads are bounded by about 2 * 8 * 15 MB. A further request
# waits for a free slot before its body is read, but only for UPLOAD_SLOT_WAIT_S seconds: then
# it is answered with 503 and a Retry-After header, so nobody waits behind uploads that hang.
MAX_BUFFERED_UPLOADS = 8
UPLOAD_SLOT_WAIT_S = 2.0
UPLOAD_RETRY_AFTER_S = 5  # the Retry-After value of the 503 answer, in seconds
# A client that holds a buffer slot must keep sending: when no data arrives for this long, the
# upload is cut off with 408 and the slot is free again.
UPLOAD_IDLE_TIMEOUT_S = 10.0
# And the whole body must arrive within this time, however steadily it trickles in.
UPLOAD_READ_TIMEOUT_S = 60.0

# Paths under the web directory that are development files, not part of the served app.
# _headers is read by static hosts (it lists the same headers that this server sends itself).
_UNSERVED_TOP_LEVEL = frozenset({"tests", "scripts", "node_modules", "package.json", "package-lock.json", "README.md", "_headers"})
# The only files served from the model directory, whatever else an export run left there.
_MODEL_FILES = frozenset({"model.onnx", "model_meta.json"})

# Messages that the browser app repeats word for word in its own mode (web/app.js).
NON_FINITE_ERROR = "The model returned a non-finite output for this image."
ROTATE_ERROR = "rotate must be 0, 90, 180 or 270."
BUSY_ERROR = "The server is busy. Try again in a few seconds."
# The rotate parameter as it must be written in the URL: exactly one of these four texts.
_ROTATE_VALUES = {str(degrees): degrees for degrees in ROTATIONS}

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
                image_format = img.format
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
    if image_format == "BMP" and bmp_bits_per_pixel(data) == 16:
        raise HTTPException(status_code=400, detail=BMP16_ERROR)  # the browser app refuses these too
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
        # Both files are read once. The same bytes are checked here, used for every prediction,
        # and served at /model/ for the browser, so the page and the API cannot disagree.
        self.meta_bytes: bytes = meta_path.read_bytes()
        self.onnx_bytes: bytes = onnx_path.read_bytes()
        self.meta_etag = f'"{hashlib.sha256(self.meta_bytes).hexdigest()[:32]}"'
        self.onnx_etag = f'"{hashlib.sha256(self.onnx_bytes).hexdigest()[:32]}"'
        # Strict JSON and the full contract check: a file a browser could not read (NaN or
        # Infinity as a value, for example) stops the server here, with the reason.
        try:
            self.meta_dict: dict = parse_meta_json(self.meta_bytes)
            self.meta = ModelMeta.from_dict(self.meta_dict)
        except ValueError as exc:
            raise ValueError(f"{meta_path} cannot be used: {exc}") from exc
        self.spec = self.meta.spec
        # Load from bytes, as the browser does: the web app downloads model.onnx alone, so a model
        # that keeps its weights in a separate external data file must fail here too.
        try:
            self.session = ort.InferenceSession(self.onnx_bytes, providers=["CPUExecutionProvider"])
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

    def predict(self, data: bytes, debug: bool = False, rotate: int = 0) -> dict:
        """Encoded image bytes to the predict_response dict. Raises HTTPException on bad input.

        rotate turns the decoded image clockwise by 0, 90, 180 or 270 degrees before preprocessing.
        """
        if rotate not in ROTATIONS:
            raise HTTPException(status_code=400, detail=ROTATE_ERROR)
        check_image_header(data)
        t0 = time.perf_counter()
        try:
            prepared = model_input_from_bytes(data, self.spec, rotate)
        except UnsupportedImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None  # a fixed text, no file content
        except Exception:
            # Truncated or corrupt files fail here. The message never echoes file content.
            raise HTTPException(
                status_code=400, detail="The image could not be decoded. The file may be truncated or corrupt."
            ) from None
        x = prepared.tensor
        t1 = time.perf_counter()
        logits = self._run(x)
        t2 = time.perf_counter()
        if not np.isfinite(logits).all():
            raise HTTPException(status_code=500, detail=NON_FINITE_ERROR)
        response = self.meta.predict_response(logits, blank=prepared.blank)
        if debug:
            x64 = x.astype(np.float64)
            response["debug"] = {
                "logits": [float(v) for v in logits],
                "input_shape": [int(n) for n in x.shape],
                "input_mean": float(x64.mean()),
                "input_checksum": float(x64.sum()),
                # Hash of the 8-bit gray picture the model saw. The page compares it with its own.
                "input_hash": fnv1a_32(prepared.gray.tobytes()),
                "rotate": int(rotate),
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
                # Always revalidate, so a changed app file (or, after a restart, a new model) is
                # picked up at once.
                headers.setdefault("Cache-Control", "no-cache")
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _is_inside(path: str, directory: Path) -> bool:
    """True when `path` is `directory` or lies below it.

    Compares the files themselves (os.path.samefile), not their names, so a link or a file
    system that ignores letter case cannot get around the check.
    """
    candidate = Path(path)
    for p in (candidate, *candidate.parents):
        try:
            if os.path.samefile(p, directory):
                return True
        except OSError:
            continue
    return False


class _AppFiles(StaticFiles):
    """Static files of the web app, without development files, dotfiles, and the model directory.

    The model directory usually sits inside the web directory (web/model). Its two public files
    are served by the /model/ routes only. Every other way to spell a path into it, such as
    //model/x, /./model/x, /x/../model/x or /%2Fmodel/x, reaches this class, which answers 404
    for any file that resolves into the model directory.
    """

    def __init__(self, *, directory: Path, model_dir: Path, **kwargs) -> None:
        super().__init__(directory=directory, **kwargs)
        self._model_dir = model_dir

    def lookup_path(self, path: str):  # type: ignore[override]
        full_path, stat_result = super().lookup_path(path)
        if stat_result is not None and _is_inside(full_path, self._model_dir):
            return "", None
        return full_path, stat_result

    async def get_response(self, path: str, scope: Scope):  # type: ignore[override]
        parts = Path(path).parts
        if parts and (parts[0] in _UNSERVED_TOP_LEVEL or any(p.startswith(".") for p in parts)):
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


async def _capped_stream(request: Request, limit: int) -> AsyncGenerator[bytes, None]:
    """Yield the request body.

    Fails with 413 as soon as more than `limit` bytes arrive, and with 408 when the client
    sends nothing for UPLOAD_IDLE_TIMEOUT_S seconds (a stalled upload must not keep its slot).
    """
    received = 0
    chunks = request.stream().__aiter__()
    while True:
        try:
            chunk = await asyncio.wait_for(chunks.__anext__(), timeout=UPLOAD_IDLE_TIMEOUT_S)
        except StopAsyncIteration:
            return
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=408, detail=f"The upload stopped: no data arrived for {UPLOAD_IDLE_TIMEOUT_S:g} seconds. Try again."
            ) from None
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
                  file). Both are read once, here. The same bytes are served at /model/ for
                  the browser, so restart the server after replacing the files.
    web_dir       directory with the static web app, served at /; None serves the API only.
                  It may contain the model directory (web/model), but it must not be the
                  model directory or lie inside it: ValueError.
    cors_origins  origins allowed to call the API from another site. Empty (the default) sends
                  no CORS headers, so browsers allow same-origin use only.
    """
    if web_dir is not None and _is_inside(str(Path(web_dir).resolve()), Path(model_dir).resolve()):
        # Nothing but model.onnx and model_meta.json is ever served from the model directory,
        # so every file of the app would answer 404. Say so now instead.
        raise ValueError(
            f"The web directory ({Path(web_dir)}) is the model directory ({Path(model_dir)}) or lies inside it. "
            "Only model.onnx and model_meta.json are served from the model directory, so the app could not be loaded. "
            "Keep the model files in a directory of their own, for example web/model inside the web directory."
        )
    predictor = Predictor(model_dir)
    slots = asyncio.Semaphore(MAX_CONCURRENT_PREDICTIONS)
    upload_slots = asyncio.Semaphore(MAX_BUFFERED_UPLOADS)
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
    async def predict(
        request: Request,
        debug: int = 0,
        rotate: str = Query("0", description="0, 90, 180 or 270: degrees to turn the image clockwise before it is analyzed."),
    ) -> JSONResponse:
        """Predict from one ECG image (PNG, JPEG, WebP, GIF, or BMP, at most 15 MB).

        rotate: 0, 90, 180 or 270, degrees to turn the image clockwise before it is analyzed.
        Read "input" in the answer first: when input.usable is false the image is blank or was
        not recognised as a 12-lead ECG page, and the predictions should not be used.
        A prediction with "applies": false does not apply to this ECG and should not be shown
        or used; "applies_note" says why. Its "probability" and "band" are raw model values.
        """
        # The parameter is read as text, so that every value other than the four allowed ones
        # (also "abc", "90.0", an empty value, or the parameter given twice) gets the same 400
        # answer. This happens before the body is read.
        given = request.query_params.getlist("rotate")
        if not given:
            degrees = 0
        elif len(given) == 1:
            degrees = _ROTATE_VALUES.get(given[0])
        else:
            degrees = None
        if degrees is None:
            raise HTTPException(status_code=400, detail=ROTATE_ERROR)
        # The buffer slot is taken before the body is read and kept until the answer is ready,
        # so the number of uploads held in memory is bounded. When every slot is taken (for
        # example by uploads that hang), the request is turned away after a short wait.
        try:
            await asyncio.wait_for(upload_slots.acquire(), timeout=UPLOAD_SLOT_WAIT_S)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=503, detail=BUSY_ERROR, headers={"Retry-After": str(UPLOAD_RETRY_AFTER_S)}) from None
        try:
            try:
                data = await asyncio.wait_for(read_upload(request), timeout=UPLOAD_READ_TIMEOUT_S)
            except asyncio.TimeoutError:
                raise HTTPException(status_code=408, detail="The upload took too long.") from None
            async with slots:
                result = await run_in_threadpool(predictor.predict, data, bool(debug), degrees)
        finally:
            upload_slots.release()
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.api_route("/model/{name:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def model_file(name: str, request: Request) -> Response:
        """model.onnx and model_meta.json from memory, and nothing else under /model/."""
        if name not in _MODEL_FILES:
            raise HTTPException(status_code=404)
        body, etag, media_type = (
            (predictor.onnx_bytes, predictor.onnx_etag, "application/octet-stream")
            if name == "model.onnx"
            else (predictor.meta_bytes, predictor.meta_etag, "application/json")
        )
        headers = {"ETag": etag, "Content-Length": str(len(body))}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        if request.method == "HEAD":
            return Response(status_code=200, headers=headers, media_type=media_type)
        return Response(content=body, headers=headers, media_type=media_type)

    if web_dir is not None:
        if not (Path(web_dir) / "index.html").is_file():
            raise FileNotFoundError(f"{Path(web_dir) / 'index.html'} not found: web_dir must contain the web app")
        app.mount("/", _AppFiles(directory=Path(web_dir), model_dir=Path(model_dir).resolve(), html=True), name="web")
    return app
