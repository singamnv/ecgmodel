"""HTTP inference server for the exported ONNX model (CPU onnxruntime, no torch at runtime).

    .venv/bin/python -m ecgai.serve --host 127.0.0.1 --port 8000

See ecgai.serve.app for the endpoints.
"""
from ecgai.serve.app import MAX_PIXELS, MAX_UPLOAD_BYTES, Predictor, create_app

__all__ = ["MAX_PIXELS", "MAX_UPLOAD_BYTES", "Predictor", "create_app"]
