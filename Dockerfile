# CPU inference server and static web app for the ECG image model.
#
#   docker build -t ecgai-serve .
#   docker run --rm -p 8000:8000 ecgai-serve
#   open http://localhost:8000
#
# The image holds only what serving needs: onnxruntime (CPU), the shared preprocessing, the
# web app, and the exported model in web/model/. No torch, no timm, no training code.
# web/model/ must contain model.onnx and model_meta.json before building (a real export, or
# the placeholder from scripts/make_dummy_model.py).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Runtime dependencies only, pinned to the versions the test suite ran against. Deliberately
# not "pip install .": the project metadata also lists the training stack (torch, timm, ...).
RUN pip install \
    fastapi==0.168.4 \
    uvicorn==0.58.0 \
    python-multipart==0.0.37 \
    onnxruntime==1.32.0 \
    numpy==2.5.5 \
    pillow==13.0.0 \
    opencv-python-headless==5.1.0.95

# The package modules the server imports (ecgai.serve -> ecgai.meta -> ecgai.preprocess, ecgai.tasks).
COPY ecgai/__init__.py ecgai/meta.py ecgai/preprocess.py ecgai/tasks.py ecgai/
COPY ecgai/serve/ ecgai/serve/

# The static web app, without its tests and tooling.
# Every file that index.html loads or that a script imports must be listed here
# (tests/test_serve.py::test_dockerfile_copies_every_file_the_page_loads checks it).
COPY web/index.html web/styles.css web/favicon.svg web/app.js web/format.js web/meta.js web/preprocess.js web/startup-check.js web/
COPY web/vendor/ web/vendor/
COPY web/model/ web/model/
# The sample ECGs behind "Try a sample ECG" (pages drawn from PTB-XL, CC BY 4.0; written by
# scripts/make_web_samples.py). To build an image without samples, remove the next line: the
# page then does not show the row and works as before.
COPY web/samples/ web/samples/

RUN useradd --system --uid 10001 --no-create-home ecgai
USER ecgai

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"]

CMD ["python", "-m", "ecgai.serve", "--host", "0.0.0.0", "--port", "8000"]
