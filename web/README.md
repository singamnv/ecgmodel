# Web app

A static page that runs the ECG image model in the browser. No build step and no external
requests: every file the page needs is in this folder.

| File | Role |
| --- | --- |
| `index.html`, `styles.css`, `app.js` | The page: input (paste, drop, file, camera), results, model card |
| `preprocess.js` | Image to model input. Mirrors `ecgai/preprocess.py` step by step |
| `meta.js` | Probabilities, bands, and the result object. Mirrors `ecgai/meta.py` |
| `model/model.onnx`, `model/model_meta.json` | The exported model (contract: `ecgai/meta.py`) |
| `vendor/ort/` | onnxruntime-web runtime files (WebAssembly backend only), see `manifest.json` there |

## Run

```
.venv/bin/python scripts/make_dummy_model.py     # only if web/model/ is empty (placeholder model)
.venv/bin/python -m ecgai.serve --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The image is decoded, preprocessed, and scored on the device; it
is not uploaded.

Any static file server also works (for example `python -m http.server --directory web`),
because the page only needs the files in this folder. Two differences from `ecgai.serve`:

- Threads: the Python server sends the cross-origin isolation headers
  (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`)
  that browsers require for multi-threaded WebAssembly. Without them the model runs on one
  thread. Add the two headers on your static host to get threads.
- `?server=1` needs the `/api` endpoints, so it only works with `ecgai.serve`.

Query options: `?server=1` sends the image to `/api/predict` instead of running the model in
the browser (old devices, parity tests). `?threads=N` caps the WebAssembly thread count.

## Model files

The export must write a single-file `model.onnx`: weights inside the file, no external data
file next to it. The browser downloads `model.onnx` alone, and `ecgai.serve` refuses a model
with a side file at startup for the same reason. The model has input `image` float32
`[N, 1, H, W]` and output `logits` float32 `[N, T]`; `model_meta.json` is written by
`ecgai.meta.ModelMeta`. Replacing the two files is all that is needed: the page reads task
names, calibration, thresholds, metrics, datasets, and the disclaimer from the metadata.

Tested here: `torch.onnx.export(..., dynamo=False, opset_version=17)` of timm ConvNeXt
models writes one file that loads in the browser. In torch 2.16 the exporter's defaults are
`dynamo=True, external_data=True`, where `external_data=True` means the weights go to a
side file; pass `external_data=False` on that path.

## Tests

```
node web/tests/preprocess_parity.mjs    # preprocess.js and meta.js against the Python code, no browser
node web/tests/e2e.mjs                  # Chromium against a live ecgai.serve, all input paths
node web/tests/e2e.mjs --screenshots DIR
```

`preprocess_parity.mjs` requires identical bytes between JavaScript and Python for the
letterbox (cv2 area and bilinear resize), the normalization, the transparency composite, and
EXIF orientation. `e2e.mjs` needs Playwright with Chromium installed globally; it generates
its images with `web/tests/make_fixtures.py` when they are missing.

## Updating onnxruntime-web

Change the version in `package.json`, then run `node web/scripts/vendor-ort.mjs` and rerun
`e2e.mjs`. The script downloads the npm package with `npm pack` and copies three files.
