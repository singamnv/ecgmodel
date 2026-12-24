# Web app

A static page that runs the ECG image model in the browser. No build step and no external
requests: every file the page needs is in this folder.

| File | Role |
| --- | --- |
| `index.html`, `styles.css`, `app.js` | The page: input (paste, drop, file, camera), rotate, results, model card |
| `preprocess.js` | Image to model input, rotation, blank test. Mirrors `ecgai/preprocess.py` step by step |
| `meta.js` | Probabilities, bands, input check, and the result object. Mirrors `ecgai/meta.py` |
| `format.js` | How numbers and band texts are printed (no page access, tested in `tests/unit.mjs`) |
| `startup-check.js` | Shows a message if the app has not started: 3 seconds after the page loaded, or after 30 seconds when a script download hangs. Its tag must stay in front of `app.js` in `index.html` |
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

## What the page does with an image

1. Decode. Both sides follow one written rule set (top of `ecgai/preprocess.py`): 16-bit PNG
   samples keep their high byte, a PNG color key is compared at full depth and becomes white,
   transparency is composited on white. Orientation stored in EXIF is applied for JPEG and
   PNG only. EXIF in WebP and other containers, and orientation stored only in XMP, are
   ignored, because browsers and Pillow do not agree on them.

   The EXIF rule is the one Chromium follows, also for files that break the standard. JPEG:
   the first Exif segment in front of the image data. PNG: the first `eXIf` chunk in front
   of the image data. In that block the orientation is the first entry with tag 0x0112,
   type SHORT, one value, and a value from 1 to 8, in the main directory or in the Exif
   sub-directory. An entry of another type (for example LONG) or with two values does not
   count, and later segments or chunks are not read. The server reads the block by hand for
   this (Pillow's own EXIF reader is more forgiving and would turn some pictures that a
   browser does not turn).

   A BMP file with 16 bits per pixel is refused on both sides with the same message
   ("This BMP file stores 16 bits per pixel, which is not supported. Save the image as PNG
   or as a 24-bit BMP and try again."). Decoders widen its 5 and 6 bit channels to 8 bits
   in different ways, and the format is rare.
2. Rotate. The "Rotate 90 degrees" button under "Your image" turns the decoded image
   clockwise in quarter turns and runs the model again. Nothing detects a sideways page
   automatically: the user has to look at the preview. In server mode the page sends
   `rotate=0|90|180|270` and the server turns the image with the same exact operation.
3. Letterbox to the model size, then the input check:
   - Blank test: a fixed integer rule on the gray picture (the gray range without the
     brightest and darkest 0.1% of pixels is under 16 levels). Same result in the browser
     and on the server. The rule looks at the picture the model receives, after the
     downscale, so a real picture with very low contrast also counts as blank: for example
     thin colored lines on a dark screen, one pixel wide in a full screenshot. The note on
     the page says so, and says what helps: a tighter crop around the ECG or a photo with
     more contrast.
   - ECG page check: the hidden model head `aux_ecg_page`, used only when the metadata has
     an `input_check` block. It is never listed as an estimate.
   When the image is blank or fails the page check, the rows show no percentages and no
   bands, and the page says why. For the page check there is a "Show estimates anyway"
   button, because that check is a model and can be wrong. There is none for a blank image.
4. Results. Each row shows the percentage, the band, and one sentence that says what the
   band meant on validation data. An opened row lists all three bands with their counts and
   the sensitivity and specificity at both cuts, taken from held-out test data when the
   metadata has it (the text names the split).

In server mode the page compares its own model input with the server's (a hash in the
answer). If they differ, the local picture is not shown as "What the model sees" and the
caption says that the server decoded the file differently.

Limits to know:

- Browser and server were compared in Chromium only (version 159). Other browsers can
  decode some files differently (for example color-managed images, or EXIF blocks that break
  the standard); the page cannot detect that in the default mode, where no server is
  involved.
- Two kinds of damaged PNG are read by one side and refused by the other. This is about
  whether the file can be read at all, not about orientation: a PNG whose `eXIf` chunk has a
  wrong checksum (Chromium drops the chunk and shows the picture, the server refuses the
  file), and a PNG with a chunk in front of its header chunk (Chromium refuses the file, the
  server reads it).
- The probability formula (sigmoid) can differ between Python, JavaScript and other
  implementations by a few units in the last place of the number (measured: at most 2.2e-16
  on 4554 values). This cannot change a band in practice, because the band cuts are stored
  as midpoints between two neighboring scores.
- The placeholder model's page check is a fixed brightness rule (bright pictures pass, dark
  ones are turned away). It exists so that the three states of the page can be tested and
  does not recognise ECGs.
- A trained page check learns from generated non-ECG pictures, so real pictures can be
  judged wrongly in both directions. An export without an `input_check` block gives
  `ecg_page: null`, and then only the blank test can withhold the estimates.
- The counts in the band texts are images, not patients: the export counts a clean and a
  photographed picture of each ECG.

## Model files

The export must write a single-file `model.onnx`: weights inside the file, no external data
file next to it. The browser downloads `model.onnx` alone, and `ecgai.serve` refuses a model
with a side file at startup for the same reason. The model has input `image` float32
`[N, 1, H, W]` and output `logits` float32 `[N, T]`; `model_meta.json` is written by
`ecgai.meta.ModelMeta` (schema version 2). The page reads task names, calibration, thresholds,
the input check, metrics, datasets, and the disclaimer from the metadata.

`model_meta.json` is checked the same way by the server at startup and by the page when it
loads, and both refuse a file that does not fit:

- It must be strict JSON. `NaN`, `Infinity` and `-Infinity` are not JSON (a browser cannot
  read such a file), and no number anywhere in the file may be too large to be finite.
  Write a missing value as `null`.
- Unknown keys and missing required keys are errors, at the top level and in every task.
  The message names the key.
- The `preprocess` block needs `height` and `width` as whole numbers of 1 or more, a finite
  `mean`, and a finite `std` above 0.
- A band is only given when both cuts (`sens90.threshold`, `spec90.threshold`) are finite
  numbers. `risk_band` in Python and `riskBand` in JavaScript return no band otherwise.

One check exists only in Python: every task key must be in the task registry
(`ecgai/tasks.py`). The page has no copy of the registry.

To change the model, replace the two files and restart `ecgai.serve`. The server reads and
checks both files once at startup and serves `/model/model.onnx` and
`/model/model_meta.json` from those bytes, so that the browser and `/api/predict` always use
the same pair. Files replaced while the server runs are ignored until the restart. Nothing
else in the model directory is served, under any spelling of the path, also when the model
directory is inside the web directory. The other way round does not work: the server refuses
to start when the web directory is the model directory or lies inside it, because then the
page itself could not be served.

## Server limits (`/api/predict`)

- `rotate` must be exactly `0`, `90`, `180` or `270`. Any other value (`abc`, an empty value,
  `90.0`, the parameter given twice) is answered with 400 and "rotate must be 0, 90, 180 or
  270.". Without the parameter the image is not turned.
- At most 8 uploads are held in memory at a time. A further request waits up to 2 seconds
  for a free place and is then answered with 503, "The server is busy. Try again in a few
  seconds.", and the header `Retry-After: 5`.
- An upload that sends nothing for 10 seconds is cut off with 408. The whole upload may
  take 60 seconds at most (also 408). So uploads that hang free their places after 10
  seconds and cannot block other requests for longer than the 2 second wait.
- Files over 15 MB get 413. A file that cannot be decoded, and a 16-bit BMP, get 400.

`scripts/make_dummy_model.py` writes the placeholder in `web/model/`: random weights, invented
metrics and thresholds, marked as untrained in its notes and on the page.

Tested here: `torch.onnx.export(..., dynamo=False, opset_version=17)` of timm ConvNeXt
models writes one file that loads in the browser. In torch 2.16 the exporter's defaults are
`dynamo=True, external_data=True`, where `external_data=True` means the weights go to a
side file; pass `external_data=False` on that path.

## Tests

```
node web/tests/preprocess_parity.mjs    # preprocess.js, meta.js, format.js against the Python code, no browser
node web/tests/e2e.mjs                  # Chromium against a live ecgai.serve, all input paths
node web/tests/e2e.mjs --screenshots DIR
node web/tests/unit.mjs                 # format.js and the band rule alone (also run by preprocess_parity.mjs)
```

`preprocess_parity.mjs` requires identical results between JavaScript and Python for the
letterbox (cv2 area and bilinear resize), the normalization, the transparency composite,
EXIF orientation (JPEG and PNG, with the header readers of both sides run on about 130
hand-made files from `web/tests/exif_variants.py`), rotation, the blank test, the band rule
(also with cuts that are not numbers), metadata validation (about 150 changed files), and
the result object. For the sigmoid it compares a few thousand seeded random values and
prints the largest difference; up to 4 units in the last place are allowed. `e2e.mjs` needs
Playwright with Chromium installed globally; it generates its images with
`web/tests/make_fixtures.py` when they are missing. It compares the model input of every
fixture (among them 16-bit and color-key PNGs, files with ignored orientation, and EXIF
blocks that break the standard) between the browser, the server, and `ecgai.preprocess`,
decodes the hand-made EXIF files in Chromium and compares each with the Python decode,
and walks through the page states: usable image, blank image, a picture with very low
contrast, not an ECG, a failed run after a good one, a refused 16-bit BMP, rotation, a
server that decodes differently, a model that returns a value that is not a number, files
that fail to load at startup, and a script download that never ends. That last case has to
wait for the 30 second limit of the startup check, so the whole run takes a little over
half a minute.

## Updating onnxruntime-web

Change the version in `package.json`, then run `node web/scripts/vendor-ort.mjs` and rerun
`e2e.mjs`. The script downloads the npm package with `npm pack` and copies three files.
