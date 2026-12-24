# Web app

A static page that runs the ECG image model in the browser. No build step and no external
requests: every file the page needs is in this folder.

| File | Role |
| --- | --- |
| `index.html`, `styles.css`, `app.js` | The page: input (paste, drop, file, camera), rotate, results, model card |
| `preprocess.js` | Image to model input, rotation, blank test. Mirrors `ecgai/preprocess.py` step by step |
| `meta.js` | Probabilities, bands, input check, which estimates apply, and the result object. Mirrors `ecgai/meta.py` |
| `format.js` | How numbers and band texts are printed, and the fixed lines under row names (no page access, tested in `tests/unit.mjs`) |
| `startup-check.js` | Shows a message if the app has not started: 3 seconds after the page loaded, or after 30 seconds when a script download hangs. Its tag must stay in front of `app.js` in `index.html` |
| `model/model.onnx`, `model/model_meta.json` | The exported model (contract: `ecgai/meta.py`) |
| `samples/` | Four sample ECG pages and `samples.json`, for the row "Try a sample ECG" (see below) |
| `vendor/ort/` | onnxruntime-web runtime files (WebAssembly backend only), see `manifest.json` there |

## Run

```
.venv/bin/python -m ecgai.serve --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The image is decoded, preprocessed, and scored on the device; it
is not uploaded. The server uses the trained model in `web/model/`. Do not run
`scripts/make_dummy_model.py` without `--out` here: it would replace that model with the
placeholder (see "Model files").

Any static file server also works (for example `python -m http.server --directory web`),
because the page only needs the files in this folder. Two differences from `ecgai.serve`:

- Threads: the Python server sends the cross-origin isolation headers
  (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`)
  that browsers require for multi-threaded WebAssembly. Without them the model runs on one
  thread. `web/_headers` lists these and the other security headers of the server (among
  them the Content-Security-Policy that keeps the page from loading or sending anything
  outside its own site) in the format that Cloudflare Pages and Netlify read. On another
  static host, set the same headers in its configuration.
- `?server=1` needs the `/api` endpoints, so it only works with `ecgai.serve`.

To put the page online as a static site, publish these files and folders of `web/`:
`index.html`, `styles.css`, `favicon.svg`, `app.js`, `format.js`, `meta.js`, `preprocess.js`,
`startup-check.js`, `_headers`, `vendor/`, `model/` and `samples/`. The folders `tests/` and
`scripts/` are for development and are not needed online.

Query options: `?server=1` sends the image to `/api/predict` instead of running the model in
the browser (old devices, parity tests). `?threads=N` caps the WebAssembly thread count.

Privacy: in the default mode the picture stays in the browser. In server mode, and for every
other client of `/api/predict`, the picture is sent to the server, which keeps it in memory
only. The page asks the user to crop or cover the patient's name and numbers before a
picture is shared or sent to a server API. Nothing removes them automatically.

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
   clockwise in quarter turns and runs the model again. Nothing turns a sideways or
   upside-down page automatically, and the user must not rely on the input check for it (see
   "Limits to know"): the user has to look at the preview. In server mode the page sends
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
   - A row whose estimate does not apply to this ECG (`"applies": false` in the result, see
     "Result object") shows no percentage, no band and no bar. It says "Not shown. This
     estimate is defined only for sinus rhythm ECGs. The model flags this ECG for atrial
     fibrillation, flutter, or paced rhythm." The summary for screen readers leaves such rows
     out and says how many are not shown.
   - Six rows carry a fixed line under the name (`ROW_SCOPE` in `format.js`, see "Row
     lines" below). A row that is not shown does not print it.
   - After "Show estimates anyway" every row with a number carries the tag "input check
     overridden", and the chips and bars are drawn in one muted color instead of their band
     colors. So the rows stay marked when the note at the top has scrolled out of view. The
     mark goes with the next picture or turn. There is no button that hides the numbers
     again. The keyboard focus moves to the heading "Results" and the page does not scroll,
     so on a phone the note and the numbers stay where the button was tapped.
   - Two cuts that would print as the same number get decimals until they differ (cuts of
     15.44% and 15.49% print as "15.4%" and "15.5%", not as "15%" twice). The percentage of
     the row gets decimals when it would otherwise stand on the wrong side of a printed cut.
   - After a new image the results heading, the two previews with the Rotate button, and
     the first number must stand in the window together. When they do, nothing moves. When
     they do not (a phone, or a low desktop window), the page scrolls to the top of the
     results panel, without animation for users who ask for reduced motion. A turn with the
     Rotate button does not scroll.

Where things are on the page:

- The two previews ("Your image" with the Rotate button, and "What the model sees") stand at
  the top of the results panel, above the numbers. Under them the page says: "Check the
  right-hand picture before you read the numbers: one whole ECG page, upright, straight, and
  legible. Do not rely on the input check to notice a sideways or upside-down page: it was
  tested on generated pages only. If the preview is not upright, use Rotate. If part of the
  page is missing or unreadable, crop or retake the image."
- Above the first row one paragraph is always shown: "Not tested on real pictures. Every
  number below was measured on ECG pages drawn by a computer. No real photo, scan, or
  printout has been tested, so accuracy on your image is unknown. The input check does not
  reliably notice two ECGs in one picture, half a page, a small page in a large picture, or
  a page rotated by 15 to 20 degrees: compare "What the model sees" with one whole, upright
  ECG page before you read a number." The word "reliably" stands there because the check
  does stop some of these pictures. In `reports/stress_test.json` it passed 96% to 99% of
  the pictures with two ECGs, 88%, 30% and 8% of the pages with the left, the right and the
  top half cut off, 80% of the pages at half the picture width, 94% of the pages rotated by
  15 degrees and 72% of those rotated by 20 degrees.
- Messages (a refused file, a failed run) appear in one box directly under the upload box
  with its buttons. When that box is outside the window, the page scrolls to it.
- A file that cannot be used leaves no picture on screen. This holds for an empty file, a
  file over 15 MB, a file that is not a readable image, a 16-bit BMP, and in server mode a
  file the server answers with 400 or 413. The previews and the Rotate button are hidden,
  the rows show no numbers, and the message says why. When a picture was on screen before,
  the message ends with "The earlier picture and its result are no longer shown." So the
  result on screen always belongs to the last file that was given. A failure that is not
  about the file (a busy server, a lost connection, a model output that is not a number)
  keeps the picture and the Rotate button. A paste without an image and a sample that fails
  to download hand in no file, so the picture and the result on screen stay.
- When the browser cannot draw a file as "Your image", the frame stays empty (no broken
  picture icon). This can only stay on screen in server mode, where the server reads the
  file itself.
- Shape note. When the picture is much wider or taller than one ECG page, a yellow note
  stands above the rows: "Check the preview. This picture is much wider or taller than one
  ECG page. It may show two ECGs, half a page, or a page that does not fill the picture. The
  estimates below are then wrong." The rule: width divided by height of the picture as the
  model sees it (after a turn with the Rotate button, before padding) is under 0.8 or over
  2.6 (`PAGE_SHAPE` in `app.js`). Two pages side by side (2808 x 988) and half a page
  (702 x 988) are outside these limits; the four samples are inside. The note stands next
  to numbers only: a picture that the input check turns away gets it after "Show estimates
  anyway". With the shipped model that happened to the left half of the sample "Normal
  ECG"; the right half passed the input check and got the note at once. The note
  follows the Rotate button and goes with the next picture. It does not notice a rotated
  page or a page at half the picture width in a picture of usual shape. A single page can
  get the note too: of
  2,000 evaluation pages drawn with `ecgai.render` (1,000 each of the profiles `eval_photo`
  and `eval_varied`), 10 were outside the limits, 9 of them tall layouts under 0.8.
  In server mode the note uses the size this browser decoded, because the answer of the
  server does not carry the size of the picture. So in server mode there is no shape note
  for a file that the server can read and this browser cannot.
- On a wide window the input panel stays in view while the results scroll. It is never
  taller than the window: when its content is, the panel scrolls inside, so that every part
  of it can be reached.

Row lines. Each line has two parts. The first part holds for any model trained on these
datasets and is always shown. The second part quotes test results of one export. It is shown
only when the loaded metadata (`model/model_meta.json`, or `api/meta` in server mode) has the
`model_name` and the `created_utc` of `MEASURED_ON` in `format.js`, now
`image_cpu_convnext_atto` and `2026-12-24T18:54:24Z`. `node web/tests/unit.mjs` fails when
`web/model/model_meta.json` is another export. Then measure the numbers again, rewrite the
second parts, and update `MEASURED_ON`. Until that is done the page shows the first parts
only.

| Row | Always shown | Added for the measured export |
| --- | --- | --- |
| Occlusion MI | "Calibrated to ECGs taken within 24 hours before angiography at one hospital, where about 1 in 10 is an occlusion MI. A high value mostly means that an acute MI is likely, not that the artery is occluded. A low value excludes nothing." | "About 6% of the low band test ECGs came with an acute MI (30 of 489)." |
| New AF within 1 year, within 5 years | "Only for sinus rhythm ECGs of patients without known atrial fibrillation. Check the rhythm yourself: this row is hidden only when the model flags atrial fibrillation, flutter, or pacing, and that flag can miss. On such an ECG the number means nothing. Calibrated to hospital patients who had another ECG at the same hospital 1 year or more later." (the second row says "5 years") | "The flag missed about 1 in 7 test ECGs in atrial fibrillation, and likely more on rotated or faint pictures." |
| Acute MI | "A hospital diagnosis, not an ECG reading. Calibrated to patients sent to angiography (ECGs up to 7 days before it), where about 15% had an acute MI." | nothing |
| Acute MI pattern | "No band: too few examples. The label is rare (about 1 in 130 ECGs), so the percentage stays small even when the pattern is there. A small number does not exclude ST elevation." | "Of the 14 labeled test ECGs, 8 scored below 5%. ECGs without the label score about 0.02%." |
| Low QRS voltage | "No band: too few examples. The label is rare (about 1 in 120 ECGs), so the percentage stays small even when it is there." | "The 18 labeled test ECGs scored about 5% (none above 20%). ECGs without the label score about 0.3%." |

The sentence "No band: too few examples." at the start of the last two lines is shown only
when the loaded model stores no cuts for that row. The shipped model stores none for these
two rows. A model that stores cuts for such a row draws a band on it, and the line then
starts with "The label is rare".

Where the numbers come from: "30 of 489" is `omi_by_acute_mi` in
`reports/export_report.json` (test, low band). "About 1 in 10" and "about 15%" are the
validation counts in `model_meta.json` (82 of 741 and 263 of 1,729). "1 in 130" and "1 in
120" are 14 of 1,824 and 18 of 2,198 labeled test ECGs in `model_meta.json`. "1 in 7" (the
rule did not fire on 49 of 361 test ECGs labeled atrial fibrillation), "8 scored below 5%",
"about 5%" (median 5.5%, largest 18.8%) and the scores of ECGs without the label (medians
0.02% and 0.3%) were computed from the test scores of that export
(`runs/image_cpu_convnext_atto/export_logits.npz`, clean pages). "Likely more on rotated or faint
pictures" is `reports/stress_test.json`: of the ECGs in atrial fibrillation, 88% stay in
the high band of the AF row on a straight page, 51% at 15 degrees of rotation, and 47% with
a strong pink grid and thin traces. The 7 day window of the acute MI row is stated in
`ecgai/data/chongqing.py`.

The two band sentences that could be read as a verdict end with a plain statement. Low:
"Low: below the 6.1% cut. 8 of the 82 validation ECGs with the finding scored this low, and
they are 8 of the 449 ECGs in this band (1.8%). Low is not a rule-out." High: "High: at or
above the 25% cut. 47 of the 112 validation ECGs in this band had the finding (42%), 65 did
not. High is not a rule-in." (the occlusion MI row of the shipped model).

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
- The counts in the band texts are ECGs, not patients. The export uses one picture per ECG
  for them: the clean page for about half of the ECGs and the simulated photo for the others.
- No real photo, scan, or printout from an ECG machine has been tested. Every number on the
  page was measured on ECG pages drawn by a computer from stored signals, some with
  simulated photo effects. The first item of "How to read these numbers" says so.
- The input check has gaps, and a picture that slips through gets worse or wrong estimates
  without a warning. The page lists what the picture must look like, next to the upload box
  and with the reasons in the last item of "How to read these numbers": one ECG per picture,
  the ECG page fills the picture, the page is upright and straight (more than about 10
  degrees of rotation makes the estimates worse), 10 mm/mV and 25 mm/s (the model does not
  read the calibration pulse; at 50 mm/s atrial fibrillation is under-read and first degree
  AV block is over-read), all 12 leads in view, traces clearly darker than the grid. The
  paragraph above the first row repeats the main gaps, and the shape note catches some
  pictures of unusual shape (see "Where things are on the page").
- A sideways or upside-down page must be turned with the Rotate button. Do not rely on the
  input check to notice it: it was tested on generated pages only. In
  `reports/stress_test.json` the check of the shipped model turned away all 370 pages
  turned by 90 degrees, all 370 turned by 270 degrees, and 369 of 370 upside-down pages.
  No real photo is among them. `scripts/check_web_model.py` reports how many of its 13
  clean ECG pages are turned away after a turn by 90, 180 and 270 degrees. Read that line
  after every export.
- Each row is calibrated on its own set of ECGs, so rows cannot be compared. The occlusion
  MI percentage can be higher than the acute MI percentage, although every occlusion MI is
  an acute MI.

## Result object

`/api/predict` and the page use one result object. Its contract is the module text of
`ecgai/meta.py` (`ModelMeta.predict_response`); `predictResponse` in `meta.js` builds the same
object with the same key order.

```
{"model": {...}, "input": {"blank", "ecg_page", "ecg_page_probability", "usable"},
 "predictions": [{"key", "name", "group", "kind", "description", "probability", "band",
                  "applies", "applies_note" (only when applies is false),
                  "metrics", "thresholds", "train_sources"}],
 "unavailable": [...], "disclaimer": "..."}
```

- `input.usable`: read it first. When it is false the image is blank or was not recognised
  as a 12-lead ECG page, and no prediction should be shown or used.
- `applies`: true or false, on every prediction. It is false for the two AF risk estimates
  (`af_risk_1y`, `af_risk_5y`) when, in the same result, the head `afib_flutter` or the head
  `paced` is in its `high` band. These estimates are defined only for sinus rhythm ECGs
  without pacing; on an ECG in atrial fibrillation or with pacing their output means
  nothing. A gate head that is not trained, or that has no thresholds (band `null`), never
  sets `applies` to false.
- `"applies": true` does not confirm sinus rhythm. The rule uses the model's own rhythm
  heads. An ECG in atrial fibrillation or with pacing that neither head puts in its `high`
  band keeps `"applies": true` on the two AF risk estimates. A sinus rhythm ECG loses them
  when a rhythm head is in its `high` band by mistake.
- `applies_note`: only on a prediction with `"applies": false`. The text is "This estimate is
  defined only for sinus rhythm ECGs. The model flags this ECG for atrial fibrillation,
  flutter, or paced rhythm."
- `probability` and `band` of such a prediction stay in the object as the model returned
  them. A client must not show or use them. The page shows "Not shown." and the note.

The lists and the note are defined once per language: `SINUS_ONLY_TASKS`,
`RHYTHM_GATE_TASKS` and `APPLIES_NOTE` in `ecgai/meta.py` and in `meta.js`. The tests compare
the two files.

## Sample ECGs

Under the upload box the page shows the row "Try a sample ECG" with one button per sample.
A click downloads that picture from this site and hands it to the same code as a pasted
image, so everything after that is the same: preview, Rotate, input check, results. It works
in both modes (in server mode the picture is then sent to `/api/predict` like any other) and
on a plain static host. The page asks for `samples/samples.json` when it loads; when the file
is missing or cannot be used, the row is not shown and nothing else changes.

```
.venv/bin/python scripts/make_web_samples.py     # writes web/samples/ again (needs data/processed/ptbxl)
```

| File | Label from PTB-XL | Page |
| --- | --- | --- |
| `normal.png` | Normal ECG (ECG 473) | clean page |
| `afib.png` | Atrial fibrillation (ECG 8215) | clean page |
| `lbbb.jpg` | Left bundle branch block (ECG 10130) | simulated photo |
| `old_mi.jpg` | Old anteroseptal myocardial infarction (ECG 4576) | simulated photo |

- All four are ECGs of the PTB-XL test split, so the model did not see them in training.
  Each has one finding only in the labels, and was picked by its label and by how readable
  the page is, not by what a model says about it. The script checks the split and the labels
  against the signal store and stops when they do not fit.
- The captions say "(cardiologist label)": the label is what the PTB-XL cardiologists wrote,
  not the model's answer. The model can disagree with it, and the page shows what the model
  says.
- The photo style of `ecgai.render` can print made-up header text (measurements, statements)
  that has nothing to do with the ECG. The two photo samples use seeds whose page carries no
  such text, and the script stops if a change in the renderer gives those seeds another
  style. Look at the pictures again after every change of `ecgai/render`.
- License: PTB-XL is published under CC BY 4.0. The page prints "Sample pages are drawn from
  PTB-XL recordings (Wagner et al., Sci Data 2020, CC BY 4.0)." under the buttons, and
  `samples.json` carries the full citation, the license, the link to the dataset, and a note
  on what was changed. Keep both when the samples change. Do not add pages drawn from
  MIMIC-IV-ECG or from the Chongqing dataset. The project ships pages from PTB-XL only.
- `samples.json` lists, per sample, `file` (a plain file name in this folder), `label` (the
  button text), `caption`, and `style` ("clean page" or "simulated photo"). The button of a
  sample whose style holds the word "photo" reads "<label>, simulated photo", because no
  real photo is among the samples. The Docker image copies the folder
  (`COPY web/samples/ web/samples/`).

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

`scripts/make_dummy_model.py --out DIR` writes a placeholder model for tests: random weights,
invented metrics and thresholds, marked as untrained in its notes and on the page. Without
`--out` it writes into `web/model/` and replaces the trained model there.

## Server limits (`/api/predict`)

A program sends the picture as a multipart form with one file field named `image`. With the
server from "Run" (port 8000 unless `--port` says otherwise):

```
curl -F "image=@ecg.png" "http://127.0.0.1:8000/api/predict?rotate=0"
```

The answer is the result object above. `/api/openapi.json` describes the endpoints.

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

Tested here: `torch.onnx.export(..., dynamo=False, opset_version=17)` of timm ConvNeXt
models writes one file that loads in the browser. In torch 2.16 the exporter's defaults are
`dynamo=True, external_data=True`, where `external_data=True` means the weights go to a
side file; pass `external_data=False` on that path.

## Tests

```
node web/tests/preprocess_parity.mjs    # preprocess.js, meta.js, format.js against the Python code, no browser
node web/tests/e2e.mjs                  # Chromium against a live ecgai.serve, all input paths
node web/tests/e2e.mjs --screenshots DIR
node web/tests/unit.mjs                 # format.js, the band rule, the rule for "applies", and the row lines against web/model/
.venv/bin/python scripts/check_web_model.py     # the model in web/model/: Python, server and browser must agree
```

`preprocess_parity.mjs` and `e2e.mjs` run Python: `.venv/bin/python` of this repository, or
the interpreter named in the environment variable `ECGAI_PYTHON` (for example
`ECGAI_PYTHON=/path/to/python node web/tests/e2e.mjs`). It needs the packages of the
project. When the interpreter cannot be started, both tests say so and name the variable.

`unit.mjs` has two parts. The first part reads no file, and `preprocess_parity.mjs` runs it
too. The second part runs only with `node web/tests/unit.mjs`: it reads
`web/model/model_meta.json` and fails when that file is not the export named in
`MEASURED_ON` (see "Row lines"). It also checks the counts in the row lines that the
metadata and `reports/export_report.json` hold.

The other two tests do not use `web/model/`. `preprocess_parity.mjs` and `e2e.mjs` write the
placeholder model (`scripts/make_dummy_model.py`) into a temporary folder on every run. The
server of `e2e.mjs` is started with `--model-dir` on that folder, and its static host serves
a temporary folder that links the app files and that model. So the tests give the same
result whatever model is in `web/model/`, also a real one. `web/tests/reference.py` takes
`--model-dir` and writes its own placeholder without it. In the placeholder the two AF risk
heads are not trained, so the rule for `applies` can never fire there. For that rule
`reference.py` writes copies of the placeholder metadata (`sinus_rule_metas`, and the
subcommand `sinus-rule` for model folders) in which those heads are trained and the two
rhythm heads sit in a fixed band, whatever the picture. One Python test reads `web/model/`
on purpose (`test_shipped_web_model_is_loadable_if_present` in `tests/test_serve.py`): it
only requires that the model there loads and answers.

The real model is checked by `scripts/check_web_model.py` (with `web/tests/real_model.mjs`
for the browser part). Run it after every export, on the folder that goes online:

```
.venv/bin/python scripts/check_web_model.py EXPORT_DIR                                             # the folder that ecgai.train.export wrote
.venv/bin/python scripts/check_web_model.py --export-report EXPORT_DIR/export_report.json          # web/model after the copy
.venv/bin/python scripts/check_web_model.py MODEL_DIR --keep DIR                                    # keep the pictures and results.json
```

First it checks that `model.onnx` and `model_meta.json` are the two files of one export, by
their SHA-256 in `export_report.json` (the one next to the model, or the one named with
`--export-report`). This matters because all three paths below read the same two files: with
the metadata of another model they would still agree with each other, and the page would
show one model's outputs with another model's calibration and cuts. Without a report the
check says that the pairing was not checked. The placeholder model is refused unless
`--allow-placeholder` is given.

Then it draws 56 fixed pictures (13 PTB-XL test ECGs as a clean page, a simulated photo and
a varied page, and 17 pictures that are not a 12-lead ECG page), adds the four sample ECGs
of the page, and sends each one through
Python (`ecgai.preprocess`, onnxruntime, `ecgai.meta`), through `/api/predict` of a server it
starts with that model, and through the page in Chromium in browser mode. It requires the
same input verdict on all three, the same probability for every trained head within 0.001
(also the hidden ones), the same rows marked with `"applies": false`, and that the page
shows what the result says: numbers for a usable picture, the note and no numbers otherwise,
and "Not shown" without number, band and bar in a row that does not apply. It then reports,
as information only, how many ECG pages pass the input check and how many other pictures are
turned away, next to the rates in `model_meta.json`; how many of the 13 clean ECG pages are
turned away after a turn by 90, 180 and 270 degrees; and a small table: for every head on
the page, the mean probability on the ECGs labeled positive and on those labeled negative.
With so few pictures these numbers only show whether the model behaves sensibly in the app.
Last, it prints what the model says about each sample ECG of the page, with a warning when
the input check turns a sample away (a user who clicks that sample would see no estimates)
and with the rows that are not shown for that sample.
Read these lines before the samples go online, so that you know what a user sees after a
click. The samples were picked by their labels, not by a model's answers, so the model can
disagree with a caption.
Exit code 0: the three paths agree. 1: they do not, or the model does not load. 2: the check
could not run (no PTB-XL signal store, no Node, no Playwright). It takes about a minute and
needs no knowledge of the model beyond `model_meta.json`.

`preprocess_parity.mjs` requires identical results between JavaScript and Python for the
letterbox (cv2 area and bilinear resize), the normalization, the transparency composite,
EXIF orientation (JPEG and PNG, with the header readers of both sides run on about 130
hand-made files from `web/tests/exif_variants.py`), rotation, the blank test, the band rule
(also with cuts that are not numbers), metadata validation (about 150 changed files), and
the result object, also for metadata in which the rule for `applies` fires and does not
fire. It compares the constants of that rule in `ecgai/meta.py` and `meta.js`. For the sigmoid it compares a few thousand seeded random values and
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
wait for the 30 second limit of the startup check, so the whole run takes about a minute.
For the rule about sinus rhythm ECGs it opens the page with six
changed copies of the placeholder metadata: a rhythm head in its high band (the two AF risk
rows show no percentage, no band and no bar, with the reason, in browser mode, in server
mode on a second server, after "Show estimates anyway" and after a turn), and rhythm heads
that are low, intermediate, without thresholds or not trained (the rows show their
percentage and their own line about sinus rhythm). It also checks the page texts near the
upload box, above the first row and in "How to read these numbers", and the row lines: the
first parts for the placeholder, and both parts for metadata that carries the name and date
of `MEASURED_ON`, in browser mode and in server mode. "No band: too few examples." must
show only for a model without cuts for the row. The "Type" line of the opened occlusion MI
row must name the finding at angiography. Layout: a phone-sized window (the
page scrolls to a new result with the previews and the Rotate button in view, without
animation under reduced motion; the message about a refused file is scrolled into view;
"Show estimates anyway" leaves the page where it is), a
1366 x 768 window (after a sample the previews, the Rotate button and the first number are
in view together; the message about a refused file is inside the window; the input panel
can be reached to its end at 1366 x 768, 1280 x 900 and 1024 x 768), and that the metrics
table of an opened row fits its box in a desktop window. Refused files (cut in half, a text
file, an empty file, a file of 16 MB, a 16-bit BMP in both modes) must leave no picture, no
broken picture icon and no Rotate button, and must say when an earlier result was removed,
and only then. A failure that is not about the file (a model output that is not a number,
a server that answers 503) must keep the picture and the Rotate button. The shape note
must show for two pages side by side, for half a page and for a page turned on its side,
not for one page, must follow the Rotate button, and must go with the next picture, in both
modes. After "Show estimates anyway" every row must carry the tag and lose its band
colors. For the sample ECGs it clicks every sample button and requires the same model
input and the same shown result as for the same file dropped or chosen by hand (browser
mode, server mode, and the static host), and it checks that the row is not shown when
`samples.json` is missing or unusable.

## Updating onnxruntime-web

Change the version in `package.json`, then run `node web/scripts/vendor-ort.mjs` and rerun
`e2e.mjs`. The script downloads the npm package with `npm pack` and copies three files.
