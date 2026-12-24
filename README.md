# ECG image risk model

Paste a picture of a 12-lead ECG (screenshot, scan, or phone photo) and get calibrated
probabilities for occlusion MI, future atrial fibrillation, and common ECG findings. The model
runs in the browser, so the image does not leave the device.

**Research and education use only.** This is not a medical device, it has not been cleared by
any regulator, and it must not be used to diagnose, treat, or triage patients.

**Status:** the image model is training. Its test results will be added here; the model file in `web/model/` is still a placeholder that returns made-up numbers.

<!-- RESULTS_PLACEHOLDER -->

## Decision 1: what kind of model

**A direct image classifier, not a digitizer and not a language model.**

| Option | Verdict | Why |
| --- | --- | --- |
| Digitize the image back to a waveform, then run a 1D signal model | Rejected | Digitization quality drops sharply on photos and unfamiliar layouts (the subject of the PhysioNet Challenge 2024), and a digitization error silently corrupts every downstream prediction. |
| Vision-language model (PULSE, GEM and similar) | Rejected | They generate text, not calibrated per-disease probabilities, and they are thousands of times larger than needed. |
| Plain CNN trained on real ECG images | Not possible | No public dataset pairs real ECG images with these outcome labels. |
| **Image encoder trained on pages rendered from public waveforms** | **Chosen** | Same idea as the Yale CarDS Lab image models, which report accuracy close to signal models for LV dysfunction and HCM. Labels come from waveform datasets, robustness comes from randomized rendering. |

What was built:

- **Encoder**: ConvNeXt (timm, ImageNet weights under Apache-2.0) with one grayscale input
  channel and one sigmoid output per task. A modern CNN beats a ViT at this data scale and
  exports cleanly to ONNX. The CPU baseline here is `convnext_atto` (3.4 M parameters) at
  320 x 448; the GPU config uses `convnext_nano` at 512 x 704. In a pilot with equal training
  time on this machine, ConvNeXt-Atto was level with or slightly ahead of ResNet-18
  (validation summary 0.816 against 0.807 after 26 minutes) at a third of the file size.
- **Training images**: rendered on the fly from waveforms with random layout (3x4 with rhythm
  strips, 6x2, 12x1, Cabrera), paper speed, gain, grid style, fonts, header text unrelated to
  the ECG, then photo effects (perspective, blur, shadows, creases, JPEG, photocopy).
- **Multi-task with partial labels**: every dataset labels only some tasks. Missing labels are
  masked out of the loss, so one model learns from all datasets at once.
- **Signal teacher**: a 1D ResNet trained on the raw waveforms of the same ECGs. The image
  model is trained to match the teacher as well as the labels (knowledge distillation), which
  speeds up training and gives a ceiling to compare against.
- **Calibration**: Platt scaling per task on the validation split, with 90% sensitivity and
  90% specificity thresholds that define the low, intermediate, and high bands.
- **Input check**: one extra head is trained to tell a 12-lead ECG page from other pictures.
  The page shows no estimates for a picture that fails it, unless the user overrides it.
- **Deployment**: ONNX, run in the browser with onnxruntime-web (WebAssembly). A small FastAPI
  server offers the same model as an API.

## Decision 2: which databases

| Target | Dataset | Access | Label | Status |
| --- | --- | --- | --- | --- |
| Occlusion MI | Chongqing ACS ECG dataset (Figshare) | Open, CC0 | Culprit artery TIMI flow 0 to 1 on angiography | Trained |
| New AF within 1 and 5 years | MIMIC-IV-ECG v1.0 (PhysioNet) | Open, ODbL | AF or flutter on a later ECG (machine statements) | Trained |
| ECG findings (MI, ischemia, LVH, AF, BBB, paced, normal, low voltage) | PTB-XL v1.0.3 (PhysioNet) | Open, CC BY 4.0 | Cardiologist statements | Trained |
| Heart failure (LVEF 45% or less), structural heart disease, LV wall thickness 1.3 cm or more | EchoNext v1.1.1 (PhysioNet) | Restricted: sign a data use agreement | Paired echocardiogram | Adapter written, not trained (needs your PhysioNet login) |
| Hypertrophic cardiomyopathy | None public | Needs credentialed MIMIC-IV or HEEDB, or a private cohort | Diagnosis codes or CMR | Not available |
| Cardiac amyloidosis | None public | Same as HCM | Diagnosis, PYP scan or biopsy | Not available |

How each label is defined (the exact rules are in the docstring of each adapter in `ecgai/data/`):

- **OMI (Chongqing, 17,958 ECGs)**. Positive: culprit artery with TIMI flow 0 to 1 before PCI, on
  an ECG recorded within 24 hours before the angiogram. Negative: every other patient sent to
  angiography, including NSTEMI with an open artery and chronic total occlusions. Validation
  and test use the 24 hour window for both classes, so the reported numbers and the calibrated
  probability describe ECGs taken within a day before angiography, where about 1 in 10 is an
  OMI (82 positives in validation, 87 in test). An occlusion that reperfused before the
  angiogram counts as non-OMI. To teach the model that an ordinary ECG is not an OMI, PTB-XL
  ECGs without any infarction or ischemia statement are added as negatives, in training only.
- **New AF (MIMIC-IV-ECG, 30,279 of 800,035 ECGs)**. Index ECG: sinus rhythm, no AF statement on
  this or any earlier ECG of the patient, not paced, no quality warning. Positive: AF or
  flutter on a later ECG between 30 days and the horizon (1 or 5 years). AF within 30 days is
  left out, because that is usually paroxysmal AF that is already there. Both classes need a
  later ECG at or beyond the horizon, so the label means "AF seen on an ECG at this hospital
  among patients who came back". In that group 3.5% develop AF by 1 year and 12% by 5 years.
  Validation and test hold one random index ECG per patient at this natural rate; training
  oversamples the positives. AF is the ECG machine's statement, not an adjudicated diagnosis.
- **ECG findings (PTB-XL, 21,799 ECGs)**. Cardiologist statements with likelihood 50 or more;
  uncertain statements are masked instead of counted as negative.
- **Heart failure**: EchoNext is the right dataset (about 82,500 usable ECGs with echo labels). It
  is free, but each user must sign its data use agreement, and the license is research only.
  The adapter (`ecgai/data/echonext.py`) is ready; see "Adding EchoNext" below.
- **HCM and amyloid**: no public ECG dataset carries these diagnoses. The honest substitute is
  the EchoNext LV wall thickness label, which flags the shared phenotype (also seen in
  hypertension and aortic stenosis). The app lists HCM and amyloid as "not available in this
  model" instead of inventing a number.
- **Licensing**: heads trained on restricted or credentialed data inherit research-only terms.
  The current model uses open data only. Check the terms again before any public deployment
  that includes EchoNext, MIMIC-IV clinical data, or HEEDB.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"

# Run the web app with the trained model in web/model/
.venv/bin/python -m ecgai.serve --host 127.0.0.1 --port 8000     # open http://127.0.0.1:8000
```

Paste, drop, or choose a picture, or click one of the four sample ECGs under the upload box.
The samples are PTB-XL test recordings picked by their cardiologist label, not by the model's
answer, so the model can disagree with a caption.

The page works from any static host as well (`web/` has no build step and makes no external
requests). `ecgai.serve` adds the `/api/predict` endpoint and the headers browsers need for
multi-threaded WebAssembly. Upload limits, error codes, and the tests are in `web/README.md`.

```bash
docker build -t ecgai-serve . && docker run --rm -p 8000:8000 ecgai-serve
```

## Rebuilding the model

```bash
# 1. Data (each adapter documents its label rules in its module docstring)
.venv/bin/python -m ecgai.data.ptbxl     --src <ptb-xl root>        --out data/processed/ptbxl
.venv/bin/python -m ecgai.data.chongqing --src data/raw/chongqing   --out data/processed/chongqing
.venv/bin/python -m ecgai.data.mimic_ecg plan     --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg
.venv/bin/python -m ecgai.data.mimic_ecg download --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg
.venv/bin/python -m ecgai.data.mimic_ecg convert  --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg

# 2. Pretrained ImageNet weights (from the timm GitHub releases, converted to a safe format)
.venv/bin/python scripts/fetch_pretrained.py

# 3. Signal teacher (about 45 minutes on 4 cores), then the image model (about 5 hours). One job at a time.
.venv/bin/python -m ecgai.train.train_signal --config configs/signal_teacher.yaml
.venv/bin/python scripts/overfit_check.py    --config configs/image_baseline_cpu.yaml   # 2 minutes, must end with RESULT: PASS
.venv/bin/python -m ecgai.train.train_image  --config configs/image_baseline_cpu.yaml   # add --resume after any stop

# 4. Calibrate, test, and export (about 45 minutes)
E=runs/image_baseline_cpu/export
.venv/bin/python -m ecgai.train.export --checkpoint runs/image_baseline_cpu/best.pt --out $E --n-boot 1000

# 5. Check the export in the web app, copy both files together, and check the copy
.venv/bin/python scripts/check_web_model.py $E
cp $E/model.onnx $E/model_meta.json web/model/
.venv/bin/python scripts/check_web_model.py --export-report $E/export_report.json
.venv/bin/python scripts/results_table.py --model-dir web/model --teacher runs/signal_teacher/metrics.json   # the tables below
```

The export step fits the calibration and the band cuts on the validation split, measures
everything else on the test split, and writes `export_report.json` next to the model. Read it
before copying: a head whose validation AUROC is too low is withheld and listed by the app as
not available. `check_web_model.py` sends 57 fixed pictures through Python, the server API,
and the page in Chromium, requires the same verdict and the same probabilities within 0.001,
and confirms by hash that the two files come from one export. Restart `ecgai.serve` after
replacing the model files.

The web tests (`node web/tests/e2e.mjs` and the others in `web/README.md`) always run against
a placeholder model that they write into a temporary folder, so they do not depend on the
model in `web/model/`.

MIMIC-IV-ECG is 800,035 ECGs. The `plan` step labels all of them from the two metadata tables
and selects about 30,000 (new-AF positives and negatives for training, one index ECG per
patient for validation and test, plus 2,000 ECGs in AF); `download` fetches only those
waveforms (about 4 GB, 30 to 60 minutes).

### Training on a GPU

The numbers above come from a small model trained for a few hours on 4 CPU cores. For a
production-quality model use `configs/image_gpu.yaml` (larger encoder, 512 x 704 input, more
epochs) on any single GPU, and raise the MIMIC subset size with
`python -m ecgai.data.mimic_ecg plan --n-pos 60000 --n-neg 120000 --n-eval 20000`.

### Adding EchoNext (heart failure, structural disease, wall thickness)

1. Create a PhysioNet account and sign the data use agreement at
   https://physionet.org/content/echonext/ (no training course needed).
2. Download the files into `data/raw/echonext/`.
3. `.venv/bin/python -m ecgai.data.echonext --src data/raw/echonext --out data/processed/echonext`
4. Add `data/processed/echonext` to `stores:` in both configs and retrain.

The adapter was written from the published file description and tested on synthetic files
only. EchoNext waveforms are stored z-scored and clipped; the adapter restores millivolts with
the constants the authors published. Check the sanity numbers it prints on first use.

## Repository layout

| Path | What it holds |
| --- | --- |
| `ecgai/tasks.py` | The task registry: every head the model can have, and which datasets can label it |
| `ecgai/data/` | Dataset adapters that write signal stores (`signals.npy` + `manifest.csv`) |
| `ecgai/render/` | ECG page renderer and photo-style augmentation |
| `ecgai/preprocess.py` | Image to model input. `web/preprocess.js` matches it pixel for pixel |
| `ecgai/models/`, `ecgai/train/` | Signal teacher, image model, losses, metrics, calibration, export |
| `ecgai/meta.py` | `model_meta.json` contract shared by training, server, and browser |
| `ecgai/serve/` | FastAPI inference server |
| `web/` | Static browser app (onnxruntime-web), model files in `web/model/`, sample pages in `web/samples/` |
| `configs/` | Training configs |
| `scripts/` | Pretrained weights, learning check, model check in the browser, results tables, sample pages |
| `tests/`, `web/tests/` | Python tests, browser parity and end-to-end tests |

## Limits

What the numbers mean:

- Trained and tested on rendered pages, not on real photographs. "Photo" results use synthetic
  photo effects on the five standard layouts; "varied" results add Cabrera and rare layouts,
  dark pages, crops, half and double gain and 50 mm/s. Neither contains a real photograph.
- Single-centre labels for OMI (Chongqing) and new AF (Boston). No external validation.
- Probabilities are calibrated to the validation cohorts above, not to your population. The OMI
  probability assumes a patient sent to angiography within a day (about 1 in 10 with OMI); the
  AF probability assumes a patient who comes back for later ECGs.
- The OMI test set has 87 positives, so its AUROC interval is about plus or minus 0.04. These
  numbers cannot be compared with the published Chongqing benchmark, whose test labels are
  hidden.
- Risk bands are shown only for heads with at least 20 positive and 20 negative validation
  ECGs. The band cuts are the 90% sensitivity and 90% specificity points on validation; the
  rates on the test split are reported next to them.
- The signal teacher predicts its own training ECGs when it guides the image model, so the
  image model can inherit some of its overfit. Validation and test ECGs are never used for
  training.

What the picture must look like:

- One 10-second, 12-lead adult ECG, the whole page visible, roughly upright (rotation up to
  about 15 degrees, phone tilt up to about 30 degrees). Use the rotate button for sideways or
  upside down pictures.
- One gain for all leads. Pages with chest leads at half gain are not supported. A page at a
  gain other than 10 mm/mV or a speed other than 25 mm/s needs its calibration pulse in view.
- The baseline model reads the page at 320 x 448 pixels, about 1.5 pixels per mm of paper
  (about 1.1 on pages with 12 rows). Fine detail is lost; the GPU config doubles this.
- An input check rejects pictures that do not look like a 12-lead ECG page. It was trained on
  synthetic non-ECG pictures only, so it can be wrong on real ones; the page lets you override
  it.

Outside what the labels cover: paced rhythms for the risk heads, lead misplacement, pediatric
ECGs, and single-lead or wearable recordings.

Comparable commercial tools (PMcardio OMI, Anumana) are regulated medical devices. Putting
this model in front of clinicians for patient care would need the same path.

## Related work

- Sangha V, et al. Automated multilabel diagnosis on electrocardiographic images and signals. Nat Commun. 2022. (Yale CarDS Lab image models; also LV dysfunction and HCM follow-ups.)
- Reyna MA, et al. George B. Moody PhysioNet Challenge 2024: digitization and classification of ECG images.
- Herman R, et al. International evaluation of an AI-powered ECG model detecting acute coronary occlusion MI. Eur Heart J Digit Health. 2024.
- Poterucha TJ, et al. Detecting structural heart disease from electrocardiograms using AI. Nature. 2025. (EchoNext.)
- HeartWise DeepECG (Montreal Heart Institute): released image-encoder weights with probes for LVEF, SHD, AF, HCM and occlusion. Research use, license terms unresolved, not used here.

## Data sources and licenses

| Dataset | License | Citation |
| --- | --- | --- |
| PTB-XL v1.0.3 | CC BY 4.0 | Wagner P, et al. Sci Data. 2020;7:154 |
| Chongqing ACS ECG | CC0 1.0 | Du et al. Sci Data. 2026. doi:10.6084/m9.figshare.29925314 |
| MIMIC-IV-ECG v1.0 | ODbL 1.0 | Gow B, et al. PhysioNet. 2023 |
| EchoNext v1.1.1 (optional) | PhysioNet Restricted Health Data License 1.5.0 | Poterucha TJ, et al. Nature. 2025 |

ImageNet weights: timm ConvNeXt (Apache-2.0). Browser runtime: onnxruntime-web (MIT).
