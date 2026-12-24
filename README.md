# ECG image risk model

Paste a picture of a 12-lead ECG (screenshot, scan, or phone photo) and get calibrated
probabilities for occlusion MI, future atrial fibrillation, and common ECG findings. The model
runs in the browser, so the image does not leave the device.

**Research and education use only.** This is not a medical device, it has not been cleared by
any regulator, and it must not be used to diagnose, treat, or triage patients.

RESULTS_PLACEHOLDER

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
  320 x 448; the GPU config uses `convnext_nano` at 512 x 704.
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
- **Deployment**: ONNX, run in the browser with onnxruntime-web (WebAssembly). A small FastAPI
  server offers the same model as an API.

## Decision 2: which databases

| Target | Dataset | Access | Label | Status |
| --- | --- | --- | --- | --- |
| Occlusion MI | Chongqing ACS ECG dataset (Figshare) | Open, CC0 | Culprit artery TIMI flow 0 to 1 on angiography | Trained |
| Future AF, 1 and 5 years | MIMIC-IV-ECG v1.0 (PhysioNet) | Open, ODbL | AF or flutter on a later ECG (machine statements) | Trained |
| ECG findings (MI, ischemia, LVH, AF, BBB, paced, normal, low voltage) | PTB-XL v1.0.3 (PhysioNet) | Open, CC BY 4.0 | Cardiologist statements | Trained |
| Heart failure (LVEF 45% or less), structural heart disease, LV wall thickness 1.3 cm or more | EchoNext v1.1.1 (PhysioNet) | Restricted: sign a data use agreement | Paired echocardiogram | Adapter written, not trained (needs your PhysioNet login) |
| Hypertrophic cardiomyopathy | None public | Needs credentialed MIMIC-IV or HEEDB, or a private cohort | Diagnosis codes or CMR | Not available |
| Cardiac amyloidosis | None public | Same as HCM | Diagnosis, PYP scan or biopsy | Not available |

Points that matter clinically:

- **OMI**: the Chongqing dataset is the only open source of angiographic OMI labels with raw
  waveforms. It is one hospital, one ECG machine, and every patient was already going to the
  cath lab. Expect lower performance in an undifferentiated chest pain population.
- **Future AF**: "AF" is the ECG machine's statement, "no prior AF" means none on an earlier
  ECG in that hospital, and follow-up only exists for patients who had later ECGs. This is a
  weaker label than a registry diagnosis and it favours patients who keep returning.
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

The page works from any static host as well (`web/` has no build step and makes no external
requests). `ecgai.serve` adds the `/api/predict` endpoint and the headers browsers need for
multi-threaded WebAssembly. See `web/README.md`.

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

# 3. Signal teacher, then the image model
.venv/bin/python -m ecgai.train.train_signal --config configs/signal_teacher.yaml
TRAIN_IMAGE_COMMANDS_PLACEHOLDER
```

MIMIC-IV-ECG is 800,035 ECGs. The `plan` step labels all of them from the two metadata tables
and selects 30,000 (all strata of future-AF positives and negatives, plus 2,000 ECGs in AF);
`download` fetches only those waveforms (about 4 GB, about 1 hour).

### Training on a GPU

The numbers above come from a small model trained for a few hours on 4 CPU cores. For a
production-quality model use `configs/image_gpu.yaml` (larger encoder, 512 x 704 input, more
epochs) on any single GPU, and raise the MIMIC subset size with
`python -m ecgai.data.mimic_ecg plan --n-pos 60000 --n-neg 120000`.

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
| `web/` | Static browser app (onnxruntime-web), model files in `web/model/` |
| `configs/` | Training configs |
| `tests/`, `web/tests/` | Python tests, browser parity and end-to-end tests |

## Limits

- Trained on rendered pages, not on real photographs. Photo robustness is measured only on
  synthetic photo effects (the `eval_photo` column in the results).
- Single-centre labels for OMI (China) and future AF (Boston). No external validation.
- Probabilities are calibrated to the validation cohorts above, not to your population.
- No check that the pasted image is an ECG. Any image produces numbers.
- 10-second, 12-lead adult ECGs only. Paced rhythms, lead misplacement, and pediatric ECGs
  are outside what the labels cover.
- Comparable commercial tools (PMcardio OMI, Anumana) are regulated medical devices.
  Putting this model in front of clinicians for patient care would need the same path.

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
