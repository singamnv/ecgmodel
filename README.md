# ECG image risk model

Paste a picture of a 12-lead ECG and get probabilities for an angiographic occlusion label
(occlusion MI), for atrial fibrillation on a later hospital ECG, and for 12 ECG findings. The
probabilities are calibrated on computer-drawn pages from three open research cohorts. No real
screenshot, scan, or phone photo has been tested yet. By default the model runs in the browser
and the picture does not leave the device. With `?server=1`, or when a program calls
`/api/predict`, the picture is sent to the server that hosts the page, which keeps it in memory
only. ECG printouts often carry a name and a record number: crop or cover them first.

**Research and education use only.** This is not a medical device, it has not been cleared by
any regulator, and it must not be used to diagnose, treat, or triage patients.

**Status:** a first model is trained and ships in `web/model/`. It is a small model (3.4 M parameters) trained for 5 hours on 4 CPU cores with open data only, as a working proof of the pipeline. It covers occlusion MI, new AF, and 12 ECG findings. Heart failure, HCM, and amyloid are not in it, because no open dataset labels them. LV systolic dysfunction on echo (LVEF 45% or less, which is not the same as heart failure) and LV wall thickness can be added from EchoNext once you sign its data use agreement on PhysioNet (adapter written, not trained). A diagnosis of HCM or amyloid needs credentialed MIMIC-IV or HEEDB data, or a private cohort (see Decision 2).

## Results

Held-out test split: 8,982 ECGs of patients the model never saw in training or calibration.
Each cell is the AUROC with its 95% interval from resampling patients (1,000 resamples for the
image model, 200 for the waveform teacher). The waveform teacher is a small model that reads
the raw signal of the same ECGs. It is a reference, not an upper limit. "Clean page" is one
fixed standard page (3 rows of 4 leads and a rhythm strip, 10 mm/mV, 25 mm/s). "Simulated
photo" is one of five standard layouts with photo effects (perspective, blur, shadows, JPEG);
about 10% of these pages are drawn at 5 or 20 mm/mV and about 5% at 50 mm/s. "Varied pages"
has unusual layouts, crops, and dark pages, photo effects on half of the pages, and more pages
at other scales (about half at 5 or 20 mm/mV, about a quarter at 50 mm/s). Every picture is
drawn by this project's renderer.

| Prediction | Test ECGs (positive) | Waveform teacher | Image, clean page | Image, simulated photo | Image, varied pages |
| --- | --- | --- | --- | --- | --- |
| Occlusion MI (OMI) | 793 (87) | 0.914 (0.882 to 0.940) | 0.922 (0.900 to 0.943) | 0.909 (0.882 to 0.933) | 0.880 (0.845 to 0.909) |
| New atrial fibrillation on a later ECG within 1 year | 4,783 (163) | 0.776 (0.742 to 0.809) | 0.721 (0.678 to 0.764) | 0.718 (0.675 to 0.759) | 0.707 (0.666 to 0.747) |
| New atrial fibrillation on a later ECG within 5 years | 1,378 (164) | 0.795 (0.757 to 0.833) | 0.742 (0.699 to 0.783) | 0.735 (0.694 to 0.775) | 0.709 (0.665 to 0.751) |
| Acute MI (STEMI or NSTEMI) | 1,794 (283) | 0.885 (0.857 to 0.910) | 0.871 (0.847 to 0.895) | 0.868 (0.845 to 0.894) | 0.839 (0.812 to 0.864) |
| Acute MI pattern (ST elevation stage) | 1,824 (14) | 0.982 (0.961 to 0.998) | 0.964 (0.932 to 0.988) | 0.953 (0.923 to 0.981) | 0.943 (0.909 to 0.975) |
| Myocardial infarction pattern (any age) | 2,039 (391) | 0.958 (0.947 to 0.966) | 0.956 (0.947 to 0.965) | 0.945 (0.934 to 0.956) | 0.930 (0.918 to 0.943) |
| Ischemic ST-T changes | 2,198 (273) | 0.967 (0.959 to 0.976) | 0.959 (0.948 to 0.968) | 0.956 (0.943 to 0.966) | 0.950 (0.939 to 0.961) |
| LV hypertrophy pattern | 2,136 (177) | 0.963 (0.950 to 0.973) | 0.942 (0.925 to 0.958) | 0.927 (0.908 to 0.945) | 0.904 (0.883 to 0.924) |
| Low QRS voltage | 2,198 (18) | 0.916 (0.886 to 0.952) | 0.941 (0.911 to 0.969) | 0.903 (0.849 to 0.952) | 0.903 (0.826 to 0.958) |
| Atrial fibrillation or flutter (current rhythm) | 7,188 (361) | 0.980 (0.970 to 0.988) | 0.981 (0.974 to 0.988) | 0.976 (0.966 to 0.985) | 0.968 (0.956 to 0.979) |
| Left bundle branch block | 2,198 (54) | 0.999 (0.997 to 0.999) | 0.997 (0.993 to 0.999) | 0.997 (0.995 to 0.999) | 0.997 (0.995 to 0.999) |
| Right bundle branch block | 2,198 (54) | 0.998 (0.997 to 1.000) | 0.998 (0.996 to 0.999) | 0.996 (0.993 to 0.998) | 0.996 (0.994 to 0.998) |
| First degree AV block | 2,181 (79) | 0.977 (0.968 to 0.985) | 0.966 (0.950 to 0.979) | 0.955 (0.929 to 0.974) | 0.928 (0.906 to 0.951) |
| Paced rhythm | 2,198 (28) | 0.946 (0.888 to 0.982) | 0.933 (0.867 to 0.985) | 0.916 (0.843 to 0.978) | 0.896 (0.819 to 0.962) |
| Normal ECG | 2,174 (939) | 0.952 (0.943 to 0.959) | 0.940 (0.930 to 0.949) | 0.936 (0.926 to 0.946) | 0.926 (0.915 to 0.936) |

Bands. Each head has two cuts chosen on the validation split: the 90% sensitivity point
and the 90% specificity point. The lower of the two is the low cut and the higher is the high
cut. For five strong heads (ischemic ST-T changes, atrial fibrillation or flutter, left and
right bundle branch block, paced rhythm) the 90% specificity point is the lower one. The table
shows what those fixed cuts did on the test split, with one picture per ECG (the clean page
for about half of the ECGs, the simulated photo for the others).

| Prediction | Low cut | Sensitivity / specificity at the low cut | High cut | Sensitivity / specificity at the high cut | Had the finding: low band | Intermediate band | High band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Occlusion MI (OMI) | 6.1% | 97% / 69% | 25% | 67% / 92% | 3 of 489 (0.6%) | 26 of 188 (14%) | 58 of 116 (50%) |
| New atrial fibrillation on a later ECG within 1 year | 2.0% | 90% / 34% | 8.4% | 34% / 90% | 17 of 1567 (1.1%) | 91 of 2696 (3.4%) | 55 of 520 (11%) |
| New atrial fibrillation on a later ECG within 5 years | 7.6% | 90% / 35% | 27% | 31% / 91% | 17 of 441 (3.9%) | 96 of 778 (12%) | 51 of 159 (32%) |
| Acute MI (STEMI or NSTEMI) | 7.0% | 86% / 67% | 26% | 66% / 91% | 40 of 1051 (3.8%) | 57 of 416 (14%) | 186 of 327 (57%) |
| Acute MI pattern (ST elevation stage) | no bands (fewer than 20 positive or 20 negative validation ECGs) |  |  |  |  |  |  |
| Myocardial infarction pattern (any age) | 20% | 86% / 89% | 21% | 85% / 89% | 55 of 1516 (3.6%) | 4 of 12 (33%) | 332 of 511 (65%) |
| Ischemic ST-T changes | 15.4% | 86% / 91% | 15.5% | 86% / 91% | 38 of 1781 (2.1%) | none | 235 of 417 (56%) |
| LV hypertrophy pattern | 5.3% | 89% / 84% | 10% | 79% / 90% | 20 of 1662 (1.2%) | 18 of 132 (14%) | 139 of 342 (41%) |
| Low QRS voltage | no bands (fewer than 20 positive or 20 negative validation ECGs) |  |  |  |  |  |  |
| Atrial fibrillation or flutter (current rhythm) | 1.1% | 94% / 90% | 23% | 86% / 99% | 21 of 6170 (0.3%) | 28 of 610 (4.6%) | 312 of 408 (76%) |
| Left bundle branch block | 0.52% | 100% / 90% | 15% | 94% / 99% | 0 of 1933 (0.0%) | 3 of 201 (1.5%) | 51 of 64 (80%) |
| Right bundle branch block | 0.40% | 100% / 91% | 23% | 96% / 99% | 0 of 1947 (0.0%) | 2 of 179 (1.1%) | 52 of 72 (72%) |
| First degree AV block | 3.2% | 92% / 85% | 5.5% | 84% / 90% | 6 of 1803 (0.3%) | 7 of 107 (6.5%) | 66 of 271 (24%) |
| Paced rhythm | 0.48% | 86% / 90% | 2.6% | 79% / 99% | 4 of 1948 (0.2%) | 2 of 203 (1.0%) | 22 of 47 (47%) |
| Normal ECG | 45% | 89% / 84% | 69% | 77% / 91% | 101 of 1136 (8.9%) | 115 of 208 (55%) | 723 of 830 (87%) |

The two rows without bands show a percentage only. Both labels are rarer than 1 in 100 (14 of
1,824 and 18 of 2,198 labeled test ECGs), so the percentage stays small on ECGs that have them.
On clean pages the 14 test ECGs with the acute MI pattern have a median of 3.7% (8 are below
5%, 4 are at 50% or more), and the 18 with low QRS voltage a median of 5.5% (the largest is
19%). Test ECGs without the label have a median of 0.02% and 0.3%. On validation the medians
with the label are 18% (11 ECGs) and 3.7% (19 ECGs). Do not read a small value in these rows
as absent.

Input check: passes 99.0% of 17,964 rendered test ECG pages (99.4% of the 8,982 clean pages and
98.7% of the 8,982 simulated photos) and rejects 98.8% of 2,000 generated non-ECG pictures. On
the 8,982 varied pages, which are not in that total, it passes 96.4%.
On 300 test ECGs drawn again as pictures that must not pass, it rejects every page turned by 90
or 270 degrees and 598 of 600 pages turned upside down, but only 13% to 15% of pictures that
show two ECGs. The stress test below draws its own pictures with two ECGs, and the check
rejects only 1% to 4% of them. Among the non-ECG pictures, pages with only a few leads are the
weak kind (440 of 464 rejected); every other kind was rejected every time.

Not available in this model: LV systolic dysfunction (LVEF 45% or less); Structural heart disease (composite); Increased LV wall thickness (1.3 cm or more); Hypertrophic cardiomyopathy; Cardiac amyloidosis.

How to read these numbers:

- **Occlusion MI**: AUROC 0.92 on test and 0.87 (0.84 to 0.91) on validation (clean pages), on
  ECGs taken within a day before angiography at one centre. The waveform model scored 0.91 and
  0.90. Most of this is telling acute MI from no acute MI: 603 of the 706 test ECGs without OMI
  had no acute MI diagnosis, and against them alone the AUROC is 0.95. Among the 190 test ECGs
  with an acute MI diagnosis, the head separates the occlusion label from the other acute MIs
  with an AUROC of 0.75 (0.69 to 0.81); on validation that number is 0.64 (0.55 to 0.72). Read
  a high value as "acute MI is likely" (89 of the 116 high band test ECGs had an acute MI, 58
  an OMI), not as "the artery is occluded".
- **Occlusion MI against the STEMI diagnosis**: the head does not find more occlusions than the
  hospital's own STEMI diagnosis in this cohort. On test, with one picture per ECG as in the
  bands table, the STEMI diagnosis marks 61 of the 87 OMI ECGs at a specificity of 95%; the
  OMI high band marks 58 at 92% (validation: 59 of 82 at 93% against 47 of 82 at 90%). Of the
  26 test OMI ECGs with an NSTEMI diagnosis, the kind an occlusion MI model is meant to find,
  11 are in the high band, 13 in the intermediate band, and 2 in the low band (validation: 8,
  10, and 5 of 23). Of the 38 test ECGs with a STEMI diagnosis and no occlusion label, 20 are
  in the high band (validation: 23 of 48). The STEMI diagnosis is the hospital's diagnosis for
  this presentation, not a reading of the ECG, and it may have been made with the angiogram
  known. So this is not a comparison with ST elevation criteria on the ECG.
- **Occlusion MI, low band**: at the low cut the model caught 84 of 87 OMI ECGs on test (97%,
  95% interval 90% to 99%) and 74 of 82 on validation (90%). In the low band, 3 of 489 test
  ECGs (0.6%, interval 0.1% to 1.8%) and 8 of 449 validation ECGs (1.8%) were an OMI, and
  another 27 low band test ECGs had an acute MI without the occlusion label. These counts are
  too small to support a rule-out.
- **New AF**: 0.72 at 1 year and 0.74 at 5 years on test, below the waveform model (0.78 and
  0.79). This ranks patients but does not decide for one patient: the high band holds about a
  third of the patients who later had AF, at an observed rate of 11% (1 year) and 32%
  (5 years). The probabilities run about one fifth too high on the test split (mean predicted
  4.1% against 3.4% observed at 1 year, 14% against 12% at 5 years), because the validation
  patients they were calibrated on happened to have more AF.
- **ECG findings**: 0.93 to 0.998 for the eleven findings read from the ECG, within about 0.03
  of the waveform model for every one. The twelfth row, acute MI (0.87), is the hospital's
  diagnosis in the Chongqing angiography cohort, not an ECG reading.
- **Photos and layouts**: over the 15 rows of the first table, simulated photos cost about
  0.01 AUROC on average (0.04 for low QRS voltage) and varied pages about 0.02 on average, up
  to 0.04 (OMI, LVH, low QRS voltage, first degree AV block, paced rhythm).
- **Pages from another generator**: as a small check outside our own renderer, the model read
  12 sample pages published with the open ecg-image-kit generator (wrinkles, handwriting,
  rotation, a different page style). The result per file is in `reports/outside_samples.csv`,
  written by `scripts/predict_folder.py FOLDER --csv reports/outside_samples.csv`. The
  pictures themselves are not in this repository. Each file name holds words for the kind of
  page (for example `Wrinkles_Creases` or `HandwrittenText`) and a PTB-XL recording number
  (`00001_hr` to `00006_hr`: recordings 1, 2, 3, 4 and 6). 11 passed the input check; the one
  rejected is rotated about 30 degrees with heavy noise. Normal ECG was the highest ranked
  finding on all 12 (30% to 95%). 10 of the pages come from the four recordings that this
  project labels normal; the other 2 come from recording 1, which PTB-XL labels normal with
  low voltage. On one heavily wrinkled page of a normal recording
  (`DistortionData__00002_hr-0.png`) the normal probability was 30%, in the low band, and the
  paced rhythm row was in its high band (4.0%), so the two new AF rows are marked as not
  applying, by mistake. The recordings are in the training split, so this tests the
  unfamiliar page style only. It is not an accuracy measurement. `scripts/predict_folder.py`
  scores a folder of your own pictures the same way.
- **No real photographs or scans were tested.** Accuracy on real images is unknown.

The full report behind these tables is `reports/export_report.json` (every head, both splits,
calibration, and the probes), and the teacher's numbers are in
`reports/signal_teacher_metrics.json`. Further counts that this README quotes are in
`reports/extra_report.json`, written by `scripts/extra_report.py` from the stored outputs of
the same export. Among them are the two rows without bands, the comparison with the STEMI
diagnosis, the OMI row on old infarcts, the acute MI row by time to angiography, and the rule
that hides the new AF rows. Each block of that file says which pictures it uses (clean pages,
simulated photos, varied pages, or one picture per ECG).

### Stress test

`scripts/stress_test.py` draws the same 370 test ECGs again with one change at a time (52
changes plus the unchanged page) and sends every picture the way an upload goes. All pictures
are generated, so this shows which simulated changes the model tolerates, not how it does on
real photographs. It measures five heads (AF, LBBB, MI, normal ECG, OMI); the full table is
`reports/stress_test.md`. The gain and paper speed changes are also measured on a second
sample of 228 PTB-XL test ECGs, for LVH, low QRS voltage, and first degree AV block; those
numbers are in `reports/stress_test.json` only. In short:

- **Tolerated** (AUROC within about 0.02): rotation up to 10 degrees, camera tilt up to 45
  degrees with the top edge away and 30 degrees with the right edge away (no other tilt was
  tested), a picture shrunk to 300 pixels wide, JPEG quality 30, a white border or a
  screenshot window with the page at 71% of the picture width or more, dark mode, inverted or
  colored traces, a gray photocopy, moire, a photo of a monitor, a glare spot, a finger over a
  corner, a missing calibration pulse. At 10 degrees of rotation the AF probability of ECGs
  in AF already falls from 78% to 57% on average.
- **Mostly stopped by the input check**: pages turned by 90, 180 or 270 degrees (0% to 0.3%
  pass; each of the two quarter turn rows of the table holds both directions),
  rotation by 30 degrees (0%), a page that fills a quarter of a screenshot (9%), the top half
  cut off (8%), six limb leads only (17% to 23%), the right half cut off (30%). The last two
  kinds pass often enough to matter, and they are read worse. With the right half cut off,
  the pictures that pass have an MI AUROC of 0.80, against 0.95 on the full page. On pages
  with six limb leads the MI probability rises by 11 points on average (all pictures, passed
  or not).
- **Passes the input check but is read worse.** This is the group to know:
  - Rotation by 15 degrees (94% pass): AF AUROC 0.985 to 0.919, and 51% of the ECGs in AF stay
    in the AF high band against 88%. By 20 degrees (72% pass): OMI AUROC 0.907 to 0.764.
  - A page at half of the picture width, or a landscape page in a portrait photo (78% to 80%
    pass): MI AUROC falls by 0.12 to 0.14 and OMI AUROC by 0.08 to 0.12.
  - Two ECGs in one picture (96% to 99% pass): OMI AUROC 0.52 to 0.63.
  - The left half cut off (88% pass): MI and OMI AUROC fall by about 0.07. The right quarter
    cut off (93% pass): AUROC kept, but the MI probability rises by 8 points on average.
  - A strong pink grid with thin traces (92% pass): AF 0.92, MI 0.84, OMI 0.80.
  - 50 mm/s (98% pass): AF is under-read. The mean AF probability of the ECGs in AF falls from
    78% to about 50%, and 76% of them stay in the AF high band against 88%. First degree AV
    block is over-read: 16% to 18% of the ECGs without it land in its high band, against 9% at
    25 mm/s (second sample: 47 ECGs with the block, 177 without). The mean probability of the
    ECGs with the block falls from 45% to 25%, but the high cut is 5.5%, so 85% to 89% of them
    stay in the high band (83% at 25 mm/s).
  - Gain 5 or 20 mm/mV (97% to 99% pass): the five heads hold, but the LVH head follows the
    size of the waves (second sample). At 5 mm/mV 30% to 33% of the ECGs with LVH fall in the
    low band (12% at 10 mm/mV); at 20 mm/mV 34% to 37% of the ECGs without LVH land in the
    high band (7%). Each range is the page with and without a calibration pulse. The pulse
    makes little difference: the model does not read it.

## Decision 1: what kind of model

**A direct image classifier, not a digitizer and not a language model.**

| Option | Verdict | Why |
| --- | --- | --- |
| Digitize the image back to a waveform, then run a 1D signal model | Rejected | Digitization quality drops sharply on photos and unfamiliar layouts (the subject of the PhysioNet Challenge 2024), and a digitization error silently corrupts every downstream prediction. |
| Vision-language model (PULSE, GEM and similar) | Rejected | They generate text, not calibrated per-disease probabilities, and they are thousands of times larger than needed. |
| Plain CNN trained on real ECG images | Not possible | No public dataset pairs real ECG images with these outcome labels. |
| **Image encoder trained on pages rendered from public waveforms** | **Chosen** | Same idea as the Yale CarDS Lab image models. Their 2022 paper found image and signal models close for rhythm and conduction labels, and later papers report image models for LV dysfunction and HCM. Labels come from waveform datasets, robustness comes from randomized rendering. |

What was built:

- **Encoder**: ConvNeXt (timm, ImageNet weights under Apache-2.0) with one grayscale input
  channel and one sigmoid output per task. A CNN was chosen because small vision
  transformers usually need more data, and it exports cleanly to ONNX. No ViT was tested here. The CPU baseline here is `convnext_atto` (3.4 M parameters) at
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
  speeds up training and gives a reference to compare against. On clean pages the image model
  scores above the teacher on some heads (for example OMI, 0.922 against 0.914, and low QRS
  voltage, 0.941 against 0.916), so the teacher is not an upper limit.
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
| ECG findings (MI, ischemia, LVH, AF, BBB, AV block, paced, normal, low voltage) | PTB-XL v1.0.3 (PhysioNet); also Chongqing (acute MI) and MIMIC-IV-ECG (AF or flutter) | Open, CC BY 4.0 (PTB-XL) | Report statements, all validated by a human reader in validation and test (PTB-XL), hospital diagnosis (Chongqing), ECG machine statements (MIMIC) | Trained |
| Heart failure as LV systolic dysfunction (LVEF 45% or less), structural heart disease, LV wall thickness 1.3 cm or more | EchoNext v1.1.1 (PhysioNet) | Restricted: sign a data use agreement | Paired echocardiogram | Adapter written, not trained (needs your PhysioNet login) |
| Hypertrophic cardiomyopathy | None public | Needs credentialed MIMIC-IV or HEEDB, or a private cohort | Diagnosis codes or CMR | Not available |
| Cardiac amyloidosis | None public | Same as HCM | Diagnosis, PYP scan or biopsy | Not available |

How each label is defined (the exact rules are in the docstring of each adapter in `ecgai/data/`):

- **OMI (Chongqing, 17,958 ECGs)**. Positive: culprit artery with TIMI flow 0 to 1 before PCI, on
  an ECG recorded within 24 hours before the angiogram (median about 5 hours for the OMI ECGs),
  so the artery may have been open or closed when the ECG was recorded. Negative: every other
  patient sent to angiography, including NSTEMI with an open artery and chronic total
  occlusions. About 85% of the validation and test negatives had no acute MI at all (603 of
  706 on test), and about 90% of all negatives, because training negatives are not limited to
  the 24 hour window. This label is narrower than the usual OMI definition, which also counts
  TIMI 2 flow and an open culprit artery with a very high troponin. Validation
  and test use the 24 hour window for both classes, so the reported numbers and the calibrated
  probability describe ECGs taken within a day before angiography, where about 1 in 10 is an
  OMI (82 positives in validation, 87 in test). An occlusion that reperfused before the
  angiogram counts as non-OMI, even with a STEMI diagnosis. To teach the model that an ordinary ECG is not an OMI, PTB-XL
  ECGs without any infarction or ischemia statement are added as negatives, in training only.
- **New AF (MIMIC-IV-ECG, 30,279 of 800,035 ECGs)**. Index ECG: sinus rhythm, no AF statement on
  this or any earlier ECG of the patient, not paced, no quality warning. Positive: AF or
  flutter on a later ECG between 30 days and the horizon (1 or 5 years). AF within 30 days is
  left out, because that is usually paroxysmal AF that is already there. "No earlier AF" means
  no AF statement on an earlier ECG at this hospital. The open data has no diagnoses, so
  patients whose AF was already known from elsewhere are among the index ECGs. For them the
  label is AF seen on a hospital ECG for the first time, not new AF, and for a patient with
  truly no AF history the percentage is likely too high. Both classes need a
  later ECG at or beyond the horizon, so the label means "AF seen on an ECG at this hospital
  among patients who came back". Only 1 in 3 eligible patients has an ECG a year or more later
  and 1 in 7 has one five years or more later; patients who died, moved, or did not come back
  are not in these numbers. Over all labeled index ECGs, 3.5% are followed by AF within 1 year
  and 12% within 5 years. Validation and test hold one random index ECG per patient: 4.3% and
  15% of them are positive in validation, the split the probabilities are calibrated on, and
  3.4% and 12% in test. Training oversamples the positives. AF is the ECG machine's statement,
  not an adjudicated diagnosis.
- **ECG findings (PTB-XL, 21,799 ECGs)**. Statements from the PTB-XL reports with likelihood
  50 or more; rhythm and form statements carry no likelihood and count when stated. Uncertain
  statements (likelihood 15 or 35) are masked instead of counted as negative. Every validation
  and test report was validated by a human reader. About a third of the training reports
  (5,743 of 17,418) are automatic device reports that no human validated. Two rows use other
  labels.
  Acute MI (STEMI or NSTEMI) is the hospital's diagnosis in the Chongqing angiography cohort,
  on ECGs recorded up to 7 days before the angiogram. More than half of them were recorded
  over 24 hours before it (1,001 of the 1,794 test ECGs). 15% to 16% of these ECGs carry the
  diagnosis (263 of 1,729 on validation, 283 of 1,794 on test). The row is calibrated on this
  mixed group, so it runs too low for an ECG within 24 hours of the angiogram and too high
  for an earlier one. On clean test pages, 24% of the ECGs within 24 hours carry the
  diagnosis against a mean predicted 18%, and 9% of the earlier ECGs against 13% (validation:
  23% against 19%, and 9% against 13%). The OMI row is calibrated on the ECGs within 24 hours
  only.
  Atrial fibrillation or flutter (current rhythm) is trained and tested on PTB-XL plus
  MIMIC-IV-ECG, where the label is the ECG machine's statement (204 of its 361 test
  positives).
- **Heart failure**: the label that exists is LV systolic dysfunction on echo (LVEF 45% or
  less), which is not the same as heart failure. EchoNext is the right dataset for it (about
  82,500 usable ECGs with echo labels). It is free, but each user must sign its data use
  agreement, and the license is research only.
  The adapter (`ecgai/data/echonext.py`) is ready; see "Adding EchoNext" below.
- **HCM and amyloid**: no public ECG dataset carries these diagnoses. The nearest public label
  is the EchoNext LV wall thickness of 1.3 cm or more. Most such patients have hypertension or
  aortic stenosis, so it is not a test for either disease. The app lists HCM and amyloid as "not available in this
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

On Windows (PowerShell) the same steps are:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m ecgai.serve --host 127.0.0.1 --port 8000
```

The project was built and tested on Linux only. The page and the server use nothing specific
to Linux, but they have not been run on Windows. For training and export on a Windows machine
use WSL2 (Ubuntu), where every command in this README runs as written.

Paste, drop, or choose a picture, or click one of the four sample ECGs under the upload box.
The samples are PTB-XL test recordings picked by their cardiologist label, not by the model's
answer, so the model can disagree with a caption.

The page works from any static host as well (`web/` has no build step and makes no external
requests). `ecgai.serve` adds the `/api/predict` endpoint and the headers browsers need for
multi-threaded WebAssembly. Upload limits, error codes, and the tests are in `web/README.md`.

The page does not show the two new AF estimates when the model flags the ECG for atrial
fibrillation, flutter, or paced rhythm, because those estimates are defined for sinus rhythm
only. In the API result such a row carries `"applies": false` and an `applies_note`
(see "Result object" in `web/README.md`).

To score a folder of pictures without the page:

```bash
.venv/bin/python scripts/predict_folder.py FOLDER --csv results.csv
```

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
.venv/bin/python scripts/fetch_pretrained.py convnext_atto

# 3. Signal teacher (45 to 80 minutes on 4 cores), then the image model (about 5 hours). One job at a time.
.venv/bin/python -m ecgai.train.train_signal --config configs/signal_teacher.yaml
.venv/bin/python scripts/overfit_check.py    --config configs/image_baseline_cpu.yaml   # 2 minutes, must end with RESULT: PASS
.venv/bin/python -m ecgai.train.train_image  --config configs/image_baseline_cpu.yaml   # add --resume after any stop

# 3b. Refit the input check so it turns away sideways and upside-down pages (see below)
R=runs/image_baseline_cpu
.venv/bin/python scripts/refit_input_check.py --checkpoint $R/best.pt --out $R/best_refit.pt

# 4. Calibrate, test, and export
E=$R/export
.venv/bin/python -m ecgai.train.export --checkpoint $R/best_refit.pt --out $E --n-boot 1000

# 5. Check the export in the web app, copy both files together, and check the copy
.venv/bin/python scripts/check_web_model.py $E
cp $E/model.onnx $E/model_meta.json web/model/
cp $E/export_report.json reports/export_report.json
cp runs/signal_teacher/metrics.json reports/signal_teacher_metrics.json
.venv/bin/python scripts/check_web_model.py --export-report reports/export_report.json
.venv/bin/python scripts/results_table.py --model-dir web/model --teacher reports/signal_teacher_metrics.json --report reports/export_report.json   # the Results tables

# 6. Stress test of the copied model (about 13 minutes)
.venv/bin/python scripts/stress_test.py --model-dir web/model --out reports/stress_test.json
.venv/bin/python scripts/stress_test.py --from-json reports/stress_test.json --table > reports/stress_test.md

# 7. Further counts that the README and the page quote (a few seconds, runs no model)
.venv/bin/python scripts/extra_report.py --logits $R/export_logits.npz --out reports/extra_report.json
```

The shipped model is this recipe run once, under the name `image_cpu_convnext_atto`
(`--set name=image_cpu_convnext_atto`): 20 epochs of 9,600 rendered pages in 5.1 hours, best
validation score at the last epoch.

Step 3b fits the input check head again on the frozen network (about 30 minutes), with pages
turned by 90, 180 and 270 degrees as extra negatives. The head that came out of training let
about half of the upside-down pages pass. No other head changes: every clinical number of the
export is the same with and without the refit. The export itself takes about 30 to 60 minutes,
depending on what else runs on the machine. The shipped export recorded 57 minutes in
`reports/export_report.json`; an earlier one, in the git history of that file, recorded 33.

Step 7 runs after the copy in step 5. It runs no model: it reads the outputs that the export
stored next to the checkpoint (`export_logits.npz`), the model in `web/model/`,
`reports/export_report.json`, the processed manifests, the Chongqing table below
`data/raw/chongqing/`, and the PTB-XL database file below `data/raw/ptb-xl/` (`--data-dir`
names another data folder). It first checks that these files belong to one export and stops
when they do not.

Some fixed lines under rows of the page quote test numbers of the shipped model (`ROW_SCOPE`
and `MEASURED_ON` in `web/format.js`; the numbers are in the three reports of steps 5 to 7).
The page shows those parts only for that model. After a new export, read the numbers again
from the new reports, rewrite the lines, and update `MEASURED_ON`. Until then
`node web/tests/unit.mjs` fails and the page shows the general part of each line only (see
"Row lines" in `web/README.md`).

The export step fits the calibration and the band cuts on the validation split, measures
everything else on the test split, and writes `export_report.json` next to the model. Read it
before copying: a head whose validation AUROC is too low is withheld and listed by the app as
not available. `check_web_model.py` sends 60 fixed pictures through Python, the server API,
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

The Results come from a small model that saw 192,000 rendered pages (fewer than four passes
over the 52,236 training ECGs) in 5 hours on 4 CPU cores. For a stronger model use
`configs/image_gpu.yaml` (larger encoder, 512 x 704 input, more epochs) on any single GPU, and
more training negatives from MIMIC-IV-ECG, for example
`.venv/bin/python -m ecgai.data.mimic_ecg plan --src data/raw/mimic-iv-ecg --out data/processed/mimic_iv_ecg --n-neg 100000`,
followed by `download` and `convert` again. The default selection already holds every eligible
validation and test patient and nearly every training patient with a positive label (3,095 of
3,096), with up to three ECGs per patient in each label group: 7,788 of their 12,421 positive
index ECGs.
The GPU config has not been run here, so its training time and results are not known.

Before a long run, check that PyTorch sees the GPU:
`.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
If it prints `False`, install the CUDA build of PyTorch that the selector on pytorch.org gives
for your card (the RTX 50 series needs a build for CUDA 12.8 or newer). Then start with the
short trial named at the top of `configs/image_gpu.yaml`.

### Adding EchoNext (LV systolic dysfunction, structural disease, wall thickness)

1. Create a PhysioNet account and sign the data use agreement at
   https://physionet.org/content/echonext/ (no training course needed).
2. Download the files into `data/raw/echonext/`, with the ZIP link in the "Files" section of
   that page or with the usual PhysioNet command (not run here; it asks for your password):
   `wget -r -N -c -np -nH --cut-dirs=3 -P data/raw/echonext --user YOUR_USERNAME --ask-password https://physionet.org/files/echonext/1.1.1/`
   `EchoNext_metadata_100k.csv` and the three `EchoNext_<split>_waveforms.npy` files must end
   up directly in `data/raw/echonext/`. The agreement is personal: keep the files on your own
   machine.
3. `.venv/bin/python -m ecgai.data.echonext --src data/raw/echonext --out data/processed/echonext`
4. Add `data/processed/echonext` to `stores:` in `configs/signal_teacher.yaml` and in the image
   config you train (the line is there as a comment in both), then retrain the teacher first
   and the image model after it.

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
| `scripts/` | Pretrained weights, learning check, input check refit, model check in the browser, results tables, stress test, extra report (`extra_report.py`), folder scoring, sample pages |
| `reports/` | Reports of the shipped model: export report and teacher metrics (the source of the Results tables), stress test, `extra_report.json` (further counts that this README and the page quote), and `outside_samples.csv` (the 12 pages from another generator) |
| `tests/`, `web/tests/` | Python tests, browser parity and end-to-end tests |

## Limits

What the numbers mean:

- Trained and tested on rendered pages, not on real photographs. "Photo" results use synthetic
  photo effects on the five standard layouts, with a few pages at half or double gain (about
  10%) and at 50 mm/s (about 5%). "Varied" results add Cabrera and rare layouts, dark pages
  and crops, and have more pages at half or double gain (about half) and at 50 mm/s (about a
  quarter). Neither contains a real photograph.
- Single-centre labels for OMI (Chongqing) and new AF (Boston). No external validation.
- Probabilities are calibrated to the validation cohorts above, not to your population. The OMI
  probability assumes a patient sent to angiography within a day (about 1 in 10 with OMI); the
  acute MI probability assumes a patient sent to angiography within 7 days (about 15% with an
  acute MI); the AF probability assumes a patient who comes back for later ECGs.
- Every row is calibrated on its own, so rows can disagree. On 7% of the Chongqing test ECGs
  on clean pages (132 of 1,794), 10% on simulated photos, and 15% on varied pages, the OMI
  probability is higher than the acute MI probability, although every OMI is an acute MI. The
  two rows are also calibrated on different groups: the OMI row on ECGs within 24 hours
  before angiography, the acute MI row on ECGs up to 7 days before it.
- The OMI test set has 87 positives, so chance moves its AUROC by several points: the same
  model scored 0.87 on validation and 0.92 on test. These numbers cannot be compared with the
  published Chongqing benchmark, whose test labels are hidden.
- All OMI positives come from Chongqing, and PTB-XL ECGs were used as extra negatives. A probe
  shows that the OMI head reads the ECG and not only the source: PTB-XL ECGs with an acute ST
  elevation pattern got a median OMI probability of 21% on validation (11 ECGs: none in the
  low band, 5 in the high band) and 23% on test (14 ECGs: 3 low, 7 high), against 2% for
  Chongqing patients without OMI and 0.6% for PTB-XL ECGs without infarction or ischemia.
  Still, the OMI probability on pages from other hospitals may run low, and it has not been
  tested there.
- The OMI head also gives high values to old infarcts. PTB-XL has no angiography, but its
  reports give the stage of an infarct. On clean pages, 19 of the 166 PTB-XL test ECGs with an
  infarct in the chronic stage (stage III, or II to III) are in the OMI high band (11%) and
  66 more in the intermediate band (validation: 21 and 79 of 166). Of the 72 PTB-XL test ECGs
  in the OMI high band, 59 carry an infarction statement and only 7 the acute stage label. So
  an old infarct can look like an occlusion to this head, and the band counts shown on the
  page hold for the angiography cohort only.
- Not tested for OMI: left bundle branch block, STEMI equivalents, time from symptom onset,
  and results by sex or age. Paced rhythm is nearly untested: the Chongqing table flags 33
  validation and test ECGs with an OMI label as paced (it does not say what the flag means
  exactly), and 6 of them are an OMI: 2 in the low band, 3 intermediate, 1 high (one picture
  per ECG). 390 PTB-XL ECGs with LBBB and 236 with pacing served as OMI negatives in
  training, so the head may have learned these patterns as "no OMI". Women are 33 of the 169
  OMI ECGs in validation and test; the Chongqing cohort is 60% male with a median age of 66.
- New AF is the hardest target here and the weakest result. The label is an ECG machine
  statement on a later hospital ECG, so AF found elsewhere or never recorded counts as no AF.
  MIMIC-IV-ECG carries no age or sex, so there are no results by subgroup.
- The new AF estimates are defined for sinus rhythm only. On ECGs in AF or with pacing the two
  heads return high values (on clean pages, 339 of the 361 test ECGs in AF are in the 1 year
  high band), so the page hides both rows when the model's own rhythm rows flag AF, flutter or
  pacing. On clean test pages that rule misses about 1 in 7 ECGs in AF (49 of 361; 28 of the
  49 then show the 1 year row in its high band) and 3 of 28 paced ECGs, a small sample
  (validation: 30 of 357 and 2 of 29). For those ECGs the new AF estimates are shown and mean
  nothing. The rule likely misses more when the picture is off. The stress test did not
  measure the rule itself, only the AF row, which does nearly all of the rule's work on ECGs
  in AF. Of the 49 PTB-XL ECGs in AF of that test, 88% are in the AF high band on a straight
  page, 78% at 10 degrees of rotation, 51% at 15 degrees, and 47% with a strong pink grid and
  thin traces.
  The rule also hides both rows by mistake on sinus rhythm ECGs: on 83 of the 4,783 test
  index ECGs of the 1 year label as clean pages (1.7%) and on 152 as simulated photos (3.2%).
- Bands are shown only for heads with at least 20 positive and 20 negative validation ECGs.
  The band cuts are the 90% sensitivity and 90% specificity points on validation; the rates on
  the test split are reported next to them.
- The signal teacher predicts its own training ECGs when it guides the image model, so the
  image model can inherit some of its overfit. Validation and test ECGs are never used for
  training.

What the picture must look like (numbers in "Stress test" above):

- One 10-second, 12-lead adult ECG per picture, all 12 leads in view. Two ECGs in one picture
  pass the input check and give wrong numbers.
- The page fills most of the picture: at least about 70% of its width. A landscape page in a
  portrait photo is too small.
- Straight and upright: rotation up to about 10 degrees, phone tilt up to about 45 degrees
  with the top edge away and up to about 30 degrees with the right edge away (no other tilt
  was tested). Use the Rotate button for sideways or upside-down pictures.
- 10 mm/mV and 25 mm/s. The model does not read the calibration pulse, so other gains shift
  the voltage findings (LVH, low voltage), and 50 mm/s under-reads AF and over-reads first
  degree AV block. Pages with chest leads at half gain are not supported.
- Traces clearly darker than the grid.
- The baseline model reads the page at 320 x 448 pixels, about 1.6 pixels per mm of paper
  (about 1.1 on pages with 12 rows). Fine detail is lost; the GPU config reads about 2.5.
- An input check rejects pictures that do not look like an upright 12-lead ECG page. It was
  fitted on generated pictures only, so it can be wrong on real ones; the page lets you
  override it. It does not reliably catch two ECGs in one picture (96% to 99% pass), a page
  with its left half cut off (88%), a page at half of the picture width (80%), or a rotation
  of 15 to 20 degrees (94% and 72%). A page mirrored left to right often passes too. The
  stress test does not hold this case and no report file holds a number for it; in one check
  of 100 clean PTB-XL test pages, 40 passed when mirrored.

Outside what the labels cover: lead misplacement, pediatric ECGs, and single-lead or wearable
recordings.

Comparable commercial tools (PMcardio OMI, Anumana) are sold as regulated medical devices in
some regions. Putting this model in front of clinicians for patient care would need the same
path.

## Related work

- Sangha V, et al. Automated multilabel diagnosis on electrocardiographic images and signals. Nat Commun. 2022. (Yale CarDS Lab image models; also LV dysfunction and HCM follow-ups.)
- Reyna MA, et al. George B. Moody PhysioNet Challenge 2024: digitization and classification of ECG images.
- Herman R, et al. International evaluation of an AI-powered ECG model detecting acute coronary occlusion MI. Eur Heart J Digit Health. 2024.
- Poterucha TJ, et al. Detecting structural heart disease from electrocardiograms using AI. Nature. 2025. (EchoNext.)
- HeartWise DeepECG (Montreal Heart Institute): released ECG model weights for research use. License terms were not resolved, so they are not used here.

## Data sources and licenses

| Dataset | License | Citation |
| --- | --- | --- |
| PTB-XL v1.0.3 | CC BY 4.0 | Wagner P, et al. Sci Data. 2020;7:154 |
| Chongqing ACS ECG | CC0 1.0 | Du et al. Sci Data. 2026. doi:10.6084/m9.figshare.29925314 |
| MIMIC-IV-ECG v1.0 | ODbL 1.0 | Gow B, et al. PhysioNet. 2023 |
| EchoNext v1.1.1 (optional) | PhysioNet Restricted Health Data License 1.5.0 | Poterucha TJ, et al. Nature. 2025 |

ImageNet weights: timm ConvNeXt (Apache-2.0). Browser runtime: onnxruntime-web (MIT).
