"""Task registry: every prediction head the model can have.

Groups
------
target   The clinical targets the platform exists for. Several need labels that only exist in
         credentialed or echo-linked datasets, so a given checkpoint may not have trained them.
finding  ECG pattern findings that open data (PTB-XL) can supervise directly.
aux      Auxiliary heads (sex, age bands) used only to improve the shared representation, plus
         the input check head (INPUT_CHECK_TASK). They are never shown as predictions.

A checkpoint records which tasks it actually trained (see ecgai.train.export). The web app shows
only trained tasks and lists the rest as "not available in this model".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Task:
    key: str
    name: str
    group: str  # "target" | "finding" | "aux"
    kind: str  # "diagnosis" (present now) | "risk" (future event)
    description: str  # what a positive label means, in one or two sentences
    label_sources: tuple[str, ...] = ()  # dataset keys able to label this task

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label_sources"] = list(self.label_sources)
        return d


# Key of the hidden head that says whether the pasted image is an ECG page at all.
INPUT_CHECK_TASK = "aux_ecg_page"

TASKS: tuple[Task, ...] = (
    # ---- clinical targets -------------------------------------------------------------
    Task(
        "omi",
        "Occlusion MI (OMI)",
        "target",
        "diagnosis",
        "Acute culprit coronary occlusion on angiography (TIMI flow 0 to 1 before PCI) on an ECG recorded within "
        "24 hours before the angiogram (median about 5 hours for the OMI ECGs), so the artery may have been open "
        "or closed when the ECG was recorded. An artery that reopened before the angiogram counts as negative, "
        "even with a STEMI diagnosis. This is narrower than the usual OMI definition, which also counts TIMI 2 "
        "flow and an open culprit artery with a very high troponin. Labels come from the open Chongqing ACS "
        "dataset, where every patient was referred for angiography. The probability is calibrated to that "
        "cohort, where about 1 in 10 ECGs is an OMI and most ECGs without OMI had no acute MI. A high value "
        "mostly means that an acute MI is likely, not that the artery is occluded.",
        ("chongqing", "ptbxl"),
    ),
    Task(
        "lvsd",
        "LV systolic dysfunction (LVEF 45% or less)",
        "target",
        "diagnosis",
        "Left ventricular ejection fraction of 45% or less on an echocardiogram paired with the ECG.",
        ("echonext", "mimic_iv_echo"),
    ),
    Task(
        "shd",
        "Structural heart disease (composite)",
        "target",
        "diagnosis",
        "Any echo-confirmed structural heart disease: reduced LVEF, increased LV wall thickness, RV dysfunction, "
        "moderate or severe valve disease, pulmonary hypertension, or pericardial effusion.",
        ("echonext",),
    ),
    Task(
        "lv_wall_thick",
        "Increased LV wall thickness (1.3 cm or more)",
        "target",
        "diagnosis",
        "LV wall thickness of 1.3 cm or more on echo. This is the structural phenotype shared by HCM and cardiac "
        "amyloidosis (and by hypertensive heart disease and aortic stenosis). Most cases are hypertension or "
        "aortic stenosis. It is not a test for HCM or amyloidosis.",
        ("echonext", "mimic_iv_echo"),
    ),
    Task(
        "hcm",
        "Hypertrophic cardiomyopathy",
        "target",
        "diagnosis",
        "Clinically diagnosed hypertrophic cardiomyopathy. No public ECG dataset carries this label; it needs "
        "diagnosis-linked credentialed data (MIMIC-IV, HEEDB) or private cohorts.",
        ("mimic_iv_clinical", "heedb"),
    ),
    Task(
        "amyloid",
        "Cardiac amyloidosis",
        "target",
        "diagnosis",
        "Clinically diagnosed cardiac amyloidosis (ATTR or AL). No public ECG dataset carries this label; it needs "
        "diagnosis-linked credentialed data (HEEDB) or private cohorts.",
        ("mimic_iv_clinical", "heedb"),
    ),
    Task(
        "af_risk_1y",
        "New atrial fibrillation on a later ECG within 1 year",
        "target",
        "risk",
        "Sinus rhythm ECG from a patient with no AF on any earlier ECG, who has AF or flutter on a later ECG "
        "between 30 days and 1 year afterwards. AF within 30 days is left out (usually paroxysmal AF already "
        "present). AF is the ECG machine's reading. Calibrated to patients who had a later ECG at 1 year or "
        "beyond at the same hospital. Defined only for ECGs in sinus rhythm without pacing. The page does not "
        "show it when the model flags the ECG for atrial fibrillation, flutter, or paced rhythm.",
        ("mimic_iv_ecg",),
    ),
    Task(
        "af_risk_5y",
        "New atrial fibrillation on a later ECG within 5 years",
        "target",
        "risk",
        "Sinus rhythm ECG from a patient with no AF on any earlier ECG, who has AF or flutter on a later ECG "
        "between 30 days and 5 years afterwards. AF within 30 days is left out (usually paroxysmal AF already "
        "present). AF is the ECG machine's reading. Calibrated to patients who had a later ECG at 5 years or "
        "beyond at the same hospital. Defined only for ECGs in sinus rhythm without pacing. The page does not "
        "show it when the model flags the ECG for atrial fibrillation, flutter, or paced rhythm.",
        ("mimic_iv_ecg",),
    ),
    # ---- ECG findings supervised by open data -----------------------------------------
    Task(
        "acute_mi",
        "Acute MI (STEMI or NSTEMI)",
        "finding",
        "diagnosis",
        "Clinical diagnosis of acute myocardial infarction in a patient referred for angiography (Chongqing ACS "
        "dataset). It is the diagnosis the hospital made in that cohort, not a reading of the ECG.",
        ("chongqing",),
    ),
    Task(
        "acute_mi_pattern",
        "Acute MI pattern (ST elevation stage)",
        "finding",
        "diagnosis",
        "Acute stage of infarction on the ECG (PTB-XL infarction stadium I or I to II with a confirmed infarction "
        "statement). An ECG pattern label, not an angiographic label.",
        ("ptbxl",),
    ),
    Task(
        "mi_any",
        "Myocardial infarction pattern (any age)",
        "finding",
        "diagnosis",
        "Cardiologist-labeled infarction of any location and age.",
        ("ptbxl",),
    ),
    Task(
        "ischemic_sttc",
        "Ischemic ST-T changes",
        "finding",
        "diagnosis",
        "Cardiologist-labeled ischemic ST-T changes or subendocardial injury.",
        ("ptbxl",),
    ),
    Task(
        "lvh",
        "LV hypertrophy pattern",
        "finding",
        "diagnosis",
        "Cardiologist-labeled left ventricular hypertrophy on the ECG.",
        ("ptbxl",),
    ),
    Task(
        "low_voltage",
        "Low QRS voltage",
        "finding",
        "diagnosis",
        "Low QRS voltage in the frontal and horizontal leads.",
        ("ptbxl",),
    ),
    Task(
        "afib_flutter",
        "Atrial fibrillation or flutter (current rhythm)",
        "finding",
        "diagnosis",
        "The recorded rhythm is atrial fibrillation or atrial flutter.",
        ("ptbxl", "mimic_iv_ecg"),
    ),
    Task("lbbb", "Left bundle branch block", "finding", "diagnosis", "Complete left bundle branch block.", ("ptbxl",)),
    Task("rbbb", "Right bundle branch block", "finding", "diagnosis", "Complete right bundle branch block.", ("ptbxl",)),
    Task("av_block_1", "First degree AV block", "finding", "diagnosis", "First degree AV block.", ("ptbxl",)),
    Task("paced", "Paced rhythm", "finding", "diagnosis", "Artificial pacemaker rhythm.", ("ptbxl",)),
    Task(
        "normal_ecg",
        "Normal ECG",
        "finding",
        "diagnosis",
        "ECG labeled normal, with none of the other findings in this list.",
        ("ptbxl",),
    ),
    # ---- auxiliary heads (hidden) ------------------------------------------------------
    Task("aux_male", "Male sex", "aux", "diagnosis", "Recorded sex is male.", ("ptbxl", "chongqing", "echonext")),
    Task("aux_age_gt40", "Age over 40", "aux", "diagnosis", "Age above 40 years.", ("ptbxl", "chongqing", "echonext")),
    Task("aux_age_gt60", "Age over 60", "aux", "diagnosis", "Age above 60 years.", ("ptbxl", "chongqing", "echonext")),
    Task("aux_age_gt75", "Age over 75", "aux", "diagnosis", "Age above 75 years.", ("ptbxl", "chongqing", "echonext")),
    # ---- input check (hidden; gates the display of every other head) ---------------------
    Task(
        INPUT_CHECK_TASK,
        "Full 12-lead ECG page",
        "aux",
        "diagnosis",
        "The image shows a 12-lead ECG page. Positives are rendered ECG pages; negatives are generated "
        "non-ECG images and pages with too few leads (ecgai.render). Trained only by the image model.",
        ("synthetic",),
    ),
)

TASK_KEYS: tuple[str, ...] = tuple(t.key for t in TASKS)
_BY_KEY = {t.key: t for t in TASKS}

assert len(_BY_KEY) == len(TASKS), "duplicate task keys"


def get_task(key: str) -> Task:
    return _BY_KEY[key]


def task_index(key: str) -> int:
    return TASK_KEYS.index(key)
