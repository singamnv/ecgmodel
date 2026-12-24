"""Dataset cards: provenance, access level, and license for every dataset key used in manifests.

The export step copies the cards of the datasets a model was trained on into model_meta.json, so
the web app can show attribution and license terms next to each prediction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DatasetCard:
    key: str
    name: str
    access: str  # "open" | "restricted_dua" | "credentialed"
    license: str
    url: str
    citation: str
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


CARDS: dict[str, DatasetCard] = {
    c.key: c
    for c in (
        DatasetCard(
            "ptbxl",
            "PTB-XL v1.0.3",
            "open",
            "CC BY 4.0",
            "https://physionet.org/content/ptb-xl/1.0.3/",
            "Wagner P, et al. PTB-XL, a large publicly available electrocardiography dataset. Sci Data. 2020;7:154.",
        ),
        DatasetCard(
            "chongqing",
            "Chongqing ACS 12-lead ECG dataset",
            "open",
            "CC0 1.0 (public domain dedication)",
            "https://doi.org/10.6084/m9.figshare.29925314",
            "Du et al. A large-scale 12-lead electrocardiogram dataset for acute coronary syndrome prediction "
            "containing 19,955 ECGs. Sci Data. 2026.",
            "Single centre. Every patient was referred for coronary angiography. OMI means a culprit artery "
            "with TIMI flow 0 to 1 before PCI.",
        ),
        DatasetCard(
            "mimic_iv_ecg",
            "MIMIC-IV-ECG v1.0",
            "open",
            "Open Database License (ODbL) v1.0",
            "https://physionet.org/content/mimic-iv-ecg/1.0/",
            "Gow B, et al. MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (version 1.0). PhysioNet. 2023.",
            "AF labels come from the ECG machine's statements, not from confirmed diagnoses. Future AF means "
            "AF on a later ECG in the same hospital system, and patients without a later ECG are not used.",
        ),
        DatasetCard(
            "echonext",
            "EchoNext v1.1.1",
            "restricted_dua",
            "PhysioNet Restricted Health Data License 1.5.0 (research use only, signed data use agreement)",
            "https://physionet.org/content/echonext/1.1.1/",
            "Poterucha TJ, et al. Detecting structural heart disease from electrocardiograms using AI. Nature. 2025.",
            "Models trained on this data inherit its research-only terms. Confirm before any public deployment.",
        ),
    )
}


def get_card(key: str) -> DatasetCard:
    return CARDS[key]
