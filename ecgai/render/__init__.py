"""ECG page rendering and photo style augmentation (the only images the model is trained on)."""
from ecgai.render.augment import augment_photo
from ecgai.render.negatives import NON_ECG_KINDS, render_non_ecg
from ecgai.render.renderer import (
    CABRERA,
    FONTS,
    PROFILES,
    RenderParams,
    configure_worker,
    lead_grid,
    page_layout,
    present_signal,
    render_page,
    render_training_image,
    sample_params,
)

__all__ = [
    "CABRERA",
    "FONTS",
    "NON_ECG_KINDS",
    "PROFILES",
    "RenderParams",
    "augment_photo",
    "configure_worker",
    "lead_grid",
    "page_layout",
    "present_signal",
    "render_non_ecg",
    "render_page",
    "render_training_image",
    "sample_params",
]
