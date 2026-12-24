"""The image model: a timm backbone on one grayscale channel with one logit per task.

Input:  float32 [B, 1, H, W], preprocessed as in ecgai.preprocess (gray, letterboxed, normalized).
Output: float32 [B, n_tasks] logits, column t belongs to task_keys[t] of the checkpoint.

The same module is trained (ecgai.train.train_image), evaluated, and exported to ONNX
(ecgai.train.export). It holds no preprocessing, so the browser and the Python server can feed
it tensors made by their own implementation of the preprocess contract.
"""
from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn

# Backbones the training configs and the tests exercise. Any timm model that accepts in_chans=1,
# num_classes=0, and global average pooling works; this tuple is documentation, not a whitelist.
TESTED_BACKBONES: tuple[str, ...] = (
    "convnext_atto",
    "convnext_pico",
    "convnext_nano",
    "convnext_tiny",
    "efficientnet_b0",
    "efficientnet_b3",
    "resnet18",
)


class ECGImageModel(nn.Module):
    """timm backbone (global average pooled features) -> dropout -> linear head.

    backbone:        timm model name, optionally with a pretrained tag ("convnext_nano.d1h_in1k").
    n_tasks:         number of output logits.
    pretrained:      load ImageNet weights. Without pretrained_file timm downloads them (Hugging
                     Face hub or the release URL), which needs internet access.
    pretrained_file: local state dict file (see scripts/fetch_pretrained.py). Implies pretrained.
    drop_rate:       dropout probability on the pooled features, before the head.
    drop_path_rate:  stochastic depth rate inside the backbone.

    ImageNet weights have a 3-channel first convolution. timm adapts it to one channel by summing
    the kernel over RGB, which is exact for a gray image repeated three times; that is why
    ecgai.preprocess normalizes with the RGB-averaged ImageNet mean and std.
    """

    def __init__(
        self,
        backbone: str,
        n_tasks: int,
        pretrained: bool = False,
        pretrained_file: str | None = None,
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if n_tasks < 1:
            raise ValueError("n_tasks must be at least 1")
        kwargs: dict = {"in_chans": 1, "num_classes": 0, "global_pool": "avg"}
        if drop_path_rate:
            kwargs["drop_path_rate"] = float(drop_path_rate)
        if pretrained_file is not None:
            path = Path(pretrained_file)
            if not path.is_file():
                raise FileNotFoundError(
                    f"pretrained_file {path} does not exist; fetch it with scripts/fetch_pretrained.py "
                    "or set pretrained_file to null"
                )
            kwargs["pretrained_cfg_overlay"] = {"file": str(path)}
            pretrained = True
        self.backbone_name = backbone
        self.n_tasks = int(n_tasks)
        self.backbone = timm.create_model(backbone, pretrained=bool(pretrained), **kwargs)
        self.feature_dim = int(self.backbone.num_features)
        self.drop = nn.Dropout(float(drop_rate))
        self.head = nn.Linear(self.feature_dim, self.n_tasks)
        # Small head weights keep the first gradients into the pretrained backbone small.
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 1, H, W] -> pooled backbone features [B, feature_dim]."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 1, H, W] float32 -> logits [B, n_tasks]."""
        return self.head(self.drop(self.features(x)))

    @torch.no_grad()
    def init_head_bias(self, prior: torch.Tensor) -> None:
        """Set each head bias to logit(prior), so training starts from the base rates.

        prior: float [n_tasks], the expected share of positives per task among the samples the
        model will be trained on. Entries that are NaN (task without labels) keep a zero bias.
        """
        prior = torch.as_tensor(prior, dtype=torch.float32).reshape(-1)
        if prior.shape[0] != self.n_tasks:
            raise ValueError(f"prior has {prior.shape[0]} entries for {self.n_tasks} tasks")
        known = torch.isfinite(prior)
        p = prior.clamp(1e-4, 1.0 - 1e-4)
        bias = torch.where(known, torch.log(p / (1.0 - p)), torch.zeros_like(p))
        self.head.bias.copy_(bias.to(self.head.bias))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
