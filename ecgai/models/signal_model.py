"""1D signal model: a compact ResNet over the raw 12-lead waveform.

It is trained on the same waveforms as the image model and is used only at training time, as a
distillation teacher and as a reference for what the waveforms can support. It is never deployed.

Input   float32 [B, 12, N_SAMPLES] in millivolts, lead order ecgai.core.LEADS, 250 Hz.
Output  float32 [B, n_tasks] logits, one per task in ecgai.tasks.TASK_KEYS order.

Temporal layout for the default 2500 samples (10 s):
    stem      conv k=15 stride 2, max pool stride 2     2500 -> 1250 -> 625
    stage 1   width      channels, stride 2             625 -> 313
    stage 2   2 * width  channels, stride 2             313 -> 157
    stage 3   4 * width  channels, stride 2             157 -> 79
    stage 4   8 * width  channels, stride 2             79 -> 40   (one feature per 0.25 s)
    head      global average + global max pooling, dropout, linear
Most of the weights sit in the last two stages, where the sequence is short, so the model has a
few million parameters but is cheap enough to train on CPU.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from ecgai.core import N_LEADS

# Fixed input scaling (no dataset statistics): 1 mV maps to INPUT_SCALE model units. The sample
# standard deviation of a 12-lead ECG is roughly 0.25 mV, so 4.0 gives inputs of about unit scale.
INPUT_SCALE = 4.0
# Saturation limit in mV. Real ECG deflections stay well below this; it only tames electrode
# artifacts and int16 clipping (32.7 mV) so one corrupted lead cannot dominate the batch statistics.
CLAMP_MV = 8.0

N_STAGES = 4


class ResBlock1d(nn.Module):
    """Basic residual block: conv-BN-ReLU-conv-BN plus a shortcut, then ReLU.

    x [B, c_in, L] -> [B, c_out, ceil(L / stride)].
    """

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int) -> None:
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU(inplace=True)
        # The block starts as an identity mapping, which keeps early training stable at high
        # learning rates.
        nn.init.zeros_(self.bn2.weight)

        if stride == 1 and c_in == c_out:
            self.shortcut: nn.Module = nn.Identity()
        else:
            # Average before the 1x1 projection so no input sample is skipped (ResNet-D shortcut).
            layers: list[nn.Module] = []
            if stride > 1:
                layers.append(nn.AvgPool1d(stride, ceil_mode=True, count_include_pad=False))
            layers += [nn.Conv1d(c_in, c_out, 1, bias=False), nn.BatchNorm1d(c_out)]
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.shortcut(x))


class ECGSignalModel(nn.Module):
    """Compact 1D ResNet for 12-lead ECG waveforms.

    n_tasks: number of output logits.
    width:   channels of the first stage; stages use width * (1, 2, 4, 8).
    depth:   residual blocks per stage, one int for all four stages or four ints.
    drop:    dropout probability before the linear head.
    kernel:  kernel size of the residual convolutions, in samples of the (downsampled) sequence.

    The default (width 32, depth 2) has about 2.2 million parameters.
    """

    def __init__(
        self,
        n_tasks: int,
        width: int = 32,
        depth: int | Sequence[int] = 2,
        drop: float = 0.2,
        kernel: int = 7,
        in_leads: int = N_LEADS,
    ) -> None:
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError("kernel must be odd so that padding keeps the sequence aligned")
        depths = [int(depth)] * N_STAGES if isinstance(depth, int) else [int(d) for d in depth]
        if len(depths) != N_STAGES or min(depths) < 1:
            raise ValueError(f"depth must be one int or {N_STAGES} ints, all at least 1, got {depth!r}")
        self.n_tasks = int(n_tasks)

        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, width, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        blocks: list[nn.Module] = []
        c_in = width
        for stage, n_blocks in enumerate(depths):
            c_out = width * 2**stage
            for b in range(n_blocks):
                blocks.append(ResBlock1d(c_in, c_out, kernel, stride=2 if b == 0 else 1))
                c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.feature_dim = 2 * c_in
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(self.feature_dim, self.n_tasks)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 12, L] in mV -> pooled features [B, feature_dim] (average and max over time)."""
        if x.ndim != 3 or x.shape[1] != self.stem[0].in_channels:
            raise ValueError(f"expected [B, {self.stem[0].in_channels}, L] in mV, got {tuple(x.shape)}")
        x = x.clamp(-CLAMP_MV, CLAMP_MV) * INPUT_SCALE
        x = self.blocks(self.stem(x))
        return torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 12, N_SAMPLES] in mV -> logits [B, n_tasks]."""
        return self.head(self.drop(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
