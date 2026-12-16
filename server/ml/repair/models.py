"""Network definitions for the three trained repair models.

Architectures are unchanged from the training scripts, because the checkpoints
are plain ``state_dict``s: any change here makes the shipped weights fail to
load (which is loud, not silent, in ``engine.py``).

    DiagnoserNet        ~150k params, log-mel -> (SNR dB, clipped fraction)
    DenoiserNet         ~0.4M, magnitude mask over a 512-point STFT
    DeclipperNet        ~0.9M, time-domain residual on the clipped waveform
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import N_MELS

# The SNR head is trained in units of this, so its raw output stays near [-1, 1].
SNR_SCALE = 30.0


class DiagnoserNet(nn.Module):
    """Three conv blocks, pooled, two regression heads."""

    def __init__(self, n_mels: int = N_MELS, width: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.trunk = nn.Sequential(
            nn.Flatten(), nn.Linear(width * 16, 128), nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.snr_head = nn.Linear(128, 1)
        self.clip_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.body(x))
        snr = self.snr_head(h).squeeze(1) * SNR_SCALE  # dB
        clip = torch.sigmoid(self.clip_head(h)).squeeze(1)
        return snr, clip


def _conv_block(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2),
    )


class DenoiserNet(nn.Module):
    """Small time+frequency pooled U-Net mask predictor.

    The first conv runs at full resolution with few channels; everything after
    pools (2, 2) so the expensive layers work on ~64x31 instead of 257x188.
    """

    def __init__(self):
        super().__init__()
        self.e1 = _conv_block(1, 16, 5)
        self.e2 = _conv_block(16, 32)
        self.e3 = _conv_block(32, 64)
        self.bott = _conv_block(64, 64)
        self.d2 = _conv_block(64 + 32, 32)
        self.d1 = _conv_block(32 + 16, 16)
        self.out = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x):  # (B, 1, F, T)
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, (2, 2)))
        e3 = self.e3(F.avg_pool2d(e2, (2, 2)))
        b = self.bott(e3)
        d2 = self.d2(torch.cat([F.interpolate(b, size=e2.shape[-2:], mode="nearest"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], 1))
        return torch.sigmoid(self.out(d1))


def _conv1d(cin: int, cout: int, k: int = 11) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding=k // 2),
        nn.BatchNorm1d(cout),
        nn.LeakyReLU(0.2),
    )


class DeclipperNet(nn.Module):
    """Predicts a residual; the output is ``clipped_input + residual``."""

    def __init__(self):
        super().__init__()
        self.e1 = _conv1d(1, 16)
        self.e2 = _conv1d(16, 32)
        self.e3 = _conv1d(32, 64)
        self.bott = _conv1d(64, 128)
        self.d3 = _conv1d(128 + 64, 64)
        self.d2 = _conv1d(64 + 32, 32)
        self.d1 = _conv1d(32 + 16, 16)
        self.out = nn.Conv1d(16, 1, 1)
        # Training started from the identity (out = clipped input).
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):  # (B, 1, N)
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool1d(e1, 2))
        e3 = self.e3(F.avg_pool1d(e2, 2))
        b = self.bott(F.avg_pool1d(e3, 2))
        d3 = self.d3(torch.cat([F.interpolate(b, size=e3.shape[-1]), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[-1]), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-1]), e1], 1))
        return x + self.out(d1)  # residual on the clipped input
