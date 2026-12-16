"""Log-mel front end for the trained diagnoser.

This is the exact feature extraction the diagnoser was trained with: 64 HTK
mel bands, 512-point Hann STFT at 100 frames per second, log power, then
per-clip standardisation. Training and inference share this file so the
network never sees a feature distribution it was not fitted on.

Numpy and torch only; librosa is used elsewhere in the server but not here.
"""

from __future__ import annotations

import numpy as np
import torch

SR = 16_000
N_FFT = 512
HOP = 160  # 100 frames per second
N_MELS = 64


def mel_filterbank(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """HTK-style triangular mel filterbank, shape (n_fft // 2 + 1, n_mels)."""
    fmax = fmax or sr / 2.0

    def hz_to_mel(f: float) -> float:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    fb = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        if centre == left:
            centre = left + 1
        if right == centre:
            right = centre + 1
        for k in range(left, min(centre, fb.shape[0])):
            fb[k, m - 1] = (k - left) / max(1, centre - left)
        for k in range(centre, min(right, fb.shape[0])):
            fb[k, m - 1] = (right - k) / max(1, right - centre)
    return fb


MEL_FB = torch.from_numpy(mel_filterbank(SR, N_FFT, N_MELS))
WINDOW = torch.hann_window(N_FFT)


def log_mel_batch(clips: np.ndarray) -> torch.Tensor:
    """(N, T) float32 audio -> (N, 1, n_mels, frames) standardised log-mel."""
    x = torch.from_numpy(np.ascontiguousarray(clips, dtype=np.float32))
    x = x - x.mean(dim=1, keepdim=True)  # drop DC / offset
    spec = torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=WINDOW,
        center=True,
        return_complex=True,
    ).abs().pow(2.0)  # (N, freq, frames)
    mel = torch.matmul(MEL_FB.T, spec)  # (N, n_mels, frames)
    logmel = torch.log(mel + 1e-8)
    logmel = (logmel - logmel.mean(dim=(1, 2), keepdim=True)) / (
        logmel.std(dim=(1, 2), keepdim=True) + 1e-5
    )
    return logmel.unsqueeze(1)
