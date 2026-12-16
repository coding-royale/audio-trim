"""Transient / click removal ("declick") for mechanical and impulsive noise.

Piano key clatter, knocks, ticks, crackle and mic pops are short broadband
bursts. A stationary spectral gate (``_spectral_subtract``) barely touches
them: it learns a per-bin noise profile and these bursts are not stationary.

This detector works in the time-frequency domain instead:

1. Find frames where the high band (> 3 kHz) jumps above its local median
   baseline by ``hi_db``. A lower ``lo_db`` threshold with hysteresis extends
   the run to its quiet edges so the whole burst is covered.
2. For those frames only, cap each frequency bin at ``k * baseline`` where
   ``baseline`` is the per-bin median of the surrounding *non-transient*
   frames. Bass and low-mids are capped more loosely than highs.
3. Reconstruct with the original phase. Sustained harmonics survive because
   their level is already present in the neighbouring frames; the broadband
   burst — which is not — is flattened back to that level.

Known trade-off: a note attack that starts with the clank is softened too.
That is the point for a mechanical-noise complaint, but this is not a tool for
restoring an intentionally percussive mix. Room echo is untouched.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

# (hi_db, lo_db) detection thresholds per strength setting.
_THRESHOLDS = {
    "gentle": (7.0, 2.0),
    "standard": (5.0, 1.5),
    "strong": (4.0, 1.0),
}

_HOP = 128
_N_FFT = 1024
_DET_FFT = 512


def _runs(mask: np.ndarray, gap: int = 3) -> list[tuple[int, int]]:
    idx = np.where(mask)[0]
    out: list[tuple[int, int]] = []
    if idx.size == 0:
        return out
    start = prev = int(idx[0])
    for i in idx[1:]:
        if int(i) - prev > gap:
            out.append((start, prev))
            start = int(i)
        prev = int(i)
    out.append((start, prev))
    return out


def _declick_channel(x: np.ndarray, sr: int, hi_db: float, lo_db: float) -> tuple[np.ndarray, int]:
    import librosa

    x = np.asarray(x, dtype=np.float32)
    if x.size < 2048 or not np.any(x):
        return x, 0

    # 1) Detection on a fine STFT (512-point window) for good time resolution.
    sd = librosa.stft(x, n_fft=_DET_FFT, hop_length=_HOP, window="hann", center=True)
    magd = np.abs(sd)
    fd = librosa.fft_frequencies(sr=sr, n_fft=_DET_FFT)
    hf = magd[fd >= 3000.0]
    if hf.shape[0] == 0:
        return x, 0
    hf_db = 20.0 * np.log10(np.sqrt((hf ** 2).mean(axis=0)) + 1e-12)
    base_size = max(11, int(0.29 * sr / _HOP) | 1)
    base = median_filter(hf_db, size=base_size, mode="nearest")
    score = hf_db - base

    runs_d = [(s, e) for (s, e) in _runs(score > lo_db, gap=2) if score[s:e + 1].max() >= hi_db]
    if not runs_d:
        return x, 0

    # 2) Repair on the 1024-point STFT.
    s_full = librosa.stft(x, n_fft=_N_FFT, hop_length=_HOP, window="hann", center=True)
    mag = np.abs(s_full)
    phase = np.angle(s_full)
    n_frames = mag.shape[1]
    flagged = np.zeros(n_frames, dtype=bool)
    pad = 2
    for s, e in runs_d:
        flagged[max(0, s - pad):min(n_frames, e + pad + 1)] = True

    freqs = librosa.fft_frequencies(sr=sr, n_fft=_N_FFT)
    band = 900.0
    k = np.where(freqs < band, 6.0, 1.0)[:, None]
    clean = mag.copy()

    # Leave sub-120 Hz alone: that is piano body / rumble, never a click.
    low_bins = int(np.searchsorted(freqs, 120.0))
    base_half = max(8, int(0.174 * sr / _HOP))

    for s, e in _runs(flagged, gap=1):
        lo = max(0, s - base_half)
        hi = min(n_frames, e + base_half + 1)
        seg = np.arange(lo, hi)
        keep = ~flagged[seg]
        if int(keep.sum()) < 5:
            continue
        baseline = np.median(mag[:, seg[keep]], axis=1, keepdims=True)
        clean[:, s:e + 1] = np.minimum(mag[:, s:e + 1], k * baseline)
        clean[:low_bins, s:e + 1] = mag[:low_bins, s:e + 1]

    out = librosa.istft(clean * np.exp(1j * phase), hop_length=_HOP, length=x.size, center=True)
    return out.astype(np.float32), len(runs_d)


def declick_transients(y: np.ndarray, sr: int, strength: float = 1.0) -> tuple[np.ndarray, dict]:
    """Remove short transient clicks/clanks from a clip.

    ``y`` is (channels, samples) or 1-D float audio. Returns ``(cleaned, meta)``
    where ``meta`` reports how many transients were found and the level change.
    Audio is never lengthened or shortened and nothing is added.
    """
    arr = np.asarray(y, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] == 0:
        return y, {"declick_events": 0, "declick_strength": float(strength)}

    s = float(strength)
    if s >= 1.4:
        hi_db, lo_db = _THRESHOLDS["strong"]
    elif s <= 0.8:
        hi_db, lo_db = _THRESHOLDS["gentle"]
    else:
        hi_db, lo_db = _THRESHOLDS["standard"]

    out = np.empty_like(arr)
    events = 0
    for ch in range(arr.shape[0]):
        out[ch], n = _declick_channel(arr[ch], int(sr), hi_db, lo_db)
        events += n

    if events == 0:
        return y, {"declick_events": 0, "declick_strength": round(s, 1)}

    def _rms_db(sig: np.ndarray) -> float:
        return float(20.0 * np.log10(np.sqrt(np.mean(np.square(sig, dtype=np.float64))) + 1e-12))

    meta = {
        "declick_events": events,
        "declick_strength": round(s, 1),
        "declick_level_change_db": round(_rms_db(out) - _rms_db(arr), 2),
    }
    if squeeze:
        out = out[0]
    return out, meta
