"""Inference for the three trained repair models.

The models are small and CPU-only, so this module loads them once per process
and reuses them. Every call here is deterministic: the same input gives the
same output, and nothing is written to disk (callers handle storage).

Weights live in ``server/ml/models/repair/``. If they are missing the engine
raises ``RepairUnavailable`` instead of silently falling back, so the API can
report exactly what is wrong.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

SR = 16_000
N_FFT = 512
HOP = 128
# The declipper was trained on 0.5 s blocks and is overlap-added over longer
# audio, same as the term-project demo.
DECLIP_BLOCK = 8_000
MIN_SECONDS = 0.25
# Anything longer is analysed as its first MAX_SECONDS; the API reports it.
MAX_SECONDS = 180.0
CLIP_LEVEL = 0.9999

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "repair"

# Model family -> checkpoint file
CHECKPOINTS = {
    "diagnoser": "diagnoser.pt",
    "denoiser": "denoiser.pt",
    "declipper": "declipper_td.pt",
}


class RepairUnavailable(RuntimeError):
    """A checkpoint is missing or cannot be loaded."""


def _db(linear: float) -> float:
    return 20.0 * np.log10(float(linear) + 1e-12)


def load_mono_16k(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read any audio file as mono float32 at 16 kHz.

    Returns ``(samples, info)`` where info records the source rate, the source
    channel count and whether the clip was truncated for analysis.
    """
    import librosa
    import soundfile as sf

    src, src_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if src.size == 0:
        raise ValueError("that file contains no audio samples")

    channels = int(src.shape[1])
    mono = src.mean(axis=1) if channels > 1 else src[:, 0]
    mono = np.ascontiguousarray(mono, dtype=np.float32)

    resampled = int(src_sr) != SR
    if resampled:
        mono = librosa.resample(mono, orig_sr=int(src_sr), target_sr=SR)
        mono = np.ascontiguousarray(mono, dtype=np.float32)

    truncated = False
    limit = int(MAX_SECONDS * SR)
    if mono.size > limit:
        mono = mono[:limit]
        truncated = True

    info = {
        "source_sample_rate": int(src_sr),
        "channels": channels,
        "resampled": resampled,
        "truncated": truncated,
        "seconds": round(float(mono.size) / SR, 3),
    }
    return mono, info


def clip_percent(x: np.ndarray, threshold: float = CLIP_LEVEL, min_run: int = 3) -> float:
    """Percentage of samples sitting in flat-topped runs at full scale.

    Vectorised: find the contiguous runs above the threshold, keep the ones long
    enough to be a plateau, and require the run to be flat (all samples equal
    within float noise) rather than merely loud.
    """
    if x.size == 0:
        return 0.0
    mask = np.abs(x) >= threshold
    if not mask.any():
        return 0.0
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    starts, ends = edges[::2], edges[1::2]
    clipped = 0
    for start, end in zip(starts, ends):
        if end - start < min_run:
            continue
        run = np.abs(x[start:end])
        if np.allclose(run, run[0], rtol=0.0, atol=1e-6):
            clipped += int(end - start)
    return 100.0 * clipped / x.size


def measure(x: np.ndarray) -> dict:
    """Level/clipping numbers that need no model, for before/after display."""
    duration = float(x.size) / SR
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
    peak = float(np.max(np.abs(x))) + 1e-12 if x.size else 0.0
    return {
        "duration_seconds": round(duration, 3),
        "peak_db": round(float(_db(peak)), 2),
        "rms_db": round(float(_db(rms)), 2),
        "clipped_percent": round(float(clip_percent(x)), 4),
    }


class RepairEngine:
    """Lazy holder for the three checkpoints."""

    def __init__(self, model_dir: str | Path = MODEL_DIR):
        self._dir = Path(model_dir)
        self._lock = threading.Lock()
        self._models: dict[str, object] = {}

    # -- loading ---------------------------------------------------------
    def checkpoint_path(self, family: str) -> Path:
        return self._dir / CHECKPOINTS[family]

    def available(self) -> dict[str, bool]:
        return {name: self.checkpoint_path(name).is_file() for name in CHECKPOINTS}

    def _load(self, family: str):
        with self._lock:
            if family in self._models:
                return self._models[family]

            path = self.checkpoint_path(family)
            if not path.is_file():
                raise RepairUnavailable(
                    f"missing checkpoint {path.name} under {self._dir}; "
                    "restore server/ml/models/repair/ to enable the trained repair"
                )
            try:
                import torch

                from .models import DeclipperNet, DenoiserNet, DiagnoserNet

                state = torch.load(path, map_location="cpu", weights_only=False)
                sd = state.get("model", state) if isinstance(state, dict) else state
                net = {
                    "diagnoser": DiagnoserNet,
                    "denoiser": DenoiserNet,
                    "declipper": DeclipperNet,
                }[family]()
                net.load_state_dict(sd)
                net.eval()
            except RepairUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001 - report the real reason
                raise RepairUnavailable(
                    f"could not load {path.name}: {type(exc).__name__}: {exc}"
                ) from exc

            self._models[family] = net
            return net

    # -- inference -------------------------------------------------------
    def diagnose(self, wav: np.ndarray) -> tuple[float, float]:
        """Return ``(snr_db, clipped_fraction)`` for mono 16 kHz audio."""
        import torch

        from .features import log_mel_batch

        net = self._load("diagnoser")
        clip = np.ascontiguousarray(wav, dtype=np.float32)
        min_len = int(MIN_SECONDS * SR)
        if clip.size < min_len:
            clip = np.pad(clip, (0, min_len - clip.size))
        with torch.no_grad():
            feats = log_mel_batch(clip[None, :])
            snr, frac = net(feats)
        return float(snr[0]), float(frac[0])

    def denoise(self, wav: np.ndarray) -> np.ndarray:
        """Spectral-mask denoise; same framing as training."""
        import torch

        net = self._load("denoiser")
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        window = torch.hann_window(N_FFT)
        spec = torch.stft(x, N_FFT, HOP, N_FFT, window, return_complex=True)
        with torch.no_grad():
            mask = net(spec.abs().unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        est = mask * spec.abs() * torch.exp(1j * torch.angle(spec))
        out = torch.istft(est, N_FFT, HOP, N_FFT, window, length=x.shape[0])
        return out.numpy().astype(np.float32)

    def declip(self, wav: np.ndarray, block: int = DECLIP_BLOCK) -> np.ndarray:
        """Overlap-add the time-domain declipper over the whole clip."""
        import torch

        net = self._load("declipper")
        hop = block // 2
        window = np.hanning(block).astype(np.float32)

        padded = np.pad(wav, (0, block))
        total = wav.size
        acc = np.zeros(total + block, dtype=np.float64)
        wsum = np.zeros(total + block, dtype=np.float64)

        with torch.no_grad():
            for start in range(0, total, hop):
                seg = padded[start:start + block]
                if seg.size < block:
                    seg = np.pad(seg, (0, block - seg.size))
                peak = float(np.max(np.abs(seg))) + 1e-9
                if peak < 1e-4:
                    continue
                x = torch.from_numpy(seg / peak).view(1, 1, -1)
                y = net(x).view(-1).numpy() * peak
                acc[start:start + block] += y * window
                wsum[start:start + block] += window

        return (acc[:total] / np.maximum(wsum[:total], 1e-6)).astype(np.float32)

    def repair(self, wav: np.ndarray, declip: bool = False) -> tuple[np.ndarray, list[str]]:
        """Denoise, optionally declip, then match the input peak.

        Level matching keeps the result at the loudness the file arrived with.
        The ceiling is the input peak, clamped to 0.2..0.95, exactly as the
        term-project demo did, so the output is never louder than the source.
        """
        applied = ["denoise"]
        y = self.denoise(wav)
        if declip:
            y = self.declip(y)
            applied.append("declip")

        source_peak = float(np.max(np.abs(wav)) + 1e-9) if wav.size else 0.0
        target = min(0.95, max(0.2, source_peak))
        out_peak = float(np.max(np.abs(y)) + 1e-9)
        if out_peak > 0:
            y = y * (target / out_peak)
        y = np.clip(y, -1.0, 1.0).astype(np.float32)
        applied.append("peak match")
        return y, applied

    # -- one-call convenience -------------------------------------------
    def inspect(self, wav: np.ndarray) -> dict:
        snr, frac = self.diagnose(wav)
        return {
            "model": {
                "snr_db": round(snr, 2),
                "clipped_fraction": round(frac, 5),
            },
            "measured": measure(wav),
        }


_ENGINE: RepairEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> RepairEngine:
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = RepairEngine()
    return _ENGINE
