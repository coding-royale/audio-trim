"""Trained "Fix my recording" models.

Three small CPU networks trained from scratch on VoiceBank-DEMAND:

    DiagnoserNet   predicts signal-to-noise ratio and the clipped fraction
    DenoiserNet    spectral mask that removes stationary noise
    DeclipperNet   time-domain residual that restores flat-topped peaks

The browser already ships a deterministic DSP repair chain. These models are
the trained alternative, exposed through ``/api/ml/diagnose`` and
``/api/ml/repair``; the UI uses them only when a backend is configured and the
user opts in.
"""

from __future__ import annotations

from .engine import (
    MAX_SECONDS,
    MIN_SECONDS,
    MODEL_DIR,
    SR,
    RepairEngine,
    RepairUnavailable,
    clip_percent,
    get_engine,
    load_mono_16k,
    measure,
)

__all__ = [
    "MAX_SECONDS",
    "MIN_SECONDS",
    "MODEL_DIR",
    "SR",
    "RepairEngine",
    "RepairUnavailable",
    "clip_percent",
    "get_engine",
    "load_mono_16k",
    "measure",
]
