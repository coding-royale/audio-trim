"""Click / clank ("declick") repair and the prompts that request it.

A steady tone with short broadband bursts on top stands in for a piano note
with mechanical clanking: the repair must cut the bursts while leaving the
tone's band alone, and it must never change the length or add effects.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from server.ml.audio_operations import execute_plan
from server.ml.declick import declick_transients
from server.ml.prompt_engine import Intent, regex_plan_from_prompt

SR = 44_100


@pytest.fixture(scope="module")
def tone_with_clanks(tmp_path_factory):
    """4 s of a 220 Hz + 330 Hz tone with 12 broadband clank bursts."""
    rng = np.random.default_rng(5)
    n = int(4.0 * SR)
    t = np.arange(n) / SR
    tone = 0.35 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 330 * t)
    y = tone.astype(np.float32)
    bursts = []
    for k in range(12):
        start = int((0.3 + 0.3 * k) * SR)
        length = int(0.012 * SR)
        env = np.exp(-np.linspace(0, 5, length))
        burst = rng.standard_normal(length) * env * 0.5
        y[start:start + length] += burst.astype(np.float32)
        bursts.append((start, start + length))
    path = tmp_path_factory.mktemp("declick") / "tone_clanks.wav"
    sf.write(str(path), y, SR)
    return str(path), bursts


def _hf_rms(x: np.ndarray, sr: int) -> float:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, 5000 / (sr / 2), btype="high", output="sos")
    hp = sosfiltfilt(sos, x.astype(np.float64))
    return float(np.sqrt(np.mean(hp ** 2)))


def _mid_rms(x: np.ndarray, sr: int) -> float:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, [180 / (sr / 2), 400 / (sr / 2)], btype="band", output="sos")
    bp = sosfiltfilt(sos, x.astype(np.float64))
    return float(np.sqrt(np.mean(bp ** 2)))


@pytest.mark.parametrize(
    "prompt",
    [
        "remove the clickity clanking sound",
        "remove clicks and clanks",
        "remove the clicking sound",
        "declick",
    ],
)
def test_click_prompts_route_to_declick_only(prompt):
    plan = regex_plan_from_prompt(prompt)
    assert plan.intent == Intent.POLISH
    assert plan.params.get("declick") is True
    # Repair only: nothing added, no level change unless asked.
    assert plan.params.get("reverb_mix") == 0.0
    assert plan.params.get("normalize") is False


def test_declick_cuts_bursts_keeps_tone(tone_with_clanks):
    path, bursts = tone_with_clanks
    y, sr = sf.read(path, dtype="float32")
    out, meta = declick_transients(y, sr, strength=1.0)

    assert out.shape == y.shape
    assert meta["declick_events"] >= 8  # detects the planted bursts
    # High band (where the clank lives) drops; the tone band stays ~intact.
    assert _hf_rms(out, sr) < _hf_rms(y, sr) * 0.75
    assert abs(20 * np.log10(_mid_rms(out, sr) / _mid_rms(y, sr))) < 0.5
    # Nothing added: no sample is louder than the source envelope + tolerance.
    assert float(np.max(np.abs(out))) <= float(np.max(np.abs(y))) + 1e-3


def test_declick_handles_silence_and_short_clips():
    quiet = np.zeros(SR, dtype=np.float32)
    out, meta = declick_transients(quiet, SR)
    assert meta["declick_events"] == 0
    assert np.array_equal(out, quiet)

    short = np.ones(100, dtype=np.float32) * 0.1
    out2, _ = declick_transients(short, SR)
    assert out2.shape == short.shape


def test_declick_runs_through_process_api(tone_with_clanks):
    path, _ = tone_with_clanks
    plan = regex_plan_from_prompt("remove the clickity clanking sound")
    result = execute_plan(path, plan)
    assert result.get("output_path")
    assert result["metadata"].get("declick_events", 0) >= 8
    steps = result["metadata"].get("polish_steps", [])
    assert any("clank" in s for s in steps)
    assert not any("reverb" in s or "normalized" in s for s in steps)

    out, sr = sf.read(result["output_path"], dtype="float32")
    y, _ = sf.read(path, dtype="float32")
    assert out.shape == y.shape
    assert _hf_rms(out, sr) < _hf_rms(y, sr) * 0.75
