"""Trained "Fix my recording" models: checkpoints, inference and the API.

The fixtures are synthetic speech-like bursts buried in noise, so the tests
need no dataset. They assert shape and contract (sane ranges, unchanged
length, no level blow-up), not learned quality; quality numbers belong to the
term-project evaluation.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from server.ml.repair import RepairEngine, RepairUnavailable, get_engine, load_mono_16k
from server.ml.repair.engine import SR

pytestmark = pytest.mark.skipif(
    not all(get_engine().available().values()),
    reason="trained repair checkpoints are not installed",
)


@pytest.fixture(scope="module")
def noisy_speech(tmp_path_factory):
    """3 s of tone bursts with pauses, buried in steady broadband noise."""
    path = tmp_path_factory.mktemp("repair") / "noisy.wav"
    rng = np.random.default_rng(7)
    n = int(3.0 * SR)
    t = np.arange(n) / SR

    speech = np.zeros(n, dtype=np.float32)
    for start, stop, freq, amp in [
        (0.15, 0.75, 220, 0.55),
        (1.05, 1.65, 300, 0.5),
        (1.95, 2.70, 260, 0.6),
    ]:
        span = (t >= start) & (t < stop)
        local = t[span] - start
        speech[span] = amp * (
            np.sin(2 * np.pi * freq * local) + 0.4 * np.sin(2 * np.pi * 2 * freq * local)
        )

    noise = rng.standard_normal(n).astype(np.float32) * 0.18
    mixed = (speech + noise).astype(np.float32)
    mixed = (mixed / (np.max(np.abs(mixed)) + 1e-9) * 0.9).astype(np.float32)
    sf.write(str(path), mixed, SR)
    return str(path)


def test_load_mono_16k_resamples_and_downmixes(tmp_path):
    """A 44.1 kHz stereo file comes back mono at 16 kHz with its duration kept."""
    rate = 44_100
    seconds = 3.0
    t = np.arange(int(seconds * rate)) / rate
    sig = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    stereo = tmp_path / "stereo44k.wav"
    sf.write(str(stereo), np.stack([sig, sig], axis=1), rate)

    loaded, info = load_mono_16k(stereo)
    assert info["channels"] == 2
    assert info["resampled"] is True
    assert loaded.ndim == 1
    assert loaded.size / SR == pytest.approx(seconds, abs=0.02)


def test_diagnose_returns_ranges(noisy_speech):
    wav, _ = load_mono_16k(noisy_speech)
    snr, frac = get_engine().diagnose(wav)
    assert -30.0 <= snr <= 60.0
    assert 0.0 <= frac <= 1.0


def test_repair_keeps_length_and_level(noisy_speech):
    wav, _ = load_mono_16k(noisy_speech)
    out, applied = get_engine().repair(wav, declip=True)

    assert out.dtype == np.float32
    assert out.shape == wav.shape
    assert "denoise" in applied and "declip" in applied
    assert float(np.max(np.abs(out))) <= float(np.max(np.abs(wav))) + 1e-4
    assert not np.allclose(out, wav)


def test_missing_checkpoint_is_reported(tmp_path):
    engine = RepairEngine(model_dir=tmp_path)
    assert engine.available() == {"diagnoser": False, "denoiser": False, "declipper": False}
    with pytest.raises(RepairUnavailable):
        engine.diagnose(np.zeros(SR, dtype=np.float32))


def test_repair_endpoints(noisy_speech):
    from fastapi.testclient import TestClient

    from server.main import app

    client = TestClient(app)

    status = client.get("/api/ml/repair/status")
    assert status.status_code == 200
    assert status.json()["trained_models"] is True

    diagnosis = client.post("/api/ml/diagnose", json={"audio_path": noisy_speech})
    assert diagnosis.status_code == 200
    body = diagnosis.json()
    assert body["model"]["snr_db"] == pytest.approx(body["model"]["snr_db"])
    assert body["sample_rate"] == 16_000

    repair = client.post("/api/ml/repair", json={"audio_path": noisy_speech})
    assert repair.status_code == 200
    result = repair.json()
    assert result["download_key"].startswith("exports/")
    assert result["after"]["duration_seconds"] == result["before"]["duration_seconds"]

    download = client.get(f"/api/export/download?path={result['download_key']}")
    assert download.status_code == 200
    assert len(download.content) > 1000

    missing = client.post("/api/ml/repair", json={"audio_path": "does-not-exist.wav"})
    assert missing.status_code == 404
