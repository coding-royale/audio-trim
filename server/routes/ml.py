from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import asyncio
import tempfile
from pathlib import Path

import server.services.storage as storage
from server.ml.repair import (
    RepairUnavailable,
    get_engine,
    load_mono_16k,
    measure,
)
from server.ml.transcription.transcriber import Transcriber
from server.ml.source_separation.separator import SourceSeparator
from server.ml.audio_understanding import (
    classify_instruments,
    detect_structure,
    compute_mood_curve,
    describe_mood,
    predict_genre,
    predict_content,
    analyze_mix,
)
from server.ml.diarization import diarize
from server.ml.inpainting import inpaint

router = APIRouter(prefix="/api/ml", tags=["ml"])

_separator: SourceSeparator | None = None
_transcriber: Transcriber | None = None


def get_separator() -> SourceSeparator:
    global _separator
    if _separator is None:
        _separator = SourceSeparator()
    return _separator


def get_transcriber() -> Transcriber:
    global _transcriber
    if _transcriber is None:
        _transcriber = Transcriber()
    return _transcriber


class TranscribeRequest(BaseModel):
    audio_path: str


class TranscribeResponse(BaseModel):
    text: str
    duration_seconds: float
    model: str


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(req: TranscribeRequest):
    try:
        transcriber = get_transcriber()
        result = transcriber.transcribe(req.audio_path)
        return TranscribeResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")


class SeparateRequest(BaseModel):
    audio_path: str
    stems: list[str] | None = None


class SeparateResponse(BaseModel):
    stems: dict[str, str]
    sources: list[str]


@router.post("/separate", response_model=SeparateResponse)
async def separate_audio(req: SeparateRequest):
    try:
        separator = get_separator()
        all_stems = separator.separate(req.audio_path)
        return SeparateResponse(
            stems=all_stems,
            sources=separator.sources,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Separation failed: {e}")


@router.get("/separate/sources")
async def list_sources():
    separator = get_separator()
    return {"sources": separator.sources}


class AudioPathRequest(BaseModel):
    audio_path: str


@router.post("/understand")
async def understand_audio(req: AudioPathRequest):
    """Instrument classification, song structure, mood description + energy curve."""
    try:
        instruments = classify_instruments(req.audio_path)
        structure = detect_structure(req.audio_path)
        mood = describe_mood(req.audio_path)
        curve = compute_mood_curve(req.audio_path)
        genre = predict_genre(req.audio_path)
        try:
            # content head: noise-condition + quality. Additive only —
            # never breaks understanding if the artifact is missing.
            content = predict_content(req.audio_path)
        except Exception:
            content = None
        try:
            # rhythm read: tempo, beat grid, feel, auto-groove. Loads lazily
            # and never breaks understanding if it fails.
            from server.ml.rhythm import analyze_rhythm
            import librosa as _lib

            _y, _sr = _lib.load(req.audio_path, sr=None, mono=False)
            _dur = _y.shape[-1] / _sr if _y.ndim > 1 else len(_y) / _sr
            rhythm = analyze_rhythm(_y, _sr, full_duration=_dur)
        except Exception:
            rhythm = None
        return {
            "instruments": instruments,
            "structure": structure,
            "mood": mood,
            "energy_curve": curve,
            "genre": genre,
            "content": content,
            "rhythm": rhythm,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Understanding failed: {e}")


@router.post("/diarize")
async def diarize_audio(req: AudioPathRequest):
    try:
        return diarize(req.audio_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diarization failed: {e}")


@router.post("/optimize")
async def optimize_audio(req: AudioPathRequest):
    """Mix Doctor: measurement-based tips to make the song better.

    Each tip carries a one-click ``fix_prompt`` for /api/process or Mix Lab.
    """
    try:
        return analyze_mix(req.audio_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {e}")


@router.get("/catalog")
async def instrument_catalog():
    """All generatable instruments + synth waves + grooves for the Guide/Mix Lab."""
    from server.ml.prompt_engine import INSTRUMENT_CATALOG, WAVE_KEYWORDS

    grooves = ["default", "four_on_floor", "funky", "swing", "half_time", "double_time",
               "tropical", "future", "dubstep", "big_room", "deep_house", "tech_house",
               "techno", "trance", "trap", "dnb", "hardstyle", "phonk", "synthwave",
               "garage", "amapiano", "afro_house", "jungle", "grime"]
    return {
        "instruments": [
            {"id": k, "name": v[0], "family": v[1], "blurb": v[2]}
            for k, v in INSTRUMENT_CATALOG.items()
        ],
        "waves": [{"id": k, "aliases": v} for k, v in WAVE_KEYWORDS.items()],
        "grooves": grooves,
        "mix_stems": ["vocals", "drums", "bass", "other"],
    }


class InpaintRequest(BaseModel):
    audio_path: str
    start: float
    end: float


@router.post("/inpaint")
async def inpaint_audio(req: InpaintRequest):
    try:
        return inpaint(req.audio_path, req.start, req.end)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inpainting failed: {e}")


# ---------------------------------------------------------------------------
# Trained "Fix my recording" models
#
# The browser ships a DSP repair chain that needs no backend. These endpoints
# expose the trained diagnoser / denoiser / declipper as an opt-in alternative:
# the UI calls them only when a backend is configured and the user turns them
# on. Everything is mono at 16 kHz, the models' training rate.
# ---------------------------------------------------------------------------
class RepairRequest(BaseModel):
    audio_path: str
    # None means "decide from the diagnoser's clipped-fraction estimate".
    declip: bool | None = None


def _load_clip(audio_path: str):
    if not Path(audio_path).is_file():
        raise HTTPException(status_code=404, detail=f"Audio not found: {audio_path}")
    try:
        wav, info = load_mono_16k(audio_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Audio not found: {e}")
    except Exception as e:  # noqa: BLE001 - report the real decoder message
        raise HTTPException(
            status_code=422,
            detail=f"Could not read that audio file: {type(e).__name__}: {e}",
        )
    if wav.size < int(0.25 * 16_000):
        raise HTTPException(status_code=422, detail="Audio is shorter than 0.25 s.")
    return wav, info


@router.get("/repair/status")
async def repair_status():
    """Whether the three trained checkpoints are present on this host."""
    engine = get_engine()
    available = engine.available()
    return {
        "trained_models": all(available.values()),
        "checkpoints": available,
        "model_dir": str(engine.checkpoint_path("diagnoser").parent),
    }


@router.post("/diagnose")
async def diagnose_recording(req: AudioPathRequest):
    """Trained diagnosis: SNR (dB) and clipped fraction, plus raw measurements."""
    try:
        wav, info = _load_clip(req.audio_path)
        engine = get_engine()
        result = await asyncio.to_thread(engine.inspect, wav)
        return {**result, "source": info, "sample_rate": 16_000}
    except HTTPException:
        raise
    except RepairUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {e}")


@router.post("/repair")
async def repair_recording(req: RepairRequest):
    """Denoise (and optionally declip) with the trained models."""
    wav, info = _load_clip(req.audio_path)
    engine = get_engine()

    try:
        before = await asyncio.to_thread(engine.inspect, wav)
    except RepairUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))

    declip = req.declip
    if declip is None:
        declip = before["model"]["clipped_fraction"] > 0.001

    try:
        repaired, applied = await asyncio.to_thread(engine.repair, wav, bool(declip))
        after = await asyncio.to_thread(engine.inspect, repaired)
    except RepairUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Repair failed: {e}")

    # Persist the render through the normal storage layer so the client can
    # download it with the same /api/export/download endpoint as every other
    # output.
    import soundfile as sf

    fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    try:
        with open(fd, "wb") as handle:
            sf.write(handle, repaired, 16_000, format="WAV", subtype="PCM_16")
        key = storage.store_local_file(tmp_name, ext=".wav")
    finally:
        Path(tmp_name).unlink(missing_ok=True)

    return {
        "sample_rate": 16_000,
        "seconds": round(float(wav.size) / 16_000, 3),
        "source": info,
        "applied": applied,
        "model": {
            "snr_in": before["model"]["snr_db"],
            "clip_in": before["model"]["clipped_fraction"],
            "snr_out": after["model"]["snr_db"],
            "clip_out": after["model"]["clipped_fraction"],
        },
        "before": measure(wav),
        "after": measure(repaired),
        "output_path": storage.resolve(key),
        "download_key": key,
    }

