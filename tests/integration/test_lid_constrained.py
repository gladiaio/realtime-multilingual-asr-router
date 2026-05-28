from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.lid import VoxLinguaLID

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "audio"
AUDIO_FIXTURE = FIXTURES_DIR / "1684.wav"


def _load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        frame_count = wav_file.getnframes()
        frames = wav_file.readframes(frame_count)

    if channels != 1:
        raise ValueError("Expected mono WAV fixture")
    if sample_width == 2:
        dtype = np.int16
        scale = 32768.0
    elif sample_width == 4:
        dtype = np.int32
        scale = 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    audio = np.frombuffer(frames, dtype=dtype).astype(np.float32) / scale
    return audio, sample_rate


def _model_available(model_dir: Path) -> bool:
    return model_dir.exists() and any(model_dir.iterdir())


def test_constrained_confidence_renormalizes_over_subset() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    unconstrained = lid.classify(audio, sample_rate=sample_rate)

    allowed = [unconstrained.language, "en", "fr"]
    allowed_unique: list[str] = []
    for lang in allowed:
        if lang not in allowed_unique:
            allowed_unique.append(lang)

    constrained = lid.classify_constrained(audio, sample_rate=sample_rate, allowed_languages=allowed_unique)

    assert constrained.language == unconstrained.language
    assert constrained.confidence + 1e-6 >= unconstrained.confidence
