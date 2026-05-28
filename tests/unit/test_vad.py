import wave
from pathlib import Path

import numpy as np
import pytest

from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.vad.silero import SileroVAD

# Expected pause boundaries for tests/fixtures/audio/1684.wav
# These values were verified manually by analyzing the audio track
# and confirming Silero VAD correctly detects silence boundaries
EXPECTED_PAUSE_BOUNDARIES = [57408, 128576, 144448]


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


def test_silero_vad_loads_model() -> None:
    settings = get_settings()
    if not settings.vad_model_path.exists():
        pytest.skip(f"Silero VAD model missing at {settings.vad_model_path}")

    vad = SileroVAD(model_path=settings.vad_model_path, sample_rate=settings.sample_rate)

    assert vad.sample_rate == settings.sample_rate


def test_pause_detection_on_silence() -> None:
    settings = get_settings()
    if not settings.vad_model_path.exists():
        pytest.skip(f"Silero VAD model missing at {settings.vad_model_path}")

    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "audio" / "1684.wav"
    audio, sample_rate = _load_mono_wav(fixture_path)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    vad = SileroVAD(model_path=settings.vad_model_path, sample_rate=sample_rate)
    boundaries = vad.process(audio)
    vad.reset()

    assert all(isinstance(boundary, int) for boundary in boundaries)
    assert boundaries == sorted(boundaries)

    assert boundaries == EXPECTED_PAUSE_BOUNDARIES
    assert boundaries[-1] <= len(audio)
