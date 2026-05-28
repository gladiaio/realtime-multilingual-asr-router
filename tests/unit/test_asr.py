import wave
from pathlib import Path

import numpy as np
import pytest

from realtime_multilingual_asr_router.asr import ASRResult, KrokoASR
from realtime_multilingual_asr_router.config import get_settings

pytestmark = pytest.mark.slow

# Test fixture path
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


def test_kroko_asr_loads_model() -> None:
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=settings.sample_rate)

    assert asr.sample_rate == settings.sample_rate

    audio = np.zeros(settings.sample_rate, dtype=np.float32)
    result = asr.transcribe(audio)

    assert isinstance(result.text, str)
    assert isinstance(result.words, list)


def test_kroko_asr_produces_monotonic_word_timestamps() -> None:
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=sample_rate)
    result = asr.transcribe(audio)

    assert isinstance(result.text, str)
    assert isinstance(result.words, list)

    if result.text.strip() == "":
        assert result.words == []
        return

    # Validate timestamp types
    assert all(isinstance(word.start_sample, int) and isinstance(word.end_sample, int) for word in result.words)
    # Validate timestamp bounds
    assert all(0 <= word.start_sample <= word.end_sample for word in result.words)

    # Validate monotonicity
    starts = [word.start_sample for word in result.words]
    assert starts == sorted(starts)

    # Validate timestamps are within audio duration (with small tolerance)
    tolerance = int(0.25 * sample_rate)
    assert all(word.end_sample <= len(audio) + tolerance for word in result.words)


def test_kroko_asr_streaming_session() -> None:
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=sample_rate)

    asr.start_stream()
    chunk_size = int(sample_rate * 0.5)
    for start in range(0, len(audio), chunk_size):
        asr.accept_audio(audio[start : start + chunk_size])
        asr.decode_available()

    result = asr.finish_stream()
    assert isinstance(result.text, str)
    assert isinstance(result.words, list)
    assert asr.last_latency_ms is not None
    assert asr.last_latency_ms >= 0

    # Validate we got a substantial transcript (manually verified to have content)
    word_count = len(result.text.split())
    assert word_count > 10, f"Expected >10 words, got {word_count}"

    assert all(isinstance(word.start_sample, int) and isinstance(word.end_sample, int) for word in result.words)
    assert all(0 <= word.start_sample <= word.end_sample for word in result.words)


def test_kroko_asr_streaming_partials() -> None:
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=sample_rate)
    asr.start_stream()

    chunk_size = int(sample_rate * 0.25)
    saw_partial = False
    for start in range(0, len(audio), chunk_size):
        asr.accept_audio(audio[start : start + chunk_size])
        asr.decode_available()
        partial = asr.get_result()
        if partial.text.strip():
            saw_partial = True
            break

    assert saw_partial


def test_kroko_asr_create_stream_is_session_scoped() -> None:
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=settings.sample_rate)
    stream_one = asr.create_stream()
    stream_two = asr.create_stream()

    assert stream_one is not stream_two

    audio = np.zeros(int(settings.sample_rate * 0.1), dtype=np.float32)
    stream_one.accept_samples(audio)
    stream_one.decode_available()

    result_one = stream_one.get_result()
    result_two = stream_two.get_result()

    assert isinstance(result_one.text, str)
    assert isinstance(result_one.tokens, list)
    assert isinstance(result_one.timestamps, list)
    if result_one.tokens and result_one.timestamps:
        assert len(result_one.tokens) == len(result_one.timestamps)

    assert isinstance(result_two.text, str)
    assert isinstance(result_two.tokens, list)
    assert isinstance(result_two.timestamps, list)
    if result_two.tokens and result_two.timestamps:
        assert len(result_two.tokens) == len(result_two.timestamps)


def test_kroko_asr_word_timestamps_are_meaningful() -> None:
    """Validate that word timestamps are non-zero and properly distributed."""
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=sample_rate)
    result = asr.transcribe(audio)

    if not result.words:
        pytest.skip("No words in transcription result")

    # Critical validation: timestamps should not all be zero
    non_zero_starts = sum(1 for word in result.words if word.start_sample > 0)
    assert non_zero_starts > 0, "All word start timestamps are zero"

    # Validate timestamps span a reasonable portion of the audio
    if len(result.words) > 1:
        first_start = result.words[0].start_sample
        last_end = result.words[-1].end_sample
        span_duration = (last_end - first_start) / sample_rate
        audio_duration = len(audio) / sample_rate

        # Timestamps should span at least 10% of audio duration
        assert span_duration >= audio_duration * 0.1, (
            f"Timestamp span {span_duration:.2f}s is too small for {audio_duration:.2f}s audio"
        )


def test_kroko_asr_streaming_empty_audio() -> None:
    """Validate streaming API handles empty audio chunks gracefully."""
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=settings.sample_rate)

    # Start stream and feed empty chunks
    asr.start_stream()
    asr.accept_audio(np.array([], dtype=np.float32))
    asr.accept_audio(np.array([], dtype=np.float32))

    result = asr.finish_stream()

    # Should return empty result, not crash
    assert isinstance(result, ASRResult)
    assert result.text == ""
    assert result.words == []
