import wave
from pathlib import Path

import numpy as np
import pytest

from realtime_multilingual_asr_router.asr import ASRStreamResult, KrokoASR
from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.coordinator.coordinator import Coordinator
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import SessionState
from realtime_multilingual_asr_router.vad.silero import SileroVAD

pytestmark = [pytest.mark.integration, pytest.mark.slow]

EXPECTED_PAUSE_BOUNDARIES = [57408, 128576, 144448]


class _FakeASRStream:
    def accept_samples(self, audio: np.ndarray) -> None:
        return None

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

    def finish_stream(self) -> ASRStreamResult:
        return self.get_result()


class _NoopVADStream:
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        return []

    def reset(self) -> None:
        return None


class _DeterministicASRStream:
    def __init__(self, segment_id: int) -> None:
        self._segment_id = segment_id
        self._seen_audio = False

    def accept_samples(self, audio: np.ndarray) -> None:
        if audio.size:
            self._seen_audio = True

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        if not self._seen_audio:
            return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)
        text = f"segment-{self._segment_id}"
        return ASRStreamResult(
            text=text,
            tokens=[text],
            timestamps=[0.1],
            is_final=False,
        )

    def finish_stream(self) -> ASRStreamResult:
        result = self.get_result()
        return ASRStreamResult(
            text=result.text,
            tokens=result.tokens,
            timestamps=result.timestamps,
            is_final=True,
        )


class _DeterministicASRModel:
    def __init__(self) -> None:
        self._segment_id = 0

    def create_stream(self) -> _DeterministicASRStream:
        self._segment_id += 1
        return _DeterministicASRStream(self._segment_id)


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


def test_streaming_vad_boundaries_through_coordinator() -> None:
    settings = get_settings()
    if not settings.vad_model_path.exists():
        pytest.skip(f"Silero VAD model missing at {settings.vad_model_path}")

    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "audio" / "1684.wav"
    if not fixture_path.exists():
        pytest.skip(f"Test fixture missing at {fixture_path}")

    audio, sample_rate = _load_mono_wav(fixture_path)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    vad = SileroVAD(model_path=settings.vad_model_path, sample_rate=sample_rate)
    sample_clock = SampleClock(sample_rate=sample_rate)
    audio_buffer = AudioBuffer(session_id="integration-session")
    session_state = SessionState(
        session_id="integration-session",
        languages=["en"],
        vad_silence_duration=settings.vad_silence_duration,
        language_switch_confidence_threshold=settings.language_switch_confidence_threshold,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )
    vad_stream = vad.create_stream(vad_silence_duration=session_state.vad_silence_duration)
    asr_stream = _FakeASRStream()
    coordinator = Coordinator(
        session_state,
        vad_stream=vad_stream,
        asr_stream=asr_stream,
        sample_rate=sample_rate,
    )

    boundaries: list[int] = []
    chunk_sizes = [777, 513, 1025, 256, 999]
    cursor = 0
    chunk_index = 0
    while cursor < len(audio):
        size = chunk_sizes[chunk_index % len(chunk_sizes)]
        chunk = audio[cursor : cursor + size]
        cursor += size
        chunk_index += 1
        boundaries.extend(coordinator.process_audio_bytes(chunk.tobytes()).boundaries)

    assert boundaries == EXPECTED_PAUSE_BOUNDARIES
    assert boundaries == sorted(boundaries)
    assert boundaries[-1] <= len(audio)


def test_streaming_asr_partials_through_coordinator() -> None:
    settings = get_settings()
    model_dir = settings.asr_models_root / "64" / "en"
    if not model_dir.exists():
        pytest.skip(f"Kroko ASR model missing at {model_dir}")

    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "audio" / "1684.wav"
    if not fixture_path.exists():
        pytest.skip(f"Test fixture missing at {fixture_path}")

    audio, sample_rate = _load_mono_wav(fixture_path)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    asr = KrokoASR(model_dir=model_dir, sample_rate=sample_rate)
    asr_stream = asr.create_stream()
    sample_clock = SampleClock(sample_rate=sample_rate)
    audio_buffer = AudioBuffer(session_id="asr-integration-session")
    session_state = SessionState(
        session_id="asr-integration-session",
        languages=["en"],
        vad_silence_duration=settings.vad_silence_duration,
        language_switch_confidence_threshold=settings.language_switch_confidence_threshold,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )
    coordinator = Coordinator(
        session_state,
        vad_stream=_NoopVADStream(),
        asr_stream=asr_stream,
        sample_rate=sample_rate,
    )

    partials: list[ASRStreamResult] = []
    chunk_sizes = [777, 513, 1025, 256, 999]
    cursor = 0
    chunk_index = 0
    while cursor < len(audio):
        size = chunk_sizes[chunk_index % len(chunk_sizes)]
        chunk = audio[cursor : cursor + size]
        cursor += size
        chunk_index += 1
        result = coordinator.process_audio_bytes(chunk.tobytes())
        if result.asr_result.text.strip():
            partials.append(result.asr_result)

    assert partials, "Expected at least one partial transcription"

    tolerance = 0.25
    duration = len(audio) / sample_rate
    for partial in partials:
        end_times = partial.timestamps
        if end_times:
            assert end_times == sorted(end_times)
        for index, end in enumerate(end_times):
            start = end_times[index - 1] if index > 0 else 0.0
            start = max(0.0, start)
            end = max(end, start)
            assert 0.0 <= start <= end
            assert end <= duration + tolerance


def test_streaming_boundaries_trigger_segment_finals() -> None:
    settings = get_settings()
    if not settings.vad_model_path.exists():
        pytest.skip(f"Silero VAD model missing at {settings.vad_model_path}")

    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "audio" / "1684.wav"
    if not fixture_path.exists():
        pytest.skip(f"Test fixture missing at {fixture_path}")

    audio, sample_rate = _load_mono_wav(fixture_path)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    vad = SileroVAD(model_path=settings.vad_model_path, sample_rate=sample_rate)
    sample_clock = SampleClock(sample_rate=sample_rate)
    audio_buffer = AudioBuffer(session_id="segment-integration-session")
    session_state = SessionState(
        session_id="segment-integration-session",
        languages=["en"],
        vad_silence_duration=settings.vad_silence_duration,
        language_switch_confidence_threshold=settings.language_switch_confidence_threshold,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )
    vad_stream = vad.create_stream(vad_silence_duration=session_state.vad_silence_duration)
    asr_model = _DeterministicASRModel()
    asr_stream = asr_model.create_stream()
    coordinator = Coordinator(
        session_state,
        vad_stream=vad_stream,
        asr_stream=asr_stream,
        sample_rate=sample_rate,
    )

    finals: list[ASRStreamResult] = []
    final_boundaries: list[int] = []
    chunk_sizes = [777, 513, 1025, 256, 999]
    cursor = 0
    chunk_index = 0
    while cursor < len(audio):
        size = chunk_sizes[chunk_index % len(chunk_sizes)]
        chunk = audio[cursor : cursor + size]
        cursor += size
        chunk_index += 1
        result = coordinator.process_audio_bytes(chunk.tobytes())
        if result.boundaries:
            boundary_sample = result.boundaries[-1]
            final_boundaries.append(boundary_sample)
            finals.append(asr_stream.finish_stream())
            session_state.reset_segment(boundary_sample)
            asr_stream = asr_model.create_stream()
            coordinator.replace_asr_stream(asr_stream)

    assert final_boundaries == EXPECTED_PAUSE_BOUNDARIES
    assert len(finals) == len(EXPECTED_PAUSE_BOUNDARIES)
    assert [final.text for final in finals] == [
        f"segment-{index + 1}" for index in range(len(EXPECTED_PAUSE_BOUNDARIES))
    ]
