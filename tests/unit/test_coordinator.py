import numpy as np

from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.coordinator import Coordinator
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import SessionState


class _FakeVADStream:
    def __init__(self) -> None:
        self.calls: list[tuple[int, np.ndarray]] = []

    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        self.calls.append((start_sample, audio))
        return [10, 20]

    def reset(self) -> None:
        return None


class _FakeASRStream:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def accept_samples(self, audio: np.ndarray) -> None:
        self.calls.append(audio)

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

    def finish_stream(self) -> ASRStreamResult:
        return self.get_result()


def test_coordinator_updates_clock_buffer_and_calls_vad() -> None:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(session_id="session-123")
    session_state = SessionState(
        session_id="session-123",
        languages=["en"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )
    vad_stream = _FakeVADStream()
    asr_stream = _FakeASRStream()
    coordinator = Coordinator(
        session_state,
        vad_stream=vad_stream,
        asr_stream=asr_stream,
        sample_rate=16000,
    )

    samples = np.array([0.1, 0.2, -0.3], dtype=np.float32)
    audio_bytes = samples.tobytes()

    result = coordinator.process_audio_bytes(audio_bytes)

    assert result.boundaries == [10, 20]
    assert sample_clock.sample_count == samples.size
    assert audio_buffer.get_chunk_count() == 1
    assert len(vad_stream.calls) == 1
    assert len(asr_stream.calls) == 1
    start_sample, received = vad_stream.calls[0]
    assert start_sample == 0
    np.testing.assert_allclose(received, samples)
