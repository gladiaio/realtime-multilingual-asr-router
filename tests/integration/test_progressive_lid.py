from __future__ import annotations

import asyncio
import uuid

import numpy as np
import pytest

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import SessionState
from realtime_multilingual_asr_router.lid.scheduler import ProgressiveLIDScheduler
from realtime_multilingual_asr_router.lid.voxlingua import LIDResult

pytestmark = pytest.mark.integration


class _FakeLID:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []

    def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
        self.calls.append((audio.copy(), sample_rate))
        return LIDResult(language=allowed_languages[0], confidence=0.9, top_k=None)


def _make_session() -> SessionState:
    session_id = f"lid-integration-{uuid.uuid4().hex[:8]}"
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(session_id=session_id)
    return SessionState(
        session_id=session_id,
        languages=["en"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )


@pytest.mark.asyncio
async def test_schedule_windows_registers_tasks() -> None:
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1, 2], sample_rate=16000)
    session_state = _make_session()

    scheduler.schedule_windows(session_state, boundary_sample=0)

    assert len(session_state.pending_lid_tasks) == 2

    await session_state.cancel_all_lid_tasks()


@pytest.mark.asyncio
async def test_finalize_segment_cancels_pending_and_runs_full_segment() -> None:
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[5, 10], sample_rate=16000)
    session_state = _make_session()

    scheduler.schedule_windows(session_state, boundary_sample=0)
    assert len(session_state.pending_lid_tasks) == 2

    segment_samples = 32000  # 2s at 16kHz
    audio = np.ones(segment_samples, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(segment_samples)

    await scheduler.finalize_segment(
        session_state,
        segment_start_sample=0,
        segment_end_sample=segment_samples,
    )

    assert len(session_state.pending_lid_tasks) == 0
    assert len(lid.calls) == 1
    called_audio, called_rate = lid.calls[0]
    assert called_rate == 16000
    assert called_audio.shape == (segment_samples,)


@pytest.mark.asyncio
async def test_lid_results_published_to_session_state() -> None:
    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1, 5],
        sample_rate=16000,
        on_result=session_state.record_lid_result,
    )

    audio = np.ones(32000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(32000)

    scheduler.schedule_windows(session_state, boundary_sample=0)
    await asyncio.sleep(0.05)

    window_result = session_state.latest_lid_result(1)
    assert window_result is not None
    assert window_result.window_label == "1s"
    assert window_result.language == "en"

    await scheduler.finalize_segment(
        session_state,
        segment_start_sample=0,
        segment_end_sample=32000,
    )
    segment_result = session_state.latest_lid_result(None)
    assert segment_result is not None
    assert segment_result.window_label == "segment"


@pytest.mark.asyncio
async def test_finalize_segment_skips_full_segment_when_max_window_completed() -> None:
    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1, 2],
        sample_rate=16000,
        on_result=session_state.record_lid_result,
    )

    audio = np.ones(32000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(32000)

    scheduler.schedule_windows(session_state, boundary_sample=0)
    await asyncio.sleep(0.2)

    assert session_state.latest_lid_result(2) is not None

    await scheduler.finalize_segment(
        session_state,
        segment_start_sample=0,
        segment_end_sample=32000,
    )

    assert len(lid.calls) == 2
    assert session_state.latest_lid_result(None) is None


@pytest.mark.asyncio
async def test_buffer_missing_during_inference_exits_cleanly() -> None:
    """LID task failures exit cleanly without crashing the session."""
    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1],
        sample_rate=16000,
        on_result=session_state.record_lid_result,
    )

    # Schedule window but don't add audio to buffer - should log warning and exit cleanly
    scheduler.schedule_windows(session_state, boundary_sample=0)
    # Don't add audio to buffer - this will cause buffer.get_range to raise ValueError
    session_state.sample_clock.advance(16000)  # Advance clock so window can proceed

    await asyncio.sleep(0.1)  # Let task attempt and fail

    # Session should still be functional, no result recorded
    assert session_state.latest_lid_result(1) is None
    # No pending tasks (task exited cleanly)
    assert len(session_state.pending_lid_tasks) == 0


@pytest.mark.asyncio
async def test_inference_error_exits_cleanly() -> None:
    """LID inference errors are logged and the task exits cleanly."""

    class _FailingLID:
        def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
            raise RuntimeError("Simulated inference failure")

    lid = _FailingLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1],
        sample_rate=16000,
        on_result=session_state.record_lid_result,
    )

    audio = np.ones(16000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(16000)

    scheduler.schedule_windows(session_state, boundary_sample=0)
    await asyncio.sleep(0.1)  # Let task attempt and fail

    # No result recorded due to inference error
    assert session_state.latest_lid_result(1) is None
    # Task exited cleanly (no pending tasks)
    assert len(session_state.pending_lid_tasks) == 0


@pytest.mark.asyncio
async def test_callback_sync_exception_exits_cleanly() -> None:
    """Callback exceptions are logged and do not crash the LID task."""

    def _failing_callback(event: object) -> None:
        raise ValueError("Simulated callback failure")

    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1],
        sample_rate=16000,
        on_result=_failing_callback,
    )

    audio = np.ones(16000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(16000)

    scheduler.schedule_windows(session_state, boundary_sample=0)
    await asyncio.sleep(0.1)  # Let task complete

    # LID inference succeeded but callback failed - task should exit cleanly
    assert len(session_state.pending_lid_tasks) == 0


@pytest.mark.asyncio
async def test_callback_async_creates_task() -> None:
    """Test that async callbacks are properly scheduled as tasks."""
    callback_executed = False

    async def _async_callback(event: object) -> None:
        nonlocal callback_executed
        await asyncio.sleep(0.01)
        callback_executed = True

    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1],
        sample_rate=16000,
        on_result=_async_callback,
    )

    audio = np.ones(16000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(16000)

    scheduler.schedule_windows(session_state, boundary_sample=0)
    await asyncio.sleep(0.15)  # Let both LID task and callback task complete

    # Callback should have executed
    assert callback_executed is True
