from __future__ import annotations

import asyncio

import numpy as np
import pytest

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import SessionState
from realtime_multilingual_asr_router.lid.scheduler import ProgressiveLIDScheduler
from realtime_multilingual_asr_router.lid.voxlingua import LIDResult


class _FakeLID:
    """Fake LID that tracks calls and simulates inference."""

    def __init__(self, *, delay_ms: float = 0) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []
        self.delay_ms = delay_ms

    def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
        if self.delay_ms > 0:
            import time

            time.sleep(self.delay_ms / 1000.0)
        self.calls.append((audio.copy(), sample_rate))
        return LIDResult(language=allowed_languages[0], confidence=0.9, top_k=None)


def _make_session(session_id: str = "test-session") -> SessionState:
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


def test_scheduler_init_with_defaults() -> None:
    """Scheduler should use settings defaults when not provided."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid)

    # Should have default windows from settings
    assert scheduler._windows == [1, 2, 3, 5]
    assert scheduler._sample_rate == 16000


def test_scheduler_init_with_custom_windows() -> None:
    """Scheduler should accept custom window configuration."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1, 2, 5], sample_rate=8000)

    assert scheduler._windows == [1, 2, 5]
    assert scheduler._sample_rate == 8000


def test_scheduler_init_rejects_empty_windows() -> None:
    lid = _FakeLID()
    with pytest.raises(ValueError, match="windows must not be empty"):
        ProgressiveLIDScheduler(lid, windows=[])


def test_schedule_windows_rejects_negative_boundary() -> None:
    """Scheduler should reject negative boundary samples."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1])
    session_state = _make_session()

    with pytest.raises(ValueError, match="boundary_sample must be non-negative"):
        scheduler.schedule_windows(session_state, boundary_sample=-1)


@pytest.mark.asyncio
async def test_finalize_segment_rejects_negative_samples() -> None:
    """Finalize should reject negative segment samples."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1])
    session_state = _make_session()

    with pytest.raises(ValueError, match="segment samples must be non-negative"):
        await scheduler.finalize_segment(
            session_state,
            segment_start_sample=-1,
            segment_end_sample=1000,
        )


@pytest.mark.asyncio
async def test_finalize_segment_rejects_invalid_range() -> None:
    """Finalize should reject end < start."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1])
    session_state = _make_session()

    with pytest.raises(ValueError, match="segment_end_sample must be >= segment_start_sample"):
        await scheduler.finalize_segment(
            session_state,
            segment_start_sample=5000,
            segment_end_sample=1000,
        )


@pytest.mark.asyncio
async def test_finalize_segment_handles_zero_length_segment() -> None:
    """Finalize should handle segment_start == segment_end (no audio)."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1])
    session_state = _make_session()

    # Zero-length segment - should not crash
    await scheduler.finalize_segment(
        session_state,
        segment_start_sample=1000,
        segment_end_sample=1000,
    )

    # Should have attempted LID on empty range (will log warning about empty audio)
    assert len(session_state.pending_lid_tasks) == 0


@pytest.mark.asyncio
async def test_window_waits_for_audio_coverage() -> None:
    """Window tasks should wait until audio is available."""
    lid = _FakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[2], sample_rate=16000, poll_interval=0.01)
    session_state = _make_session()

    # Schedule 2s window starting at sample 0 (needs 32000 samples)
    scheduler.schedule_windows(session_state, boundary_sample=0)
    assert len(session_state.pending_lid_tasks) == 1

    # Give it a tiny bit of time to start waiting
    await asyncio.sleep(0.05)

    # Window should still be pending (not enough audio)
    assert len(lid.calls) == 0

    # Add 1s of audio (16000 samples) - still not enough
    audio = np.ones(16000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(16000)

    await asyncio.sleep(0.05)
    assert len(lid.calls) == 0  # Still waiting

    # Add remaining 1s (total 2s)
    session_state.audio_buffer.add_chunk(audio, sample_offset=16000)
    session_state.sample_clock.advance(16000)

    # Now wait for inference to complete
    await asyncio.sleep(0.1)

    # Window should have fired
    assert len(lid.calls) == 1
    assert lid.calls[0][1] == 16000  # sample_rate
    assert lid.calls[0][0].shape == (32000,)  # 2s at 16kHz

    await session_state.cancel_all_lid_tasks()


@pytest.mark.asyncio
async def test_rapid_boundaries_cancel_previous_windows() -> None:
    """New boundary should cancel all pending windows from previous segment."""
    lid = _FakeLID(delay_ms=100)  # Slow inference to ensure tasks are pending
    scheduler = ProgressiveLIDScheduler(lid, windows=[5, 10], sample_rate=16000)
    session_state = _make_session()

    # First boundary at sample 0 - schedule 5s and 10s windows
    scheduler.schedule_windows(session_state, boundary_sample=0)
    initial_tasks = len(session_state.pending_lid_tasks)
    assert initial_tasks == 2

    # Add 1s of audio (not enough to trigger windows yet)
    audio = np.ones(16000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(16000)

    # Second boundary arrives quickly at 1s (before 5s/10s windows fire)
    await scheduler.finalize_segment(
        session_state,
        segment_start_sample=0,
        segment_end_sample=16000,
    )

    # Previous tasks should be cancelled
    assert len(session_state.pending_lid_tasks) == 0

    # finalize_segment should have run ONE final LID on the 1s segment
    assert len(lid.calls) == 1
    assert lid.calls[0][0].shape == (16000,)  # 1s segment

    # Now schedule new windows for the next segment
    scheduler.schedule_windows(session_state, boundary_sample=16000)
    assert len(session_state.pending_lid_tasks) == 2  # New tasks for next segment

    await session_state.cancel_all_lid_tasks()


@pytest.mark.asyncio
async def test_window_task_handles_missing_audio_gracefully() -> None:
    """Window task should log warning and exit if audio buffer doesn't have data."""
    lid = _FakeLID()
    # Use very short poll interval to speed up test
    scheduler = ProgressiveLIDScheduler(lid, windows=[1], sample_rate=16000, poll_interval=0.01)
    session_state = _make_session()

    # Schedule window but don't add audio to buffer
    scheduler.schedule_windows(session_state, boundary_sample=0)

    # Advance sample clock to indicate audio "should" be there
    session_state.sample_clock.advance(16000)

    # Wait for window to try to run
    await asyncio.sleep(0.05)

    # Window should have tried and logged warning (audio_buffer.get_range will raise ValueError)
    # Task should exit gracefully without calling LID
    assert len(lid.calls) == 0

    await session_state.cancel_all_lid_tasks()


@pytest.mark.asyncio
async def test_inference_lock_serializes_concurrent_windows() -> None:
    """Multiple windows should run sequentially due to inference lock (thread safety)."""
    call_times = []

    class _TimedFakeLID:
        def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
            import time

            call_times.append(time.perf_counter())
            time.sleep(0.05)  # Simulate 50ms inference
            return LIDResult(language=allowed_languages[0], confidence=0.9, top_k=None)

    lid = _TimedFakeLID()
    scheduler = ProgressiveLIDScheduler(lid, windows=[1, 2], sample_rate=16000)
    session_state = _make_session()

    # Add 2s of audio immediately
    audio = np.ones(32000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(32000)

    # Schedule both 1s and 2s windows - they can both fire immediately
    scheduler.schedule_windows(session_state, boundary_sample=0)

    # Wait for both to complete
    await asyncio.sleep(0.3)

    # Should have exactly 2 calls
    assert len(call_times) == 2

    # Calls should be sequential (not overlapping) due to lock
    # Second call should start AFTER first completes (50ms+ apart)
    time_gap = call_times[1] - call_times[0]
    assert time_gap >= 0.045, f"Calls overlapped (only {time_gap * 1000:.1f}ms apart), lock not working"

    await session_state.cancel_all_lid_tasks()


@pytest.mark.asyncio
async def test_cancelled_task_exits_cleanly() -> None:
    """Cancelled window tasks should exit without noise."""
    lid = _FakeLID(delay_ms=100)
    scheduler = ProgressiveLIDScheduler(lid, windows=[1], sample_rate=16000)
    session_state = _make_session()

    # Schedule window
    scheduler.schedule_windows(session_state, boundary_sample=0)
    assert len(session_state.pending_lid_tasks) == 1

    # Add audio so window can start
    audio = np.ones(16000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(16000)

    # Cancel immediately (while inference might be running)
    await session_state.cancel_all_lid_tasks()

    # Should complete without exceptions
    assert len(session_state.pending_lid_tasks) == 0


@pytest.mark.asyncio
async def test_schedule_windows_arms_segment_retention_to_max_horizon() -> None:
    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1, 2],
        sample_rate=16000,
        on_result=session_state.record_lid_result,
    )

    scheduler.schedule_windows(session_state, boundary_sample=10_000)

    with pytest.raises(ValueError, match="out-of-contract"):
        session_state.audio_buffer.get_range(10_000, 42_001)

    await session_state.cancel_all_lid_tasks()


@pytest.mark.asyncio
async def test_finalize_segment_caps_full_segment_to_max_horizon() -> None:
    lid = _FakeLID()
    session_state = _make_session()
    scheduler = ProgressiveLIDScheduler(
        lid,
        windows=[1, 2],
        sample_rate=16000,
        on_result=session_state.record_lid_result,
    )

    audio = np.ones(80_000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=0)
    session_state.sample_clock.advance(80_000)

    await scheduler.finalize_segment(
        session_state,
        segment_start_sample=0,
        segment_end_sample=80_000,
    )

    assert len(lid.calls) == 1
    called_audio, called_rate = lid.calls[0]
    assert called_rate == 16000
    assert called_audio.shape == (32_000,)
