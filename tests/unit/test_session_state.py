import asyncio
import logging
from datetime import datetime

import pytest

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import (
    LIDResultEvent,
    SessionState,
    TokenTimestamp,
    TranscriptionChunk,
)


def _session_state() -> SessionState:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(retention_samples=16000)
    return SessionState(
        session_id="session-1",
        languages=["en", "es"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )


def test_session_state_initialization_tracks_fields() -> None:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(retention_samples=16000)

    session = SessionState(
        session_id="session-1",
        languages=["en", "es"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )

    assert session.session_id == "session-1"
    assert session.current_language == "en"
    assert session.languages == ["en", "es"]
    assert session.vad_silence_duration == 0.5
    assert session.language_switch_confidence_threshold == 0.9
    assert session.sample_clock is sample_clock
    assert session.audio_buffer is audio_buffer
    assert session.transcription_buffer == []
    assert session.pending_lid_tasks == set()
    assert isinstance(session.created_at, datetime)
    assert session.segment_start_sample == 0

    assert session.sample_counter == 0
    sample_clock.advance(160)
    assert session.sample_counter == 160


def test_segment_start_resets_on_boundary() -> None:
    session = _session_state()

    session.reset_segment(boundary_sample=800)
    assert session.segment_start_sample == 800

    session.reset_segment(boundary_sample=1600)
    assert session.segment_start_sample == 1600


def test_token_timestamp_and_transcription_chunk() -> None:
    tokens = [
        TokenTimestamp(text="hello", start_sample=100, end_sample=120),
        TokenTimestamp(text="world", start_sample=121, end_sample=150),
    ]
    chunk = TranscriptionChunk(
        text="hello world",
        type="final",
        language="en",
        sample_start=100,
        sample_end=150,
        tokens=tokens,
    )

    assert chunk.tokens == tokens
    assert chunk.sample_end == 150


def test_add_transcription_appends_with_sample_end() -> None:
    session = _session_state()
    tokens = [
        TokenTimestamp(text="hello", start_sample=100, end_sample=120),
        TokenTimestamp(text="world", start_sample=121, end_sample=150),
    ]

    session.add_transcription(
        text="hello world",
        type="final",
        language="en",
        sample_start=100,
        tokens=tokens,
    )

    assert len(session.transcription_buffer) == 1
    chunk = session.transcription_buffer[0]
    assert chunk.sample_start == 100
    assert chunk.sample_end == 150

    session.add_transcription(
        text="ok",
        type="partial",
        language="en",
        sample_start=200,
        tokens=[],
    )
    assert session.transcription_buffer[-1].sample_end == 200


def test_get_transcriptions_filters_by_sample() -> None:
    session = _session_state()
    session.add_transcription(
        text="first",
        type="partial",
        language="en",
        sample_start=0,
        tokens=[],
    )
    session.add_transcription(
        text="second",
        type="final",
        language="en",
        sample_start=100,
        tokens=[],
    )

    assert len(session.get_transcriptions()) == 2
    filtered = session.get_transcriptions(since_sample=50)
    assert [chunk.text for chunk in filtered] == ["second"]


def test_clear_transcriptions_from_sample() -> None:
    session = _session_state()
    session.add_transcription(
        text="first",
        type="partial",
        language="en",
        sample_start=0,
        tokens=[],
    )
    session.add_transcription(
        text="second",
        type="final",
        language="en",
        sample_start=100,
        tokens=[],
    )

    removed = session.clear_transcriptions(from_sample=50)
    assert removed == 1
    assert [chunk.text for chunk in session.transcription_buffer] == ["first"]


def test_sample_offsets_reject_negative_values() -> None:
    session = _session_state()

    with pytest.raises(ValueError, match="sample_start must be non-negative"):
        session.add_transcription(
            text="bad",
            type="partial",
            language="en",
            sample_start=-1,
            tokens=[],
        )

    with pytest.raises(ValueError, match="since_sample must be non-negative"):
        session.get_transcriptions(since_sample=-10)

    with pytest.raises(ValueError, match="from_sample must be non-negative"):
        session.clear_transcriptions(from_sample=-5)


@pytest.mark.asyncio
async def test_lid_task_tracking_and_cancellation() -> None:
    session = _session_state()

    async def _long_task() -> None:
        await asyncio.sleep(10)

    task1 = asyncio.create_task(_long_task())
    task2 = asyncio.create_task(_long_task())

    session.add_lid_task(task1)
    session.add_lid_task(task2)

    assert len(session.pending_lid_tasks) == 2
    cancelled = await session.cancel_all_lid_tasks()

    assert cancelled == 2
    assert task1.cancelled()
    assert task2.cancelled()
    assert session.pending_lid_tasks == set()


def test_switch_language_updates_state_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    session = _session_state()

    caplog.set_level(logging.INFO, logger="realtime_multilingual_asr_router.coordinator.state")
    session.switch_language("es")

    assert session.current_language == "es"
    assert "session_id=session-1" in caplog.text
    assert "event=language_switched" in caplog.text


def test_switch_language_rejects_invalid_language() -> None:
    session = _session_state()

    with pytest.raises(ValueError, match="not in allowed languages"):
        session.switch_language("fr")


def test_switch_language_same_language_is_noop(caplog: pytest.LogCaptureFixture) -> None:
    session = _session_state()

    caplog.set_level(logging.DEBUG, logger="realtime_multilingual_asr_router.coordinator.state")
    session.switch_language("en")

    assert session.current_language == "en"
    assert "event=language_switch_noop" in caplog.text


def test_add_transcription_rejects_invalid_type() -> None:
    session = _session_state()

    with pytest.raises(ValueError, match="type must be 'partial' or 'final'"):
        session.add_transcription(
            text="bad",
            type="invalid",
            language="en",
            sample_start=0,
            tokens=[],
        )


def test_empty_languages_list_defaults_to_en() -> None:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(retention_samples=16000)

    session = SessionState(
        session_id="session-1",
        languages=[],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )

    assert session.current_language == "en"
    assert session.languages == []


@pytest.mark.asyncio
async def test_lid_task_auto_removed_on_normal_completion() -> None:
    session = _session_state()

    async def _quick_task() -> None:
        await asyncio.sleep(0.01)

    task = asyncio.create_task(_quick_task())
    session.add_lid_task(task)

    assert len(session.pending_lid_tasks) == 1
    await task
    await asyncio.sleep(0.01)

    assert len(session.pending_lid_tasks) == 0


def test_conversion_helpers_for_websocket_messages() -> None:
    token = TokenTimestamp(text="hello", start_sample=16000, end_sample=32000)
    token_dict = token.to_seconds(sample_rate=16000)

    assert token_dict["text"] == "hello"
    assert token_dict["start"] == 1.0
    assert token_dict["end"] == 2.0

    chunk = TranscriptionChunk(
        text="hello world",
        type="final",
        language="en",
        sample_start=16000,
        sample_end=32000,
        tokens=[token],
    )
    msg = chunk.to_websocket_message(sample_rate=16000)

    assert msg["text"] == "hello world"
    assert msg["type"] == "final"
    assert msg["language"] == "en"
    assert msg["timestamp"] == 1.0
    assert len(msg["tokens"]) == 1


def test_session_isolation() -> None:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(retention_samples=16000)

    session_a = SessionState(
        session_id="session-a",
        languages=["en"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )
    session_b = SessionState(
        session_id="session-b",
        languages=["es"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )

    session_a.add_transcription(
        text="only-a",
        type="final",
        language="en",
        sample_start=0,
        tokens=[],
    )

    assert len(session_a.transcription_buffer) == 1
    assert session_b.transcription_buffer == []
    assert session_a.current_language == "en"
    assert session_b.current_language == "es"


def test_structured_logging_includes_session_id(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="realtime_multilingual_asr_router.coordinator.state")
    session = _session_state()

    session.add_transcription(
        text="hi",
        type="partial",
        language="en",
        sample_start=0,
        tokens=[],
    )
    session.clear_transcriptions(from_sample=0)

    assert "session_id=session-1" in caplog.text


def test_record_lid_result_tracks_latest_per_window() -> None:
    session = _session_state()

    event_1s = LIDResultEvent(
        session_id=session.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="en",
        confidence=0.9,
        duration_ms=12,
    )
    event_2s = LIDResultEvent(
        session_id=session.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=32000,
        window_seconds=2,
        window_label="2s",
        language="es",
        confidence=0.7,
        duration_ms=20,
    )
    session.record_lid_result(event_1s)
    session.record_lid_result(event_2s)

    assert session.latest_lid_result(1) == event_1s
    assert session.latest_lid_result(2) == event_2s
    assert session.latest_lid_result(None) is None

    newer_1s = LIDResultEvent(
        session_id=session.session_id,
        boundary_sample=16000,
        start_sample=16000,
        end_sample=32000,
        window_seconds=1,
        window_label="1s",
        language="fr",
        confidence=0.8,
        duration_ms=9,
    )
    session.record_lid_result(newer_1s)

    assert session.latest_lid_result(1) == newer_1s
    assert session.latest_lid_result(2) == event_2s


def test_record_lid_result_tracks_segment_window() -> None:
    session = _session_state()

    segment_event = LIDResultEvent(
        session_id=session.session_id,
        boundary_sample=48000,
        start_sample=0,
        end_sample=48000,
        window_seconds=None,
        window_label="segment",
        language="en",
        confidence=0.95,
        duration_ms=33,
    )
    session.record_lid_result(segment_event)

    assert session.latest_lid_result(None) == segment_event


def test_lid_result_history_is_capped() -> None:
    session = _session_state()

    for idx in range(60):
        event = LIDResultEvent(
            session_id=session.session_id,
            boundary_sample=idx * 16000,
            start_sample=idx * 16000,
            end_sample=(idx + 1) * 16000,
            window_seconds=1,
            window_label="1s",
            language="en",
            confidence=0.5,
            duration_ms=5,
        )
        session.record_lid_result(event)

    history = session.lid_results_history()
    assert len(history) == 50
    assert history[-1].boundary_sample == 59 * 16000


@pytest.mark.asyncio
async def test_lid_results_survive_task_cancellation() -> None:
    session = _session_state()

    event = LIDResultEvent(
        session_id=session.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="en",
        confidence=0.9,
        duration_ms=10,
    )
    session.record_lid_result(event)

    async def _long_task() -> None:
        await asyncio.sleep(10)

    task = asyncio.create_task(_long_task())
    session.add_lid_task(task)
    await session.cancel_all_lid_tasks()

    assert session.latest_lid_result(1) == event
