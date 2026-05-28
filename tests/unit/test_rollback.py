import logging

import pytest

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import SessionState
from realtime_multilingual_asr_router.coordinator.timestamp_utils import SampleTokenTimestamp
from realtime_multilingual_asr_router.rollback.engine import RollbackEngine

# Test constants
TOKEN_STEP_SIZE = 10  # Sample distance between tokens in test data


def _session_state() -> SessionState:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(retention_samples=16000, session_id="session-1")
    return SessionState(
        session_id="session-1",
        languages=["en", "es"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )


def _tokens(start_sample: int, count: int, step: int = TOKEN_STEP_SIZE) -> list[SampleTokenTimestamp]:
    tokens: list[SampleTokenTimestamp] = []
    current = start_sample
    for idx in range(count):
        end_sample = current + step
        tokens.append(
            SampleTokenTimestamp(
                text=f"t{idx}",
                start_sample=current,
                end_sample=end_sample,
            )
        )
        current = end_sample
    return tokens


def test_rollback_removes_chunks_at_or_after_boundary(caplog: pytest.LogCaptureFixture) -> None:
    session = _session_state()
    session.add_transcription(
        text="final-early",
        type="final",
        language="en",
        sample_start=0,
        tokens=_tokens(0, 2),
    )
    session.add_transcription(
        text="partial-1",
        type="partial",
        language="en",
        sample_start=300,
        tokens=_tokens(300, 1),
    )
    session.add_transcription(
        text="partial-2",
        type="partial",
        language="en",
        sample_start=500,
        tokens=_tokens(500, 2),
    )

    caplog.set_level(logging.INFO, logger="realtime_multilingual_asr_router.rollback.engine")
    result = RollbackEngine().rollback(session, vad_boundary_sample=300)

    assert [chunk.text for chunk in session.transcription_buffer] == ["final-early"]
    assert result.removed_chunk_count == 2
    assert result.removed_token_count == 3
    assert result.removed_end_sample == 520
    assert "component=Rollback" in caplog.text
    assert "event=words_deleted" in caplog.text


def test_rollback_does_not_mutate_final_chunks_before_boundary() -> None:
    session = _session_state()
    session.add_transcription(
        text="final-early",
        type="final",
        language="en",
        sample_start=0,
        tokens=_tokens(0, 2),
    )
    session.add_transcription(
        text="partial-late",
        type="partial",
        language="en",
        sample_start=200,
        tokens=_tokens(200, 1),
    )

    result = RollbackEngine().rollback(session, vad_boundary_sample=200)

    assert len(session.transcription_buffer) == 1
    remaining = session.transcription_buffer[0]
    assert remaining.type == "final"
    assert remaining.text == "final-early"
    assert result.removed_chunk_count == 1


def test_rollback_is_idempotent_for_same_boundary() -> None:
    session = _session_state()
    session.add_transcription(
        text="final-early",
        type="final",
        language="en",
        sample_start=0,
        tokens=_tokens(0, 1),
    )
    session.add_transcription(
        text="partial-late",
        type="partial",
        language="en",
        sample_start=400,
        tokens=_tokens(400, 2),
    )

    engine = RollbackEngine()
    first = engine.rollback(session, vad_boundary_sample=400)
    second = engine.rollback(session, vad_boundary_sample=400)

    assert first.removed_chunk_count == 1
    assert second.removed_chunk_count == 0
    assert second.removed_token_count == 0
    assert second.removed_end_sample == 400
    assert [chunk.text for chunk in session.transcription_buffer] == ["final-early"]


def test_rollback_rejects_negative_boundary() -> None:
    session = _session_state()

    with pytest.raises(ValueError, match="vad_boundary_sample must be non-negative"):
        RollbackEngine().rollback(session, vad_boundary_sample=-1)


def test_rollback_with_empty_buffer() -> None:
    """Test rollback when transcription buffer is already empty."""
    session = _session_state()

    result = RollbackEngine().rollback(session, vad_boundary_sample=100)

    assert result.removed_chunk_count == 0
    assert result.removed_token_count == 0
    assert result.removed_end_sample == 100
    assert len(session.transcription_buffer) == 0


def test_rollback_with_boundary_beyond_all_chunks() -> None:
    """Test rollback when boundary is after all existing chunks."""
    session = _session_state()
    session.add_transcription(
        text="final-early",
        type="final",
        language="en",
        sample_start=0,
        tokens=_tokens(0, 2),
    )
    session.add_transcription(
        text="partial-middle",
        type="partial",
        language="en",
        sample_start=100,
        tokens=_tokens(100, 1),
    )

    result = RollbackEngine().rollback(session, vad_boundary_sample=1000)

    assert result.removed_chunk_count == 0
    assert result.removed_token_count == 0
    assert result.removed_end_sample == 1000
    assert len(session.transcription_buffer) == 2


def test_rollback_with_only_finals_at_boundary() -> None:
    """Test rollback preserves finals even when they align with boundary."""
    session = _session_state()
    session.add_transcription(
        text="final-1",
        type="final",
        language="en",
        sample_start=0,
        tokens=_tokens(0, 2),
    )
    session.add_transcription(
        text="final-2",
        type="final",
        language="en",
        sample_start=100,
        tokens=_tokens(100, 2),
    )

    # Boundary at 100 should remove final-2
    result = RollbackEngine().rollback(session, vad_boundary_sample=100)

    assert result.removed_chunk_count == 1
    assert result.removed_token_count == 2
    assert len(session.transcription_buffer) == 1
    assert session.transcription_buffer[0].text == "final-1"
