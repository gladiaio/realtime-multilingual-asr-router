from __future__ import annotations

import uuid

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.language_switch import detect_language_switch
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import LIDResultEvent, SessionState


def _make_session(languages: list[str] | None = None) -> SessionState:
    session_id = f"lid-switch-{uuid.uuid4().hex[:8]}"
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(session_id=session_id)
    return SessionState(
        session_id=session_id,
        languages=languages or ["en", "es"],
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )


def test_detect_language_switch_emits_event_above_threshold() -> None:
    session_state = _make_session(["en", "es"])
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="es",
        confidence=0.81,
        duration_ms=12,
    )

    switch_event = detect_language_switch(session_state, lid_event, threshold=0.8)

    assert switch_event is not None
    assert switch_event.from_language == "en"
    assert switch_event.to_language == "es"
    assert switch_event.boundary_sample == 0
    assert switch_event.detected_at_sample == session_state.sample_counter


def test_detect_language_switch_below_threshold_returns_none() -> None:
    session_state = _make_session(["en", "es"])
    session_state.confirm_language()
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=2,
        window_label="2s",
        language="es",
        confidence=0.79,
        duration_ms=12,
    )

    assert detect_language_switch(session_state, lid_event, threshold=0.8) is None


def test_first_window_below_threshold_bypasses_threshold() -> None:
    """The very first window skips the threshold because the start language is arbitrary."""
    session_state = _make_session(["en", "es"])
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="es",
        confidence=0.3,
        duration_ms=12,
    )

    switch_event = detect_language_switch(session_state, lid_event, threshold=0.8)

    assert switch_event is not None
    assert switch_event.from_language == "en"
    assert switch_event.to_language == "es"


def test_subsequent_window_respects_threshold_once_language_confirmed() -> None:
    """After the first window, the threshold is enforced to promote stability."""
    session_state = _make_session(["en", "es", "fr"])
    session_state.confirm_language()
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="es",
        confidence=0.5,
        duration_ms=12,
    )

    assert detect_language_switch(session_state, lid_event, threshold=0.8) is None


def test_detect_language_switch_ignores_stale_segment() -> None:
    session_state = _make_session(["en", "es"])
    session_state.reset_segment(16000)
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="es",
        confidence=0.9,
        duration_ms=10,
    )

    assert detect_language_switch(session_state, lid_event, threshold=0.8) is None


def test_first_confident_window_wins_per_segment() -> None:
    session_state = _make_session(["en", "es", "fr"])
    first_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="es",
        confidence=0.95,
        duration_ms=8,
    )
    switch_event = detect_language_switch(session_state, first_event, threshold=0.8)
    assert switch_event is not None
    session_state.record_language_switch_event(switch_event)

    later_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=48000,
        window_seconds=3,
        window_label="3s",
        language="fr",
        confidence=0.92,
        duration_ms=15,
    )
    assert detect_language_switch(session_state, later_event, threshold=0.8) is None


def test_detect_language_switch_ignores_unsupported_language() -> None:
    session_state = _make_session(["en", "es"])
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=16000,
        window_seconds=1,
        window_label="1s",
        language="de",
        confidence=0.99,
        duration_ms=5,
    )

    assert detect_language_switch(session_state, lid_event, threshold=0.8) is None


def test_detect_language_switch_ignores_segment_final() -> None:
    session_state = _make_session(["en", "es"])
    lid_event = LIDResultEvent(
        session_id=session_state.session_id,
        boundary_sample=0,
        start_sample=0,
        end_sample=48000,
        window_seconds=None,
        window_label="segment",
        language="es",
        confidence=0.95,
        duration_ms=50,
    )

    assert detect_language_switch(session_state, lid_event, threshold=0.8) is None
