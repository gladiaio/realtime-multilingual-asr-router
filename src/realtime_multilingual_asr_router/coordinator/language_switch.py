from __future__ import annotations

import logging

from realtime_multilingual_asr_router.coordinator.state import (
    LanguageSwitchDetectedEvent,
    LIDResultEvent,
    SessionState,
)

logger = logging.getLogger(__name__)


def _window_label(event: LIDResultEvent) -> str:
    return event.window_label if event.window_label else "unknown"


def _log_switch_ignored(
    session_state: SessionState,
    event: LIDResultEvent,
    *,
    reason: str,
) -> None:
    logger.info(
        "session_id=%s | component=Coordinator | event=language_switch_ignored | "
        "reason=%s | window=%s | language=%s | confidence=%s | boundary_sample=%s",
        session_state.session_id,
        reason,
        _window_label(event),
        event.language,
        event.confidence,
        event.boundary_sample,
    )


def detect_language_switch(
    session_state: SessionState,
    lid_event: LIDResultEvent,
    *,
    threshold: float,
) -> LanguageSwitchDetectedEvent | None:
    if lid_event.language not in session_state.languages:
        _log_switch_ignored(session_state, lid_event, reason="unsupported_language")
        return None

    if lid_event.window_seconds is None:
        _log_switch_ignored(session_state, lid_event, reason="segment")
        return None

    if lid_event.boundary_sample != session_state.segment_start_sample:
        _log_switch_ignored(session_state, lid_event, reason="stale_segment")
        return None

    if session_state.language_confirmed and lid_event.confidence < threshold:
        _log_switch_ignored(session_state, lid_event, reason="below_threshold")
        return None

    if lid_event.language == session_state.current_language:
        _log_switch_ignored(session_state, lid_event, reason="same_language")
        return None

    if session_state.has_language_switch_for_segment(session_state.segment_start_sample):
        _log_switch_ignored(session_state, lid_event, reason="already_switched")
        return None

    event = LanguageSwitchDetectedEvent(
        session_id=session_state.session_id,
        from_language=session_state.current_language,
        to_language=lid_event.language,
        confidence=lid_event.confidence,
        window_seconds=lid_event.window_seconds,
        window_label=lid_event.window_label,
        boundary_sample=lid_event.boundary_sample,
        detected_at_sample=session_state.sample_counter,
    )

    logger.info(
        "session_id=%s | component=Coordinator | event=language_switch_detected | "
        "from=%s | to=%s | confidence=%s | window=%s | boundary_sample=%s",
        session_state.session_id,
        event.from_language,
        event.to_language,
        event.confidence,
        _window_label(lid_event),
        lid_event.boundary_sample,
    )

    return event
