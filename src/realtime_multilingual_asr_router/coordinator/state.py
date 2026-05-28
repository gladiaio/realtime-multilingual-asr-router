"""Session state management for WebSocket transcription sessions."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.timestamp_utils import SampleTokenTimestamp

logger = logging.getLogger(__name__)

TokenTimestamp = SampleTokenTimestamp


@dataclass(frozen=True, slots=True)
class TranscriptionChunk:
    text: str
    type: Literal["partial", "final"]
    language: str
    sample_start: int
    sample_end: int
    tokens: list[TokenTimestamp]

    def to_websocket_message(self, sample_rate: int = 16000) -> dict[str, str | float | list]:
        """Convert to WebSocket message format."""
        return {
            "text": self.text,
            "type": self.type,
            "language": self.language,
            "timestamp": self.sample_start / sample_rate,
            "tokens": [t.to_seconds(sample_rate) for t in self.tokens],
        }


@dataclass(frozen=True, slots=True)
class LIDResultEvent:
    session_id: str
    boundary_sample: int
    start_sample: int
    end_sample: int
    window_seconds: int | None
    window_label: str
    language: str
    confidence: float
    duration_ms: int


@dataclass(frozen=True, slots=True)
class LanguageSwitchDetectedEvent:
    session_id: str
    from_language: str
    to_language: str
    confidence: float
    window_seconds: int | None
    window_label: str
    boundary_sample: int
    detected_at_sample: int


class SessionState:
    """Session-scoped state container for a single WebSocket connection."""

    def __init__(
        self,
        session_id: str,
        languages: list[str],
        vad_silence_duration: float,
        language_switch_confidence_threshold: float,
        sample_clock: SampleClock,
        audio_buffer: AudioBuffer,
    ) -> None:
        self.session_id = session_id
        self.created_at = datetime.now(UTC)

        self.languages = list(languages)
        self.vad_silence_duration = float(vad_silence_duration)
        self.language_switch_confidence_threshold = float(language_switch_confidence_threshold)

        self.sample_clock = sample_clock
        self.audio_buffer = audio_buffer

        self.current_language = self.languages[0] if self.languages else "en"
        self.language_confirmed: bool = False
        self.transcription_buffer: list[TranscriptionChunk] = []
        self.pending_lid_tasks: set[asyncio.Task] = set()
        self._lid_results_by_window: dict[int | None, LIDResultEvent] = {}
        self._lid_results_history: list[LIDResultEvent] = []
        self._segment_language_by_segment: dict[int, LIDResultEvent] = {}
        self._segment_language_history: list[LIDResultEvent] = []
        self._language_switch_events: list[LanguageSwitchDetectedEvent] = []
        self._language_switch_events_by_segment: dict[int, LanguageSwitchDetectedEvent] = {}
        self._latest_language_switch_event: LanguageSwitchDetectedEvent | None = None
        self.segment_start_sample = 0

        logger.info(
            "session_id=%s | component=SessionState | event=initialized | languages=%s | "
            "vad_duration=%s | language_switch_threshold=%s",
            self.session_id,
            self.languages,
            self.vad_silence_duration,
            self.language_switch_confidence_threshold,
        )

    def record_lid_result(self, event: LIDResultEvent) -> None:
        if event.start_sample < 0 or event.end_sample < 0:
            raise ValueError("LID samples must be non-negative")
        if event.end_sample < event.start_sample:
            raise ValueError("end_sample must be >= start_sample")
        if event.window_seconds is not None and event.window_seconds <= 0:
            raise ValueError("window_seconds must be positive when provided")

        self._lid_results_by_window[event.window_seconds] = event
        self._lid_results_history.append(event)
        if len(self._lid_results_history) > 50:
            self._lid_results_history = self._lid_results_history[-50:]

    def latest_lid_result(self, window_seconds: int | None) -> LIDResultEvent | None:
        return self._lid_results_by_window.get(window_seconds)

    def lid_results_history(self) -> list[LIDResultEvent]:
        return list(self._lid_results_history)

    def record_segment_language(self, event: LIDResultEvent) -> None:
        self._segment_language_by_segment[event.start_sample] = event
        self._segment_language_history.append(event)
        if len(self._segment_language_history) > 50:
            self._segment_language_history = self._segment_language_history[-50:]

    def latest_segment_language(self, segment_start_sample: int) -> LIDResultEvent | None:
        return self._segment_language_by_segment.get(segment_start_sample)

    def record_language_switch_event(self, event: LanguageSwitchDetectedEvent) -> None:
        self._latest_language_switch_event = event
        self._language_switch_events.append(event)
        if len(self._language_switch_events) > 50:
            self._language_switch_events = self._language_switch_events[-50:]
        self._language_switch_events_by_segment[event.boundary_sample] = event

    def latest_language_switch_event(self) -> LanguageSwitchDetectedEvent | None:
        return self._latest_language_switch_event

    def pop_latest_language_switch_event(self) -> LanguageSwitchDetectedEvent | None:
        event = self._latest_language_switch_event
        self._latest_language_switch_event = None
        return event

    def has_language_switch_for_segment(self, segment_start_sample: int) -> bool:
        return segment_start_sample in self._language_switch_events_by_segment

    @property
    def sample_counter(self) -> int:
        return self.sample_clock.sample_count

    def add_transcription(
        self,
        text: str,
        type: str,
        language: str,
        sample_start: int,
        tokens: list[TokenTimestamp],
    ) -> None:
        if sample_start < 0:
            raise ValueError("sample_start must be non-negative")
        if type not in ("partial", "final"):
            raise ValueError(f"type must be 'partial' or 'final', got '{type}'")

        sample_end = tokens[-1].end_sample if tokens else sample_start
        chunk = TranscriptionChunk(
            text=text,
            type=type,  # type: ignore[arg-type]
            language=language,
            sample_start=sample_start,
            sample_end=sample_end,
            tokens=tokens,
        )
        self.transcription_buffer.append(chunk)

        logger.debug(
            "session_id=%s | component=SessionState | event=transcription_added | "
            "type=%s | language=%s | sample_range=%s-%s",
            self.session_id,
            type,
            language,
            sample_start,
            sample_end,
        )

    def reset_segment(self, boundary_sample: int) -> None:
        if boundary_sample < 0:
            raise ValueError("boundary_sample must be non-negative")
        self.segment_start_sample = boundary_sample

    def get_transcriptions(self, since_sample: int | None = None) -> list[TranscriptionChunk]:
        if since_sample is None:
            return self.transcription_buffer.copy()
        if since_sample < 0:
            raise ValueError("since_sample must be non-negative")

        return [chunk for chunk in self.transcription_buffer if chunk.sample_start >= since_sample]

    def clear_transcriptions(self, from_sample: int) -> int:
        if from_sample < 0:
            raise ValueError("from_sample must be non-negative")

        original_count = len(self.transcription_buffer)
        self.transcription_buffer = [chunk for chunk in self.transcription_buffer if chunk.sample_start < from_sample]
        removed_count = original_count - len(self.transcription_buffer)

        if removed_count > 0:
            logger.info(
                "session_id=%s | component=SessionState | event=transcriptions_cleared | "
                "from_sample=%s | removed_count=%s",
                self.session_id,
                from_sample,
                removed_count,
            )

        return removed_count

    def add_lid_task(self, task: asyncio.Task) -> None:
        self.pending_lid_tasks.add(task)
        task.add_done_callback(self.pending_lid_tasks.discard)

        logger.debug(
            "session_id=%s | component=SessionState | event=lid_task_added | pending_count=%s",
            self.session_id,
            len(self.pending_lid_tasks),
        )

    async def cancel_all_lid_tasks(self) -> int:
        tasks = list(self.pending_lid_tasks)
        for task in tasks:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

        self.pending_lid_tasks.clear()

        if tasks:
            logger.info(
                "session_id=%s | component=SessionState | event=lid_tasks_cancelled | cancelled_count=%s",
                self.session_id,
                len(tasks),
            )

        return len(tasks)

    def confirm_language(self) -> None:
        """Mark the session language as confirmed by LID."""
        if not self.language_confirmed:
            self.language_confirmed = True
            logger.debug(
                "session_id=%s | component=SessionState | event=language_confirmed | language=%s",
                self.session_id,
                self.current_language,
            )

    def switch_language(self, new_language: str) -> None:
        if new_language not in self.languages:
            raise ValueError(f"Language '{new_language}' not in allowed languages: {self.languages}")

        if new_language == self.current_language:
            logger.debug(
                "session_id=%s | component=SessionState | event=language_switch_noop | language=%s",
                self.session_id,
                new_language,
            )
            return

        old_language = self.current_language
        self.current_language = new_language
        logger.info(
            "session_id=%s | component=SessionState | event=language_switched | from=%s | to=%s",
            self.session_id,
            old_language,
            new_language,
        )
