from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import suppress
from typing import Protocol

import numpy as np
from fastapi import APIRouter, WebSocket
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.asr.model_manager import ModelManager
from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.coordinator.coordinator import ASRStream, Coordinator
from realtime_multilingual_asr_router.coordinator.language_switch import detect_language_switch
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import (
    LanguageSwitchDetectedEvent,
    LIDResultEvent,
    SessionState,
)
from realtime_multilingual_asr_router.coordinator.timestamp_utils import (
    SampleTokenTimestamp,
    tokens_seconds_to_samples,
)
from realtime_multilingual_asr_router.lid.scheduler import ProgressiveLIDScheduler
from realtime_multilingual_asr_router.models.exceptions import (
    ComponentError,
    ConfigurationError,
    InvalidAudioError,
)
from realtime_multilingual_asr_router.models.messages import (
    ErrorMessage,
    FinishedMessage,
    ReadyMessage,
    StartMessage,
    TokenTimestamp,
    TranscriptionMessage,
)
from realtime_multilingual_asr_router.rollback.engine import RollbackEngine

logger = logging.getLogger(__name__)

router = APIRouter()


def _build_token_timestamps(
    asr_result: ASRStreamResult,
    *,
    offset_seconds: float,
    max_end_seconds: float | None,
) -> list[TokenTimestamp]:
    """Map segment-relative ASR token end times to monotonic session-time timestamps."""
    if offset_seconds < 0:
        raise ValueError("offset_seconds must be non-negative")
    if max_end_seconds is not None and max_end_seconds < offset_seconds:
        raise ValueError("max_end_seconds must be >= offset_seconds")

    tokens: list[TokenTimestamp] = []
    end_times = asr_result.timestamps
    limit = min(len(asr_result.tokens), len(end_times))
    last_end = offset_seconds

    for index in range(limit):
        token = asr_result.tokens[index]

        segment_start = end_times[index - 1] if index > 0 else 0.0
        segment_end = end_times[index]
        session_start = max(0.0, segment_start) + offset_seconds
        session_end = max(segment_end, segment_start) + offset_seconds
        session_start = max(session_start, last_end)
        session_end = max(session_end, session_start)
        if max_end_seconds is not None:
            session_end = min(session_end, max_end_seconds)
            session_start = min(session_start, session_end)

        tokens.append(TokenTimestamp(text=token, start=session_start, end=session_end))
        last_end = session_end

    return tokens


def _to_sample_tokens(
    tokens: list[TokenTimestamp],
    *,
    sample_rate: int,
) -> list[SampleTokenTimestamp]:
    token_dicts = [{"text": t.text, "start": t.start, "end": t.end} for t in tokens]
    return tokens_seconds_to_samples(token_dicts, sample_rate=sample_rate)


class ASRModel(Protocol):
    def create_stream(self) -> ASRStream: ...


def _summarize_validation_error(exc: ValidationError, *, prefix: str) -> str:
    errors = exc.errors()
    if not errors:
        return prefix
    message = errors[0].get("msg") or prefix
    return f"{prefix}: {message}"


def _get_asr_model_for_language(
    language: str,
    *,
    model_manager: ModelManager | None,
    fallback_models: dict[str, ASRModel],
) -> ASRModel:
    if model_manager is not None:
        return model_manager.get(language)
    return fallback_models[language]


def _apply_language_switch(
    *,
    switch_event: LanguageSwitchDetectedEvent,
    session_state: SessionState,
    coordinator: Coordinator,
    rollback_engine: RollbackEngine,
    model_manager: ModelManager | None,
    fallback_models: dict[str, ASRModel],
    sample_rate: int,
    audio_end_sample: int,
    token_duration_tolerance: float,
) -> tuple[ASRModel, ASRStream, TranscriptionMessage | None]:
    session_state.switch_language(switch_event.to_language)
    asr_model = _get_asr_model_for_language(
        switch_event.to_language,
        model_manager=model_manager,
        fallback_models=fallback_models,
    )
    try:
        asr_stream = asr_model.create_stream()
    except Exception as exc:
        raise ComponentError("ASR", f"ASR stream initialization failed: {exc}") from exc
    coordinator.replace_asr_stream(asr_stream)

    rollback_engine.rollback(session_state, switch_event.boundary_sample)

    try:
        audio_bytes = session_state.audio_buffer.get_range(switch_event.boundary_sample, audio_end_sample)
    except ValueError as exc:
        logger.warning(
            "session_id=%s | component=Coordinator | event=re_inference_skipped | "
            "reason=buffer_missing | start=%s | end=%s | error=%s",
            session_state.session_id,
            switch_event.boundary_sample,
            audio_end_sample,
            exc,
        )
        return asr_model, asr_stream, None

    if not audio_bytes:
        logger.warning(
            "session_id=%s | component=Coordinator | event=re_inference_skipped | "
            "reason=empty_buffer | start=%s | end=%s | start_seconds=%s | end_seconds=%s",
            session_state.session_id,
            switch_event.boundary_sample,
            audio_end_sample,
            f"{(switch_event.boundary_sample / sample_rate):.3f}",
            f"{(audio_end_sample / sample_rate):.3f}",
        )
        return asr_model, asr_stream, None

    start_time = time.perf_counter()
    audio = np.frombuffer(audio_bytes, dtype=np.float32)
    asr_stream.accept_samples(audio)
    asr_stream.decode_available()
    asr_result = asr_stream.get_result()
    duration_ms = int((time.perf_counter() - start_time) * 1000)

    logger.info(
        "session_id=%s | component=Coordinator | event=re_inference_complete | "
        "language=%s | sample_range=%s-%s | start_seconds=%s | end_seconds=%s | duration_ms=%s",
        session_state.session_id,
        switch_event.to_language,
        switch_event.boundary_sample,
        audio_end_sample,
        f"{(switch_event.boundary_sample / sample_rate):.3f}",
        f"{(audio_end_sample / sample_rate):.3f}",
        duration_ms,
    )

    if not (asr_result.text.strip() or asr_result.tokens):
        return asr_model, asr_stream, None

    segment_start_seconds = session_state.segment_start_sample / sample_rate
    end_seconds = audio_end_sample / sample_rate
    tokens = _build_token_timestamps(
        asr_result,
        offset_seconds=segment_start_seconds,
        max_end_seconds=end_seconds + token_duration_tolerance,
    )
    timestamp = tokens[0].start if tokens else segment_start_seconds
    message = TranscriptionMessage(
        type="partial",
        language=session_state.current_language,
        text=asr_result.text,
        timestamp=timestamp,
        tokens=tokens,
    )
    session_state.add_transcription(
        text=asr_result.text,
        type="partial",
        language=session_state.current_language,
        sample_start=session_state.segment_start_sample,
        tokens=_to_sample_tokens(tokens, sample_rate=sample_rate),
    )
    return asr_model, asr_stream, message


async def _send_error_and_close(
    websocket: WebSocket,
    *,
    code: str,
    message: str,
    session_id: str | None,
    unexpected: bool = False,
) -> None:
    logger.error(
        "session_id=%s | component=WebSocket | event=error | code=%s | error=%s",
        session_id,
        code,
        message,
        exc_info=unexpected,
    )
    error = ErrorMessage(code=code, message=message)
    with suppress(Exception):
        await websocket.send_json(error.model_dump())
    with suppress(Exception):
        await websocket.close()


@router.websocket("/ws/transcribe")
async def transcribe_endpoint(websocket: WebSocket) -> None:
    """Real-time transcription session over WebSocket."""
    session_state: SessionState | None = None
    session_id: str | None = None
    coordinator: Coordinator | None = None
    lid_scheduler: ProgressiveLIDScheduler | None = None
    rollback_engine: RollbackEngine | None = None

    try:
        await websocket.accept()

        try:
            start_payload = await websocket.receive_json()
        except Exception as exc:
            raise ConfigurationError("Invalid start message") from exc

        try:
            start = StartMessage.model_validate(start_payload)
        except ValidationError as exc:
            raise ConfigurationError(_summarize_validation_error(exc, prefix="Invalid start message")) from exc

        components = websocket.app.state.components
        model_manager = getattr(components, "asr_model_manager", None)
        supported_languages = (
            set(model_manager.languages()) if model_manager is not None else set(components.asr_models.keys())
        )
        requested_languages = set(start.languages)
        unsupported = sorted(requested_languages - supported_languages)
        if unsupported:
            if components.errors.get("asr"):
                raise ComponentError(
                    "ASR",
                    f"ASR model unavailable for: {', '.join(unsupported)}",
                )
            raise ConfigurationError(f"Unsupported languages: {', '.join(unsupported)}")

        session_id = str(uuid.uuid4())
        logger.info(
            "session_id=%s | component=WebSocket | event=session_started | languages=%s",
            session_id,
            start.languages,
        )

        sample_clock = SampleClock(sample_rate=16000)
        audio_buffer = AudioBuffer(session_id=session_id)
        settings = get_settings()
        language_switch_threshold = (
            start.language_switch_confidence_threshold
            if start.language_switch_confidence_threshold is not None
            else settings.language_switch_confidence_threshold
        )
        session_state = SessionState(
            session_id=session_id,
            languages=start.languages,
            vad_silence_duration=start.vad_silence_duration,
            language_switch_confidence_threshold=language_switch_threshold,
            sample_clock=sample_clock,
            audio_buffer=audio_buffer,
        )
        rollback_engine = RollbackEngine()
        if components.vad is None:
            raise ComponentError("VAD", "VAD component unavailable")
        vad_stream = components.vad.create_stream(vad_silence_duration=session_state.vad_silence_duration)
        if session_state.current_language not in supported_languages:
            raise ComponentError(
                "ASR",
                f"ASR model unavailable for: {session_state.current_language}",
            )
        asr_model = (
            model_manager.get(session_state.current_language)
            if model_manager is not None
            else components.asr_models[session_state.current_language]
        )
        try:
            asr_stream = asr_model.create_stream()
        except Exception as exc:
            raise ComponentError("ASR", f"ASR stream initialization failed: {exc}") from exc
        coordinator = Coordinator(
            session_state,
            vad_stream=vad_stream,
            asr_stream=asr_stream,
            sample_rate=sample_clock.sample_rate,
        )
        language_switch_threshold = session_state.language_switch_confidence_threshold
        max_window_seconds = settings.progressive_windows[-1] if settings.progressive_windows else None

        def _handle_lid_result(event: LIDResultEvent) -> None:
            if session_state is None:
                return

            session_state.record_lid_result(event)

            switch_event = None
            if event.window_seconds is not None:
                switch_event = detect_language_switch(session_state, event, threshold=language_switch_threshold)
                session_state.confirm_language()
                if switch_event is not None:
                    session_state.record_language_switch_event(switch_event)
                    asyncio.create_task(session_state.cancel_all_lid_tasks())

            is_segment_language = event.window_seconds is None or (
                max_window_seconds is not None and event.window_seconds == max_window_seconds
            )
            if is_segment_language:
                session_state.record_segment_language(event)
                segment_start_sample = event.start_sample
                if event.language not in session_state.languages:
                    logger.info(
                        "session_id=%s | component=Coordinator | event=segment_language_ignored | "
                        "reason=unsupported_language | window=%s | language=%s | confidence=%s | "
                        "boundary_sample=%s | boundary_seconds=%s",
                        session_state.session_id,
                        event.window_label,
                        event.language,
                        event.confidence,
                        segment_start_sample,
                        f"{(segment_start_sample / sample_clock.sample_rate):.3f}",
                    )
                elif event.confidence < language_switch_threshold:
                    logger.info(
                        "session_id=%s | component=Coordinator | event=segment_language_ignored | "
                        "reason=below_threshold | window=%s | language=%s | confidence=%s | "
                        "boundary_sample=%s | boundary_seconds=%s",
                        session_state.session_id,
                        event.window_label,
                        event.language,
                        event.confidence,
                        segment_start_sample,
                        f"{(segment_start_sample / sample_clock.sample_rate):.3f}",
                    )
                elif event.language == session_state.current_language:
                    logger.info(
                        "session_id=%s | component=Coordinator | event=segment_language_ignored | "
                        "reason=same_language | window=%s | language=%s | confidence=%s | "
                        "boundary_sample=%s | boundary_seconds=%s",
                        session_state.session_id,
                        event.window_label,
                        event.language,
                        event.confidence,
                        segment_start_sample,
                        f"{(segment_start_sample / sample_clock.sample_rate):.3f}",
                    )
                else:
                    logger.info(
                        "session_id=%s | component=Coordinator | event=segment_language_ready | "
                        "from=%s | to=%s | confidence=%s | window=%s | boundary_sample=%s | boundary_seconds=%s",
                        session_state.session_id,
                        session_state.current_language,
                        event.language,
                        event.confidence,
                        event.window_label,
                        segment_start_sample,
                        f"{(segment_start_sample / sample_clock.sample_rate):.3f}",
                    )

        lid_component = getattr(components, "lid", None)
        if lid_component is not None and hasattr(lid_component, "classify"):
            lid_scheduler = ProgressiveLIDScheduler(
                lid_component,
                sample_rate=sample_clock.sample_rate,
                on_result=_handle_lid_result,
            )
        else:
            logger.warning(
                "session_id=%s | component=LID_scheduler | event=unavailable",
                session_id,
            )
        tail_silence_seconds = settings.asr_final_tail_silence_seconds
        token_duration_tolerance = settings.asr_token_duration_tolerance

        ready = ReadyMessage(session_id=session_id, languages=start.languages)
        await websocket.send_json(ready.model_dump())

        while True:
            message = await websocket.receive()

            if message.get("bytes") is not None:
                audio_bytes = message["bytes"]
                if not isinstance(audio_bytes, (bytes, bytearray, memoryview)):
                    raise InvalidAudioError("Audio bytes must be binary data")

                audio_bytes = bytes(audio_bytes)
                if not audio_bytes:
                    continue

                if len(audio_bytes) % 4 != 0:
                    raise InvalidAudioError("Audio bytes must be float32-aligned (len % 4 == 0)")

                if coordinator is None:
                    raise ComponentError("Coordinator", "Coordinator not initialized")

                try:
                    result = coordinator.process_audio_bytes(audio_bytes)
                except Exception as exc:
                    raise ComponentError(
                        "Coordinator",
                        f"Audio processing failed: {exc}",
                    ) from exc
                asr_result = result.asr_result
                for boundary_sample in result.boundaries:
                    boundary_seconds = boundary_sample / sample_clock.sample_rate
                    segment_start_sample = session_state.segment_start_sample
                    segment_start_seconds = segment_start_sample / sample_clock.sample_rate

                    if lid_scheduler is not None:
                        await lid_scheduler.finalize_segment(
                            session_state,
                            segment_start_sample=segment_start_sample,
                            segment_end_sample=boundary_sample,
                        )
                    else:
                        logger.warning(
                            "session_id=%s | component=Coordinator | event=final_without_lid | "
                            "boundary_sample=%s | boundary_seconds=%s | reason=lid_unavailable",
                            session_state.session_id,
                            boundary_sample,
                            f"{boundary_seconds:.3f}",
                        )

                    switch_event = session_state.pop_latest_language_switch_event()
                    if switch_event is not None and switch_event.boundary_sample != segment_start_sample:
                        logger.info(
                            "session_id=%s | component=Coordinator | event=switch_ignored | "
                            "reason=stale_segment | boundary_sample=%s | segment_start=%s | "
                            "boundary_seconds=%s | segment_start_seconds=%s",
                            session_state.session_id,
                            switch_event.boundary_sample,
                            segment_start_sample,
                            f"{(switch_event.boundary_sample / sample_clock.sample_rate):.3f}",
                            f"{segment_start_seconds:.3f}",
                        )
                        switch_event = None

                    if switch_event is None:
                        segment_language = session_state.latest_segment_language(segment_start_sample)
                        if (
                            segment_language is not None
                            and segment_language.language in session_state.languages
                            and segment_language.confidence >= language_switch_threshold
                            and segment_language.language != session_state.current_language
                        ):
                            switch_event = LanguageSwitchDetectedEvent(
                                session_id=session_state.session_id,
                                from_language=session_state.current_language,
                                to_language=segment_language.language,
                                confidence=segment_language.confidence,
                                window_seconds=segment_language.window_seconds,
                                window_label=segment_language.window_label,
                                boundary_sample=segment_start_sample,
                                detected_at_sample=boundary_sample,
                            )

                    if switch_event is not None and coordinator is not None and rollback_engine is not None:
                        asr_model, asr_stream, corrected = _apply_language_switch(
                            switch_event=switch_event,
                            session_state=session_state,
                            coordinator=coordinator,
                            rollback_engine=rollback_engine,
                            model_manager=model_manager,
                            fallback_models=components.asr_models,
                            sample_rate=sample_clock.sample_rate,
                            audio_end_sample=boundary_sample,
                            token_duration_tolerance=token_duration_tolerance,
                        )
                        if corrected is not None:
                            await websocket.send_json(corrected.model_dump())

                    tail_samples = round(tail_silence_seconds * sample_clock.sample_rate)
                    if tail_samples > 0:
                        try:
                            asr_stream.accept_samples(np.zeros(tail_samples, dtype=np.float32))
                            asr_stream.decode_available()
                        except Exception as exc:
                            logger.warning(
                                "session_id=%s | component=WebSocket | event=tail_injection_failed | error=%s",
                                session_id,
                                exc,
                            )

                    final_result = asr_stream.finish_stream()
                    tokens = _build_token_timestamps(
                        final_result,
                        offset_seconds=segment_start_seconds,
                        max_end_seconds=boundary_seconds,
                    )
                    if final_result.text.strip() or tokens:
                        timestamp = tokens[0].start if tokens else segment_start_seconds
                        message = TranscriptionMessage(
                            type="final",
                            language=session_state.current_language,
                            text=final_result.text,
                            timestamp=timestamp,
                            tokens=tokens,
                        )
                        await websocket.send_json(message.model_dump())
                        session_state.add_transcription(
                            text=final_result.text,
                            type="final",
                            language=session_state.current_language,
                            sample_start=session_state.segment_start_sample,
                            tokens=_to_sample_tokens(tokens, sample_rate=sample_clock.sample_rate),
                        )

                    session_state.reset_segment(boundary_sample)
                    if lid_scheduler is not None:
                        lid_scheduler.schedule_windows(session_state, boundary_sample=boundary_sample)
                    if session_state.segment_start_sample != boundary_sample:
                        raise ComponentError(
                            "Coordinator",
                            f"Segment reset failed: expected {boundary_sample}, "
                            f"got {session_state.segment_start_sample}",
                        )

                    try:
                        asr_stream = asr_model.create_stream()
                    except Exception as exc:
                        raise ComponentError(
                            "ASR",
                            f"ASR stream initialization failed: {exc}",
                        ) from exc
                    coordinator.replace_asr_stream(asr_stream)
                    logger.info(
                        "session_id=%s | component=WebSocket | event=segment_reset | "
                        "boundary=%s | boundary_seconds=%s | asr_stream_replaced=True",
                        session_id,
                        boundary_sample,
                        f"{boundary_seconds:.3f}",
                    )

                if result.boundaries:
                    continue

                pending_switch = session_state.pop_latest_language_switch_event()
                if pending_switch is not None:
                    if pending_switch.boundary_sample != session_state.segment_start_sample:
                        logger.info(
                            "session_id=%s | component=Coordinator | event=switch_ignored | "
                            "reason=stale_segment | boundary_sample=%s | segment_start=%s | "
                            "boundary_seconds=%s | segment_start_seconds=%s",
                            session_state.session_id,
                            pending_switch.boundary_sample,
                            session_state.segment_start_sample,
                            f"{(pending_switch.boundary_sample / sample_clock.sample_rate):.3f}",
                            f"{(session_state.segment_start_sample / sample_clock.sample_rate):.3f}",
                        )
                    else:
                        if coordinator is None or rollback_engine is None:
                            raise ComponentError(
                                "Coordinator",
                                "Switch handling unavailable (missing coordinator/rollback)",
                            )
                        asr_model, asr_stream, corrected = _apply_language_switch(
                            switch_event=pending_switch,
                            session_state=session_state,
                            coordinator=coordinator,
                            rollback_engine=rollback_engine,
                            model_manager=model_manager,
                            fallback_models=components.asr_models,
                            sample_rate=sample_clock.sample_rate,
                            audio_end_sample=session_state.sample_counter,
                            token_duration_tolerance=token_duration_tolerance,
                        )
                        if corrected is not None:
                            await websocket.send_json(corrected.model_dump())
                        continue

                if asr_result.text.strip() or asr_result.tokens:
                    segment_start_seconds = session_state.segment_start_sample / sample_clock.sample_rate
                    duration_seconds = session_state.sample_counter / sample_clock.sample_rate
                    tokens = _build_token_timestamps(
                        asr_result,
                        offset_seconds=segment_start_seconds,
                        max_end_seconds=duration_seconds + token_duration_tolerance,
                    )
                    timestamp = tokens[0].start if tokens else segment_start_seconds
                    message = TranscriptionMessage(
                        type="partial",
                        language=session_state.current_language,
                        text=asr_result.text,
                        timestamp=timestamp,
                        tokens=tokens,
                    )
                    await websocket.send_json(message.model_dump())
                    session_state.add_transcription(
                        text=asr_result.text,
                        type="partial",
                        language=session_state.current_language,
                        sample_start=session_state.segment_start_sample,
                        tokens=_to_sample_tokens(tokens, sample_rate=sample_clock.sample_rate),
                    )
                continue

            if message.get("text") is not None:
                text = message["text"]
                try:
                    finished = FinishedMessage.model_validate_json(text)
                except ValidationError:
                    await _send_error_and_close(
                        websocket,
                        code="INVALID_MESSAGE",
                        message="Invalid control message",
                        session_id=session_id,
                    )
                    return

                if finished.type == "finished":
                    if lid_scheduler is not None and session_state is not None:
                        await lid_scheduler.finalize_segment(
                            session_state,
                            segment_start_sample=session_state.segment_start_sample,
                            segment_end_sample=session_state.sample_counter,
                        )
                    if session_state is not None:
                        segment_start_seconds = session_state.segment_start_sample / sample_clock.sample_rate
                        end_seconds = session_state.sample_counter / sample_clock.sample_rate
                        tail_samples = round(tail_silence_seconds * sample_clock.sample_rate)
                        if tail_samples > 0:
                            try:
                                asr_stream.accept_samples(np.zeros(tail_samples, dtype=np.float32))
                                asr_stream.decode_available()
                            except Exception as exc:
                                logger.warning(
                                    "session_id=%s | component=WebSocket | "
                                    "event=tail_injection_failed_on_finish | error=%s",
                                    session_id,
                                    exc,
                                )

                        final_result = asr_stream.finish_stream()
                        tokens = _build_token_timestamps(
                            final_result,
                            offset_seconds=segment_start_seconds,
                            max_end_seconds=end_seconds,
                        )
                        if final_result.text.strip() or tokens:
                            timestamp = tokens[0].start if tokens else segment_start_seconds
                            message = TranscriptionMessage(
                                type="final",
                                language=session_state.current_language,
                                text=final_result.text,
                                timestamp=timestamp,
                                tokens=tokens,
                            )
                            await websocket.send_json(message.model_dump())
                            session_state.add_transcription(
                                text=final_result.text,
                                type="final",
                                language=session_state.current_language,
                                sample_start=session_state.segment_start_sample,
                                tokens=_to_sample_tokens(tokens, sample_rate=sample_clock.sample_rate),
                            )
                    logger.info(
                        "session_id=%s | component=WebSocket | event=session_finished",
                        session_id,
                    )
                    with suppress(Exception):
                        await websocket.close()
                    break

            if message.get("type") == "websocket.disconnect":
                break

    except ValidationError as exc:
        await _send_error_and_close(
            websocket,
            code="INVALID_CONFIG",
            message=_summarize_validation_error(exc, prefix="Invalid start message"),
            session_id=session_id,
        )
    except ConfigurationError as exc:
        await _send_error_and_close(
            websocket,
            code="INVALID_CONFIG",
            message=exc.message,
            session_id=session_id,
            unexpected=exc.__cause__ is not None,
        )
    except InvalidAudioError as exc:
        await _send_error_and_close(
            websocket,
            code="INVALID_AUDIO",
            message=exc.message,
            session_id=session_id,
            unexpected=exc.__cause__ is not None,
        )
    except ComponentError as exc:
        await _send_error_and_close(
            websocket,
            code="COMPONENT_FAILURE",
            message=f"{exc.component}: {exc.message}",
            session_id=session_id,
            unexpected=exc.__cause__ is not None,
        )
    except WebSocketDisconnect:
        logger.info(
            "session_id=%s | component=WebSocket | event=client_disconnected",
            session_id,
        )
    except Exception as exc:
        await _send_error_and_close(
            websocket,
            code="COMPONENT_FAILURE",
            message=str(exc),
            session_id=session_id,
            unexpected=True,
        )
    finally:
        if session_state is not None:
            with suppress(Exception):
                await session_state.cancel_all_lid_tasks()
        if coordinator is not None:
            with suppress(Exception):
                coordinator.reset()
        with suppress(Exception):
            await websocket.close()

        logger.info(
            "session_id=%s | component=WebSocket | event=cleanup_complete",
            session_id,
        )
