from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.coordinator.state import SessionState


class VADStream(Protocol):
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]: ...

    def reset(self) -> None: ...


class ASRStream(Protocol):
    def accept_samples(self, audio: np.ndarray) -> None: ...

    def decode_available(self) -> None: ...

    def get_result(self) -> ASRStreamResult: ...

    def finish_stream(self) -> ASRStreamResult: ...


@dataclass(frozen=True)
class CoordinatorResult:
    boundaries: list[int]
    asr_result: ASRStreamResult


logger = logging.getLogger(__name__)


class Coordinator:
    """Session-scoped coordinator for audio ingestion and VAD boundary detection."""

    def __init__(
        self,
        session_state: SessionState,
        *,
        vad_stream: VADStream,
        asr_stream: ASRStream,
        sample_rate: int = 16000,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be greater than 0")
        if session_state.sample_clock.sample_rate != sample_rate:
            raise ValueError("sample_rate must match session sample clock rate")

        self._session_state = session_state
        self._vad_stream = vad_stream
        self._asr_stream = asr_stream
        self._sample_rate = sample_rate
        self._last_asr_text = ""

    def process_audio_bytes(self, audio_bytes: bytes) -> CoordinatorResult:
        if not isinstance(audio_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("audio_bytes must be bytes-like")
        audio_bytes = bytes(audio_bytes)
        if not audio_bytes:
            return CoordinatorResult(boundaries=[], asr_result=self._asr_stream.get_result())
        if len(audio_bytes) % 4 != 0:
            raise ValueError("audio_bytes must be float32-aligned (len % 4 == 0)")

        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("audio_bytes must decode to a 1D float32 array")
        if audio.size == 0:
            return CoordinatorResult(boundaries=[], asr_result=self._asr_stream.get_result())

        sample_offset = self._session_state.sample_clock.sample_count
        self._session_state.sample_clock.advance(audio.size)
        self._session_state.audio_buffer.add_chunk(audio_bytes, sample_offset=sample_offset)

        boundaries = self._vad_stream.process_samples(audio, start_sample=sample_offset)
        for boundary in boundaries:
            logger.info(
                "session_id=%s | component=VAD | event=pause_detected | sample=%s",
                self._session_state.session_id,
                boundary,
            )

        self._asr_stream.accept_samples(audio)
        self._asr_stream.decode_available()
        asr_result = self._asr_stream.get_result()

        if asr_result.text.strip() and asr_result.text != self._last_asr_text:
            latency_ms = getattr(self._asr_stream, "last_latency_ms", None)
            latency_value = int(round(latency_ms)) if isinstance(latency_ms, (int, float)) else 0
            logger.info(
                "session_id=%s | component=ASR | event=partial_transcription | "
                "text_len=%s | tokens_count=%s | latency_ms=%s",
                self._session_state.session_id,
                len(asr_result.text),
                len(asr_result.tokens),
                latency_value,
            )
            self._last_asr_text = asr_result.text

        return CoordinatorResult(boundaries=boundaries, asr_result=asr_result)

    def reset(self) -> None:
        reset = getattr(self._vad_stream, "reset", None)
        if callable(reset):
            reset()

    def replace_asr_stream(self, asr_stream: ASRStream) -> None:
        self._asr_stream = asr_stream
        self._last_asr_text = ""
