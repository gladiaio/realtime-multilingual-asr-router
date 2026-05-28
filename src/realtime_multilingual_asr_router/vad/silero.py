from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from silero_vad import VADIterator
from silero_vad.utils_vad import OnnxWrapper

from realtime_multilingual_asr_router.config import get_settings


class SileroVAD:
    """Streaming-friendly wrapper around silero-vad for pause boundary detection."""

    def __init__(
        self,
        model_path: Path,
        sample_rate: int = 16000,
        *,
        providers: list[str] | None = None,
    ) -> None:
        settings = get_settings()
        if sample_rate != 16000:
            raise ValueError("sample_rate must be 16000 for SileroVAD")

        self.sample_rate = sample_rate
        self.model_path = Path(model_path)
        self.providers = providers

        self._default_min_silence_duration_ms = int(settings.vad_silence_duration * 1000)
        self._default_speech_pad_ms = int(settings.vad_speech_pad_ms)
        self._window_size_samples = 512  # sampling rate is always 16000, so 512 samples

    def create_stream(self, *, vad_silence_duration: float | None = None) -> SileroVADStream:
        min_silence_duration_ms = self._default_min_silence_duration_ms
        if vad_silence_duration is not None:
            min_silence_duration_ms = int(float(vad_silence_duration) * 1000)
        return SileroVADStream(
            model_path=self.model_path,
            sample_rate=self.sample_rate,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=self._default_speech_pad_ms,
            window_size_samples=self._window_size_samples,
        )

    def _create_iterator(self, *, min_silence_duration_ms: int) -> VADIterator:
        model = OnnxWrapper(str(self.model_path), force_onnx_cpu=True)
        return VADIterator(
            model,
            sampling_rate=self.sample_rate,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=self._default_speech_pad_ms,
        )

    def process(self, audio: np.ndarray, *, start_sample: int = 0) -> list[int]:
        if start_sample < 0:
            raise ValueError("start_sample must be non-negative")

        audio_array = np.asarray(audio, dtype=np.float32)
        if audio_array.ndim != 1:
            raise ValueError("audio must be a 1D mono float32 array")

        vad_iterator = self._create_iterator(min_silence_duration_ms=self._default_min_silence_duration_ms)
        boundaries: list[int] = []
        for chunk in _iter_chunks(audio_array, self._window_size_samples):
            events = vad_iterator(chunk, return_seconds=False)
            for event in _normalize_events(events):
                if "end" in event:
                    boundary = int(event["end"]) + start_sample
                    if not boundaries or boundary != boundaries[-1]:
                        boundaries.append(boundary)

        return boundaries

    def reset(self) -> None:
        return None


class SileroVADStream:
    """Session-scoped streaming processor without per-chunk padding."""

    def __init__(
        self,
        *,
        model_path: Path,
        sample_rate: int,
        min_silence_duration_ms: int,
        speech_pad_ms: int,
        window_size_samples: int = 512,
    ) -> None:
        if min_silence_duration_ms < 0:
            raise ValueError("min_silence_duration_ms must be non-negative")
        if speech_pad_ms < 0:
            raise ValueError("speech_pad_ms must be non-negative")
        model = OnnxWrapper(str(model_path), force_onnx_cpu=True)
        self._vad_iterator = VADIterator(
            model,
            sampling_rate=sample_rate,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )
        self._window_size_samples = window_size_samples
        self._remainder = np.zeros(0, dtype=np.float32)
        self._last_boundary: int | None = None
        self._ingested_samples = 0

    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        if start_sample < 0:
            raise ValueError("start_sample must be non-negative")
        audio_array = np.asarray(audio, dtype=np.float32)
        if audio_array.ndim != 1:
            raise ValueError("audio must be a 1D mono float32 array")
        if audio_array.size == 0:
            return []
        if start_sample != self._ingested_samples:
            raise ValueError("start_sample must match ingested sample count")

        self._ingested_samples = start_sample + audio_array.size
        if self._remainder.size:
            audio_array = np.concatenate([self._remainder, audio_array])

        full_windows = audio_array.size // self._window_size_samples
        if full_windows == 0:
            self._remainder = audio_array
            return []

        process_samples = audio_array[: full_windows * self._window_size_samples]
        self._remainder = audio_array[full_windows * self._window_size_samples :]

        boundaries: list[int] = []
        for idx in range(full_windows):
            start = idx * self._window_size_samples
            end = start + self._window_size_samples
            chunk = process_samples[start:end]
            events = self._vad_iterator(chunk, return_seconds=False)
            for event in _normalize_events(events):
                if "end" in event:
                    boundary = int(event["end"])
                    if self._last_boundary is None or boundary > self._last_boundary:
                        boundaries.append(boundary)
                        self._last_boundary = boundary

        return boundaries

    def reset(self) -> None:
        self._vad_iterator.reset_states()
        self._remainder = np.zeros(0, dtype=np.float32)
        self._last_boundary = None
        self._ingested_samples = 0


def _iter_chunks(audio: np.ndarray, window_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(audio), window_size):
        chunk = audio[start : start + window_size]
        if not len(chunk):
            continue
        if len(chunk) < window_size:
            padding = np.zeros(window_size - len(chunk), dtype=audio.dtype)
            chunk = np.concatenate([chunk, padding])
        yield chunk


def _normalize_events(events: object) -> list[dict[str, int]]:
    if events is None:
        return []
    if isinstance(events, dict):
        return [events]  # type: ignore[return-value]
    if isinstance(events, list):
        return events  # type: ignore[return-value]
    if hasattr(events, "__iter__"):
        return list(events)  # type: ignore[arg-type]
    return []
