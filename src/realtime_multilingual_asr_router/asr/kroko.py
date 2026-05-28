from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
import sherpa_onnx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WordTimestamp:
    text: str
    start_sample: int
    end_sample: int


@dataclass(frozen=True)
class ASRResult:
    text: str
    words: list[WordTimestamp]


@dataclass(frozen=True)
class ASRStreamResult:
    text: str
    tokens: list[str]
    timestamps: list[float]
    is_final: bool


class KrokoASRStream:
    """Session-scoped streaming state for Kroko ASR."""

    def __init__(
        self,
        recognizer: sherpa_onnx.OnlineRecognizer,
        *,
        sample_rate: int,
        lock: Lock,
    ) -> None:
        self._recognizer = recognizer
        self._stream = recognizer.create_stream()
        self._sample_rate = sample_rate
        self._lock = lock
        self.last_latency_ms: float | None = None

    def accept_samples(self, audio: np.ndarray) -> None:
        audio_array = np.asarray(audio, dtype=np.float32)
        if audio_array.ndim != 1:
            raise ValueError("audio must be a 1D mono float32 array")
        if audio_array.size == 0:
            return
        self._stream.accept_waveform(self._sample_rate, audio_array)

    def decode_available(self) -> None:
        start_time = time.monotonic()
        with self._lock:
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
        self.last_latency_ms = (time.monotonic() - start_time) * 1000

    def get_result(self) -> ASRStreamResult:
        result_data = self.get_result_data()
        text = str(result_data.get("text", ""))
        tokens = _normalize_tokens(result_data.get("tokens"))
        timestamps = _normalize_timestamps(result_data.get("timestamps"))
        is_final = bool(result_data.get("is_final", False))
        return ASRStreamResult(text=text, tokens=tokens, timestamps=timestamps, is_final=is_final)

    def get_result_data(self) -> Mapping[str, object]:
        with self._lock:
            result_json = self._recognizer.get_result_as_json_string(self._stream)
        return json.loads(result_json) if result_json else {}

    def finish_stream(self) -> ASRStreamResult:
        if hasattr(self._stream, "input_finished"):
            self._stream.input_finished()
        self.decode_available()
        return self.get_result()


class KrokoASR:
    """Streaming-friendly Kroko ASR wrapper using Sherpa-ONNX transducer."""

    def __init__(
        self,
        model_dir: Path,
        sample_rate: int = 16000,
        *,
        num_threads: int = 1,
        provider: str = "cpu",
    ) -> None:
        if sample_rate != 16000:
            raise ValueError("sample_rate must be 16000 for KrokoASR")

        self.sample_rate = sample_rate
        self.model_dir = Path(model_dir)
        self.last_latency_ms: float | None = None
        self._stream: KrokoASRStream | None = None
        self._recognizer_lock = Lock()

        logger.info(f"Initializing KrokoASR from {model_dir}")
        encoder_path, decoder_path, joiner_path, tokens_path = _validate_model_files(self.model_dir)

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens_path),
            encoder=str(encoder_path),
            decoder=str(decoder_path),
            joiner=str(joiner_path),
            num_threads=num_threads,
            sample_rate=sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
            max_active_paths=4,
            provider=provider,
            hotwords_file="",
            hotwords_score=1.5,
            blank_penalty=0.0,
        )
        logger.info("KrokoASR initialized successfully")

    def transcribe(self, audio: np.ndarray) -> ASRResult:
        """Transcribe audio in one shot (convenience method for batch processing).

        Args:
            audio: 1D mono float32 array of PCM samples in ~[-1, 1] range

        Returns:
            ASRResult with full transcription text and word-level timestamps
        """
        start_time = time.monotonic()
        audio_array = np.asarray(audio, dtype=np.float32)
        if audio_array.ndim != 1:
            raise ValueError("audio must be a 1D mono float32 array")
        if audio_array.size == 0:
            self.last_latency_ms = 0.0
            return ASRResult(text="", words=[])

        stream = self.create_stream()
        stream.accept_samples(audio_array)
        stream.finish_stream()
        result_data = stream.get_result_data()
        self.last_latency_ms = (time.monotonic() - start_time) * 1000
        logger.debug(f"Transcription completed in {self.last_latency_ms:.2f}ms")
        return ASRResult(
            text=str(result_data.get("text", "")),
            words=_extract_word_timestamps(result_data, self.sample_rate),
        )

    def create_stream(self) -> KrokoASRStream:
        """Create a new session-scoped streaming state."""
        return KrokoASRStream(
            self._recognizer,
            sample_rate=self.sample_rate,
            lock=self._recognizer_lock,
        )

    def start_stream(self) -> None:
        """Initialize a new streaming session.

        Creates a fresh Sherpa-ONNX stream for incremental audio processing.
        Call this before feeding audio chunks with accept_audio().
        """
        self._stream = self.create_stream()
        logger.debug("New ASR stream started")

    def accept_audio(self, audio: np.ndarray) -> None:
        """Feed audio chunk to the active stream.

        Args:
            audio: 1D mono float32 array of PCM samples

        Raises:
            ValueError: If audio is not 1D mono float32
            RuntimeError: If no stream is active (call start_stream first)
        """
        if self._stream is None:
            self.start_stream()

        audio_array = np.asarray(audio, dtype=np.float32)
        if audio_array.ndim != 1:
            raise ValueError("audio must be a 1D mono float32 array")
        if audio_array.size == 0:
            return

        self._stream.accept_samples(audio_array)

    def decode_available(self) -> None:
        """Process accumulated audio through the decoder.

        Runs the recognition decoder on buffered audio until no more
        data is ready for processing. Updates last_latency_ms with decode time.

        Raises:
            RuntimeError: If no stream is active
        """
        stream = self._get_active_stream()
        stream.decode_available()
        self.last_latency_ms = stream.last_latency_ms

    def get_result(self) -> ASRResult:
        """Get current transcription result (partial or final).

        Returns the accumulated transcription with word-level timestamps.
        Can be called multiple times during streaming to get partial results.

        Returns:
            ASRResult with text and word timestamps in sample counts

        Raises:
            RuntimeError: If no stream is active
        """
        stream = self._get_active_stream()
        result_data = stream.get_result_data()
        text = str(result_data.get("text", ""))
        words = _extract_word_timestamps(result_data, self.sample_rate)
        return ASRResult(text=text, words=words)

    def finish_stream(self) -> ASRResult:
        """Finalize stream and return final transcription.

        Signals end of audio input, runs final decoding, and returns
        the complete transcription result.

        Returns:
            Final ASRResult with complete transcription

        Raises:
            RuntimeError: If no stream is active
        """
        stream = self._get_active_stream()
        stream.finish_stream()
        self.last_latency_ms = stream.last_latency_ms
        result_data = stream.get_result_data()
        return ASRResult(
            text=str(result_data.get("text", "")),
            words=_extract_word_timestamps(result_data, self.sample_rate),
        )

    def reset(self) -> None:
        """Reset internal stream state.

        Discards the current stream (if any) to prepare for a new
        transcription session. Call this between transcriptions.
        """
        self._stream = None

    def _get_active_stream(self) -> KrokoASRStream:
        """Get the active stream or raise if none exists."""
        if self._stream is None:
            raise RuntimeError("No active stream. Call start_stream() first.")
        return self._stream


def _validate_model_files(model_dir: Path) -> tuple[Path, Path, Path, Path]:
    required = ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]
    missing: list[str] = []
    paths: dict[str, Path] = {}

    for filename in required:
        path = model_dir / filename
        if not path.exists():
            missing.append(filename)
        else:
            paths[filename] = path

    if missing:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(f"Missing Kroko ASR model files in {model_dir}: {missing_list}")

    return (
        paths["encoder.onnx"],
        paths["decoder.onnx"],
        paths["joiner.onnx"],
        paths["tokens.txt"],
    )


def _extract_word_timestamps(result: Mapping[str, object], sample_rate: int) -> list[WordTimestamp]:
    words = _extract_word_level_timestamps(result, sample_rate)
    if words:
        return _ensure_monotonic(words)

    tokens = result.get("tokens")
    timestamps = result.get("timestamps")
    if isinstance(tokens, Sequence) and isinstance(timestamps, Sequence) and len(tokens) == len(timestamps):
        words = _group_tokens_into_words(tokens, timestamps, sample_rate)
        return _ensure_monotonic(words)

    return []


def _extract_word_level_timestamps(result: Mapping[str, object], sample_rate: int) -> list[WordTimestamp]:
    words = result.get("words")
    if not isinstance(words, Sequence):
        return []

    word_timestamps = result.get("word_timestamps")
    timestamps = word_timestamps if word_timestamps is not None else result.get("timestamps")
    if not isinstance(timestamps, Sequence) or len(words) != len(timestamps):
        return []

    extracted: list[WordTimestamp] = []
    for index, (word, timestamp) in enumerate(zip(words, timestamps, strict=True)):
        word_text = str(word).strip()
        if not word_text:
            continue

        start_seconds, end_seconds = _normalize_timestamp_pair(
            timestamp,
            timestamps[index + 1] if index + 1 < len(timestamps) else timestamp,
        )
        start_sample = _seconds_to_samples(start_seconds, sample_rate)
        end_sample = _seconds_to_samples(end_seconds, sample_rate)
        extracted.append(WordTimestamp(text=word_text, start_sample=start_sample, end_sample=end_sample))

    return extracted


def _group_tokens_into_words(
    tokens: Sequence[object], timestamps: Sequence[object], sample_rate: int
) -> list[WordTimestamp]:
    extracted: list[WordTimestamp] = []
    current_word: list[str] = []
    word_start: float | None = None
    last_timestamp: float | None = None

    for token, timestamp in zip(tokens, timestamps, strict=True):
        token_text = str(token)
        if token_text == "":
            continue

        boundary = token_text.startswith(("▁", " "))
        token_clean = token_text.lstrip("▁ ")

        if boundary and current_word:
            extracted.append(_build_word_timestamp("".join(current_word), word_start, last_timestamp, sample_rate))
            current_word = []
            word_start = None

        if token_clean == "":
            last_timestamp = _coerce_float(timestamp)
            continue

        if not current_word:
            word_start = _coerce_float(timestamp)
        current_word.append(token_clean)
        last_timestamp = _coerce_float(timestamp)

    if current_word:
        extracted.append(_build_word_timestamp("".join(current_word), word_start, last_timestamp, sample_rate))

    return extracted


def _build_word_timestamp(text: str, start: float | None, end: float | None, sample_rate: int) -> WordTimestamp:
    start_seconds = start if start is not None else 0.0
    end_seconds = end if end is not None else start_seconds
    start_sample = _seconds_to_samples(start_seconds, sample_rate)
    end_sample = _seconds_to_samples(end_seconds, sample_rate)
    return WordTimestamp(text=text, start_sample=start_sample, end_sample=end_sample)


def _normalize_timestamp_pair(current: object, fallback_end: object) -> tuple[float, float]:
    if isinstance(current, (list, tuple)) and len(current) >= 2:
        start = _coerce_float(current[0])
        end = _coerce_float(current[1])
        return start, end
    start = _coerce_float(current)
    end = _coerce_float(fallback_end)
    return start, end


def _seconds_to_samples(seconds: float, sample_rate: int) -> int:
    return int(round(seconds * sample_rate))


def _coerce_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _ensure_monotonic(words: Iterable[WordTimestamp]) -> list[WordTimestamp]:
    adjusted: list[WordTimestamp] = []
    previous_end = 0
    for word in words:
        start_sample = max(word.start_sample, previous_end)
        end_sample = max(word.end_sample, start_sample)
        adjusted.append(WordTimestamp(text=word.text, start_sample=start_sample, end_sample=end_sample))
        previous_end = end_sample
    return adjusted


def _normalize_tokens(tokens: object) -> list[str]:
    if not isinstance(tokens, Sequence):
        return []
    normalized: list[str] = []
    for token in tokens:
        text = str(token)
        if text == "":
            continue
        normalized.append(text)
    return normalized


def _normalize_timestamps(timestamps: object) -> list[float]:
    if not isinstance(timestamps, Sequence):
        return []
    return [_coerce_float(value) for value in timestamps]
