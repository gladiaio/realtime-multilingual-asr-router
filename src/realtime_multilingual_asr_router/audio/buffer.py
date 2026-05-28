from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Chunk:
    data: bytes
    samples: int


class AudioBuffer:
    """Ring buffer for audio chunks indexed by sample offsets."""

    _SAMPLE_WIDTH_BYTES = 4  # float32

    def __init__(self, retention_samples: int = 480_000, session_id: str = "") -> None:
        if retention_samples <= 0:
            raise ValueError("retention_samples must be greater than 0")
        self._retention_samples = retention_samples
        self._session_id = session_id
        self._chunks: dict[int, _Chunk] = {}
        self._segment_retention_armed = False
        self._segment_start_sample: int | None = None
        self._segment_horizon_samples: int | None = None

    def add_chunk(self, audio_data: bytes | np.ndarray, sample_offset: int) -> None:
        """
        Add audio chunk to buffer at specified sample offset.

        Handles overlapping chunks by preserving non-overlapping portions and keeping
        the most recent data. Automatically triggers cleanup of old chunks outside
        the retention window.

        Args:
            audio_data: Audio data as bytes (float32) or numpy array
            sample_offset: Sample position where chunk begins (non-negative)

        Raises:
            ValueError: If sample_offset is negative or audio_data is misaligned
            TypeError: If audio_data is not bytes or ndarray
        """
        if sample_offset < 0:
            raise ValueError("sample_offset must be non-negative")

        data, sample_count = self._normalize_audio(audio_data)
        if sample_count == 0:
            return

        new_start = sample_offset
        new_end = sample_offset + sample_count
        logger.debug(
            "session_id=%s | component=AudioBuffer | event=chunk_added | offset=%s | size=%s",
            self._session_id,
            sample_offset,
            len(data),
        )

        updated_chunks: dict[int, _Chunk] = {}
        for offset, chunk in self._chunks.items():
            old_start = offset
            old_end = offset + chunk.samples

            if old_end <= new_start or old_start >= new_end:
                updated_chunks[offset] = chunk
                continue

            if old_start < new_start:
                prefix_samples = new_start - old_start
                prefix_bytes = chunk.data[: prefix_samples * self._SAMPLE_WIDTH_BYTES]
                updated_chunks[old_start] = _Chunk(
                    data=prefix_bytes,
                    samples=prefix_samples,
                )

            if old_end > new_end:
                suffix_samples = old_end - new_end
                start_index = (new_end - old_start) * self._SAMPLE_WIDTH_BYTES
                suffix_bytes = chunk.data[start_index:]
                updated_chunks[new_end] = _Chunk(
                    data=suffix_bytes,
                    samples=suffix_samples,
                )

        updated_chunks[new_start] = _Chunk(data=data, samples=sample_count)
        self._chunks = updated_chunks

        removed = self._cleanup(new_start)
        if removed:
            logger.debug(
                "session_id=%s | component=AudioBuffer | event=cleanup_triggered | "
                "removed_count=%s | retention_samples=%s",
                self._session_id,
                removed,
                self._retention_samples,
            )

    def get_range(self, start_sample: int, end_sample: int) -> bytes:
        """
        Retrieve audio data for the specified sample range.

        Returns concatenated audio bytes from all chunks overlapping the range.
        Handles gaps in coverage by logging warnings but still returning available data.

        Args:
            start_sample: Starting sample position (inclusive, non-negative)
            end_sample: Ending sample position (exclusive, must be >= start_sample)

        Returns:
            Audio data as bytes (float32 format). Empty bytes if buffer is empty.

        Raises:
            ValueError: If sample range is invalid or completely outside buffer coverage
        """
        if start_sample < 0 or end_sample < start_sample:
            raise ValueError(f"Invalid sample range: [{start_sample}, {end_sample}]")
        self._validate_segment_contract(start_sample, end_sample)

        if not self._chunks:
            return b""

        segments: list[bytes] = []
        covered_end = start_sample
        gap_found = False

        for offset, chunk in sorted(self._chunks.items()):
            chunk_start = offset
            chunk_end = offset + chunk.samples

            if chunk_end <= start_sample:
                continue
            if chunk_start >= end_sample:
                break

            segment_start = max(start_sample, chunk_start)
            segment_end = min(end_sample, chunk_end)

            if segment_start > covered_end:
                gap_found = True

            start_index = (segment_start - chunk_start) * self._SAMPLE_WIDTH_BYTES
            end_index = (segment_end - chunk_start) * self._SAMPLE_WIDTH_BYTES
            segments.append(chunk.data[start_index:end_index])
            covered_end = max(covered_end, segment_end)

        if not segments:
            logger.warning(
                "session_id=%s | component=AudioBuffer | event=empty_range | start=%s | end=%s",
                self._session_id,
                start_sample,
                end_sample,
            )
            raise ValueError("Requested range is outside buffer")

        if covered_end < end_sample:
            gap_found = True

        result = b"".join(segments)
        if gap_found:
            logger.warning(
                "session_id=%s | component=AudioBuffer | event=partial_range | start=%s | end=%s | size=%s",
                self._session_id,
                start_sample,
                end_sample,
                len(result),
            )

        logger.debug(
            "session_id=%s | component=AudioBuffer | event=range_retrieved | start=%s | end=%s | size=%s",
            self._session_id,
            start_sample,
            end_sample,
            len(result),
        )
        return result

    def get_chunk_count(self) -> int:
        """
        Get the current number of chunks stored in the buffer.

        Useful for testing and monitoring memory usage patterns.

        Returns:
            Number of audio chunks currently in buffer
        """
        return len(self._chunks)

    def arm_segment_retention(self, *, segment_start_sample: int, horizon_samples: int) -> None:
        if segment_start_sample < 0:
            raise ValueError("segment_start_sample must be non-negative")
        if horizon_samples <= 0:
            raise ValueError("horizon_samples must be greater than 0")

        self._segment_retention_armed = True
        self._segment_start_sample = segment_start_sample
        self._segment_horizon_samples = horizon_samples
        self._prune_before(segment_start_sample)

    def release_segment_retention(self) -> None:
        self._segment_retention_armed = False
        self._segment_start_sample = None
        self._segment_horizon_samples = None

    def _normalize_audio(self, audio_data: bytes | np.ndarray) -> tuple[bytes, int]:
        if isinstance(audio_data, np.ndarray):
            if audio_data.size == 0:
                return b"", 0
            audio_float = np.asarray(audio_data, dtype=np.float32)
            return audio_float.tobytes(), int(audio_float.size)

        if isinstance(audio_data, (bytes, bytearray, memoryview)):
            data = bytes(audio_data)
            if not data:
                return b"", 0
            if len(data) % self._SAMPLE_WIDTH_BYTES != 0:
                raise ValueError("audio_data length must be aligned with float32 samples")
            return data, len(data) // self._SAMPLE_WIDTH_BYTES

        raise TypeError("audio_data must be bytes or numpy.ndarray")

    def _cleanup(self, current_offset: int) -> int:
        cutoff = current_offset - self._retention_samples
        if (
            self._segment_retention_armed
            and self._segment_start_sample is not None
            and self._segment_horizon_samples is not None
        ):
            segment_cutoff = max(
                current_offset - self._segment_horizon_samples,
                self._segment_start_sample,
            )
            cutoff = max(cutoff, segment_cutoff)

        if cutoff <= 0:
            return 0

        return self._prune_before(cutoff)

    def _prune_before(self, cutoff: int) -> int:
        removed = 0
        for offset in list(self._chunks.keys()):
            if offset < cutoff:
                del self._chunks[offset]
                removed += 1
        return removed

    def _validate_segment_contract(self, start_sample: int, end_sample: int) -> None:
        if (
            not self._segment_retention_armed
            or self._segment_start_sample is None
            or self._segment_horizon_samples is None
        ):
            return

        segment_end_sample = self._segment_start_sample + self._segment_horizon_samples
        if start_sample < self._segment_start_sample or end_sample > segment_end_sample:
            raise ValueError("Requested range is out-of-contract for active segment retention")
