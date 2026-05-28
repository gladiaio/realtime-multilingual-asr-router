from __future__ import annotations

import logging
from dataclasses import dataclass

from realtime_multilingual_asr_router.coordinator.state import SessionState, TranscriptionChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RollbackResult:
    boundary_sample: int
    removed_end_sample: int
    removed_token_count: int
    removed_chunk_count: int


class RollbackEngine:
    """Rollback engine that deletes in-progress transcription words by sample timestamp range.

    Enables clean removal of incorrect transcription from the wrong language model
    at VAD boundaries before re-inference with the correct model.
    """

    def rollback(self, session_state: SessionState, vad_boundary_sample: int) -> RollbackResult:
        """Delete all in-progress transcription state at or after a VAD boundary sample.

        Removes all transcription chunks whose sample_start >= vad_boundary_sample,
        preserving finalized segments before the boundary. Operation is atomic.

        Args:
            session_state: Session containing transcription buffer to modify
            vad_boundary_sample: Sample boundary (non-negative) - chunks at/after are removed

        Returns:
            RollbackResult with removed token/chunk counts and sample range

        Raises:
            ValueError: If vad_boundary_sample is negative
        """
        if vad_boundary_sample < 0:
            raise ValueError("vad_boundary_sample must be non-negative")

        kept_chunks: list[TranscriptionChunk] = []
        removed_chunks: list[TranscriptionChunk] = []
        for chunk in session_state.transcription_buffer:
            if chunk.sample_start >= vad_boundary_sample:
                removed_chunks.append(chunk)
            else:
                kept_chunks.append(chunk)

        removed_token_count = sum(len(chunk.tokens) for chunk in removed_chunks)
        removed_chunk_count = len(removed_chunks)
        removed_end_sample = (
            max(chunk.sample_end for chunk in removed_chunks) if removed_chunks else vad_boundary_sample
        )

        session_state.transcription_buffer = kept_chunks

        boundary_seconds = session_state.sample_clock.samples_to_seconds(vad_boundary_sample)
        removed_end_seconds = session_state.sample_clock.samples_to_seconds(removed_end_sample)
        logger.info(
            f"session_id={session_state.session_id} | component=Rollback | event=words_deleted | "
            f"count={removed_token_count} | sample_range={vad_boundary_sample}-{removed_end_sample} | "
            f"start_seconds={boundary_seconds:.3f} | end_seconds={removed_end_seconds:.3f}"
        )

        return RollbackResult(
            boundary_sample=vad_boundary_sample,
            removed_end_sample=removed_end_sample,
            removed_token_count=removed_token_count,
            removed_chunk_count=removed_chunk_count,
        )
