import numpy as np
import pytest

from realtime_multilingual_asr_router.audio.buffer import AudioBuffer


def _chunk(samples: int, value: float) -> bytes:
    data = np.full(samples, value, dtype=np.float32)
    return data.tobytes()


def test_add_and_get_range_returns_concatenated_audio() -> None:
    buffer = AudioBuffer(retention_samples=48_000)

    buffer.add_chunk(_chunk(16_000, 0.1), sample_offset=0)
    buffer.add_chunk(_chunk(16_000, 0.2), sample_offset=16_000)
    buffer.add_chunk(_chunk(16_000, 0.3), sample_offset=32_000)

    expected = np.concatenate(
        [
            np.full(16_000, 0.1, dtype=np.float32),
            np.full(16_000, 0.2, dtype=np.float32),
            np.full(16_000, 0.3, dtype=np.float32),
        ]
    ).tobytes()

    result = buffer.get_range(0, 48_000)
    assert result == expected


def test_cleanup_evicts_chunks_outside_retention_window() -> None:
    buffer = AudioBuffer(retention_samples=32_000)

    buffer.add_chunk(_chunk(16_000, 0.1), sample_offset=0)
    buffer.add_chunk(_chunk(16_000, 0.2), sample_offset=16_000)
    buffer.add_chunk(_chunk(16_000, 0.3), sample_offset=32_000)
    buffer.add_chunk(_chunk(16_000, 0.4), sample_offset=48_000)

    with pytest.raises(ValueError, match="outside buffer"):
        buffer.get_range(0, 16_000)

    expected = np.concatenate(
        [
            np.full(16_000, 0.2, dtype=np.float32),
            np.full(16_000, 0.3, dtype=np.float32),
            np.full(16_000, 0.4, dtype=np.float32),
        ]
    ).tobytes()
    assert buffer.get_range(16_000, 64_000) == expected


def test_overlapping_chunks_keep_most_recent_audio() -> None:
    buffer = AudioBuffer(retention_samples=48_000)

    buffer.add_chunk(_chunk(16_000, 1.0), sample_offset=0)
    buffer.add_chunk(_chunk(16_000, 2.0), sample_offset=8_000)

    expected = np.concatenate(
        [
            np.full(8_000, 1.0, dtype=np.float32),
            np.full(16_000, 2.0, dtype=np.float32),
        ]
    ).tobytes()
    assert buffer.get_range(0, 24_000) == expected


def test_partial_range_returns_available_audio() -> None:
    buffer = AudioBuffer(retention_samples=48_000)

    buffer.add_chunk(_chunk(16_000, 0.1), sample_offset=0)
    buffer.add_chunk(_chunk(16_000, 0.2), sample_offset=32_000)

    expected = np.concatenate(
        [
            np.full(16_000, 0.1, dtype=np.float32),
            np.full(16_000, 0.2, dtype=np.float32),
        ]
    ).tobytes()
    assert buffer.get_range(0, 48_000) == expected


def test_edge_cases_empty_and_invalid_ranges() -> None:
    buffer = AudioBuffer(retention_samples=16_000)

    assert buffer.get_range(0, 16_000) == b""

    with pytest.raises(ValueError, match="Invalid sample range"):
        buffer.get_range(-1, 0)
    with pytest.raises(ValueError, match="Invalid sample range"):
        buffer.get_range(10, 0)

    with pytest.raises(ValueError, match="sample_offset"):
        buffer.add_chunk(_chunk(16_000, 0.1), sample_offset=-1)

    with pytest.raises(ValueError, match="aligned with float32"):
        buffer.add_chunk(b"\x00\x01", sample_offset=0)


def test_ring_buffer_memory_is_bounded() -> None:
    buffer = AudioBuffer(retention_samples=32_000)

    chunk = _chunk(4_000, 0.1)
    for i in range(20):
        buffer.add_chunk(chunk, sample_offset=i * 4_000)

    # At most 8 chunks fit in 32_000 samples; allow 1 extra for boundary overlap.
    assert buffer.get_chunk_count() <= 9


def test_segment_retention_contract_rejects_out_of_horizon_requests() -> None:
    buffer = AudioBuffer(retention_samples=160_000)
    buffer.arm_segment_retention(segment_start_sample=16_000, horizon_samples=32_000)

    buffer.add_chunk(_chunk(16_000, 0.1), sample_offset=16_000)
    buffer.add_chunk(_chunk(16_000, 0.2), sample_offset=32_000)

    # In-contract request (within [16000, 48000]) succeeds.
    in_contract = buffer.get_range(16_000, 48_000)
    assert len(in_contract) == 32_000 * 4

    with pytest.raises(ValueError, match="out-of-contract"):
        buffer.get_range(16_000, 48_001)


def test_segment_retention_release_disables_contract_checks() -> None:
    buffer = AudioBuffer(retention_samples=160_000)
    buffer.arm_segment_retention(segment_start_sample=0, horizon_samples=16_000)
    buffer.add_chunk(_chunk(16_000, 0.1), sample_offset=0)
    buffer.release_segment_retention()

    # Once released, horizon checks should no longer apply.
    assert buffer.get_range(0, 16_000) == _chunk(16_000, 0.1)
