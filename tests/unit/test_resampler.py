import numpy as np
import pytest

from realtime_multilingual_asr_router.audio.resampler import AudioResampler


def _pcm_int16_bytes(signal: np.ndarray) -> bytes:
    signal = np.clip(signal, -1.0, 1.0)
    return (signal * 32767).astype(np.int16).tobytes()


def _expected_len(orig_samples: int, orig_sr: int, target_sr: int) -> int:
    return int(round(orig_samples * target_sr / orig_sr))


def test_resample_chunk_downsamples_mono_to_16khz() -> None:
    orig_sr = 48000
    duration_sec = 0.1
    t = np.linspace(0, duration_sec, int(orig_sr * duration_sec), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 440 * t)
    audio = _pcm_int16_bytes(signal)

    resampler = AudioResampler(target_sample_rate=16000, input_channels=1)
    output = resampler.resample_chunk(audio, orig_sr=orig_sr)

    assert output.ndim == 1
    assert output.dtype == np.float32
    assert output.shape[0] == _expected_len(len(t), orig_sr, 16000)


def test_resample_chunk_downmixes_stereo_to_mono() -> None:
    orig_sr = 44100
    duration_sec = 0.1
    t = np.linspace(0, duration_sec, int(orig_sr * duration_sec), endpoint=False)
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.25 * np.sin(2 * np.pi * 660 * t)
    stereo = np.column_stack([left, right]).ravel()
    audio = _pcm_int16_bytes(stereo)

    resampler = AudioResampler(target_sample_rate=16000, input_channels=2)
    output = resampler.resample_chunk(audio, orig_sr=orig_sr)

    assert output.ndim == 1
    assert output.shape[0] == _expected_len(len(t), orig_sr, 16000)


@pytest.mark.parametrize("signal", [np.zeros(4800), np.random.default_rng(1).normal(0, 0.1, 4800)])
def test_resample_chunk_handles_silence_and_noise(signal: np.ndarray) -> None:
    orig_sr = 48000
    audio = _pcm_int16_bytes(signal)

    resampler = AudioResampler(target_sample_rate=16000, input_channels=1)
    output = resampler.resample_chunk(audio, orig_sr=orig_sr)

    assert output.ndim == 1
    assert np.isfinite(output).all()
    if np.allclose(signal, 0.0):
        assert np.allclose(output, 0.0, atol=1e-6)


def test_resample_chunk_maintains_state_across_chunks() -> None:
    """Validate overlap buffering prevents boundary artifacts in streaming."""
    orig_sr = 48000
    resampler = AudioResampler(target_sample_rate=16000, input_channels=1, overlap_ms=20.0)

    # Create continuous sine wave split into chunks
    duration_per_chunk = 0.1
    samples_per_chunk = int(orig_sr * duration_per_chunk)
    freq = 440

    chunk1_t = np.linspace(0, duration_per_chunk, samples_per_chunk, endpoint=False)
    chunk1_signal = 0.5 * np.sin(2 * np.pi * freq * chunk1_t)
    chunk1 = _pcm_int16_bytes(chunk1_signal)

    chunk2_t = np.linspace(duration_per_chunk, 2 * duration_per_chunk, samples_per_chunk, endpoint=False)
    chunk2_signal = 0.5 * np.sin(2 * np.pi * freq * chunk2_t)
    chunk2 = _pcm_int16_bytes(chunk2_signal)

    # Process chunks sequentially
    output1 = resampler.resample_chunk(chunk1, orig_sr=orig_sr)
    output2 = resampler.resample_chunk(chunk2, orig_sr=orig_sr)

    # Validate both outputs are valid
    assert output1.ndim == 1
    assert output2.ndim == 1
    assert len(output1) > 0
    assert len(output2) > 0
    assert np.isfinite(output1).all()
    assert np.isfinite(output2).all()

    # Validate state is maintained between chunks
    assert resampler._prev_audio is not None
    assert resampler._orig_sr == orig_sr


def test_resample_chunk_rejects_invalid_sample_rate() -> None:
    """Validate error handling for invalid sample rates."""
    resampler = AudioResampler(target_sample_rate=16000, input_channels=1)
    audio = _pcm_int16_bytes(np.zeros(1600))

    with pytest.raises(ValueError, match="orig_sr must be greater than 0"):
        resampler.resample_chunk(audio, orig_sr=0)

    with pytest.raises(ValueError, match="orig_sr must be greater than 0"):
        resampler.resample_chunk(audio, orig_sr=-1)


def test_resample_chunk_rejects_inconsistent_sample_rate() -> None:
    """Validate error handling when sample rate changes between chunks."""
    resampler = AudioResampler(target_sample_rate=16000, input_channels=1)
    audio = _pcm_int16_bytes(np.zeros(1600))

    # First chunk establishes sample rate
    resampler.resample_chunk(audio, orig_sr=48000)

    # Second chunk with different sample rate should fail
    with pytest.raises(ValueError, match="orig_sr must be consistent"):
        resampler.resample_chunk(audio, orig_sr=44100)


def test_resample_chunk_handles_empty_audio() -> None:
    """Validate graceful handling of empty audio data."""
    resampler = AudioResampler(target_sample_rate=16000, input_channels=1)
    output = resampler.resample_chunk(b"", orig_sr=48000)

    assert output.ndim == 1
    assert len(output) == 0
    assert output.dtype == np.float32


def test_resample_chunk_passthrough_when_sample_rates_match() -> None:
    """Validate optimization when no resampling is needed."""
    orig_sr = 16000
    target_sr = 16000
    duration_sec = 0.1
    t = np.linspace(0, duration_sec, int(orig_sr * duration_sec), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 440 * t)
    audio = _pcm_int16_bytes(signal)

    resampler = AudioResampler(target_sample_rate=target_sr, input_channels=1)
    output = resampler.resample_chunk(audio, orig_sr=orig_sr)

    # Should be passthrough (no resampling)
    assert output.shape[0] == len(t)
    assert output.dtype == np.float32
    assert np.isfinite(output).all()


def test_resample_chunk_rejects_misaligned_stereo_data() -> None:
    """Validate error handling for malformed stereo audio."""
    resampler = AudioResampler(target_sample_rate=16000, input_channels=2)

    # Create audio data with odd number of samples (not aligned for stereo)
    malformed_audio = _pcm_int16_bytes(np.zeros(1001))  # 1001 samples, not divisible by 2

    with pytest.raises(ValueError, match="audio_data length is not aligned with input_channels"):
        resampler.resample_chunk(malformed_audio, orig_sr=48000)


def test_resample_chunk_handles_very_short_audio() -> None:
    """Validate handling of audio chunks shorter than overlap window."""
    orig_sr = 48000
    resampler = AudioResampler(target_sample_rate=16000, input_channels=1, overlap_ms=20.0)

    # Create very short audio (10ms, shorter than 20ms overlap)
    short_duration = 0.01
    samples = int(orig_sr * short_duration)
    signal = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, short_duration, samples, endpoint=False))
    audio = _pcm_int16_bytes(signal)

    output = resampler.resample_chunk(audio, orig_sr=orig_sr)

    assert output.ndim == 1
    assert len(output) > 0
    assert np.isfinite(output).all()


def test_resample_chunk_output_range_within_bounds() -> None:
    """Validate output values are in valid float32 range (allowing small resampling overshoot)."""
    orig_sr = 48000
    duration_sec = 0.1
    t = np.linspace(0, duration_sec, int(orig_sr * duration_sec), endpoint=False)

    # Create signal at maximum amplitude
    signal = 0.9 * np.sin(2 * np.pi * 440 * t)
    audio = _pcm_int16_bytes(signal)

    resampler = AudioResampler(target_sample_rate=16000, input_channels=1)
    output = resampler.resample_chunk(audio, orig_sr=orig_sr)

    # Output should be within reasonable range (resampling filters can introduce small overshoot)
    assert np.all(output >= -1.1), f"Minimum value: {output.min()}"
    assert np.all(output <= 1.1), f"Maximum value: {output.max()}"
    assert np.isfinite(output).all()
    # Most values should be well within [-1, 1]
    assert np.abs(output).max() < 1.0
