from __future__ import annotations

import logging

import numpy as np
import torch
import torchaudio

logger = logging.getLogger(__name__)


class AudioResampler:
    """Resample raw PCM audio chunks to a target sample rate and mono."""

    def __init__(
        self,
        target_sample_rate: int = 16000,
        input_channels: int = 1,
        input_dtype: str | np.dtype = np.int16,
        overlap_ms: float = 20.0,
    ) -> None:
        if target_sample_rate <= 0:
            raise ValueError("target_sample_rate must be greater than 0")
        if input_channels <= 0:
            raise ValueError("input_channels must be greater than 0")
        if overlap_ms < 0:
            raise ValueError("overlap_ms must be non-negative")

        self.target_sample_rate = target_sample_rate
        self.input_channels = input_channels
        self.input_dtype = np.dtype(input_dtype)
        if self.input_dtype not in {np.dtype(np.int16), np.dtype(np.float32)}:
            raise ValueError("input_dtype must be int16 or float32")

        self._overlap_ms = overlap_ms
        self._orig_sr: int | None = None
        self._resampler: torchaudio.transforms.Resample | None = None
        self._overlap_samples = 0
        self._prev_audio: np.ndarray | None = None

    def resample_chunk(self, audio_data: bytes, orig_sr: int) -> np.ndarray:
        """Resample a raw PCM chunk to target sample rate as mono float32."""
        if orig_sr <= 0:
            logger.error(f"component=AudioResampler | event=invalid_sample_rate | orig_sr={orig_sr}")
            raise ValueError("orig_sr must be greater than 0")
        if not audio_data:
            return np.empty(0, dtype=np.float32)

        if self._orig_sr is None:
            self._initialize_resampler(orig_sr)
        elif orig_sr != self._orig_sr:
            logger.error(
                f"component=AudioResampler | event=inconsistent_sample_rate | "
                f"expected={self._orig_sr} | received={orig_sr}"
            )
            raise ValueError("orig_sr must be consistent across streaming chunks")

        audio = np.frombuffer(audio_data, dtype=self.input_dtype)
        if audio.size % self.input_channels != 0:
            logger.error(
                f"component=AudioResampler | event=misaligned_channels | "
                f"audio_size={audio.size} | input_channels={self.input_channels}"
            )
            raise ValueError("audio_data length is not aligned with input_channels")

        if self.input_channels > 1:
            audio = audio.reshape(-1, self.input_channels).mean(axis=1)

        audio_float = self._to_float32(audio)
        audio_with_overlap, drop_samples = self._apply_overlap(audio_float)

        if self._orig_sr == self.target_sample_rate:
            resampled = audio_with_overlap
        else:
            resampled = self._resample_audio(audio_with_overlap)

        if drop_samples:
            resampled = resampled[drop_samples:]

        self._store_overlap(audio_float)
        return resampled.astype(np.float32, copy=False)

    def _initialize_resampler(self, orig_sr: int) -> None:
        """Initialize resampler for the given original sample rate."""
        self._orig_sr = orig_sr
        self._resampler = torchaudio.transforms.Resample(
            orig_freq=orig_sr,
            new_freq=self.target_sample_rate,
        )
        self._overlap_samples = int(round(orig_sr * (self._overlap_ms / 1000.0)))
        logger.info(
            f"component=AudioResampler | event=initialized | orig_sr={orig_sr} | "
            f"target_sr={self.target_sample_rate} | overlap_ms={self._overlap_ms} | "
            f"overlap_samples={self._overlap_samples}"
        )

    def _to_float32(self, audio: np.ndarray) -> np.ndarray:
        """Convert audio to float32 normalized to [-1.0, 1.0] range."""
        if self.input_dtype == np.dtype(np.int16):
            return (audio.astype(np.float32) / 32768.0).astype(np.float32)
        return audio.astype(np.float32, copy=False)

    def _apply_overlap(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        """Prepend overlap buffer to reduce boundary artifacts in resampling.

        Returns:
            Tuple of (audio_with_overlap, drop_samples) where drop_samples indicates
            how many output samples to discard to avoid duplicate content.
        """
        if self._prev_audio is None or self._overlap_samples == 0:
            return audio, 0

        audio_with_overlap = np.concatenate([self._prev_audio, audio])
        drop_samples = int(round(len(self._prev_audio) * self.target_sample_rate / self._orig_sr))
        return audio_with_overlap, drop_samples

    def _store_overlap(self, audio: np.ndarray) -> None:
        """Store the tail of current chunk for overlap with next chunk."""
        if self._overlap_samples == 0:
            self._prev_audio = None
            return

        if audio.size <= self._overlap_samples:
            self._prev_audio = audio.copy()
        else:
            self._prev_audio = audio[-self._overlap_samples :].copy()

    def _resample_audio(self, audio: np.ndarray) -> np.ndarray:
        """Perform actual resampling using torchaudio.transforms.Resample."""
        if self._resampler is None:
            raise RuntimeError("resampler not initialized")
        audio_tensor = torch.from_numpy(audio).to(torch.float32).unsqueeze(0)
        resampled = self._resampler(audio_tensor)
        return resampled.squeeze(0).cpu().numpy()
