"""Centralized timestamp conversion utilities for sample-based and seconds-based timestamps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SampleTokenTimestamp:
    """Token timestamp in sample-count domain (internal representation)."""

    text: str
    start_sample: int
    end_sample: int

    def to_seconds(self, sample_rate: int = 16000) -> dict[str, str | float]:
        """Convert sample-based timestamps to seconds for WebSocket messages."""
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        return {
            "text": self.text,
            "start": self.start_sample / sample_rate,
            "end": self.end_sample / sample_rate,
        }


def tokens_seconds_to_samples(
    tokens: list[dict[str, str | float]],
    *,
    sample_rate: int,
) -> list[SampleTokenTimestamp]:
    """
    Convert wire-format token timestamps (seconds) to sample-based timestamps.

    Enforces monotonicity and non-negative constraints during conversion.

    Args:
        tokens: List of token dicts with 'text', 'start', 'end' keys (seconds)
        sample_rate: Sample rate for conversion (e.g., 16000 Hz)

    Returns:
        List of SampleTokenTimestamp with sample-based timing
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    sample_tokens: list[SampleTokenTimestamp] = []
    last_end = 0

    for token in tokens:
        if not isinstance(token, dict):
            raise TypeError("Each token must be a dict")
        if "start" not in token or "end" not in token or "text" not in token:
            raise ValueError("Token must have 'text', 'start', 'end' keys")

        start_seconds = float(token["start"])
        end_seconds = float(token["end"])
        text = str(token["text"])

        start_sample = int(round(start_seconds * sample_rate))
        end_sample = int(round(end_seconds * sample_rate))

        start_sample = max(start_sample, last_end, 0)
        end_sample = max(end_sample, start_sample)

        sample_tokens.append(
            SampleTokenTimestamp(
                text=text,
                start_sample=start_sample,
                end_sample=end_sample,
            )
        )
        last_end = end_sample

    return sample_tokens
