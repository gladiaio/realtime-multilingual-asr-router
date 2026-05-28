from __future__ import annotations

import threading


class SampleClock:
    """
    A tiny, deterministic, sample-count master clock.

    - Monotonic: sample_count never decreases.
    - Deterministic conversions:
        seconds = samples / sample_rate
        samples = int(seconds * sample_rate)  # floor for positive values
    - Thread-safe: all reads/writes of sample_count are protected by a lock.
    """

    def __init__(self, *, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be greater than 0")
        self._sample_rate = int(sample_rate)
        self._sample_count = 0
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def sample_count(self) -> int:
        """Current sample count (thread-safe property access)."""
        with self._lock:
            return self._sample_count

    def advance(self, samples: int) -> int:
        """
        Advance the clock by an explicit number of samples.

        Args:
            samples: Number of samples to advance by. Must be >= 0.

        Returns:
            New sample_count after the advance.
        """
        if samples < 0:
            raise ValueError("samples must be non-negative")
        with self._lock:
            self._sample_count += int(samples)
            return self._sample_count

    def now_samples(self) -> int:
        """
        Get current sample count (equivalent to sample_count property).

        This method exists for API consistency with now_seconds() and
        explicit method-based access patterns in coordinator logic.
        """
        with self._lock:
            return self._sample_count

    def samples_to_seconds(self, samples: int) -> float:
        """Convert sample count to seconds (samples / sample_rate)."""
        return samples / self._sample_rate

    def seconds_to_samples(self, seconds: float) -> int:
        """
        Convert seconds to sample count using floor rounding.

        Returns int(seconds * sample_rate), which floors for positive values.
        """
        return int(seconds * self._sample_rate)

    def now_seconds(self) -> float:
        """Get current time in seconds since clock start."""
        return self.samples_to_seconds(self.now_samples())

    def reset(self) -> None:
        """
        Reset sample count to 0 (for testing/session restart).

        Thread-safe operation that resets the clock to its initial state.
        """
        with self._lock:
            self._sample_count = 0
