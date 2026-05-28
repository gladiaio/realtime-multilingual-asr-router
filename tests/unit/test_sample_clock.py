import threading

import pytest

from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock


def test_initial_state() -> None:
    clock = SampleClock(sample_rate=16000)
    assert clock.sample_rate == 16000
    assert clock.sample_count == 0
    assert clock.now_samples() == 0


def test_advance_is_monotonic_and_returns_new_count() -> None:
    clock = SampleClock(sample_rate=16000)

    assert clock.advance(10) == 10
    assert clock.advance(0) == 10
    assert clock.advance(5) == 15


def test_negative_advance_raises_value_error() -> None:
    clock = SampleClock(sample_rate=16000)
    with pytest.raises(ValueError, match="negative"):
        clock.advance(-1)


def test_invalid_sample_rate_raises_value_error() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        SampleClock(sample_rate=0)
    with pytest.raises(ValueError, match="greater than 0"):
        SampleClock(sample_rate=-16000)


def test_samples_to_seconds_math_is_correct_at_16khz() -> None:
    clock = SampleClock(sample_rate=16000)
    assert clock.samples_to_seconds(0) == 0.0
    assert clock.samples_to_seconds(8000) == 0.5
    assert clock.samples_to_seconds(16000) == 1.0


def test_seconds_to_samples_uses_floor_via_int() -> None:
    clock = SampleClock(sample_rate=16000)

    assert clock.seconds_to_samples(1.0) == 16000

    # +0.5 sample → should floor back to 16000
    seconds = 1.0 + (0.5 / 16000)
    assert clock.seconds_to_samples(seconds) == 16000

    # +1.0 sample → should advance to 16001
    seconds = 1.0 + (1.0 / 16000)
    assert clock.seconds_to_samples(seconds) == 16001


def test_concurrent_advances_are_consistent() -> None:
    clock = SampleClock(sample_rate=16000)

    per_thread = 500
    thread_count = 10

    def worker() -> None:
        for _ in range(per_thread):
            clock.advance(1)

    threads = [threading.Thread(target=worker) for _ in range(thread_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert clock.now_samples() == per_thread * thread_count


def test_sample_clock_is_exported_from_coordinator_package() -> None:
    from realtime_multilingual_asr_router.coordinator import SampleClock as ExportedSampleClock

    clock = ExportedSampleClock(sample_rate=16000)
    assert clock.now_samples() == 0


def test_sample_clock_integrates_with_settings_sample_rate() -> None:
    """SampleClock uses Settings.sample_rate."""
    settings = get_settings()
    clock = SampleClock(sample_rate=settings.sample_rate)

    assert clock.sample_rate == settings.sample_rate
    assert clock.sample_rate == 16000  # Confirm default
