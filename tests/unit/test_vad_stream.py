from pathlib import Path

import numpy as np
import pytest

from realtime_multilingual_asr_router.vad import silero


def test_vad_stream_buffers_until_window_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class _FakeIterator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.samples = 0

        def __call__(self, chunk: np.ndarray, return_seconds: bool = False) -> dict[str, int]:
            calls.append(len(chunk))
            self.samples += len(chunk)
            return {"end": self.samples}

        def reset_states(self) -> None:
            self.samples = 0

    class _FakeOnnxWrapper:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

    monkeypatch.setattr(silero, "VADIterator", _FakeIterator)
    monkeypatch.setattr(silero, "OnnxWrapper", _FakeOnnxWrapper)

    stream = silero.SileroVADStream(
        model_path=Path("dummy.onnx"),
        sample_rate=16000,
        min_silence_duration_ms=0,
        speech_pad_ms=0,
        window_size_samples=512,
    )

    first = np.zeros(300, dtype=np.float32)
    second = np.zeros(300, dtype=np.float32)

    assert stream.process_samples(first, start_sample=0) == []
    boundaries = stream.process_samples(second, start_sample=300)

    assert calls == [512]
    assert boundaries == [512]
