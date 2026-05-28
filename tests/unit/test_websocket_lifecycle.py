from __future__ import annotations

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from realtime_multilingual_asr_router.api.websocket import router as websocket_router
from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.components import ComponentsRegistry


class _FakeVADStream:
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        return []

    def reset(self) -> None:
        return None


class _FakeVAD:
    def create_stream(self, *, vad_silence_duration: float | None = None) -> _FakeVADStream:
        return _FakeVADStream()


class _FakeASRStream:
    def accept_samples(self, audio: np.ndarray) -> None:
        return None

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

    def finish_stream(self) -> ASRStreamResult:
        return self.get_result()


class _FakeASR:
    def create_stream(self) -> _FakeASRStream:
        return _FakeASRStream()


def _app_with_components(*, languages: list[str]) -> FastAPI:
    app = FastAPI()
    app.state.components = ComponentsRegistry(
        vad=_FakeVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: list(languages),
                "get": lambda self, code: {language: _FakeASR() for language in languages}[code],
            },
        )(),
        lid=object(),
        errors={},
    )
    app.include_router(websocket_router)
    return app


def _app_with_registry(registry: ComponentsRegistry) -> FastAPI:
    app = FastAPI()
    app.state.components = registry
    app.include_router(websocket_router)
    return app


def test_ws_transcribe_positive_lifecycle() -> None:
    app = _app_with_components(languages=["en"])
    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["session_id"]
        assert ready["languages"] == ["en"]

        ws.send_bytes(b"\x00\x00\x00\x00" * 10)  # 10 float32 samples
        ws.send_json({"type": "finished"})


def test_ws_transcribe_invalid_start_sends_error_and_closes() -> None:
    app = _app_with_components(languages=["en"])
    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": [], "vad_silence_duration": 0.5})
        payload = ws.receive_json()
        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_CONFIG"

        with pytest.raises((WebSocketDisconnect, RuntimeError)):
            ws.receive_json()


def test_ws_transcribe_unsupported_language_sends_error_and_closes() -> None:
    app = _app_with_components(languages=["en"])
    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["fr"], "vad_silence_duration": 0.5})
        payload = ws.receive_json()
        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_CONFIG"


def test_ws_transcribe_sessions_have_distinct_session_ids() -> None:
    app = _app_with_components(languages=["en"])
    with TestClient(app) as client:
        with client.websocket_connect("/ws/transcribe") as ws:
            ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
            ready_1 = ws.receive_json()
            ws.send_json({"type": "finished"})

        with client.websocket_connect("/ws/transcribe") as ws:
            ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
            ready_2 = ws.receive_json()
            ws.send_json({"type": "finished"})

    assert ready_1["session_id"] != ready_2["session_id"]


class _BoundaryVADStream:
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        return [start_sample + audio.size]

    def reset(self) -> None:
        return None


class _BoundaryVAD:
    def create_stream(self, *, vad_silence_duration: float | None = None) -> _BoundaryVADStream:
        return _BoundaryVADStream()


class _TailSensitiveASRStream:
    def __init__(self, *, required_tail_samples: int) -> None:
        self._required_tail_samples = required_tail_samples
        self._tail_samples_received = 0

    def accept_samples(self, audio: np.ndarray) -> None:
        if audio.size and np.all(audio == 0.0):
            self._tail_samples_received += int(audio.size)

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

    def finish_stream(self) -> ASRStreamResult:
        text = "Bruno" if self._tail_samples_received >= self._required_tail_samples else "Brun"
        return ASRStreamResult(
            text=text,
            tokens=[text],
            timestamps=[0.1],
            is_final=True,
        )


class _TailSensitiveASR:
    def __init__(self, *, required_tail_samples: int) -> None:
        self._required_tail_samples = required_tail_samples

    def create_stream(self) -> _TailSensitiveASRStream:
        return _TailSensitiveASRStream(required_tail_samples=self._required_tail_samples)


def test_ws_transcribe_injects_tail_silence_for_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tail injection prevents token truncation on finals."""
    required_tail_samples = 4
    tail_seconds = required_tail_samples / 16000
    monkeypatch.setattr(
        "realtime_multilingual_asr_router.api.websocket.get_settings",
        lambda: type(
            "_Settings",
            (),
            {
                "asr_final_tail_silence_seconds": tail_seconds,
                "asr_token_duration_tolerance": 0.25,
                "language_switch_confidence_threshold": 0.8,
                "progressive_windows": [1, 2, 3, 5, 7, 10],
            },
        )(),
    )

    registry = ComponentsRegistry(
        vad=_BoundaryVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en"],
                "get": lambda self, code: {"en": _TailSensitiveASR(required_tail_samples=required_tail_samples)}[code],
            },
        )(),
        lid=object(),
        errors={},
    )
    app = _app_with_registry(registry)

    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()

        audio = np.ones(8, dtype=np.float32).tobytes()
        ws.send_bytes(audio)

        final_message = ws.receive_json()
        assert final_message["type"] == "final"
        assert len(final_message["text"]) > 4
        assert final_message["text"] == "Bruno"

        ws.send_json({"type": "finished"})


def test_ws_transcribe_zero_tail_silence_disables_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero tail_silence_seconds disables injection."""
    required_tail_samples = 4
    monkeypatch.setattr(
        "realtime_multilingual_asr_router.api.websocket.get_settings",
        lambda: type(
            "_Settings",
            (),
            {
                "asr_final_tail_silence_seconds": 0.0,  # Disabled
                "asr_token_duration_tolerance": 0.25,
                "language_switch_confidence_threshold": 0.8,
                "progressive_windows": [1, 2, 3, 5, 7, 10],
            },
        )(),
    )

    registry = ComponentsRegistry(
        vad=_BoundaryVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en"],
                "get": lambda self, code: {"en": _TailSensitiveASR(required_tail_samples=required_tail_samples)}[code],
            },
        )(),
        lid=object(),
        errors={},
    )
    app = _app_with_registry(registry)

    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()

        audio = np.ones(8, dtype=np.float32).tobytes()
        ws.send_bytes(audio)

        final_message = ws.receive_json()
        assert final_message["type"] == "final"
        assert final_message["text"] == "Brun"

        ws.send_json({"type": "finished"})


def test_ws_transcribe_tail_injection_does_not_affect_sample_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tail silence does not advance the session sample clock."""
    tail_seconds = 0.5
    monkeypatch.setattr(
        "realtime_multilingual_asr_router.api.websocket.get_settings",
        lambda: type(
            "_Settings",
            (),
            {
                "asr_final_tail_silence_seconds": tail_seconds,
                "asr_token_duration_tolerance": 0.25,
                "language_switch_confidence_threshold": 0.8,
                "progressive_windows": [1, 2, 3, 5, 7, 10],
            },
        )(),
    )

    class _SampleClockTrackingASRStream:
        def __init__(self) -> None:
            self._samples_received = 0

        def accept_samples(self, audio: np.ndarray) -> None:
            self._samples_received += int(audio.size)

        def decode_available(self) -> None:
            pass

        def get_result(self) -> ASRStreamResult:
            return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

        def finish_stream(self) -> ASRStreamResult:
            # Verify tail samples were received (8000 = 0.5s * 16000Hz)
            assert self._samples_received >= 8000, f"Expected tail samples (>=8000), got {self._samples_received}"
            return ASRStreamResult(
                text="test",
                tokens=["test"],
                timestamps=[0.1],
                is_final=True,
            )

    class _SampleClockTrackingASR:
        def create_stream(self) -> _SampleClockTrackingASRStream:
            return _SampleClockTrackingASRStream()

    registry = ComponentsRegistry(
        vad=_BoundaryVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en"],
                "get": lambda self, code: {"en": _SampleClockTrackingASR()}[code],
            },
        )(),
        lid=object(),
        errors={},
    )
    app = _app_with_registry(registry)

    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()

        # Send 8 samples (0.0005s of audio)
        audio = np.ones(8, dtype=np.float32).tobytes()
        ws.send_bytes(audio)

        final_message = ws.receive_json()
        assert final_message["type"] == "final"
        assert all(t["end"] <= 0.001 for t in final_message["tokens"])

        ws.send_json({"type": "finished"})
