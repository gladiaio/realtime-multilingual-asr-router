from __future__ import annotations

import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

import realtime_multilingual_asr_router.main as main
from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.components import ComponentsRegistry
from realtime_multilingual_asr_router.config import get_settings


class _FakeVADStream:
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        return []

    def reset(self) -> None:
        return None


class _FakeVAD:
    def create_stream(self, *, vad_silence_duration: float | None = None) -> _FakeVADStream:
        return _FakeVADStream()


class _BoundaryVADStream:
    def __init__(self, boundary_after_samples: int) -> None:
        self._boundary_after_samples = boundary_after_samples
        self._seen_samples = 0
        self._emitted = False

    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        if self._emitted:
            return []
        self._seen_samples += int(audio.size)
        if self._seen_samples >= self._boundary_after_samples:
            self._emitted = True
            return [start_sample + int(audio.size)]
        return []

    def reset(self) -> None:
        return None


class _BoundaryVAD:
    def __init__(self, boundary_after_samples: int) -> None:
        self._boundary_after_samples = boundary_after_samples

    def create_stream(self, *, vad_silence_duration: float | None = None) -> _BoundaryVADStream:
        return _BoundaryVADStream(self._boundary_after_samples)


class _FakeASRStream:
    def accept_samples(self, audio: np.ndarray) -> None:
        return None

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

    def finish_stream(self) -> ASRStreamResult:
        return self.get_result()


class _FakeASRStreamWithText:
    def accept_samples(self, audio: np.ndarray) -> None:
        return None

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(
            text="hello",
            tokens=["hello"],
            timestamps=[0.1],
            is_final=False,
        )

    def finish_stream(self) -> ASRStreamResult:
        return ASRStreamResult(
            text="hello",
            tokens=["hello"],
            timestamps=[0.1],
            is_final=True,
        )


class _FakeASR:
    def create_stream(self) -> _FakeASRStream:
        return _FakeASRStream()


class _FakeASRWithText:
    def create_stream(self) -> _FakeASRStreamWithText:
        return _FakeASRStreamWithText()


def _ready_components() -> ComponentsRegistry:
    _ = get_settings()
    return ComponentsRegistry(
        vad=_FakeVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en", "fr", "es"],
                "get": lambda self, code: {"en": _FakeASR(), "fr": _FakeASR(), "es": _FakeASR()}[code],
            },
        )(),
        lid=object(),
        errors={},
    )


def _ready_components_with_boundary() -> ComponentsRegistry:
    _ = get_settings()
    return ComponentsRegistry(
        vad=_BoundaryVAD(boundary_after_samples=10),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en", "fr", "es"],
                "get": lambda self, code: {
                    "en": _FakeASRWithText(),
                    "fr": _FakeASRWithText(),
                    "es": _FakeASRWithText(),
                }[code],
            },
        )(),
        lid=object(),
        errors={},
    )


def _components_without_vad() -> ComponentsRegistry:
    _ = get_settings()
    return ComponentsRegistry(
        vad=None,
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en", "fr", "es"],
                "get": lambda self, code: {"en": _FakeASR(), "fr": _FakeASR(), "es": _FakeASR()}[code],
            },
        )(),
        lid=object(),
        errors={"vad": "unavailable"},
    )


def _unsupported_language() -> str:
    for candidate in ("zz", "xx", "yy"):
        if candidate not in {"en", "fr", "es"}:
            return candidate
    return "unsupported"


def test_ws_transcribe_positive_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ready = ws.receive_json()

        assert ready["type"] == "ready"
        assert ready["session_id"]
        assert ready["languages"] == ["en"]

        ws.send_bytes(b"\x00\x00\x00\x00" * 10)
        ws.send_json({"type": "finished"})


def test_ws_transcribe_invalid_audio_format_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that non-float32-aligned audio bytes trigger INVALID_AUDIO error."""
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()  # ready message

        # Send 3 bytes (not divisible by 4, invalid for float32)
        ws.send_bytes(b"\x00\x00\x00")
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_AUDIO"
        assert "float32" in payload["message"].lower()


def test_ws_transcribe_invalid_start_returns_error_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": [], "vad_silence_duration": 0.5})
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_CONFIG"


def test_ws_transcribe_unsupported_language_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    unsupported = _unsupported_language()
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": [unsupported], "vad_silence_duration": 0.5})
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_CONFIG"


def test_ws_transcribe_malformed_control_message_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()  # ready message

        ws.send_text('{"type": "not-finished"}')
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_MESSAGE"


def test_ws_transcribe_component_unavailable_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _components_without_vad())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "COMPONENT_FAILURE"


def test_ws_transcribe_concurrent_clients_isolated_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())

    session_ids: list[str] = []
    barrier = threading.Barrier(2)

    def _run_client() -> None:
        with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
            ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
            ready = ws.receive_json()
            barrier.wait(timeout=5)
            ws.send_json({"type": "finished"})
        session_ids.append(ready["session_id"])

    t1 = threading.Thread(target=_run_client)
    t2 = threading.Thread(target=_run_client)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert len(session_ids) == 2
    assert session_ids[0] != session_ids[1]


def test_ws_transcribe_emits_final_on_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components_with_boundary())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()  # ready

        ws.send_bytes(b"\x00\x00\x00\x00" * 10)
        payload = ws.receive_json()
        if payload["type"] != "final":
            payload = ws.receive_json()

        assert payload["type"] == "final"
        assert "language" in payload
        assert payload["language"] == "en"
        ws.send_json({"type": "finished"})


def test_ws_transcribe_cleanup_runs_on_early_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that cleanup is safe when initialization fails early (session_state is None)."""
    monkeypatch.setattr(main, "load_components", lambda: _components_without_vad())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        payload = ws.receive_json()

        # Should get error, not crash
        assert payload["type"] == "error"
        assert payload["code"] == "COMPONENT_FAILURE"


class _FailingASRStream:
    """ASR stream that fails during accept_samples."""

    def accept_samples(self, audio: np.ndarray) -> None:
        raise RuntimeError("ASR processing failed")

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)

    def finish_stream(self) -> ASRStreamResult:
        return self.get_result()


class _FailingASR:
    def create_stream(self) -> _FailingASRStream:
        return _FailingASRStream()


def _components_with_failing_asr() -> ComponentsRegistry:
    _ = get_settings()
    return ComponentsRegistry(
        vad=_FakeVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en", "fr", "es"],
                "get": lambda self, code: {"en": _FailingASR(), "fr": _FailingASR(), "es": _FailingASR()}[code],
            },
        )(),
        lid=object(),
        errors={},
    )


def test_ws_transcribe_runtime_component_failure_during_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test COMPONENT_FAILURE when exception occurs during process_audio_bytes."""
    monkeypatch.setattr(main, "load_components", lambda: _components_with_failing_asr())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()  # ready message

        # Send audio that will trigger processing failure
        ws.send_bytes(b"\x00\x00\x00\x00" * 10)
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "COMPONENT_FAILURE"
        assert "Coordinator" in payload["message"]


def test_ws_transcribe_malformed_json_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that non-JSON start message triggers INVALID_CONFIG."""
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client, client.websocket_connect("/ws/transcribe") as ws:
        # Send plain text instead of JSON
        ws.send_text("NOT JSON")
        payload = ws.receive_json()

        assert payload["type"] == "error"
        assert payload["code"] == "INVALID_CONFIG"
        assert "Invalid start message" in payload["message"]
