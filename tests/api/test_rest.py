from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import realtime_multilingual_asr_router.main as main
from realtime_multilingual_asr_router.components import ComponentsRegistry
from realtime_multilingual_asr_router.config import get_settings


def _ready_components() -> ComponentsRegistry:
    _ = get_settings()
    return ComponentsRegistry(
        vad=object(),
        asr_model_manager=type("_Manager", (), {"languages": lambda self: ["en", "fr", "es"]})(),
        lid=object(),
        errors={},
    )


def test_health_check_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "components": {"vad": "loaded", "asr": "loaded", "lid": "loaded"},
        "asr_chunk_size": 64,
        "asr_languages": ["en", "es", "fr"],
    }


def test_health_check_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _error_components() -> ComponentsRegistry:
        _ = get_settings()
        return ComponentsRegistry(
            vad=object(),
            asr_model_manager=type("_Manager", (), {"languages": lambda self: ["en", "fr", "es"]})(),
            lid=None,
            errors={"lid": "boom"},
        )

    monkeypatch.setattr(main, "load_components", _error_components)
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "error"
    assert payload["components"]["lid"] == "missing"
    assert payload["details"]["lid"] == "boom"


def test_health_check_vad_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _vad_error_components() -> ComponentsRegistry:
        _ = get_settings()
        return ComponentsRegistry(
            vad=None,
            asr_model_manager=type("_Manager", (), {"languages": lambda self: ["en", "fr", "es"]})(),
            lid=object(),
            errors={"vad": "VAD model load failed"},
        )

    monkeypatch.setattr(main, "load_components", _vad_error_components)
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "error"
    assert payload["components"]["vad"] == "missing"
    assert payload["details"]["vad"] == "VAD model load failed"


def test_health_check_asr_all_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _asr_error_components() -> ComponentsRegistry:
        return ComponentsRegistry(
            vad=object(),
            asr_model_manager=None,
            lid=object(),
            errors={"asr": "en: model not found; fr: model not found; es: model not found"},
        )

    monkeypatch.setattr(main, "load_components", _asr_error_components)
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "error"
    assert payload["components"]["asr"] == "missing"
    assert "asr" in payload["details"]


def test_health_check_asr_partial_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def _partial_asr_components() -> ComponentsRegistry:
        return ComponentsRegistry(
            vad=object(),
            asr_model_manager=type("_Manager", (), {"languages": lambda self: ["en"]})(),
            lid=object(),
            errors={"asr": "fr: model not found; es: model not found"},
        )

    monkeypatch.setattr(main, "load_components", _partial_asr_components)
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "error"
    assert payload["components"]["asr"] == "loaded"
    # Should have ASR error details (either from errors dict or missing languages message)
    assert "asr" in payload["details"]
    assert payload["details"]["asr"]  # Non-empty error message


def test_languages_endpoint_returns_available_languages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client:
        response = client.get("/languages")

    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "fr", "name": "French"},
            {"code": "es", "name": "Spanish"},
        ]
    }
    codes = [lang["code"] for lang in payload["languages"]]
    assert codes == ["en", "fr", "es"], f"Order not preserved: {codes}"
    # Verify exact schema (no extra keys)
    for entry in payload["languages"]:
        assert set(entry.keys()) == {"code", "name"}
