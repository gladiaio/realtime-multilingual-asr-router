from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import realtime_multilingual_asr_router.main as main
from realtime_multilingual_asr_router.components import ComponentsRegistry
from realtime_multilingual_asr_router.config import get_settings


def _ready_components() -> ComponentsRegistry:
    get_settings()
    return ComponentsRegistry(
        vad=object(),
        asr_model_manager=type("_Manager", (), {"languages": lambda self: ["en", "fr", "es"]})(),
        lid=object(),
        errors={},
    )


def test_root_serves_frontend_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<!doctype html>" in response.text.lower()


def test_app_js_served_from_frontend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_components", lambda: _ready_components())
    with TestClient(main.app) as client:
        response = client.get("/static/app.js")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"].lower()
