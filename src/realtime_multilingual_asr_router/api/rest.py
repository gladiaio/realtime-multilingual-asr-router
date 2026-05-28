from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from realtime_multilingual_asr_router.components import ComponentsRegistry
from realtime_multilingual_asr_router.config import get_settings

router = APIRouter()
_LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "de": "German",
    "nl": "Dutch",
    "sv": "Swedish",
    "iw": "Hebrew",
    "pt": "Portuguese",
}


def _component_status(components: ComponentsRegistry) -> dict[str, str]:
    asr_ready = bool(components.asr_model_manager)

    return {
        "vad": "loaded" if components.vad is not None else "missing",
        "asr": "loaded" if asr_ready else "missing",
        "lid": "loaded" if components.lid is not None else "missing",
    }


def _health_payload(components: ComponentsRegistry) -> dict[str, Any]:
    settings = get_settings()
    model_manager = getattr(components, "asr_model_manager", None)
    asr_ready = bool(model_manager)
    vad_ready = components.vad is not None
    lid_ready = components.lid is not None

    status = "ok" if vad_ready and lid_ready and asr_ready and not components.errors else "error"
    payload: dict[str, Any] = {
        "status": status,
        "components": _component_status(components),
        "asr_chunk_size": settings.asr_chunk_size,
    }
    payload["asr_languages"] = sorted(model_manager.languages() if model_manager is not None else [])

    if status == "error":
        details = dict(components.errors)
        if model_manager is None and "asr" not in details:
            details["asr"] = "no ASR models loaded"
        if components.vad is None and "vad" not in details:
            details["vad"] = "not loaded"
        if components.lid is None and "lid" not in details:
            details["lid"] = "not loaded"
        payload["details"] = details

    return payload


def _language_name(code: str) -> str:
    return _LANGUAGE_NAMES.get(code, code)


@router.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    components = request.app.state.components
    return _health_payload(components)


@router.get("/languages")
def list_languages(request: Request) -> dict[str, list[dict[str, str]]]:
    """Return available languages with human-friendly names.

    The server reports languages based on discovered ASR model directories.
    """
    components = request.app.state.components
    model_manager = getattr(components, "asr_model_manager", None)
    available = model_manager.languages() if model_manager is not None else []
    languages = [{"code": code, "name": _language_name(code)} for code in available]
    return {"languages": languages}
