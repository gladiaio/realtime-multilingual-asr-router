from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from realtime_multilingual_asr_router.asr.kroko import KrokoASR
from realtime_multilingual_asr_router.asr.model_manager import ModelManager
from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.lid.voxlingua import VoxLinguaLID
from realtime_multilingual_asr_router.vad.silero import SileroVAD

logger = logging.getLogger(__name__)

_KROKO_REQUIRED_FILES = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")


def _is_kroko_model_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return all((path / filename).exists() for filename in _KROKO_REQUIRED_FILES)


def _discover_kroko_language_paths(root: Path) -> dict[str, Path]:
    """
    Discover Kroko model directories on disk, anchored off configured paths.

    This enables "drop in a model directory under models/streaming_transducers/<chunk_size>/<lang>" and have
    the API pick it up automatically without expanding Settings defaults.
    """
    if not root.exists() or not root.is_dir():
        return {}

    discovered: dict[str, Path] = {}
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        language = child.name
        if _is_kroko_model_dir(child):
            discovered[language] = child

    return discovered


@dataclass
class ComponentsRegistry:
    vad: SileroVAD | None = None
    asr_models: dict[str, KrokoASR] = field(default_factory=dict)
    asr_model_manager: ModelManager | None = None
    lid: VoxLinguaLID | None = None
    errors: dict[str, str] = field(default_factory=dict)


def load_components() -> ComponentsRegistry:
    settings = get_settings()
    registry = ComponentsRegistry()

    try:
        logger.info(f"component=VAD | event=load_start | path={settings.vad_model_path}")
        registry.vad = SileroVAD(model_path=settings.vad_model_path, sample_rate=16000)
        logger.info("component=VAD | event=load_success")
    except Exception as exc:
        message = str(exc)
        registry.errors["vad"] = message
        logger.error(f"component=VAD | event=load_failed | error={message}", exc_info=True)

    try:
        chunk_root = settings.asr_models_root / str(settings.asr_chunk_size)
        model_paths = _discover_kroko_language_paths(chunk_root)
        logger.info(
            "component=ASR | event=models_detected | root=%s | chunk_size=%s | languages=%s",
            chunk_root,
            settings.asr_chunk_size,
            sorted(model_paths.keys()),
        )
        if not model_paths:
            registry.errors["asr"] = "No ASR model directories found"
        else:
            registry.asr_model_manager = ModelManager(
                model_paths,
                sample_rate=settings.sample_rate,
            )
            registry.asr_models = {
                language: registry.asr_model_manager.get(language)
                for language in registry.asr_model_manager.languages()
            }
    except Exception as exc:
        message = str(exc)
        registry.errors["asr"] = message
        logger.error(
            f"component=ASR | event=load_failed | error={message}",
            exc_info=True,
        )

    try:
        logger.info(f"component=LID | event=load_start | path={settings.lid_model_path} | device=cpu")
        registry.lid = VoxLinguaLID(
            model_dir=settings.lid_model_path,
            device="cpu",
            sample_rate=16000,
        )
        logger.info(f"component=LID | event=load_success | path={settings.lid_model_path}")
    except Exception as exc:
        message = str(exc)
        registry.errors["lid"] = message
        logger.error(f"component=LID | event=load_failed | error={message}", exc_info=True)

    return registry
