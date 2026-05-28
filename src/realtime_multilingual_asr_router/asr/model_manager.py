from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path

from realtime_multilingual_asr_router.asr.kroko import KrokoASR

logger = logging.getLogger(__name__)

ModelFactory = Callable[[Path], KrokoASR]


class ModelManager:
    """Preloads ASR models and tracks a convenience "active" language."""

    def __init__(
        self,
        model_paths: Mapping[str, Path],
        *,
        sample_rate: int = 16000,
        model_factory: ModelFactory | None = None,
        initial_language: str | None = None,
        preload: bool = True,
    ) -> None:
        if not model_paths:
            raise ValueError("model_paths must not be empty")
        if sample_rate != 16000:
            raise ValueError(f"sample_rate must be 16000 Hz (got {sample_rate})")

        self._models: dict[str, KrokoASR] = {}
        self._load_errors: dict[str, str] = {}
        self._active_language: str | None = None
        self._active_model: KrokoASR | None = None

        factory = model_factory or (lambda path: KrokoASR(model_dir=path, sample_rate=sample_rate))

        if preload:
            for language, path in model_paths.items():
                try:
                    model = factory(path)
                except Exception as exc:
                    message = str(exc)
                    self._load_errors[language] = message
                    logger.error(
                        "component=ModelManager | event=model_load_failed | language=%s | path=%s | error=%s",
                        language,
                        path,
                        message,
                        exc_info=True,
                    )
                    continue

                self._models[language] = model
                logger.info(
                    "component=ModelManager | event=model_loaded | language=%s | path=%s",
                    language,
                    path,
                )

        if self._models:
            if initial_language is not None and initial_language in self._models:
                self._active_language = initial_language
            else:
                self._active_language = next(iter(self._models))
            self._active_model = self._models[self._active_language]

    @property
    def active_language(self) -> str | None:
        return self._active_language

    @property
    def active_model(self) -> KrokoASR | None:
        return self._active_model

    def languages(self) -> list[str]:
        return list(self._models.keys())

    def get(self, language_code: str) -> KrokoASR:
        try:
            return self._models[language_code]
        except KeyError as exc:
            raise ValueError(f"Unknown language code: {language_code}") from exc

    def switch_language(self, language_code: str) -> KrokoASR:
        if language_code not in self._models:
            raise ValueError(f"Unknown language code: {language_code}")

        previous = self._active_language
        if previous != language_code:
            self._active_language = language_code
            self._active_model = self._models[language_code]
            logger.info(
                "component=ModelManager | event=model_switched | from=%s | to=%s",
                previous,
                language_code,
            )
        return self._models[language_code]

    @property
    def load_errors(self) -> Mapping[str, str]:
        return self._load_errors
