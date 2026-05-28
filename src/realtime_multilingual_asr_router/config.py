from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings with environment variable support.

    All settings can be overridden via environment variables with LR_ prefix.
    Example: LR_VAD_SILENCE_DURATION=0.4

    Optional: copy `.env.example` to `.env` in the project root; pydantic-settings
    loads that file automatically when present.
    """

    model_config = SettingsConfigDict(
        env_prefix="LR_",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    vad_model_path: Path = Path("models/silero_vad/silero_vad.onnx")
    asr_models_root: Path = Path("models/streaming_transducers")
    lid_model_path: Path = Path("models/voxLingua107-ecapa-tdnn")

    sample_rate: int = 16000
    asr_chunk_size: Literal[16, 32, 64, 128] = 64
    vad_silence_duration: float = 0.2
    vad_speech_pad_ms: int = 100
    asr_final_tail_silence_seconds: float = 1.5
    asr_token_duration_tolerance: float = 0.25
    language_switch_confidence_threshold: float = 0.95
    progressive_windows: list[int] = Field(default_factory=lambda: [1, 2, 3, 5])

    @field_validator("vad_model_path", "lid_model_path", "asr_models_root")
    @classmethod
    def _validate_model_path(cls, value: Path) -> Path:
        if value.as_posix().strip() in {"", "."}:
            raise ValueError("model path must be a non-empty path")
        return value

    @field_validator("asr_chunk_size", mode="before")
    @classmethod
    def _coerce_asr_chunk_size(cls, value: object) -> int:
        if isinstance(value, str):
            value = value.strip()
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("asr_chunk_size must be 16, 32, 64, or 128") from exc
        if parsed not in (16, 32, 64, 128):
            raise ValueError("asr_chunk_size must be 16, 32, 64, or 128")
        return parsed

    @field_validator("vad_silence_duration")
    @classmethod
    def _validate_vad_silence_duration(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("vad_silence_duration must be greater than 0")
        return value

    @field_validator("vad_speech_pad_ms")
    @classmethod
    def _validate_vad_speech_pad_ms(cls, value: int) -> int:
        if value < 0:
            raise ValueError("vad_speech_pad_ms must be >= 0")
        return int(value)

    @field_validator("asr_final_tail_silence_seconds")
    @classmethod
    def _validate_asr_final_tail_silence_seconds(cls, value: float) -> float:
        if value < 0:
            raise ValueError("asr_final_tail_silence_seconds must be >= 0.0")
        return value

    @field_validator("asr_token_duration_tolerance")
    @classmethod
    def _validate_asr_token_duration_tolerance(cls, value: float) -> float:
        if value < 0:
            raise ValueError("asr_token_duration_tolerance must be >= 0.0")
        return value

    @field_validator("language_switch_confidence_threshold")
    @classmethod
    def _validate_confidence_threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        return value

    @field_validator("sample_rate")
    @classmethod
    def _validate_sample_rate(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("sample_rate must be greater than 0")
        if value != 16000:
            raise ValueError("sample_rate must be 16000 Hz for this project")
        return value

    @field_validator("progressive_windows")
    @classmethod
    def _validate_progressive_windows(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("progressive_windows must not be empty")
        if any(w <= 0 for w in value):
            raise ValueError("progressive_windows must contain only positive values")
        if value != sorted(value):
            raise ValueError("progressive_windows must be sorted in ascending order")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
