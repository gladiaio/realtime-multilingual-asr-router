"""Pydantic v2 wire-format schemas for WebSocket control + event messages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StartMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["start"] = "start"
    languages: list[str]
    vad_silence_duration: float
    language_switch_confidence_threshold: float | None = None

    @field_validator("languages", mode="before")
    @classmethod
    def _normalize_languages(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("languages must not be empty")
        normalized = []
        for language in value:
            if not isinstance(language, str):
                raise ValueError("languages must contain only strings")
            stripped = language.strip()
            if not stripped:
                raise ValueError("languages must not contain empty values")
            normalized.append(stripped)
        return normalized

    @field_validator("vad_silence_duration")
    @classmethod
    def _validate_vad_silence_duration(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("vad_silence_duration must be greater than 0")
        return value

    @field_validator("language_switch_confidence_threshold")
    @classmethod
    def _validate_language_switch_confidence_threshold(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not 0.0 <= value <= 1.0:
            raise ValueError("language_switch_confidence_threshold must be between 0.0 and 1.0")
        return value


class ReadyMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["ready"] = "ready"
    session_id: str
    languages: list[str]

    @field_validator("languages", mode="before")
    @classmethod
    def _validate_languages(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("languages must not be empty")
        return value


class TokenTimestamp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    start: float
    end: float

    @model_validator(mode="after")
    def _validate_range(self) -> TokenTimestamp:
        if self.start < 0:
            raise ValueError("start must be >= 0")
        if self.end < self.start:
            raise ValueError("end must be >= start")
        return self


class TranscriptionMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    type: Literal["partial", "final"]
    language: str
    timestamp: float
    tokens: list[TokenTimestamp] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp(cls, value: float) -> float:
        if value < 0:
            raise ValueError("timestamp must be >= 0")
        return value


class ErrorMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["error"] = "error"
    code: str
    message: str


class FinishedMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["finished"] = "finished"
