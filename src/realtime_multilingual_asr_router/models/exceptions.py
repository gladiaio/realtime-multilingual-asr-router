"""User-safe exception types for WebSocket error mapping."""

from __future__ import annotations


class ComponentError(RuntimeError):
    """Raised when a runtime component fails or is unavailable."""

    def __init__(self, component: str, message: str) -> None:
        super().__init__(message)
        self.component = component
        self.message = message


class InvalidAudioError(ValueError):
    """Raised when incoming audio bytes are invalid or malformed."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigurationError(ValueError):
    """Raised when start/configuration payload is invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
