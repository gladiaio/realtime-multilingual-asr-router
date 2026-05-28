from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from realtime_multilingual_asr_router.api.websocket import router as websocket_router
from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.components import ComponentsRegistry
from realtime_multilingual_asr_router.lid.voxlingua import LIDResult

"""WebSocket integration tests for code-switching behavior."""

pytestmark = pytest.mark.integration


class _DeterministicVADStream:
    def __init__(self, boundaries: list[int]) -> None:
        self._boundaries = list(boundaries)

    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        end_sample = start_sample + audio.size
        hits = [b for b in self._boundaries if start_sample < b <= end_sample]
        self._boundaries = [b for b in self._boundaries if b > end_sample]
        return hits

    def reset(self) -> None:
        return None


class _DeterministicVAD:
    def __init__(self, boundaries: list[int]) -> None:
        self._boundaries = list(boundaries)

    def create_stream(self, *, vad_silence_duration: float | None = None) -> _DeterministicVADStream:
        return _DeterministicVADStream(self._boundaries)


class _LanguageASRStream:
    def __init__(self, language: str) -> None:
        self._language = language
        self._seen_audio = False
        self._audio_cursor = 0.0

    def accept_samples(self, audio: np.ndarray) -> None:
        if audio.size:
            self._seen_audio = True
            self._audio_cursor += audio.size / 16000.0

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        if not self._seen_audio:
            return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)
        text = f"partial-{self._language}"
        return ASRStreamResult(
            text=text,
            tokens=[text],
            timestamps=[float(self._audio_cursor)],
            is_final=False,
        )

    def finish_stream(self) -> ASRStreamResult:
        text = f"final-{self._language}"
        return ASRStreamResult(
            text=text,
            tokens=[text],
            timestamps=[float(self._audio_cursor)],
            is_final=True,
        )


class _LanguageASR:
    def __init__(self, language: str) -> None:
        self._language = language

    def create_stream(self) -> _LanguageASRStream:
        return _LanguageASRStream(self._language)


class _SwitchingLID:
    def classify(self, audio: np.ndarray, sample_rate: int) -> LIDResult:
        window_seconds = audio.size / sample_rate
        if window_seconds >= 2:
            return LIDResult(language="fr", confidence=0.95, top_k=None)
        return LIDResult(language="en", confidence=0.2, top_k=None)

    def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
        result = self.classify(audio, sample_rate)
        if result.language not in allowed_languages:
            return LIDResult(language=allowed_languages[0], confidence=result.confidence, top_k=None)
        return result


def _load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a mono WAV fixture and normalize samples to float32."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        frame_count = wav_file.getnframes()
        frames = wav_file.readframes(frame_count)

    if channels != 1:
        raise ValueError("Expected mono WAV fixture")
    if sample_width == 2:
        dtype = np.int16
        scale = 32768.0
    elif sample_width == 4:
        dtype = np.int32
        scale = 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    audio = np.frombuffer(frames, dtype=dtype).astype(np.float32) / scale
    return audio, sample_rate


def _app_with_registry(registry: ComponentsRegistry) -> FastAPI:
    app = FastAPI()
    app.state.components = registry
    app.include_router(websocket_router)
    return app


def test_ws_transcribe_codeswitch_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "realtime_multilingual_asr_router.api.websocket.get_settings",
        lambda: type(
            "_Settings",
            (),
            {
                "asr_final_tail_silence_seconds": 0.0,
                "asr_token_duration_tolerance": 0.25,
                "language_switch_confidence_threshold": 0.8,
                "progressive_windows": [1, 2],
                "sample_rate": 16000,
            },
        )(),
    )

    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "audio" / "code_switch_bruno.wav"
    if not fixture_path.exists():
        pytest.skip(f"Test fixture missing at {fixture_path}")

    audio, sample_rate = _load_mono_wav(fixture_path)
    if sample_rate != 16000:
        pytest.skip("Expected 16kHz fixture for deterministic boundaries")

    boundary_samples = [int(sample_rate * 2), int(sample_rate * 5)]
    chunk_size = 1600
    pad_needed = boundary_samples[-1] + chunk_size - len(audio)
    if pad_needed > 0:
        audio = np.pad(audio, (0, pad_needed), mode="constant")

    registry = ComponentsRegistry(
        vad=_DeterministicVAD(boundaries=boundary_samples),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en", "fr"],
                "get": lambda self, code: {"en": _LanguageASR("en"), "fr": _LanguageASR("fr")}[code],
            },
        )(),
        lid=_SwitchingLID(),
        errors={},
    )
    app = _app_with_registry(registry)

    messages: list[dict[str, object]] = []
    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en", "fr"], "vad_silence_duration": 0.5})
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        cursor = 0
        while cursor < len(audio):
            chunk = audio[cursor : cursor + chunk_size].astype(np.float32)
            cursor += chunk_size
            chunk_bytes = chunk.tobytes()
            assert len(chunk_bytes) % 4 == 0
            ws.send_bytes(chunk_bytes)

        # Signal end of stream
        ws.send_json({"type": "finished"})
        safety_counter = 0
        max_messages = 100
        while safety_counter < max_messages:
            try:
                msg = ws.receive_json()
                messages.append(msg)
                if msg.get("type") == "final" and msg.get("language") == "fr":
                    break
            except Exception:
                break
            safety_counter += 1

    partials = [m for m in messages if m.get("type") == "partial"]
    finals = [m for m in messages if m.get("type") == "final"]

    assert partials, "Expected at least one partial message"
    assert finals, "Expected at least one final message"

    # Verify language switched from EN partials to FR partials.
    en_partial_index = next(
        (index for index, msg in enumerate(messages) if msg.get("type") == "partial" and msg.get("language") == "en"),
        None,
    )
    assert en_partial_index is not None, "Expected at least one English partial"

    fr_partial_index = next(
        (index for index, msg in enumerate(messages) if msg.get("type") == "partial" and msg.get("language") == "fr"),
        None,
    )
    assert fr_partial_index is not None, "Expected at least one French partial"

    assert fr_partial_index > en_partial_index, "French partial must come after English partial"

    last_en_partial = messages[en_partial_index]
    first_fr_partial = messages[fr_partial_index]

    en_timestamp = last_en_partial.get("timestamp", 0.0)
    if isinstance(en_timestamp, list):
        en_timestamp = en_timestamp[0] if en_timestamp else 0.0

    fr_timestamp = first_fr_partial.get("timestamp", 0.0)
    if isinstance(fr_timestamp, list):
        fr_timestamp = fr_timestamp[0] if fr_timestamp else 0.0

    assert isinstance(en_timestamp, (int, float)), "EN timestamp should be a number"
    assert isinstance(fr_timestamp, (int, float)), "FR timestamp should be a number"

    assert abs(en_timestamp - fr_timestamp) < 5.0, "Timestamps should be within segment duration"

    # Verify finals are consistent with segment language.
    final_fr = next((msg for msg in finals if msg.get("language") == "fr"), None)
    assert final_fr is not None, "Expected French final"
    assert final_fr.get("type") == "final"
    assert final_fr.get("text") or final_fr.get("tokens")

    final_fr_index = messages.index(final_fr)
    assert final_fr_index > fr_partial_index, "Final should come after corrected partial"


def test_ws_transcribe_wire_format_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rejection of misaligned audio bytes."""
    app = _app_with_registry(
        ComponentsRegistry(
            vad=_DeterministicVAD(boundaries=[]),
            asr_models={},
            lid=_SwitchingLID(),
            errors={},
        )
    )

    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en"], "vad_silence_duration": 0.5})
        ws.receive_json()
        ws.send_bytes(b"\x00\x00\x00")

        try:
            msg = ws.receive_json()
        except Exception:
            return

        assert msg.get("type") == "error" or "misaligned" in str(msg).lower()
