from __future__ import annotations

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from realtime_multilingual_asr_router.api.websocket import _apply_language_switch
from realtime_multilingual_asr_router.api.websocket import router as websocket_router
from realtime_multilingual_asr_router.asr import ASRStreamResult
from realtime_multilingual_asr_router.audio.buffer import AudioBuffer
from realtime_multilingual_asr_router.components import ComponentsRegistry
from realtime_multilingual_asr_router.coordinator.coordinator import Coordinator
from realtime_multilingual_asr_router.coordinator.sample_clock import SampleClock
from realtime_multilingual_asr_router.coordinator.state import LanguageSwitchDetectedEvent, SessionState
from realtime_multilingual_asr_router.coordinator.timestamp_utils import SampleTokenTimestamp
from realtime_multilingual_asr_router.lid.voxlingua import LIDResult
from realtime_multilingual_asr_router.rollback.engine import RollbackEngine

pytestmark = pytest.mark.integration


class _NoopVADStream:
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        return []

    def reset(self) -> None:
        return None


class _BoundaryVADStream:
    def process_samples(self, audio: np.ndarray, *, start_sample: int) -> list[int]:
        return [start_sample + audio.size]

    def reset(self) -> None:
        return None


class _NoopVAD:
    def create_stream(self, *, vad_silence_duration: float | None = None) -> _NoopVADStream:
        return _NoopVADStream()


class _BoundaryVAD:
    def create_stream(self, *, vad_silence_duration: float | None = None) -> _BoundaryVADStream:
        return _BoundaryVADStream()


class _FakeASRStream:
    def __init__(self, text: str) -> None:
        self._text = text
        self._seen_audio = False

    def accept_samples(self, audio: np.ndarray) -> None:
        if audio.size:
            self._seen_audio = True

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        if not self._seen_audio:
            return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)
        return ASRStreamResult(
            text=self._text,
            tokens=[self._text],
            timestamps=[0.1],
            is_final=False,
        )

    def finish_stream(self) -> ASRStreamResult:
        result = self.get_result()
        return ASRStreamResult(
            text=result.text,
            tokens=result.tokens,
            timestamps=result.timestamps,
            is_final=True,
        )


class _FakeASR:
    def __init__(self, text: str) -> None:
        self._text = text

    def create_stream(self) -> _FakeASRStream:
        return _FakeASRStream(self._text)


class _LanguageASRStream:
    def __init__(self, language: str) -> None:
        self._language = language
        self._seen_audio = False

    def accept_samples(self, audio: np.ndarray) -> None:
        if audio.size:
            self._seen_audio = True

    def decode_available(self) -> None:
        return None

    def get_result(self) -> ASRStreamResult:
        if not self._seen_audio:
            return ASRStreamResult(text="", tokens=[], timestamps=[], is_final=False)
        text = f"partial-{self._language}"
        return ASRStreamResult(
            text=text,
            tokens=[text],
            timestamps=[0.1],
            is_final=False,
        )

    def finish_stream(self) -> ASRStreamResult:
        text = f"final-{self._language}"
        return ASRStreamResult(
            text=text,
            tokens=[text],
            timestamps=[0.1],
            is_final=True,
        )


class _LanguageASR:
    def __init__(self, language: str) -> None:
        self._language = language

    def create_stream(self) -> _LanguageASRStream:
        return _LanguageASRStream(self._language)


class _SwitchingLID:
    def classify(self, audio: np.ndarray, sample_rate: int) -> LIDResult:
        return LIDResult(language="es", confidence=0.95, top_k=None)

    def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
        result = self.classify(audio, sample_rate)
        if result.language not in allowed_languages:
            return LIDResult(language=allowed_languages[0], confidence=result.confidence, top_k=None)
        return result


def _make_session(*, languages: list[str]) -> SessionState:
    sample_clock = SampleClock(sample_rate=16000)
    audio_buffer = AudioBuffer(session_id="reinference")
    return SessionState(
        session_id="reinference",
        languages=languages,
        vad_silence_duration=0.5,
        language_switch_confidence_threshold=0.9,
        sample_clock=sample_clock,
        audio_buffer=audio_buffer,
    )


def _app_with_registry(registry: ComponentsRegistry) -> FastAPI:
    app = FastAPI()
    app.state.components = registry
    app.include_router(websocket_router)
    return app


def test_reinference_switch_rolls_back_and_emits_corrected_partial() -> None:
    session_state = _make_session(languages=["en", "es"])
    session_state.reset_segment(1000)
    sample_rate = session_state.sample_clock.sample_rate
    audio = np.ones(1000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=1000)
    session_state.sample_clock.advance(2000)

    session_state.add_transcription(
        text="keep",
        type="final",
        language="en",
        sample_start=500,
        tokens=[SampleTokenTimestamp(text="keep", start_sample=500, end_sample=600)],
    )
    session_state.add_transcription(
        text="remove",
        type="partial",
        language="en",
        sample_start=1000,
        tokens=[SampleTokenTimestamp(text="remove", start_sample=1000, end_sample=1100)],
    )

    asr_models = {"en": _FakeASR("old"), "es": _FakeASR("nuevo")}
    asr_stream = asr_models["en"].create_stream()
    coordinator = Coordinator(
        session_state,
        vad_stream=_NoopVADStream(),
        asr_stream=asr_stream,
        sample_rate=sample_rate,
    )
    switch_event = LanguageSwitchDetectedEvent(
        session_id=session_state.session_id,
        from_language="en",
        to_language="es",
        confidence=0.95,
        window_seconds=1,
        window_label="1s",
        boundary_sample=1000,
        detected_at_sample=2000,
    )

    new_model, new_stream, corrected = _apply_language_switch(
        switch_event=switch_event,
        session_state=session_state,
        coordinator=coordinator,
        rollback_engine=RollbackEngine(),
        model_manager=None,
        fallback_models=asr_models,
        sample_rate=sample_rate,
        audio_end_sample=2000,
        token_duration_tolerance=0.25,
    )

    assert session_state.current_language == "es"
    assert new_model is asr_models["es"]
    assert new_stream is not asr_stream
    assert corrected is not None
    assert corrected.type == "partial"
    assert corrected.language == "es"

    remaining = session_state.transcription_buffer
    assert len(remaining) == 2
    assert remaining[0].text == "keep"
    assert remaining[0].sample_start == 500
    assert remaining[1].language == "es"
    assert remaining[1].type == "partial"
    assert remaining[1].sample_start == 1000


def test_reinference_missing_buffer_still_switches_stream() -> None:
    session_state = _make_session(languages=["en", "es"])
    session_state.reset_segment(1000)
    sample_rate = session_state.sample_clock.sample_rate

    session_state.add_transcription(
        text="remove",
        type="partial",
        language="en",
        sample_start=1000,
        tokens=[SampleTokenTimestamp(text="remove", start_sample=1000, end_sample=1100)],
    )

    asr_models = {"en": _FakeASR("old"), "es": _FakeASR("nuevo")}
    asr_stream = asr_models["en"].create_stream()
    coordinator = Coordinator(
        session_state,
        vad_stream=_NoopVADStream(),
        asr_stream=asr_stream,
        sample_rate=sample_rate,
    )
    switch_event = LanguageSwitchDetectedEvent(
        session_id=session_state.session_id,
        from_language="en",
        to_language="es",
        confidence=0.95,
        window_seconds=1,
        window_label="1s",
        boundary_sample=1000,
        detected_at_sample=1500,
    )

    _, new_stream, corrected = _apply_language_switch(
        switch_event=switch_event,
        session_state=session_state,
        coordinator=coordinator,
        rollback_engine=RollbackEngine(),
        model_manager=None,
        fallback_models=asr_models,
        sample_rate=sample_rate,
        audio_end_sample=1500,
        token_duration_tolerance=0.25,
    )

    assert corrected is None
    assert session_state.current_language == "es"
    assert new_stream is not asr_stream
    assert session_state.transcription_buffer == []


def test_final_emitted_after_segment_language_decision(monkeypatch: pytest.MonkeyPatch) -> None:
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
            },
        )(),
    )

    registry = ComponentsRegistry(
        vad=_BoundaryVAD(),
        asr_model_manager=type(
            "_Manager",
            (),
            {
                "languages": lambda self: ["en", "es"],
                "get": lambda self, code: {"en": _LanguageASR("en"), "es": _LanguageASR("es")}[code],
            },
        )(),
        lid=_SwitchingLID(),
        errors={},
    )
    app = _app_with_registry(registry)

    with TestClient(app) as client, client.websocket_connect("/ws/transcribe") as ws:
        ws.send_json({"type": "start", "languages": ["en", "es"], "vad_silence_duration": 0.5})
        ws.receive_json()

        audio = np.ones(8, dtype=np.float32).tobytes()
        ws.send_bytes(audio)

        message = ws.receive_json()
        if message["type"] == "partial":
            message = ws.receive_json()
        assert message["type"] == "final"
        assert message["language"] == "es"
        assert message["text"] == "final-es"

        ws.send_json({"type": "finished"})


def test_race_safety_switch_queued_not_applied_in_callback() -> None:
    """Switch events recorded in the LID callback are applied in the main loop."""
    session_state = _make_session(languages=["en", "es"])
    session_state.reset_segment(1000)

    # Simulate LID callback recording a switch event
    from realtime_multilingual_asr_router.coordinator.state import LanguageSwitchDetectedEvent

    switch_event = LanguageSwitchDetectedEvent(
        session_id=session_state.session_id,
        from_language="en",
        to_language="es",
        confidence=0.95,
        window_seconds=1,
        window_label="1s",
        boundary_sample=1000,
        detected_at_sample=2000,
    )

    # Record switch event (simulates what LID callback does)
    session_state.record_language_switch_event(switch_event)

    # Verify event is queued, not applied
    assert session_state.current_language == "en"  # Still old language
    assert session_state.latest_language_switch_event() == switch_event  # Event queued

    # Pop event (simulates main loop consuming it)
    popped = session_state.pop_latest_language_switch_event()
    assert popped == switch_event
    assert session_state.latest_language_switch_event() is None  # Consumed


def test_structured_logging_format(caplog: pytest.LogCaptureFixture) -> None:
    """Re-inference logs include structured fields."""
    import logging

    caplog.set_level(logging.INFO)

    session_state = _make_session(languages=["en", "es"])
    session_state.reset_segment(1000)
    sample_rate = session_state.sample_clock.sample_rate
    audio = np.ones(1000, dtype=np.float32)
    session_state.audio_buffer.add_chunk(audio, sample_offset=1000)
    session_state.sample_clock.advance(2000)

    asr_models = {"en": _FakeASR("old"), "es": _FakeASR("nuevo")}
    asr_stream = asr_models["en"].create_stream()
    coordinator = Coordinator(
        session_state,
        vad_stream=_NoopVADStream(),
        asr_stream=asr_stream,
        sample_rate=sample_rate,
    )
    switch_event = LanguageSwitchDetectedEvent(
        session_id=session_state.session_id,
        from_language="en",
        to_language="es",
        confidence=0.95,
        window_seconds=1,
        window_label="1s",
        boundary_sample=1000,
        detected_at_sample=2000,
    )

    _apply_language_switch(
        switch_event=switch_event,
        session_state=session_state,
        coordinator=coordinator,
        rollback_engine=RollbackEngine(),
        model_manager=None,
        fallback_models=asr_models,
        sample_rate=sample_rate,
        audio_end_sample=2000,
        token_duration_tolerance=0.25,
    )

    # Verify structured log format
    log_found = False
    for record in caplog.records:
        if "re_inference_complete" in record.message:
            log_found = True
            # Verify required fields are present
            assert "session_id=" in record.message
            assert "component=Coordinator" in record.message
            assert "event=re_inference_complete" in record.message
            assert "language=es" in record.message
            assert "sample_range=1000-2000" in record.message
            assert "duration_ms=" in record.message
            break

    assert log_found, "Expected re_inference_complete log not found"
