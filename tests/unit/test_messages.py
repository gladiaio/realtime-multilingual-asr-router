import pytest
from pydantic import ValidationError


def test_start_message_round_trip() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    msg = StartMessage(type="start", languages=["en", "fr"], vad_silence_duration=0.2)
    assert msg.model_dump() == {
        "type": "start",
        "languages": ["en", "fr"],
        "vad_silence_duration": 0.2,
        "language_switch_confidence_threshold": None,
    }


def test_transcription_message_round_trip() -> None:
    from realtime_multilingual_asr_router.models.messages import (
        TokenTimestamp,
        TranscriptionMessage,
    )

    msg = TranscriptionMessage(
        text="hello",
        type="partial",
        language="en",
        timestamp=0.5,
        tokens=[TokenTimestamp(text="he", start=0.0, end=0.1)],
    )
    assert msg.model_dump() == {
        "text": "hello",
        "type": "partial",
        "language": "en",
        "timestamp": 0.5,
        "tokens": [{"text": "he", "start": 0.0, "end": 0.1}],
    }


def test_error_message_round_trip() -> None:
    from realtime_multilingual_asr_router.models.messages import ErrorMessage

    msg = ErrorMessage(type="error", code="INVALID_CONFIG", message="bad config")
    assert msg.model_dump() == {
        "type": "error",
        "code": "INVALID_CONFIG",
        "message": "bad config",
    }


def test_start_message_rejects_empty_list() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    with pytest.raises(ValidationError):
        StartMessage(type="start", languages=[], vad_silence_duration=0.2)


def test_start_message_rejects_whitespace_languages() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    with pytest.raises(ValidationError):
        StartMessage(type="start", languages=[" "], vad_silence_duration=0.2)


def test_start_message_rejects_invalid_vad_duration() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    with pytest.raises(ValidationError):
        StartMessage(type="start", languages=["en"], vad_silence_duration=0.0)


def test_start_message_accepts_language_switch_threshold() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    msg = StartMessage(
        type="start",
        languages=["en"],
        vad_silence_duration=0.2,
        language_switch_confidence_threshold=0.85,
    )
    assert msg.language_switch_confidence_threshold == 0.85


def test_start_message_rejects_invalid_language_switch_threshold() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    with pytest.raises(ValidationError):
        StartMessage(
            type="start",
            languages=["en"],
            vad_silence_duration=0.2,
            language_switch_confidence_threshold=1.5,
        )


def test_token_timestamp_rejects_end_before_start() -> None:
    from realtime_multilingual_asr_router.models.messages import TokenTimestamp

    with pytest.raises(ValidationError):
        TokenTimestamp(text="oops", start=0.5, end=0.2)


def test_transcription_message_rejects_negative_timestamp() -> None:
    from realtime_multilingual_asr_router.models.messages import TranscriptionMessage

    with pytest.raises(ValidationError):
        TranscriptionMessage(
            text="hello",
            type="final",
            language="en",
            timestamp=-0.1,
            tokens=[],
        )


def test_token_timestamp_rejects_negative_start() -> None:
    from realtime_multilingual_asr_router.models.messages import TokenTimestamp

    with pytest.raises(ValidationError):
        TokenTimestamp(text="test", start=-0.5, end=0.1)


def test_ready_message_round_trip() -> None:
    from realtime_multilingual_asr_router.models.messages import ReadyMessage

    msg = ReadyMessage(type="ready", session_id="abc123", languages=["en", "fr"])
    assert msg.model_dump() == {
        "type": "ready",
        "session_id": "abc123",
        "languages": ["en", "fr"],
    }


def test_finished_message_round_trip() -> None:
    from realtime_multilingual_asr_router.models.messages import FinishedMessage

    msg = FinishedMessage(type="finished")
    assert msg.model_dump() == {"type": "finished"}


def test_start_message_json_serialization() -> None:
    from realtime_multilingual_asr_router.models.messages import StartMessage

    msg = StartMessage(type="start", languages=["en", "fr"], vad_silence_duration=0.2)
    json_str = msg.model_dump_json()
    assert isinstance(json_str, str)
    assert '"en"' in json_str
    assert '"fr"' in json_str
    assert "0.2" in json_str


def test_transcription_message_accepts_empty_tokens() -> None:
    from realtime_multilingual_asr_router.models.messages import TranscriptionMessage

    msg = TranscriptionMessage(text="hello", type="partial", language="en", timestamp=0.5, tokens=[])
    assert msg.tokens == []
    assert msg.text == "hello"


def test_error_message_with_component_failure_code() -> None:
    from realtime_multilingual_asr_router.models.messages import ErrorMessage

    msg = ErrorMessage(type="error", code="COMPONENT_FAILURE", message="VAD crashed")
    assert msg.code == "COMPONENT_FAILURE"


def test_error_message_with_invalid_audio_code() -> None:
    from realtime_multilingual_asr_router.models.messages import ErrorMessage

    msg = ErrorMessage(type="error", code="INVALID_AUDIO", message="Bad format")
    assert msg.code == "INVALID_AUDIO"


def test_ready_message_rejects_empty_languages() -> None:
    from realtime_multilingual_asr_router.models.messages import ReadyMessage

    with pytest.raises(ValidationError):
        ReadyMessage(type="ready", session_id="abc123", languages=[])
