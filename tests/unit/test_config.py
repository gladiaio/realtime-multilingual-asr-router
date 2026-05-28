from pathlib import Path

import pytest
from pydantic import ValidationError

from realtime_multilingual_asr_router.config import Settings, get_settings


def test_defaults_load_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "LR_VAD_MODEL_PATH",
        "LR_ASR_MODELS_ROOT",
        "LR_LID_MODEL_PATH",
        "LR_SAMPLE_RATE",
        "LR_VAD_SILENCE_DURATION",
        "LR_ASR_FINAL_TAIL_SILENCE_SECONDS",
        "LR_LANGUAGE_SWITCH_CONFIDENCE_THRESHOLD",
        "LR_PROGRESSIVE_WINDOWS",
        "LR_VAD_SPEECH_PAD_MS",
        "LR_ASR_CHUNK_SIZE",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings()

    assert settings.sample_rate == 16000
    assert settings.vad_silence_duration == 0.2
    assert settings.vad_speech_pad_ms == 100
    assert settings.asr_final_tail_silence_seconds == 1.5
    assert settings.asr_token_duration_tolerance == 0.25
    assert settings.language_switch_confidence_threshold == 0.95
    assert settings.progressive_windows == [1, 2, 3, 5]
    assert settings.asr_chunk_size == 64
    assert settings.vad_model_path.as_posix().endswith("models/silero_vad/silero_vad.onnx")
    assert settings.lid_model_path.as_posix().endswith("models/voxLingua107-ecapa-tdnn")
    assert settings.asr_models_root.as_posix().endswith("models/streaming_transducers")


def test_env_overrides_with_lr_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LR_SAMPLE_RATE", "16000")
    monkeypatch.setenv("LR_VAD_SILENCE_DURATION", "0.4")
    monkeypatch.setenv("LR_VAD_SPEECH_PAD_MS", "100")
    monkeypatch.setenv("LR_ASR_FINAL_TAIL_SILENCE_SECONDS", "0.25")
    monkeypatch.setenv("LR_LANGUAGE_SWITCH_CONFIDENCE_THRESHOLD", "0.9")
    monkeypatch.setenv("LR_PROGRESSIVE_WINDOWS", "[2,4,6,8]")
    monkeypatch.setenv("LR_ASR_CHUNK_SIZE", "64")
    monkeypatch.setenv("LR_VAD_MODEL_PATH", "models/silero_vad/silero_vad.onnx")
    monkeypatch.setenv("LR_LID_MODEL_PATH", "models/voxLingua107-ecapa-tdnn")
    monkeypatch.setenv("LR_ASR_MODELS_ROOT", "models/streaming_transducers")

    settings = Settings()

    assert settings.sample_rate == 16000
    assert settings.vad_silence_duration == 0.4
    assert settings.vad_speech_pad_ms == 100
    assert settings.asr_final_tail_silence_seconds == 0.25
    assert settings.language_switch_confidence_threshold == 0.9
    assert settings.progressive_windows == [2, 4, 6, 8]
    assert settings.vad_model_path.as_posix().endswith("models/silero_vad/silero_vad.onnx")
    assert settings.lid_model_path.as_posix().endswith("models/voxLingua107-ecapa-tdnn")
    assert settings.asr_models_root.as_posix().endswith("models/streaming_transducers")


def test_invalid_values_raise_validation_errors() -> None:
    with pytest.raises(ValidationError) as exc:
        Settings(vad_silence_duration=0)
    assert "vad_silence_duration must be greater than 0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(vad_silence_duration=-0.1)
    assert "vad_silence_duration must be greater than 0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(asr_final_tail_silence_seconds=-0.1)
    assert "asr_final_tail_silence_seconds must be >= 0.0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(asr_token_duration_tolerance=-0.1)
    assert "asr_token_duration_tolerance must be >= 0.0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(vad_speech_pad_ms=-1)
    assert "vad_speech_pad_ms must be >= 0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(asr_models_root=Path())
    assert "model path must be a non-empty path" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(language_switch_confidence_threshold=-0.5)
    assert "confidence_threshold must be between 0.0 and 1.0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(language_switch_confidence_threshold=1.5)
    assert "confidence_threshold must be between 0.0 and 1.0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(sample_rate=0)
    assert "sample_rate must be greater than 0" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(sample_rate=8000)
    assert "sample_rate must be 16000 Hz for this project" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(progressive_windows=[])
    assert "progressive_windows must not be empty" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(progressive_windows=[-1, 2, 3])
    assert "progressive_windows must contain only positive values" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(progressive_windows=[10, 5, 1])
    assert "progressive_windows must be sorted in ascending order" in str(exc.value)


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()

    assert first is second
