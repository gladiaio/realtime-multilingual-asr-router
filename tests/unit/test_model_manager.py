import logging
from pathlib import Path

import pytest

from realtime_multilingual_asr_router.asr.model_manager import ModelManager


class FakeModel:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)


def test_loads_models_and_sets_active(caplog: pytest.LogCaptureFixture) -> None:
    model_paths = {
        "en": Path("/models/en"),
        "fr": Path("/models/fr"),
        "es": Path("/models/es"),
    }

    with caplog.at_level(logging.INFO, logger="realtime_multilingual_asr_router.asr.model_manager"):
        manager = ModelManager(model_paths, model_factory=FakeModel)

    assert set(manager.languages()) == {"en", "fr", "es"}
    assert manager.active_language == "en"
    assert manager.active_model is manager.get("en")
    assert "component=ModelManager | event=model_loaded | language=en" in caplog.text
    assert "component=ModelManager | event=model_loaded | language=fr" in caplog.text
    assert "component=ModelManager | event=model_loaded | language=es" in caplog.text


def test_switch_language_updates_active_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    model_paths = {"en": Path("en"), "fr": Path("fr")}
    manager = ModelManager(model_paths, model_factory=FakeModel)

    with caplog.at_level(logging.INFO, logger="realtime_multilingual_asr_router.asr.model_manager"):
        model = manager.switch_language("fr")

    assert model is manager.get("fr")
    assert manager.active_language == "fr"
    assert "component=ModelManager | event=model_switched | from=en | to=fr" in caplog.text


def test_switch_to_same_language_does_not_log(caplog: pytest.LogCaptureFixture) -> None:
    model_paths = {"en": Path("en"), "fr": Path("fr")}
    manager = ModelManager(model_paths, model_factory=FakeModel)

    assert manager.active_language == "en"

    with caplog.at_level(logging.INFO, logger="realtime_multilingual_asr_router.asr.model_manager"):
        model = manager.switch_language("en")

    assert model is manager.get("en")
    assert manager.active_language == "en"
    assert "component=ModelManager | event=model_switched" not in caplog.text


def test_unknown_language_raises_value_error() -> None:
    manager = ModelManager({"en": Path("en")}, model_factory=FakeModel)

    with pytest.raises(ValueError, match="Unknown language code: de"):
        manager.switch_language("de")

    with pytest.raises(ValueError, match="Unknown language code: de"):
        manager.get("de")


def test_load_errors_are_recorded_and_failed_models_are_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model_paths = {"en": Path("en"), "fr": Path("fr"), "es": Path("es")}

    def flaky_factory(path: Path) -> FakeModel:
        if path.name == "fr":
            raise RuntimeError("boom")
        return FakeModel(path)

    with caplog.at_level(logging.ERROR, logger="realtime_multilingual_asr_router.asr.model_manager"):
        manager = ModelManager(model_paths, model_factory=flaky_factory)

    assert set(manager.languages()) == {"en", "es"}
    assert manager.load_errors == {"fr": "boom"}
    assert "component=ModelManager | event=model_load_failed | language=fr" in caplog.text


def test_initial_language_sets_active_model() -> None:
    model_paths = {"en": Path("en"), "fr": Path("fr"), "es": Path("es")}
    manager = ModelManager(model_paths, model_factory=FakeModel, initial_language="es")

    assert manager.active_language == "es"
    assert manager.active_model is manager.get("es")


def test_initial_language_falls_back_if_not_loaded() -> None:
    model_paths = {"en": Path("en"), "fr": Path("fr")}
    # Request "de" as initial but it doesn't exist - should fall back to first loaded
    manager = ModelManager(model_paths, model_factory=FakeModel, initial_language="de")

    assert manager.active_language == "en"  # First loaded model
    assert manager.active_model is manager.get("en")


def test_sample_rate_must_be_16000() -> None:
    model_paths = {"en": Path("en")}

    with pytest.raises(ValueError, match="sample_rate must be 16000 Hz"):
        ModelManager(model_paths, model_factory=FakeModel, sample_rate=8000)

    with pytest.raises(ValueError, match="sample_rate must be 16000 Hz"):
        ModelManager(model_paths, model_factory=FakeModel, sample_rate=48000)
