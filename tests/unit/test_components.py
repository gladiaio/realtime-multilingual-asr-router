"""Tests for component loading and language discovery."""

from pathlib import Path

import pytest

from realtime_multilingual_asr_router.components import (
    _discover_kroko_language_paths,
    _is_kroko_model_dir,
    load_components,
)


def test_is_kroko_model_dir_with_all_required_files(tmp_path: Path) -> None:
    """Test that a directory with all required Kroko files is recognized."""
    model_dir = tmp_path / "en"
    model_dir.mkdir()

    # Create all required files
    for filename in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
        (model_dir / filename).touch()

    assert _is_kroko_model_dir(model_dir) is True


def test_is_kroko_model_dir_with_missing_files(tmp_path: Path) -> None:
    """Test that a directory missing required files is not recognized."""
    model_dir = tmp_path / "en"
    model_dir.mkdir()

    # Only create some files
    (model_dir / "encoder.onnx").touch()
    (model_dir / "decoder.onnx").touch()
    # Missing joiner.onnx and tokens.txt

    assert _is_kroko_model_dir(model_dir) is False


def test_is_kroko_model_dir_nonexistent_path(tmp_path: Path) -> None:
    """Test that a nonexistent path returns False."""
    nonexistent = tmp_path / "does_not_exist"
    assert _is_kroko_model_dir(nonexistent) is False


def test_discover_kroko_model_paths_finds_multiple_languages(tmp_path: Path) -> None:
    """Test that discovery finds all valid Kroko model directories."""
    chunk_root = tmp_path / "16"
    chunk_root.mkdir()

    # Create multiple language directories with complete model files
    for lang in ("en", "fr", "es", "it", "de"):
        lang_dir = chunk_root / lang
        lang_dir.mkdir()
        for filename in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
            (lang_dir / filename).touch()

    # Create an invalid directory (missing files)
    invalid_dir = chunk_root / "invalid"
    invalid_dir.mkdir()
    (invalid_dir / "encoder.onnx").touch()  # Only one file

    # Create a non-directory file
    (chunk_root / "readme.txt").touch()

    discovered = _discover_kroko_language_paths(chunk_root)

    assert set(discovered.keys()) == {"en", "fr", "es", "it", "de"}
    assert discovered["en"] == chunk_root / "en"
    assert discovered["fr"] == chunk_root / "fr"
    assert "invalid" not in discovered


def test_discover_kroko_model_paths_empty_directory(tmp_path: Path) -> None:
    """Test that discovery returns empty dict for empty directory."""
    chunk_root = tmp_path / "16"
    chunk_root.mkdir()
    discovered = _discover_kroko_language_paths(chunk_root)
    assert discovered == {}


def test_discover_kroko_model_paths_nonexistent_root() -> None:
    """Test that discovery returns empty dict for nonexistent root."""
    nonexistent = Path("/nonexistent/path/to/models")
    discovered = _discover_kroko_language_paths(nonexistent)
    assert discovered == {}


def test_discover_kroko_model_paths_returns_sorted_languages(tmp_path: Path) -> None:
    """Test that discovered languages are sorted alphabetically."""
    chunk_root = tmp_path / "16"
    chunk_root.mkdir()
    # Create directories in non-alphabetical order
    for lang in ("sv", "de", "en", "pt", "fr"):
        lang_dir = chunk_root / lang
        lang_dir.mkdir()
        for filename in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
            (lang_dir / filename).touch()

    discovered = _discover_kroko_language_paths(chunk_root)

    # Check that keys are in sorted order
    assert list(discovered.keys()) == ["de", "en", "fr", "pt", "sv"]


def test_load_components_with_missing_lid_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that load_components handles missing LID model gracefully."""
    # Clear the settings cache and set env vars to point to nonexistent paths
    from realtime_multilingual_asr_router.config import get_settings

    get_settings.cache_clear()

    # Point to nonexistent paths for testing error handling
    monkeypatch.setenv("LR_ASR_MODELS_ROOT", str(tmp_path / "nonexistent_asr"))
    monkeypatch.setenv("LR_LID_MODEL_PATH", str(tmp_path / "nonexistent_lid"))
    # Keep VAD path valid to avoid VAD fallback behavior
    monkeypatch.setenv("LR_VAD_MODEL_PATH", "models/silero_vad/silero_vad.onnx")

    registry = load_components()

    # LID should fail to load
    assert registry.lid is None
    assert "lid" in registry.errors
    assert "directory missing or empty" in registry.errors["lid"].lower()

    # Clean up cache for other tests
    get_settings.cache_clear()


def test_load_components_with_empty_asr_models_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that load_components handles empty ASR models root."""
    from realtime_multilingual_asr_router.config import get_settings

    get_settings.cache_clear()

    # Create empty directory
    empty_dir = tmp_path / "empty_asr_root"
    empty_dir.mkdir()

    monkeypatch.setenv("LR_ASR_MODELS_ROOT", str(empty_dir))
    monkeypatch.setenv("LR_VAD_MODEL_PATH", str(tmp_path / "nonexistent_vad.onnx"))
    monkeypatch.setenv("LR_LID_MODEL_PATH", str(tmp_path / "nonexistent_lid"))

    registry = load_components()

    assert registry.asr_model_manager is None
    assert "asr" in registry.errors
    assert "no asr model" in registry.errors["asr"].lower()

    # Clean up cache for other tests
    get_settings.cache_clear()
