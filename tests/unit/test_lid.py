import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.lid import LIDResult, VoxLinguaLID

pytestmark = pytest.mark.slow

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "audio"
AUDIO_FIXTURE = FIXTURES_DIR / "1684.wav"


def _load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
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


def _model_available(model_dir: Path) -> bool:
    return model_dir.exists() and any(model_dir.iterdir())


def test_voxlingua_lid_loads_model() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)

    assert lid.sample_rate == settings.sample_rate


def test_voxlingua_lid_returns_probability_confidence() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    result = lid.classify(audio, sample_rate=sample_rate)

    assert isinstance(result, LIDResult)
    assert isinstance(result.language, str)
    assert result.language.strip() != ""
    assert 0.0 <= result.confidence <= 1.0


def test_voxlingua_lid_confidence_increases_with_more_audio() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    min_required = int(sample_rate * 3)
    if len(audio) < min_required:
        pytest.skip("Fixture audio too short for confidence window comparison")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)

    one_second = int(sample_rate * 1)
    three_seconds = int(sample_rate * 3)
    ten_seconds = int(sample_rate * 10)

    audio_1s = audio[:one_second]
    audio_3s = audio[:three_seconds]
    audio_10s = audio[: min(len(audio), ten_seconds)]

    conf_1s = lid.classify(audio_1s, sample_rate=sample_rate).confidence
    conf_3s = lid.classify(audio_3s, sample_rate=sample_rate).confidence
    conf_10s = lid.classify(audio_10s, sample_rate=sample_rate).confidence

    assert conf_3s + 0.02 >= conf_1s
    assert conf_10s + 0.02 >= conf_3s


def test_voxlingua_lid_inference_is_reasonably_fast() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    min_required = int(sample_rate * 3)
    if len(audio) < min_required:
        pytest.skip("Fixture audio too short for inference timing")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    chunk = audio[:min_required]

    start_time = time.perf_counter()
    lid.classify(chunk, sample_rate=sample_rate)
    elapsed = time.perf_counter() - start_time

    # CI environments typically have less compute resources, allow 1.5s threshold
    # Local development should complete within 1.0s on CPU
    threshold = 1.5 if os.getenv("CI") else 1.0
    assert elapsed <= threshold, f"Inference took {elapsed:.3f}s (threshold {threshold:.2f}s)"


# Error Handling Tests


def test_voxlingua_lid_rejects_invalid_sample_rate_in_init() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    with pytest.raises(ValueError, match="sample_rate must be 16000"):
        VoxLinguaLID(model_dir=settings.lid_model_path, sample_rate=8000)


def test_voxlingua_lid_rejects_invalid_sample_rate_in_classify() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    audio = np.random.randn(16000).astype(np.float32)

    with pytest.raises(ValueError, match="sample_rate must be 16000"):
        lid.classify(audio, sample_rate=8000)


def test_voxlingua_lid_rejects_2d_audio() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    audio_2d = np.random.randn(2, 16000).astype(np.float32)

    with pytest.raises(ValueError, match="audio must be a 1D mono float32 array"):
        lid.classify(audio_2d, sample_rate=16000)


def test_voxlingua_lid_rejects_empty_model_directory() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        empty_dir = Path(tmpdir) / "empty_model"
        empty_dir.mkdir()

        with pytest.raises(FileNotFoundError, match="missing or empty"):
            VoxLinguaLID(model_dir=empty_dir)


def test_voxlingua_lid_rejects_missing_model_directory(tmp_path: Path) -> None:
    nonexistent_dir = tmp_path / "definitely_does_not_exist_voxlingua"

    with pytest.raises(FileNotFoundError, match="missing or empty"):
        VoxLinguaLID(model_dir=nonexistent_dir)


def test_voxlingua_lid_handles_very_short_audio() -> None:
    """Test that LID handles very short audio (< 1s) without crashing."""
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    # 0.5s of audio
    short_audio = np.random.randn(8000).astype(np.float32)

    # Should not crash, though confidence may be low
    result = lid.classify(short_audio, sample_rate=16000)
    assert isinstance(result.language, str)
    assert 0.0 <= result.confidence <= 1.0


def test_voxlingua_lid_populates_top_k() -> None:
    """Test that top_k field is populated with alternative language predictions."""
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    result = lid.classify(audio, sample_rate=sample_rate)

    # top_k should be present (not None) even if empty list
    assert result.top_k is not None

    # If populated, validate structure
    if len(result.top_k) > 0:
        assert all(isinstance(lang, str) and isinstance(conf, float) for lang, conf in result.top_k)
        # Confidence values should be in valid range
        assert all(0.0 <= conf <= 1.0 for _, conf in result.top_k)
        # Labels should be real language codes (no placeholders)
        assert all(not lang.startswith("lang_") for lang, _ in result.top_k)


def test_voxlingua_lid_constrained_distribution_sums_to_one() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    allowed = ["en", "fr", "es"]
    result = lid.classify_constrained(audio, sample_rate=sample_rate, allowed_languages=allowed)

    assert result.constrained_distribution is not None
    total = sum(result.constrained_distribution.values())
    # Allow 0.1% tolerance for floating-point accumulation from softmax normalization
    assert abs(total - 1.0) < 1e-3
    assert result.language in allowed


def test_voxlingua_lid_constrained_rejects_empty_allowed_list() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    audio = np.random.randn(16000).astype(np.float32)

    with pytest.raises(ValueError, match="allowed_languages must be a non-empty list"):
        lid.classify_constrained(audio, sample_rate=16000, allowed_languages=[])


def test_voxlingua_lid_constrained_rejects_unknown_language() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    audio = np.random.randn(16000).astype(np.float32)

    with pytest.raises(ValueError, match="Unknown language code"):
        lid.classify_constrained(audio, sample_rate=16000, allowed_languages=["xx"])


def test_voxlingua_lid_constrained_rejects_duplicate_languages() -> None:
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    audio = np.random.randn(16000).astype(np.float32)

    with pytest.raises(ValueError, match="Duplicate language code"):
        lid.classify_constrained(audio, sample_rate=16000, allowed_languages=["en", "en"])


def test_voxlingua_lid_constrained_top_k_uses_real_labels() -> None:
    """Constrained classify top_k uses real language codes."""
    settings = get_settings()
    if not _model_available(settings.lid_model_path):
        pytest.skip(f"VoxLingua107 model missing at {settings.lid_model_path}")

    audio, sample_rate = _load_mono_wav(AUDIO_FIXTURE)
    if sample_rate != settings.sample_rate:
        pytest.skip(f"Fixture sample rate {sample_rate} does not match {settings.sample_rate}")

    lid = VoxLinguaLID(model_dir=settings.lid_model_path)
    allowed = ["en", "fr", "es", "de", "it"]
    result = lid.classify_constrained(audio, sample_rate=sample_rate, allowed_languages=allowed)

    # top_k should be present
    assert result.top_k is not None

    # If populated, validate structure and real labels (no placeholders)
    if len(result.top_k) > 0:
        # All entries should be (str, float) tuples
        assert all(isinstance(lang, str) and isinstance(conf, float) for lang, conf in result.top_k)
        # Confidence values should be in valid range
        assert all(0.0 <= conf <= 1.0 for _, conf in result.top_k)
        # Labels should be real language codes from allowed set (no placeholders like "lang_42")
        assert all(not lang.startswith("lang_") for lang, _ in result.top_k)
        assert all(lang in allowed for lang, _ in result.top_k)
        # Top result should match detected language
        assert result.top_k[0][0] == result.language


def test_normalize_label_applies_quirks() -> None:
    """Test that _normalize_label applies VoxLingua107 quirks mapping correctly."""
    from realtime_multilingual_asr_router.lid.voxlingua import _normalize_label

    # Test quirks: iw -> he (Hebrew), jw -> jv (Javanese)
    assert _normalize_label("iw") == "he"
    assert _normalize_label("jw") == "jv"
    assert _normalize_label("IW") == "he"  # Case normalization
    assert _normalize_label("iw: Hebrew") == "he"  # With description

    # Test normal codes pass through
    assert _normalize_label("en") == "en"
    assert _normalize_label("fr") == "fr"
    assert _normalize_label("EN: English") == "en"
