from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from speechbrain.inference.classifiers import EncoderClassifier

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LIDResult:
    """Language identification result from VoxLingua107.

    Attributes:
        language: Detected language code (e.g., "en", "fr", "es")
        confidence: Confidence score in [0.0, 1.0]
        top_k: Optional list of (language, confidence) tuples for top predictions
        constrained_distribution: Internal-only distribution over allowed languages.
            Not exposed on the WebSocket API.
    """

    language: str
    confidence: float
    top_k: list[tuple[str, float]] | None = None
    constrained_distribution: dict[str, float] | None = None


class VoxLinguaLID:
    """Minimal VoxLingua107 wrapper around SpeechBrain EncoderClassifier."""

    _LABEL_ENCODER_FILENAME = "label_encoder.ckpt"

    def __init__(self, model_dir: Path, *, device: str = "cpu", sample_rate: int = 16000) -> None:
        if sample_rate != 16000:
            raise ValueError("sample_rate must be 16000 for VoxLinguaLID")

        self.sample_rate = sample_rate
        self.model_dir = Path(model_dir)
        self.device = device

        if not self.model_dir.exists() or not any(self.model_dir.iterdir()):
            logger.error(
                "ts_utc=%s | component=LID | event=load_failed | error=Model directory missing or empty: %s",
                datetime.now(UTC).isoformat(),
                self.model_dir,
            )
            raise FileNotFoundError(f"VoxLingua107 model directory missing or empty: {self.model_dir}")

        logger.info(
            f"ts_utc={datetime.now(UTC).isoformat()} | component=LID | event=model_loading | "
            f"path={self.model_dir} | device={device}"
        )
        try:
            self._classifier = EncoderClassifier.from_hparams(
                source="speechbrain/lang-id-voxlingua107-ecapa",
                savedir=str(self.model_dir),
                run_opts={"device": device},
            )
            logger.info(
                f"ts_utc={datetime.now(UTC).isoformat()} | component=LID | event=model_loaded | path={self.model_dir}"
            )
        except Exception as e:
            logger.error(
                f"ts_utc={datetime.now(UTC).isoformat()} | component=LID | event=load_failed | error={e}",
                exc_info=True,
            )
            raise

        self._label_to_index, self._index_to_label = _load_label_mapping(self.model_dir)

    def classify(self, audio: np.ndarray, sample_rate: int) -> LIDResult:
        import time

        audio_array = _prepare_audio(audio, sample_rate)
        signal = torch.from_numpy(audio_array).float().unsqueeze(0)

        start_time = time.perf_counter()
        prediction = self._classifier.classify_batch(signal)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        label = _extract_label(prediction)
        confidence = _extract_confidence(prediction)
        scores = _extract_scores(prediction)
        top_k = _top_k_from_scores(scores, self._index_to_label)
        normalized_lang = _normalize_label(label)

        logger.info(
            f"ts_utc={datetime.now(UTC).isoformat()} | component=LID | event=inference_complete | "
            f"language={normalized_lang} | confidence={confidence:.3f} | "
            f"duration={elapsed_ms:.1f}ms | audio_length={len(audio_array) / sample_rate:.2f}s"
        )
        return LIDResult(language=normalized_lang, confidence=confidence, top_k=top_k)

    def classify_constrained(self, audio: np.ndarray, sample_rate: int, allowed_languages: list[str]) -> LIDResult:
        import time

        allowed_normalized, allowed_indices = self._resolve_allowed_languages(allowed_languages)
        audio_array = _prepare_audio(audio, sample_rate)
        signal = torch.from_numpy(audio_array).float().unsqueeze(0)

        start_time = time.perf_counter()
        prediction = self._classifier.classify_batch(signal)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        scores = _extract_scores(prediction)
        indices_tensor = torch.tensor(allowed_indices, device=scores.device)
        constrained_scores = scores.index_select(0, indices_tensor)
        probs = torch.softmax(constrained_scores, dim=0)
        probs_list = probs.tolist() if hasattr(probs, "tolist") else list(probs)

        max_index = int(torch.argmax(probs).item())
        language = allowed_normalized[max_index]
        confidence = _clamp01(float(probs_list[max_index]))
        constrained_distribution = {
            lang: _clamp01(float(prob)) for lang, prob in zip(allowed_normalized, probs_list, strict=False)
        }
        top_k = _top_k_from_probs(probs, allowed_normalized)

        logger.info(
            f"ts_utc={datetime.now(UTC).isoformat()} | component=LID | event=inference_complete | "
            f"language={language} | confidence={confidence:.3f} | "
            f"duration={elapsed_ms:.1f}ms | audio_length={len(audio_array) / sample_rate:.2f}s"
        )

        return LIDResult(
            language=language,
            confidence=confidence,
            top_k=top_k,
            constrained_distribution=constrained_distribution,
        )

    def _resolve_allowed_languages(self, allowed_languages: list[str]) -> tuple[list[str], list[int]]:
        if not allowed_languages:
            logger.warning("component=LID | event=validation_failed | error=Empty allowed_languages list")
            raise ValueError("allowed_languages must be a non-empty list")

        normalized: list[str] = []
        indices: list[int] = []
        seen: set[str] = set()
        for language in allowed_languages:
            norm = _normalize_label(language)
            if not norm:
                logger.warning(
                    "component=LID | event=validation_failed | error=Invalid language code | code=%r",
                    language,
                )
                raise ValueError(f"Invalid language code: {language!r}")
            if norm in seen:
                logger.warning(
                    "component=LID | event=validation_failed | error=Duplicate language | code=%s",
                    norm,
                )
                raise ValueError(f"Duplicate language code in allowed list: {norm}")
            if norm not in self._label_to_index:
                logger.warning(
                    "component=LID | event=validation_failed | error=Unknown language | code=%s",
                    norm,
                )
                raise ValueError(f"Unknown language code: {norm}")
            seen.add(norm)
            normalized.append(norm)
            indices.append(self._label_to_index[norm])

        return normalized, indices


def _extract_label(prediction: tuple) -> str:
    """Extract the predicted language label from SpeechBrain prediction tuple.

    Args:
        prediction: SpeechBrain classify_batch output tuple

    Returns:
        Language label string (may include description like "th: Thai")

    Raises:
        ValueError: If prediction format is unexpected
    """
    if not isinstance(prediction, tuple) or len(prediction) < 4:
        raise ValueError(f"Expected prediction tuple with at least 4 elements, got {type(prediction)}")
    labels = prediction[3]
    label = (labels[0] if labels else "") if isinstance(labels, (list, tuple)) else labels
    return str(label)


def _extract_confidence(prediction: tuple) -> float:
    """Extract confidence score from SpeechBrain prediction tuple.

    Uses two strategies per VoxLingua107 example:
    1. Preferred: prediction[1].exp() - winner class log-likelihood exponentiated
    2. Fallback: prediction[0].exp().max() - max over all class log-probabilities

    Args:
        prediction: SpeechBrain classify_batch output tuple

    Returns:
        Confidence score in [0.0, 1.0] range

    Raises:
        ValueError: If confidence cannot be extracted from prediction
    """
    if not isinstance(prediction, tuple) or len(prediction) < 2:
        raise ValueError(f"Expected prediction tuple with at least 2 elements, got {type(prediction)}")

    try:
        if hasattr(prediction[1], "exp"):
            exp_value = prediction[1].exp()
            if hasattr(exp_value, "item"):
                return _clamp01(float(exp_value.item()))
            return _clamp01(float(exp_value))
    except Exception as e:
        logger.debug(f"Preferred confidence extraction failed: {e}")

    try:
        if hasattr(prediction[0], "exp"):
            exp_value = prediction[0].exp()
            if hasattr(exp_value, "max"):
                max_value = exp_value.max()
                if hasattr(max_value, "item"):
                    return _clamp01(float(max_value.item()))
                return _clamp01(float(max_value))
    except Exception as e:
        logger.debug(f"Fallback confidence extraction failed: {e}")

    raise ValueError("Failed to extract confidence from prediction tuple")


def _extract_scores(prediction: tuple) -> torch.Tensor:
    if not isinstance(prediction, tuple) or len(prediction) < 1:
        raise ValueError(f"Expected prediction tuple with scores, got {type(prediction)}")
    scores = prediction[0]
    if not hasattr(scores, "squeeze"):
        raise ValueError("Prediction scores tensor missing squeeze method")
    return scores.squeeze(0) if scores.dim() > 1 else scores


def _top_k_from_scores(scores: torch.Tensor, index_to_label: dict[int, str], k: int = 5) -> list[tuple[str, float]]:
    try:
        if not hasattr(scores, "exp") or not hasattr(scores, "shape"):
            return []
        probs = scores.exp()
        num_classes = probs.shape[0]
        if num_classes == 0:
            return []
        k_actual = min(k, num_classes)
        top_values, top_indices = probs.topk(k_actual)
        results = []
        for idx, val in zip(
            top_indices.tolist() if hasattr(top_indices, "tolist") else top_indices,
            top_values.tolist() if hasattr(top_values, "tolist") else top_values,
            strict=False,
        ):
            label = index_to_label.get(int(idx))
            if label is None:
                continue
            results.append((label, _clamp01(float(val))))
        return results
    except Exception as e:
        logger.debug(f"Top-K extraction failed: {e}", exc_info=True)
        return []


def _top_k_from_probs(probs: torch.Tensor, labels: list[str], k: int = 5) -> list[tuple[str, float]]:
    if not hasattr(probs, "topk"):
        return []
    num_classes = probs.shape[0] if hasattr(probs, "shape") else len(probs)
    if num_classes == 0:
        return []
    k_actual = min(k, num_classes)
    top_values, top_indices = probs.topk(k_actual)
    results: list[tuple[str, float]] = []
    for idx, val in zip(
        top_indices.tolist() if hasattr(top_indices, "tolist") else top_indices,
        top_values.tolist() if hasattr(top_values, "tolist") else top_values,
        strict=False,
    ):
        label = labels[int(idx)]
        results.append((label, _clamp01(float(val))))
    return results


def _load_label_mapping(model_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    label_path = model_dir / VoxLinguaLID._LABEL_ENCODER_FILENAME
    if not label_path.exists():
        raise FileNotFoundError(f"Label encoder file missing: {label_path}")

    label_to_index: dict[str, int] = {}
    index_to_label: dict[int, str] = {}
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        if "=>" not in raw_line:
            continue
        left, right = raw_line.split("=>", 1)
        left = left.strip().strip("'").strip()
        right = right.strip()
        if not left or left == "starting_index":
            continue
        if ":" not in left:
            continue
        code = left.split(":", 1)[0].strip().lower()
        normalized = _normalize_label(code)
        if not normalized:
            continue
        try:
            index = int(right)
        except ValueError:
            continue
        if normalized in label_to_index:
            raise ValueError(f"Duplicate normalized label in encoder: {normalized}")
        label_to_index[normalized] = index
        index_to_label[index] = normalized

    if not label_to_index:
        raise ValueError(f"No labels parsed from encoder file: {label_path}")

    return label_to_index, index_to_label


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _normalize_label(label: str) -> str:
    if not label:
        return ""
    base = label.split(":", 1)[0].strip().lower()
    if base == "":
        return ""
    quirks = {"iw": "he", "jw": "jv"}
    return quirks.get(base, base)


def _prepare_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate != 16000:
        raise ValueError("sample_rate must be 16000 for VoxLinguaLID")

    audio_array = np.asarray(audio, dtype=np.float32)
    if audio_array.ndim != 1:
        raise ValueError("audio must be a 1D mono float32 array")
    return audio_array
