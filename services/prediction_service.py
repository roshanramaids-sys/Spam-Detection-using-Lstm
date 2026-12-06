"""Local LSTM inference service with smart confidence & uncertainty handling."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from config.settings import (
    DEFAULT_HAM_THRESHOLD,
    DEFAULT_SPAM_THRESHOLD,
    MODEL_METADATA_PATH,
    MODEL_WEIGHTS_PATH,
    TOKENIZER_PATH,
)
from models.lstm_model import SpamLSTMClassifier
from models.tokenizer_utils import SpamTokenizer
from services.explanation_service import TextInspection, inspect_text


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is attempted before model artifacts exist."""


class InvalidInputError(ValueError):
    """Raised when input message text is empty or invalid."""


@dataclass
class PredictionResult:
    """Complete structured output for a single message classification."""

    text: str
    label: str  # "SPAM", "HAM", or "UNCERTAIN"
    raw_probability: float  # Model P(SPAM) in [0, 1]
    confidence: float  # Certainty in [0.5, 1.0]
    risk_level: str  # "HIGH", "MEDIUM", "LOW", "REVIEW"
    needs_review: bool
    processing_ms: float
    inspection: TextInspection


class PredictionService:
    """Loads saved LSTM + tokenizer artifacts and performs local CPU inference."""

    def __init__(
        self,
        weights_path: Path = MODEL_WEIGHTS_PATH,
        tokenizer_path: Path = TOKENIZER_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.metadata_path = Path(metadata_path)

        self.model: SpamLSTMClassifier | None = None
        self.tokenizer: SpamTokenizer | None = None
        self.metadata: dict[str, Any] = {}
        self.is_loaded: bool = False
        self.load_error: str | None = None

        self.reload()

    def reload(self) -> bool:
        """Attempt to load model weights, tokenizer, and metadata from disk."""
        if not self.weights_path.exists() or not self.tokenizer_path.exists():
            self.model = None
            self.tokenizer = None
            self.is_loaded = False
            self.load_error = (
                "Trained model artifacts not found. Run training from the Model Laboratory "
                "or via `py scripts/setup_and_train.py`."
            )
            return False

        try:
            self.tokenizer = SpamTokenizer.load(self.tokenizer_path)
            self.model = SpamLSTMClassifier.load_checkpoint(self.weights_path, device="cpu")
            if self.metadata_path.exists():
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            else:
                self.metadata = {}
            self.is_loaded = True
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.tokenizer = None
            self.is_loaded = False
            self.load_error = f"Failed to load model artifacts: {exc}"
            return False

    @staticmethod
    def classify_probability(
        prob: float,
        spam_threshold: float = DEFAULT_SPAM_THRESHOLD,
        ham_threshold: float = DEFAULT_HAM_THRESHOLD,
    ) -> tuple[str, float, str, bool]:
        """Map raw P(SPAM) to (label, confidence, risk_level, needs_review)."""
        if not (0.0 <= ham_threshold < spam_threshold <= 1.0):
            raise ValueError("Thresholds must satisfy 0 <= ham_threshold < spam_threshold <= 1.")

        prob = float(min(max(prob, 0.0), 1.0))
        if prob >= spam_threshold:
            risk = "HIGH" if prob >= 0.85 else "MEDIUM"
            return "SPAM", prob, risk, False
        if prob <= ham_threshold:
            return "HAM", 1.0 - prob, "LOW", False
        confidence = max(prob, 1.0 - prob)
        return "UNCERTAIN", confidence, "REVIEW", True

    def predict(
        self,
        text: str,
        spam_threshold: float = DEFAULT_SPAM_THRESHOLD,
        ham_threshold: float = DEFAULT_HAM_THRESHOLD,
    ) -> PredictionResult:
        """Classify a single text message locally."""
        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError("Message text cannot be empty.")

        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise ModelNotTrainedError(
                self.load_error or "Model is not trained yet."
            )

        start = time.perf_counter()
        encoded = self.tokenizer.encode([text])
        tensor_x = torch.tensor(encoded, dtype=torch.long)

        with torch.no_grad():
            prob = float(self.model.predict_proba(tensor_x).item())

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        label, confidence, risk_level, needs_review = self.classify_probability(
            prob, spam_threshold=spam_threshold, ham_threshold=ham_threshold
        )
        inspection = inspect_text(text)

        return PredictionResult(
            text=text,
            label=label,
            raw_probability=round(prob, 6),
            confidence=round(confidence, 6),
            risk_level=risk_level,
            needs_review=needs_review,
            processing_ms=round(elapsed_ms, 2),
            inspection=inspection,
        )

    def predict_batch(
        self,
        texts: list[str],
        spam_threshold: float = DEFAULT_SPAM_THRESHOLD,
        ham_threshold: float = DEFAULT_HAM_THRESHOLD,
    ) -> list[PredictionResult]:
        """Classify a list of messages efficiently in a single batched pass."""
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise ModelNotTrainedError(
                self.load_error or "Model is not trained yet."
            )

        valid_texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
        if not valid_texts:
            return []

        start = time.perf_counter()
        encoded = self.tokenizer.encode(valid_texts)
        tensor_x = torch.tensor(encoded, dtype=torch.long)

        with torch.no_grad():
            probs = self.model.predict_proba(tensor_x).cpu().numpy().tolist()

        total_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = round(total_ms / max(len(valid_texts), 1), 2)

        results: list[PredictionResult] = []
        for text, prob in zip(valid_texts, probs):
            label, confidence, risk_level, needs_review = self.classify_probability(
                float(prob), spam_threshold=spam_threshold, ham_threshold=ham_threshold
            )
            results.append(
                PredictionResult(
                    text=text,
                    label=label,
                    raw_probability=round(float(prob), 6),
                    confidence=round(confidence, 6),
                    risk_level=risk_level,
                    needs_review=needs_review,
                    processing_ms=per_item_ms,
                    inspection=inspect_text(text),
                )
            )
        return results
