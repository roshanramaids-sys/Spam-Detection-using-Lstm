"""Tests for prediction service, thresholds, missing model, and invalid inputs."""

from pathlib import Path

import pytest

from models.lstm_model import SpamLSTMClassifier
from models.tokenizer_utils import SpamTokenizer
from services.explanation_service import inspect_text
from services.prediction_service import (
    InvalidInputError,
    ModelNotTrainedError,
    PredictionResult,
    PredictionService,
)


def _create_dummy_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
    tok = SpamTokenizer(max_vocab_size=100, max_seq_length=16)
    tok.fit(["free prize win cash now", "meeting tomorrow at 10am please review"])
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    model = SpamLSTMClassifier(
        vocab_size=tok.vocab_size,
        embedding_dim=16,
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        bidirectional=True,
        pad_idx=tok.pad_idx,
    )
    weights_path = tmp_path / "model.pt"
    model.save_checkpoint(weights_path)

    meta_path = tmp_path / "meta.json"
    meta_path.write_text('{"model_version": "test-v1"}', encoding="utf-8")
    return weights_path, tok_path, meta_path


def test_missing_model_handling(tmp_path: Path) -> None:
    service = PredictionService(
        weights_path=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing.json",
        metadata_path=tmp_path / "missing_meta.json",
    )
    assert service.is_loaded is False
    with pytest.raises(ModelNotTrainedError):
        service.predict("Hello there")


def test_empty_and_invalid_input_handling(tmp_path: Path) -> None:
    w, t, m = _create_dummy_artifacts(tmp_path)
    service = PredictionService(weights_path=w, tokenizer_path=t, metadata_path=m)
    assert service.is_loaded is True

    with pytest.raises(InvalidInputError):
        service.predict("")
    with pytest.raises(InvalidInputError):
        service.predict("   \n  ")
    with pytest.raises(InvalidInputError):
        service.predict(None)  # type: ignore[arg-type]


def test_confidence_threshold_mapping() -> None:
    label, conf, risk, review = PredictionService.classify_probability(0.92, 0.65, 0.35)
    assert label == "SPAM"
    assert conf == pytest.approx(0.92)
    assert risk == "HIGH"
    assert review is False

    label, conf, risk, review = PredictionService.classify_probability(0.10, 0.65, 0.35)
    assert label == "HAM"
    assert conf == pytest.approx(0.90)
    assert risk == "LOW"
    assert review is False

    label, conf, risk, review = PredictionService.classify_probability(0.52, 0.65, 0.35)
    assert label == "UNCERTAIN"
    assert risk == "REVIEW"
    assert review is True

    with pytest.raises(ValueError):
        PredictionService.classify_probability(0.5, spam_threshold=0.3, ham_threshold=0.7)


def test_prediction_output_format_and_batch(tmp_path: Path) -> None:
    w, t, m = _create_dummy_artifacts(tmp_path)
    service = PredictionService(weights_path=w, tokenizer_path=t, metadata_path=m)

    res = service.predict("URGENT! Claim your FREE prize at http://bit.ly/win!!")
    assert isinstance(res, PredictionResult)
    assert res.label in ("SPAM", "HAM", "UNCERTAIN")
    assert 0.0 <= res.raw_probability <= 1.0
    assert 0.5 <= res.confidence <= 1.0
    assert res.processing_ms >= 0.0
    assert res.inspection.url_count == 1
    assert "Urgent Wording" in res.inspection.indicator_labels
    assert "Suspicious Links" in res.inspection.indicator_labels

    batch = service.predict_batch(["Hello friend", "", "   ", "Win cash now"])
    assert len(batch) == 2


def test_explanation_service_metrics() -> None:
    insp = inspect_text("Call +1-800-555-0199 or email help@example.com NOW!!")
    assert insp.phone_count >= 1
    assert insp.email_count == 1
    assert insp.repeated_punct_count >= 1
