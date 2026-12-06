"""Tests for SQLite history, search/filter, feedback, and export operations."""

from pathlib import Path

import pytest

from config.settings import SCHEMA_PATH
from database.db_manager import DatabaseManager


def test_sqlite_crud_and_feedback(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test.db", schema_path=SCHEMA_PATH)

    rec1 = db.save_prediction(
        message_text="Congratulations! You won a free prize!",
        prediction="SPAM",
        raw_probability=0.94,
        confidence=0.94,
        risk_level="HIGH",
        risk_indicators=["Prize or Reward Language"],
        char_count=38,
        word_count=6,
        processing_ms=2.1,
    )
    rec2 = db.save_prediction(
        message_text="See you at lunch at 12:30.",
        prediction="HAM",
        raw_probability=0.04,
        confidence=0.96,
        risk_level="LOW",
        risk_indicators=[],
        char_count=26,
        word_count=6,
        processing_ms=1.8,
    )

    assert len(db.get_predictions()) == 2
    assert len(db.get_predictions(prediction_filter="SPAM")) == 1
    assert len(db.get_predictions(search="lunch")) == 1

    # Feedback recording
    assert db.record_feedback(rec1, "HAM", notes="False positive test") is True
    fb = db.get_feedback_records(only_unexported=True)
    assert len(fb) == 1
    assert fb[0]["corrected_label"] == "HAM"

    with pytest.raises(ValueError):
        db.record_feedback(rec1, "INVALID")

    # Export CSVs
    hist_csv = db.export_history_csv()
    assert "Congratulations! You won a free prize!" in hist_csv
    fb_csv = db.export_feedback_csv()
    assert "False positive test" in fb_csv

    # Delete single & clear all
    assert db.delete_prediction(rec2) is True
    assert len(db.get_predictions()) == 1
    deleted = db.clear_all_predictions()
    assert deleted == 1
    assert db.get_predictions() == []
