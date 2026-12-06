"""Neural Spam Detection Console (Live Detection) page."""

from __future__ import annotations

import streamlit as st

from database.db_manager import DatabaseManager
from pages.ui_components import (
    render_hero,
    render_model_status_banner,
    render_prediction_result,
)
from services.prediction_service import (
    InvalidInputError,
    ModelNotTrainedError,
    PredictionService,
)

SAMPLE_MESSAGES = {
    "Phishing / Prize Scam": (
        "URGENT! Congratulations, you have WON a $1,000 Walmart gift card! "
        "Click http://bit.ly/claim-prize-now and verify your bank details within 24 hours!!"
    ),
    "Legitimate Meeting Note": (
        "Hey team, just a reminder that our sprint review starts at 2:30 PM in Room 4B. "
        "Please bring your updated slides."
    ),
    "Ambiguous Promo": (
        "Special offer for loyalty members: reply YES to receive your 20% discount code on your next order."
    ),
}


def render_live_detection_page(service: PredictionService, db: DatabaseManager) -> None:
    render_hero(
        "Neural Spam Detection Console",
        "Real-time local Bidirectional LSTM inference with explainable heuristic inspection.",
        badge="LIVE INFERENCE // CPU LOCAL",
    )
    render_model_status_banner(service)

    st.markdown("---")

    # Quick sample selector
    sample_col1, sample_col2 = st.columns([2, 3])
    with sample_col1:
        selected_sample = st.selectbox(
            "Load Example Message (Optional)",
            ["-- Select an example --", *SAMPLE_MESSAGES.keys()],
            key="live_sample_select",
        )
    if selected_sample != "-- Select an example --":
        st.session_state["live_input_text"] = SAMPLE_MESSAGES[selected_sample]

    message_text = st.text_area(
        "Paste SMS, Email, or Suspicious Message",
        key="live_input_text",
        height=150,
        placeholder="Enter or paste any message here for local neural classification...",
    )

    col_btn, col_thresh = st.columns([1, 2])
    with col_btn:
        analyze_clicked = st.button(
            "Analyze Message",
            type="primary",
            use_container_width=True,
            disabled=not service.is_loaded,
        )
    with col_thresh:
        spam_t = st.session_state.get("spam_threshold", 0.65)
        ham_t = st.session_state.get("ham_threshold", 0.35)
        st.caption(
            f"Active Thresholds — SPAM >= `{spam_t:.2f}` | HAM <= `{ham_t:.2f}` | "
            f"Uncertain band: `({ham_t:.2f}, {spam_t:.2f})` (configurable in Settings)"
        )

    if analyze_clicked:
        try:
            result = service.predict(
                message_text,
                spam_threshold=spam_t,
                ham_threshold=ham_t,
            )
            privacy_mode = bool(st.session_state.get("privacy_mode", False))
            record_id = db.save_prediction(
                message_text=result.text,
                prediction=result.label,
                raw_probability=result.raw_probability,
                confidence=result.confidence,
                risk_level=result.risk_level,
                risk_indicators=result.inspection.indicator_labels,
                char_count=result.inspection.char_count,
                word_count=result.inspection.word_count,
                processing_ms=result.processing_ms,
                source="live",
                privacy_mode=privacy_mode,
            )
            st.session_state["last_live_result"] = result
            st.session_state["last_live_record_id"] = record_id
        except InvalidInputError as exc:
            st.warning(str(exc))
        except ModelNotTrainedError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error during inference: {exc}")

    if "last_live_result" in st.session_state:
        render_prediction_result(
            st.session_state["last_live_result"],
            prediction_id=st.session_state.get("last_live_record_id"),
            db=db,
            key_prefix="live_console",
        )
