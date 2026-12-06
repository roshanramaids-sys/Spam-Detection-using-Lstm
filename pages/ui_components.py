"""Shared UI rendering components for SENTINEL AI."""

from __future__ import annotations

import html
import streamlit as st

from database.db_manager import DatabaseManager
from services.prediction_service import PredictionResult, PredictionService


def render_hero(title: str, subtitle: str, badge: str = "SENTINEL AI // NEURAL DEFENSE") -> None:
    """Render styled cyber intelligence hero banner."""
    st.markdown(
        f"""
        <div class="sentinel-hero">
            <div class="sentinel-badge">{html.escape(badge)}</div>
            <h1 class="sentinel-title">{html.escape(title)}</h1>
            <p class="sentinel-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "") -> None:
    """Render a styled dark metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_status_banner(service: PredictionService) -> None:
    """Display active model status or clear first-run training instructions."""
    if service.is_loaded:
        version = service.metadata.get("model_version", "sentinel-bilstm-v1.0")
        acc = service.metadata.get("test_metrics", {}).get("accuracy")
        acc_str = f" | Test Acc: {acc * 100:.2f}%" if isinstance(acc, (int, float)) else ""
        st.markdown(
            f'<span class="status-pill status-online">MODEL ONLINE: {html.escape(version)}{html.escape(acc_str)}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill status-offline">MODEL NOT TRAINED</span>',
            unsafe_allow_html=True,
        )
        st.warning(
            "No trained LSTM model found on disk. Open **Model Laboratory** in the sidebar to train "
            "the Bidirectional LSTM model, or run `py scripts/setup_and_train.py` in PowerShell."
        )


def render_prediction_result(
    result: PredictionResult,
    prediction_id: int | None = None,
    db: DatabaseManager | None = None,
    key_prefix: str = "live",
) -> None:
    """Render clear visual separation between verdict, confidence, explanations, and stats."""
    if result.label == "SPAM":
        card_cls = "result-spam"
        verdict_text = "SPAM DETECTED"
        verdict_color = "#ff4d4f"
        verdict_desc = (
            "The Bidirectional LSTM model classified this message as high-risk spam/phishing."
        )
    elif result.label == "HAM":
        card_cls = "result-ham"
        verdict_text = "HAM — LEGITIMATE"
        verdict_color = "#10b981"
        verdict_desc = (
            "The Bidirectional LSTM model classified this message as legitimate non-spam."
        )
    else:
        card_cls = "result-uncertain"
        verdict_text = "UNCERTAIN — NEEDS REVIEW"
        verdict_color = "#f59e0b"
        verdict_desc = (
            "The model probability falls inside the uncertainty band. "
            "Do not treat this result as definitive; manual review is recommended."
        )

    col_verdict, col_conf = st.columns([1.4, 1.0])
    with col_verdict:
        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;">
                    Neural Classification Verdict
                </div>
                <div class="result-verdict" style="color:{verdict_color};">{verdict_text}</div>
                <div class="result-caption">{verdict_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_conf:
        st.markdown(
            f"""
            <div class="result-card" style="background:rgba(17,24,39,0.9);border-color:rgba(148,163,184,0.22);">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;">
                    Confidence & Probability Telemetry
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:1.65rem;font-weight:700;color:#00e5ff;">
                    {result.confidence * 100:.2f}% Confidence
                </div>
                <div class="result-caption">
                    P(SPAM): <b>{result.raw_probability:.4f}</b> &nbsp;|&nbsp;
                    Risk Level: <b>{result.risk_level}</b> &nbsp;|&nbsp;
                    Latency: <b>{result.processing_ms:.2f} ms</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Advanced Text Inspection metrics
    insp = result.inspection
    st.markdown("#### Message Telemetry & Text Inspection")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        render_metric_card("Characters", str(insp.char_count), insp.length_category)
    with m2:
        render_metric_card("Words", str(insp.word_count), "Token count")
    with m3:
        render_metric_card("URLs", str(insp.url_count), "Embedded links")
    with m4:
        render_metric_card("Emails", str(insp.email_count), "Email patterns")
    with m5:
        render_metric_card("Phones", str(insp.phone_count), "Phone patterns")
    with m6:
        render_metric_card(
            "Uppercase",
            f"{insp.uppercase_ratio * 100:.1f}%",
            f"Punct: {insp.repeated_punct_count} | RepChar: {insp.repeated_char_count}",
        )

    # Explainable AI panel
    st.markdown("#### Explainable AI — Heuristic Pattern Analysis")
    st.caption(
        "Note: The Bidirectional LSTM performs classification using learned token-sequence embeddings. "
        "The indicators below are **explanatory heuristics** highlighting common spam patterns for human review—they "
        "are not proof of spam and do not directly represent internal LSTM weights."
    )

    if insp.indicators:
        for ind in insp.indicators:
            sev_cls = f"sev-{ind.severity.lower()}"
            terms = ", ".join(html.escape(t) for t in ind.matched_terms)
            st.markdown(
                f"""
                <div class="indicator-card {sev_cls}">
                    <div style="font-weight:700;font-size:0.95rem;">
                        {html.escape(ind.name)}
                        <span style="font-size:0.75rem;opacity:0.85;">[{html.escape(ind.severity)} Heuristic]</span>
                    </div>
                    <div style="font-size:0.85rem;color:#cbd5e1;margin-top:0.15rem;">
                        {html.escape(ind.description)}
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#94a3b8;margin-top:0.25rem;">
                        Matched cues: {terms}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No common heuristic spam patterns detected in this message.")

    # Controlled User Feedback & Correction
    if prediction_id is not None and db is not None:
        st.markdown("#### Human-in-the-Loop Feedback")
        st.caption(
            "Flagging a misclassified message stores a local correction record for offline validation. "
            "It does not automatically retrain the model or contaminate the independent test set."
        )
        fb_col1, fb_col2, _ = st.columns([1, 1, 2])
        with fb_col1:
            if st.button(
                "Mark as Legitimate (HAM)",
                key=f"{key_prefix}_fb_ham_{prediction_id}",
                use_container_width=True,
            ):
                db.record_feedback(prediction_id, "HAM", notes="User marked as legitimate")
                st.success("Feedback saved: recorded as HAM for offline review.")
        with fb_col2:
            if st.button(
                "Mark as SPAM",
                key=f"{key_prefix}_fb_spam_{prediction_id}",
                use_container_width=True,
            ):
                db.record_feedback(prediction_id, "SPAM", notes="User marked as spam")
                st.success("Feedback saved: recorded as SPAM for offline review.")
