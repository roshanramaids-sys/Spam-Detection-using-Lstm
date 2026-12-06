"""SENTINEL AI — Neural Message Intelligence & Spam Defense System."""

from __future__ import annotations

import streamlit as st

from config.settings import (
    APP_NAME,
    APP_SUBTITLE,
    ASSETS_DIR,
    DEFAULT_HAM_THRESHOLD,
    DEFAULT_SPAM_THRESHOLD,
)
from database.db_manager import DatabaseManager
from pages.analytics import render_analytics_page
from pages.batch_analyzer import render_batch_analyzer_page
from pages.history import render_history_page
from pages.live_detection import render_live_detection_page
from pages.model_lab import render_model_lab_page
from pages.settings import render_settings_page
from pages.ui_components import (
    render_hero,
    render_metric_card,
    render_model_status_banner,
    render_prediction_result,
)
from services.analytics_service import build_analytics_summary
from services.prediction_service import (
    InvalidInputError,
    ModelNotTrainedError,
    PredictionService,
)

st.set_page_config(
    page_title=f"{APP_NAME} | {APP_SUBTITLE}",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def _get_db() -> DatabaseManager:
    return DatabaseManager()


@st.cache_resource
def _get_prediction_service() -> PredictionService:
    return PredictionService()


def _init_session_defaults() -> None:
    if "spam_threshold" not in st.session_state:
        st.session_state["spam_threshold"] = DEFAULT_SPAM_THRESHOLD
    if "ham_threshold" not in st.session_state:
        st.session_state["ham_threshold"] = DEFAULT_HAM_THRESHOLD
    if "privacy_mode" not in st.session_state:
        st.session_state["privacy_mode"] = False


def _render_command_center(service: PredictionService, db: DatabaseManager) -> None:
    render_hero(APP_NAME, APP_SUBTITLE, badge="COMMAND CENTER // NEURAL DEFENSE")
    render_model_status_banner(service)

    summary = build_analytics_summary(db)
    test_acc = service.metadata.get("test_metrics", {}).get("accuracy")
    acc_display = f"{test_acc * 100:.2f}%" if isinstance(test_acc, (int, float)) else "Untrained"

    st.markdown("")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Total Analyzed", str(summary["total_analyzed"]), "Local SQLite records")
    with k2:
        render_metric_card("SPAM Blocked", str(summary["spam_count"]), f"{summary['spam_rate']:.1f}% spam rate")
    with k3:
        render_metric_card("HAM Safe", str(summary["ham_count"]), f"{summary['uncertain_count']} uncertain")
    with k4:
        render_metric_card("Model Test Accuracy", acc_display, "Bidirectional LSTM")

    st.markdown("---")
    st.markdown("### Quick Threat Scan")
    quick_text = st.text_area(
        "Paste any SMS, email, or suspicious message for immediate neural inspection",
        key="cmd_quick_input",
        height=130,
        placeholder="Example: URGENT! Your account is suspended. Click http://verify-login-now.com to restore access!",
    )

    if st.button("Scan Message Now", type="primary", disabled=not service.is_loaded):
        try:
            res = service.predict(
                quick_text,
                spam_threshold=st.session_state["spam_threshold"],
                ham_threshold=st.session_state["ham_threshold"],
            )
            rec_id = db.save_prediction(
                message_text=res.text,
                prediction=res.label,
                raw_probability=res.raw_probability,
                confidence=res.confidence,
                risk_level=res.risk_level,
                risk_indicators=res.inspection.indicator_labels,
                char_count=res.inspection.char_count,
                word_count=res.inspection.word_count,
                processing_ms=res.processing_ms,
                source="live",
                privacy_mode=bool(st.session_state["privacy_mode"]),
            )
            st.session_state["cmd_last_result"] = res
            st.session_state["cmd_last_id"] = rec_id
        except InvalidInputError as exc:
            st.warning(str(exc))
        except ModelNotTrainedError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Scan failed: {exc}")

    if "cmd_last_result" in st.session_state:
        render_prediction_result(
            st.session_state["cmd_last_result"],
            prediction_id=st.session_state.get("cmd_last_id"),
            db=db,
            key_prefix="cmd_center",
        )


def main() -> None:
    _load_css()
    _init_session_defaults()
    db = _get_db()
    service = _get_prediction_service()

    with st.sidebar:
        st.markdown(f"## {APP_NAME}")
        st.caption(APP_SUBTITLE)
        st.markdown("---")
        nav = st.radio(
            "Navigation",
            [
                "Command Center",
                "Live Detection",
                "Batch Analyzer",
                "Analytics",
                "Detection History",
                "Model Laboratory",
                "Settings",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("100% Local CPU Inference | Zero External Transmission")

    if nav == "Command Center":
        _render_command_center(service, db)
    elif nav == "Live Detection":
        render_live_detection_page(service, db)
    elif nav == "Batch Analyzer":
        render_batch_analyzer_page(service, db)
    elif nav == "Analytics":
        render_analytics_page(service, db)
    elif nav == "Detection History":
        render_history_page(db)
    elif nav == "Model Laboratory":
        render_model_lab_page(service)
    elif nav == "Settings":
        render_settings_page(db)


if __name__ == "__main__":
    main()
