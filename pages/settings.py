"""Application Settings, Confidence Thresholds, and Controlled Feedback Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import DEFAULT_HAM_THRESHOLD, DEFAULT_SPAM_THRESHOLD
from database.db_manager import DatabaseManager
from pages.ui_components import render_hero


def render_settings_page(db: DatabaseManager) -> None:
    render_hero(
        "System Settings & Governance",
        "Configure uncertainty thresholds, local privacy storage, and controlled feedback export.",
        badge="CONFIGURATION // LOCAL",
    )

    st.markdown("#### Smart Confidence & Uncertainty Thresholds")
    st.caption(
        "Messages with P(SPAM) between the HAM threshold and SPAM threshold are classified as "
        "**UNCERTAIN / NEEDS REVIEW** to prevent overconfident false positives or false negatives."
    )

    col1, col2 = st.columns(2)
    with col1:
        ham_t = st.slider(
            "High-Confidence HAM Upper Bound (P(SPAM) <=)",
            min_value=0.05,
            max_value=0.49,
            value=float(st.session_state.get("ham_threshold", DEFAULT_HAM_THRESHOLD)),
            step=0.01,
        )
    with col2:
        spam_t = st.slider(
            "High-Confidence SPAM Lower Bound (P(SPAM) >=)",
            min_value=0.51,
            max_value=0.95,
            value=float(st.session_state.get("spam_threshold", DEFAULT_SPAM_THRESHOLD)),
            step=0.01,
        )

    st.session_state["ham_threshold"] = ham_t
    st.session_state["spam_threshold"] = spam_t

    st.info(
        f"Current Decision Bands: **HAM** `[0.00, {ham_t:.2f}]` | "
        f"**UNCERTAIN (Manual Review)** `({ham_t:.2f}, {spam_t:.2f})` | "
        f"**SPAM** `[{spam_t:.2f}, 1.00]`"
    )

    if st.button("Reset Thresholds to Defaults"):
        st.session_state["ham_threshold"] = DEFAULT_HAM_THRESHOLD
        st.session_state["spam_threshold"] = DEFAULT_SPAM_THRESHOLD
        st.rerun()

    st.markdown("---")
    st.markdown("#### Privacy & Local Storage")
    privacy_mode = st.toggle(
        "Enable Privacy-Conscious Storage (mask stored message text in SQLite)",
        value=bool(st.session_state.get("privacy_mode", False)),
    )
    st.session_state["privacy_mode"] = privacy_mode
    st.caption(
        "All neural inference runs 100% locally on your CPU. No messages are ever transmitted to external APIs."
    )

    st.markdown("---")
    st.markdown("#### Controlled Feedback Review & Export")
    st.caption(
        "User corrections are stored separately for offline human validation before any future dataset "
        "inclusion, preventing test-set contamination."
    )

    feedback_records = db.get_feedback_records(only_unexported=False)
    if not feedback_records:
        st.info("No user feedback corrections recorded yet.")
    else:
        st.dataframe(pd.DataFrame(feedback_records), use_container_width=True, hide_index=True)
        fb_csv = db.export_feedback_csv().encode("utf-8")
        c_dl, c_mark = st.columns(2)
        with c_dl:
            st.download_button(
                "Export Feedback Corrections CSV",
                data=fb_csv,
                file_name="sentinel_feedback_review.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_mark:
            unexported_ids = [r["id"] for r in feedback_records if r["exported"] == 0]
            if st.button(
                f"Mark {len(unexported_ids)} Pending Feedback Record(s) as Exported",
                disabled=len(unexported_ids) == 0,
                use_container_width=True,
            ):
                db.mark_feedback_exported(unexported_ids)
                st.success("Marked pending feedback records as exported.")
                st.rerun()
