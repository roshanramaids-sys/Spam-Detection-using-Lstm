"""Personal Detection History & Feedback Management page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db_manager import DatabaseManager
from pages.ui_components import render_hero


def render_history_page(db: DatabaseManager) -> None:
    render_hero(
        "Personal Detection History",
        "Local SQLite audit log of analyzed messages, risk indicators, and user corrections.",
        badge="LOCAL VAULT // SQLITE",
    )

    col_s, col_f, col_exp = st.columns([2, 1, 1])
    with col_s:
        search_q = st.text_input("Search message text or indicators", key="hist_search")
    with col_f:
        pred_filter = st.selectbox(
            "Filter Label",
            ["ALL", "SPAM", "HAM", "UNCERTAIN"],
            key="hist_filter",
        )
    with col_exp:
        st.write("")
        st.write("")
        history_csv = db.export_history_csv().encode("utf-8")
        st.download_button(
            "Export History CSV",
            data=history_csv,
            file_name="sentinel_history_export.csv",
            mime="text/csv",
            use_container_width=True,
        )

    records = db.get_predictions(search=search_q, prediction_filter=pred_filter, limit=250)

    if not records:
        st.info("No matching prediction records found in local history.")
    else:
        st.caption(f"Showing {len(records)} most recent matching records (stored locally only).")

        table_rows = []
        for r in records:
            table_rows.append(
                {
                    "ID": r["id"],
                    "Timestamp (UTC)": r["created_at"],
                    "Prediction": r["prediction"],
                    "Confidence": f"{r['confidence'] * 100:.1f}%",
                    "Risk": r["risk_level"],
                    "Indicators": ", ".join(r["risk_indicators"]) or "None",
                    "Feedback": r["user_feedback"] or "-",
                    "Preview": r["message_preview"],
                }
            )
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Record Actions & Feedback Correction")
        selected_id = st.selectbox(
            "Select Record ID to manage or correct",
            [r["id"] for r in records],
            key="hist_selected_id",
        )
        selected_rec = next((r for r in records if r["id"] == selected_id), None)
        if selected_rec is not None:
            st.code(selected_rec["message_text"], language=None)
            a1, a2, a3 = st.columns(3)
            with a1:
                if st.button("Correct -> HAM (Legitimate)", use_container_width=True):
                    db.record_feedback(selected_id, "HAM", notes="Corrected from History view")
                    st.success(f"Record #{selected_id} marked as HAM.")
                    st.rerun()
            with a2:
                if st.button("Correct -> SPAM", use_container_width=True):
                    db.record_feedback(selected_id, "SPAM", notes="Corrected from History view")
                    st.success(f"Record #{selected_id} marked as SPAM.")
                    st.rerun()
            with a3:
                if st.button("Delete Record", type="secondary", use_container_width=True):
                    db.delete_prediction(selected_id)
                    st.success(f"Deleted record #{selected_id}.")
                    st.rerun()

    st.markdown("---")
    st.markdown("#### Danger Zone — Clear Local History")
    confirm_clear = st.checkbox("I confirm I want to permanently delete all local prediction history.")
    if st.button("Clear All History", disabled=not confirm_clear):
        deleted = db.clear_all_predictions()
        st.success(f"Cleared {deleted} records from local history.")
        st.rerun()
