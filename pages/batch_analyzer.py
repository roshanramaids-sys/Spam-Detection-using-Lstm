"""Batch Spam Analyzer page for CSV and TXT message files."""

from __future__ import annotations

import io
import pandas as pd
import streamlit as st

from config.settings import MAX_BATCH_ROWS, MAX_UPLOAD_SIZE_MB
from database.db_manager import DatabaseManager
from pages.ui_components import render_hero, render_metric_card, render_model_status_banner
from services.prediction_service import ModelNotTrainedError, PredictionService

_COMMON_TEXT_COLS = ("text", "message", "sms", "body", "content", "v2", "email")


def _decode_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def render_batch_analyzer_page(service: PredictionService, db: DatabaseManager) -> None:
    render_hero(
        "Batch Spam Analyzer",
        "Upload CSV or TXT datasets to classify messages in bulk, filter risks, and export reports.",
        badge="BULK PROCESSING // LOCAL",
    )
    render_model_status_banner(service)
    st.markdown("---")

    uploaded = st.file_uploader(
        f"Upload CSV or TXT file (Max {MAX_UPLOAD_SIZE_MB} MB, up to {MAX_BATCH_ROWS} rows)",
        type=["csv", "txt"],
    )

    if uploaded is None:
        st.info("Upload a `.txt` file (one message per line) or a `.csv` file containing a message column.")
        return

    file_size_mb = uploaded.size / (1024 * 1024)
    if file_size_mb > MAX_UPLOAD_SIZE_MB:
        st.error(f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit ({file_size_mb:.2f} MB).")
        return

    raw_text = _decode_bytes(uploaded.getvalue())
    if not raw_text.strip():
        st.warning("Uploaded file is empty.")
        return

    messages: list[str] = []
    if uploaded.name.lower().endswith(".txt"):
        messages = [line.strip() for line in raw_text.splitlines() if line.strip()]
    else:
        try:
            df_in = pd.read_csv(io.StringIO(raw_text), on_bad_lines="skip")
        except Exception as exc:
            st.error(f"Could not parse CSV file: {exc}")
            return

        if df_in.empty:
            st.warning("CSV file contains no valid rows.")
            return

        default_col = next(
            (c for c in df_in.columns if str(c).strip().lower() in _COMMON_TEXT_COLS),
            df_in.columns[0],
        )
        selected_col = st.selectbox(
            "Select the column containing message text",
            list(df_in.columns),
            index=list(df_in.columns).index(default_col),
        )
        messages = [
            str(v).strip()
            for v in df_in[selected_col].dropna().tolist()
            if str(v).strip()
        ]

    if not messages:
        st.warning("No non-empty messages found in the uploaded file.")
        return

    if len(messages) > MAX_BATCH_ROWS:
        st.warning(f"Truncating batch from {len(messages)} to {MAX_BATCH_ROWS} rows for stability.")
        messages = messages[:MAX_BATCH_ROWS]

    st.write(f"Ready to analyze **{len(messages)}** valid messages.")

    save_to_history = st.checkbox(
        "Save batch predictions to local SQLite history",
        value=True,
    )

    if st.button("Run Batch Classification", type="primary", disabled=not service.is_loaded):
        spam_t = st.session_state.get("spam_threshold", 0.65)
        ham_t = st.session_state.get("ham_threshold", 0.35)
        privacy_mode = bool(st.session_state.get("privacy_mode", False))

        try:
            with st.spinner("Running Bidirectional LSTM batch inference..."):
                results = service.predict_batch(
                    messages, spam_threshold=spam_t, ham_threshold=ham_t
                )

            rows = []
            for res in results:
                if save_to_history:
                    db.save_prediction(
                        message_text=res.text,
                        prediction=res.label,
                        raw_probability=res.raw_probability,
                        confidence=res.confidence,
                        risk_level=res.risk_level,
                        risk_indicators=res.inspection.indicator_labels,
                        char_count=res.inspection.char_count,
                        word_count=res.inspection.word_count,
                        processing_ms=res.processing_ms,
                        source="batch",
                        privacy_mode=privacy_mode,
                    )
                rows.append(
                    {
                        "Message": res.text,
                        "Prediction": res.label,
                        "Confidence (%)": round(res.confidence * 100, 2),
                        "P(SPAM)": round(res.raw_probability, 4),
                        "Risk Level": res.risk_level,
                        "Indicators": ", ".join(res.inspection.indicator_labels) or "None",
                        "Chars": res.inspection.char_count,
                        "Words": res.inspection.word_count,
                    }
                )
            st.session_state["batch_results_df"] = pd.DataFrame(rows)
        except ModelNotTrainedError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Batch processing failed: {exc}")

    batch_df: pd.DataFrame | None = st.session_state.get("batch_results_df")
    if batch_df is not None and not batch_df.empty:
        total = len(batch_df)
        spam_n = int((batch_df["Prediction"] == "SPAM").sum())
        ham_n = int((batch_df["Prediction"] == "HAM").sum())
        unc_n = int((batch_df["Prediction"] == "UNCERTAIN").sum())
        spam_pct = (spam_n / total) * 100.0 if total else 0.0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Total Processed", str(total), "Valid messages")
        with c2:
            render_metric_card("SPAM Detected", str(spam_n), f"{spam_pct:.1f}% of batch")
        with c3:
            render_metric_card("HAM Legitimate", str(ham_n), "Safe messages")
        with c4:
            render_metric_card("Uncertain / Review", str(unc_n), "Manual review needed")

        st.markdown("#### Filter, Search & Sort Results")
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            search_q = st.text_input("Search messages or indicators", key="batch_search")
        with f2:
            label_filter = st.selectbox(
                "Filter Prediction",
                ["ALL", "SPAM", "HAM", "UNCERTAIN"],
                key="batch_filter",
            )
        with f3:
            sort_by = st.selectbox(
                "Sort By",
                ["Confidence (High -> Low)", "P(SPAM) (High -> Low)", "Risk Level"],
                key="batch_sort",
            )

        filtered = batch_df.copy()
        if search_q.strip():
            mask = (
                filtered["Message"].str.contains(search_q, case=False, na=False)
                | filtered["Indicators"].str.contains(search_q, case=False, na=False)
            )
            filtered = filtered[mask]
        if label_filter != "ALL":
            filtered = filtered[filtered["Prediction"] == label_filter]

        if sort_by == "Confidence (High -> Low)":
            filtered = filtered.sort_values("Confidence (%)", ascending=False)
        elif sort_by == "P(SPAM) (High -> Low)":
            filtered = filtered.sort_values("P(SPAM)", ascending=False)
        else:
            risk_order = {"HIGH": 0, "MEDIUM": 1, "REVIEW": 2, "LOW": 3}
            filtered["_r"] = filtered["Risk Level"].map(risk_order).fillna(4)
            filtered = filtered.sort_values("_r").drop(columns=["_r"])

        st.dataframe(filtered, use_container_width=True, hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered CSV Report",
            data=csv_bytes,
            file_name="sentinel_batch_report.csv",
            mime="text/csv",
        )
