"""Spam Analytics Dashboard computed strictly from real application data."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database.db_manager import DatabaseManager
from pages.ui_components import render_hero, render_metric_card
from services.analytics_service import build_analytics_summary
from services.prediction_service import PredictionService


def render_analytics_page(service: PredictionService, db: DatabaseManager) -> None:
    render_hero(
        "Spam Intelligence Analytics",
        "Live telemetry and detection trends computed directly from your local SQLite database.",
        badge="TELEMETRY // REAL DATA",
    )

    summary = build_analytics_summary(db)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card("Total Analyzed", str(summary["total_analyzed"]), "Stored predictions")
    with c2:
        render_metric_card("SPAM Detected", str(summary["spam_count"]), f"{summary['spam_rate']:.1f}% rate")
    with c3:
        render_metric_card("HAM Legitimate", str(summary["ham_count"]), "Verified safe")
    with c4:
        render_metric_card("Uncertain", str(summary["uncertain_count"]), "Needs review")
    with c5:
        render_metric_card(
            "Avg Confidence",
            f"{summary['avg_confidence']:.1f}%",
            f"Avg latency: {summary['avg_processing_ms']:.2f} ms",
        )

    st.markdown("---")

    if summary["total_analyzed"] == 0:
        st.info(
            "No predictions recorded yet. Analyze messages in **Live Detection** or **Batch Analyzer** "
            "to populate real-time analytics charts."
        )
        return

    df = summary["df"]

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Spam vs Ham vs Uncertain Distribution")
        counts_df = df["prediction"].value_counts().reset_index()
        counts_df.columns = ["Label", "Count"]
        fig_pie = px.pie(
            counts_df,
            names="Label",
            values="Count",
            hole=0.55,
            color="Label",
            color_discrete_map={"SPAM": "#ff4d4f", "HAM": "#10b981", "UNCERTAIN": "#f59e0b"},
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.markdown("#### Confidence Score Distribution")
        fig_hist = px.histogram(
            df,
            x="confidence",
            color="prediction",
            nbins=20,
            color_discrete_map={"SPAM": "#ff4d4f", "HAM": "#10b981", "UNCERTAIN": "#f59e0b"},
            labels={"confidence": "Model Confidence (0.5 - 1.0)"},
        )
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    col_daily, col_weekly = st.columns(2)
    with col_daily:
        st.markdown("#### Daily Activity")
        daily_df = summary["daily_activity"]
        fig_daily = go.Figure()
        for label, color in (("SPAM", "#ff4d4f"), ("HAM", "#10b981"), ("UNCERTAIN", "#f59e0b")):
            fig_daily.add_bar(x=daily_df["date"], y=daily_df[label], name=label, marker_color=color)
        fig_daily.update_layout(
            barmode="stack",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_daily, use_container_width=True)

    with col_weekly:
        st.markdown("#### Weekly Activity")
        weekly_df = summary["weekly_activity"]
        fig_weekly = go.Figure()
        for label, color in (("SPAM", "#ff4d4f"), ("HAM", "#10b981"), ("UNCERTAIN", "#f59e0b")):
            fig_weekly.add_bar(x=weekly_df["week"], y=weekly_df[label], name=label, marker_color=color)
        fig_weekly.update_layout(
            barmode="stack",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_weekly, use_container_width=True)

    if not summary["top_indicators"].empty:
        st.markdown("#### Most Frequent Heuristic Indicators Observed")
        fig_ind = px.bar(
            summary["top_indicators"],
            x="Count",
            y="Indicator",
            orientation="h",
            color_discrete_sequence=["#00e5ff"],
        )
        fig_ind.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            yaxis={"categoryorder": "total ascending"},
            margin=dict(t=15, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_ind, use_container_width=True)

    # Model performance summary from metadata
    if service.is_loaded and service.metadata.get("test_metrics"):
        tm = service.metadata["test_metrics"]
        st.markdown("#### Active Model Benchmark (Independent Test Set)")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_metric_card("Accuracy", f"{tm['accuracy'] * 100:.2f}%")
        with m2:
            render_metric_card("Precision", f"{tm['precision'] * 100:.2f}%")
        with m3:
            render_metric_card("Recall", f"{tm['recall'] * 100:.2f}%")
        with m4:
            render_metric_card("F1-Score", f"{tm['f1_score'] * 100:.2f}%")
        with m5:
            render_metric_card("ROC-AUC", f"{tm['roc_auc']:.4f}")
