"""Model Laboratory page — LSTM architecture, training curves, and test evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import EPOCHS
from pages.ui_components import render_hero, render_metric_card, render_model_status_banner
from services.prediction_service import PredictionService
from training.train import train_and_save_model


def render_model_lab_page(service: PredictionService) -> None:
    render_hero(
        "Model Laboratory",
        "Inspect Bidirectional LSTM architecture, training telemetry, and independent test evaluation.",
        badge="DEEP LEARNING // PYTORCH BILSTM",
    )
    render_model_status_banner(service)

    st.markdown("---")
    st.markdown("#### Safe On-Demand Model Training")
    st.caption(
        "Training runs locally on CPU using stratified train/validation/test splits of the "
        "UCI SMS Spam Collection dataset. The model is saved locally and never retrains automatically on startup."
    )

    train_col1, train_col2 = st.columns([1, 2])
    with train_col1:
        epochs = st.number_input("Training Epochs", min_value=3, max_value=30, value=EPOCHS, step=1)
    with train_col2:
        st.write("")
        st.write("")
        if st.button("Train / Retrain Bidirectional LSTM Model", type="primary"):
            progress_bar = st.progress(0.0, text="Preparing dataset and vocabulary...")
            status_box = st.empty()

            def _on_epoch(ep: int, total: int, m: dict[str, float]) -> None:
                progress_bar.progress(ep / total, text=f"Epoch {ep}/{total}")
                status_box.caption(
                    f"Epoch {ep}/{total} — train_loss={m['train_loss']:.4f}, "
                    f"val_loss={m['val_loss']:.4f}, val_acc={m['val_acc']:.4f}"
                )

            try:
                train_and_save_model(epochs=int(epochs), progress_callback=_on_epoch)
                service.reload()
                st.success("Training complete! Model weights, tokenizer, and metadata saved locally.")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    if not service.is_loaded or not service.metadata:
        return

    meta = service.metadata
    arch = meta.get("architecture", {})
    ds = meta.get("dataset_stats", {})
    tm = meta.get("test_metrics", {})

    st.markdown("---")
    st.markdown("#### Independent Test Set Performance")
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_metric_card("Accuracy", f"{tm.get('accuracy', 0) * 100:.2f}%")
    with m2:
        render_metric_card("Precision", f"{tm.get('precision', 0) * 100:.2f}%")
    with m3:
        render_metric_card("Recall", f"{tm.get('recall', 0) * 100:.2f}%")
    with m4:
        render_metric_card("F1-Score", f"{tm.get('f1_score', 0) * 100:.2f}%")
    with m5:
        render_metric_card("ROC-AUC", f"{tm.get('roc_auc', 0):.4f}")

    # Architecture & Dataset Metadata
    col_arch, col_ds = st.columns(2)
    with col_arch:
        st.markdown("#### LSTM Architecture & Metadata")
        st.json(
            {
                "model_version": meta.get("model_version"),
                "framework": meta.get("framework"),
                "training_date": meta.get("training_date"),
                "vocabulary_size": meta.get("vocabulary_size"),
                "max_seq_length": meta.get("max_seq_length"),
                **arch,
            }
        )
    with col_ds:
        st.markdown("#### Dataset Source & Audit")
        st.write(f"**Source:** {meta.get('dataset_source')}")
        st.info(meta.get("dataset_limitations", ""))
        st.json(ds)

    # Training curves
    hist = meta.get("training_history", [])
    if hist:
        hist_df = pd.DataFrame(hist)
        c_loss, c_acc = st.columns(2)
        with c_loss:
            st.markdown("#### Training vs Validation Loss")
            fig_loss = go.Figure()
            fig_loss.add_scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Loss")
            fig_loss.add_scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Val Loss")
            fig_loss.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                xaxis_title="Epoch",
                yaxis_title="Loss",
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        with c_acc:
            st.markdown("#### Training vs Validation Accuracy")
            fig_acc = go.Figure()
            fig_acc.add_scatter(x=hist_df["epoch"], y=hist_df["train_acc"], mode="lines+markers", name="Train Acc")
            fig_acc.add_scatter(x=hist_df["epoch"], y=hist_df["val_acc"], mode="lines+markers", name="Val Acc")
            fig_acc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                xaxis_title="Epoch",
                yaxis_title="Accuracy",
            )
            st.plotly_chart(fig_acc, use_container_width=True)

    # Confusion matrix & ROC curve
    c_cm, c_roc = st.columns(2)
    with c_cm:
        st.markdown("#### Confusion Matrix (Test Set)")
        cm = tm.get("confusion_matrix", [[0, 0], [0, 0]])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred HAM", "Pred SPAM"],
            y=["Actual HAM", "Actual SPAM"],
            color_continuous_scale="Teal",
        )
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_roc:
        st.markdown("#### ROC Curve (Test Set)")
        roc = tm.get("roc_curve", {})
        if roc.get("fpr") and roc.get("tpr"):
            fig_roc = go.Figure()
            fig_roc.add_scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"AUC = {tm.get('roc_auc', 0):.4f}",
                line=dict(color="#00e5ff", width=2.5),
            )
            fig_roc.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#64748b", dash="dash"),
            )
            fig_roc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            st.plotly_chart(fig_roc, use_container_width=True)

    # Vocabulary distribution
    top_tokens = meta.get("top_tokens", [])
    if top_tokens:
        st.markdown("#### Top 25 Training Vocabulary Tokens")
        tok_df = pd.DataFrame(top_tokens, columns=["Token", "Frequency"])
        fig_tok = px.bar(tok_df, x="Token", y="Frequency", color_discrete_sequence=["#8b5cf6"])
        fig_tok.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig_tok, use_container_width=True)
