"""Streamlit page for prediction history, filters, review queue, and accuracy trends."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.memory.analytics import (
    compute_accuracy_over_time,
    compute_feedback_metrics,
    fetch_model_versions,
    filter_prediction_history,
)
from src.memory.db import fetch_prediction_history, init_db
from src.memory.feedback import update_reviewer_status
from src.utils.config import load_config, resolve_path


def render_history_body() -> None:
    """Render the Hindsight Memory History & Analytics dashboard body."""
    st.title("Hindsight memory — prediction history & feedback analytics", icon=":material/history:")

    cfg = load_config()
    db_path = resolve_path(cfg["paths"]["db_path"])
    init_db(db_path)

    history_df = fetch_prediction_history(db_path, limit=1000)
    versions_df = fetch_model_versions(db_path)

    kpis = compute_feedback_metrics(history_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total predictions", kpis["total_predictions"], border=True)
    c2.metric("Feedback received", kpis["feedback_count"], border=True)
    c3.metric(
        "Live accuracy (feedback)",
        f"{kpis['observed_accuracy']:.1%}" if kpis["observed_accuracy"] is not None else "N/A",
        border=True,
    )
    c4.metric(
        "Corrections (approved / pending)",
        f"{kpis['approved_corrections']} / {kpis['pending_corrections']}",
        border=True,
    )

    st.subheader("Accuracy over time (real user feedback)")
    trend_mode = st.segmented_control(
        "Chart granularity",
        options=["daily", "cumulative"],
        default="daily",
        format_func=lambda m: "Daily accuracy" if m == "daily" else "Cumulative (per sample)",
    )
    trend_df = compute_accuracy_over_time(history_df, mode=trend_mode or "daily")
    if trend_df.empty:
        st.info("No feedback submitted yet. Submit feedback on Diagnose to populate this chart.")
    else:
        chart_df = trend_df.set_index("period")[["accuracy"]]
        st.line_chart(chart_df, alt="Observed prediction accuracy over feedback timeline")
        st.dataframe(trend_df, width="stretch", hide_index=True, alt="Accuracy trend summary table")

    st.subheader("Filter prediction logs")
    if history_df.empty:
        st.info("No predictions logged yet.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            unique_classes = sorted(history_df["predicted_class"].dropna().unique().tolist())
            selected_classes = st.multiselect("Predicted class", options=unique_classes)
        with f2:
            fb_filter = st.selectbox(
                "Feedback outcome",
                options=["All", "Correct", "Wrong", "No Feedback"],
            )
        with f3:
            rev_filter = st.selectbox(
                "Reviewer status",
                options=["All", "pending", "approved", "rejected"],
            )
        with f4:
            conf_range = st.slider("Calibrated confidence range", 0.0, 1.0, (0.0, 1.0), 0.05)

        filtered_df = filter_prediction_history(
            history_df,
            classes=selected_classes or None,
            feedback_filter=fb_filter,
            reviewer_status=rev_filter,
            min_confidence=conf_range[0],
            max_confidence=conf_range[1],
        )

        display_cols = [
            "prediction_id",
            "created_at",
            "model_version_id",
            "predicted_class",
            "confidence",
            "is_correct",
            "true_label",
            "reviewer_status",
            "latency_ms",
        ]
        st.dataframe(
            filtered_df[[c for c in display_cols if c in filtered_df.columns]],
            width="stretch",
            hide_index=True,
            alt="Filtered prediction and feedback history table",
        )

    st.subheader("Review queue — approve corrections for retraining")
    pending_df = (
        history_df[(history_df["is_correct"] == 0) & (history_df["reviewer_status"] == "pending")]
        if not history_df.empty
        else history_df
    )
    if pending_df.empty:
        st.success("No pending corrections awaiting review.")
    else:
        for _, row in pending_df.head(10).iterrows():
            pid = str(row["prediction_id"])
            col_thumb, col_meta, col_actions = st.columns([1, 2.5, 1.2])
            with col_thumb:
                img_path = Path(str(row["image_path"]))
                if img_path.is_file():
                    st.image(
                        str(img_path),
                        width=120,
                        alt=f"Submitted leaf image for prediction {pid}",
                    )
            with col_meta:
                st.markdown(f"**ID:** `{pid}` | **Model:** `{row['model_version_id']}`")
                st.markdown(
                    f"**Predicted:** `{row['raw_top_class']}` ({row['confidence']:.1%}) -> "
                    f"**User true label:** `{row['true_label']}`"
                )
            with col_actions:
                if st.button("Approve", key=f"approve_{pid}", type="primary"):
                    update_reviewer_status(db_path, pid, "approved")
                    st.rerun()
                if st.button("Reject", key=f"reject_{pid}"):
                    update_reviewer_status(db_path, pid, "rejected")
                    st.rerun()

    st.subheader("Registered model versions")
    if versions_df.empty:
        st.info("No model versions registered yet.")
    else:
        st.dataframe(versions_df, width="stretch", hide_index=True, alt="Registered model versions")


def render_history_page() -> None:
    """Standalone entrypoint wrapper preserving backward compatibility."""
    st.set_page_config(
        page_title="AgroVision | History & analytics",
        page_icon=":material/history:",
        layout="wide",
    )
    render_history_body()


if __name__ == "__main__":
    render_history_page()
