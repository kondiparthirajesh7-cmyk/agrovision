"""Insights dashboard page — scan KPIs, disease donut, feedback accuracy trend, and model badge."""

from __future__ import annotations

import streamlit as st

from app.ui.components import empty_state, footer, hero_header, safety_disclaimer_banner
from app.ui.insights_charts import (
    build_accuracy_trend_chart,
    build_disease_donut_chart,
    compute_learning_progress,
    summarize_insights,
)
from src.memory.analytics import compute_accuracy_over_time, fetch_model_versions
from src.memory.db import fetch_prediction_history, init_db
from src.utils.config import load_config, resolve_path

cfg = load_config()
db_path = resolve_path(cfg["paths"]["db_path"])
init_db(db_path)

hero_header(
    "Field & model insights",
    "Monitor scan volume, disease prevalence, real-world feedback accuracy, and active model lineage.",
    eyebrow="Observability & Hindsight Memory",
)

history_df = fetch_prediction_history(db_path, limit=1000)
versions_df = fetch_model_versions(db_path)
summary = summarize_insights(history_df, versions_df)
min_retrain_samples = int(cfg.get("memory", {}).get("min_approved_corrections", 5))
learning = compute_learning_progress(
    versions_df,
    history_df,
    min_approved_threshold=min_retrain_samples,
)

# Active model version badge (color + icon + explicit text)
if summary["active_version_id"] != "Unregistered":
    st.badge(
        f"Active model: {summary['active_version_id']}",
        icon=":material/deployed_code:",
        color="green",
    )
else:
    st.badge(
        "Model version: Not registered yet",
        icon=":material/schedule:",
        color="orange",
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total scans", summary["total_scans"], border=True, height="stretch")
c2.metric(
    "Most common finding",
    summary["most_common_label"],
    delta=f"{summary['most_common_pct']:.1f}% ({summary['most_common_count']})"
    if summary["most_common_count"] > 0
    else None,
    border=True,
    height="stretch",
)
c3.metric(
    "Real-world accuracy",
    f"{summary['observed_accuracy']:.1%}" if summary["observed_accuracy"] is not None else "N/A",
    delta=f"{summary['feedback_count']} reviewed" if summary["feedback_count"] > 0 else None,
    border=True,
    height="stretch",
)
c4.metric(
    "Active model version",
    summary["active_version_id"],
    delta=(
        f"Holdout test acc {summary['active_test_accuracy']:.1%}"
        if summary["active_test_accuracy"] is not None
        else None
    ),
    border=True,
    height="stretch",
)

# --- Step 7 (Feature G): Model-learning progress card (strictly real DB values) ---
with st.container(border=True):
    st.subheader("Hindsight model-learning progress", icon=":material/model_training:")
    lp1, lp2, lp3 = st.columns([1.4, 1.0, 1.0])
    with lp1:
        if learning["has_comparison"] and learning["delta_pct_points"] is not None:
            st.metric(
                "Holdout gain since baseline",
                learning["headline"],
                delta=(
                    f"{learning['baseline_test_accuracy']:.1%} -> "
                    f"{learning['active_test_accuracy']:.1%} ({learning['baseline_version_id']} vs {learning['active_version_id']})"
                ),
                border=True,
                height="stretch",
            )
        else:
            st.metric(
                "Model improvement tracking",
                f"{learning['version_count']} version(s)",
                border=True,
                height="stretch",
            )
            st.caption(learning["headline"])
    with lp2:
        st.metric(
            "Pending user corrections",
            learning["pending_corrections"],
            delta="Awaiting review on History",
            border=True,
            height="stretch",
        )
    with lp3:
        st.metric(
            "Approved for retraining",
            f"{learning['approved_corrections']} / {learning['min_approved_threshold']}",
            delta="Ready for retrain.py" if learning["retrain_ready"] else "Need more approved samples",
            border=True,
            height="stretch",
        )
    progress_ratio = min(
        1.0,
        learning["approved_corrections"] / max(1, learning["min_approved_threshold"]),
    )
    st.progress(
        progress_ratio,
        text=(
            "Retrain threshold met — run `python -m src.memory.retrain` to train & evaluate a candidate model."
            if learning["retrain_ready"]
            else f"{max(0, learning['min_approved_threshold'] - learning['approved_corrections'])} more approved correction(s) needed to reach the retrain threshold."
        ),
    )

if history_df.empty:
    empty_state(
        "Waiting for scan activity",
        "Run a few diagnoses and submit thumbs-up/down feedback on Diagnose to populate the disease donut and accuracy trend charts.",
        icon=":material/insights:",
        action_hint="Even sample leaf scans on Diagnose appear here automatically.",
    )
else:
    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True, height="stretch"):
            build_disease_donut_chart(summary["disease_counts_df"])

    with col_right:
        with st.container(border=True, height="stretch"):
            trend_mode = st.segmented_control(
                "Accuracy trend granularity",
                options=["daily", "cumulative"],
                default="daily",
                format_func=lambda m: "Daily" if m == "daily" else "Cumulative",
                key="insights_trend_mode",
            )
            trend_df = compute_accuracy_over_time(history_df, mode=trend_mode or "daily")
            if trend_df.empty:
                empty_state(
                    "No feedback accuracy data yet",
                    "Submit thumbs-up or thumbs-down feedback on Diagnose to track real-world accuracy over time.",
                    icon=":material/thumbs_up_down:",
                )
            else:
                build_accuracy_trend_chart(trend_df, mode=trend_mode or "daily")

    with st.container(border=True):
        st.subheader("Disease breakdown & model versions", icon=":material/table_chart:")
        t_left, t_right = st.columns(2)
        with t_left:
            st.dataframe(
                summary["disease_counts_df"][["label", "count"]],
                width="stretch",
                hide_index=True,
                alt="Count of scans per predicted tomato leaf class",
            )
        with t_right:
            if not versions_df.empty:
                st.dataframe(
                    versions_df[["version_id", "model_name", "test_accuracy", "macro_f1", "is_active"]],
                    width="stretch",
                    hide_index=True,
                    alt="Registered model versions and holdout metrics",
                )
            else:
                st.info("No registered model versions found yet.", icon=":material/info:")

safety_disclaimer_banner()
footer()
