"""Pure aggregation and Plotly chart builders for the AgroVision Insights dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.resources import format_class_label
from app.ui.theme import get_active_palette
from src.memory.analytics import compute_feedback_metrics


def summarize_insights(
    history_df: pd.DataFrame,
    versions_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute top-level Insights KPIs and disease breakdown from SQLite tables."""
    kpis = compute_feedback_metrics(history_df)

    most_common_raw = None
    most_common_count = 0
    most_common_pct = 0.0
    disease_counts_df = pd.DataFrame(columns=["class_name", "label", "count"])

    if not history_df.empty:
        counts = history_df["predicted_class"].fillna("Unknown").value_counts()
        disease_counts_df = pd.DataFrame(
            {
                "class_name": counts.index.astype(str),
                "label": [format_class_label(str(c)) for c in counts.index],
                "count": counts.values.astype(int),
            }
        )
        if not disease_counts_df.empty:
            most_common_raw = str(disease_counts_df.iloc[0]["class_name"])
            most_common_count = int(disease_counts_df.iloc[0]["count"])
            most_common_pct = round(most_common_count / max(1, len(history_df)) * 100.0, 1)

    active_version_id = "Unregistered"
    active_test_acc: float | None = None
    if not versions_df.empty:
        active_rows = versions_df[versions_df["is_active"] == 1]
        chosen = active_rows.iloc[0] if not active_rows.empty else versions_df.iloc[0]
        active_version_id = str(chosen["version_id"])
        if pd.notna(chosen.get("test_accuracy")):
            active_test_acc = float(chosen["test_accuracy"])

    return {
        "total_scans": kpis["total_predictions"],
        "feedback_count": kpis["feedback_count"],
        "observed_accuracy": kpis["observed_accuracy"],
        "pending_corrections": kpis["pending_corrections"],
        "approved_corrections": kpis["approved_corrections"],
        "most_common_raw": most_common_raw,
        "most_common_label": format_class_label(most_common_raw) if most_common_raw else "None yet",
        "most_common_count": most_common_count,
        "most_common_pct": most_common_pct,
        "active_version_id": active_version_id,
        "active_test_accuracy": active_test_acc,
        "disease_counts_df": disease_counts_df,
    }


def build_disease_donut_chart(
    disease_counts_df: pd.DataFrame,
    *,
    render: bool = True,
) -> go.Figure:
    """Build (and optionally render) a Plotly donut chart of predicted disease counts."""
    palette = get_active_palette()
    colors = [
        palette["primary"],
        "#00796B",
        "#F9A825",
        "#EF6C00",
        palette["diseased"],
        "#5E35B1",
        "#546E7A",
        "#26A69A",
        "#8D6E63",
        "#78909C",
    ]
    total = int(disease_counts_df["count"].sum()) if not disease_counts_df.empty else 0

    fig = go.Figure(
        go.Pie(
            labels=disease_counts_df["label"].tolist(),
            values=disease_counts_df["count"].tolist(),
            hole=0.56,
            textinfo="percent+label",
            textposition="inside",
            marker={"colors": colors[: len(disease_counts_df)]},
            hovertemplate="<b>%{label}</b><br>Scans: %{value} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Predicted disease distribution", "font": {"size": 15, "color": palette["text"]}},
        annotations=[
            {
                "text": f"<b>{total}</b><br>scans",
                "x": 0.5,
                "y": 0.5,
                "font_size": 15,
                "showarrow": False,
                "font": {"color": palette["text"]},
            }
        ],
        showlegend=True,
        legend={"orientation": "h", "yanchor": "top", "y": -0.08},
        height=350,
        margin={"l": 12, "r": 12, "t": 44, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": palette["text"]},
    )

    if render:
        top_lbl = disease_counts_df.iloc[0]["label"] if not disease_counts_df.empty else "None"
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Donut chart of {total} scans; most frequent category is {top_lbl}.",
        )
    return fig


def build_accuracy_trend_chart(
    trend_df: pd.DataFrame,
    *,
    mode: str = "daily",
    render: bool = True,
) -> go.Figure:
    """Build (and optionally render) a Plotly line chart of real-world feedback accuracy."""
    palette = get_active_palette()
    periods = trend_df["period"].astype(str).tolist()
    acc_pct = [round(float(v) * 100.0, 1) for v in trend_df["accuracy"]]
    samples = trend_df["samples"].astype(int).tolist()

    fig = go.Figure(
        go.Scatter(
            x=periods,
            y=acc_pct,
            mode="lines+markers",
            line={"color": palette["primary"], "width": 3},
            marker={"size": 8, "color": palette["primary"]},
            fill="tozeroy",
            fillcolor=palette["primary_soft"],
            customdata=samples,
            hovertemplate=(
                "<b>%{x}</b><br>Accuracy: %{y:.1f}%<br>Feedback samples: %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title={
            "text": f"Real-world feedback accuracy ({mode})",
            "font": {"size": 15, "color": palette["text"]},
        },
        xaxis={"title": "Date (UTC)" if mode == "daily" else "Feedback sequence", "gridcolor": palette["border"]},
        yaxis={"title": "Accuracy (%)", "range": [0, 108], "gridcolor": palette["border"]},
        height=350,
        margin={"l": 16, "r": 16, "t": 44, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": palette["text"]},
    )

    if render:
        latest_acc = acc_pct[-1] if acc_pct else 0.0
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Feedback accuracy trend ({mode}); latest accuracy is {latest_acc:.1f}%.",
        )
    return fig


def compute_learning_progress(
    versions_df: pd.DataFrame,
    history_df: pd.DataFrame,
    *,
    min_approved_threshold: int = 5,
) -> dict[str, Any]:
    """Compute real hindsight-learning progress strictly from SQLite version and feedback tables."""
    kpis = compute_feedback_metrics(history_df)
    pending = int(kpis["pending_corrections"])
    approved = int(kpis["approved_corrections"])
    threshold = max(1, int(min_approved_threshold))

    if versions_df.empty:
        return {
            "pending_corrections": pending,
            "approved_corrections": approved,
            "min_approved_threshold": threshold,
            "retrain_ready": approved >= threshold,
            "version_count": 0,
            "baseline_version_id": None,
            "active_version_id": None,
            "baseline_test_accuracy": None,
            "active_test_accuracy": None,
            "delta_pct_points": None,
            "has_comparison": False,
            "headline": "No registered model versions in SQLite yet.",
        }

    ordered = (
        versions_df.sort_values("promoted_at", ascending=True, kind="mergesort").reset_index(drop=True)
        if "promoted_at" in versions_df.columns
        else versions_df.iloc[::-1].reset_index(drop=True)
    )
    baseline_row = ordered.iloc[0]
    active_rows = ordered[ordered["is_active"] == 1] if "is_active" in ordered.columns else ordered.iloc[-1:]
    active_row = active_rows.iloc[-1] if not active_rows.empty else ordered.iloc[-1]

    baseline_id = str(baseline_row["version_id"])
    active_id = str(active_row["version_id"])
    baseline_acc = float(baseline_row["test_accuracy"]) if pd.notna(baseline_row.get("test_accuracy")) else None
    active_acc = float(active_row["test_accuracy"]) if pd.notna(active_row.get("test_accuracy")) else None

    has_comparison = (
        len(ordered) >= 2
        and baseline_id != active_id
        and baseline_acc is not None
        and active_acc is not None
    )

    if has_comparison and baseline_acc is not None and active_acc is not None:
        delta_pts = round((active_acc - baseline_acc) * 100.0, 1)
        if delta_pts >= 0:
            headline = f"Model improved by {delta_pts:+.1f}% since {baseline_id}"
        else:
            headline = f"Model changed by {delta_pts:+.1f}% vs {baseline_id}"
    elif len(ordered) == 1:
        delta_pts = None
        headline = f"Baseline {baseline_id} active — awaiting retrained version to compare"
    else:
        delta_pts = None
        headline = f"Comparing {active_id} against {baseline_id} requires logged holdout test accuracy"

    return {
        "pending_corrections": pending,
        "approved_corrections": approved,
        "min_approved_threshold": threshold,
        "retrain_ready": approved >= threshold,
        "version_count": int(len(ordered)),
        "baseline_version_id": baseline_id,
        "active_version_id": active_id,
        "baseline_test_accuracy": baseline_acc,
        "active_test_accuracy": active_acc,
        "delta_pct_points": delta_pts,
        "has_comparison": has_comparison,
        "headline": headline,
    }
