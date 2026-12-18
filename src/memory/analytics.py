"""Analytics, filtering, and real-feedback accuracy-over-time calculations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.memory.db import get_connection


def fetch_model_versions(db_path: str | Path) -> pd.DataFrame:
    """Return all registered model versions ordered newest first."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                version_id,
                model_name,
                checkpoint_path,
                temperature,
                val_accuracy,
                test_accuracy,
                macro_f1,
                is_active,
                promoted_at,
                notes
            FROM model_version
            ORDER BY promoted_at DESC;
            """,
            conn,
        )


def filter_prediction_history(
    df: pd.DataFrame,
    *,
    classes: Sequence[str] | None = None,
    feedback_filter: str = "All",
    reviewer_status: str = "All",
    model_versions: Sequence[str] | None = None,
    min_confidence: float = 0.0,
    max_confidence: float = 1.0,
) -> pd.DataFrame:
    """Filter joined prediction/feedback history DataFrame."""
    if df.empty:
        return df.copy()

    mask = (df["confidence"] >= float(min_confidence)) & (
        df["confidence"] <= float(max_confidence)
    )

    if classes:
        mask &= df["predicted_class"].isin(list(classes))

    if model_versions:
        mask &= df["model_version_id"].isin(list(model_versions))

    if feedback_filter == "Correct":
        mask &= df["is_correct"] == 1
    elif feedback_filter == "Wrong":
        mask &= df["is_correct"] == 0
    elif feedback_filter == "No Feedback":
        mask &= df["is_correct"].isna()

    if reviewer_status != "All":
        mask &= df["reviewer_status"] == reviewer_status

    return df.loc[mask].reset_index(drop=True)


def compute_feedback_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary KPIs from prediction & feedback history."""
    if df.empty:
        return {
            "total_predictions": 0,
            "feedback_count": 0,
            "correct_count": 0,
            "wrong_count": 0,
            "observed_accuracy": None,
            "pending_corrections": 0,
            "approved_corrections": 0,
        }

    fb_rows = df[df["is_correct"].notna()]
    correct = int((fb_rows["is_correct"] == 1).sum())
    wrong = int((fb_rows["is_correct"] == 0).sum())
    fb_total = correct + wrong
    observed_acc = round(correct / fb_total, 4) if fb_total > 0 else None

    pending = int(((df["is_correct"] == 0) & (df["reviewer_status"] == "pending")).sum())
    approved = int(((df["is_correct"] == 0) & (df["reviewer_status"] == "approved")).sum())

    return {
        "total_predictions": int(len(df)),
        "feedback_count": fb_total,
        "correct_count": correct,
        "wrong_count": wrong,
        "observed_accuracy": observed_acc,
        "pending_corrections": pending,
        "approved_corrections": approved,
    }


def compute_accuracy_over_time(
    df: pd.DataFrame,
    *,
    mode: str = "daily",
) -> pd.DataFrame:
    """Compute real-feedback accuracy over time (`daily` or `cumulative` order).

    Args:
        df: Joined prediction + feedback DataFrame from `fetch_prediction_history`.
        mode: `'daily'` groups by UTC calendar date; `'cumulative'` computes running
            accuracy ordered chronologically by feedback timestamp.

    Returns:
        DataFrame ready for charting (`period` / `accuracy` / `samples`).
    """
    fb_rows = df[df["is_correct"].notna()].copy()
    if fb_rows.empty:
        return pd.DataFrame(columns=["period", "accuracy", "samples"])

    fb_rows["timestamp"] = pd.to_datetime(
        fb_rows["feedback_created_at"].fillna(fb_rows["created_at"]),
        utc=True,
        errors="coerce",
    )
    fb_rows = fb_rows.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if fb_rows.empty:
        return pd.DataFrame(columns=["period", "accuracy", "samples"])

    if mode == "daily":
        fb_rows["date"] = fb_rows["timestamp"].dt.strftime("%Y-%m-%d")
        grouped = (
            fb_rows.groupby("date", as_index=False)
            .agg(
                accuracy=("is_correct", "mean"),
                samples=("is_correct", "count"),
            )
            .rename(columns={"date": "period"})
        )
        grouped["accuracy"] = grouped["accuracy"].round(4)
        return grouped

    if mode == "cumulative":
        fb_rows["samples"] = range(1, len(fb_rows) + 1)
        fb_rows["accuracy"] = (fb_rows["is_correct"].cumsum() / fb_rows["samples"]).round(4)
        fb_rows["period"] = fb_rows["samples"].astype(str)
        return fb_rows[["period", "accuracy", "samples"]]

    raise ValueError(f"Unsupported accuracy trend mode '{mode}'. Use 'daily' or 'cumulative'.")
