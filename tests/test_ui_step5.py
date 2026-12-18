"""Tests for Step 5 Insights summary calculations, Plotly charts, and page boot."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.ui.insights_charts import (
    build_accuracy_trend_chart,
    build_disease_donut_chart,
    summarize_insights,
)


def test_summarize_insights_computes_kpis_and_most_common() -> None:
    """summarize_insights aggregates scan counts, mode class, accuracy, and active version."""
    history_df = pd.DataFrame(
        [
            {
                "prediction_id": "1",
                "predicted_class": "Tomato___Early_blight",
                "is_correct": 1.0,
                "reviewer_status": "approved",
            },
            {
                "prediction_id": "2",
                "predicted_class": "Tomato___Early_blight",
                "is_correct": 0.0,
                "reviewer_status": "pending",
            },
            {
                "prediction_id": "3",
                "predicted_class": "Tomato___healthy",
                "is_correct": 1.0,
                "reviewer_status": "approved",
            },
        ]
    )
    versions_df = pd.DataFrame(
        [
            {"version_id": "v1.0", "is_active": 0, "test_accuracy": 0.91},
            {"version_id": "v1.1", "is_active": 1, "test_accuracy": 0.94},
        ]
    )

    summary = summarize_insights(history_df, versions_df)
    assert summary["total_scans"] == 3
    assert summary["most_common_raw"] == "Tomato___Early_blight"
    assert summary["most_common_count"] == 2
    assert summary["active_version_id"] == "v1.1"
    assert summary["active_test_accuracy"] == 0.94
    assert abs(summary["observed_accuracy"] - (2 / 3)) < 1e-3


def test_insights_plotly_donut_and_trend_charts() -> None:
    """Donut chart uses hole > 0.4 and accuracy trend emits 0-100 percentages."""
    counts_df = pd.DataFrame(
        [
            {"class_name": "Tomato___Early_blight", "label": "Tomato — Early blight", "count": 5},
            {"class_name": "Tomato___healthy", "label": "Tomato — healthy", "count": 3},
        ]
    )
    donut = build_disease_donut_chart(counts_df, render=False)
    assert donut.data[0].hole >= 0.5
    assert list(donut.data[0].values) == [5, 3]

    trend_df = pd.DataFrame(
        [
            {"period": "2026-12-10", "accuracy": 0.75, "samples": 4},
            {"period": "2026-12-11", "accuracy": 0.90, "samples": 10},
        ]
    )
    line = build_accuracy_trend_chart(trend_df, mode="daily", render=False)
    assert list(line.data[0].y) == [75.0, 90.0]


def test_insights_page_boots_cleanly_in_apptest() -> None:
    """Navigating to Insights page renders cleanly without exceptions."""
    app_file = Path(__file__).resolve().parents[1] / "app" / "app.py"
    at = AppTest.from_file(str(app_file))
    at.run(timeout=20)
    at.switch_page("app_pages/insights.py")
    at.run(timeout=20)
    assert not at.exception
