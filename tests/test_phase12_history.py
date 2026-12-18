"""Unit and Streamlit smoke tests for Phase 12 history, filters, and accuracy trends."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.memory.analytics import (
    compute_accuracy_over_time,
    compute_feedback_metrics,
    fetch_model_versions,
    filter_prediction_history,
)
from src.memory.db import init_db, register_model_version


def _build_sample_history_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "prediction_id": "p1",
                "created_at": "2026-12-10T10:00:00Z",
                "model_version_id": "v1.0",
                "predicted_class": "Tomato___healthy",
                "confidence": 0.92,
                "is_correct": 1.0,
                "true_label": "Tomato___healthy",
                "reviewer_status": "approved",
                "feedback_created_at": "2026-12-10T10:01:00Z",
            },
            {
                "prediction_id": "p2",
                "created_at": "2026-12-10T11:00:00Z",
                "model_version_id": "v1.0",
                "predicted_class": "Tomato___Early_blight",
                "confidence": 0.65,
                "is_correct": 0.0,
                "true_label": "Tomato___Late_blight",
                "reviewer_status": "pending",
                "feedback_created_at": "2026-12-10T11:02:00Z",
            },
            {
                "prediction_id": "p3",
                "created_at": "2026-12-11T09:00:00Z",
                "model_version_id": "v1.1",
                "predicted_class": "Tomato___Early_blight",
                "confidence": 0.88,
                "is_correct": 1.0,
                "true_label": "Tomato___Early_blight",
                "reviewer_status": "approved",
                "feedback_created_at": "2026-12-11T09:05:00Z",
            },
            {
                "prediction_id": "p4",
                "created_at": "2026-12-11T10:00:00Z",
                "model_version_id": "v1.1",
                "predicted_class": "Tomato___Leaf_Mold",
                "confidence": 0.55,
                "is_correct": None,
                "true_label": None,
                "reviewer_status": None,
                "feedback_created_at": None,
            },
        ]
    )


def test_filter_prediction_history_subsets_accurately() -> None:
    """Filters correctly isolate class, feedback outcome, reviewer status, and confidence."""
    df = _build_sample_history_df()

    wrong_only = filter_prediction_history(df, feedback_filter="Wrong", reviewer_status="pending")
    assert wrong_only["prediction_id"].tolist() == ["p2"]

    high_conf_blight = filter_prediction_history(
        df,
        classes=["Tomato___Early_blight"],
        min_confidence=0.80,
    )
    assert high_conf_blight["prediction_id"].tolist() == ["p3"]

    no_fb = filter_prediction_history(df, feedback_filter="No Feedback")
    assert no_fb["prediction_id"].tolist() == ["p4"]


def test_compute_feedback_metrics_and_accuracy_over_time() -> None:
    """KPI metrics and daily/cumulative accuracy curves reflect real feedback accurately."""
    df = _build_sample_history_df()
    kpis = compute_feedback_metrics(df)

    assert kpis["total_predictions"] == 4
    assert kpis["feedback_count"] == 3
    assert kpis["correct_count"] == 2
    assert kpis["wrong_count"] == 1
    assert kpis["pending_corrections"] == 1
    assert abs(kpis["observed_accuracy"] - (2 / 3)) < 1e-3

    daily = compute_accuracy_over_time(df, mode="daily")
    assert daily["period"].tolist() == ["2026-12-10", "2026-12-11"]
    assert daily["accuracy"].tolist() == [0.5, 1.0]

    cum = compute_accuracy_over_time(df, mode="cumulative")
    assert len(cum) == 3
    assert cum["accuracy"].tolist() == [1.0, 0.5, 0.6667]


def test_fetch_model_versions_and_history_page_boot(tmp_path: Path) -> None:
    """Model versions query works and Streamlit history page boots without error."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    register_model_version(db_path, "v1.0", "mobilenetv2", "models/v1.keras", set_active=True)

    versions = fetch_model_versions(db_path)
    assert len(versions) == 1
    assert versions.iloc[0]["is_active"] == 1

    page_file = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "pages"
        / "1_History_and_Analytics.py"
    )
    at = AppTest.from_file(str(page_file))
    at.run(timeout=15)
    assert not at.exception
