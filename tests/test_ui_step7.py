"""Unit tests for Step 7 batch mode, learning progress calculation, and safety polish."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.ui.batch import summarize_batch_results
from app.ui.insights_charts import compute_learning_progress
from app.ui.theme import BRAND


def test_summarize_batch_results_computes_field_health_score_and_table() -> None:
    """Batch aggregation computes healthy/diseased/uncertain counts and weighted health score."""
    empty = summarize_batch_results([])
    assert empty["total_leaves"] == 0
    assert empty["field_health_score"] == 0.0

    records = [
        {
            "filename": "leaf_1.jpg",
            "predicted_class": "Tomato___healthy",
            "display_label": "Healthy",
            "confidence": 0.96,
            "severity_level": "Mild",
            "affected_pct": 2.0,
            "is_uncertain": False,
            "latency_ms": 21.3,
        },
        {
            "filename": "leaf_2.jpg",
            "predicted_class": "Tomato___Early_blight",
            "display_label": "Early blight",
            "confidence": 0.88,
            "severity_level": "Severe",
            "affected_pct": 48.0,
            "is_uncertain": False,
            "latency_ms": 25.0,
        },
        {
            "filename": "leaf_3.jpg",
            "predicted_class": "Unknown",
            "display_label": "Unknown",
            "confidence": 0.42,
            "severity_level": "Moderate",
            "affected_pct": 18.0,
            "is_uncertain": True,
            "latency_ms": 19.7,
        },
        {
            "filename": "corrupt.jpg",
            "error": "Cannot decode image",
        },
    ]
    res = summarize_batch_results(records)
    assert res["total_leaves"] == 3
    assert res["failed_count"] == 1
    assert res["healthy_count"] == 1
    assert res["diseased_count"] == 1
    assert res["uncertain_count"] == 1
    # Weighted points: 100 (healthy) + 10 (severe diseased) + 50 (uncertain) = 160 / 3 = 53.3
    assert res["field_health_score"] == 53.3
    assert res["health_tier"] == "Watch"
    assert len(res["table_df"]) == 3
    assert list(res["table_df"].columns) == [
        "Leaf file",
        "Diagnosis",
        "Confidence",
        "Severity (est.)",
        "Status",
        "Latency (ms)",
    ]


def test_compute_learning_progress_uses_real_db_rows_only() -> None:
    """Learning progress refuses to fabricate improvement when only v1 exists."""
    history_df = pd.DataFrame(
        [
            {"is_correct": 1, "reviewer_status": "approved"},
            {"is_correct": 0, "reviewer_status": "pending"},
            {"is_correct": 0, "reviewer_status": "pending"},
            {"is_correct": 0, "reviewer_status": "approved"},
        ]
    )
    single_version = pd.DataFrame(
        [
            {
                "version_id": "v1.0-mobilenetv2",
                "test_accuracy": 0.88,
                "is_active": 1,
                "promoted_at": "2026-12-01T10:00:00Z",
            }
        ]
    )
    no_compare = compute_learning_progress(single_version, history_df, min_approved_threshold=5)
    assert no_compare["has_comparison"] is False
    assert no_compare["delta_pct_points"] is None
    assert no_compare["pending_corrections"] == 2
    assert no_compare["approved_corrections"] == 1
    assert no_compare["retrain_ready"] is False

    two_versions = pd.DataFrame(
        [
            {
                "version_id": "v1.1-hindsight",
                "test_accuracy": 0.935,
                "is_active": 1,
                "promoted_at": "2026-12-10T10:00:00Z",
            },
            {
                "version_id": "v1.0-mobilenetv2",
                "test_accuracy": 0.88,
                "is_active": 0,
                "promoted_at": "2026-12-01T10:00:00Z",
            },
        ]
    )
    improved = compute_learning_progress(two_versions, history_df, min_approved_threshold=1)
    assert improved["has_comparison"] is True
    assert improved["delta_pct_points"] == 5.5
    assert "Model improved by +5.5% since v1.0-mobilenetv2" in improved["headline"]
    assert improved["retrain_ready"] is True


def test_step7_pages_render_batch_toggle_learning_card_and_disclaimer() -> None:
    """Batch mode toggle, Insights learning card, and safety disclaimer render cleanly."""
    app_pages_dir = Path(__file__).resolve().parents[1] / "app" / "app_pages"

    diag = AppTest.from_file(str(app_pages_dir / "diagnose.py"), default_timeout=20)
    diag.run()
    assert not diag.exception
    diag.segmented_control[0].set_value("Batch scan").run()
    assert not diag.exception
    assert any("No batch images uploaded yet" in html.value for html in diag.html)

    ins = AppTest.from_file(str(app_pages_dir / "insights.py"), default_timeout=20)
    ins.run()
    assert not ins.exception
    assert any("Hindsight model-learning progress" in sub.value for sub in ins.subheader)
    assert any(BRAND["disclaimer"] in info.value for info in ins.info)

    abt = AppTest.from_file(str(app_pages_dir / "about.py"), default_timeout=20)
    abt.run()
    assert not abt.exception
    assert any(BRAND["disclaimer"] in info.value for info in abt.info)
