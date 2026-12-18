"""Tests for Step 4 History gallery filtering, thumbnail loader, and History UI."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.ui.gallery import filter_history_gallery, load_gallery_thumbnail


def test_filter_history_gallery_filters_disease_date_wrong_and_low_conf() -> None:
    """Gallery filter handles disease, date range, wrong-only, and low-confidence toggles."""
    df = pd.DataFrame(
        [
            {
                "prediction_id": "a1",
                "created_at": "2026-12-10T10:00:00Z",
                "predicted_class": "Tomato___healthy",
                "confidence": 0.95,
                "is_uncertain": 0,
                "is_correct": 1.0,
            },
            {
                "prediction_id": "a2",
                "created_at": "2026-12-12T10:00:00Z",
                "predicted_class": "Tomato___Early_blight",
                "confidence": 0.52,
                "is_uncertain": 1,
                "is_correct": 0.0,
            },
            {
                "prediction_id": "a3",
                "created_at": "2026-12-14T10:00:00Z",
                "predicted_class": "Tomato___Early_blight",
                "confidence": 0.88,
                "is_uncertain": 0,
                "is_correct": 0.0,
            },
        ]
    )

    wrong = filter_history_gallery(df, wrong_only=True)
    assert wrong["prediction_id"].tolist() == ["a2", "a3"]

    low_conf = filter_history_gallery(df, low_confidence_only=True, confidence_threshold=0.60)
    assert low_conf["prediction_id"].tolist() == ["a2"]

    dated = filter_history_gallery(
        df,
        diseases=["Tomato___Early_blight"],
        start_date=date(2026, 12, 13),
        end_date=date(2026, 12, 15),
    )
    assert dated["prediction_id"].tolist() == ["a3"]


def test_load_gallery_thumbnail_handles_valid_and_missing(tmp_path: Path) -> None:
    """Thumbnail loader crops valid images to target square and returns None when missing."""
    img_path = tmp_path / "leaf.jpg"
    Image.new("RGB", (400, 200), color=(30, 160, 40)).save(img_path, format="JPEG")

    thumb = load_gallery_thumbnail(str(img_path), size=(160, 160))
    assert thumb is not None
    assert thumb.size == (160, 160)

    assert load_gallery_thumbnail(str(tmp_path / "does_not_exist.jpg")) is None


def test_history_gallery_page_boots_cleanly() -> None:
    """Switching to History page in AppTest renders gallery/empty-state without errors."""
    app_file = Path(__file__).resolve().parents[1] / "app" / "app.py"
    at = AppTest.from_file(str(app_file))
    at.run(timeout=20)
    at.switch_page("app_pages/history.py")
    at.run(timeout=20)
    assert not at.exception
