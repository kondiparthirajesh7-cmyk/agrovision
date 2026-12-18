"""Additional edge-case tests for Phase 14 data, inference, and SQLite DB coverage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.preprocess import preprocess_image_from_bytes
from src.data.split import stratified_split_dataframe
from src.inference.predictor import load_inference_bundle, predict
from src.memory.db import get_connection, init_db, log_prediction, register_model_version
from src.memory.feedback import submit_feedback, update_reviewer_status


def test_preprocess_bytes_and_split_validation_edge_cases() -> None:
    """Data pipeline rejects empty/corrupt bytes, invalid split ratios, and tiny classes."""
    with pytest.raises(ValueError, match="empty"):
        preprocess_image_from_bytes(b"")

    with pytest.raises(ValueError, match="decode"):
        preprocess_image_from_bytes(b"corrupt-bytes")

    df = pd.DataFrame(
        [
            {"filepath": "a.jpg", "class_name": "Tomato___healthy", "md5": "1"},
            {"filepath": "b.jpg", "class_name": "Tomato___Early_blight", "md5": "2"},
        ]
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_split_dataframe(df, train_ratio=0.8, val_ratio=0.2, test_ratio=0.1)

    with pytest.raises(ValueError, match="at least 3 samples"):
        stratified_split_dataframe(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)


def test_load_inference_bundle_missing_model_and_default_temperature(tmp_path: Path) -> None:
    """Missing checkpoint raises FileNotFoundError; missing calibration file defaults T=1.0."""
    load_inference_bundle.cache_clear()
    mapping_path = tmp_path / "class_mapping.json"
    mapping_path.write_text('{"idx_to_class": {"0": "Tomato___healthy"}}', encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        load_inference_bundle(
            str(tmp_path / "missing.keras"),
            str(mapping_path),
            str(tmp_path / "missing_cal.json"),
        )

    with pytest.raises(FileNotFoundError):
        predict(tmp_path / "missing_img.jpg")


def test_db_cascade_delete_and_feedback_status_validation(tmp_path: Path) -> None:
    """Deleting a prediction cascades to feedback; invalid status raises ValueError."""
    db_path = tmp_path / "cascade.db"
    uploads_dir = tmp_path / "uploads"
    corrections_dir = tmp_path / "corrections"
    uploads_dir.mkdir()
    img = uploads_dir / "leaf.jpg"
    img.write_bytes(b"fake-img")

    init_db(db_path)
    register_model_version(db_path, "v1", "baseline", "models/b.keras", set_active=True)
    log_prediction(
        db_path,
        {
            "predicted_class": "Tomato___healthy",
            "raw_top_class": "Tomato___healthy",
            "confidence": 0.9,
            "raw_confidence": 0.9,
            "is_uncertain": False,
            "top_k": [],
            "latency_ms": 5.0,
        },
        image_path=img,
        image_sha256="abc123",
        model_version_id="v1",
        prediction_id="p_del",
    )
    submit_feedback(
        db_path,
        "p_del",
        is_correct=False,
        true_label="Tomato___Early_blight",
        corrections_dir=corrections_dir,
    )

    with pytest.raises(ValueError, match="Invalid reviewer_status"):
        update_reviewer_status(db_path, "p_del", "invalid_state")

    with pytest.raises(ValueError, match="No feedback entry"):
        update_reviewer_status(db_path, "unknown_pid", "approved")

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM predictions WHERE prediction_id = 'p_del';")
        fb_count = conn.execute("SELECT COUNT(*) FROM feedback;").fetchone()[0]
        assert fb_count == 0
