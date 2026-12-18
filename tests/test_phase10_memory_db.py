"""Unit tests for Phase 10 SQLite schema, model versions, uploads, and logging."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.memory.db import (
    fetch_prediction_history,
    get_active_model_version,
    get_connection,
    init_db,
    log_prediction,
    register_model_version,
    save_uploaded_image,
)


def test_init_db_creates_schema_and_enforces_foreign_keys(tmp_path: Path) -> None:
    """Database schema creates all 3 tables and rejects orphan feedback inserts."""
    db_path = tmp_path / "test.db"
    init_db(db_path)

    with get_connection(db_path) as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert {"model_version", "predictions", "feedback"}.issubset(tables)

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO feedback (prediction_id, is_correct, true_label, created_at)
                VALUES ('nonexistent_pid', 0, 'Tomato___healthy', '2026-01-01T00:00:00Z');
                """
            )


def test_register_model_version_keeps_single_active_version(tmp_path: Path) -> None:
    """Promoting a new model version deactivates previous active versions."""
    db_path = tmp_path / "test.db"
    init_db(db_path)

    register_model_version(db_path, "v1.0", "mobilenetv2", "models/v1.keras", set_active=True)
    register_model_version(db_path, "v1.1", "mobilenetv2", "models/v1_1.keras", set_active=True)

    active = get_active_model_version(db_path)
    assert active is not None
    assert active["version_id"] == "v1.1"

    with get_connection(db_path) as conn:
        active_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM model_version WHERE is_active = 1;"
        ).fetchone()["cnt"]
        assert active_count == 1


def test_save_uploaded_image_sanitizes_path_and_logs_prediction(tmp_path: Path) -> None:
    """Uploaded bytes are stored safely and logged into predictions table."""
    db_path = tmp_path / "test.db"
    uploads_dir = tmp_path / "uploads"
    init_db(db_path)
    register_model_version(db_path, "v1.0", "mobilenetv2", "models/v1.keras", set_active=True)

    saved_path, sha = save_uploaded_image(
        b"fake-png-payload",
        uploads_dir,
        filename="../../etc/evil.PNG",
        prediction_id="pred001",
    )
    assert saved_path.parent == uploads_dir.resolve()
    assert saved_path.name.startswith("pred001_")
    assert saved_path.suffix == ".png"

    fake_result = {
        "predicted_class": "Tomato___Early_blight",
        "raw_top_class": "Tomato___Early_blight",
        "confidence": 0.9123,
        "raw_confidence": 0.9501,
        "is_uncertain": False,
        "top_k": [{"class_name": "Tomato___Early_blight", "confidence": 0.9123}],
        "latency_ms": 42.5,
    }
    pid = log_prediction(
        db_path,
        fake_result,
        image_path=saved_path,
        image_sha256=sha,
        model_version_id="v1.0",
        prediction_id="pred001",
    )
    assert pid == "pred001"

    history = fetch_prediction_history(db_path)
    assert len(history) == 1
    assert history.iloc[0]["predicted_class"] == "Tomato___Early_blight"
    assert history.iloc[0]["model_version_id"] == "v1.0"
