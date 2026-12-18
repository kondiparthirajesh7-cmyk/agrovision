"""Unit tests for Phase 11 feedback submission, corrections/ storage, and review."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.memory.db import (
    fetch_prediction_history,
    init_db,
    log_prediction,
    register_model_version,
    save_uploaded_image,
)
from src.memory.feedback import (
    fetch_feedback_summary,
    submit_feedback,
    update_reviewer_status,
)

CLASSES = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight"]


def _seed_prediction(tmp_path: Path, pid: str = "pred123") -> tuple[Path, Path]:
    db_path = tmp_path / "test.db"
    uploads_dir = tmp_path / "uploads"
    init_db(db_path)
    register_model_version(db_path, "v1.0", "mobilenetv2", "models/v1.keras", set_active=True)

    img_path, sha = save_uploaded_image(b"test-jpeg-bytes", uploads_dir, filename="leaf.jpg", prediction_id=pid)
    log_prediction(
        db_path,
        {
            "predicted_class": "Tomato___Early_blight",
            "raw_top_class": "Tomato___Early_blight",
            "confidence": 0.85,
            "raw_confidence": 0.90,
            "is_uncertain": False,
            "top_k": [],
            "latency_ms": 20.0,
        },
        image_path=img_path,
        image_sha256=sha,
        model_version_id="v1.0",
        prediction_id=pid,
    )
    return db_path, tmp_path / "corrections"


def test_submit_feedback_correct_does_not_write_corrections_folder(tmp_path: Path) -> None:
    """Confirming prediction marks feedback approved without copying to corrections/."""
    db_path, corrections_dir = _seed_prediction(tmp_path)
    res = submit_feedback(
        db_path,
        "pred123",
        is_correct=True,
        corrections_dir=corrections_dir,
        valid_classes=CLASSES,
    )

    assert res["is_correct"] is True
    assert res["true_label"] == "Tomato___Early_blight"
    assert res["correction_image_path"] is None
    assert res["reviewer_status"] == "approved"
    assert not corrections_dir.exists()


def test_submit_feedback_wrong_copies_to_corrections_and_allows_update(tmp_path: Path) -> None:
    """Wrong prediction copies image to corrections/<true_label>/ and supports updates."""
    db_path, corrections_dir = _seed_prediction(tmp_path)

    res1 = submit_feedback(
        db_path,
        "pred123",
        is_correct=False,
        true_label="Tomato___Late_blight",
        corrections_dir=corrections_dir,
        valid_classes=CLASSES,
    )
    old_file = Path(res1["correction_image_path"])
    assert old_file.is_file()
    assert old_file.parent.name == "Tomato___Late_blight"
    assert res1["reviewer_status"] == "pending"

    # Update feedback label -> old file is cleaned up and moved to new class dir
    res2 = submit_feedback(
        db_path,
        "pred123",
        is_correct=False,
        true_label="Tomato___healthy",
        corrections_dir=corrections_dir,
        valid_classes=CLASSES,
    )
    new_file = Path(res2["correction_image_path"])
    assert not old_file.exists()
    assert new_file.is_file()
    assert new_file.parent.name == "Tomato___healthy"

    update_reviewer_status(db_path, "pred123", "approved")
    summary = fetch_feedback_summary(db_path)
    assert summary["approved_corrections"] == 1
    assert summary["pending_corrections"] == 0

    history = fetch_prediction_history(db_path)
    assert history.iloc[0]["reviewer_status"] == "approved"


def test_submit_feedback_rejects_invalid_or_traversal_labels(tmp_path: Path) -> None:
    """Unknown labels or path traversal strings are rejected explicitly."""
    db_path, corrections_dir = _seed_prediction(tmp_path)

    with pytest.raises(ValueError, match="Invalid true_label"):
        submit_feedback(
            db_path,
            "pred123",
            is_correct=False,
            true_label="../evil",
            corrections_dir=corrections_dir,
            valid_classes=CLASSES,
        )

    with pytest.raises(ValueError, match="not in valid classes"):
        submit_feedback(
            db_path,
            "pred123",
            is_correct=False,
            true_label="Tomato___Invented_Class",
            corrections_dir=corrections_dir,
            valid_classes=CLASSES,
        )
