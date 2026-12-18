"""User feedback collection, validation, and automatic corrections/ storage."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from src.memory.db import get_connection
from src.utils.logger import setup_logger

logger = setup_logger("agrovision.memory.feedback")

VALID_REVIEW_STATUSES = {"pending", "approved", "rejected"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def submit_feedback(
    db_path: str | Path,
    prediction_id: str,
    is_correct: bool,
    true_label: str | None = None,
    *,
    corrections_dir: str | Path,
    valid_classes: Iterable[str] | None = None,
    auto_approve: bool = False,
    notes: str | None = None,
) -> dict[str, Any]:
    """Record user feedback for a logged prediction and copy wrong predictions to corrections/.

    Args:
        db_path: SQLite database path.
        prediction_id: Target prediction ID from `predictions`.
        is_correct: True if the model's prediction was correct; False otherwise.
        true_label: Ground-truth class label (required when `is_correct=False`).
        corrections_dir: Root folder where corrected images are stored per class.
        valid_classes: Optional allowed class names to prevent invalid/malicious labels.
        auto_approve: If True, sets `reviewer_status='approved'`; defaults to `'pending'`.
        notes: Optional user notes.

    Returns:
        Dictionary summarizing the persisted feedback row.
    """
    with get_connection(db_path) as conn:
        pred_row = conn.execute(
            "SELECT * FROM predictions WHERE prediction_id = ?;",
            (prediction_id,),
        ).fetchone()
        if pred_row is None:
            raise ValueError(f"Prediction ID not found: {prediction_id}")

        existing_fb = conn.execute(
            "SELECT correction_image_path FROM feedback WHERE prediction_id = ?;",
            (prediction_id,),
        ).fetchone()

        resolved_label = (
            true_label.strip()
            if (not is_correct and true_label)
            else (true_label.strip() if true_label else str(pred_row["raw_top_class"]))
        )

        if not resolved_label or "/" in resolved_label or "\\" in resolved_label or ".." in resolved_label:
            raise ValueError(f"Invalid true_label value: {resolved_label!r}")

        if valid_classes is not None:
            allowed = set(valid_classes)
            if resolved_label not in allowed:
                raise ValueError(
                    f"Label '{resolved_label}' is not in valid classes ({len(allowed)} classes)."
                )

        # Clean up any old correction file if user updates previous feedback on this prediction.
        if existing_fb is not None and existing_fb["correction_image_path"]:
            old_path = Path(existing_fb["correction_image_path"])
            if old_path.is_file():
                old_path.unlink()

        correction_path_str: str | None = None
        if not is_correct:
            src_image = Path(pred_row["image_path"])
            if not src_image.is_file():
                raise FileNotFoundError(
                    f"Stored upload image missing for prediction {prediction_id}: {src_image}"
                )
            dest_dir = Path(corrections_dir) / resolved_label
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = (dest_dir / f"{prediction_id}{src_image.suffix.lower()}").resolve()
            shutil.copy2(src_image, dest_path)
            correction_path_str = str(dest_path)

        reviewer_status = "approved" if (auto_approve or is_correct) else "pending"
        created_at = _utc_now_iso()

        conn.execute(
            """
            INSERT INTO feedback (
                prediction_id, is_correct, true_label, correction_image_path,
                reviewer_status, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(prediction_id) DO UPDATE SET
                is_correct = excluded.is_correct,
                true_label = excluded.true_label,
                correction_image_path = excluded.correction_image_path,
                reviewer_status = excluded.reviewer_status,
                notes = excluded.notes,
                created_at = excluded.created_at;
            """,
            (
                prediction_id,
                1 if is_correct else 0,
                resolved_label,
                correction_path_str,
                reviewer_status,
                notes,
                created_at,
            ),
        )

    logger.info(
        "Recorded feedback for %s: is_correct=%s | true_label=%s | status=%s | correction=%s",
        prediction_id,
        is_correct,
        resolved_label,
        reviewer_status,
        correction_path_str,
    )
    return {
        "prediction_id": prediction_id,
        "is_correct": is_correct,
        "true_label": resolved_label,
        "correction_image_path": correction_path_str,
        "reviewer_status": reviewer_status,
        "created_at": created_at,
    }


def update_reviewer_status(
    db_path: str | Path,
    prediction_id: str,
    status: str,
) -> None:
    """Approve or reject a submitted feedback entry prior to retraining."""
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid reviewer_status '{status}'. Choose from {VALID_REVIEW_STATUSES}.")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE feedback SET reviewer_status = ? WHERE prediction_id = ?;",
            (status, prediction_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"No feedback entry found for prediction_id={prediction_id}")
    logger.info("Updated feedback reviewer_status for %s -> %s.", prediction_id, status)


def fetch_feedback_summary(db_path: str | Path) -> dict[str, int]:
    """Return aggregate feedback counts by correctness and reviewer status."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END), 0) AS correct,
                COALESCE(SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END), 0) AS wrong,
                COALESCE(SUM(CASE WHEN is_correct = 0 AND reviewer_status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_corrections,
                COALESCE(SUM(CASE WHEN is_correct = 0 AND reviewer_status = 'approved' THEN 1 ELSE 0 END), 0) AS approved_corrections,
                COALESCE(SUM(CASE WHEN is_correct = 0 AND reviewer_status = 'rejected' THEN 1 ELSE 0 END), 0) AS rejected_corrections
            FROM feedback;
            """
        ).fetchone()
    return dict(row) if row is not None else {
        "total": 0,
        "correct": 0,
        "wrong": 0,
        "pending_corrections": 0,
        "approved_corrections": 0,
        "rejected_corrections": 0,
    }
