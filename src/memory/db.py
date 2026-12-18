"""SQLite persistence and saved image store for AgroVision hindsight memory."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger("agrovision.memory.db")

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign-key enforcement and safe row access."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path) -> Path:
    """Create SQLite tables (`model_version`, `predictions`, `feedback`) if missing."""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_version (
                version_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                checkpoint_path TEXT NOT NULL,
                temperature REAL NOT NULL DEFAULT 1.0,
                val_accuracy REAL,
                test_accuracy REAL,
                macro_f1 REAL,
                is_active INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1)),
                promoted_at TEXT NOT NULL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                model_version_id TEXT REFERENCES model_version(version_id),
                image_path TEXT NOT NULL,
                image_sha256 TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                raw_top_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                raw_confidence REAL NOT NULL,
                is_uncertain INTEGER NOT NULL CHECK (is_uncertain IN (0, 1)),
                top_k_json TEXT NOT NULL,
                latency_ms REAL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id TEXT NOT NULL UNIQUE REFERENCES predictions(prediction_id) ON DELETE CASCADE,
                is_correct INTEGER NOT NULL CHECK (is_correct IN (0, 1)),
                true_label TEXT NOT NULL,
                correction_image_path TEXT,
                reviewer_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (reviewer_status IN ('pending', 'approved', 'rejected')),
                notes TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_predictions_class ON predictions(predicted_class);
            CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback(reviewer_status);
            """
        )
    logger.info("Initialized SQLite hindsight database at %s.", path)
    return path


def register_model_version(
    db_path: str | Path,
    version_id: str,
    model_name: str,
    checkpoint_path: str | Path,
    *,
    temperature: float = 1.0,
    val_accuracy: float | None = None,
    test_accuracy: float | None = None,
    macro_f1: float | None = None,
    set_active: bool = True,
    notes: str | None = None,
) -> str:
    """Insert or update a model version record, optionally promoting it as active."""
    with get_connection(db_path) as conn:
        if set_active:
            conn.execute("UPDATE model_version SET is_active = 0 WHERE is_active = 1;")

        conn.execute(
            """
            INSERT INTO model_version (
                version_id, model_name, checkpoint_path, temperature,
                val_accuracy, test_accuracy, macro_f1, is_active, promoted_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version_id) DO UPDATE SET
                model_name = excluded.model_name,
                checkpoint_path = excluded.checkpoint_path,
                temperature = excluded.temperature,
                val_accuracy = excluded.val_accuracy,
                test_accuracy = excluded.test_accuracy,
                macro_f1 = excluded.macro_f1,
                is_active = excluded.is_active,
                promoted_at = excluded.promoted_at,
                notes = excluded.notes;
            """,
            (
                version_id,
                model_name,
                str(checkpoint_path),
                float(temperature),
                val_accuracy,
                test_accuracy,
                macro_f1,
                1 if set_active else 0,
                _utc_now_iso(),
                notes,
            ),
        )
    logger.info("Registered model version '%s' (active=%s).", version_id, set_active)
    return version_id


def get_active_model_version(db_path: str | Path) -> dict[str, Any] | None:
    """Return the currently active model_version row as a dict, or None."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM model_version WHERE is_active = 1 ORDER BY promoted_at DESC LIMIT 1;"
        ).fetchone()
    return dict(row) if row is not None else None


def save_uploaded_image(
    raw_bytes: bytes,
    uploads_dir: str | Path,
    *,
    filename: str | None = None,
    prediction_id: str | None = None,
) -> tuple[Path, str]:
    """Persist validated upload bytes under `uploads_dir` using a sanitized filename.

    Returns:
        Tuple of `(saved_path, sha256_hex)`.
    """
    if not raw_bytes:
        raise ValueError("Cannot store empty image bytes.")

    target_dir = Path(uploads_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    suffix = Path(filename).suffix.lower() if filename else ".png"
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        suffix = ".png"

    pid = prediction_id or uuid.uuid4().hex[:12]
    safe_name = f"{pid}_{sha256_hex[:12]}{suffix}"
    out_path = (target_dir / safe_name).resolve()
    out_path.write_bytes(raw_bytes)
    return out_path, sha256_hex


def log_prediction(
    db_path: str | Path,
    prediction_result: dict[str, Any],
    *,
    image_path: str | Path,
    image_sha256: str,
    model_version_id: str | None = None,
    prediction_id: str | None = None,
) -> str:
    """Log a single `predict()` result to the SQLite `predictions` table."""
    pid = prediction_id or uuid.uuid4().hex[:12]
    top_k_json = json.dumps(prediction_result.get("top_k", []))

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, created_at, model_version_id, image_path, image_sha256,
                predicted_class, raw_top_class, confidence, raw_confidence,
                is_uncertain, top_k_json, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                pid,
                _utc_now_iso(),
                model_version_id,
                str(image_path),
                image_sha256,
                str(prediction_result["predicted_class"]),
                str(prediction_result["raw_top_class"]),
                float(prediction_result["confidence"]),
                float(prediction_result["raw_confidence"]),
                1 if prediction_result.get("is_uncertain") else 0,
                top_k_json,
                float(prediction_result.get("latency_ms", 0.0)),
            ),
        )
    logger.info(
        "Logged prediction %s -> %s (conf=%.4f).",
        pid,
        prediction_result["predicted_class"],
        float(prediction_result["confidence"]),
    )
    return pid


def fetch_prediction_history(
    db_path: str | Path,
    *,
    limit: int = 200,
) -> pd.DataFrame:
    """Return joined predictions + feedback + model version records ordered newest first."""
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                p.prediction_id,
                p.created_at,
                p.model_version_id,
                p.image_path,
                p.predicted_class,
                p.raw_top_class,
                p.confidence,
                p.raw_confidence,
                p.is_uncertain,
                p.latency_ms,
                f.feedback_id,
                f.is_correct,
                f.true_label,
                f.correction_image_path,
                f.reviewer_status,
                f.created_at AS feedback_created_at
            FROM predictions p
            LEFT JOIN feedback f ON p.prediction_id = f.prediction_id
            ORDER BY p.created_at DESC
            LIMIT ?;
            """,
            conn,
            params=(int(limit),),
        )
    return df
