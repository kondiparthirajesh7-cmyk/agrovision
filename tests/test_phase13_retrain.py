"""Unit and integration tests for Phase 13 hindsight retraining and promotion gate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.split import create_splits
from src.memory.db import (
    get_active_model_version,
    init_db,
    log_prediction,
    register_model_version,
    save_uploaded_image,
)
from src.memory.feedback import submit_feedback
from src.memory.retrain import (
    build_replay_training_set,
    retrain_from_feedback,
    should_promote_candidate,
)
from src.training.train import train_baseline


def _build_retrain_dataset(root: Path, per_class: int = 6) -> Path:
    for class_name, color in [
        ("Tomato___healthy", (30, 180, 40)),
        ("Tomato___Early_blight", (175, 55, 25)),
    ]:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            c = (color[0] + idx * 3, color[1], color[2] + idx * 2)
            Image.new("RGB", (96, 96), color=c).save(class_dir / f"r_{idx}.png", format="PNG")
    return root


def test_should_promote_candidate_enforces_non_regression() -> None:
    """Promotion gate accepts improvements, breaks ties via loss, and rejects regressions."""
    active = {"macro_f1": 0.90, "accuracy": 0.91, "loss": 0.30}

    assert should_promote_candidate(active, {"macro_f1": 0.92, "accuracy": 0.90, "loss": 0.35})
    assert not should_promote_candidate(active, {"macro_f1": 0.89, "accuracy": 0.95, "loss": 0.20})
    assert should_promote_candidate(active, {"macro_f1": 0.90, "accuracy": 0.91, "loss": 0.25})
    assert not should_promote_candidate(active, {"macro_f1": 0.90, "accuracy": 0.91, "loss": 0.31})


def test_build_replay_training_set_mixes_corrections_and_train_only(tmp_path: Path) -> None:
    """Replay mix includes corrections and samples exclusively from train_df."""
    train_df = pd.DataFrame(
        [
            {"filepath": f"tr_{i}.png", "class_name": "Tomato___healthy", "label_idx": 0}
            for i in range(6)
        ]
        + [
            {"filepath": f"tr_b_{i}.png", "class_name": "Tomato___Early_blight", "label_idx": 1}
            for i in range(6)
        ]
    )
    corr_df = pd.DataFrame(
        [
            {"filepath": "corr_1.png", "class_name": "Tomato___Early_blight", "label_idx": 1},
            {"filepath": "corr_2.png", "class_name": "Tomato___healthy", "label_idx": 0},
        ]
    )

    mixed = build_replay_training_set(corr_df, train_df, replay_ratio=2.0, seed=42)
    assert (mixed["source"] == "correction").sum() == 2
    assert (mixed["source"] == "replay").sum() >= 4
    replay_paths = set(mixed.loc[mixed["source"] == "replay", "filepath"])
    assert replay_paths.issubset(set(train_df["filepath"]))


def test_retrain_from_feedback_respects_threshold_and_versions_model(tmp_path: Path) -> None:
    """Retrain skips below threshold, then executes with --force and updates version registry."""
    raw_dir = _build_retrain_dataset(tmp_path / "raw", per_class=7)
    splits_dir = tmp_path / "splits"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    db_path = tmp_path / "agrovision.db"
    uploads_dir = tmp_path / "uploads"
    corrections_dir = tmp_path / "corrections"

    create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_dir)
    train_baseline(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        epochs_override=1,
        batch_size_override=2,
    )

    init_db(db_path)
    register_model_version(
        db_path,
        version_id="v1.0-baseline",
        model_name="baseline_cnn",
        checkpoint_path=models_dir / "baseline_cnn.keras",
        set_active=True,
    )

    # Create 1 approved correction + 1 pending correction (pending must be ignored!)
    for pid, approved in [("p_app", True), ("p_pend", False)]:
        img_bytes = (raw_dir / "Tomato___Early_blight" / "r_0.png").read_bytes()
        img_path, sha = save_uploaded_image(img_bytes, uploads_dir, filename="r.png", prediction_id=pid)
        log_prediction(
            db_path,
            {
                "predicted_class": "Tomato___healthy",
                "raw_top_class": "Tomato___healthy",
                "confidence": 0.70,
                "raw_confidence": 0.75,
                "is_uncertain": False,
                "top_k": [],
                "latency_ms": 10.0,
            },
            image_path=img_path,
            image_sha256=sha,
            model_version_id="v1.0-baseline",
            prediction_id=pid,
        )
        submit_feedback(
            db_path,
            pid,
            is_correct=False,
            true_label="Tomato___Early_blight",
            corrections_dir=corrections_dir,
            auto_approve=approved,
        )

    # Default config min_approved_corrections=5 -> skips with 1 approved correction
    skipped = retrain_from_feedback(
        force=False,
        db_path_override=db_path,
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
    )
    assert skipped["status"] == "skipped_insufficient_corrections"
    assert skipped["approved_corrections"] == 1

    # With force=True, runs 1-epoch replay fine-tuning and registers candidate version
    result = retrain_from_feedback(
        force=True,
        db_path_override=db_path,
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        epochs_override=1,
        batch_size_override=2,
    )
    assert result["approved_corrections"] == 1
    assert Path(result["candidate_checkpoint"]).is_file()
    assert (reports_dir / "retrain_latest.json").is_file()

    active = get_active_model_version(db_path)
    assert active is not None
    expected_active = result["version_id"] if result["promoted"] else "v1.0-baseline"
    assert active["version_id"] == expected_active
