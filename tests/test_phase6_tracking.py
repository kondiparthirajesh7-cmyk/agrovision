"""Unit and integration tests for Phase 6 experiment tracking and model comparison."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.split import create_splits
from src.training.tracker import EXPERIMENT_COLUMNS, compare_models, log_experiment_run
from src.training.train import train_baseline, train_transfer


def _build_two_class_dataset(root: Path, per_class: int = 6) -> Path:
    """Create a small 2-class synthetic dataset for model comparison tests."""
    for class_name, color in [
        ("Tomato___healthy", (35, 180, 45)),
        ("Tomato___Bacterial_spot", (175, 55, 35)),
    ]:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            c = (color[0] + idx * 3, color[1], color[2] + idx * 2)
            Image.new("RGB", (96, 96), color=c).save(class_dir / f"c_{idx}.png", format="PNG")
    return root


def test_log_experiment_run_appends_cleanly(tmp_path: Path) -> None:
    """Multiple calls append rows without overwriting prior experiments."""
    csv_path = tmp_path / "experiments.csv"
    log_experiment_run({"model_name": "baseline_cnn", "best_val_accuracy": 0.72}, csv_path)
    log_experiment_run({"model_name": "mobilenetv2_transfer", "best_val_accuracy": 0.94}, csv_path)

    df = pd.read_csv(csv_path)
    assert list(df.columns) == EXPERIMENT_COLUMNS
    assert len(df) == 2
    assert df["model_name"].tolist() == ["baseline_cnn", "mobilenetv2_transfer"]
    assert df["run_id"].nunique() == 2


def test_compare_models_evaluates_both_and_writes_artifacts(tmp_path: Path) -> None:
    """End-to-end comparison evaluates saved checkpoints and generates CSV, MD, and PNG."""
    raw_dir = _build_two_class_dataset(tmp_path / "raw", per_class=7)
    splits_dir = tmp_path / "splits"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    exp_csv = reports_dir / "experiments.csv"

    create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_dir)
    train_baseline(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        epochs_override=1,
        batch_size_override=2,
    )
    train_transfer(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        head_epochs_override=1,
        finetune_epochs_override=1,
        batch_size_override=2,
        weights_override=None,
    )

    comp_df = compare_models(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        experiments_csv_override=exp_csv,
        batch_size_override=2,
    )

    assert len(comp_df) == 2
    assert set(comp_df["model_name"]) == {"baseline_cnn", "mobilenetv2_transfer"}
    assert (comp_df["test_accuracy"] >= 0.0).all() and (comp_df["test_accuracy"] <= 1.0).all()
    assert (comp_df["test_macro_f1"] >= 0.0).all() and (comp_df["test_macro_f1"] <= 1.0).all()

    assert (reports_dir / "model_comparison.csv").is_file()
    assert (reports_dir / "model_comparison.md").is_file()
    assert (reports_dir / "model_comparison.png").is_file()

    # 2 training logs + 2 comparison evaluation logs
    exp_df = pd.read_csv(exp_csv)
    assert len(exp_df) == 4
