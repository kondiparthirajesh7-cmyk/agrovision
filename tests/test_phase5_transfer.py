"""Unit and smoke tests for Phase 5 MobileNetV2 transfer learning and class weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.data.split import create_splits
from src.models.transfer_model import (
    build_mobilenetv2_classifier,
    compute_balanced_class_weights,
    get_backbone_layer,
    unfreeze_backbone_for_finetuning,
)
from src.training.train import train_transfer


def _build_imbalanced_tiny_dataset(root: Path) -> Path:
    """Create a tiny imbalanced 2-class dataset for transfer learning smoke tests."""
    specs = [
        ("Tomato___healthy", (30, 175, 40), 9),
        ("Tomato___Late_blight", (175, 50, 30), 7),
    ]
    for class_name, color, count in specs:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            c = (color[0] + idx * 3, color[1], color[2] + idx * 2)
            Image.new("RGB", (96, 96), color=c).save(class_dir / f"t_{idx}.png", format="PNG")
    return root


def test_compute_balanced_class_weights_inversely_proportional() -> None:
    """Minority class receives strictly higher weight than majority class."""
    labels = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
    weights = compute_balanced_class_weights(labels)

    assert set(weights.keys()) == {0, 1}
    assert weights[1] > weights[0]
    assert np.isclose(weights[0], 0.75, atol=1e-4)
    assert np.isclose(weights[1], 1.50, atol=1e-4)


def test_mobilenetv2_freeze_and_unfreeze_keeps_batchnorm_frozen() -> None:
    """Head stage freezes backbone; fine-tune unfreezes top layers except BatchNorm."""
    model = build_mobilenetv2_classifier(
        input_shape=(224, 224, 3),
        num_classes=10,
        weights=None,
    )
    backbone = get_backbone_layer(model)
    assert backbone.trainable is False

    unfrozen = unfreeze_backbone_for_finetuning(model, unfreeze_last_n_layers=20)
    assert unfrozen > 0

    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            assert layer.trainable is False


def test_train_transfer_smoke_runs_two_stages_and_saves_artifacts(tmp_path: Path) -> None:
    """1+1 epoch transfer smoke test creates checkpoint, CSVs, curve PNG, and summary JSON."""
    raw_dir = _build_imbalanced_tiny_dataset(tmp_path / "raw")
    splits_dir = tmp_path / "splits"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_dir)
    summary = train_transfer(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        head_epochs_override=1,
        finetune_epochs_override=1,
        batch_size_override=2,
        weights_override=None,
    )

    assert summary["model_name"] == "mobilenetv2_transfer"
    assert summary["head_epochs_completed"] == 1
    assert summary["finetune_epochs_completed"] == 1
    assert summary["used_class_weights"] is True
    assert (models_dir / "mobilenetv2_transfer.keras").is_file()
    assert (reports_dir / "transfer_head_history.csv").is_file()
    assert (reports_dir / "transfer_finetune_history.csv").is_file()
    assert (reports_dir / "transfer_learning_curves.png").is_file()

    saved_summary = json.loads((reports_dir / "transfer_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["num_classes"] == 2
