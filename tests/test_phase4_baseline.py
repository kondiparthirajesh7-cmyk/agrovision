"""Unit and smoke tests for Phase 4 baseline CNN architecture and training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.split import create_splits
from src.models.baseline_cnn import build_baseline_cnn, compile_classifier
from src.training.train import train_baseline


def _build_tiny_dataset(root: Path, per_class: int = 4) -> Path:
    """Create a tiny synthetic 2-class dataset for 1-epoch training smoke tests."""
    for class_name, color in [
        ("Tomato___healthy", (30, 175, 40)),
        ("Tomato___Early_blight", (165, 65, 25)),
    ]:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            c = (color[0] + idx * 3, color[1], color[2] + idx * 2)
            Image.new("RGB", (96, 96), color=c).save(class_dir / f"s_{idx}.png", format="PNG")
    return root


def test_build_baseline_cnn_output_and_gradcam_layer() -> None:
    """Baseline CNN emits valid probability vectors and exposes last_conv_relu."""
    model = build_baseline_cnn(input_shape=(224, 224, 3), num_classes=10)
    compile_classifier(model, learning_rate=1e-3)

    layer_names = {layer.name for layer in model.layers}
    assert "last_conv" in layer_names
    assert "last_conv_relu" in layer_names

    dummy = np.random.rand(2, 224, 224, 3).astype(np.float32)
    preds = model.predict(dummy, verbose=0)
    assert preds.shape == (2, 10)
    assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)


def test_build_baseline_cnn_validates_block_count() -> None:
    """Passing != 3 conv blocks raises ValueError."""
    with pytest.raises(ValueError):
        build_baseline_cnn(conv_filters=(32, 64))


def test_train_baseline_smoke_creates_checkpoint_and_curves(tmp_path: Path) -> None:
    """Running 1-epoch baseline training produces model, history CSV, PNG, and summary JSON."""
    raw_dir = _build_tiny_dataset(tmp_path / "raw", per_class=7)
    splits_dir = tmp_path / "splits"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_dir)
    summary = train_baseline(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        epochs_override=1,
        batch_size_override=2,
    )

    assert summary["model_name"] == "baseline_cnn"
    assert summary["epochs_completed"] == 1
    assert (models_dir / "baseline_cnn.keras").is_file()
    assert (reports_dir / "baseline_history.csv").is_file()
    assert (reports_dir / "baseline_learning_curves.png").is_file()

    saved_summary = json.loads((reports_dir / "baseline_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["num_classes"] == 2
