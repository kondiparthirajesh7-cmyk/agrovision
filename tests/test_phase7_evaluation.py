"""Unit and integration tests for Phase 7 calibration, Grad-CAM, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.split import create_splits
from src.evaluation.calibration import apply_temperature_scaling, compute_ece, fit_temperature
from src.evaluation.gradcam import compute_gradcam_heatmap, overlay_gradcam
from src.evaluation.metrics import evaluate_model
from src.models.baseline_cnn import build_baseline_cnn
from src.models.transfer_model import build_mobilenetv2_classifier
from src.training.train import train_transfer


def _build_eval_dataset(root: Path, per_class: int = 6) -> Path:
    """Create a synthetic 2-class dataset for end-to-end Phase 7 evaluation tests."""
    for class_name, color in [
        ("Tomato___healthy", (25, 185, 35)),
        ("Tomato___Septoria_leaf_spot", (180, 75, 25)),
    ]:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            c = (color[0] + idx * 4, color[1], color[2] + idx * 3)
            Image.new("RGB", (96, 96), color=c).save(class_dir / f"e_{idx}.png", format="PNG")
    return root


def test_temperature_scaling_softens_overconfidence_and_reduces_nll() -> None:
    """Fitting temperature on overconfident predictions yields T > 1 and valid probabilities."""
    # Construct deliberately overconfident predictions with some errors
    probs = np.array(
        [
            [0.99, 0.01],
            [0.98, 0.02],
            [0.01, 0.99],
            [0.95, 0.05],  # confident wrong prediction
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int32)

    t = fit_temperature(probs, labels)
    assert t > 1.0

    scaled = apply_temperature_scaling(probs, t)
    assert scaled.shape == probs.shape
    assert np.allclose(scaled.sum(axis=1), 1.0)
    assert scaled[0, 0] < probs[0, 0]

    ece, bin_df = compute_ece(scaled, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bin_df) == 5


def test_gradcam_works_for_both_baseline_and_nested_mobilenetv2() -> None:
    """Grad-CAM produces [0, 1] heatmaps and uint8 RGB overlays for both architectures."""
    img = np.random.rand(224, 224, 3).astype(np.float32)

    baseline = build_baseline_cnn(input_shape=(224, 224, 3), num_classes=4)
    hm_base = compute_gradcam_heatmap(baseline, img)
    assert hm_base.shape == (224, 224)
    assert hm_base.dtype == np.float32
    assert float(hm_base.min()) >= 0.0 and float(hm_base.max()) <= 1.0

    transfer = build_mobilenetv2_classifier(input_shape=(224, 224, 3), num_classes=4, weights=None)
    hm_tr = compute_gradcam_heatmap(transfer, img)
    assert hm_tr.shape == (224, 224)
    assert hm_tr.dtype == np.float32
    assert float(hm_tr.min()) >= 0.0 and float(hm_tr.max()) <= 1.0

    overlay = overlay_gradcam(img, hm_tr, alpha=0.4)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


def test_evaluate_model_generates_all_phase7_artifacts(tmp_path: Path) -> None:
    """Full evaluation generates confusion matrix, report, error analysis, calibration, Grad-CAM."""
    raw_dir = _build_eval_dataset(tmp_path / "raw", per_class=7)
    splits_dir = tmp_path / "splits"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_dir)
    train_transfer(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        head_epochs_override=1,
        finetune_epochs_override=1,
        batch_size_override=2,
        weights_override=None,
    )

    summary = evaluate_model(
        splits_dir_override=splits_dir,
        models_dir_override=models_dir,
        reports_dir_override=reports_dir,
        batch_size_override=2,
    )

    assert 0.0 <= summary["test_accuracy"] <= 1.0
    assert 0.0 <= summary["macro_f1"] <= 1.0

    expected_reports = [
        "classification_report.csv",
        "classification_report.json",
        "confusion_matrix.png",
        "error_analysis.csv",
        "error_analysis_grid.png",
        "calibration_reliability.png",
        "gradcam_samples.png",
        "evaluation_summary.json",
    ]
    for name in expected_reports:
        assert (reports_dir / name).is_file(), f"Missing report: {name}"

    cal_file = models_dir / "temperature_calibration.json"
    assert cal_file.is_file()
    cal_data = json.loads(cal_file.read_text(encoding="utf-8"))
    assert cal_data["temperature"] > 0.0
