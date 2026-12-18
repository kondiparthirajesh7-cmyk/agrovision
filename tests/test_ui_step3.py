"""Tests for Step 3 result screen components, organic/chemical treatments, and Grad-CAM blend."""

from __future__ import annotations

import numpy as np

from app.ui.components import top_k_bar_chart
from app.ui.resources import blend_gradcam_overlay, format_class_label
from src.knowledge import load_treatments
from src.utils.config import load_config, resolve_path


def test_top_k_bar_chart_builds_horizontal_bars() -> None:
    """top_k_bar_chart creates a horizontal Plotly bar chart with formatted labels."""
    top_k = [
        {"class_name": "Tomato___Early_blight", "confidence": 0.82},
        {"class_name": "Tomato___Target_Spot", "confidence": 0.12},
        {"class_name": "Tomato___healthy", "confidence": 0.06},
    ]
    fig = top_k_bar_chart(top_k, format_fn=format_class_label, render=False)
    assert len(fig.data) == 1
    assert fig.data[0].orientation == "h"
    assert list(fig.data[0].x) == [82.0, 12.0, 6.0]
    assert fig.data[0].y[0] == "Tomato — Early blight"


def test_treatments_json_includes_about_organic_and_chemical_sections() -> None:
    """Every tomato disease entry provides about, organic_treatment, and chemical_treatment."""
    cfg = load_config()
    treatments = load_treatments(resolve_path(cfg["paths"]["treatments_path"]))

    for class_name, entry in treatments.items():
        assert entry.get("about"), f"Missing 'about' for {class_name}"
        assert len(entry.get("organic_treatment", [])) >= 1, f"Missing organic for {class_name}"
        assert len(entry.get("chemical_treatment", [])) >= 1, f"Missing chemical for {class_name}"
        assert len(entry.get("treatment", [])) >= 1, f"Backward-compat treatment missing for {class_name}"


def test_blend_gradcam_overlay_respects_alpha_without_inference() -> None:
    """Grad-CAM blend produces valid uint8 RGB image across alpha values."""
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    heatmap = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)

    out_zero = blend_gradcam_overlay(img, heatmap, alpha=0.0)
    out_half = blend_gradcam_overlay(img, heatmap, alpha=0.5)

    assert out_zero.shape == (64, 64, 3)
    assert out_zero.dtype == np.uint8
    assert not np.array_equal(out_zero, out_half)
