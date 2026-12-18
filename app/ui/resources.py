"""Shared cached resource loaders and display formatting helpers for AgroVision UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.knowledge import load_treatments


@st.cache_resource(show_spinner="Loading AgroVision model and agronomic knowledge base...")
def get_cached_resources(
    model_path_str: str,
    mapping_path_str: str,
    calibration_path_str: str,
    treatments_path_str: str,
) -> tuple[Any, dict[str, str], float, dict[str, dict[str, Any]]]:
    """Load and cache the Keras model, class mapping, calibration temperature, and treatments."""
    from src.inference.predictor import load_inference_bundle

    model, idx_to_class, temperature = load_inference_bundle(
        model_path_str,
        mapping_path_str,
        calibration_path_str,
    )
    treatments = load_treatments(treatments_path_str)
    return model, idx_to_class, temperature, treatments


def run_prediction(
    raw_bytes: bytes,
    *,
    filename: str | None,
    model: Any,
    idx_to_class: dict[str, str],
    temperature: float,
    threshold: float,
    include_gradcam: bool,
) -> dict[str, Any]:
    """Lazy-import wrapper delegating inference to `src.inference.predictor.predict`."""
    from src.inference.predictor import predict

    return predict(
        raw_bytes,
        filename=filename,
        model=model,
        idx_to_class=idx_to_class,
        temperature=temperature,
        confidence_threshold_override=threshold,
        include_gradcam=include_gradcam,
    )


def blend_gradcam_overlay(
    preprocessed_image: Any,
    heatmap: Any,
    *,
    alpha: float = 0.40,
) -> Any:
    """Re-blend an existing Grad-CAM heatmap without re-running model inference."""
    from src.evaluation.gradcam import overlay_gradcam

    return overlay_gradcam(preprocessed_image, heatmap, alpha=alpha)


def check_artifacts_exist(model_path: Path, mapping_path: Path) -> str | None:
    """Return a clear error message if required model or split files are missing."""
    if not model_path.is_file():
        return f"Model checkpoint not found: `{model_path}`"
    if not mapping_path.is_file():
        return f"Class mapping not found: `{mapping_path}`"
    return None


def format_class_label(raw_label: str) -> str:
    """Format PlantVillage class names into readable labels."""
    return raw_label.replace("___", " — ").replace("__", " — ").replace("_", " ")
