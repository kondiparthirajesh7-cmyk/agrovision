"""Single-entrypoint inference module shared by Streamlit UI, CLI, and tests."""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from src.data.preprocess import preprocess_image_from_bytes
from src.evaluation.calibration import apply_temperature_scaling
from src.evaluation.gradcam import compute_gradcam_heatmap, overlay_gradcam
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logger

logger = setup_logger("agrovision.inference.predictor")

UNKNOWN_LABEL = "Unknown / Low Confidence"
MIN_IMAGE_DIM = 16


class ImageValidationError(ValueError):
    """Raised when an uploaded or supplied image fails validation checks."""


def validate_image_input(
    image_input: str | Path | bytes,
    *,
    filename: str | None = None,
    allowed_extensions: tuple[str, ...] | list[str] = (".jpg", ".jpeg", ".png"),
    max_image_mb: float = 10.0,
) -> bytes:
    """Validate path/bytes input for size, extension, decodability, and minimum resolution.

    Args:
        image_input: File path (`str | Path`) or raw image `bytes`.
        filename: Optional original filename when passing `bytes` (e.g. from Streamlit).
        allowed_extensions: Permitted file extensions.
        max_image_mb: Maximum allowed payload size in megabytes.

    Returns:
        Validated raw image bytes.

    Raises:
        FileNotFoundError: If `image_input` is a path that does not exist.
        ImageValidationError: If validation fails (extension, size, corrupt, too small).
    """
    normalized_exts = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in allowed_extensions
    }
    max_bytes = int(max_image_mb * 1024 * 1024)

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() not in normalized_exts:
            raise ImageValidationError(
                f"Unsupported file extension '{path.suffix}'. Allowed: {sorted(normalized_exts)}"
            )
        raw_bytes = path.read_bytes()
    elif isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
        if filename:
            suffix = Path(filename).suffix.lower()
            if suffix not in normalized_exts:
                raise ImageValidationError(
                    f"Unsupported file extension '{suffix}'. Allowed: {sorted(normalized_exts)}"
                )
    else:
        raise ImageValidationError(
            f"image_input must be a path or bytes, got {type(image_input).__name__}."
        )

    if not raw_bytes:
        raise ImageValidationError("Image payload is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        size_mb = len(raw_bytes) / (1024.0 * 1024.0)
        raise ImageValidationError(
            f"Image size {size_mb:.2f} MB exceeds maximum limit of {max_image_mb:.1f} MB."
        )

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ImageValidationError("Unable to decode image (corrupted or invalid image bytes).")

    height, width = decoded.shape[:2]
    if height < MIN_IMAGE_DIM or width < MIN_IMAGE_DIM:
        raise ImageValidationError(
            f"Image resolution {width}x{height} is too small (minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM})."
        )

    return raw_bytes


@lru_cache(maxsize=4)
def load_inference_bundle(
    model_path_str: str,
    class_mapping_path_str: str,
    calibration_path_str: str | None = None,
) -> tuple[tf.keras.Model, dict[str, str], float]:
    """Load and cache the Keras model, class mapping, and temperature scaling factor."""
    model_path = Path(model_path_str)
    mapping_path = Path(class_mapping_path_str)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Class mapping not found: {mapping_path}")

    model = tf.keras.models.load_model(model_path)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    idx_to_class: dict[str, str] = {str(k): str(v) for k, v in mapping["idx_to_class"].items()}

    temperature = 1.0
    if calibration_path_str:
        cal_path = Path(calibration_path_str)
        if cal_path.is_file():
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
            temperature = float(cal_data.get("temperature", 1.0))
            logger.info("Loaded temperature calibration T=%.4f from %s.", temperature, cal_path)
        else:
            logger.warning(
                "Calibration file not found at %s; defaulting to temperature T=1.0.",
                cal_path,
            )

    return model, idx_to_class, temperature


def predict(
    image_input: str | Path | bytes,
    *,
    filename: str | None = None,
    config_path: str | Path | None = None,
    model: tf.keras.Model | None = None,
    idx_to_class: dict[str, str] | None = None,
    temperature: float | None = None,
    model_path_override: str | Path | None = None,
    confidence_threshold_override: float | None = None,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    """Run validated preprocessing, calibrated prediction, thresholding, and Grad-CAM.

    This is the single inference entrypoint shared by the Streamlit app and tests.

    Args:
        image_input: Image file path or raw bytes.
        filename: Optional filename when passing raw bytes.
        config_path: Optional path to `config.yaml`.
        model: Optional pre-loaded Keras model (used by tests or custom callers).
        idx_to_class: Optional `{str(idx): class_name}` mapping.
        temperature: Optional temperature scalar override.
        model_path_override: Optional path to a `.keras` checkpoint.
        confidence_threshold_override: Optional override for uncertainty threshold.
        include_gradcam: Whether to compute Grad-CAM heatmap and RGB overlay.

    Returns:
        Structured prediction dictionary with calibrated confidence, top-k list,
        uncertainty flag, optional Grad-CAM arrays, and latency.
    """
    start_time = time.perf_counter()
    cfg = load_config(config_path)

    inf_cfg = cfg["inference"]
    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]

    raw_bytes = validate_image_input(
        image_input,
        filename=filename,
        allowed_extensions=inf_cfg["allowed_extensions"],
        max_image_mb=float(inf_cfg["max_image_mb"]),
    )

    if model is None or idx_to_class is None or temperature is None:
        models_dir = resolve_path(cfg["paths"]["models_dir"])
        splits_dir = resolve_path(cfg["paths"]["data_splits"])
        model_path = (
            Path(model_path_override)
            if model_path_override
            else models_dir / "mobilenetv2_transfer.keras"
        )
        cal_path = models_dir / "temperature_calibration.json"
        loaded_model, loaded_map, loaded_temp = load_inference_bundle(
            str(model_path.resolve()),
            str((splits_dir / "class_mapping.json").resolve()),
            str(cal_path.resolve()),
        )
        model = model if model is not None else loaded_model
        idx_to_class = idx_to_class if idx_to_class is not None else loaded_map
        temperature = temperature if temperature is not None else loaded_temp

    image_size = (int(data_cfg["image_size"][0]), int(data_cfg["image_size"][1]))
    preprocessed = preprocess_image_from_bytes(
        raw_bytes,
        image_size=image_size,
        normalize=True,
    )

    raw_probs = model.predict(preprocessed[np.newaxis, ...], verbose=0)[0]
    cal_probs = apply_temperature_scaling(raw_probs, float(temperature))

    top_k_count = min(int(inf_cfg["top_k"]), len(cal_probs))
    sorted_indices = np.argsort(cal_probs)[::-1]
    top_idx = int(sorted_indices[0])

    top_cal_conf = float(cal_probs[top_idx])
    top_raw_conf = float(raw_probs[top_idx])
    raw_top_class = idx_to_class[str(top_idx)]

    threshold = (
        float(confidence_threshold_override)
        if confidence_threshold_override is not None
        else float(inf_cfg["confidence_threshold"])
    )
    is_uncertain = top_cal_conf < threshold
    predicted_class = UNKNOWN_LABEL if is_uncertain else raw_top_class

    top_k = [
        {
            "class_name": idx_to_class[str(int(idx))],
            "class_idx": int(idx),
            "confidence": round(float(cal_probs[idx]), 4),
            "raw_confidence": round(float(raw_probs[idx]), 4),
        }
        for idx in sorted_indices[:top_k_count]
    ]

    heatmap: np.ndarray | None = None
    overlay: np.ndarray | None = None
    if include_gradcam:
        heatmap = compute_gradcam_heatmap(model, preprocessed, class_idx=top_idx)
        overlay = overlay_gradcam(
            preprocessed,
            heatmap,
            alpha=float(eval_cfg["gradcam_alpha"]),
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    return {
        "status": "unknown" if is_uncertain else "predicted",
        "is_uncertain": is_uncertain,
        "predicted_class": predicted_class,
        "raw_top_class": raw_top_class,
        "confidence": round(top_cal_conf, 4),
        "raw_confidence": round(top_raw_conf, 4),
        "temperature": float(temperature),
        "confidence_threshold": threshold,
        "top_k": top_k,
        "gradcam_heatmap": heatmap,
        "gradcam_overlay": overlay,
        "preprocessed_image": preprocessed,
        "latency_ms": latency_ms,
    }


def main() -> None:
    """CLI utility to run single-image prediction."""
    parser = argparse.ArgumentParser(description="Run AgroVision inference on a single image.")
    parser.add_argument("--image", required=True, help="Path to leaf image (.jpg/.jpeg/.png).")
    parser.add_argument("--model-path", default=None, help="Optional `.keras` model path.")
    parser.add_argument("--no-gradcam", action="store_true", help="Skip Grad-CAM generation.")
    args = parser.parse_args()

    result = predict(
        args.image,
        model_path_override=args.model_path,
        include_gradcam=not args.no_gradcam,
    )
    printable = {
        k: v
        for k, v in result.items()
        if k not in ("gradcam_heatmap", "gradcam_overlay", "preprocessed_image")
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
