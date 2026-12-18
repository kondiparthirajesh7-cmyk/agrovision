"""Unit tests for Phase 8 single-entrypoint inference and input validation."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.inference.predictor import (
    UNKNOWN_LABEL,
    ImageValidationError,
    predict,
    validate_image_input,
)
from src.models.transfer_model import build_mobilenetv2_classifier


def _make_png_bytes(size: tuple[int, int] = (128, 128), mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    color = 128 if mode == "L" else (40, 170, 50)
    Image.new(mode, size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_input_rejects_invalid_cases(tmp_path: Path) -> None:
    """Validator catches missing files, bad extensions, empty bytes, corrupt data, and tiny dims."""
    with pytest.raises(FileNotFoundError):
        validate_image_input(tmp_path / "missing.jpg")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ImageValidationError, match="Unsupported file extension"):
        validate_image_input(bad_ext)

    with pytest.raises(ImageValidationError, match="empty"):
        validate_image_input(b"")

    with pytest.raises(ImageValidationError, match="Unable to decode"):
        validate_image_input(b"not-an-image", filename="leaf.jpg")

    tiny_bytes = _make_png_bytes(size=(8, 8))
    with pytest.raises(ImageValidationError, match="too small"):
        validate_image_input(tiny_bytes, filename="tiny.png")

    with pytest.raises(ImageValidationError, match="exceeds maximum limit"):
        validate_image_input(_make_png_bytes(), filename="big.png", max_image_mb=0.00001)


def test_predict_returns_calibrated_top3_and_gradcam(tmp_path: Path) -> None:
    """predict() works for both bytes and file paths, returning top-3 and Grad-CAM overlay."""
    model = build_mobilenetv2_classifier(input_shape=(224, 224, 3), num_classes=4, weights=None)
    idx_to_class = {
        "0": "Tomato___Bacterial_spot",
        "1": "Tomato___Early_blight",
        "2": "Tomato___Late_blight",
        "3": "Tomato___healthy",
    }

    img_bytes = _make_png_bytes(size=(160, 160), mode="RGB")
    img_path = tmp_path / "leaf.png"
    img_path.write_bytes(img_bytes)

    # Force predicted status with threshold=0.0
    res_path = predict(
        img_path,
        model=model,
        idx_to_class=idx_to_class,
        temperature=1.2,
        confidence_threshold_override=0.0,
        include_gradcam=True,
    )
    res_bytes = predict(
        img_bytes,
        filename="leaf.png",
        model=model,
        idx_to_class=idx_to_class,
        temperature=1.2,
        confidence_threshold_override=0.0,
        include_gradcam=False,
    )

    assert res_path["status"] == "predicted"
    assert res_path["is_uncertain"] is False
    assert res_path["predicted_class"] == res_path["raw_top_class"]
    assert len(res_path["top_k"]) == 3
    assert res_path["gradcam_overlay"].shape == (224, 224, 3)
    assert res_path["gradcam_overlay"].dtype == np.uint8
    assert res_bytes["predicted_class"] == res_path["predicted_class"]
    assert np.isclose(res_bytes["confidence"], res_path["confidence"])


def test_predict_flags_unknown_below_threshold_and_handles_grayscale() -> None:
    """Low-confidence predictions return UNKNOWN_LABEL while preserving raw_top_class."""
    model = build_mobilenetv2_classifier(input_shape=(224, 224, 3), num_classes=4, weights=None)
    idx_to_class = {
        "0": "Tomato___Bacterial_spot",
        "1": "Tomato___Early_blight",
        "2": "Tomato___Late_blight",
        "3": "Tomato___healthy",
    }

    gray_bytes = _make_png_bytes(size=(128, 128), mode="L")
    res = predict(
        gray_bytes,
        filename="gray_leaf.png",
        model=model,
        idx_to_class=idx_to_class,
        temperature=1.5,
        confidence_threshold_override=0.99,
        include_gradcam=False,
    )

    assert res["status"] == "unknown"
    assert res["is_uncertain"] is True
    assert res["predicted_class"] == UNKNOWN_LABEL
    assert res["raw_top_class"] in idx_to_class.values()
    assert len(res["top_k"]) == 3
