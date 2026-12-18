"""Unit tests for Step 6 severity estimation, multi-language translations, and PDF report."""

from __future__ import annotations

import numpy as np
import pytest

from app.ui.i18n import SUPPORTED_LANGUAGES, get_localized_advice, get_ui_text, load_translations
from app.ui.pdf_report import build_diagnosis_pdf
from app.ui.severity import estimate_leaf_severity
from src.knowledge import load_treatments, lookup_treatment
from src.utils.config import load_config, resolve_path


def test_estimate_leaf_severity_distinguishes_healthy_vs_lesioned() -> None:
    """Healthy green leaf scores Mild (<15%); heavily brown/yellow leaf scores Severe."""
    healthy_leaf = np.zeros((128, 128, 3), dtype=np.float32)
    # Bright botanical green inside HSV green range
    healthy_leaf[:, :, 0] = 0.18
    healthy_leaf[:, :, 1] = 0.65
    healthy_leaf[:, :, 2] = 0.20

    res_healthy = estimate_leaf_severity(healthy_leaf)
    assert res_healthy["level"] == "Mild"
    assert res_healthy["affected_pct"] < 15.0
    assert res_healthy["is_estimate"] is True

    lesioned_leaf = healthy_leaf.copy()
    # Add large brown necrotic lesion covering > 50% of image
    lesioned_leaf[10:115, 10:115, 0] = 0.48
    lesioned_leaf[10:115, 10:115, 1] = 0.28
    lesioned_leaf[10:115, 10:115, 2] = 0.12

    res_severe = estimate_leaf_severity(lesioned_leaf)
    assert res_severe["level"] == "Severe"
    assert res_severe["affected_pct"] >= 40.0

    with pytest.raises(ValueError):
        estimate_leaf_severity(np.zeros((32, 32), dtype=np.float32))


def test_translations_cover_english_hindi_telugu_and_mirror_variants() -> None:
    """Offline translations JSON covers UI labels and all tomato classes in EN/HI/TE."""
    bundle = load_translations()
    cfg = load_config()
    treatments = load_treatments(resolve_path(cfg["paths"]["treatments_path"]))
    base_early = lookup_treatment("Tomato___Early_blight", treatments)

    for lang in SUPPORTED_LANGUAGES:
        ui = get_ui_text(lang, bundle)
        assert "download_pdf" in ui
        assert "disclaimer" in ui

        localized = get_localized_advice("Tomato___Early_blight", lang, base_early, bundle)
        assert localized["display_name"]
        assert len(localized["symptoms"]) >= 1
        assert len(localized["organic_treatment"]) >= 1

    # Mirror naming normalization check in Hindi
    tylcv_hi = get_localized_advice(
        "Tomato__Tomato_Yellow_Leaf_Curl_Virus",
        "Hindi",
        lookup_treatment("Tomato___Tomato_Yellow_Leaf_Curl_Virus", treatments),
        bundle,
    )
    assert "TYLCV" in tylcv_hi["display_name"]


def test_build_diagnosis_pdf_emits_valid_pdf_bytes() -> None:
    """PDF builder creates a valid %PDF document with and without Grad-CAM image."""
    orig = np.full((128, 128, 3), 0.4, dtype=np.float32)
    cam = np.full((128, 128, 3), 120, dtype=np.uint8)
    cfg = load_config()
    treatments = load_treatments(resolve_path(cfg["paths"]["treatments_path"]))
    advice = lookup_treatment("Tomato___Early_blight", treatments)

    pdf_bytes = build_diagnosis_pdf(
        original_rgb=orig,
        gradcam_rgb=cam,
        diagnosis="Tomato — Early blight",
        confidence=0.912,
        severity_info={"level": "Moderate", "affected_pct": 24.5, "note": "Estimate only."},
        advice=advice,
        scan_id="scan_001",
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000

    # Also handles None gradcam_rgb cleanly
    pdf_no_cam = build_diagnosis_pdf(
        original_rgb=orig,
        gradcam_rgb=None,
        diagnosis="Healthy",
        confidence=0.98,
        severity_info={"level": "Mild", "affected_pct": 2.0, "note": "Estimate."},
        advice=lookup_treatment("Tomato___healthy", treatments),
    )
    assert pdf_no_cam.startswith(b"%PDF-")
