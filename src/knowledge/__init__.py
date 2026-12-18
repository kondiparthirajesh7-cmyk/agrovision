"""Domain knowledge store for disease treatments and prevention."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_UNKNOWN_TREATMENT: dict[str, Any] = {
    "display_name": "Uncertain Diagnosis (Low Confidence)",
    "pathogen": "Unconfirmed",
    "severity": "Review Recommended",
    "about": (
        "Model confidence fell below the safety threshold. This often happens with blurry photos, "
        "harsh shadows, cluttered soil backgrounds, or non-tomato leaves."
    ),
    "symptoms": [
        "Model confidence is below the decision threshold. The image may be blurry, poorly lit, out of domain, or show overlapping symptoms."
    ],
    "organic_treatment": [
        "Retake a sharp, well-lit close-up photo of a single tomato leaf against a plain background."
    ],
    "chemical_treatment": [
        "Do not apply chemical treatments based on an uncertain prediction; confirm with an agronomist first."
    ],
    "treatment": [
        "Retake a sharp, well-lit close-up photo of a single tomato leaf against a plain background.",
        "Inspect the top-3 candidate predictions below and consult an agronomist before applying any treatment.",
    ],
    "prevention": [
        "Use the feedback module once confirmed so AgroVision learns from difficult field examples."
    ],
}


def _canonical_key(name: str) -> str:
    """Normalize class folder names across PlantVillage mirror punctuation variants."""
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def load_treatments(treatments_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load the treatments knowledge JSON file."""
    path = Path(treatments_path)
    if not path.is_file():
        raise FileNotFoundError(f"Treatments knowledge file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def lookup_treatment(
    class_name: str,
    treatments: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Resolve treatment advice for a predicted class, handling mirror naming variants."""
    if class_name in treatments:
        return treatments[class_name]

    target_norm = _canonical_key(class_name)
    for key, entry in treatments.items():
        if _canonical_key(key) == target_norm:
            return entry

    return DEFAULT_UNKNOWN_TREATMENT
