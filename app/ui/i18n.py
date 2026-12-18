"""Offline JSON multi-language helpers for English, Hindi, and Telugu UI & treatments."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.utils.config import get_project_root

TRANSLATIONS_PATH = get_project_root() / "src" / "knowledge" / "translations.json"
SUPPORTED_LANGUAGES = ("English", "Hindi", "Telugu")


def _canonical_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def load_translations(path: str | Path | None = None) -> dict[str, Any]:
    """Load offline UI and agronomic translations from `translations.json`."""
    target = Path(path) if path else TRANSLATIONS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Translations JSON not found: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def get_ui_text(language: str, translations: dict[str, Any] | None = None) -> dict[str, str]:
    """Return UI string dictionary for `language`, falling back cleanly to English."""
    bundle = translations or load_translations()
    ui_map: dict[str, dict[str, str]] = bundle.get("ui", {})
    return ui_map.get(language) or ui_map.get("English", {})


def get_localized_advice(
    class_name: str,
    language: str,
    base_advice: dict[str, Any],
    translations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Overlay localized disease text onto `base_advice` for Hindi or Telugu."""
    if language == "English":
        return base_advice

    bundle = translations or load_translations()
    diseases_map: dict[str, dict[str, Any]] = bundle.get("diseases", {})

    matched_entry = diseases_map.get(class_name)
    if matched_entry is None:
        target_norm = _canonical_key(class_name)
        for key, val in diseases_map.items():
            if _canonical_key(key) == target_norm:
                matched_entry = val
                break

    if not matched_entry or language not in matched_entry:
        return base_advice

    loc = matched_entry[language]
    return {
        **base_advice,
        "display_name": loc.get("display_name", base_advice.get("display_name", class_name)),
        "about": loc.get("about", base_advice.get("about", "")),
        "symptoms": loc.get("symptoms", base_advice.get("symptoms", [])),
        "organic_treatment": loc.get(
            "organic_treatment", base_advice.get("organic_treatment", [])
        ),
        "chemical_treatment": loc.get(
            "chemical_treatment", base_advice.get("chemical_treatment", [])
        ),
        "prevention": loc.get("prevention", base_advice.get("prevention", [])),
    }
