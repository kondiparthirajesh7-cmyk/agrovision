"""Centralized design system tokens and CSS injection for AgroVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

BRAND = {
    "name": "AgroVision",
    "tagline": "AI-assisted tomato leaf diagnosis with visual explainability and continuous hindsight learning.",
    "version": "1.0.0",
    "disclaimer": (
        "AI-assisted suggestion; confirm with an agricultural expert before applying chemicals."
    ),
}

TYPOGRAPHY = {
    "heading_font": "Plus Jakarta Sans",
    "body_font": "Inter",
    "mono_font": "JetBrains Mono",
}

PALETTE_LIGHT = {
    "mode": "light",
    "primary": "#2E7D32",
    "primary_dark": "#1B5E20",
    "primary_soft": "rgba(46, 125, 50, 0.10)",
    "background": "#F6F9F6",
    "surface": "#FFFFFF",
    "secondary_surface": "#EBF2EC",
    "text": "#182419",
    "muted_text": "#4B5D4D",
    "border": "#D2E0D3",
    "healthy": "#2E7D32",
    "warning": "#B26A00",
    "diseased": "#C62828",
    "info": "#1565C0",
}

PALETTE_DARK = {
    "mode": "dark",
    "primary": "#66BB6A",
    "primary_dark": "#2E7D32",
    "primary_soft": "rgba(102, 187, 106, 0.14)",
    "background": "#0E1510",
    "surface": "#162118",
    "secondary_surface": "#1B281D",
    "text": "#EAF2EB",
    "muted_text": "#A6B9A8",
    "border": "#2A3B2C",
    "healthy": "#66BB6A",
    "warning": "#FFB74D",
    "diseased": "#EF5350",
    "info": "#64B5F6",
}

STATUS_META: dict[str, dict[str, str]] = {
    "healthy": {
        "color": "green",
        "icon": ":material/check_circle:",
        "label": "Healthy",
    },
    "warning": {
        "color": "orange",
        "icon": ":material/warning:",
        "label": "Low confidence",
    },
    "diseased": {
        "color": "red",
        "icon": ":material/error:",
        "label": "Disease detected",
    },
    "info": {
        "color": "blue",
        "icon": ":material/info:",
        "label": "Information",
    },
}

STYLE_CSS_PATH = Path(__file__).resolve().parent / "style.css"


def get_active_palette() -> dict[str, str]:
    """Return light or dark palette tokens matching the active Streamlit theme."""
    try:
        theme_obj: Any = st.context.theme
        theme_type = getattr(theme_obj, "type", "light")
    except Exception:
        theme_type = "light"
    return PALETTE_DARK if theme_type == "dark" else PALETTE_LIGHT


def inject_custom_css(css_path: Path | None = None) -> None:
    """Load custom CSS stylesheet once per page execution via `st.html`."""
    path = css_path or STYLE_CSS_PATH
    if not path.is_file():
        return
    css_text = path.read_text(encoding="utf-8")
    st.html(f"<style>\n{css_text}\n</style>")
