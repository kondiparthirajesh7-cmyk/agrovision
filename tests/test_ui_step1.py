"""Tests for UI Step 1 design system, reusable components, and multipage navigation."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.ui.components import confidence_gauge
from app.ui.theme import BRAND, PALETTE_DARK, PALETTE_LIGHT, STATUS_META, get_active_palette


def test_theme_tokens_and_palettes_are_complete() -> None:
    """Light/dark palettes and status metadata define required design tokens."""
    required_keys = {
        "primary",
        "background",
        "surface",
        "secondary_surface",
        "text",
        "border",
        "healthy",
        "warning",
        "diseased",
    }
    assert required_keys.issubset(PALETTE_LIGHT.keys())
    assert required_keys.issubset(PALETTE_DARK.keys())
    assert PALETTE_LIGHT["primary"] == "#2E7D32"
    assert {"healthy", "warning", "diseased", "info"}.issubset(STATUS_META.keys())
    assert "disclaimer" in BRAND
    assert get_active_palette()["mode"] in {"light", "dark"}


def test_confidence_gauge_returns_plotly_indicator() -> None:
    """confidence_gauge builds a valid Plotly figure with 0-100 indicator value."""
    fig = confidence_gauge(0.845, threshold=0.60, render=False)
    assert len(fig.data) == 1
    assert fig.data[0].value == 84.5


def test_multipage_navigation_boots_across_all_four_pages() -> None:
    """Main st.navigation entrypoint boots cleanly and routes across Diagnose/History/Insights/About."""
    app_file = Path(__file__).resolve().parents[1] / "app" / "app.py"
    at = AppTest.from_file(str(app_file))
    at.run(timeout=20)
    assert not at.exception
    assert len(at.title) >= 1

    # Switch to About and Insights pages via multipage AppTest switch_page
    for page_rel in ("app_pages/insights.py", "app_pages/about.py", "app_pages/history.py"):
        at.switch_page(page_rel)
        at.run(timeout=20)
        assert not at.exception
