"""Documentation and final UI deliverable integrity checks for Step 8."""

from __future__ import annotations

from pathlib import Path

from app.ui.theme import BRAND

ROOT = Path(__file__).resolve().parents[1]


def test_ui_documentation_and_screenshot_guide_exist_with_accurate_paths() -> None:
    """Ensure docs/UI.md, docs/ASSETS.md, screenshot guide, and README match real files."""
    ui_doc = (ROOT / "docs" / "UI.md").read_text(encoding="utf-8")
    assets_doc = (ROOT / "docs" / "ASSETS.md").read_text(encoding="utf-8")
    shots_guide = (ROOT / "docs" / "screenshots" / "README.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    expected_paths = [
        "app/app.py",
        "app/app_pages/diagnose.py",
        "app/app_pages/history.py",
        "app/app_pages/insights.py",
        "app/app_pages/about.py",
        "app/ui/theme.py",
        "app/ui/components.py",
        "app/ui/resources.py",
        "app/ui/samples.py",
        "app/ui/severity.py",
        "app/ui/i18n.py",
        "app/ui/pdf_report.py",
        "app/ui/gallery.py",
        "app/ui/insights_charts.py",
        "app/ui/batch.py",
    ]
    for rel in expected_paths:
        assert (ROOT / rel).is_file(), f"Missing expected UI file: {rel}"
        assert rel in ui_doc, f"{rel} not documented in docs/UI.md"

    assert BRAND["disclaimer"] in ui_doc
    assert "Viva Defense Notes" in ui_doc
    assert "PlantVillage" in assets_doc
    assert "diagnose_light.png" in shots_guide
    assert "docs/UI.md" in readme
    assert "docs/screenshots/README.md" in readme
