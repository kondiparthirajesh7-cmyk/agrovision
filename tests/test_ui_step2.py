"""Tests for Step 2 sample leaf generation, image optimization, and input UX."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from app.ui.samples import ensure_sample_leaves, load_sample_catalog, optimize_image_bytes


def test_optimize_image_bytes_downscales_and_compresses() -> None:
    """Images larger than max_dim are downscaled proportionally to JPEG bytes."""
    buf = io.BytesIO()
    Image.new("RGB", (1600, 1200), color=(40, 150, 50)).save(buf, format="PNG")
    optimized = optimize_image_bytes(buf.getvalue(), max_dim=800)

    with Image.open(io.BytesIO(optimized)) as out:
        assert max(out.size) <= 800
        assert out.format == "JPEG"


def test_ensure_sample_leaves_and_catalog_loading(tmp_path: Path) -> None:
    """Demo sample generator writes 5 JPEG leaves and manifest JSON."""
    samples_dir = ensure_sample_leaves(tmp_path / "samples")
    catalog = load_sample_catalog(str(samples_dir))

    assert len(catalog) == 5
    for item in catalog:
        assert len(item["bytes"]) > 0
        assert item["thumbnail"].size == (220, 220)


def test_diagnose_page_sample_click_and_camera_toggle() -> None:
    """Clicking a sample button and switching to camera capture run cleanly."""
    app_file = Path(__file__).resolve().parents[1] / "app" / "app.py"
    at = AppTest.from_file(str(app_file))
    at.run(timeout=20)
    assert not at.exception

    # Click the first sample leaf button
    sample_btn = next(b for b in at.button if b.key and b.key.startswith("sample_btn_"))
    sample_btn.click()
    at.run(timeout=20)
    assert not at.exception
    assert at.session_state["selected_sample"] is not None

    # Switch input mode segmented control to Camera capture
    at.segmented_control(key="diagnose_input_mode").set_value("Camera capture")
    at.run(timeout=20)
    assert not at.exception
