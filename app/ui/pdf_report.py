"""Downloadable PDF diagnosis report builder using fpdf2."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fpdf import FPDF
from PIL import Image


def _pdf_safe(text: str) -> str:
    """Coerce arbitrary text to Latin-1 safe characters for standard PDF core fonts."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def _rgb_array_to_png_stream(rgb_array: np.ndarray) -> io.BytesIO:
    """Encode a float [0, 1] or uint8 RGB array into an in-memory PNG stream."""
    arr = np.asarray(rgb_array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


def build_diagnosis_pdf(
    *,
    original_rgb: np.ndarray,
    gradcam_rgb: np.ndarray | None,
    diagnosis: str,
    confidence: float,
    severity_info: dict[str, Any],
    advice: dict[str, Any],
    scan_id: str = "N/A",
    timestamp_str: str | None = None,
) -> bytes:
    """Generate a clean 1-page PDF diagnosis report containing images, metrics, and treatment.

    Returns:
        PDF file bytes suitable for `st.download_button`.
    """
    report_date = timestamp_str or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Brand header bar
    pdf.set_fill_color(46, 125, 50)
    pdf.rect(0, 0, 210, 24, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 6)
    pdf.cell(0, 7, "AgroVision - Tomato Leaf Diagnosis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    pdf.cell(0, 5, _pdf_safe(f"Scan ID: {scan_id}   |   Date: {report_date}"))

    # Images side by side
    pdf.set_text_color(24, 36, 25)
    y_img = 30
    orig_stream = _rgb_array_to_png_stream(original_rgb)
    pdf.image(orig_stream, x=14, y=y_img, w=58)
    pdf.set_xy(14, y_img + 60)
    pdf.set_font("Helvetica", "I", 8)
    pdf.cell(58, 4, "Uploaded leaf (224x224 RGB)", align="C")

    if gradcam_rgb is not None:
        cam_stream = _rgb_array_to_png_stream(gradcam_rgb)
        pdf.image(cam_stream, x=80, y=y_img, w=58)
        pdf.set_xy(80, y_img + 60)
        pdf.cell(58, 4, "Grad-CAM attention overlay", align="C")

    # Summary box next to images
    pdf.set_xy(144, y_img)
    pdf.set_font("Helvetica", "B", 11)
    pdf.multi_cell(54, 5, _pdf_safe(f"Diagnosis:\n{diagnosis}"))
    pdf.ln(2)
    pdf.set_x(144)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(54, 5, _pdf_safe(f"Calibrated confidence:\n{confidence:.1%}"))
    pdf.ln(2)
    pdf.set_x(144)
    sev_line = (
        f"Estimated severity:\n{severity_info.get('level', 'N/A')} "
        f"({severity_info.get('affected_pct', 0.0):.1f}% est.)"
    )
    pdf.multi_cell(54, 5, _pdf_safe(sev_line))

    # Agronomic guidance sections
    pdf.set_xy(pdf.l_margin, y_img + 69)
    sections = [
        ("Pathogen & Severity", [f"{advice.get('pathogen', 'N/A')} | {advice.get('severity', 'N/A')}"]),
        ("Symptoms", list(advice.get("symptoms", []))),
        (
            "Treatment (Organic & Cultural)",
            list(advice.get("organic_treatment") or advice.get("treatment", [])),
        ),
        (
            "Treatment (Chemical / Targeted)",
            list(advice.get("chemical_treatment") or advice.get("treatment", [])),
        ),
        ("Prevention", list(advice.get("prevention", []))),
    ]

    for heading, items in sections:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(46, 125, 50)
        pdf.cell(0, 6, _pdf_safe(heading), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 30, 30)
        for item in items:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 4.8, _pdf_safe(f"- {item}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

    # Disclaimer footer
    pdf.ln(2)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(
        0,
        4.5,
        _pdf_safe(
            "Disclaimer: AI-assisted suggestion; confirm with an agricultural expert before applying chemicals. "
            f"Severity note: {severity_info.get('note', '')}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    return bytes(pdf.output())
