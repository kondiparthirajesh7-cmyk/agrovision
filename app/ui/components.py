"""Reusable Streamlit UI components adhering to the AgroVision design system."""

from __future__ import annotations

from html import escape
from typing import Sequence

import plotly.graph_objects as go
import streamlit as st

from app.ui.theme import BRAND, STATUS_META, get_active_palette

HERO_LEAF_SVG = """
<svg width="78" height="78" viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle cx="40" cy="40" r="37" fill="rgba(46,125,50,0.12)" stroke="#2E7D32" stroke-width="2"/>
  <path d="M22 54C22 33 37 21 57 21C57 41 45 56 24 56" fill="#2E7D32" fill-opacity="0.86"/>
  <path d="M22 56C31 46 41 37 54 24" stroke="#E8F5E9" stroke-width="2.5" stroke-linecap="round"/>
  <circle cx="55" cy="24" r="4" fill="#81C784" stroke="#1B5E20" stroke-width="1.5"/>
  <circle cx="34" cy="44" r="2.5" fill="#C8E6C9"/>
</svg>
"""


def hero_header(
    title: str,
    subtitle: str,
    *,
    eyebrow: str = "Agri-Tech AI Diagnostics",
    steps: Sequence[tuple[str, str, str]] | None = None,
    show_illustration: bool = True,
) -> None:
    """Render the page hero header, inline SVG illustration, and 3-step workflow strip."""
    st.title(title, icon=":material/eco:")
    art_html = f'<div class="agro-hero-art">{HERO_LEAF_SVG}</div>' if show_illustration else ""
    st.html(
        f"""
        <div class="agro-hero-banner">
          <div class="agro-hero-copy">
            <div class="agro-hero-eyebrow">{escape(eyebrow)}</div>
            <p class="agro-hero-sub">{escape(subtitle)}</p>
          </div>
          {art_html}
        </div>
        """
    )

    if steps:
        cols = st.columns(len(steps))
        for col, (icon, step_title, step_desc) in zip(cols, steps):
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{icon} {step_title}**")
                st.caption(step_desc)


def disease_badge(status: str, label: str | None = None) -> None:
    """Render a semantic status badge pairing color, icon, and explicit text."""
    meta = STATUS_META.get(status, STATUS_META["info"])
    display_label = label or meta["label"]
    st.badge(display_label, icon=meta["icon"], color=meta["color"])


def result_card(
    diagnosis: str,
    status: str,
    confidence: float,
    *,
    latency_ms: float | None = None,
    subtitle: str | None = None,
) -> None:
    """Render a structured diagnosis summary card with badge and metrics."""
    with st.container(border=True):
        disease_badge(status)
        st.subheader(diagnosis)
        if subtitle:
            st.caption(subtitle)

        cols = st.columns(2 if latency_ms is not None else 1)
        cols[0].metric("Calibrated confidence", f"{confidence:.1%}", border=True)
        if latency_ms is not None:
            cols[1].metric("Inference latency", f"{latency_ms:.1f} ms", border=True)


def confidence_gauge(
    confidence: float,
    *,
    threshold: float = 0.60,
    title: str = "Calibrated confidence",
    render: bool = True,
) -> go.Figure:
    """Build (and optionally render) a theme-aware Plotly confidence gauge."""
    palette = get_active_palette()
    pct = round(max(0.0, min(1.0, float(confidence))) * 100.0, 1)
    thresh_pct = round(max(0.0, min(1.0, float(threshold))) * 100.0, 1)

    bar_color = palette["healthy"] if pct >= thresh_pct else palette["warning"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 30, "color": palette["text"]}},
            title={"text": title, "font": {"size": 15, "color": palette["muted_text"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": palette["muted_text"]},
                "bar": {"color": bar_color},
                "bgcolor": palette["secondary_surface"],
                "borderwidth": 1,
                "bordercolor": palette["border"],
                "steps": [
                    {"range": [0, thresh_pct], "color": "rgba(178, 106, 0, 0.16)"},
                    {"range": [thresh_pct, 100], "color": "rgba(46, 125, 50, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": palette["diseased"], "width": 3},
                    "thickness": 0.75,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin={"l": 20, "r": 20, "t": 42, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": palette["text"]},
    )

    if render:
        status_word = "above" if pct >= thresh_pct else "below"
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Confidence gauge at {pct:.1f}%, {status_word} the {thresh_pct:.0f}% threshold.",
        )
    return fig


def top_k_bar_chart(
    top_k: Sequence[dict[str, object]],
    *,
    format_fn: object | None = None,
    render: bool = True,
) -> go.Figure:
    """Build (and optionally render) a horizontal Plotly bar chart of top-K predictions."""
    palette = get_active_palette()
    labels = []
    confs = []
    for item in top_k:
        raw_name = str(item["class_name"])
        name = format_fn(raw_name) if callable(format_fn) else raw_name
        labels.append(name)
        confs.append(round(float(item["confidence"]) * 100.0, 1))

    bar_colors = [
        palette["primary"] if idx == 0 else palette["secondary_surface"]
        for idx in range(len(labels))
    ]
    border_colors = [palette["primary"] for _ in labels]

    fig = go.Figure(
        go.Bar(
            x=confs,
            y=labels,
            orientation="h",
            text=[f"{c:.1f}%" for c in confs],
            textposition="outside",
            textfont={"color": palette["text"], "size": 12},
            marker={"color": bar_colors, "line": {"color": border_colors, "width": 1.2}},
        )
    )
    fig.update_layout(
        title={"text": "Top-3 candidate probabilities", "font": {"size": 14, "color": palette["muted_text"]}},
        xaxis={"range": [0, 115], "title": "Confidence (%)", "gridcolor": palette["border"]},
        yaxis={"autorange": "reversed", "title": None},
        height=max(185, 58 * len(labels)),
        margin={"l": 10, "r": 24, "t": 38, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": palette["text"]},
    )

    if render:
        top_summary = ", ".join(f"{lbl} ({pct:.1f}%)" for lbl, pct in zip(labels, confs))
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Top predictions horizontal bar chart: {top_summary}.",
        )
    return fig


def low_confidence_callout(confidence: float, threshold: float, closest_label: str) -> None:
    """Render an explicit low-confidence warning with actionable photography tips."""
    st.warning(
        f"**Not sure — try a clearer photo.** Calibrated confidence ({confidence:.1%}) is below "
        f"the {threshold:.0%} reliability threshold (closest candidate: **{closest_label}**).",
        title="Uncertain diagnosis",
        icon=":material/help:",
    )
    tip_card(
        "Photo tips for a clearer diagnosis",
        [
            "Capture a single tomato leaf filling ~70% of the frame in bright, even daylight.",
            "Avoid harsh shadows, motion blur, or cluttered soil/hand backgrounds.",
            "Hold the camera steady 15–25 cm away so spots and leaf veins stay sharp.",
        ],
        icon=":material/photo_camera:",
    )


def tip_card(
    title: str,
    items: Sequence[str],
    *,
    icon: str = ":material/eco:",
) -> None:
    """Render a soft bordered guidance card with bulleted tips."""
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{icon} {title}**")
        for item in items:
            st.markdown(f"- {item}")


def empty_state(
    title: str,
    message: str,
    *,
    icon: str = ":material/spa:",
    action_hint: str | None = None,
) -> None:
    """Render a friendly, consistent empty-state container."""
    with st.container(border=False):
        st.html(
            f"""
            <div class="agro-empty-box">
              <div class="agro-empty-title">{escape(title)}</div>
              <p class="agro-empty-msg">{escape(message)}</p>
            </div>
            """
        )
        if action_hint:
            st.caption(f"{icon} {action_hint}")


def safety_disclaimer_banner(text: str | None = None) -> None:
    """Render a prominent agronomic & chemical safety disclaimer callout."""
    st.info(
        text or BRAND["disclaimer"],
        icon=":material/medical_information:",
    )


def footer(disclaimer: str | None = None) -> None:
    """Render the consistent page footer with agronomic safety disclaimer."""
    text = disclaimer or BRAND["disclaimer"]
    st.html(
        f"""
        <div class="agro-footer">
          <strong>{escape(BRAND['name'])} v{escape(BRAND['version'])}</strong> — {escape(text)}
        </div>
        """
    )
