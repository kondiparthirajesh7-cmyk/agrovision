"""About page — architecture summary, limitations, and agronomic safety."""

from __future__ import annotations

import streamlit as st

from app.ui.components import footer, hero_header, safety_disclaimer_banner, tip_card

hero_header(
    "About AgroVision",
    "Built for transparent, calibrated tomato leaf disease diagnostics with continuous human-reviewed learning.",
    eyebrow="System Architecture & Safety",
)

col1, col2 = st.columns(2)
with col1:
    tip_card(
        "How the AI pipeline works",
        [
            "Standardized OpenCV RGB preprocessing (`224x224`) shared identically between training and serving.",
            "Two-stage fine-tuned MobileNetV2 with training-split balanced class weights.",
            "Validation-fit Temperature Scaling for calibrated confidence and `0.60` uncertainty abstention.",
            "Grad-CAM spatial overlays to verify attention falls on leaf lesions rather than background.",
        ],
        icon=":material/architecture:",
    )
with col2:
    tip_card(
        "Known limitations & safeguards",
        [
            "PlantVillage training images have uniform lab backgrounds; field accuracy may drop under harsh shadows.",
            "Low-confidence predictions abstain as Uncertain instead of guessing.",
            "User corrections enter a `pending` review queue before experience-replay retraining (`retrain.py`).",
            "New candidate models are promoted only if they pass a non-regression holdout `test.csv` check.",
        ],
        icon=":material/verified_user:",
    )

safety_disclaimer_banner()
footer()
