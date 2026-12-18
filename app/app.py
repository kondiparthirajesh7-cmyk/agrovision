"""AgroVision Streamlit multipage entrypoint and shared navigation shell."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repository root is importable when invoked via `streamlit run app/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui.theme import BRAND, inject_custom_css
from src.utils.config import load_config

st.set_page_config(
    page_title="AgroVision | Tomato leaf disease detection",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

cfg = load_config()
default_thresh = float(cfg["inference"]["confidence_threshold"])

# Initialize shared session state keys once per session.
if "agro_threshold" not in st.session_state:
    st.session_state.agro_threshold = default_thresh
if "agro_show_gradcam" not in st.session_state:
    st.session_state.agro_show_gradcam = True
if "agro_language" not in st.session_state:
    st.session_state.agro_language = "English"

with st.sidebar:
    st.markdown(f"### :material/eco: {BRAND['name']}")
    st.caption("Tomato leaf diagnostics & hindsight memory")

    st.slider(
        "Uncertainty confidence threshold",
        min_value=0.30,
        max_value=0.95,
        step=0.05,
        key="agro_threshold",
        help="Predictions below this calibrated probability return an uncertain warning.",
    )
    st.toggle(
        "Show Grad-CAM heatmap",
        key="agro_show_gradcam",
        help="Highlight leaf regions driving the top prediction.",
    )
    st.selectbox(
        "Display language",
        options=["English", "Hindi", "Telugu"],
        key="agro_language",
        help="Translate diagnosis labels and treatment guidance (offline JSON).",
    )
    st.caption(f"v{BRAND['version']} · Input {cfg['data']['image_size'][0]}x{cfg['data']['image_size'][1]} RGB")

pages = [
    st.Page(
        "app_pages/diagnose.py",
        title="Diagnose",
        icon=":material/biotech:",
        default=True,
        help="Upload a tomato leaf photo for calibrated disease prediction, Grad-CAM, and feedback.",
    ),
    st.Page(
        "app_pages/history.py",
        title="History",
        icon=":material/history:",
        help="Browse past predictions, filter logs, and approve corrections for retraining.",
    ),
    st.Page(
        "app_pages/insights.py",
        title="Insights",
        icon=":material/insights:",
        help="Explore scan volume, disease distribution, and real-world feedback accuracy.",
    ),
    st.Page(
        "app_pages/about.py",
        title="About",
        icon=":material/info:",
        help="Architecture overview, model limitations, and agronomic safety guidance.",
    ),
]

current_page = st.navigation(pages, position="top")
current_page.run()
