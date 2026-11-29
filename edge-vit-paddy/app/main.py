from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from db.init_db import init_database
from app.pages import detection, history, analytics

try:
    init_database()
except Exception:
    pass

st.set_page_config(
    page_title="Paddy Doctor | Disease Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
css_path = PROJECT_ROOT / "app" / "styles" / "custom.css"

if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True,
        )

# Native Streamlit navigation
page = st.navigation(
    [
        st.Page(
            detection.show,
            title="Disease Detection",
            icon="📷",
            url_path="disease-detection",
            default=True,
        ),
        st.Page(
            history.show,
            title="Prediction History",
            icon="📋",
            url_path="prediction-history",
        ),
        st.Page(
            analytics.show,
            title="Analytics & Benchmarks",
            icon="📊",
            url_path="analytics",
        ),
    ],
    position="sidebar",
)

# Sidebar branding and status
st.sidebar.write("---")
st.sidebar.image(
    "https://img.icons8.com/color/96/wheat.png",
    width=64,
)
st.sidebar.title("🌾 Paddy Doctor")
st.sidebar.caption("Edge Vision Transformer Diagnostic Suite")

st.sidebar.write("---")

st.sidebar.markdown(
    """
    **System Status**

    🟢 Engine: `PyTorch`

    🎯 Phase: `Phase B (10 Classes)`

    ⚡ Inference: `CPU`
    """
)

# Render selected page
page.run()
