"""
app/components/disease_card.py
------------------------------
Reusable Streamlit widget rendering disease status card.
"""

from __future__ import annotations

import streamlit as st
from typing import Dict, Any


def render_disease_card(result: Dict[str, Any]):
    """Renders prominent visual summary of diagnosis."""
    predicted_class = result.get("predicted_class", "Unknown")
    confidence = result.get("confidence", 0.0)
    is_diseased = result.get("is_diseased", False)
    latency_ms = result.get("inference_time_ms", 0.0)
    model_version = result.get("model_version", "phase_a_v1")

    if not is_diseased:
        badge_html = f'<span class="disease-badge-healthy">✅ Healthy Plant</span>'
        card_border = "#4CAF50"
    elif predicted_class == "Leaf Blast":
        badge_html = f'<span class="disease-badge-blast">🌾 Leaf Blast Detected</span>'
        card_border = "#F44336"
    elif predicted_class == "Brown Spot":
        badge_html = f'<span class="disease-badge-spot">🟤 Brown Spot Detected</span>'
        card_border = "#795548"
    else:
        badge_html = f'<span class="disease-badge-blast">⚠️ {predicted_class} Detected</span>'
        card_border = "#FF9800"

    st.markdown(
        f"""
        <div style="border: 2px solid {card_border}; border-radius: 12px; padding: 20px; background: #ffffff; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <h2>{predicted_class}</h2>
                <div>{badge_html}</div>
            </div>
            <p style="color: #666; margin: 4px 0 12px 0;">
                Model Confidence: <strong>{confidence*100:.2f}%</strong> | Latency: <strong>{latency_ms:.1f} ms</strong> | Engine: <code>{model_version}</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
