"""
app/components/confidence_bar.py
--------------------------------
Reusable Streamlit widget rendering confidence meter and probability breakdown.
"""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
from typing import Dict


def render_confidence_bar(predicted_class: str, confidence: float):
    """Render overall prediction confidence gauge/bar."""
    st.markdown("### Confidence")
    pct = int(confidence * 100)
    col1, col2 = st.columns([3, 1])
    with col1:
        st.progress(confidence)
    with col2:
        st.markdown(f"**{pct}%**")


def render_probabilities_chart(probabilities: Dict[str, float]):
    """Render an interactive horizontal bar chart for all class probabilities."""
    sorted_items = sorted(probabilities.items(), key=lambda x: x[1], reverse=False)
    classes = [item[0] for item in sorted_items]
    scores = [item[1] * 100 for item in sorted_items]

    colors = []
    for c in classes:
        if c == "Healthy":
            colors.append("#4CAF50")
        elif c == "Leaf Blast":
            colors.append("#F44336")
        elif c == "Brown Spot":
            colors.append("#795548")
        else:
            colors.append("#2196F3")

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=classes,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#333333", width=0.5)),
            text=[f"{s:.1f}%" for s in scores],
            textposition="auto",
        )
    )

    fig.update_layout(
        title="Class Probability Distribution",
        xaxis=dict(title="Probability (%)", range=[0, 105]),
        yaxis=dict(title=""),
        height=260,
        margin=dict(l=20, r=20, t=40, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)
