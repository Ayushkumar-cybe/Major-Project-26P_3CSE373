"""
app/components/remediation_panel.py
-----------------------------------
Reusable widget rendering treatment recommendations and agronomic measures.
"""

from __future__ import annotations

import streamlit as st
from typing import Dict, Any


def render_remediation_panel(remediation: Dict[str, Any]):
    """Render structured agronomic and chemical remediation instructions."""
    if not remediation:
        st.info("No remediation recommendations available.")
        return

    severity = remediation.get("severity", "Normal")
    priority = remediation.get("priority", "Low")
    alert_msg = remediation.get("alert_message", "")
    pathogen = remediation.get("pathogen", "N/A")

    box_class = "remediation-box-urgent" if severity in ("High", "Urgent") else "remediation-box"

    st.markdown(
        f"""
        <div class="{box_class}">
            <h4 style="margin: 0 0 8px 0;">Remediation & Action Plan</h4>
            <p><strong>Pathogen:</strong> {pathogen} | <strong>Priority:</strong> {priority} | <strong>Severity:</strong> {severity}</p>
            <p style="font-style: italic; color: #444;">{alert_msg}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    tab1, tab2, tab3 = st.tabs(["🧪 Chemical Control", "🌿 Organic / Bio-Control", "🚜 Agronomic Practices"])

    with tab1:
        chemicals = remediation.get("chemical_control", [])
        if chemicals:
            for item in chemicals:
                st.markdown(f"- {item}")
        else:
            st.write("No chemical intervention required.")

    with tab2:
        organics = remediation.get("organic_control", [])
        if organics:
            for item in organics:
                st.markdown(f"- {item}")
        else:
            st.write("Standard organic practices apply.")

    with tab3:
        cultural = remediation.get("cultural_practices", [])
        if cultural:
            for item in cultural:
                st.markdown(f"- {item}")
        freq = remediation.get("monitoring_frequency")
        if freq:
            st.caption(f"**Recommended Scouting Frequency:** {freq}")
