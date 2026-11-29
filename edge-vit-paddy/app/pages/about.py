"""
app/pages/about.py
------------------
System Architecture, Edge Deployment details, and Team information.
"""

from __future__ import annotations

import streamlit as st


def show():
    st.title("ℹ️ About the Edge ViT Paddy Project")
    st.markdown("### Edge Vision Transformer for Early Detection of Leaf Blast and Brown Spot Diseases in Paddy Crops")

    st.markdown(
        """
        #### 1. System Overview
        This project deploys a state-of-the-art **Hybrid ResNet-18 + Vision Transformer (ViT)** model optimized for edge devices (such as Raspberry Pi 4). 
        It provides high-precision detection of primary paddy diseases with real-time agronomic remediation recommendations.
        """
    )

    st.markdown(
        """
        #### 2. Architecture & Pipeline
        1. **ResNet-18 Backbone:** Extracts fine-grained localized spatial feature maps $(7 \\times 7 \\times 512)$ from $224 \\times 224$ inputs.
        2. **ViT Transformer Encoder:** Flattens spatial patches into 49 tokens, applies learnable CLS tokens & positional embeddings, and passes them through 4 Multi-Head Self-Attention (MHSA) layers.
        3. **MLP Classification Head:** Dynamically maps global CLS representation to target disease classes.
        4. **ONNX & INT8 Runtime:** Quantizes floating-point weights to INT8, achieving sub-15ms edge inference.
        """
    )

    st.markdown(
        """
        #### 3. Phase A vs. Phase B Phased Strategy
        - **Phase A (Current):** Focused exclusively on the two most destructive fungal diseases: **Leaf Blast** and **Brown Spot**, plus **Healthy** baseline.
        - **Phase B (Future):** Extends classification to Sheath Blight, Bacterial Blight, and Tungro virus once Phase A surpasses $\\ge 90\\%$ F1-score.
        """
    )

    st.write("---")
    st.markdown("#### 4. Project Details")
    st.markdown(
        """
        - **Project Code:** `26P_3CSE373`
        - **Institution:** IILM University
        - **Mentor:** Rahul Maurya
        - **Team Members:**
          - Neelakshi Bougal (2410030856)
          - Ayush Kumar (2410030861)
          - Ansh Patel (2410030865)
          - Ansh Kumar (2410030877)
        """
    )
