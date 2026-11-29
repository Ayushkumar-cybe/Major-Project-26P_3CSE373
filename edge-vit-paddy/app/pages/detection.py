"""
app/pages/detection.py
----------------------
Main Disease Detection interface: Upload image, run inference, display diagnosis & action plan.
"""

from __future__ import annotations

import streamlit as st
from PIL import Image
from typing import Optional

from src.services.prediction_service import PredictionService
from app.components.disease_card import render_disease_card
from app.components.confidence_bar import render_confidence_bar, render_probabilities_chart
from app.components.remediation_panel import render_remediation_panel


@st.cache_resource
def get_service() -> PredictionService:
    return PredictionService(log_to_db=True)


def show():
    st.title("🌾 Paddy Crop Disease Detection")
    st.markdown("Upload a high-resolution photo of a paddy leaf to identify disease presence and get immediate management instructions.")

    service = get_service()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Input Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf image (JPG, PNG)...",
            type=["jpg", "jpeg", "png"],
            help="Take a clear close-up of leaf spots or lesions",
        )

        image_to_process: Optional[Image.Image] = None

        if uploaded_file is not None:
            image_to_process = Image.open(uploaded_file).convert("RGB")
            st.image(image_to_process, caption="Uploaded Paddy Leaf", use_container_width=True)
        else:
            st.info("Awaiting image upload. You can also test with sample images from your `data/val` directory.")

        predict_btn = st.button("🔍 Diagnose Leaf", type="primary", disabled=(image_to_process is None))

    with col2:
        st.subheader("2. Diagnosis & Analytics")

        if predict_btn and image_to_process is not None:
            with st.spinner("Analyzing with Hybrid Vision Transformer..."):
                result = service.predict(image_to_process, save_image=True)

            render_disease_card(result)
            render_confidence_bar(result["predicted_class"], result["confidence"])
            render_probabilities_chart(result["all_scores"])

            st.write("")
            render_remediation_panel(result["remediation"])
        else:
            st.markdown(
                """
                <div style="background-color: #f8f9fa; border: 1px dashed #ced4da; border-radius: 8px; padding: 40px; text-align: center; color: #6c757d;">
                    <h4>No active diagnosis</h4>
                    <p>Upload an image and click <b>Diagnose Leaf</b> to see real-time classification, probability distribution, and agricultural action plans.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
