"""
app/pages/history.py
--------------------
Prediction History table, filtering, and CSV export.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
from datetime import datetime

from db.database import get_db
from db.crud import get_predictions, delete_prediction


def show():
    st.title("📋 Diagnostic History")
    st.markdown("Review recorded diagnoses logged from field uploads and edge devices.")

    # Controls
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        selected_class = st.selectbox("Filter by Class", ["All", "Leaf Blast", "Brown Spot", "Healthy"])
    with col2:
        min_conf = st.slider("Minimum Confidence", 0.0, 1.0, 0.0, 0.05)
    with col3:
        limit = st.number_input("Limit", min_value=10, max_value=500, value=50, step=10)

    class_filter = None if selected_class == "All" else selected_class

    # Query DB
    records = []
    try:
        with get_db() as db:
            predictions = get_predictions(
                db,
                limit=limit,
                class_filter=class_filter,
                min_confidence=min_conf if min_conf > 0 else None,
            )
            records = [p.to_dict() for p in predictions]
    except Exception as e:
        st.warning(f"Could not load database records: {e}")

    if not records:
        st.info("No records match the selected criteria.")
        return

    # Convert to DataFrame
    df = pd.DataFrame(records)
    display_df = df[[
        "id", "created_at", "predicted_class", "confidence", "is_diseased", "inference_time_ms", "model_version"
    ]].copy()

    display_df["confidence"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"
    display_df["inference_time_ms"] = display_df["inference_time_ms"].round(1).astype(str) + " ms"

    st.dataframe(display_df, use_container_width=True)

    # Export to CSV
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download History as CSV",
        data=csv_bytes,
        file_name=f"paddy_disease_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )
