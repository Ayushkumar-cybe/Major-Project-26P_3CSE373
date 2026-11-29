"""
tests/test_services.py
-----------------------
Unit tests for remediation knowledge base and PredictionService.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.services.remediation import get_remediation_guide, REMEDIATION_KB
from src.services.prediction_service import PredictionService

MOCK_CONFIG = {
    "project": {"name": "test", "phase": "phase_a"},
    "classes": ["Leaf Blast", "Brown Spot", "Healthy"],
    "num_classes": 3,
    "model": {
        "backbone": "resnet18",
        "pretrained": False,
        "embed_dim": 64,
        "num_heads": 4,
        "num_transformer_layers": 2,
        "mlp_ratio": 2.0,
        "dropout": 0.0,
        "cls_token": True,
        "head_hidden_dim": 32,
        "head_dropout": 0.0,
        "frozen_layers": 0,
    },
    "data": {
        "image_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "app": {"model_version": "test_v1"},
}


class TestRemediation:
    def test_all_phase_a_classes_exist(self):
        for cls_name in ["Leaf Blast", "Brown Spot", "Healthy"]:
            assert cls_name in REMEDIATION_KB
            info = REMEDIATION_KB[cls_name]
            assert "symptoms" in info
            assert "chemical_control" in info
            assert "cultural_practices" in info

    def test_severity_levels(self):
        guide_high = get_remediation_guide("Leaf Blast", 0.95)
        assert guide_high["severity"] == "High"
        assert guide_high["priority"] == "Urgent"

        guide_med = get_remediation_guide("Leaf Blast", 0.70)
        assert guide_med["severity"] == "Medium"

        guide_low = get_remediation_guide("Brown Spot", 0.50)
        assert guide_low["severity"] == "Low"

        guide_healthy = get_remediation_guide("Healthy", 0.99)
        assert guide_healthy["severity"] == "Normal"


class TestPredictionService:
    def test_predict_with_fallback_model(self):
        service = PredictionService(config=MOCK_CONFIG, log_to_db=False)
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        res = service.predict(img)
        assert "predicted_class" in res
        assert res["predicted_class"] in MOCK_CONFIG["classes"]
        assert 0.0 <= res["confidence"] <= 1.0
        assert "remediation" in res
        assert res["inference_time_ms"] > 0
