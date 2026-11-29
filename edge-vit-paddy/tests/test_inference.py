"""
tests/test_inference.py
-----------------------
Unit tests for ONNX and PyTorch inference pipeline and export verification.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.models.hybrid_model import HybridViTModel
from src.optimization.export_onnx import export_to_onnx, verify_onnx_model
from src.inference.onnx_infer import ONNXInferenceEngine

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
    "onnx": {
        "opset_version": 17,
        "dynamic_axes": True,
    },
}


def _dummy_image() -> Image.Image:
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


class TestInferencePipeline:
    def test_export_and_onnx_infer(self, tmp_path):
        # 1. Build small model
        model = HybridViTModel(MOCK_CONFIG)
        model.eval()

        onnx_file = tmp_path / "test_model.onnx"

        # 2. Export to ONNX
        export_to_onnx(
            model=model,
            output_path=onnx_file,
            image_size=224,
            opset_version=17,
            dynamic_batch=True,
        )
        assert onnx_file.exists()

        # 3. Verify
        is_valid = verify_onnx_model(onnx_file, model=model, image_size=224, atol=1e-3)
        assert is_valid

        # 4. Run ONNXInferenceEngine
        engine = ONNXInferenceEngine(
            model_path=str(onnx_file),
            config=MOCK_CONFIG,
            providers=["CPUExecutionProvider"],
        )

        img = _dummy_image()
        result = engine.predict(img)

        assert "predicted_class" in result
        assert result["predicted_class"] in MOCK_CONFIG["classes"]
        assert 0.0 <= result["confidence"] <= 1.0
        assert "probabilities" in result
        assert len(result["probabilities"]) == 3
        assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
        assert result["inference_time_ms"] > 0
