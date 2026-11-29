"""
src/services/prediction_service.py
----------------------------------
Prediction service layer:
  - Ingests image inputs (file path, bytes, PIL Image, numpy array)
  - Performs inference using ONNX Runtime (preferred) or PyTorch fallback
  - Retrieves disease remediation recommendations
  - Persists prediction events to PostgreSQL / SQLite database
"""

from __future__ import annotations

import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from src.services.remediation import get_remediation_guide
from db.database import get_db
from db.crud import create_prediction

logger = logging.getLogger(__name__)


class PredictionService:
    """
    Unified disease detection service.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        config_path: Optional[str | Path] = None,
        onnx_model_path: Optional[str | Path] = None,
        pytorch_ckpt_path: Optional[str | Path] = None,
        log_to_db: bool = True,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            cfg_path = config_path or (PROJECT_ROOT / "config" / "config_phase_b.yaml")
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f)

        self.classes = self.config.get("classes", ["Leaf Blast", "Brown Spot", "Healthy"])
        self.log_to_db = log_to_db
        self.model_version = self.config.get("app", {}).get("model_version", "phase_a_v1")
        self.phase = self.config.get("project", {}).get("phase", "phase_a")

        # Determine model path
        onnx_path = onnx_model_path or self.config.get("onnx", {}).get("model_path")
        if onnx_path and not Path(onnx_path).is_absolute():
            onnx_path = PROJECT_ROOT / onnx_path

        self.onnx_engine = None
        self.pytorch_model = None

        # 1. Try ONNX engine
        if onnx_path and Path(onnx_path).exists():
            try:
                from src.inference.onnx_infer import ONNXInferenceEngine
                self.onnx_engine = ONNXInferenceEngine(
                    model_path=str(onnx_path),
                    config=self.config,
                )
                logger.info("PredictionService: Initialized with ONNX engine from %s", onnx_path)
            except Exception as e:
                logger.warning("Could not initialize ONNX engine: %s", e)

        # 2. Try PyTorch fallback
        if self.onnx_engine is None:
            ckpt_path = pytorch_ckpt_path or self.config.get("checkpoint", {}).get("best_model_path")
            if ckpt_path and not Path(ckpt_path).is_absolute():
                ckpt_path = PROJECT_ROOT / ckpt_path

            try:
                import torch
                from src.models.model_factory import build_model, load_checkpoint

                device = torch.device("cpu")
                if ckpt_path and Path(ckpt_path).exists():
                    self.pytorch_model, _ = load_checkpoint(ckpt_path, self.config, device=device)
                    logger.info("PredictionService: Loaded PyTorch model from %s", ckpt_path)
                else:
                    self.pytorch_model = build_model(self.config, device=device)
                    self.pytorch_model.eval()
                    logger.info("PredictionService: Loaded PyTorch model with initialized weights (demo/fallback mode)")
            # except Exception as e:
            #     logger.warning("Could not initialize PyTorch fallback model: %s", e)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to initialize the Phase B inference model: {e}"
                ) from e

    def predict(
        self,
        image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
        session_id: Optional[str] = None,
        save_image: bool = False,
        upload_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """
        Run inference on an image and optionally persist result to DB.

        Parameters
        ----------
        image_input : path string, Path, bytes, PIL.Image, or ndarray
        session_id : UUID string to group user interactions
        save_image : whether to save uploaded image to disk
        upload_dir : destination directory for saved image
        """
        t0 = time.time()
        sid = session_id or str(uuid.uuid4())

        # Load image as PIL
        pil_image = self._load_image(image_input)

        # Save to disk if requested
        saved_path = None
        if save_image:
            target_dir = Path(upload_dir or (PROJECT_ROOT / "outputs" / "uploads"))
            target_dir.mkdir(parents=True, exist_ok=True)
            saved_path = target_dir / f"{sid}_{int(t0)}.jpg"
            pil_image.save(saved_path, format="JPEG")
            saved_path = str(saved_path)
        elif isinstance(image_input, (str, Path)):
            saved_path = str(image_input)

        # Perform inference
        if self.onnx_engine is not None:
            infer_res = self.onnx_engine.predict(pil_image)
            predicted_class = infer_res["predicted_class"]
            confidence = infer_res["confidence"]
            all_scores = infer_res["probabilities"]
            latency_ms = infer_res["inference_time_ms"]
        elif self.pytorch_model is not None:
            from src.data.preprocess import preprocess_single
            tensor = preprocess_single(pil_image, self.config, return_batch=True)
            cls_name, conf, scores = self.pytorch_model.predict_single(tensor)
            predicted_class = cls_name
            confidence = float(conf)
            all_scores = scores
            latency_ms = round((time.time() - t0) * 1000.0, 2)
        else:
            raise RuntimeError(
                "No trained inference model is available. "
                "Check the Phase B checkpoint and ONNX model."
        )
            # Synthetic fallback (mock inference for pure dev testing)
            # predicted_class = self.classes[0]
            # confidence = 0.90
            # all_scores = {c: 0.05 for c in self.classes}
            # all_scores[predicted_class] = confidence
            # latency_ms = round((time.time() - t0) * 1000.0, 2)

        is_diseased = (predicted_class != "Healthy")

        # Get remediation guide
        remediation = get_remediation_guide(predicted_class, confidence)

        # Persist to DB
        prediction_id = None
        if self.log_to_db:
            try:
                with get_db() as db:
                    pred_rec = create_prediction(
                        db=db,
                        predicted_class=predicted_class,
                        confidence=confidence,
                        all_scores=all_scores,
                        is_diseased=is_diseased,
                        session_id=sid,
                        image_path=saved_path,
                        model_version=self.model_version,
                        detection_phase=self.phase,
                        inference_time_ms=latency_ms,
                        remediation=remediation,
                    )
                    prediction_id = pred_rec.id
            except Exception as e:
                logger.warning("Database logging failed (continuing gracefully): %s", e)

        return {
            "prediction_id": prediction_id,
            "session_id": sid,
            "image_path": saved_path,
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "is_diseased": is_diseased,
            "all_scores": all_scores,
            "remediation": remediation,
            "inference_time_ms": latency_ms,
            "model_version": self.model_version,
            "detection_phase": self.phase,
        }

    def _load_image(self, img_input: Union[str, Path, bytes, Image.Image, np.ndarray]) -> Image.Image:
        if isinstance(img_input, (str, Path)):
            return Image.open(img_input).convert("RGB")
        elif isinstance(img_input, bytes):
            return Image.open(io.BytesIO(img_input)).convert("RGB")
        elif isinstance(img_input, Image.Image):
            return img_input.convert("RGB")
        elif isinstance(img_input, np.ndarray):
            return Image.fromarray(img_input).convert("RGB")
        raise TypeError(f"Unsupported image input type: {type(img_input)}")
