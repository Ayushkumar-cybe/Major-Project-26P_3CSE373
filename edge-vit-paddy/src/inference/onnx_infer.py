"""
src/inference/onnx_infer.py
---------------------------
ONNX Runtime inference engine for the HybridViTModel.

Provides the ``ONNXInferenceEngine`` class that loads an ONNX model, preprocesses
input images, runs inference, and returns probabilities, predicted class, and
inference time in milliseconds.

Supports both CPU and GPU (CUDA) execution providers.

Usage (Python):
    from src.inference.onnx_infer import ONNXInferenceEngine

    engine = ONNXInferenceEngine("models/hybrid_model.onnx", config=config)
    result = engine.predict("path/to/image.jpg")
    print(result)
    # {
    #     "predicted_class": "Leaf Blast",
    #     "confidence": 0.923,
    #     "probabilities": {"Leaf Blast": 0.923, "Brown Spot": 0.051, "Healthy": 0.026},
    #     "class_index": 0,
    #     "inference_time_ms": 12.34,
    # }

Usage (CLI):
    python -m src.inference.onnx_infer --model models/hybrid_model.onnx \
        --image path/to/image.jpg
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project root (edge-vit-paddy)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_config(config_path: str | Path) -> dict:
    """Load YAML configuration file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Inference Result
# ---------------------------------------------------------------------------

@dataclass
class InferenceResult:
    """Container for a single inference result."""
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    class_index: int
    inference_time_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "class_index": self.class_index,
            "inference_time_ms": self.inference_time_ms,
        }

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)


# ---------------------------------------------------------------------------
# ONNX Inference Engine
# ---------------------------------------------------------------------------

class ONNXInferenceEngine:
    """
    ONNX Runtime inference engine for paddy disease detection.

    Parameters
    ----------
    model_path : str | Path
        Path to the ONNX model file.
    config : dict
        Parsed config.yaml dict (for class names, preprocessing params).
    use_gpu : bool
        If True, attempt to use CUDA execution provider.
        Falls back to CPU if CUDA is unavailable.
    num_threads : int, optional
        Number of intra-op threads for CPU execution. None = ORT default.

    Attributes
    ----------
    session : onnxruntime.InferenceSession
        The loaded ONNX Runtime session.
    classes : list[str]
        Class label list from config.
    image_size : int
        Expected input image size.
    """

    def __init__(
        self,
        model_path: str | Path,
        config: dict,
        use_gpu: bool = False,
        num_threads: Optional[int] = None,
        providers: Optional[List[str]] = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.config = config
        self.classes: List[str] = config.get("classes", [])
        self.num_classes: int = len(self.classes)
        self.image_size: int = config.get("data", {}).get("image_size", 224)
        self.mean: List[float] = config.get("data", {}).get("mean", [0.485, 0.456, 0.406])
        self.std: List[float] = config.get("data", {}).get("std", [0.229, 0.224, 0.225])

        # ── Execution Providers ───────────────────────────────────────
        if providers is None:
            providers = []
            if use_gpu:
                available = ort.get_available_providers()
                if "CUDAExecutionProvider" in available:
                    providers.append("CUDAExecutionProvider")
                    logger.info("Using CUDA execution provider")
                else:
                    logger.warning(
                        "CUDAExecutionProvider not available. Falling back to CPU. "
                        "Available providers: %s", available,
                    )
            providers.append("CPUExecutionProvider")

        # ── Session Options ───────────────────────────────────────────
        sess_opts = ort.SessionOptions()
        if num_threads is not None:
            sess_opts.intra_op_num_threads = num_threads
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # ── Create Session ────────────────────────────────────────────
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=providers,
        )

        # Cache input/output metadata
        self.input_name: str = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_name: str = self.session.get_outputs()[0].name

        active_providers = self.session.get_providers()
        logger.info(
            "ONNXInferenceEngine ready — model=%s, providers=%s, classes=%s",
            self.model_path.name, active_providers, self.classes,
        )

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess(
        self,
        image: Union[str, Path, "Image.Image", np.ndarray],
    ) -> np.ndarray:
        """
        Preprocess an image for ONNX inference.

        Steps:
            1. Load / convert to PIL RGB
            2. Resize to (image_size, image_size)
            3. Convert to float32 [0, 1]
            4. Normalize with ImageNet mean/std
            5. Transpose HWC → CHW
            6. Add batch dim → (1, 3, H, W)

        Parameters
        ----------
        image : str, Path, PIL.Image, or np.ndarray
            Input image.

        Returns
        -------
        np.ndarray
            Preprocessed image, shape (1, 3, H, W), dtype float32.
        """
        from PIL import Image

        # Load image
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB")
        elif hasattr(image, "convert"):
            pil_image = image.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        # Resize
        pil_image = pil_image.resize(
            (self.image_size, self.image_size),
            Image.BILINEAR,
        )

        # To numpy float32 [0, 1]
        img_array = np.array(pil_image, dtype=np.float32) / 255.0

        # Normalize
        mean = np.array(self.mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self.std, dtype=np.float32).reshape(1, 1, 3)
        img_array = (img_array - mean) / std

        # HWC → CHW → NCHW
        img_array = img_array.transpose(2, 0, 1)  # (3, H, W)
        img_array = np.expand_dims(img_array, axis=0)  # (1, 3, H, W)

        return img_array.astype(np.float32)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self,
        image: Union[str, Path, "Image.Image", np.ndarray],
    ) -> InferenceResult:
        """
        Run inference on a single image.

        Parameters
        ----------
        image : str, Path, PIL.Image, or np.ndarray
            Input image.

        Returns
        -------
        InferenceResult
            Predicted class, confidence, all probabilities, and inference time.
        """
        # Preprocess
        input_tensor = self.preprocess(image)

        # Run inference with timing
        start = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: input_tensor})
        end = time.perf_counter()
        inference_time_ms = (end - start) * 1000.0

        # Post-process: softmax → probabilities
        logits = outputs[0][0]  # shape: (num_classes,)
        probabilities = self._softmax(logits)

        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        predicted_class = self.classes[class_index] if class_index < len(self.classes) else f"class_{class_index}"

        prob_dict = {
            cls: round(float(probabilities[i]), 6)
            for i, cls in enumerate(self.classes)
        }

        return InferenceResult(
            predicted_class=predicted_class,
            confidence=round(confidence, 6),
            probabilities=prob_dict,
            class_index=class_index,
            inference_time_ms=round(inference_time_ms, 3),
        )

    def predict_batch(
        self,
        images: List[Union[str, Path, "Image.Image", np.ndarray]],
    ) -> List[InferenceResult]:
        """
        Run inference on a batch of images (processed sequentially).

        Parameters
        ----------
        images : list
            List of images in any supported format.

        Returns
        -------
        list[InferenceResult]
        """
        return [self.predict(img) for img in images]

    def benchmark(
        self,
        image: Union[str, Path, "Image.Image", np.ndarray],
        n_runs: int = 100,
        warmup: int = 10,
    ) -> Dict[str, float]:
        """
        Benchmark inference latency.

        Parameters
        ----------
        image : input image
        n_runs : number of timed inference runs
        warmup : number of warm-up runs (not timed)

        Returns
        -------
        dict
            {"mean_ms": float, "std_ms": float, "min_ms": float, "max_ms": float}
        """
        input_tensor = self.preprocess(image)

        # Warm-up
        for _ in range(warmup):
            self.session.run(None, {self.input_name: input_tensor})

        # Timed runs
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            self.session.run(None, {self.input_name: input_tensor})
            end = time.perf_counter()
            times.append((end - start) * 1000.0)

        times_arr = np.array(times)
        result = {
            "mean_ms": float(np.mean(times_arr)),
            "std_ms": float(np.std(times_arr)),
            "min_ms": float(np.min(times_arr)),
            "max_ms": float(np.max(times_arr)),
            "n_runs": n_runs,
        }

        logger.info(
            "Benchmark: mean=%.2f ms, std=%.2f ms, min=%.2f ms, max=%.2f ms (n=%d)",
            result["mean_ms"], result["std_ms"],
            result["min_ms"], result["max_ms"], n_runs,
        )
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the loaded ONNX model."""
        file_size_mb = self.model_path.stat().st_size / (1024 * 1024)
        return {
            "model_path": str(self.model_path),
            "file_size_mb": round(file_size_mb, 2),
            "input_name": self.input_name,
            "input_shape": self.input_shape,
            "output_name": self.output_name,
            "providers": self.session.get_providers(),
            "classes": self.classes,
            "num_classes": self.num_classes,
        }

    def __repr__(self) -> str:
        return (
            f"ONNXInferenceEngine("
            f"model={self.model_path.name}, "
            f"classes={self.classes}, "
            f"providers={self.session.get_providers()}"
            f")"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ONNX Runtime inference for paddy disease detection",
    )
    parser.add_argument(
        "--config", type=str,
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config.yaml (default: config/config.yaml)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to ONNX model (default: from config)",
    )
    parser.add_argument(
        "--image", type=str, required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--gpu", action="store_true",
        help="Use GPU (CUDA) if available",
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run inference benchmark (100 iterations)",
    )
    parser.add_argument(
        "--benchmark-runs", type=int, default=100,
        help="Number of benchmark iterations (default: 100)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    config = _load_config(args.config)

    model_path = args.model or config.get("onnx", {}).get(
        "model_path", "models/hybrid_model.onnx"
    )

    # Create engine
    engine = ONNXInferenceEngine(
        model_path=model_path,
        config=config,
        use_gpu=args.gpu,
    )

    # Print model info
    info = engine.get_model_info()
    print(f"\n📋 Model: {info['model_path']} ({info['file_size_mb']:.2f} MB)")
    print(f"   Providers: {info['providers']}")
    print(f"   Classes: {info['classes']}")

    # Run inference
    print(f"\n🔍 Predicting: {args.image}")
    result = engine.predict(args.image)

    print(f"\n🎯 Prediction:")
    print(f"   Class      : {result.predicted_class}")
    print(f"   Confidence : {result.confidence:.4f} ({result.confidence * 100:.2f}%)")
    print(f"   Time       : {result.inference_time_ms:.2f} ms")
    print(f"   Scores:")
    for cls, prob in result.probabilities.items():
        bar = "█" * int(prob * 30)
        print(f"     {cls:15s} : {prob:.4f} {bar}")

    # Optional benchmark
    if args.benchmark:
        print(f"\n⏱️  Running benchmark ({args.benchmark_runs} iterations)...")
        bench = engine.benchmark(args.image, n_runs=args.benchmark_runs)
        print(f"   Mean   : {bench['mean_ms']:.2f} ms")
        print(f"   Std    : {bench['std_ms']:.2f} ms")
        print(f"   Min    : {bench['min_ms']:.2f} ms")
        print(f"   Max    : {bench['max_ms']:.2f} ms")


if __name__ == "__main__":
    main()
