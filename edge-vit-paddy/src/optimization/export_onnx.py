"""
src/optimization/export_onnx.py
-------------------------------
Export trained HybridViTModel (PyTorch) to ONNX format.

Features:
  - Supports loading from a checkpoint or building model from config
  - Validates exported ONNX model with onnx.checker
  - Verifies PyTorch vs ONNX runtime outputs with numerical tolerance
  - Configurable dynamic axes for batch size

Usage (CLI):
    python src/optimization/export_onnx.py --config config/config.yaml --verify
    python src/optimization/export_onnx.py --checkpoint checkpoints/phase_a_best.pth --output models/hybrid_model.onnx
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import yaml

# Allow running from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridViTModel
from src.models.model_factory import build_model, load_checkpoint

logger = logging.getLogger(__name__)


def export_to_onnx(
    model: HybridViTModel,
    output_path: str | Path,
    image_size: int = 224,
    opset_version: int = 17,
    dynamic_batch: bool = True,
    device: Optional[torch.device] = None,
) -> Path:
    """
    Export a PyTorch HybridViTModel to ONNX format.

    Parameters
    ----------
    model : HybridViTModel
    output_path : str or Path
    image_size : int, default 224
    opset_version : int, default 17
    dynamic_batch : bool, default True
    device : torch.device, optional

    Returns
    -------
    Path to exported .onnx file
    """
    if device is None:
        device = torch.device("cpu")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)

    input_names = ["input"]
    output_names = ["logits"]

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        }

    logger.info("Exporting model to ONNX: %s (opset=%d)...", output_path, opset_version)

    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }

    # PyTorch 2.5+ introduces dynamo exporter; use legacy TorchScript exporter when onnxscript is not installed
    try:
        import onnxscript  # noqa: F401
    except ImportError:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        **export_kwargs,
    )

    logger.info("ONNX model exported successfully to %s", output_path)
    return output_path


def verify_onnx_model(
    onnx_path: str | Path,
    model: Optional[HybridViTModel] = None,
    image_size: int = 224,
    atol: float = 1e-4,
) -> bool:
    """
    Check ONNX model structure and compare outputs with PyTorch model if provided.
    """
    import onnx
    import onnxruntime as ort

    onnx_path = str(onnx_path)
    logger.info("Checking ONNX model syntax: %s", onnx_path)
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model structure is valid.")

    if model is not None:
        logger.info("Comparing PyTorch and ONNX Runtime outputs...")
        model.eval()
        dummy_input = torch.randn(2, 3, image_size, image_size)

        with torch.no_grad():
            torch_out = model(dummy_input).cpu().numpy()

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]

        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        logger.info("Maximum absolute difference: %.6e", max_diff)

        if np.allclose(torch_out, ort_out, atol=atol):
            logger.info("Verification PASSED: PyTorch and ONNX outputs match (atol=%.1e).", atol)
            return True
        else:
            logger.warning("Verification WARNING: Difference exceeds atol=%.1e (max diff: %.6e)", atol, max_diff)
            return False

    return True


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Export HybridViTModel to ONNX")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", default=None, help="Path to .pth checkpoint (optional)")
    parser.add_argument("--output", default=None, help="Output .onnx path (optional)")
    parser.add_argument("--verify", action="store_true", help="Verify exported ONNX model")
    parser.add_argument("--opset", type=int, default=None, help="ONNX opset version")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    checkpoint_path = args.checkpoint or config.get("checkpoint", {}).get("best_model_path")
    if checkpoint_path and not Path(checkpoint_path).is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    output_path = args.output or config.get("onnx", {}).get("model_path", "models/hybrid_model.onnx")
    if not Path(output_path).is_absolute():
        output_path = PROJECT_ROOT / output_path

    opset_version = args.opset or config.get("onnx", {}).get("opset_version", 17)
    image_size = config.get("data", {}).get("image_size", 224)

    device = torch.device("cpu")

    if checkpoint_path and Path(checkpoint_path).exists():
        logger.info("Loading model from checkpoint: %s", checkpoint_path)
        model, _ = load_checkpoint(checkpoint_path, config, device=device)
    else:
        logger.warning("No checkpoint found at %s. Exporting freshly initialized model.", checkpoint_path)
        model = build_model(config, device=device)

    export_to_onnx(
        model=model,
        output_path=output_path,
        image_size=image_size,
        opset_version=opset_version,
        dynamic_batch=config.get("onnx", {}).get("dynamic_axes", True),
        device=device,
    )

    if args.verify:
        verify_onnx_model(output_path, model=model, image_size=image_size)


if __name__ == "__main__":
    main()
