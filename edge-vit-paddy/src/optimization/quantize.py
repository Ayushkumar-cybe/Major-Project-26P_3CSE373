"""
src/optimization/quantize.py
----------------------------
INT8 dynamic quantization of the ONNX-exported HybridViTModel using
ONNX Runtime quantization tools.

Converts the FP32 ONNX model to an INT8 dynamically-quantized model for
faster CPU inference and smaller model size.

Usage (CLI):
    python -m src.optimization.quantize
    python -m src.optimization.quantize \
        --input models/hybrid_model.onnx \
        --output models/hybrid_model_int8.onnx

Usage (Python):
    from src.optimization.quantize import quantize_dynamic_int8
    quantize_dynamic_int8(input_path, output_path)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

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
# INT8 Dynamic Quantization
# ---------------------------------------------------------------------------

def quantize_dynamic_int8(
    input_path: str | Path,
    output_path: str | Path,
    op_types_to_quantize: Optional[list] = None,
    per_channel: bool = False,
    reduce_range: bool = False,
    weight_type: Optional[str] = None,
) -> Path:
    """
    Apply INT8 dynamic quantization to an ONNX model.

    Uses ``onnxruntime.quantization.quantize_dynamic`` for post-training
    dynamic quantization (weights quantized to INT8, activations quantized
    at runtime).

    Parameters
    ----------
    input_path : str | Path
        Path to the FP32 ONNX model.
    output_path : str | Path
        Destination path for the INT8 quantized ONNX model.
    op_types_to_quantize : list, optional
        Operator types to quantize. Default: MatMul and Attention ops.
    per_channel : bool
        Use per-channel quantization (slower but more accurate).
    reduce_range : bool
        Use 7-bit range (for older Intel CPUs with VNNI issues).
    weight_type : str, optional
        Weight quantization type: "int8" (default) or "uint8".

    Returns
    -------
    Path
        Absolute path to the quantized .onnx file.
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input ONNX model not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resolve weight quantization type
    quant_type = QuantType.QInt8
    if weight_type and weight_type.lower() == "uint8":
        quant_type = QuantType.QUInt8

    # Input model size
    input_size_mb = input_path.stat().st_size / (1024 * 1024)
    logger.info("Input model: %s (%.2f MB)", input_path, input_size_mb)

    # ── Quantize ──────────────────────────────────────────────────────
    logger.info(
        "Quantizing → %s (per_channel=%s, reduce_range=%s, weight_type=%s)",
        output_path, per_channel, reduce_range, quant_type,
    )

    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        per_channel=per_channel,
        reduce_range=reduce_range,
        weight_type=quant_type,
        op_types_to_quantize=op_types_to_quantize,
    )

    # ── Report ────────────────────────────────────────────────────────
    output_size_mb = output_path.stat().st_size / (1024 * 1024)
    compression = (1.0 - output_size_mb / input_size_mb) * 100 if input_size_mb > 0 else 0.0

    logger.info(
        "Quantization complete: %s (%.2f MB → %.2f MB, %.1f%% smaller)",
        output_path, input_size_mb, output_size_mb, compression,
    )
    print(f"✅ INT8 quantization complete: {output_path}")
    print(f"   FP32: {input_size_mb:.2f} MB → INT8: {output_size_mb:.2f} MB "
          f"({compression:.1f}% compression)")

    return output_path.resolve()


def verify_quantized_model(onnx_path: str | Path) -> None:
    """
    Basic verification of the quantized ONNX model: load and check with
    onnx.checker and run a dummy inference with onnxruntime.

    Parameters
    ----------
    onnx_path : str | Path
        Path to the quantized .onnx file.
    """
    import onnx
    import onnxruntime as ort
    import numpy as np

    onnx_path = Path(onnx_path)

    # 1. onnx.checker
    logger.info("Verifying quantized model with onnx.checker ...")
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    logger.info("onnx.checker PASSED")

    # 2. Dummy inference
    logger.info("Running dummy inference ...")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape

    # Replace dynamic dims with 1
    concrete_shape = [d if isinstance(d, int) else 1 for d in input_shape]
    dummy = np.random.randn(*concrete_shape).astype(np.float32)
    outputs = session.run(None, {input_name: dummy})

    logger.info(
        "Dummy inference PASSED — output shape: %s",
        [o.shape for o in outputs],
    )
    print(f"✅ Quantized model verification PASSED: {onnx_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="INT8 dynamic quantization of ONNX model",
    )
    parser.add_argument(
        "--config", type=str,
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config.yaml (default: config/config.yaml)",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Input FP32 ONNX model path (default: from config)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output INT8 ONNX model path (default: from config)",
    )
    parser.add_argument(
        "--per-channel", action="store_true",
        help="Use per-channel quantization",
    )
    parser.add_argument(
        "--reduce-range", action="store_true",
        help="Use 7-bit quantization range",
    )
    parser.add_argument(
        "--weight-type", type=str, default="int8",
        choices=["int8", "uint8"],
        help="Weight quantization type (default: int8)",
    )
    parser.add_argument(
        "--verify", action="store_true", default=True,
        help="Verify quantized model after export (default: True)",
    )
    parser.add_argument(
        "--no-verify", action="store_false", dest="verify",
        help="Skip verification after quantization",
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

    # Resolve defaults from config
    input_path = args.input or config.get("onnx", {}).get(
        "model_path", "models/hybrid_model.onnx"
    )
    output_path = args.output or config.get("onnx", {}).get(
        "int8_model_path", "models/hybrid_model_int8.onnx"
    )

    quantize_dynamic_int8(
        input_path=input_path,
        output_path=output_path,
        per_channel=args.per_channel,
        reduce_range=args.reduce_range,
        weight_type=args.weight_type,
    )

    if args.verify:
        verify_quantized_model(output_path)


if __name__ == "__main__":
    main()
