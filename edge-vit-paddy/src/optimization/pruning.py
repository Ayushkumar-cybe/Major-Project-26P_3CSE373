"""
src/optimization/pruning.py
---------------------------
Optional L1 unstructured pruning on Conv2d layers of the ResNet-18 backbone.

Applies global or per-layer L1 unstructured pruning to reduce model size and
accelerate inference. After pruning, the masks can be made permanent (removing
the parametrization) and the model can optionally be fine-tuned to recover
accuracy.

Usage (CLI):
    python -m src.optimization.pruning --amount 0.3
    python -m src.optimization.pruning --config config/config.yaml \
        --checkpoint checkpoints/phase_a_best.pth --amount 0.3 \
        --save-to checkpoints/pruned_model.pth

Usage (Python):
    from src.optimization.pruning import apply_pruning, measure_sparsity
    model = apply_pruning(model, amount=0.3)
    sparsity = measure_sparsity(model)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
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
# Pruning Functions
# ---------------------------------------------------------------------------

def get_conv_layers(model: nn.Module) -> List[Tuple[nn.Module, str]]:
    """
    Collect all Conv2d layers and their weight parameter names for pruning.

    Returns
    -------
    list of (module, param_name) tuples suitable for prune.global_unstructured.
    """
    parameters_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            parameters_to_prune.append((module, "weight"))
            logger.debug("Pruning target: %s (shape=%s)", name, tuple(module.weight.shape))
    return parameters_to_prune


def apply_pruning(
    model: nn.Module,
    amount: float = 0.3,
    method: str = "l1",
    global_pruning: bool = True,
    make_permanent: bool = False,
) -> nn.Module:
    """
    Apply L1 unstructured pruning to Conv2d layers of the model.

    Parameters
    ----------
    model : nn.Module
        The model to prune (typically HybridViTModel).
    amount : float
        Fraction of weights to prune (0.0 to 1.0).
    method : str
        Pruning method: "l1" (L1 unstructured) or "random".
    global_pruning : bool
        If True, prune globally across all Conv2d layers (more balanced).
        If False, prune each layer independently.
    make_permanent : bool
        If True, remove pruning re-parametrization (make masks permanent).
        Set False if you plan to fine-tune with pruning masks still active.

    Returns
    -------
    nn.Module
        The pruned model (modified in-place).
    """
    parameters_to_prune = get_conv_layers(model)

    if not parameters_to_prune:
        logger.warning("No Conv2d layers found for pruning!")
        return model

    logger.info(
        "Applying %s pruning (amount=%.2f, global=%s) to %d Conv2d layers",
        method, amount, global_pruning, len(parameters_to_prune),
    )

    if global_pruning:
        # Global L1 unstructured pruning across all Conv layers
        pruning_method = prune.L1Unstructured if method == "l1" else prune.RandomUnstructured
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=pruning_method,
            amount=amount,
        )
    else:
        # Per-layer pruning
        for module, param_name in parameters_to_prune:
            if method == "l1":
                prune.l1_unstructured(module, name=param_name, amount=amount)
            else:
                prune.random_unstructured(module, name=param_name, amount=amount)

    if make_permanent:
        remove_pruning_reparametrization(model)

    sparsity_info = measure_sparsity(model)
    logger.info("Post-pruning global sparsity: %.2f%%", sparsity_info["global_sparsity"] * 100)

    return model


def remove_pruning_reparametrization(model: nn.Module) -> nn.Module:
    """
    Remove pruning re-parametrization, making the masks permanent.

    After calling this, the pruned weights become the actual weight tensors
    and no mask buffers remain.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    nn.Module
        Model with permanent pruning (modified in-place).
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            try:
                prune.remove(module, "weight")
                logger.debug("Pruning re-parametrization removed: %s", name)
            except ValueError:
                # No pruning mask on this layer
                pass
    logger.info("Pruning re-parametrization removed (masks made permanent).")
    return model


def measure_sparsity(model: nn.Module) -> Dict:
    """
    Measure per-layer and global sparsity of Conv2d layers.

    Returns
    -------
    dict
        {
            "global_sparsity": float,
            "total_zeros": int,
            "total_params": int,
            "per_layer": {layer_name: {"sparsity": float, "zeros": int, "total": int}},
        }
    """
    total_zeros = 0
    total_params = 0
    per_layer = {}

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Get effective weight (handles both pruned and un-pruned cases)
            weight = module.weight
            n_zeros = int(torch.sum(weight == 0).item())
            n_total = weight.nelement()

            total_zeros += n_zeros
            total_params += n_total

            per_layer[name] = {
                "sparsity": n_zeros / n_total if n_total > 0 else 0.0,
                "zeros": n_zeros,
                "total": n_total,
            }

    global_sparsity = total_zeros / total_params if total_params > 0 else 0.0

    return {
        "global_sparsity": global_sparsity,
        "total_zeros": total_zeros,
        "total_params": total_params,
        "per_layer": per_layer,
    }


def print_sparsity_report(sparsity_info: Dict) -> None:
    """Print a formatted sparsity report to stdout."""
    print("\n" + "=" * 60)
    print("  PRUNING SPARSITY REPORT")
    print("=" * 60)
    print(f"  Global sparsity : {sparsity_info['global_sparsity']:.4f} "
          f"({sparsity_info['global_sparsity'] * 100:.2f}%)")
    print(f"  Total zeros     : {sparsity_info['total_zeros']:,} / "
          f"{sparsity_info['total_params']:,}")
    print("-" * 60)

    for name, info in sparsity_info["per_layer"].items():
        print(f"  {name:40s} → sparsity={info['sparsity']:.4f} "
              f"({info['zeros']:,}/{info['total']:,})")

    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="L1 unstructured pruning on Conv2d layers of the backbone",
    )
    parser.add_argument(
        "--config", type=str,
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to .pth checkpoint (default: from config)",
    )
    parser.add_argument(
        "--amount", type=float, default=0.3,
        help="Fraction of weights to prune (default: 0.3)",
    )
    parser.add_argument(
        "--method", type=str, default="l1", choices=["l1", "random"],
        help="Pruning method (default: l1)",
    )
    parser.add_argument(
        "--global-pruning", action="store_true", default=True,
        help="Global pruning across all Conv layers (default: True)",
    )
    parser.add_argument(
        "--per-layer", action="store_false", dest="global_pruning",
        help="Per-layer pruning instead of global",
    )
    parser.add_argument(
        "--make-permanent", action="store_true",
        help="Remove pruning re-parametrization (make masks permanent)",
    )
    parser.add_argument(
        "--save-to", type=str, default=None,
        help="Save pruned model checkpoint to this path",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    from src.models.model_factory import load_checkpoint

    config = _load_config(args.config)

    checkpoint_path = args.checkpoint or config.get("checkpoint", {}).get(
        "best_model_path", "checkpoints/phase_a_best.pth"
    )

    # Load model
    logger.info("Loading checkpoint: %s", checkpoint_path)
    model, meta = load_checkpoint(checkpoint_path, config, device=torch.device("cpu"))

    # Measure pre-pruning sparsity
    pre_sparsity = measure_sparsity(model)
    print("\n── Pre-Pruning ──")
    print_sparsity_report(pre_sparsity)

    # Apply pruning
    model = apply_pruning(
        model,
        amount=args.amount,
        method=args.method,
        global_pruning=args.global_pruning,
        make_permanent=args.make_permanent,
    )

    # Measure post-pruning sparsity
    post_sparsity = measure_sparsity(model)
    print("\n── Post-Pruning ──")
    print_sparsity_report(post_sparsity)

    # Save pruned model
    if args.save_to:
        save_path = Path(args.save_to)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "pruning_amount": args.amount,
                "pruning_method": args.method,
                "global_sparsity": post_sparsity["global_sparsity"],
                **{k: v for k, v in meta.items() if k != "model_state_dict"},
            },
            save_path,
        )
        logger.info("Pruned model saved → %s", save_path)
        print(f"✅ Pruned model saved: {save_path}")


if __name__ == "__main__":
    main()
