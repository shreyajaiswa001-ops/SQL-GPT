"""Checkpoint saving and loading utilities for SQL-GPT."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from .config import GPTConfig, TrainingConfig
from .transformer import SQLGPT


def save_checkpoint(
    filepath: Union[str, Path],
    model: SQLGPT,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    epoch: int = 0,
    train_losses: Optional[List[float]] = None,
    val_losses: Optional[List[float]] = None,
    best_val_loss: float = float("inf"),
    training_config: Optional[TrainingConfig] = None,
) -> Path:
    """Save model weights, optimizer state, and training history to disk."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "train_losses": list(train_losses) if train_losses is not None else [],
        "val_losses": list(val_losses) if val_losses is not None else [],
        "best_val_loss": best_val_loss,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if training_config is not None:
        payload["training_config"] = training_config.to_dict()

    torch.save(payload, path)
    return path


def load_checkpoint(
    filepath: Union[str, Path],
    model: Optional[SQLGPT] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint from disk and restore model/optimizer/scaler states.

    If ``model`` is None, a new ``SQLGPT`` instance is constructed from the
    saved ``model_config`` and returned under ``checkpoint["model"]``.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model_config = GPTConfig.from_dict(checkpoint["model_config"])

    if model is None:
        model = SQLGPT(model_config)
        model.to(map_location)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    return {
        "model": model,
        "model_config": model_config,
        "epoch": checkpoint.get("epoch", 0),
        "train_losses": checkpoint.get("train_losses", []),
        "val_losses": checkpoint.get("val_losses", []),
        "best_val_loss": checkpoint.get("best_val_loss", float("inf")),
        "training_config": (
            TrainingConfig.from_dict(checkpoint["training_config"])
            if "training_config" in checkpoint
            else None
        ),
    }
