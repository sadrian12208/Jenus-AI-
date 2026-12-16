"""
Jenus AI - Checkpoint Manager & Training Telemetry (Phase 5)
Handles safe checkpoint saving (never overwrites a working checkpoint without backup),
interrupted Colab session recovery, and JSONL training/validation loss logging.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def save_training_checkpoint(
    checkpoint_dir: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    train_loss: float,
    val_loss: float | None = None,
    extra_meta: dict[str, Any] | None = None,
    keep_last_n: int = 3,
) -> Path:
    """
    Save model, optimizer, scheduler, and metadata safely.
    If `latest` already exists, it is backed up to `latest_backup` before replacement.
    """
    root = Path(checkpoint_dir)
    root.mkdir(parents=True, exist_ok=True)

    step_dir = root / f"step_{step:07d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    # Save model config & weights
    if hasattr(model, "config") and hasattr(model.config, "save_json"):
        model.config.save_json(step_dir / "config.json")

    state = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss) if val_loss is not None else None,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra_meta:
        state["extra_meta"] = extra_meta

    torch.save(state, step_dir / "checkpoint.pt")

    # Safe atomic-style update of `latest` with backup of previous working checkpoint
    latest_dir = root / "latest"
    backup_dir = root / "latest_backup"
    if latest_dir.exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.move(str(latest_dir), str(backup_dir))
    shutil.copytree(step_dir, latest_dir)

    # Prune old numbered step directories beyond keep_last_n
    if keep_last_n > 0:
        step_dirs = sorted(
            [d for d in root.iterdir() if d.is_dir() and d.name.startswith("step_")],
            key=lambda p: p.name,
        )
        for old_dir in step_dirs[:-keep_last_n]:
            shutil.rmtree(old_dir, ignore_errors=True)

    return step_dir


def load_training_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Resume model, optimizer, and scheduler state from a saved checkpoint."""
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.is_dir():
        ckpt_file = ckpt_file / "checkpoint.pt"
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


def append_metric_log(log_path: str | Path, record: dict[str, Any]) -> None:
    """Append one JSONL training/validation metric record."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")
