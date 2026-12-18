"""Keras training callback builders for checkpointing, early stopping, and LR decay."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf


def build_training_callbacks(
    checkpoint_path: str | Path,
    history_csv_path: str | Path,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    monitor: str = "val_loss",
) -> list[tf.keras.callbacks.Callback]:
    """Create standard callbacks for reproducible, fault-tolerant model training.

    Args:
        checkpoint_path: Destination `.keras` path for the best model weights.
        history_csv_path: Destination `.csv` path for per-epoch metrics.
        early_stopping_patience: Epochs without improvement before stopping.
        reduce_lr_patience: Epochs without improvement before reducing LR.
        reduce_lr_factor: Multiplicative factor for LR reduction.
        min_lr: Lower bound on learning rate.
        monitor: Validation metric to monitor.

    Returns:
        List of configured `tf.keras.callbacks.Callback` instances.
    """
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    csv_log = Path(history_csv_path)
    csv_log.parent.mkdir(parents=True, exist_ok=True)

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt),
            monitor=monitor,
            save_best_only=True,
            mode="min" if "loss" in monitor else "max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=int(early_stopping_patience),
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=float(reduce_lr_factor),
            patience=int(reduce_lr_patience),
            min_lr=float(min_lr),
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(filename=str(csv_log), append=False),
    ]
