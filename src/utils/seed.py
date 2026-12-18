"""Reproducibility seed utilities for Python, NumPy, and TensorFlow."""

from __future__ import annotations

import os
import random

import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("agrovision.seed")


def set_global_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow (if available).

    Args:
        seed: Non-negative integer seed value.
        deterministic: If True, enables TensorFlow deterministic ops (may slow
            training on some hardware).
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        if deterministic:
            tf.config.experimental.enable_op_determinism()
        logger.info("Global seed set to %d (TensorFlow deterministic=%s).", seed, deterministic)
    except ImportError:
        logger.warning(
            "TensorFlow is not installed; set Python and NumPy seeds to %d only.",
            seed,
        )
