"""Smoke tests for Phase 1 environment, config, logger, and seed utilities."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.logger import setup_logger
from src.utils.seed import set_global_seed


def test_load_config_reads_project_defaults() -> None:
    """Default config.yaml loads and exposes core sections."""
    cfg = load_config()
    assert cfg["project"]["name"] == "AgroVision"
    assert cfg["project"]["seed"] == 42
    assert cfg["data"]["image_size"] == [224, 224]
    assert cfg["inference"]["confidence_threshold"] == 0.60


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    """Missing configuration path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_resolve_path_relative_to_root() -> None:
    """Relative paths resolve cleanly under the repository root."""
    root = get_project_root()
    resolved = resolve_path("configs/config.yaml")
    assert resolved == (root / "configs" / "config.yaml").resolve()


def test_setup_logger_writes_file_without_duplicate_handlers(tmp_path: Path) -> None:
    """Calling setup_logger twice with the same name keeps handler count constant."""
    log_file = tmp_path / "nested" / "test.log"
    logger_name = "agrovision.test.phase1"

    logger_a = setup_logger(name=logger_name, level="DEBUG", log_file=log_file)
    handler_count = len(logger_a.handlers)
    logger_b = setup_logger(name=logger_name, level="DEBUG", log_file=log_file)

    assert logger_a is logger_b
    assert len(logger_b.handlers) == handler_count

    logger_a.info("phase1 smoke log entry")
    for handler in logger_a.handlers:
        handler.flush()
    assert log_file.is_file()
    assert "phase1 smoke log entry" in log_file.read_text(encoding="utf-8")


def test_set_global_seed_reproducibility() -> None:
    """Resetting the same seed reproduces identical Python and NumPy sequences."""
    set_global_seed(123)
    py_seq_1 = [random.random() for _ in range(5)]
    np_seq_1 = np.random.rand(5)

    set_global_seed(123)
    py_seq_2 = [random.random() for _ in range(5)]
    np_seq_2 = np.random.rand(5)

    assert py_seq_1 == py_seq_2
    assert np.allclose(np_seq_1, np_seq_2)


def test_set_global_seed_negative_raises() -> None:
    """Negative seeds are rejected explicitly."""
    with pytest.raises(ValueError):
        set_global_seed(-1)
