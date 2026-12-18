"""Config loading and path resolution utilities for AgroVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory based on this module's location."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk.

    Args:
        config_path: Optional path to a YAML config file. Defaults to
            `<project_root>/configs/config.yaml`.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML root is not a mapping.
    """
    path = Path(config_path) if config_path else get_project_root() / "configs" / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config file: {path}")

    return data


def resolve_path(target_path: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the project root unless already absolute.

    Args:
        target_path: Relative or absolute path string/Path.
        root: Optional base directory. Defaults to `get_project_root()`.

    Returns:
        Resolved `Path` object.
    """
    path = Path(target_path)
    if path.is_absolute():
        return path
    base = root if root is not None else get_project_root()
    return (base / path).resolve()
