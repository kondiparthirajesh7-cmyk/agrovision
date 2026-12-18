"""Pytest session configuration keeping Keras cache isolated inside the workspace."""

from __future__ import annotations

import os
from pathlib import Path

_KERAS_CACHE = Path(__file__).resolve().parents[1] / ".pytest_cache" / "keras_home"
_KERAS_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(_KERAS_CACHE))
