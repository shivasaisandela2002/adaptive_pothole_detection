"""Single loader for every YAML config in ``configs/``.

All thresholds, weights and tunables live in ``configs/*.yaml``; code reads them
through :func:`load_config` and never hard-codes them.
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = CONFIG_DIR.parent


@lru_cache(maxsize=None)
def _read(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Config '{name}' not found at {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config '{name}' must be a mapping, got {type(data).__name__}")
    return data


def load_config(name: str) -> dict[str, Any]:
    """Return a fresh copy of ``configs/<name>.yaml`` (safe for callers to mutate)."""
    return copy.deepcopy(_read(name))


def project_path(relative: str | Path) -> Path:
    """Resolve a config path (relative to the project root) to an absolute path."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p
