"""Configuration loading utilities."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _absolutize_paths(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Resolve relative paths in the `paths` section against the project root."""
    paths = cfg.get("paths", {})
    for key, value in paths.items():
        if isinstance(value, str) and value and not os.path.isabs(value):
            paths[key] = str((root / value).resolve())
    return cfg


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load config.yaml and return a dict with absolute paths."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _absolutize_paths(cfg, PROJECT_ROOT)


def get_path(cfg: dict[str, Any], key: str) -> Path:
    return Path(cfg["paths"][key])
