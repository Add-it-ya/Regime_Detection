"""Configuration loader with environment overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path(os.getenv("REGIME_CONFIG", "configs/config.yaml"))


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load YAML config. Cached — call `load_config.cache_clear()` to reload."""
    cfg_path = path or CONFIG_PATH
    if not cfg_path.exists():
        # Fall back to package-relative path
        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    return _apply_env_overrides(cfg)


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Allow env vars to override nested config keys via REGIME__section__key."""
    prefix = "REGIME__"
    for env_key, env_val in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        parts = env_key[len(prefix) :].lower().split("__")
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(env_val)
    return cfg


def _coerce(val: str) -> Any:
    """Best-effort type coercion for env var overrides."""
    low = val.lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def get(path: str, default: Any = None) -> Any:
    """Dotted-path getter: `get('models.hmm.n_states')`."""
    cfg = load_config()
    node: Any = cfg
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
