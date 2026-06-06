"""Model registry — loads fitted bundles from disk with TTL caching."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import joblib

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


MODELS_DIR = Path(os.getenv("MODELS_DIR", "./models"))


class ModelRegistry:
    """Thread-safe model bundle loader with TTL cache.

    Bundles are joblib dumps produced by `src.models.train`. Each bundle is
    keyed by ticker and re-loaded from disk when its TTL expires or when the
    underlying file's mtime changes.
    """

    def __init__(self, models_dir: Path | None = None, ttl_seconds: int | None = None):
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.ttl_seconds = ttl_seconds or cfg("api.cache_ttl_seconds", 300)
        self._cache: dict[str, tuple[dict[str, Any], float, float]] = {}
        self._lock = threading.Lock()

    def _bundle_path(self, ticker: str) -> Path:
        return self.models_dir / f"{ticker.upper()}_bundle.joblib"

    def is_available(self, ticker: str) -> bool:
        return self._bundle_path(ticker).exists()

    def list_available(self) -> list[str]:
        if not self.models_dir.exists():
            return []
        return sorted(
            {
                p.stem.replace("_bundle", "").upper()
                for p in self.models_dir.glob("*_bundle.joblib")
            }
        )

    def get(self, ticker: str) -> dict[str, Any]:
        ticker = ticker.upper()
        path = self._bundle_path(ticker)
        if not path.exists():
            raise FileNotFoundError(f"No trained bundle for {ticker} at {path}")

        mtime = path.stat().st_mtime
        now = time.time()

        with self._lock:
            cached = self._cache.get(ticker)
            if cached:
                bundle, cached_mtime, loaded_at = cached
                fresh_enough = (now - loaded_at) < self.ttl_seconds
                same_file = cached_mtime == mtime
                if fresh_enough and same_file:
                    return bundle

            log.info("model_loaded", ticker=ticker, path=str(path))
            bundle = joblib.load(path)
            self._cache[ticker] = (bundle, mtime, now)
            return bundle

    def invalidate(self, ticker: str | None = None) -> None:
        with self._lock:
            if ticker is None:
                self._cache.clear()
            else:
                self._cache.pop(ticker.upper(), None)


# Module-level singleton — FastAPI dependency
_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
