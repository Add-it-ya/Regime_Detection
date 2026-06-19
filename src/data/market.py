"""Market data loader — yfinance with caching and retries."""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


class MarketDataLoader:
    """Load OHLCV bars from Yahoo Finance with on-disk parquet cache.

    Cache key = hash(ticker, start, end, interval). Cache TTL is date-based —
    same-day reloads hit cache, next-day reloads refresh automatically.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir or cfg("data.cache_dir", "./data/cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, ticker: str, start: str, end: str, interval: str) -> Path:
        today = date.today().isoformat()
        key = f"{ticker}_{start}_{end}_{interval}_{today}"
        h = hashlib.md5(key.encode()).hexdigest()[:12]
        return self.cache_dir / f"{ticker}_{interval}_{h}.parquet"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        reraise=True,
    )
    def fetch(
        self,
        ticker: str,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        interval: str = "1d",
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch OHLCV for a single ticker.

        Returns DataFrame indexed by date with columns:
        open, high, low, close, adj_close, volume
        """
        end = end or datetime.now(timezone.utc)
        start = start or (datetime.now(timezone.utc) - timedelta(days=365 * 10))
        start_s = pd.Timestamp(start).strftime("%Y-%m-%d")
        end_s = pd.Timestamp(end).strftime("%Y-%m-%d")

        cache_file = self._cache_path(ticker, start_s, end_s, interval)
        if use_cache and cache_file.exists():
            log.debug("cache_hit", ticker=ticker, path=str(cache_file))
            return pd.read_parquet(cache_file)

        log.info("fetching", ticker=ticker, start=start_s, end=end_s, interval=interval)
        df = yf.download(
            ticker,
            start=start_s,
            end=end_s,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        if df.empty:
            raise ValueError(f"No data returned for {ticker} ({start_s}..{end_s})")

        # yfinance returns MultiIndex for single tickers in newer versions — flatten
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        df.index.name = "date"
        df = df.dropna(how="all")

        if use_cache:
            df.to_parquet(cache_file)
        return df

    def fetch_multi(
        self,
        tickers: list[str],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        interval: str = "1d",
    ) -> dict[str, pd.DataFrame]:
        """Fetch multiple tickers. Failures are logged but don't abort."""
        out: dict[str, pd.DataFrame] = {}
        for t in tickers:
            try:
                out[t] = self.fetch(t, start=start, end=end, interval=interval)
            except Exception as e:  # noqa: BLE001
                log.error("fetch_failed", ticker=t, error=str(e))
        return out

    def get_latest_close(self, ticker: str) -> tuple[pd.Timestamp, float]:
        """Return (date, adj_close) of most recent observation."""
        df = self.fetch(
            ticker,
            start=(datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%d"),
            use_cache=False,
        )
        last = df.iloc[-1]
        price_col = "adj_close" if "adj_close" in df.columns else "close"
        return df.index[-1], float(last[price_col])
