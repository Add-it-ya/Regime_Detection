"""FRED macroeconomic indicator loader."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


class FREDLoader:
    """Loader for FRED economic time series.

    Uses the `fredapi` client when `FRED_API_KEY` is set. Falls back to
    `pandas-datareader` (no key required but flaky) otherwise.
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("FRED_API_KEY")
        self._fred = None
        if self.api_key:
            try:
                from fredapi import Fred  # type: ignore

                self._fred = Fred(api_key=self.api_key)
            except ImportError:
                log.warning("fredapi_not_installed")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def fetch(
        self,
        series_id: str,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
    ) -> pd.Series:
        """Fetch a single FRED series as a pd.Series indexed by date."""
        start = start or (datetime.now(timezone.utc) - timedelta(days=365 * 10))
        end = end or datetime.now(timezone.utc)

        if self._fred is not None:
            log.debug("fred_fetch", series=series_id, client="fredapi")
            s = self._fred.get_series(
                series_id,
                observation_start=pd.Timestamp(start),
                observation_end=pd.Timestamp(end),
            )
        else:
            log.debug("fred_fetch", series=series_id, client="pandas-datareader")
            from pandas_datareader import data as pdr  # type: ignore

            s = pdr.DataReader(series_id, "fred", start, end).iloc[:, 0]

        s.name = series_id
        s.index.name = "date"
        return s.dropna()

    def fetch_many(
        self,
        series_ids: list[str] | None = None,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Fetch multiple series aligned on a daily index (forward-filled)."""
        ids = series_ids or cfg("fred.series", [])
        frames: list[pd.Series] = []
        for sid in ids:
            try:
                frames.append(self.fetch(sid, start=start, end=end))
            except Exception as e:  # noqa: BLE001
                log.warning("fred_series_failed", series=sid, error=str(e))
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, axis=1).sort_index()
        # Reindex to business days and forward-fill weekly/monthly series
        bd_index = pd.date_range(df.index.min(), df.index.max(), freq="B")
        return df.reindex(bd_index).ffill().rename_axis("date")
