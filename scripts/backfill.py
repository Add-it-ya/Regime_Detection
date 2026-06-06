"""Historical backfill: download prices + FRED macros into data/raw for a ticker list.

Idempotent — rerunning skips already-cached parquet unless --force is passed.

Usage
-----
    python scripts/backfill.py --tickers SPY QQQ IWM --start 2000-01-01
    python scripts/backfill.py --config configs/config.yaml --force
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.data.fred import FREDLoader
from src.data.market import MarketDataLoader
from src.utils.config import get as cfg
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def backfill_market(
    tickers: list[str],
    start: date,
    end: date,
    data_dir: Path,
    force: bool,
) -> dict[str, int]:
    loader = MarketDataLoader(cache_dir=data_dir / "raw" / "market")
    rows: dict[str, int] = {}
    for t in tickers:
        cache_path = loader.cache_path(t) if hasattr(loader, "cache_path") else None
        if not force and cache_path and cache_path.exists():
            log.info("market_cache_hit", ticker=t, path=str(cache_path))
            df = pd.read_parquet(cache_path)
        else:
            log.info("market_fetch", ticker=t, start=str(start), end=str(end))
            df = loader.load(t, start=start, end=end)
        rows[t] = 0 if df is None else len(df)
    return rows


def backfill_fred(
    series: list[str],
    start: date,
    end: date,
    data_dir: Path,
    force: bool,
) -> dict[str, int]:
    loader = FREDLoader(cache_dir=data_dir / "raw" / "fred")
    rows: dict[str, int] = {}
    for code in series:
        try:
            df = loader.load(code, start=start, end=end, force=force) \
                if "force" in loader.load.__code__.co_varnames \
                else loader.load(code, start=start, end=end)
            rows[code] = 0 if df is None else len(df)
        except Exception as e:  # noqa: BLE001
            log.warning("fred_fetch_failed", series=code, error=str(e))
            rows[code] = -1
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Backfill historical market + FRED data.")
    p.add_argument("--tickers", nargs="+", help="Tickers to fetch. Overrides config.")
    p.add_argument("--fred-series", nargs="*", default=None,
                   help="FRED series codes. Defaults to config. Empty list to skip.")
    p.add_argument("--start", type=_parse_date, default=_parse_date("2000-01-01"))
    p.add_argument("--end", type=_parse_date, default=date.today())
    p.add_argument("--data-dir", type=Path, default=Path(cfg("paths.data_dir", "./data")))
    p.add_argument("--force", action="store_true", help="Ignore cache and refetch.")
    args = p.parse_args()

    configure_logging()

    tickers = args.tickers or cfg("data.default_tickers", ["SPY"])
    fred_series = args.fred_series if args.fred_series is not None \
        else cfg("data.fred_series", [])

    args.data_dir.mkdir(parents=True, exist_ok=True)

    log.info("backfill_start",
             tickers=tickers, fred=fred_series,
             start=str(args.start), end=str(args.end),
             data_dir=str(args.data_dir), force=args.force)

    market_rows = backfill_market(tickers, args.start, args.end, args.data_dir, args.force)
    fred_rows = backfill_fred(fred_series, args.start, args.end, args.data_dir, args.force) \
        if fred_series else {}

    log.info("backfill_done", market=market_rows, fred=fred_rows)

    failed = [k for k, v in {**market_rows, **fred_rows}.items() if v <= 0]
    if failed:
        log.error("backfill_partial", failed=failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
