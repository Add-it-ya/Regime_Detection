"""Historical backfill: download prices + FRED macros into the raw data dir.

Idempotent — rerunning skips tickers/series that already have a parquet on disk
unless ``--force`` is passed.

Usage
-----
    python scripts/backfill.py --tickers SPY QQQ IWM --start 2000-01-01
    python scripts/backfill.py --force
    python scripts/backfill.py --fred-series ""   # skip FRED entirely
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime
from pathlib import Path

# Allow `python scripts/backfill.py` to import the `src` package whether or not
# the project has been pip-installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.data.fred import FREDLoader  # noqa: E402
from src.data.market import MarketDataLoader  # noqa: E402
from src.utils.config import get as cfg  # noqa: E402
from src.utils.logging import configure_logging, get_logger  # noqa: E402

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _safe_name(symbol: str) -> str:
    """Filesystem-safe filename stem for a ticker / series id (e.g. '^VIX' -> 'VIX')."""
    return re.sub(r"[^A-Za-z0-9._-]", "", symbol) or "unknown"


def backfill_market(
    tickers: list[str],
    start: date,
    end: date,
    out_dir: Path,
    force: bool,
) -> dict[str, int]:
    """Fetch OHLCV for each ticker and persist a canonical parquet. Returns row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = MarketDataLoader(cache_dir=out_dir)
    rows: dict[str, int] = {}
    for t in tickers:
        dest = out_dir / f"{_safe_name(t)}.parquet"
        if dest.exists() and not force:
            log.info("market_skip_cached", ticker=t, path=str(dest))
            rows[t] = len(pd.read_parquet(dest))
            continue
        try:
            df = loader.fetch(t, start=start, end=end, use_cache=not force)
            df.to_parquet(dest)
            rows[t] = len(df)
            log.info("market_fetched", ticker=t, rows=rows[t], path=str(dest))
        except Exception as e:  # noqa: BLE001
            log.error("market_fetch_failed", ticker=t, error=str(e))
            rows[t] = -1
    return rows


def backfill_fred(
    series: list[str],
    start: date,
    end: date,
    out_dir: Path,
    force: bool,
) -> dict[str, int]:
    """Fetch each FRED series and persist a canonical parquet. Returns row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = FREDLoader()
    rows: dict[str, int] = {}
    for code in series:
        dest = out_dir / f"{_safe_name(code)}.parquet"
        if dest.exists() and not force:
            log.info("fred_skip_cached", series=code, path=str(dest))
            rows[code] = len(pd.read_parquet(dest))
            continue
        try:
            s = loader.fetch(code, start=start, end=end)
            s.to_frame().to_parquet(dest)
            rows[code] = len(s)
            log.info("fred_fetched", series=code, rows=rows[code], path=str(dest))
        except Exception as e:  # noqa: BLE001
            log.warning("fred_fetch_failed", series=code, error=str(e))
            rows[code] = -1
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Backfill historical market + FRED data.")
    p.add_argument("--tickers", nargs="+", help="Tickers to fetch. Overrides config.")
    p.add_argument(
        "--fred-series",
        nargs="*",
        default=None,
        help="FRED series codes. Defaults to config. Pass an empty value to skip.",
    )
    p.add_argument("--start", type=_parse_date, default=_parse_date("2000-01-01"))
    p.add_argument("--end", type=_parse_date, default=date.today())
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(cfg("data.raw_dir", "./data/raw")),
        help="Root directory for raw parquet output.",
    )
    p.add_argument("--force", action="store_true", help="Ignore cache and refetch.")
    args = p.parse_args()

    configure_logging()

    tickers = args.tickers or cfg("data.default_tickers", ["SPY"])
    if args.fred_series is None:
        fred_series = cfg("fred.series", [])
    else:
        # Drop empty strings so `--fred-series ""` cleanly disables FRED.
        fred_series = [s for s in args.fred_series if s]

    log.info(
        "backfill_start",
        tickers=tickers,
        fred=fred_series,
        start=str(args.start),
        end=str(args.end),
        data_dir=str(args.data_dir),
        force=args.force,
    )

    market_rows = backfill_market(
        tickers, args.start, args.end, args.data_dir / "market", args.force
    )
    fred_rows = (
        backfill_fred(fred_series, args.start, args.end, args.data_dir / "fred", args.force)
        if fred_series
        else {}
    )

    log.info("backfill_done", market=market_rows, fred=fred_rows)

    failed = [k for k, v in {**market_rows, **fred_rows}.items() if v <= 0]
    if failed:
        log.error("backfill_partial", failed=failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
