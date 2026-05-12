"""Refresh cached daily OHLCV data for all Constellation Core symbols."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from run_constellation_data_validation import CORE_SYMBOLS

from sentinel_constellation.data import YahooFinanceDataLoader


def refresh_all_constellation_data(
    *,
    cache_dir: Path = Path("data/cache"),
    symbols: tuple[str, ...] = CORE_SYMBOLS,
    start_date: str = "2000-01-01",
) -> None:
    """Refresh Core symbol cache files from Yahoo Finance."""
    loader = YahooFinanceDataLoader(cache_dir=cache_dir)
    for symbol in symbols:
        loader.fetch_ohlcv(symbol, start=start_date, use_cache=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", "--cache_dir", default=str(Path("data/cache")))
    parser.add_argument("--start-date", "--start_date", default="2000-01-01")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    refresh_all_constellation_data(
        cache_dir=Path(args.cache_dir),
        start_date=args.start_date,
    )


if __name__ == "__main__":
    main()
