"""Normalize cached Constellation Core symbol dates to timezone-naive dates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from run_constellation_data_validation import CORE_SYMBOLS

from sentinel_constellation.data import YahooFinanceDataLoader


def normalize_symbol_dates(
    *,
    cache_dir: Path = Path("data/cache"),
    symbols: tuple[str, ...] = CORE_SYMBOLS,
) -> None:
    """Rewrite Core cache files using the data layer's canonical date format."""
    loader = YahooFinanceDataLoader(cache_dir=cache_dir)
    for symbol in symbols:
        path = loader.cache_dir / f"{symbol.lower()}_daily.csv"
        if not path.exists():
            continue
        raw = pd.read_csv(path, index_col="date", parse_dates=True)
        normalized = loader.normalize_columns(raw)
        loader.cache_data(symbol, normalized)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", "--cache_dir", default=str(Path("data/cache")))
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    normalize_symbol_dates(cache_dir=Path(args.cache_dir))


if __name__ == "__main__":
    main()
