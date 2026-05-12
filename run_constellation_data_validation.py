"""Validate operational data integrity for Constellation Core paper tracking.

This module audits cached/live-normalized OHLCV data only. It does not run
signals, exposure, pacing, execution, portfolio accounting, or strategy logic.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sentinel_constellation.data import YahooFinanceDataLoader

CORE_SYMBOLS = ("USD", "UUP", "URA", "SGOV", "MOO", "BDRY", "FXA", "FXY", "EEM")
OUTPUT_SCHEMA_SUMMARY = (
    "symbol",
    "row_count",
    "earliest_date",
    "latest_date",
    "duplicate_rows",
    "missing_rows",
    "malformed_dates",
    "timezone_normalized",
    "required_columns_present",
    "adjusted_close_complete",
    "adjusted_close_positive",
    "stale_days",
    "is_stale",
)


class ConstellationDataValidationError(RuntimeError):
    """Raised when operational data validation cannot complete."""


@dataclass(frozen=True, slots=True)
class DataValidationResult:
    """Container for Constellation Core data validation outputs."""

    symbol_summary: pd.DataFrame
    alignment_matrix: pd.DataFrame
    missing_data_report: pd.DataFrame
    stale_symbol_report: pd.DataFrame
    diagnostics: dict[str, Any]


def run_constellation_data_validation(
    *,
    output_dir: Path = Path("outputs/constellation_data_validation"),
    symbols: tuple[str, ...] = CORE_SYMBOLS,
    data_loader: YahooFinanceDataLoader | None = None,
    as_of_date: pd.Timestamp | None = None,
    stale_after_days: int = 5,
) -> DataValidationResult:
    """Audit Core symbol data and write deterministic validation artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()
    as_of = pd.Timestamp(as_of_date or pd.Timestamp.today().normalize()).normalize()
    frames = {symbol: loader.fetch_ohlcv(symbol) for symbol in symbols}
    raw_diagnostics = {symbol: inspect_raw_cache(loader, symbol) for symbol in symbols}
    result = build_validation_result(
        frames=frames,
        raw_diagnostics=raw_diagnostics,
        as_of_date=as_of,
        stale_after_days=stale_after_days,
    )
    validate_output_schema(result.symbol_summary, OUTPUT_SCHEMA_SUMMARY)
    result.symbol_summary.to_csv(output_dir / "symbol_data_summary.csv", index=False)
    result.alignment_matrix.to_csv(output_dir / "alignment_matrix.csv", index=False)
    result.missing_data_report.to_csv(
        output_dir / "missing_data_report.csv",
        index=False,
    )
    result.stale_symbol_report.to_csv(
        output_dir / "stale_symbol_report.csv",
        index=False,
    )
    write_validation_report(
        result,
        output_dir / "constellation_data_validation_report.md",
    )
    return result


def build_validation_result(
    *,
    frames: dict[str, pd.DataFrame],
    raw_diagnostics: dict[str, dict[str, int | bool | str]],
    as_of_date: pd.Timestamp,
    stale_after_days: int,
) -> DataValidationResult:
    """Build validation frames from already-loaded normalized OHLCV data."""
    if not frames:
        raise ConstellationDataValidationError("No symbol frames supplied")
    normalized = {
        symbol: normalize_frame_index(frame)
        for symbol, frame in frames.items()
    }
    for symbol, frame in normalized.items():
        validate_normalized_frame(symbol, frame)

    alignment = build_alignment_matrix(normalized)
    common_dates = common_symbol_dates(normalized)
    latest_synchronized = common_dates.max() if len(common_dates) else pd.NaT
    earliest_overlapping = common_dates.min() if len(common_dates) else pd.NaT
    completed_common_dates = common_dates[common_dates < as_of_date]
    latest_completed = (
        completed_common_dates.max() if len(completed_common_dates) else pd.NaT
    )
    latest_available = max(frame.index.max() for frame in normalized.values())
    stale_cutoff = as_of_date - pd.Timedelta(days=stale_after_days)

    missing_report = build_missing_data_report(normalized, common_dates)
    summary_rows = []
    for symbol, frame in normalized.items():
        raw = raw_diagnostics.get(symbol, {})
        missing_rows = int(
            missing_report.loc[
                missing_report["symbol"] == symbol,
                "missing_date",
            ].count()
        )
        stale_days = int((as_of_date - frame.index.max()).days)
        summary_rows.append(
            {
                "symbol": symbol,
                "row_count": len(frame),
                "earliest_date": frame.index.min().date().isoformat(),
                "latest_date": frame.index.max().date().isoformat(),
                "duplicate_rows": int(raw.get("duplicate_rows", 0)),
                "missing_rows": missing_rows,
                "malformed_dates": int(raw.get("malformed_dates", 0)),
                "timezone_normalized": frame.index.tz is None,
                "required_columns_present": list(frame.columns)
                == list(YahooFinanceDataLoader.columns),
                "adjusted_close_complete": bool(frame["adj_close"].notna().all()),
                "adjusted_close_positive": bool((frame["adj_close"] > 0).all()),
                "stale_days": stale_days,
                "is_stale": bool(frame.index.max() < stale_cutoff),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("symbol").reset_index(drop=True)
    stale_symbols = summary.loc[summary["is_stale"]].copy()

    latest_by_symbol = {
        symbol: frame.index.max().date().isoformat()
        for symbol, frame in normalized.items()
    }
    earliest_by_symbol = {
        symbol: frame.index.min().date().isoformat()
        for symbol, frame in normalized.items()
    }
    min_latest = min(frame.index.max() for frame in normalized.values())
    max_earliest = max(frame.index.min() for frame in normalized.values())
    diagnostics = {
        "as_of_date": as_of_date.date().isoformat(),
        "earliest_overlapping_valid_date": (
            earliest_overlapping.date().isoformat()
            if pd.notna(earliest_overlapping)
            else ""
        ),
        "latest_synchronized_valid_date": (
            latest_synchronized.date().isoformat()
            if pd.notna(latest_synchronized)
            else ""
        ),
        "latest_synchronized_completed_date": (
            latest_completed.date().isoformat() if pd.notna(latest_completed) else ""
        ),
        "latest_available_date": latest_available.date().isoformat(),
        "symbols_causing_alignment_truncation": [
            symbol
            for symbol, frame in normalized.items()
            if frame.index.max() == min_latest
        ],
        "symbols_reducing_usable_history": [
            symbol
            for symbol, frame in normalized.items()
            if frame.index.min() == max_earliest
        ],
        "symbols_causing_stale_blocks": stale_symbols["symbol"].tolist(),
        "sgov_causes_start_truncation": normalized["SGOV"].index.min() == max_earliest
        if "SGOV" in normalized
        else False,
        "sgov_causes_latest_truncation": normalized["SGOV"].index.max() == min_latest
        if "SGOV" in normalized
        else False,
        "newer_symbols_reduce_usable_history": [
            symbol
            for symbol, frame in normalized.items()
            if frame.index.min() == max_earliest
        ],
        "symbols_with_malformed_dates": [
            symbol
            for symbol, raw in raw_diagnostics.items()
            if int(raw.get("malformed_dates", 0)) > 0
        ],
        "latest_by_symbol": latest_by_symbol,
        "earliest_by_symbol": earliest_by_symbol,
    }
    return DataValidationResult(
        symbol_summary=summary,
        alignment_matrix=alignment,
        missing_data_report=missing_report,
        stale_symbol_report=stale_symbols,
        diagnostics=diagnostics,
    )


def inspect_raw_cache(
    loader: YahooFinanceDataLoader,
    symbol: str,
) -> dict[str, int | bool | str]:
    """Inspect raw cached CSV dates before loader normalization removes defects."""
    cache_path = loader.cache_dir / f"{symbol.lower()}_daily.csv"
    if not cache_path.exists():
        return {
            "cache_exists": False,
            "duplicate_rows": 0,
            "malformed_dates": 0,
            "raw_rows": 0,
        }
    raw = pd.read_csv(cache_path)
    if "date" not in raw.columns:
        return {
            "cache_exists": True,
            "duplicate_rows": 0,
            "malformed_dates": len(raw),
            "raw_rows": len(raw),
        }
    parsed = pd.to_datetime(raw["date"], utc=True, errors="coerce")
    normalized_dates = pd.DatetimeIndex(
        parsed.dropna().dt.tz_convert(None).dt.normalize(),
    )
    return {
        "cache_exists": True,
        "duplicate_rows": int(normalized_dates.duplicated(keep=False).sum()),
        "malformed_dates": int(parsed.isna().sum()),
        "raw_rows": len(raw),
    }


def normalize_frame_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize dates defensively without altering OHLCV values."""
    normalized = frame.copy()
    normalized.index = pd.DatetimeIndex(
        pd.to_datetime(normalized.index, utc=True, errors="coerce")
        .tz_convert(None)
        .normalize(),
        name="date",
    )
    normalized = normalized[~normalized.index.duplicated(keep="last")]
    normalized = normalized.sort_index()
    return normalized


def validate_normalized_frame(symbol: str, frame: pd.DataFrame) -> None:
    """Validate the normalized OHLCV contract needed for paper observation."""
    if frame.empty:
        raise ConstellationDataValidationError(f"{symbol} has no rows")
    missing = [
        column
        for column in YahooFinanceDataLoader.columns
        if column not in frame.columns
    ]
    if missing:
        raise ConstellationDataValidationError(
            f"{symbol} missing required columns: {missing}"
        )
    if frame.index.has_duplicates:
        raise ConstellationDataValidationError(f"{symbol} contains duplicate dates")
    if frame.index.isna().any():
        raise ConstellationDataValidationError(f"{symbol} contains malformed dates")
    if frame.index.tz is not None:
        raise ConstellationDataValidationError(f"{symbol} dates are timezone-aware")
    if not frame.index.is_monotonic_increasing:
        raise ConstellationDataValidationError(f"{symbol} dates are unsorted")
    if frame["adj_close"].isna().any() or (frame["adj_close"] <= 0).any():
        raise ConstellationDataValidationError(
            f"{symbol} adjusted-close values are incomplete or nonpositive"
        )


def build_alignment_matrix(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a 0/1 date-by-symbol availability matrix."""
    all_dates = sorted(set().union(*(set(frame.index) for frame in frames.values())))
    matrix = pd.DataFrame({"date": [date.date().isoformat() for date in all_dates]})
    for symbol in sorted(frames):
        available = set(frames[symbol].index)
        matrix[symbol] = [int(date in available) for date in all_dates]
    matrix["available_symbol_count"] = matrix[list(sorted(frames))].sum(axis=1)
    return matrix


def common_symbol_dates(frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Return sorted dates available for every Core symbol."""
    common = None
    for frame in frames.values():
        values = set(frame.index)
        common = values if common is None else common.intersection(values)
    return pd.DatetimeIndex(sorted(common or []), name="date")


def build_missing_data_report(
    frames: dict[str, pd.DataFrame],
    common_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Report missing rows inside the overlapping common date span."""
    if len(common_dates) == 0:
        return pd.DataFrame(columns=["symbol", "missing_date", "scope"])
    span_dates = pd.DatetimeIndex(
        sorted(
            set().union(
                *[
                    set(frame.loc[common_dates.min() : common_dates.max()].index)
                    for frame in frames.values()
                ]
            )
        )
    )
    rows = []
    for symbol, frame in frames.items():
        available = set(frame.index)
        for date in span_dates:
            if date not in available:
                rows.append(
                    {
                        "symbol": symbol,
                        "missing_date": date.date().isoformat(),
                        "scope": "overlapping_date_span",
                    }
                )
    return pd.DataFrame(rows, columns=["symbol", "missing_date", "scope"])


def validate_output_schema(
    frame: pd.DataFrame,
    required_columns: tuple[str, ...],
) -> None:
    """Validate required output columns."""
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ConstellationDataValidationError(
            f"Missing required validation columns: {missing}"
        )


def write_validation_report(result: DataValidationResult, path: Path) -> None:
    """Write a human-readable Markdown validation report."""
    diagnostics = result.diagnostics
    stale_symbols = diagnostics["symbols_causing_stale_blocks"]
    lines = [
        "# Constellation Data Validation Report",
        "",
        f"As of date: {diagnostics['as_of_date']}",
        "Earliest overlapping valid date: "
        f"{diagnostics['earliest_overlapping_valid_date']}",
        "Latest synchronized valid date: "
        f"{diagnostics['latest_synchronized_valid_date']}",
        "Latest synchronized completed date: "
        f"{diagnostics['latest_synchronized_completed_date']}",
        f"Latest available date: {diagnostics['latest_available_date']}",
        "",
        "## Alignment Diagnostics",
        "",
        "Symbols causing latest-date truncation: "
        + _format_list(diagnostics["symbols_causing_alignment_truncation"]),
        "Symbols reducing usable history: "
        + _format_list(diagnostics["symbols_reducing_usable_history"]),
        f"SGOV causes start truncation: {diagnostics['sgov_causes_start_truncation']}",
        "SGOV causes latest truncation: "
        f"{diagnostics['sgov_causes_latest_truncation']}",
        "Symbols with malformed dates: "
        + _format_list(diagnostics["symbols_with_malformed_dates"]),
        "",
        "## Stale Data Diagnostics",
        "",
        "Symbols causing stale-data blocks: " + _format_list(stale_symbols),
        "",
        "## Latest Dates",
        "",
    ]
    for symbol, latest in diagnostics["latest_by_symbol"].items():
        lines.append(f"- {symbol}: {latest}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Paper observation can proceed only when the synchronized completed "
            "date across all Core symbols is fresh enough for the configured "
            "staleness threshold and all required output schemas validate. This "
            "report is operational data maintenance only; it does not change "
            "strategy behavior.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_list(values: list[str]) -> str:
    return ", ".join(values) if values else "none"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/constellation_data_validation")),
    )
    parser.add_argument("--stale-after-days", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_constellation_data_validation(
        output_dir=Path(args.output_dir),
        stale_after_days=args.stale_after_days,
    )


if __name__ == "__main__":
    main()
