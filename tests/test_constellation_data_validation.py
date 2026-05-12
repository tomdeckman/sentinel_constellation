"""Tests for Constellation Core operational data validation."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_constellation_data_validation import (  # noqa: E402
    CORE_SYMBOLS,
    OUTPUT_SCHEMA_SUMMARY,
    build_validation_result,
    inspect_raw_cache,
    run_constellation_data_validation,
    validate_output_schema,
)

from sentinel_constellation.data import YahooFinanceDataLoader  # noqa: E402


class StaticCoreLoader:
    """Deterministic loader for operational validation tests."""

    def __init__(self, frames: dict[str, pd.DataFrame], cache_dir: Path) -> None:
        self.frames = frames
        self.cache_dir = cache_dir

    def fetch_ohlcv(self, ticker: str) -> pd.DataFrame:
        return self.frames[ticker].copy()


def _test_dir(name: str) -> Path:
    path = Path("outputs") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _frame(
    start: str = "2024-01-01",
    periods: int = 12,
    *,
    drop: tuple[int, ...] = (),
    duplicate_last: bool = False,
) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=periods, name="date")
    data = pd.DataFrame(
        {
            "open": range(100, 100 + len(index)),
            "high": range(101, 101 + len(index)),
            "low": range(99, 99 + len(index)),
            "close": range(100, 100 + len(index)),
            "adj_close": range(100, 100 + len(index)),
            "volume": [1_000] * len(index),
        },
        index=index,
    ).astype(
        {
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "adj_close": "float64",
            "volume": "int64",
        }
    )
    if drop:
        data = data.drop(data.index[list(drop)])
    if duplicate_last:
        data = pd.concat([data, data.tail(1)])
    return data


def _frames() -> dict[str, pd.DataFrame]:
    return {symbol: _frame() for symbol in CORE_SYMBOLS}


def test_alignment_correctness() -> None:
    """Validation reports the synchronized overlap across every Core symbol."""
    frames = _frames()
    frames["BDRY"] = _frame(start="2024-01-03", periods=10)

    result = build_validation_result(
        frames=frames,
        raw_diagnostics={symbol: {} for symbol in CORE_SYMBOLS},
        as_of_date=pd.Timestamp("2024-01-18"),
        stale_after_days=5,
    )

    assert result.diagnostics["earliest_overlapping_valid_date"] == "2024-01-03"
    assert result.diagnostics["latest_synchronized_valid_date"] == "2024-01-16"
    assert "BDRY" in result.diagnostics["symbols_reducing_usable_history"]


def test_stale_data_detection() -> None:
    """Validation identifies symbols outside the configured freshness window."""
    result = build_validation_result(
        frames=_frames(),
        raw_diagnostics={symbol: {} for symbol in CORE_SYMBOLS},
        as_of_date=pd.Timestamp("2024-02-15"),
        stale_after_days=5,
    )

    assert set(result.stale_symbol_report["symbol"]) == set(CORE_SYMBOLS)


def test_duplicate_row_handling() -> None:
    """Raw cache inspection detects duplicates before normalization cleanup."""
    cache_dir = _test_dir("test_data_validation_duplicate_cache")
    loader = YahooFinanceDataLoader(cache_dir=cache_dir)
    raw = _frame(duplicate_last=True).reset_index()
    raw.to_csv(cache_dir / "usd_daily.csv", index=False)

    diagnostics = inspect_raw_cache(loader, "USD")

    assert diagnostics["duplicate_rows"] == 2
    normalized = loader.normalize_columns(
        pd.read_csv(cache_dir / "usd_daily.csv", index_col="date"),
    )
    assert not normalized.index.has_duplicates


def test_deterministic_repeatability() -> None:
    """Repeated validation over the same frames produces identical summaries."""
    cache_dir = _test_dir("test_data_validation_repeat_cache")
    loader = StaticCoreLoader(_frames(), cache_dir)

    first = run_constellation_data_validation(
        output_dir=_test_dir("test_data_validation_repeat_first"),
        data_loader=loader,  # type: ignore[arg-type]
        as_of_date=pd.Timestamp("2024-01-18"),
    )
    second = run_constellation_data_validation(
        output_dir=_test_dir("test_data_validation_repeat_second"),
        data_loader=StaticCoreLoader(_frames(), cache_dir),  # type: ignore[arg-type]
        as_of_date=pd.Timestamp("2024-01-18"),
    )

    pd.testing.assert_frame_equal(first.symbol_summary, second.symbol_summary)


def test_schema_validation() -> None:
    """Validation output schema checks fail loudly when required columns are absent."""
    validate_output_schema(
        pd.DataFrame(columns=OUTPUT_SCHEMA_SUMMARY),
        OUTPUT_SCHEMA_SUMMARY,
    )

    try:
        validate_output_schema(pd.DataFrame(columns=["symbol"]), OUTPUT_SCHEMA_SUMMARY)
    except Exception as exc:
        assert "Missing required validation columns" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("schema validation should fail")


def test_no_lookahead_guarantee() -> None:
    """Changing data after an as-of date does not change prior missing-date analysis."""
    frames = _frames()
    changed = _frames()
    changed["USD"].loc[pd.Timestamp("2024-01-16"), "close"] = 999.0

    baseline = build_validation_result(
        frames=frames,
        raw_diagnostics={symbol: {} for symbol in CORE_SYMBOLS},
        as_of_date=pd.Timestamp("2024-01-15"),
        stale_after_days=5,
    )
    future_changed = build_validation_result(
        frames=changed,
        raw_diagnostics={symbol: {} for symbol in CORE_SYMBOLS},
        as_of_date=pd.Timestamp("2024-01-15"),
        stale_after_days=5,
    )

    pd.testing.assert_frame_equal(
        baseline.missing_data_report,
        future_changed.missing_data_report,
    )


def test_output_generation() -> None:
    """Validation writes every requested artifact."""
    output_dir = _test_dir("test_data_validation_outputs")
    run_constellation_data_validation(
        output_dir=output_dir,
        data_loader=StaticCoreLoader(  # type: ignore[arg-type]
            _frames(),
            _test_dir("test_data_validation_output_cache"),
        ),
        as_of_date=pd.Timestamp("2024-01-18"),
    )

    for name in [
        "symbol_data_summary.csv",
        "alignment_matrix.csv",
        "missing_data_report.csv",
        "stale_symbol_report.csv",
        "constellation_data_validation_report.md",
    ]:
        assert (output_dir / name).exists()


def test_backward_compatibility() -> None:
    """Data validation does not mutate core strategy modules."""
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/exposure/exposure_engine.py"),
        Path("src/sentinel_constellation/pacing/pacing_engine.py"),
        Path("src/sentinel_constellation/execution/execution_engine.py"),
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }

    build_validation_result(
        frames=_frames(),
        raw_diagnostics={symbol: {} for symbol in CORE_SYMBOLS},
        as_of_date=pd.Timestamp("2024-01-18"),
        stale_after_days=5,
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
