"""Tests for trend participation structure comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_trend_structure_comparison import (  # noqa: E402
    TREND_STRUCTURES,
    build_trend_signal_frame,
    run_trend_structure_comparison,
)


class FakeLoader:
    """Deterministic loader for trend structure comparison tests."""

    def __init__(self) -> None:
        self.frames = {
            "URA": _ohlcv_frame(start_close=100.0, daily_step=0.08),
            "USD": _ohlcv_frame(start_close=40.0, daily_step=0.12),
            "EEM": _ohlcv_frame(start_close=45.0, daily_step=0.04),
            "SGOV": _ohlcv_frame(start_close=50.0, daily_step=0.01),
            "UUP": _ohlcv_frame(start_close=25.0, daily_step=0.015),
        }

    def fetch_ohlcv(
        self,
        ticker: str,
        *,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        del start, end
        return self.frames[ticker].copy()


def _ohlcv_frame(start_close: float, daily_step: float) -> pd.DataFrame:
    periods = 1200
    index = pd.date_range("2019-01-01", periods=periods, freq="D", name="date")
    cycle = pd.Series(
        [((position % 90) - 45) * 0.03 for position in range(periods)],
        index=index,
    )
    close = pd.Series(
        [start_close + daily_step * position for position in range(periods)],
        index=index,
    ) + cycle
    return pd.DataFrame(
        {
            "open": close - 0.05,
            "high": close + 0.25,
            "low": close - 0.25,
            "close": close,
            "adj_close": close,
            "volume": [1000] * periods,
        },
        index=index,
    )


def _indicator_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=70, freq="D", name="date")
    close = pd.Series([101.0] * 20 + [99.0] * 5 + [101.0] * 45, index=index)
    sma = pd.Series([100.0] * 70, index=index)
    slope = pd.Series([-0.1] * 35 + [0.1] * 35, index=index)
    return pd.DataFrame(
        {
            "close": close,
            "momentum_3m": 0.01,
            "momentum_6m": 0.02,
            "sma_200": sma,
            "sma_200_slope": slope,
            "rolling_drawdown": -0.02,
        },
        index=index,
    )


def test_correct_trend_structure_application() -> None:
    """Fixed structures apply their intended participation rules."""
    indicators = _indicator_frame()

    slope_confirmed = build_trend_signal_frame("slope_confirmed", indicators)
    price_only = build_trend_signal_frame("price_only", indicators)
    delayed_exit = build_trend_signal_frame("delayed_exit", indicators)

    assert slope_confirmed["regime_state"].iloc[30] == "bearish"
    assert price_only["regime_state"].iloc[30] == "bullish"
    assert delayed_exit["regime_state"].iloc[20:24].eq("bullish").all()
    assert delayed_exit["regime_state"].iloc[24] == "bearish"


def test_no_lookahead_behavior() -> None:
    """Changing future rows does not alter an earlier trend signal."""
    baseline = _indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[40]:, "close"] = 50.0

    baseline_signal = build_trend_signal_frame("price_only", baseline)
    changed_signal = build_trend_signal_frame("price_only", changed_future)

    pd.testing.assert_series_equal(
        baseline_signal.loc[pd.Timestamp("2024-01-30")],
        changed_signal.loc[pd.Timestamp("2024-01-30")],
    )


def test_output_generation() -> None:
    """The harness writes all required aggregate comparison outputs."""
    output_dir = Path("outputs/test_trend_structure_outputs")

    summary = run_trend_structure_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert set(summary["structure_name"]) == set(TREND_STRUCTURES)
    for name in [
        "summary.csv",
        "participation_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_trend_structure_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_trend_structure_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_trend_structure_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_trend_structure_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Trend comparison does not mutate core signal or portfolio modules."""
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/portfolio/portfolio_tracker.py"),
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }

    run_trend_structure_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_trend_structure_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
