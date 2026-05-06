"""Tests for point-in-time regime signal generation."""

from __future__ import annotations

import pandas as pd
import pytest

from sentinel_constellation.signals.signal_engine import (
    SignalEngine,
    SignalValidationError,
)


def _indicator_frame(
    *,
    close: float = 110.0,
    momentum_3m: float = 0.05,
    momentum_6m: float = 0.10,
    sma_200: float = 100.0,
    sma_200_slope: float = 0.01,
    rolling_drawdown: float = -0.03,
    periods: int = 220,
) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=periods, freq="D", name="date")
    return pd.DataFrame(
        {
            "close": close,
            "momentum_3m": momentum_3m,
            "momentum_6m": momentum_6m,
            "sma_200": sma_200,
            "sma_200_slope": sma_200_slope,
            "rolling_drawdown": rolling_drawdown,
        },
        index=index,
    )


def test_bullish_classification() -> None:
    """Positive momentum, uptrend, and normal drawdown classify as bullish."""
    engine = SignalEngine()

    signals = engine.generate_signals(_indicator_frame())

    assert signals[-1].regime_state == "bullish"
    assert signals[-1].momentum_score == 2
    assert signals[-1].trend_state == "uptrend"
    assert signals[-1].drawdown_state == "normal"


def test_bearish_classification() -> None:
    """Negative momentum with a downtrend classifies as bearish."""
    engine = SignalEngine()
    indicators = _indicator_frame(
        close=90.0,
        momentum_3m=-0.04,
        momentum_6m=-0.08,
        sma_200=100.0,
        sma_200_slope=-0.01,
    )

    signals = engine.generate_signals(indicators)

    assert signals[-1].regime_state == "bearish"
    assert signals[-1].momentum_score == -2
    assert signals[-1].trend_state == "downtrend"


def test_neutral_classification() -> None:
    """Conflicting momentum and mixed trend classify as neutral."""
    engine = SignalEngine()
    indicators = _indicator_frame(
        close=100.0,
        momentum_3m=0.03,
        momentum_6m=-0.02,
        sma_200=100.0,
        sma_200_slope=0.0,
    )

    signals = engine.generate_signals(indicators)

    assert signals[-1].regime_state == "neutral"
    assert signals[-1].momentum_score == 0
    assert signals[-1].trend_state == "mixed"


def test_trend_filter_blocks_bullish_regime() -> None:
    """Positive momentum alone is not enough when the trend filter fails."""
    engine = SignalEngine()
    indicators = _indicator_frame(
        close=95.0,
        momentum_3m=0.08,
        momentum_6m=0.12,
        sma_200=100.0,
        sma_200_slope=-0.01,
    )

    signals = engine.generate_signals(indicators)

    assert signals[-1].momentum_score == 2
    assert signals[-1].trend_state == "downtrend"
    assert signals[-1].regime_state == "neutral"


def test_drawdown_influence_overrides_bullish_inputs() -> None:
    """Severe drawdown classifies as bearish despite otherwise bullish inputs."""
    engine = SignalEngine()
    indicators = _indicator_frame(rolling_drawdown=-0.25)

    signals = engine.generate_signals(indicators)

    assert signals[-1].drawdown_state == "severe"
    assert signals[-1].regime_state == "bearish"


def test_no_lookahead_behavior() -> None:
    """Changing future indicator rows does not alter an earlier signal."""
    engine = SignalEngine()
    baseline = _indicator_frame(periods=230)
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[215]:, "momentum_3m"] = -0.50
    changed_future.loc[changed_future.index[215]:, "momentum_6m"] = -0.50
    changed_future.loc[changed_future.index[215]:, "rolling_drawdown"] = -0.40

    baseline_signals = engine.generate_signal_frame(baseline)
    changed_signals = engine.generate_signal_frame(changed_future)
    timestamp = baseline.index[200]

    pd.testing.assert_series_equal(
        baseline_signals.loc[timestamp],
        changed_signals.loc[timestamp],
    )


def test_missing_indicator_columns_are_rejected() -> None:
    """The signal layer fails clearly when indicator outputs are incomplete."""
    engine = SignalEngine()
    indicators = _indicator_frame().drop(columns=["sma_200_slope"])

    with pytest.raises(SignalValidationError, match="Missing required"):
        engine.generate_signals(indicators)


def test_unsorted_index_is_rejected() -> None:
    """Inputs must be sorted to preserve point-in-time semantics."""
    engine = SignalEngine()
    indicators = _indicator_frame().sort_index(ascending=False)

    with pytest.raises(SignalValidationError, match="sorted ascending"):
        engine.generate_signals(indicators)


def test_insufficient_history_is_rejected() -> None:
    """The signal engine requires enough rows for long-window indicators."""
    engine = SignalEngine()

    with pytest.raises(SignalValidationError, match="Insufficient history"):
        engine.generate_signals(_indicator_frame(periods=199))


def test_nan_heavy_inputs_are_rejected() -> None:
    """NaN-heavy indicator columns fail validation before classification."""
    engine = SignalEngine(max_nan_fraction=0.01)
    indicators = _indicator_frame()
    indicators.loc[indicators.index[:10], "momentum_3m"] = pd.NA

    with pytest.raises(SignalValidationError, match="NaN-heavy"):
        engine.generate_signals(indicators)
