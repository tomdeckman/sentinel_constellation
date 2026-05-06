"""Tests for portfolio metrics calculations."""

from __future__ import annotations

from math import sqrt

import pandas as pd
import pytest

from sentinel_constellation.metrics import MetricsEngine, MetricsValidationError


def _ledger(
    values: list[float],
    returns: list[float],
    turnover: list[float] | None = None,
) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(values), freq="D", name="date")
    return pd.DataFrame(
        {
            "portfolio_value": values,
            "daily_return": returns,
            "turnover": turnover if turnover is not None else [0.0] * len(values),
        },
        index=index,
    )


def test_total_return() -> None:
    """Total return is final equity divided by initial equity minus one."""
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 110.0], [0.0, 0.10])
    )

    assert metrics.total_return == pytest.approx(0.10)


def test_cagr() -> None:
    """CAGR uses elapsed calendar time between first and last ledger rows."""
    ledger = _ledger([100.0, 121.0], [0.0, 0.21])
    ledger.index = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")],
        name="date",
    )

    metrics = MetricsEngine().calculate(ledger)

    years = 366 / 365.25
    assert metrics.cagr == pytest.approx((121.0 / 100.0) ** (1 / years) - 1)


def test_max_drawdown() -> None:
    """Max drawdown is the deepest peak-to-trough percentage loss."""
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 120.0, 90.0, 110.0], [0.0, 0.20, -0.25, 0.222222])
    )

    assert metrics.max_drawdown == pytest.approx(-0.25)


def test_volatility() -> None:
    """Volatility is sample daily return volatility annualized by sqrt(252)."""
    returns = [0.0, 0.01, -0.02, 0.03]
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 101.0, 98.98, 101.9494], returns)
    )

    assert metrics.volatility == pytest.approx(
        pd.Series(returns).std(ddof=1) * sqrt(252)
    )


def test_sharpe() -> None:
    """Sharpe uses annualized mean excess return over annualized volatility."""
    returns = [0.0, 0.01, -0.01, 0.02]
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 101.0, 99.99, 101.9898], returns)
    )
    volatility = pd.Series(returns).std(ddof=1) * sqrt(252)
    expected = pd.Series(returns).mean() * 252 / volatility

    assert metrics.sharpe_ratio == pytest.approx(expected)


def test_sortino() -> None:
    """Sortino uses downside deviation of negative excess returns."""
    returns = [0.0, 0.02, -0.01, -0.03]
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 102.0, 100.98, 97.9506], returns)
    )
    downside = pd.Series([value for value in returns if value < 0.0])
    expected = pd.Series(returns).mean() * 252 / (downside.std(ddof=1) * sqrt(252))

    assert metrics.sortino_ratio == pytest.approx(expected)


def test_ulcer_index() -> None:
    """Ulcer index is the square root of mean squared drawdowns."""
    values = [100.0, 120.0, 90.0, 110.0]
    drawdown = pd.Series(values) / pd.Series(values).cummax() - 1.0
    expected = sqrt(drawdown.pow(2).mean())

    metrics = MetricsEngine().calculate(
        _ledger(values, [0.0, 0.20, -0.25, 0.222222])
    )

    assert metrics.ulcer_index == pytest.approx(expected)


def test_turnover_metrics() -> None:
    """Turnover metrics sum and average the ledger turnover column."""
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 101.0, 102.0], [0.0, 0.01, 0.0099], [0.0, 0.30, 0.10])
    )

    assert metrics.total_turnover == pytest.approx(0.40)
    assert metrics.average_daily_turnover == pytest.approx(0.40 / 3)


def test_time_underwater() -> None:
    """Time underwater is the percentage of rows below prior equity peaks."""
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 120.0, 90.0, 110.0], [0.0, 0.20, -0.25, 0.222222])
    )

    assert metrics.time_underwater_pct == pytest.approx(0.50)


def test_best_and_worst_day() -> None:
    """Best and worst day come from the daily return column."""
    metrics = MetricsEngine().calculate(
        _ledger([100.0, 102.0, 99.0], [0.0, 0.02, -0.029411])
    )

    assert metrics.best_day == pytest.approx(0.02)
    assert metrics.worst_day == pytest.approx(-0.029411)


def test_accepts_date_column_when_index_is_not_datetime() -> None:
    """A date column can define the ledger timestamps."""
    ledger = _ledger([100.0, 101.0], [0.0, 0.01]).reset_index()

    metrics = MetricsEngine().calculate(ledger)

    assert metrics.total_return == pytest.approx(0.01)


def test_invalid_input_errors() -> None:
    """Validation catches malformed portfolio ledgers."""
    with pytest.raises(MetricsValidationError, match="at least two"):
        MetricsEngine().calculate(_ledger([100.0], [0.0]))

    with pytest.raises(MetricsValidationError, match="missing required"):
        MetricsEngine().calculate(
            _ledger([100.0, 101.0], [0.0, 0.01]).drop(columns=["turnover"])
        )

    with pytest.raises(MetricsValidationError, match="positive"):
        MetricsEngine().calculate(_ledger([100.0, 0.0], [0.0, -1.0]))

    bad_returns = _ledger([100.0, 101.0], [0.0, 0.01])
    bad_returns.loc[bad_returns.index[-1], "daily_return"] = pd.NA
    with pytest.raises(MetricsValidationError, match="Daily returns"):
        MetricsEngine().calculate(bad_returns)

    unsorted = _ledger([100.0, 101.0], [0.0, 0.01]).sort_index(ascending=False)
    with pytest.raises(MetricsValidationError, match="sorted ascending"):
        MetricsEngine().calculate(unsorted)

    duplicate = _ledger([100.0, 101.0], [0.0, 0.01])
    duplicate.index = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")],
        name="date",
    )
    with pytest.raises(MetricsValidationError, match="duplicate"):
        MetricsEngine().calculate(duplicate)
