"""Tests for target-weight portfolio accounting."""

from __future__ import annotations

import pandas as pd
import pytest

from sentinel_constellation.portfolio import PortfolioTracker, PortfolioValidationError


def _ohlcv_frame(close_prices: list[float]) -> pd.DataFrame:
    index = pd.date_range(
        "2024-01-01",
        periods=len(close_prices),
        freq="D",
        name="date",
    )
    return pd.DataFrame(
        {
            "open": close_prices,
            "high": [price + 1.0 for price in close_prices],
            "low": [price - 1.0 for price in close_prices],
            "close": close_prices,
            "adj_close": close_prices,
            "volume": [1000] * len(close_prices),
        },
        index=index,
    )


def _execution_plan(
    execution_dates: list[str],
    risk_on_weights: list[float],
) -> pd.DataFrame:
    decision_index = pd.date_range(
        "2023-12-31",
        periods=len(execution_dates),
        freq="D",
        name="decision_timestamp",
    )
    return pd.DataFrame(
        {
            "execution_timestamp": pd.to_datetime(execution_dates),
            "risk_on_open": [1.0] * len(execution_dates),
            "risk_off_open": [1.0] * len(execution_dates),
            "execution_target_exposure": risk_on_weights,
            "risk_off_target_exposure": [1.0 - weight for weight in risk_on_weights],
            "action": ["hold"] * len(execution_dates),
        },
        index=decision_index,
    )


def test_initial_capital_behavior() -> None:
    """The first ledger row starts at initial_cash."""
    ledger = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=_ohlcv_frame([100.0, 101.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
        execution_plan=_execution_plan(["2024-01-02"], [0.50]),
    )

    assert ledger.iloc[0]["portfolio_value"] == 100_000.00
    assert ledger.iloc[0]["daily_return"] == 0.00


def test_weight_changes_only_on_execution_dates() -> None:
    """Target weights are applied only on execution timestamps."""
    ledger = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=_ohlcv_frame([100.0, 101.0, 102.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 100.0, 100.0]),
        execution_plan=_execution_plan(["2024-01-02"], [0.60]),
    )

    assert ledger.loc[pd.Timestamp("2024-01-01"), "risk_on_weight"] == 0.00
    assert ledger.loc[pd.Timestamp("2024-01-02"), "risk_on_weight"] == 0.60


def test_weights_carry_forward_between_execution_dates() -> None:
    """Weights remain unchanged between execution dates."""
    ledger = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=_ohlcv_frame([100.0, 101.0, 102.0, 103.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 100.0, 100.0, 100.0]),
        execution_plan=_execution_plan(["2024-01-02"], [0.40]),
    )

    assert ledger.loc[pd.Timestamp("2024-01-02"), "risk_on_weight"] == 0.40
    assert ledger.loc[pd.Timestamp("2024-01-03"), "risk_on_weight"] == 0.40
    assert ledger.loc[pd.Timestamp("2024-01-04"), "risk_on_weight"] == 0.40


def test_daily_return_calculation() -> None:
    """Daily return uses carried target weights and close-to-close returns."""
    ledger = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=_ohlcv_frame([100.0, 110.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
        execution_plan=_execution_plan(["2024-01-02"], [0.50]),
    )

    assert ledger.loc[pd.Timestamp("2024-01-02"), "daily_return"] == pytest.approx(
        0.05
    )
    assert ledger.loc[pd.Timestamp("2024-01-02"), "portfolio_value"] == pytest.approx(
        105_000.00
    )


def test_turnover_calculation() -> None:
    """Turnover is the absolute change in risk-on weight on execution dates."""
    ledger = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=_ohlcv_frame([100.0, 101.0, 102.0, 103.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 100.0, 100.0, 100.0]),
        execution_plan=_execution_plan(
            ["2024-01-02", "2024-01-04"],
            [0.30, 0.80],
        ),
    )

    assert ledger.loc[pd.Timestamp("2024-01-02"), "turnover"] == pytest.approx(0.30)
    assert ledger.loc[pd.Timestamp("2024-01-03"), "turnover"] == 0.00
    assert ledger.loc[pd.Timestamp("2024-01-04"), "turnover"] == pytest.approx(0.50)


def test_missing_close_column_error() -> None:
    """Both price inputs must include close prices."""
    risk_on = _ohlcv_frame([100.0, 101.0]).drop(columns=["close"])

    with pytest.raises(PortfolioValidationError, match="missing required"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=risk_on,
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
            execution_plan=_execution_plan(["2024-01-02"], [0.50]),
        )


def test_invalid_weights_error() -> None:
    """Execution plan weights must be bounded and sum to one."""
    plan = _execution_plan(["2024-01-02"], [1.20])

    with pytest.raises(PortfolioValidationError, match="within"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=_ohlcv_frame([100.0, 101.0]),
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
            execution_plan=plan,
        )

    plan = _execution_plan(["2024-01-02"], [0.40])
    plan.loc[plan.index[0], "risk_off_target_exposure"] = 0.40
    with pytest.raises(PortfolioValidationError, match="sum"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=_ohlcv_frame([100.0, 101.0]),
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
            execution_plan=plan,
        )


def test_missing_execution_timestamp_error() -> None:
    """Execution timestamps must exist in both price dataframes."""
    with pytest.raises(PortfolioValidationError, match="must exist"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=_ohlcv_frame([100.0, 101.0]),
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
            execution_plan=_execution_plan(["2024-01-03"], [0.50]),
        )


def test_no_lookahead_behavior() -> None:
    """Changing future prices does not alter an earlier ledger row."""
    risk_on = _ohlcv_frame([100.0, 101.0, 102.0, 103.0])
    changed_future = risk_on.copy()
    changed_future.loc[pd.Timestamp("2024-01-03"):, "close"] = 999.0
    risk_off = _ohlcv_frame([100.0, 100.0, 100.0, 100.0])
    plan = _execution_plan(["2024-01-02"], [0.50])

    baseline = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=plan,
    )
    changed = PortfolioTracker().build_ledger_frame(
        risk_on_ohlcv=changed_future,
        risk_off_ohlcv=risk_off,
        execution_plan=plan,
    )

    pd.testing.assert_series_equal(
        baseline.loc[pd.Timestamp("2024-01-02")],
        changed.loc[pd.Timestamp("2024-01-02")],
    )


def test_unsorted_and_duplicate_inputs_raise_errors() -> None:
    """Price and execution indexes must be sorted and duplicate-free."""
    risk_on = _ohlcv_frame([100.0, 101.0]).sort_index(ascending=False)
    with pytest.raises(PortfolioValidationError, match="sorted ascending"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=risk_on,
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
            execution_plan=_execution_plan(["2024-01-02"], [0.50]),
        )

    plan = _execution_plan(["2024-01-02", "2024-01-03"], [0.50, 0.60])
    plan.index = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")],
        name="decision_timestamp",
    )
    with pytest.raises(PortfolioValidationError, match="duplicate"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=_ohlcv_frame([100.0, 101.0, 102.0]),
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0, 100.0]),
            execution_plan=plan,
        )


def test_nan_close_price_error() -> None:
    """Close prices must be populated before accounting."""
    risk_on = _ohlcv_frame([100.0, 101.0])
    risk_on.loc[pd.Timestamp("2024-01-02"), "close"] = pd.NA

    with pytest.raises(PortfolioValidationError, match="close prices"):
        PortfolioTracker().build_ledger_frame(
            risk_on_ohlcv=risk_on,
            risk_off_ohlcv=_ohlcv_frame([100.0, 100.0]),
            execution_plan=_execution_plan(["2024-01-02"], [0.50]),
        )
