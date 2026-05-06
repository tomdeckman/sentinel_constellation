"""Tests for next-bar-open execution planning."""

from __future__ import annotations

import pandas as pd
import pytest

from sentinel_constellation.execution import ExecutionEngine, ExecutionValidationError


def _ohlcv_frame(open_prices: list[float]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(open_prices), freq="D", name="date")
    return pd.DataFrame(
        {
            "open": open_prices,
            "high": [price + 1.0 for price in open_prices],
            "low": [price - 1.0 for price in open_prices],
            "close": [price + 0.5 for price in open_prices],
            "adj_close": [price + 0.4 for price in open_prices],
            "volume": [1000] * len(open_prices),
        },
        index=index,
    )


def _pacing_frame(values: list[float]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(values), freq="D", name="date")
    return pd.DataFrame({"execution_target_exposure": values}, index=index)


def test_next_bar_timing() -> None:
    """A decision at T plans execution for the next available bar."""
    plan = ExecutionEngine().generate_plan(
        risk_on_ohlcv=_ohlcv_frame([10.0, 11.0, 12.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 101.0, 102.0]),
        pacing=_pacing_frame([0.40, 0.50]),
    )[0]

    assert plan.decision_timestamp == pd.Timestamp("2024-01-01")
    assert plan.execution_timestamp == pd.Timestamp("2024-01-02")
    assert plan.risk_on_open == 11.0
    assert plan.risk_off_open == 101.0


def test_no_same_bar_execution() -> None:
    """Execution open prices come from T+1, never the decision bar."""
    plan = ExecutionEngine().generate_plan(
        risk_on_ohlcv=_ohlcv_frame([10.0, 99.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 199.0]),
        pacing=_pacing_frame([0.25]),
    )[0]

    assert plan.execution_timestamp != plan.decision_timestamp
    assert plan.risk_on_open == 99.0
    assert plan.risk_off_open == 199.0


def test_final_row_drop_behavior() -> None:
    """The final decision row is dropped when no next bar exists."""
    plans = ExecutionEngine().generate_plan(
        risk_on_ohlcv=_ohlcv_frame([10.0, 11.0, 12.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 101.0, 102.0]),
        pacing=_pacing_frame([0.30, 0.40, 0.50]),
    )

    assert len(plans) == 2
    assert plans[-1].decision_timestamp == pd.Timestamp("2024-01-02")
    assert plans[-1].execution_timestamp == pd.Timestamp("2024-01-03")


def test_risk_off_exposure_complement() -> None:
    """Risk-off target exposure is always the complement of risk-on exposure."""
    plan = ExecutionEngine().generate_plan(
        risk_on_ohlcv=_ohlcv_frame([10.0, 11.0]),
        risk_off_ohlcv=_ohlcv_frame([100.0, 101.0]),
        pacing=_pacing_frame([0.35]),
    )[0]

    assert plan.execution_target_exposure == 0.35
    assert plan.risk_off_target_exposure == pytest.approx(0.65)


def test_missing_open_column_error() -> None:
    """Normalized OHLCV inputs must include open prices."""
    risk_on = _ohlcv_frame([10.0, 11.0]).drop(columns=["open"])

    with pytest.raises(ExecutionValidationError, match="missing required"):
        ExecutionEngine().generate_plan(
            risk_on_ohlcv=risk_on,
            risk_off_ohlcv=_ohlcv_frame([100.0, 101.0]),
            pacing=_pacing_frame([0.50]),
        )


def test_unsorted_index_error() -> None:
    """OHLCV and pacing indexes must be sorted ascending."""
    risk_on = _ohlcv_frame([10.0, 11.0]).sort_index(ascending=False)

    with pytest.raises(ExecutionValidationError, match="sorted ascending"):
        ExecutionEngine().generate_plan(
            risk_on_ohlcv=risk_on,
            risk_off_ohlcv=_ohlcv_frame([100.0, 101.0]),
            pacing=_pacing_frame([0.50]),
        )


def test_duplicate_timestamp_error() -> None:
    """Duplicate timestamps are rejected before planning."""
    risk_off = _ohlcv_frame([100.0, 101.0])
    risk_off.index = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")],
        name="date",
    )

    with pytest.raises(ExecutionValidationError, match="duplicate"):
        ExecutionEngine().generate_plan(
            risk_on_ohlcv=_ohlcv_frame([10.0, 11.0]),
            risk_off_ohlcv=risk_off,
            pacing=_pacing_frame([0.50]),
        )


def test_nan_open_price_error() -> None:
    """Open prices must be populated for next-bar planning."""
    risk_on = _ohlcv_frame([10.0, 11.0])
    risk_on.loc[pd.Timestamp("2024-01-02"), "open"] = pd.NA

    with pytest.raises(ExecutionValidationError, match="open prices"):
        ExecutionEngine().generate_plan(
            risk_on_ohlcv=risk_on,
            risk_off_ohlcv=_ohlcv_frame([100.0, 101.0]),
            pacing=_pacing_frame([0.50]),
        )


def test_missing_execution_date_error() -> None:
    """Both assets must have prices on the planned execution date."""
    risk_off = _ohlcv_frame([100.0, 101.0, 102.0]).drop(
        index=pd.Timestamp("2024-01-02")
    )

    with pytest.raises(ExecutionValidationError, match="missing required"):
        ExecutionEngine().generate_plan(
            risk_on_ohlcv=_ohlcv_frame([10.0, 11.0, 12.0]),
            risk_off_ohlcv=risk_off,
            pacing=_pacing_frame([0.50]),
        )


def test_invalid_exposure_value_error() -> None:
    """Pacing exposure values must be bounded."""
    with pytest.raises(ExecutionValidationError, match="between"):
        ExecutionEngine().generate_plan(
            risk_on_ohlcv=_ohlcv_frame([10.0, 11.0]),
            risk_off_ohlcv=_ohlcv_frame([100.0, 101.0]),
            pacing=_pacing_frame([1.20]),
        )


def test_no_lookahead_behavior() -> None:
    """Changing future opens does not alter an earlier execution plan."""
    risk_on = _ohlcv_frame([10.0, 11.0, 12.0, 13.0])
    changed_future = risk_on.copy()
    changed_future.loc[pd.Timestamp("2024-01-03"):, "open"] = 999.0
    risk_off = _ohlcv_frame([100.0, 101.0, 102.0, 103.0])
    pacing = _pacing_frame([0.40, 0.50, 0.60])

    baseline_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        pacing=pacing,
    )
    changed_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=changed_future,
        risk_off_ohlcv=risk_off,
        pacing=pacing,
    )

    pd.testing.assert_series_equal(
        baseline_plan.loc[pd.Timestamp("2024-01-01")],
        changed_plan.loc[pd.Timestamp("2024-01-01")],
    )
