"""Integration tests for the URA/SGOV backtest runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_ura_sgov_backtest import BacktestRunnerError, run_backtest

MIN_WARMUP_DAYS = 200


class FakeLoader:
    """Deterministic in-memory data loader for runner tests."""

    def __init__(self, risk_on: pd.DataFrame, risk_off: pd.DataFrame) -> None:
        self.risk_on = risk_on
        self.risk_off = risk_off

    def fetch_ohlcv(
        self,
        ticker: str,
        *,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        del start, end
        data = self.risk_on if ticker == "URA" else self.risk_off
        return data.copy()


def _ohlcv_frame(
    *,
    start: str = "2020-01-01",
    periods: int = 460,
    start_close: float = 100.0,
    daily_step: float = 0.10,
) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="D", name="date")
    close = pd.Series(
        [
            start_close + daily_step * index_position
            for index_position in range(periods)
        ],
        index=index,
    )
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


def _fake_loader() -> FakeLoader:
    return FakeLoader(
        risk_on=_ohlcv_frame(start_close=100.0, daily_step=0.15),
        risk_off=_ohlcv_frame(start_close=50.0, daily_step=0.01),
    )


def _shorter_risk_off_loader() -> FakeLoader:
    return FakeLoader(
        risk_on=_ohlcv_frame(
            start="2020-01-01",
            periods=900,
            start_close=100.0,
            daily_step=0.12,
        ),
        risk_off=_ohlcv_frame(
            start="2021-01-01",
            periods=534,
            start_close=50.0,
            daily_step=0.01,
        ),
    )


def test_successful_end_to_end_run() -> None:
    """The runner produces all major in-memory pipeline outputs."""
    result = run_backtest(
        output_dir=Path("outputs/test_successful_end_to_end_run"),
        data_loader=_fake_loader(),
    )

    assert result["signal_frame"].empty is False
    assert result["exposure_frame"].empty is False
    assert result["pacing_frame"].empty is False
    assert result["execution_plan"].empty is False
    assert result["portfolio_ledger"].empty is False
    assert "total_return" in result["metrics"]


def test_output_file_creation() -> None:
    """The runner writes the required output artifacts."""
    output_dir = Path("outputs/test_output_file_creation")

    run_backtest(output_dir=output_dir, data_loader=_fake_loader())

    expected = {
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
    }
    assert expected == {path.name for path in output_dir.iterdir() if path.is_file()}


def test_no_lookahead_execution_timing() -> None:
    """Every execution timestamp occurs after its decision timestamp."""
    result = run_backtest(
        output_dir=Path("outputs/test_no_lookahead_execution_timing"),
        data_loader=_fake_loader(),
    )
    execution_plan = result["execution_plan"]

    assert (
        execution_plan["execution_timestamp"]
        > pd.Series(execution_plan.index, index=execution_plan.index)
    ).all()


def test_empty_data_handling() -> None:
    """Empty downloaded data fails validation clearly."""
    empty = pd.DataFrame(
        columns=["open", "high", "low", "close", "adj_close", "volume"],
        index=pd.DatetimeIndex([], name="date"),
    )

    with pytest.raises(BacktestRunnerError, match="empty"):
        run_backtest(
            output_dir=Path("outputs/test_empty_data_handling"),
            data_loader=FakeLoader(empty, empty),
        )


def test_deterministic_repeatability() -> None:
    """Repeated runs with identical inputs produce identical tabular outputs."""
    first_dir = Path("outputs/test_deterministic_repeatability_first")
    second_dir = Path("outputs/test_deterministic_repeatability_second")

    first = run_backtest(output_dir=first_dir, data_loader=_fake_loader())
    second = run_backtest(output_dir=second_dir, data_loader=_fake_loader())

    assert first["metrics"] == second["metrics"]
    for key in [
        "portfolio_ledger",
        "execution_plan",
        "signal_frame",
        "exposure_frame",
        "pacing_frame",
    ]:
        pd.testing.assert_frame_equal(first[key], second[key])

    with (first_dir / "metrics.json").open(encoding="utf-8") as first_file:
        first_metrics = json.load(first_file)
    with (second_dir / "metrics.json").open(encoding="utf-8") as second_file:
        second_metrics = json.load(second_file)
    assert first_metrics == second_metrics


def test_cli_start_date_is_respected() -> None:
    """A cached full-range load is filtered to the requested start before warmup."""
    requested_start = pd.Timestamp("2020-03-01")

    result = run_backtest(
        start_date=str(requested_start.date()),
        output_dir=Path("outputs/test_cli_start_date_is_respected"),
        data_loader=_fake_loader(),
    )

    effective_first_signal = requested_start + pd.Timedelta(days=MIN_WARMUP_DAYS)
    assert result["signal_frame"].index.min() == effective_first_signal
    assert result["execution_plan"].index.min() >= effective_first_signal
    assert result["portfolio_ledger"].index.min() >= requested_start


def test_risk_on_risk_off_overlap_alignment() -> None:
    """Risk-on data is aligned to SGOV's shorter overlapping date range."""
    result = run_backtest(
        output_dir=Path("outputs/test_risk_on_risk_off_overlap_alignment"),
        data_loader=_shorter_risk_off_loader(),
    )

    first_overlap = pd.Timestamp("2021-01-01")
    effective_first_signal = first_overlap + pd.Timedelta(days=MIN_WARMUP_DAYS)
    assert result["signal_frame"].index.min() == effective_first_signal
    assert result["execution_plan"].index.min() >= effective_first_signal
    assert result["portfolio_ledger"].index.min() >= first_overlap


def test_sgov_shorter_history_does_not_cause_early_execution_failure() -> None:
    """A later start date avoids execution plans on unavailable SGOV dates."""
    result = run_backtest(
        start_date="2021-01-01",
        output_dir=Path("outputs/test_sgov_shorter_history"),
        data_loader=_shorter_risk_off_loader(),
    )

    execution_plan = result["execution_plan"]
    assert execution_plan.empty is False
    assert execution_plan["execution_timestamp"].min() >= pd.Timestamp("2021-01-01")


def test_no_output_rows_before_requested_or_effective_start() -> None:
    """Outputs never precede the requested/effective aligned start date."""
    result = run_backtest(
        start_date="2020-01-01",
        output_dir=Path("outputs/test_no_output_rows_before_effective_start"),
        data_loader=_shorter_risk_off_loader(),
    )

    effective_start = pd.Timestamp("2021-01-01")
    effective_first_signal = effective_start + pd.Timedelta(days=MIN_WARMUP_DAYS)
    assert result["signal_frame"].index.min() >= effective_first_signal
    assert result["exposure_frame"].index.min() >= effective_first_signal
    assert result["pacing_frame"].index.min() >= effective_first_signal
    assert result["execution_plan"].index.min() >= effective_first_signal
    assert result["portfolio_ledger"].index.min() >= effective_start
