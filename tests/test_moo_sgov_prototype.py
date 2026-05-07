"""Tests for the MOO/SGOV allocator prototype."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_moo_sgov_outputs import analyze_moo_sgov_outputs
from run_moo_sgov_backtest import run_moo_sgov_backtest


class FakeLoader:
    """Deterministic in-memory loader for MOO/SGOV tests."""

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
        return (self.risk_on if ticker == "MOO" else self.risk_off).copy()


def _ohlcv_frame(start_close: float, daily_step: float) -> pd.DataFrame:
    periods = 500
    index = pd.date_range("2020-01-01", periods=periods, freq="D", name="date")
    cycle = pd.Series(
        [((position % 120) - 60) * 0.04 for position in range(periods)],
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


def _fake_loader() -> FakeLoader:
    return FakeLoader(
        risk_on=_ohlcv_frame(start_close=100.0, daily_step=0.07),
        risk_off=_ohlcv_frame(start_close=50.0, daily_step=0.01),
    )


def test_successful_end_to_end_run() -> None:
    """The MOO/SGOV prototype writes all required outputs."""
    output_dir = Path("outputs/test_moo_sgov_end_to_end")

    result = run_moo_sgov_backtest(output_dir=output_dir, data_loader=_fake_loader())

    assert result["portfolio_ledger"].empty is False
    for name in [
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
        "validation_report.md",
        "signal_diagnostics.md",
        "benchmark_report.md",
    ]:
        assert (output_dir / name).exists()


def test_benchmark_generation() -> None:
    """The MOO analyzer writes benchmark artifacts."""
    output_dir = Path("outputs/test_moo_sgov_benchmark_generation")
    run_moo_sgov_backtest(
        output_dir=output_dir,
        data_loader=_fake_loader(),
        generate_reports=False,
    )

    analyze_moo_sgov_outputs(output_dir)

    comparison = pd.read_csv(output_dir / "benchmark_comparison.csv")
    assert "buy_and_hold_MOO" in set(comparison["strategy_name"])
    assert "static_60_40_MOO_SGOV" in set(comparison["strategy_name"])
    assert (output_dir / "benchmark_equity_curves.png").exists()


def test_diagnostics_generation() -> None:
    """The MOO analyzer writes diagnostics artifacts."""
    output_dir = Path("outputs/test_moo_sgov_diagnostics_generation")
    run_moo_sgov_backtest(
        output_dir=output_dir,
        data_loader=_fake_loader(),
        generate_reports=False,
    )

    analyze_moo_sgov_outputs(output_dir)

    assert (output_dir / "signal_diagnostics.md").exists()
    assert (output_dir / "regime_timeline.png").exists()
    assert (output_dir / "rolling_drawdown.png").exists()


def test_no_lookahead_execution() -> None:
    """MOO/SGOV execution plans preserve next-bar timing."""
    output_dir = Path("outputs/test_moo_sgov_no_lookahead")
    run_moo_sgov_backtest(output_dir=output_dir, data_loader=_fake_loader())
    plan = pd.read_csv(
        output_dir / "execution_plan.csv",
        parse_dates=["decision_timestamp", "execution_timestamp"],
    )

    assert (plan["execution_timestamp"] > plan["decision_timestamp"]).all()


def test_deterministic_repeatability() -> None:
    """Repeated MOO/SGOV runs produce identical primary outputs."""
    first_dir = Path("outputs/test_moo_sgov_repeatability_first")
    second_dir = Path("outputs/test_moo_sgov_repeatability_second")

    first = run_moo_sgov_backtest(output_dir=first_dir, data_loader=_fake_loader())
    second = run_moo_sgov_backtest(output_dir=second_dir, data_loader=_fake_loader())

    assert first["metrics"] == second["metrics"]
    for key in [
        "portfolio_ledger",
        "execution_plan",
        "signal_frame",
        "exposure_frame",
        "pacing_frame",
    ]:
        pd.testing.assert_frame_equal(first[key], second[key])
