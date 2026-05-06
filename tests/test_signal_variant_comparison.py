"""Tests for fixed signal variant comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_signal_variant_comparison import VARIANT_NAMES, run_variant_comparison


class FakeLoader:
    """Deterministic in-memory loader for variant comparison tests."""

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
        return (self.risk_on if ticker == "URA" else self.risk_off).copy()


def _ohlcv_frame(start_close: float, daily_step: float) -> pd.DataFrame:
    periods = 470
    index = pd.date_range("2020-01-01", periods=periods, freq="D", name="date")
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


def _fake_loader() -> FakeLoader:
    return FakeLoader(
        risk_on=_ohlcv_frame(start_close=100.0, daily_step=0.08),
        risk_off=_ohlcv_frame(start_close=50.0, daily_step=0.01),
    )


def test_each_variant_runs_end_to_end() -> None:
    """Every fixed variant writes its required output files."""
    output_dir = Path("outputs/test_variant_each_runs")

    summary = run_variant_comparison(output_dir=output_dir, data_loader=_fake_loader())

    assert set(summary["variant_name"]) == set(VARIANT_NAMES)
    required = {
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
    }
    for variant_name in VARIANT_NAMES:
        variant_dir = output_dir / variant_name
        assert required == {
            path.name for path in variant_dir.iterdir() if path.is_file()
        }


def test_summary_csv_is_created() -> None:
    """The aggregate comparison summary is written."""
    output_dir = Path("outputs/test_variant_summary")

    run_variant_comparison(output_dir=output_dir, data_loader=_fake_loader())

    summary = pd.read_csv(output_dir / "summary.csv")
    assert list(summary["variant_name"]) == list(VARIANT_NAMES)
    assert (output_dir / "equity_curve_comparison.png").exists()


def test_variants_do_not_modify_baseline_signal_engine() -> None:
    """The comparison harness leaves signal_engine.py unchanged."""
    signal_engine_path = (
        Path("src") / "sentinel_constellation" / "signals" / "signal_engine.py"
    )
    before = hashlib.sha256(signal_engine_path.read_bytes()).hexdigest()

    run_variant_comparison(
        output_dir=Path("outputs/test_variant_signal_engine_unchanged"),
        data_loader=_fake_loader(),
    )

    after = hashlib.sha256(signal_engine_path.read_bytes()).hexdigest()
    assert before == after


def test_no_same_bar_execution() -> None:
    """All variant execution plans preserve next-bar timing."""
    output_dir = Path("outputs/test_variant_no_same_bar")

    run_variant_comparison(output_dir=output_dir, data_loader=_fake_loader())

    for variant_name in VARIANT_NAMES:
        plan = pd.read_csv(
            output_dir / variant_name / "execution_plan.csv",
            parse_dates=["decision_timestamp", "execution_timestamp"],
        )
        assert (plan["execution_timestamp"] > plan["decision_timestamp"]).all()


def test_deterministic_repeatability() -> None:
    """Repeated variant runs produce identical summaries."""
    first_dir = Path("outputs/test_variant_repeatability_first")
    second_dir = Path("outputs/test_variant_repeatability_second")

    first = run_variant_comparison(output_dir=first_dir, data_loader=_fake_loader())
    second = run_variant_comparison(output_dir=second_dir, data_loader=_fake_loader())

    pd.testing.assert_frame_equal(first, second)
    first_csv = pd.read_csv(first_dir / "summary.csv")
    second_csv = pd.read_csv(second_dir / "summary.csv")
    pd.testing.assert_frame_equal(first_csv, second_csv)
