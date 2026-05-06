"""Tests for walk-forward validation harness."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_signal_variant_comparison import VARIANT_NAMES
from run_walkforward_validation import (
    generate_rolling_windows,
    run_walkforward_validation,
)


class FakeLoader:
    """Deterministic in-memory loader for walk-forward tests."""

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
    periods = 1_900
    index = pd.date_range("2018-01-01", periods=periods, freq="D", name="date")
    seasonal = pd.Series(
        [((position % 180) - 90) * 0.02 for position in range(periods)],
        index=index,
    )
    close = pd.Series(
        [start_close + daily_step * position for position in range(periods)],
        index=index,
    ) + seasonal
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
        risk_on=_ohlcv_frame(start_close=100.0, daily_step=0.06),
        risk_off=_ohlcv_frame(start_close=50.0, daily_step=0.01),
    )


def test_rolling_window_generation() -> None:
    """Rolling windows use two train years followed by one test year."""
    dates = pd.date_range("2018-01-01", "2022-12-31", freq="D")

    windows = generate_rolling_windows(dates)

    assert len(windows) == 3
    assert windows[0]["train_start"] == pd.Timestamp("2018-01-01")
    assert windows[0]["train_end"] == pd.Timestamp("2019-12-31")
    assert windows[0]["test_start"] == pd.Timestamp("2020-01-01")
    assert windows[0]["test_end"] == pd.Timestamp("2020-12-31")
    assert windows[1]["test_start"] == pd.Timestamp("2021-01-01")


def test_output_creation() -> None:
    """Walk-forward validation writes required aggregate outputs."""
    output_dir = Path("outputs/test_walkforward_output_creation")

    result = run_walkforward_validation(
        output_dir=output_dir,
        data_loader=_fake_loader(),
    )

    assert set(result) == {
        "walkforward_summary",
        "rolling_metrics",
        "variant_stability",
    }
    for name in [
        "walkforward_summary.csv",
        "rolling_metrics.csv",
        "variant_stability.csv",
        "walkforward_equity_curves.png",
    ]:
        assert (output_dir / name).exists()
    assert set(result["walkforward_summary"]["variant_name"]) == set(VARIANT_NAMES)


def test_deterministic_repeatability() -> None:
    """Repeated runs with identical data produce identical aggregate outputs."""
    first = run_walkforward_validation(
        output_dir=Path("outputs/test_walkforward_repeatability_first"),
        data_loader=_fake_loader(),
    )
    second = run_walkforward_validation(
        output_dir=Path("outputs/test_walkforward_repeatability_second"),
        data_loader=_fake_loader(),
    )

    for key in ["walkforward_summary", "rolling_metrics", "variant_stability"]:
        pd.testing.assert_frame_equal(first[key], second[key])


def test_no_future_leakage() -> None:
    """Execution plans stay inside test windows and execute after decisions."""
    output_dir = Path("outputs/test_walkforward_no_future_leakage")
    summary = run_walkforward_validation(
        output_dir=output_dir,
        data_loader=_fake_loader(),
    )["walkforward_summary"]

    for _, row in summary.iterrows():
        plan = pd.read_csv(
            output_dir / row["window"] / row["variant_name"] / "execution_plan.csv",
            parse_dates=["decision_timestamp", "execution_timestamp"],
        )
        assert (plan["execution_timestamp"] > plan["decision_timestamp"]).all()
        assert plan["decision_timestamp"].min() >= pd.Timestamp(row["test_start"])
        assert plan["execution_timestamp"].max() <= pd.Timestamp(row["test_end"])


def test_proper_chronological_ordering() -> None:
    """Train and test windows are ordered without overlap or reversal."""
    summary = run_walkforward_validation(
        output_dir=Path("outputs/test_walkforward_chronological_ordering"),
        data_loader=_fake_loader(),
    )["walkforward_summary"]
    windows = summary.drop_duplicates("window")

    previous_test_end: pd.Timestamp | None = None
    for _, row in windows.iterrows():
        train_start = pd.Timestamp(row["train_start"])
        train_end = pd.Timestamp(row["train_end"])
        test_start = pd.Timestamp(row["test_start"])
        test_end = pd.Timestamp(row["test_end"])
        assert train_start < train_end < test_start < test_end
        if previous_test_end is not None:
            assert test_start > previous_test_end
        previous_test_end = test_end
