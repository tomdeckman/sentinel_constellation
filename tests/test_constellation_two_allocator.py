"""Tests for the two-allocator constellation prototype."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_constellation_two_allocator import (  # noqa: E402
    file_hash,
    run_constellation_two_allocator,
)


def _write_allocator_ledger(
    output_path: Path,
    *,
    start: str,
    values: list[float],
) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start, periods=len(values), freq="D", name="date")
    portfolio_value = pd.Series(values, index=dates, dtype="float64")
    ledger = pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": portfolio_value.to_numpy(),
            "daily_return": portfolio_value.pct_change().fillna(0.0).to_numpy(),
            "turnover": [0.0] * len(values),
        }
    )
    ledger.to_csv(output_path, index=False)
    return ledger.set_index("date")


def _write_test_ledgers(base_dir: Path) -> tuple[Path, Path]:
    ura_path = base_dir / "ura" / "portfolio_ledger.csv"
    moo_path = base_dir / "moo" / "portfolio_ledger.csv"
    _write_allocator_ledger(
        ura_path,
        start="2024-01-01",
        values=[100.0, 101.0, 103.0, 102.0, 104.0],
    )
    _write_allocator_ledger(
        moo_path,
        start="2024-01-03",
        values=[200.0, 204.0, 202.0, 206.0, 208.0],
    )
    return ura_path, moo_path


def test_overlapping_date_alignment() -> None:
    """Constellation construction uses only dates shared by both ledgers."""
    base_dir = Path("outputs/test_constellation_overlap")
    ura_path, moo_path = _write_test_ledgers(base_dir)

    result = run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=base_dir / "out",
    )

    ledger = result["constellation_ledger"]
    assert ledger.index.min() == pd.Timestamp("2024-01-03")
    assert ledger.index.max() == pd.Timestamp("2024-01-05")


def test_portfolio_weights_sum_to_one() -> None:
    """Daily allocator target weights stay fully invested and equal-weighted."""
    base_dir = Path("outputs/test_constellation_weights")
    ura_path, moo_path = _write_test_ledgers(base_dir)

    result = run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=base_dir / "out",
    )

    ledger = result["constellation_ledger"]
    weights = ledger["ura_allocator_weight"] + ledger["moo_allocator_weight"]
    assert weights.sub(1.0).abs().max() < 1e-12


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same ledgers produce identical artifacts."""
    base_dir = Path("outputs/test_constellation_repeatability")
    ura_path, moo_path = _write_test_ledgers(base_dir)

    first = run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=base_dir / "first",
    )
    second = run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=base_dir / "second",
    )

    assert first["metrics"] == second["metrics"]
    pd.testing.assert_frame_equal(
        first["constellation_ledger"],
        second["constellation_ledger"],
    )
    pd.testing.assert_frame_equal(
        first["benchmark_comparison"],
        second["benchmark_comparison"],
    )


def test_output_creation() -> None:
    """The prototype writes the required constellation output files."""
    base_dir = Path("outputs/test_constellation_output_creation")
    ura_path, moo_path = _write_test_ledgers(base_dir)
    output_dir = base_dir / "out"

    run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=output_dir,
    )

    for name in [
        "constellation_ledger.csv",
        "metrics.json",
        "benchmark_comparison.csv",
        "constellation_report.md",
        "equity_curve.png",
        "drawdown_curve.png",
    ]:
        assert (output_dir / name).exists()


def test_correlation_calculation() -> None:
    """Metrics include the correlation between aligned allocator returns."""
    base_dir = Path("outputs/test_constellation_correlation")
    ura_path, moo_path = _write_test_ledgers(base_dir)

    result = run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=base_dir / "out",
    )

    ura = pd.read_csv(ura_path, parse_dates=["date"]).set_index("date")
    moo = pd.read_csv(moo_path, parse_dates=["date"]).set_index("date")
    overlap = ura.index.intersection(moo.index).sort_values()
    expected = ura.loc[overlap, "daily_return"].corr(
        moo.loc[overlap, "daily_return"]
    )
    assert result["metrics"]["allocator_daily_return_correlation"] == pytest.approx(
        expected
    )


def test_no_individual_allocator_logic_modified() -> None:
    """Portfolio-level reporting does not mutate individual allocator code."""
    base_dir = Path("outputs/test_constellation_no_allocator_mutation")
    ura_path, moo_path = _write_test_ledgers(base_dir)
    tracked_files = [
        Path("run_ura_sgov_backtest.py"),
        Path("run_moo_sgov_backtest.py"),
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/exposure/exposure_engine.py"),
    ]
    before = {path: file_hash(path) for path in tracked_files}

    run_constellation_two_allocator(
        ura_ledger_path=ura_path,
        moo_ledger_path=moo_path,
        output_dir=base_dir / "out",
    )

    after = {path: file_hash(path) for path in tracked_files}
    assert before == after
