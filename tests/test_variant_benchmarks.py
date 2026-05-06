"""Tests for variant benchmark comparison reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_variant_benchmarks import (
    analyze_variant_benchmarks,
    build_benchmark_ledgers,
    file_hash,
)


def _write_variant_output(output_dir: Path, variant_name: str = "demo_variant") -> Path:
    variant_dir = output_dir / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", periods=4, freq="D", name="date")
    with (variant_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"total_return": 0.10}, handle)

    pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": [100.0, 102.0, 104.0, 108.0],
            "daily_return": [0.0, 0.02, 104.0 / 102.0 - 1.0, 108.0 / 104.0 - 1.0],
            "turnover": [0.0, 0.1, 0.0, 0.0],
        }
    ).to_csv(variant_dir / "portfolio_ledger.csv", index=False)

    pd.DataFrame(
        {
            "decision_timestamp": dates - pd.Timedelta(days=1),
            "execution_timestamp": dates,
            "risk_on_open": [100.0, 110.0, 121.0, 133.1],
            "risk_off_open": [100.0, 101.0, 102.01, 103.0301],
            "execution_target_exposure": [0.5, 0.5, 0.5, 0.5],
            "risk_off_target_exposure": [0.5, 0.5, 0.5, 0.5],
            "action": ["hold"] * 4,
        }
    ).to_csv(variant_dir / "execution_plan.csv", index=False)
    return variant_dir


def test_benchmark_file_creation() -> None:
    """Benchmark comparison writes CSV, markdown, and chart outputs."""
    output_dir = Path("outputs/test_benchmark_file_creation")
    _write_variant_output(output_dir)

    comparison = analyze_variant_benchmarks(output_dir)

    assert comparison.empty is False
    assert (output_dir / "benchmark_comparison.csv").exists()
    assert (output_dir / "benchmark_report.md").exists()
    assert (output_dir / "benchmark_equity_curves.png").exists()


def test_buy_and_hold_calculation_correctness() -> None:
    """Buy-and-hold URA follows the recorded risk-on price series."""
    variant_dir = _write_variant_output(Path("outputs/test_benchmark_buy_hold"))
    ledger = pd.read_csv(variant_dir / "portfolio_ledger.csv", parse_dates=["date"])
    ledger = ledger.set_index("date")
    execution = pd.read_csv(
        variant_dir / "execution_plan.csv",
        parse_dates=["decision_timestamp", "execution_timestamp"],
    )

    benchmarks = build_benchmark_ledgers(
        execution_plan=execution,
        variant_ledger=ledger,
        initial_value=100.0,
    )

    ura = benchmarks["buy_and_hold_URA"]
    assert ura["portfolio_value"].iloc[-1] == pytest.approx(133.1)
    assert ura["daily_return"].iloc[1] == pytest.approx(0.10)


def test_static_allocation_calculation_correctness() -> None:
    """Static 50/50 benchmark blends risk-on and risk-off returns daily."""
    variant_dir = _write_variant_output(Path("outputs/test_benchmark_static"))
    ledger = pd.read_csv(variant_dir / "portfolio_ledger.csv", parse_dates=["date"])
    ledger = ledger.set_index("date")
    execution = pd.read_csv(
        variant_dir / "execution_plan.csv",
        parse_dates=["decision_timestamp", "execution_timestamp"],
    )

    benchmarks = build_benchmark_ledgers(
        execution_plan=execution,
        variant_ledger=ledger,
        initial_value=100.0,
    )

    static = benchmarks["static_50_50_URA_SGOV"]
    assert static["daily_return"].iloc[1] == pytest.approx(0.055)
    assert static["portfolio_value"].iloc[1] == pytest.approx(105.5)


def test_same_date_alignment() -> None:
    """Benchmarks align to variant ledger dates, not extra execution dates."""
    variant_dir = _write_variant_output(Path("outputs/test_benchmark_alignment"))
    ledger = pd.read_csv(variant_dir / "portfolio_ledger.csv", parse_dates=["date"])
    ledger = ledger.set_index("date").iloc[1:]
    execution = pd.read_csv(
        variant_dir / "execution_plan.csv",
        parse_dates=["decision_timestamp", "execution_timestamp"],
    )

    benchmarks = build_benchmark_ledgers(
        execution_plan=execution,
        variant_ledger=ledger,
        initial_value=100.0,
    )

    assert benchmarks["buy_and_hold_URA"].index.equals(ledger.index)


def test_no_strategy_files_modified() -> None:
    """Benchmark reporting does not mutate strategy or pipeline files."""
    output_dir = Path("outputs/test_benchmark_no_strategy_modification")
    _write_variant_output(output_dir)
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/exposure/exposure_engine.py"),
        Path("src/sentinel_constellation/pacing/pacing_engine.py"),
        Path("src/sentinel_constellation/execution/execution_engine.py"),
    ]
    before = {path: file_hash(path) for path in tracked_files}

    analyze_variant_benchmarks(output_dir)

    after = {path: file_hash(path) for path in tracked_files}
    assert before == after
