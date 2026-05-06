"""Tests for URA/SGOV behavioral validation reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_ura_sgov_outputs import ValidationReportError, analyze_outputs


def _write_valid_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", periods=5, freq="D", name="date")
    decision_dates = pd.date_range(
        "2024-01-01",
        periods=3,
        freq="D",
        name="decision_timestamp",
    )
    metrics = {
        "total_return": 0.04,
        "max_drawdown": -0.01,
        "sharpe_ratio": 1.25,
        "sortino_ratio": 1.80,
        "total_turnover": 0.60,
        "average_daily_turnover": 0.12,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle)

    pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": [100000, 101000, 100500, 102000, 104000],
            "risk_on_weight": [0.0, 0.5, 0.5, 1.0, 1.0],
            "risk_off_weight": [1.0, 0.5, 0.5, 0.0, 0.0],
            "daily_return": [0.0, 0.01, -0.00495, 0.01493, 0.01961],
            "turnover": [0.0, 0.5, 0.0, 0.5, 0.0],
        }
    ).to_csv(output_dir / "portfolio_ledger.csv", index=False)

    pd.DataFrame(
        {
            "decision_timestamp": decision_dates,
            "execution_timestamp": decision_dates + pd.Timedelta(days=1),
            "risk_on_open": [10.0, 11.0, 12.0],
            "risk_off_open": [20.0, 20.1, 20.2],
            "execution_target_exposure": [0.5, 0.5, 1.0],
            "risk_off_target_exposure": [0.5, 0.5, 0.0],
            "action": ["hold", "hold", "increase_risk_on"],
        }
    ).to_csv(output_dir / "execution_plan.csv", index=False)

    pd.DataFrame(
        {
            "date": dates[:4],
            "regime_state": ["neutral", "neutral", "bullish", "bearish"],
            "momentum_score": [0, 0, 2, -2],
            "trend_state": ["mixed", "mixed", "uptrend", "downtrend"],
            "drawdown_state": ["normal", "normal", "normal", "severe"],
        }
    ).to_csv(output_dir / "signal_frame.csv", index=False)

    pd.DataFrame(
        {
            "date": dates[:4],
            "regime_state": ["neutral", "neutral", "bullish", "bearish"],
            "raw_target_exposure": [0.5, 0.5, 1.0, 0.0],
            "drawdown_cap": [1.0, 1.0, 1.0, 0.25],
            "final_target_exposure": [0.5, 0.5, 1.0, 0.0],
            "reason": ["fixture"] * 4,
        }
    ).to_csv(output_dir / "exposure_frame.csv", index=False)

    pd.DataFrame(
        {
            "date": dates[:4],
            "prior_execution_exposure": [0.0, 0.5, 0.5, 1.0],
            "final_target_exposure": [0.5, 0.5, 1.0, 0.0],
            "execution_target_exposure": [0.5, 0.5, 1.0, 0.0],
            "max_step": [0.5, 0.5, 0.5, 1.0],
            "pacing_action": ["direct", "hold", "direct", "direct"],
            "reason": ["fixture"] * 4,
        }
    ).to_csv(output_dir / "pacing_frame.csv", index=False)


def test_report_file_creation() -> None:
    """The analyzer writes a markdown validation report."""
    output_dir = Path("outputs/test_report_file_creation")
    _write_valid_outputs(output_dir)

    report_path = analyze_outputs(output_dir)

    assert report_path.exists()
    assert "Behavioral Validation Report" in report_path.read_text(encoding="utf-8")


def test_chart_file_creation() -> None:
    """The analyzer writes all required chart files."""
    output_dir = Path("outputs/test_chart_file_creation")
    _write_valid_outputs(output_dir)

    analyze_outputs(output_dir)

    for name in [
        "exposure_history.png",
        "drawdown_curve.png",
        "turnover_history.png",
        "regime_distribution.png",
    ]:
        assert (output_dir / name).exists()


def test_validation_catches_invalid_exposure() -> None:
    """Exposure values outside 0.00 to 1.00 fail validation."""
    output_dir = Path("outputs/test_validation_catches_invalid_exposure")
    _write_valid_outputs(output_dir)
    exposure = pd.read_csv(output_dir / "exposure_frame.csv")
    exposure.loc[0, "final_target_exposure"] = 1.25
    exposure.to_csv(output_dir / "exposure_frame.csv", index=False)

    with pytest.raises(ValidationReportError, match="outside"):
        analyze_outputs(output_dir)


def test_validation_catches_same_bar_execution() -> None:
    """Same-bar execution fails validation."""
    output_dir = Path("outputs/test_validation_catches_same_bar_execution")
    _write_valid_outputs(output_dir)
    execution = pd.read_csv(output_dir / "execution_plan.csv")
    execution.loc[0, "execution_timestamp"] = execution.loc[0, "decision_timestamp"]
    execution.to_csv(output_dir / "execution_plan.csv", index=False)

    with pytest.raises(ValidationReportError, match="Same-bar"):
        analyze_outputs(output_dir)


def test_validation_catches_invalid_weight_sums() -> None:
    """Portfolio weights must sum to one."""
    output_dir = Path("outputs/test_validation_catches_invalid_weight_sums")
    _write_valid_outputs(output_dir)
    ledger = pd.read_csv(output_dir / "portfolio_ledger.csv")
    ledger.loc[0, "risk_off_weight"] = 0.75
    ledger.to_csv(output_dir / "portfolio_ledger.csv", index=False)

    with pytest.raises(ValidationReportError, match="sum"):
        analyze_outputs(output_dir)
