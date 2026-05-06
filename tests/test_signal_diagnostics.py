"""Tests for signal behavior diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_signal_behavior import (
    SignalDiagnosticsError,
    _forward_returns_by_regime,
    _transition_matrix,
    analyze_signal_behavior,
)


def _write_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", periods=80, freq="D", name="date")
    regimes = ["bearish"] * 20 + ["neutral"] * 20 + ["bullish"] * 40
    exposure = [0.0] * 20 + [0.5] * 20 + [1.0] * 40
    portfolio_value = [100.0 + index for index in range(80)]
    daily_return = [0.0] + [
        portfolio_value[index] / portfolio_value[index - 1] - 1.0
        for index in range(1, 80)
    ]

    pd.DataFrame(
        {
            "date": dates,
            "regime_state": regimes,
            "momentum_score": [-2] * 20 + [0] * 20 + [2] * 40,
            "trend_state": ["downtrend"] * 20 + ["mixed"] * 20 + ["uptrend"] * 40,
            "drawdown_state": ["severe"] * 20 + ["normal"] * 60,
        }
    ).to_csv(output_dir / "signal_frame.csv", index=False)

    pd.DataFrame(
        {
            "date": dates,
            "regime_state": regimes,
            "raw_target_exposure": exposure,
            "drawdown_cap": [1.0] * 80,
            "final_target_exposure": exposure,
            "reason": ["fixture"] * 80,
        }
    ).to_csv(output_dir / "exposure_frame.csv", index=False)

    pd.DataFrame(
        {
            "date": dates,
            "prior_execution_exposure": [0.0] + exposure[:-1],
            "final_target_exposure": exposure,
            "execution_target_exposure": exposure,
            "max_step": [1.0] * 80,
            "pacing_action": ["hold"] * 80,
            "reason": ["fixture"] * 80,
        }
    ).to_csv(output_dir / "pacing_frame.csv", index=False)

    decision_dates = dates[:-1]
    pd.DataFrame(
        {
            "decision_timestamp": decision_dates,
            "execution_timestamp": decision_dates + pd.Timedelta(days=1),
            "risk_on_open": [1.0] * len(decision_dates),
            "risk_off_open": [1.0] * len(decision_dates),
            "execution_target_exposure": exposure[:-1],
            "risk_off_target_exposure": [1.0 - value for value in exposure[:-1]],
            "action": ["hold"] * len(decision_dates),
        }
    ).to_csv(output_dir / "execution_plan.csv", index=False)

    pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": portfolio_value,
            "risk_on_weight": exposure,
            "risk_off_weight": [1.0 - value for value in exposure],
            "risk_on_value": [
                value * weight
                for value, weight in zip(portfolio_value, exposure, strict=True)
            ],
            "risk_off_value": [
                value * (1.0 - weight)
                for value, weight in zip(portfolio_value, exposure, strict=True)
            ],
            "daily_return": daily_return,
            "turnover": [0.0] + [
                abs(exposure[index] - exposure[index - 1])
                for index in range(1, 80)
            ],
        }
    ).to_csv(output_dir / "portfolio_ledger.csv", index=False)


def test_report_generation() -> None:
    """Signal diagnostics report and charts are created."""
    output_dir = Path("outputs/test_signal_diagnostics_report_generation")
    _write_outputs(output_dir)

    report_path = analyze_signal_behavior(output_dir)

    assert report_path.exists()
    assert "Signal Diagnostics Report" in report_path.read_text(encoding="utf-8")
    for chart in [
        "regime_timeline.png",
        "exposure_timeline.png",
        "rolling_sharpe.png",
        "rolling_drawdown.png",
    ]:
        assert (output_dir / chart).exists()


def test_transition_matrix_correctness() -> None:
    """Transition matrix counts state changes in chronological order."""
    series = pd.Series(["bearish", "bearish", "neutral", "bullish", "neutral"])

    matrix = _transition_matrix(series)

    assert matrix.loc["bearish", "neutral"] == 1
    assert matrix.loc["neutral", "bullish"] == 1
    assert matrix.loc["bullish", "neutral"] == 1


def test_forward_return_alignment_correctness() -> None:
    """Forward returns use future portfolio value aligned to today's regime."""
    dates = pd.date_range("2024-01-01", periods=7, freq="D", name="date")
    signal = pd.DataFrame(
        {
            "regime_state": [
                "bullish",
                "neutral",
                "bearish",
                "bullish",
                "neutral",
                "bearish",
                "bullish",
            ]
        },
        index=dates,
    )
    portfolio = pd.DataFrame(
        {"portfolio_value": [100.0, 101.0, 102.0, 104.0, 108.0, 109.0, 110.0]},
        index=dates,
    )

    result = _forward_returns_by_regime(signal, portfolio, horizons=(5,))

    assert result.loc["bullish", "forward_5d"] == pytest.approx(0.09)
    assert result.loc["neutral", "forward_5d"] == pytest.approx(110.0 / 101.0 - 1.0)


def test_no_lookahead_validation() -> None:
    """Execution timestamps must be after decision timestamps."""
    output_dir = Path("outputs/test_signal_diagnostics_no_lookahead")
    _write_outputs(output_dir)
    execution = pd.read_csv(output_dir / "execution_plan.csv")
    execution.loc[0, "execution_timestamp"] = execution.loc[0, "decision_timestamp"]
    execution.to_csv(output_dir / "execution_plan.csv", index=False)

    with pytest.raises(SignalDiagnosticsError, match="Future leakage"):
        analyze_signal_behavior(output_dir)
