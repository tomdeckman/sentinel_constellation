"""Tests for constellation failure decomposition diagnostics."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_constellation_failure_decomposition import (  # noqa: E402
    build_failure_decomposition,
    classify_underwater_cause,
    run_constellation_failure_decomposition,
)
from tests.test_trend_structure_comparison import FakeLoader  # noqa: E402


def _sample_inputs() -> dict[str, object]:
    index = pd.date_range("2024-01-01", periods=8, freq="D", name="date")
    returns = {
        "URA_SGOV": [0.0, -0.10, -0.05, 0.06, 0.04, 0.02, -0.01, 0.03],
        "USD_UUP": [0.0, -0.05, -0.04, 0.02, 0.03, 0.01, -0.02, 0.02],
    }
    weights = {"URA_SGOV": 0.50, "USD_UUP": 0.50}
    weighted_return = pd.Series(0.0, index=index)
    ledgers: dict[str, pd.DataFrame] = {}
    for name, values in returns.items():
        daily_return = pd.Series(values, index=index)
        weighted_return += daily_return * weights[name]
        ledgers[name] = pd.DataFrame(
            {
                "portfolio_value": 100_000.0 * (1.0 + daily_return).cumprod(),
                "daily_return": daily_return,
                "turnover": 0.0,
            },
            index=index,
        )
    constellation = pd.DataFrame(
        {
            "portfolio_value": 100_000.0 * (1.0 + weighted_return).cumprod(),
            "daily_return": weighted_return,
            "turnover": 0.0,
        },
        index=index,
    )
    signals = {
        name: pd.DataFrame({"trend_state": ["recovery_high"] * len(index)}, index=index)
        for name in returns
    }
    exposures = {
        name: pd.DataFrame({"final_target_exposure": [0.75] * len(index)}, index=index)
        for name in returns
    }
    pacing = {
        name: pd.DataFrame(
            {
                "final_target_exposure": [0.75] * len(index),
                "execution_target_exposure": [0.70] * len(index),
            },
            index=index,
        )
        for name in returns
    }
    roles = {"URA_SGOV": "diversifier", "USD_UUP": "return_engine"}
    return {
        "constellation": constellation,
        "ledgers": ledgers,
        "signals": signals,
        "exposures": exposures,
        "pacing": pacing,
        "weights": weights,
        "roles": roles,
    }


def test_attribution_consistency() -> None:
    """Allocator contributions reconcile to weighted constellation returns."""
    data = _sample_inputs()
    attribution = build_failure_decomposition(
        constellation=data["constellation"],
        ledgers=data["ledgers"],
        signals=data["signals"],
        exposures=data["exposures"],
        pacing=data["pacing"],
        allocator_weights=data["weights"],
        roles=data["roles"],
    )

    contribution_sum = attribution["contributions"].sum(axis=1)
    expected = data["constellation"]["daily_return"]
    pd.testing.assert_series_equal(contribution_sum, expected, check_names=False)


def test_no_lookahead_behavior() -> None:
    """Changing later rows does not alter an earlier underwater classification."""
    data = _sample_inputs()
    baseline = build_failure_decomposition(
        constellation=data["constellation"],
        ledgers=data["ledgers"],
        signals=data["signals"],
        exposures=data["exposures"],
        pacing=data["pacing"],
        allocator_weights=data["weights"],
        roles=data["roles"],
    )
    changed = _sample_inputs()
    for ledger in changed["ledgers"].values():
        ledger.loc[ledger.index[5]:, "daily_return"] = 0.20
    changed["constellation"].loc[changed["constellation"].index[5]:, "daily_return"] = (
        0.20
    )
    changed_result = build_failure_decomposition(
        constellation=changed["constellation"],
        ledgers=changed["ledgers"],
        signals=changed["signals"],
        exposures=changed["exposures"],
        pacing=changed["pacing"],
        allocator_weights=changed["weights"],
        roles=changed["roles"],
    )

    assert (
        baseline["underwater_periods"].iloc[0]["cause"]
        == changed_result["underwater_periods"].iloc[0]["cause"]
    )


def test_underwater_cause_classification() -> None:
    """Classification rules identify pacing before low-participation causes."""
    assert (
        classify_underwater_cause(
            avg_exposure=0.10,
            avg_pacing_lag=0.09,
            synchronized_failure_rate=0.10,
            recovery_loss=0.0,
        )
        == "pacing_lag"
    )


def test_output_generation() -> None:
    """The harness writes all required failure decomposition outputs."""
    output_dir = Path("outputs/test_failure_decomposition_outputs")

    summary = run_constellation_failure_decomposition(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert summary["frontier"].iloc[0] == "recovery_quality_combined"
    for name in [
        "summary.csv",
        "failure_decomposition_report.md",
        "drawdown_attribution.png",
        "recovery_attribution.png",
        "underwater_period_analysis.png",
        "allocator_correlation_heatmap.png",
        "exposure_transition_analysis.png",
        "role_contribution_analysis.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_constellation_failure_decomposition(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_failure_decomposition_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_constellation_failure_decomposition(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_failure_decomposition_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Failure decomposition does not mutate core strategy modules."""
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/exposure/exposure_engine.py"),
        Path("src/sentinel_constellation/pacing/pacing_engine.py"),
        Path("src/sentinel_constellation/execution/execution_engine.py"),
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }

    run_constellation_failure_decomposition(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_failure_decomposition_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
