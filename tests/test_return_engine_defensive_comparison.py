"""Tests for return-engine defensive comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_return_engine_defensive_comparison import (  # noqa: E402
    RETURN_ENGINE_DEFENSIVE_STRUCTURES,
    build_return_engine_defensive_frames,
    run_return_engine_defensive_comparison,
)
from tests.test_trend_structure_comparison import FakeLoader  # noqa: E402


def _brake_indicator_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=90, freq="D", name="date")
    close = pd.Series([101.0] * len(index), index=index)
    close.iloc[:10] = 70.0
    close.iloc[45:47] = 80.0
    close.iloc[55] = 101.0
    close.iloc[65] = 95.0
    close.iloc[66:80] = 96.0
    return pd.DataFrame(
        {
            "close": close,
            "momentum_3m": 0.01,
            "momentum_6m": 0.02,
            "sma_200": 100.0,
            "sma_200_slope": 0.01,
            "rolling_drawdown": -0.02,
        },
        index=index,
    )


def test_return_engine_only_brake_correctness() -> None:
    """Brakes apply only to return_engine allocators."""
    indicators = _brake_indicator_frame()

    _, return_exposure, return_brake = build_return_engine_defensive_frames(
        "return_engine_failed_recovery_brake",
        "return_engine",
        indicators,
    )
    _, diversifier_exposure, diversifier_brake = build_return_engine_defensive_frames(
        "return_engine_failed_recovery_brake",
        "diversifier",
        indicators,
    )

    assert return_exposure["final_target_exposure"].iloc[65] == 0.0
    assert return_brake["brake_active"].iloc[65]
    assert diversifier_exposure["final_target_exposure"].iloc[65] == 0.0
    assert not diversifier_brake["brake_active"].any()


def test_two_step_defense_correctness() -> None:
    """Two-step defense caps one brake and exits when both brakes fire."""
    indicators = _brake_indicator_frame()
    indicators.loc[indicators.index[65], "close"] = 88.0

    _, exposure, brake = build_return_engine_defensive_frames(
        "return_engine_two_step_defense",
        "return_engine",
        indicators,
    )

    assert exposure["final_target_exposure"].iloc[65] == 0.0
    assert brake["brake_reason"].iloc[65] == "both"


def test_cooldown_correctness() -> None:
    """Cooldown blocks recovery exposure after a brake trigger."""
    indicators = _brake_indicator_frame()

    _, exposure, brake = build_return_engine_defensive_frames(
        "return_engine_recovery_cooldown",
        "return_engine",
        indicators,
    )

    assert exposure["final_target_exposure"].iloc[65] == 0.0
    assert brake["brake_reason"].iloc[65] == "trigger"
    assert exposure["final_target_exposure"].iloc[66] == 0.0
    assert brake["brake_reason"].iloc[66] == "cooldown"


def test_no_lookahead_behavior() -> None:
    """Changing future rows does not alter an earlier brake decision."""
    baseline = _brake_indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[67]:, "close"] = 40.0

    _, baseline_exposure, _ = build_return_engine_defensive_frames(
        "return_engine_drawdown_brake",
        "return_engine",
        baseline,
    )
    _, changed_exposure, _ = build_return_engine_defensive_frames(
        "return_engine_drawdown_brake",
        "return_engine",
        changed_future,
    )

    pd.testing.assert_series_equal(
        baseline_exposure.loc[pd.Timestamp("2024-03-06")],
        changed_exposure.loc[pd.Timestamp("2024-03-06")],
    )


def test_output_generation() -> None:
    """The harness writes all required return-engine defensive outputs."""
    output_dir = Path("outputs/test_return_engine_defensive_outputs")

    summary = run_return_engine_defensive_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert set(summary["structure_name"]) == set(RETURN_ENGINE_DEFENSIVE_STRUCTURES)
    for name in [
        "summary.csv",
        "return_engine_defensive_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
        "exposure_distribution_comparison.png",
        "return_engine_brake_timeline.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_return_engine_defensive_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_return_engine_defensive_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_return_engine_defensive_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_return_engine_defensive_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Return-engine defensive comparison does not mutate core modules."""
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

    run_return_engine_defensive_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_return_engine_defensive_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
