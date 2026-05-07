"""Tests for recovery persistence comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_recovery_persistence_comparison import (  # noqa: E402
    RECOVERY_STRUCTURES,
    build_recovery_persistence_frames,
    run_recovery_persistence_comparison,
)
from tests.test_trend_structure_comparison import FakeLoader  # noqa: E402


def _indicator_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=80, freq="D", name="date")
    close = pd.Series(
        [101.0] * 9 + [70.0] + [90.0] * 6 + [101.0] * 53 + [95.0] * 11,
        index=index,
    )
    sma = pd.Series([100.0] * len(index), index=index)
    return pd.DataFrame(
        {
            "close": close,
            "momentum_3m": 0.01,
            "momentum_6m": 0.02,
            "sma_200": sma,
            "sma_200_slope": 0.01,
            "rolling_drawdown": -0.02,
        },
        index=index,
    )


def test_persistence_countdown_correctness() -> None:
    """Persistence holds prior recovery exposure for the configured countdown."""
    _, exposure = build_recovery_persistence_frames(
        "recovery_persistence_3",
        _indicator_frame(),
    )

    assert exposure["final_target_exposure"].iloc[70:73].eq(0.75).all()
    assert exposure["final_target_exposure"].iloc[73] == 0.0


def test_decay_behavior_correctness() -> None:
    """Decay steps from 50% to 25% and then exits."""
    _, exposure = build_recovery_persistence_frames(
        "recovery_decay",
        _indicator_frame(),
    )

    assert exposure["final_target_exposure"].iloc[70:73].eq(0.5).all()
    assert exposure["final_target_exposure"].iloc[73:76].eq(0.25).all()


def test_hysteresis_exit_correctness() -> None:
    """Hysteresis exits when 60-day return falls below the exit threshold."""
    indicators = _indicator_frame()
    indicators.loc[indicators.index[74], "close"] = 74.0

    _, exposure = build_recovery_persistence_frames(
        "recovery_hysteresis",
        indicators,
    )

    assert exposure["final_target_exposure"].iloc[70] == 0.75
    assert exposure["final_target_exposure"].iloc[74] == 0.0


def test_no_lookahead_behavior() -> None:
    """Changing future rows does not alter an earlier persistence decision."""
    baseline = _indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[72]:, "close"] = 50.0

    _, baseline_exposure = build_recovery_persistence_frames(
        "recovery_persistence_5",
        baseline,
    )
    _, changed_exposure = build_recovery_persistence_frames(
        "recovery_persistence_5",
        changed_future,
    )

    pd.testing.assert_series_equal(
        baseline_exposure.loc[pd.Timestamp("2024-03-11")],
        changed_exposure.loc[pd.Timestamp("2024-03-11")],
    )


def test_output_generation() -> None:
    """The harness writes all required recovery persistence outputs."""
    output_dir = Path("outputs/test_recovery_persistence_outputs")

    summary = run_recovery_persistence_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert set(summary["structure_name"]) == set(RECOVERY_STRUCTURES)
    for name in [
        "summary.csv",
        "recovery_persistence_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
        "exposure_distribution_comparison.png",
        "recovery_state_timeline.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_recovery_persistence_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_recovery_persistence_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_recovery_persistence_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_recovery_persistence_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Recovery persistence comparison does not mutate core modules."""
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/pacing/pacing_engine.py"),
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }

    run_recovery_persistence_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_recovery_persistence_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
