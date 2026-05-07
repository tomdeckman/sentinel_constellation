"""Tests for recovery quality comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_recovery_quality_comparison import (  # noqa: E402
    QUALITY_STRUCTURES,
    build_recovery_quality_frames,
    run_recovery_quality_comparison,
)
from tests.test_trend_structure_comparison import FakeLoader  # noqa: E402


def _indicator_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=90, freq="D", name="date")
    close = pd.Series([101.0] * len(index), index=index)
    close.iloc[:10] = 70.0
    close.iloc[45] = 110.0
    close.iloc[46] = 90.0
    close.iloc[55:57] = 96.0
    close.iloc[65:67] = 95.0
    return _frame_from_close(close)


def _drawdown_rejection_frame() -> pd.DataFrame:
    indicators = _indicator_frame()
    indicators.loc[indicators.index[65], "close"] = 80.0
    return indicators


def _frame_from_close(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "close": close,
            "momentum_3m": 0.01,
            "momentum_6m": 0.02,
            "sma_200": 100.0,
            "sma_200_slope": 0.01,
            "rolling_drawdown": -0.02,
        },
        index=close.index,
    )


def test_recovery_quality_filter_correctness() -> None:
    """Quality filters gate only below-SMA recovery exposure."""
    indicators = _indicator_frame()

    _, baseline = build_recovery_quality_frames(
        "staged_progressive_recovery_baseline",
        indicators,
    )
    _, short_momentum = build_recovery_quality_frames(
        "recovery_quality_short_momentum",
        indicators,
    )
    _, sustained = build_recovery_quality_frames(
        "recovery_quality_sustained_rebound",
        indicators,
    )

    assert baseline["final_target_exposure"].iloc[65] == 0.75
    assert short_momentum["final_target_exposure"].iloc[65] == 0.0
    assert sustained["final_target_exposure"].iloc[66] == 0.75


def test_drawdown_floor_filter_correctness() -> None:
    """The drawdown floor rejects recoveries that are too damaged."""
    indicators = _drawdown_rejection_frame()

    _, drawdown_floor = build_recovery_quality_frames(
        "recovery_quality_drawdown_floor",
        indicators,
    )

    assert drawdown_floor["final_target_exposure"].iloc[65] == 0.0


def test_breadth_quorum_correctness() -> None:
    """Breadth quorum requires at least two simultaneous recovery candidates."""
    indicators = _indicator_frame()
    rejected_quorum = pd.Series(False, index=indicators.index)
    accepted_quorum = pd.Series(False, index=indicators.index)
    accepted_quorum.iloc[65] = True

    _, rejected = build_recovery_quality_frames(
        "recovery_quality_breadth_quorum",
        indicators,
        breadth_quorum=rejected_quorum,
    )
    _, accepted = build_recovery_quality_frames(
        "recovery_quality_breadth_quorum",
        indicators,
        breadth_quorum=accepted_quorum,
    )

    assert rejected["final_target_exposure"].iloc[65] == 0.0
    assert accepted["final_target_exposure"].iloc[65] == 0.75


def test_no_lookahead_behavior() -> None:
    """Changing future rows does not alter an earlier quality decision."""
    baseline = _indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[67]:, "close"] = 40.0

    _, baseline_exposure = build_recovery_quality_frames(
        "recovery_quality_combined",
        baseline,
    )
    _, changed_exposure = build_recovery_quality_frames(
        "recovery_quality_combined",
        changed_future,
    )

    pd.testing.assert_series_equal(
        baseline_exposure.loc[pd.Timestamp("2024-03-07")],
        changed_exposure.loc[pd.Timestamp("2024-03-07")],
    )


def test_output_generation() -> None:
    """The harness writes all required recovery quality outputs."""
    output_dir = Path("outputs/test_recovery_quality_outputs")

    summary = run_recovery_quality_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert set(summary["structure_name"]) == set(QUALITY_STRUCTURES)
    for name in [
        "summary.csv",
        "recovery_quality_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
        "exposure_distribution_comparison.png",
        "recovery_quality_timeline.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_recovery_quality_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_recovery_quality_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_recovery_quality_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_recovery_quality_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Recovery quality comparison does not mutate core strategy modules."""
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/exposure/exposure_engine.py"),
        Path("src/sentinel_constellation/pacing/pacing_engine.py"),
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }

    run_recovery_quality_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_recovery_quality_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
