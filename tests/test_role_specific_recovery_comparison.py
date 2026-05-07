"""Tests for role-specific recovery comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_role_specific_recovery_comparison import (  # noqa: E402
    ROLE_RECOVERY_STRUCTURES,
    build_role_specific_recovery_frames,
    run_role_specific_recovery_comparison,
)
from tests.test_recovery_quality_comparison import _indicator_frame  # noqa: E402
from tests.test_trend_structure_comparison import FakeLoader  # noqa: E402


def test_role_specific_recovery_correctness() -> None:
    """Return engines can use unfiltered recovery while stabilizers stay defensive."""
    indicators = _indicator_frame()

    _, return_engine = build_role_specific_recovery_frames(
        "return_engine_aggressive_recovery",
        "return_engine",
        indicators,
    )
    _, diversifier = build_role_specific_recovery_frames(
        "return_engine_aggressive_recovery",
        "diversifier",
        indicators,
    )
    _, stabilizer = build_role_specific_recovery_frames(
        "return_engine_aggressive_recovery",
        "stabilizer",
        indicators,
    )

    assert return_engine["final_target_exposure"].iloc[65] == 0.75
    assert diversifier["final_target_exposure"].iloc[65] == 0.0
    assert stabilizer["final_target_exposure"].iloc[65] == 0.0


def test_role_isolation_correctness() -> None:
    """Strict diversifier filtering does not alter return-engine or stabilizer rules."""
    indicators = _indicator_frame()

    _, return_engine = build_role_specific_recovery_frames(
        "diversifier_filtered_recovery",
        "return_engine",
        indicators,
    )
    _, diversifier = build_role_specific_recovery_frames(
        "diversifier_filtered_recovery",
        "diversifier",
        indicators,
    )
    _, stabilizer = build_role_specific_recovery_frames(
        "diversifier_filtered_recovery",
        "stabilizer",
        indicators,
    )

    assert return_engine["final_target_exposure"].iloc[66] == 0.75
    assert diversifier["final_target_exposure"].iloc[65] == 0.0
    assert stabilizer["final_target_exposure"].iloc[66] == 0.75


def test_no_lookahead_behavior() -> None:
    """Changing future rows does not alter an earlier role-specific decision."""
    baseline = _indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[67]:, "close"] = 40.0

    _, baseline_exposure = build_role_specific_recovery_frames(
        "diversifier_filtered_recovery",
        "diversifier",
        baseline,
    )
    _, changed_exposure = build_role_specific_recovery_frames(
        "diversifier_filtered_recovery",
        "diversifier",
        changed_future,
    )

    pd.testing.assert_series_equal(
        baseline_exposure.loc[pd.Timestamp("2024-03-07")],
        changed_exposure.loc[pd.Timestamp("2024-03-07")],
    )


def test_output_generation() -> None:
    """The harness writes all required role-specific recovery outputs."""
    output_dir = Path("outputs/test_role_specific_recovery_outputs")

    summary = run_role_specific_recovery_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert set(summary["structure_name"]) == set(ROLE_RECOVERY_STRUCTURES)
    for name in [
        "summary.csv",
        "role_specific_recovery_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
        "exposure_distribution_comparison.png",
        "role_exposure_timeline.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_role_specific_recovery_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_role_specific_recovery_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_role_specific_recovery_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_role_specific_recovery_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Role-specific recovery comparison does not mutate core modules."""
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

    run_role_specific_recovery_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_role_specific_recovery_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
