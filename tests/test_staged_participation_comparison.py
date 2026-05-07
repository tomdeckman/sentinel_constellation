"""Tests for staged participation comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_staged_participation_comparison import (  # noqa: E402
    STAGED_STRUCTURES,
    build_staged_frames,
    run_staged_participation_comparison,
)
from tests.test_trend_structure_comparison import FakeLoader  # noqa: E402


def _indicator_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=70, freq="D", name="date")
    close = pd.Series([101.0] * 20 + [99.0] * 5 + [101.0] * 45, index=index)
    sma = pd.Series([100.0] * 70, index=index)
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


def test_staged_exposure_correctness() -> None:
    """Staged structures assign the specified target exposures."""
    indicators = _indicator_frame()
    indicators.loc[indicators.index[5], "close"] = 70.0
    indicators.loc[indicators.index[65], "close"] = 95.0
    indicators.loc[indicators.index[65], "momentum_3m"] = 0.25

    _, binary = build_staged_frames("binary_price_only", indicators)
    _, delayed = build_staged_frames("staged_delayed_exit", indicators)
    _, progressive = build_staged_frames("staged_progressive_recovery", indicators)

    assert binary["final_target_exposure"].iloc[0] == 1.0
    assert binary["final_target_exposure"].iloc[20] == 0.0
    assert delayed["final_target_exposure"].iloc[20:24].eq(1.0).all()
    assert delayed["final_target_exposure"].iloc[24] == 0.0
    assert progressive["final_target_exposure"].iloc[65] == 0.75


def test_no_lookahead_behavior() -> None:
    """Changing future staged inputs does not alter an earlier exposure."""
    baseline = _indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[40]:, "close"] = 50.0

    _, baseline_exposure = build_staged_frames("staged_recovery", baseline)
    _, changed_exposure = build_staged_frames("staged_recovery", changed_future)

    pd.testing.assert_series_equal(
        baseline_exposure.loc[pd.Timestamp("2024-01-30")],
        changed_exposure.loc[pd.Timestamp("2024-01-30")],
    )


def test_output_generation() -> None:
    """The harness writes all required staged comparison outputs."""
    output_dir = Path("outputs/test_staged_participation_outputs")

    summary = run_staged_participation_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=output_dir,
        data_loader=FakeLoader(),
    )

    assert set(summary["structure_name"]) == set(STAGED_STRUCTURES)
    for name in [
        "summary.csv",
        "participation_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
        "exposure_distribution_comparison.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated staged comparison runs produce identical summaries."""
    first = run_staged_participation_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_staged_participation_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_staged_participation_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_staged_participation_repeat_second"),
        data_loader=FakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Staged comparison does not mutate core signal or exposure modules."""
    tracked_files = [
        Path("src/sentinel_constellation/signals/signal_engine.py"),
        Path("src/sentinel_constellation/exposure/exposure_engine.py"),
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }

    run_staged_participation_comparison(
        allocator_names=("URA_SGOV", "USD_UUP", "EEM_UUP"),
        output_dir=Path("outputs/test_staged_participation_compat"),
        data_loader=FakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
