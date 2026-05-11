"""Tests for return-engine candidate comparison harness."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_constellation import allocator_weights_from_roles  # noqa: E402
from run_return_engine_candidate_comparison import (  # noqa: E402
    RETURN_ENGINE_CANDIDATES,
    candidate_config,
    run_return_engine_candidate_comparison,
)
from run_return_engine_defensive_comparison import (  # noqa: E402
    build_return_engine_defensive_frames,
)
from run_trend_structure_comparison import ROLE_WEIGHTS  # noqa: E402
from tests.test_return_engine_defensive_comparison import (  # noqa: E402
    _brake_indicator_frame,
)
from tests.test_trend_structure_comparison import FakeLoader, _ohlcv_frame  # noqa: E402


class CandidateFakeLoader(FakeLoader):
    """Deterministic loader with candidate return engines and references."""

    def __init__(self) -> None:
        super().__init__()
        self.frames.update(
            {
                "MOO": _ohlcv_frame(start_close=70.0, daily_step=0.05),
                "BDRY": _ohlcv_frame(start_close=20.0, daily_step=0.06),
                "FXA": _ohlcv_frame(start_close=60.0, daily_step=0.03),
                "FXY": _ohlcv_frame(start_close=80.0, daily_step=0.02),
                "QQQ": _ohlcv_frame(start_close=120.0, daily_step=0.10),
                "SOXX": _ohlcv_frame(start_close=90.0, daily_step=0.11),
                "TQQQ": _ohlcv_frame(start_close=30.0, daily_step=0.18),
                "IBIT": _ohlcv_frame(start_close=25.0, daily_step=0.13),
                "SPY": _ohlcv_frame(start_close=100.0, daily_step=0.07),
                "BTC-USD": _ohlcv_frame(start_close=50.0, daily_step=0.16),
            }
        )


def test_candidate_substitution_correctness() -> None:
    """Synthetic candidate configs replace only the return-engine sleeve."""
    config = candidate_config("QQQ_SGOV", "QQQ", "SGOV")

    assert config.allocator_name == "QQQ_SGOV"
    assert config.risk_on_ticker == "QQQ"
    assert config.risk_off_ticker == "SGOV"
    assert config.allocator_role == "return_engine"
    assert config.max_step_up == 0.20


def test_role_weight_preservation() -> None:
    """Candidate substitution keeps the 40/50/10 static role weights."""
    allocator_names = ["QQQ_SGOV", "URA_SGOV", "MOO_SGOV", "EEM_UUP"]
    roles = {
        "QQQ_SGOV": "return_engine",
        "URA_SGOV": "diversifier",
        "MOO_SGOV": "diversifier",
        "EEM_UUP": "stabilizer",
    }

    weights = allocator_weights_from_roles(
        allocator_names=allocator_names,
        allocator_roles=roles,
        role_weights=ROLE_WEIGHTS,
    )

    assert weights["QQQ_SGOV"] == 0.40
    assert weights["URA_SGOV"] == 0.25
    assert weights["MOO_SGOV"] == 0.25
    assert weights["EEM_UUP"] == 0.10


def test_no_lookahead_behavior() -> None:
    """Changing future rows does not alter an earlier candidate signal."""
    baseline = _brake_indicator_frame()
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[67]:, "close"] = 20.0

    _, baseline_exposure, _ = build_return_engine_defensive_frames(
        "return_engine_conservative_recovery",
        "return_engine",
        baseline,
    )
    _, changed_exposure, _ = build_return_engine_defensive_frames(
        "return_engine_conservative_recovery",
        "return_engine",
        changed_future,
    )

    pd.testing.assert_series_equal(
        baseline_exposure.loc[pd.Timestamp("2024-03-06")],
        changed_exposure.loc[pd.Timestamp("2024-03-06")],
    )


def test_output_generation() -> None:
    """The harness writes all required return-engine candidate outputs."""
    output_dir = Path("outputs/test_return_engine_candidate_outputs")

    summary = run_return_engine_candidate_comparison(
        output_dir=output_dir,
        data_loader=CandidateFakeLoader(),
    )

    expected_candidates = {name for name, _, _ in RETURN_ENGINE_CANDIDATES}
    assert set(summary["candidate"]) == expected_candidates
    for name in [
        "summary.csv",
        "return_engine_candidate_report.md",
        "equity_curve_comparison.png",
        "drawdown_comparison.png",
        "underwater_curve_comparison.png",
        "exposure_distribution_comparison.png",
        "return_engine_contribution_comparison.png",
        "candidate_data_coverage.csv",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated runs over the same inputs produce identical summaries."""
    first = run_return_engine_candidate_comparison(
        output_dir=Path("outputs/test_return_engine_candidate_repeat_first"),
        data_loader=CandidateFakeLoader(),
    )
    second = run_return_engine_candidate_comparison(
        output_dir=Path("outputs/test_return_engine_candidate_repeat_second"),
        data_loader=CandidateFakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)


def test_backward_compatibility() -> None:
    """Candidate comparison does not mutate core strategy modules."""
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

    run_return_engine_candidate_comparison(
        output_dir=Path("outputs/test_return_engine_candidate_compat"),
        data_loader=CandidateFakeLoader(),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
