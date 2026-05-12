"""Tests for Constellation Core observational paper runner."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_constellation_core_paper import (  # noqa: E402
    EXPOSURE_SCHEMA,
    PORTFOLIO_SCHEMA,
    QA_ALIGNMENT,
    QA_OK,
    QA_STALE,
    SIGNAL_SCHEMA,
    run_constellation_core_paper,
    validate_operational_state,
    validate_output_schema,
)
from tests.test_return_engine_candidate_comparison import (  # noqa: E402
    CandidateFakeLoader,
)


def _fresh_as_of(loader: CandidateFakeLoader) -> pd.Timestamp:
    return pd.Timestamp(loader.frames["USD"].index.max()) + pd.Timedelta(days=1)


def test_output_generation() -> None:
    """The paper runner writes the required logs and summary report."""
    output_dir = Path("outputs/test_constellation_core_paper")
    report_path = Path("outputs/test_constellation_core_daily_summary.csv")
    loader = CandidateFakeLoader()

    result = run_constellation_core_paper(
        output_dir=output_dir,
        report_path=report_path,
        data_loader=loader,
        as_of_date=_fresh_as_of(loader),
    )

    assert result["qa_log"]["operational_status"].iloc[-1] == QA_OK
    for name in [
        "constellation_core_paper_portfolio.csv",
        "constellation_core_paper_signal_log.csv",
        "constellation_core_paper_exposure_log.csv",
        "constellation_core_paper_operational_qa.csv",
    ]:
        assert (output_dir / name).exists()
    assert report_path.exists()


def test_deterministic_repeatability() -> None:
    """Repeated paper runs over the same data produce identical outputs."""
    loader = CandidateFakeLoader()
    first = run_constellation_core_paper(
        output_dir=Path("outputs/test_core_paper_repeat_first"),
        report_path=Path("outputs/test_core_paper_repeat_first.csv"),
        data_loader=loader,
        as_of_date=_fresh_as_of(loader),
    )
    second = run_constellation_core_paper(
        output_dir=Path("outputs/test_core_paper_repeat_second"),
        report_path=Path("outputs/test_core_paper_repeat_second.csv"),
        data_loader=CandidateFakeLoader(),
        as_of_date=_fresh_as_of(loader),
    )

    pd.testing.assert_frame_equal(first["portfolio"], second["portfolio"])
    pd.testing.assert_frame_equal(first["qa_log"], second["qa_log"])


def test_no_lookahead_behavior() -> None:
    """Changing future data does not alter an already completed paper row."""
    loader = CandidateFakeLoader()
    changed = CandidateFakeLoader()
    cutoff = changed.frames["USD"].index[-10]
    changed.frames["USD"].loc[cutoff:, "close"] = 1.0

    baseline = run_constellation_core_paper(
        output_dir=Path("outputs/test_core_paper_lookahead_base"),
        report_path=Path("outputs/test_core_paper_lookahead_base.csv"),
        data_loader=loader,
        as_of_date=_fresh_as_of(loader),
    )
    future_changed = run_constellation_core_paper(
        output_dir=Path("outputs/test_core_paper_lookahead_changed"),
        report_path=Path("outputs/test_core_paper_lookahead_changed.csv"),
        data_loader=changed,
        as_of_date=_fresh_as_of(loader),
    )

    timestamp = baseline["portfolio"]["date"].iloc[100]
    baseline_row = baseline["portfolio"].loc[baseline["portfolio"]["date"] == timestamp]
    changed_row = future_changed["portfolio"].loc[
        future_changed["portfolio"]["date"] == timestamp
    ]
    pd.testing.assert_frame_equal(
        baseline_row.reset_index(drop=True),
        changed_row.reset_index(drop=True),
    )


def test_stale_data_block() -> None:
    """Operational QA blocks stale data."""
    loader = CandidateFakeLoader()
    latest = loader.frames["USD"].index.max()

    status, _, checks = validate_operational_state(
        latest_dates={"USD_UUP": latest},
        execution_plans={},
        as_of_date=latest + pd.Timedelta(days=30),
        stale_after_days=5,
    )

    assert status == QA_STALE
    assert not checks["stale_data_check"]


def test_data_alignment_block() -> None:
    """Operational QA blocks mismatched latest dates."""
    latest = pd.Timestamp("2024-01-10")

    status, _, checks = validate_operational_state(
        latest_dates={"USD_UUP": latest, "URA_SGOV": latest - pd.Timedelta(days=1)},
        execution_plans={},
        as_of_date=latest + pd.Timedelta(days=1),
        stale_after_days=5,
    )

    assert status == QA_ALIGNMENT
    assert not checks["symbol_alignment_check"]


def test_schema_validation() -> None:
    """Output schema validation catches missing required fields."""
    frame = pd.DataFrame(columns=PORTFOLIO_SCHEMA)
    validate_output_schema(frame, PORTFOLIO_SCHEMA)

    try:
        validate_output_schema(pd.DataFrame(columns=["date"]), SIGNAL_SCHEMA)
    except Exception as exc:
        assert "Missing required output columns" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("schema validation should fail")

    assert "target_exposure" in EXPOSURE_SCHEMA


def test_backward_compatibility() -> None:
    """Paper runner does not mutate core strategy modules."""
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
    loader = CandidateFakeLoader()

    run_constellation_core_paper(
        output_dir=Path("outputs/test_core_paper_compat"),
        report_path=Path("outputs/test_core_paper_compat.csv"),
        data_loader=loader,
        as_of_date=_fresh_as_of(loader),
    )

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tracked_files
    }
    assert before == after
