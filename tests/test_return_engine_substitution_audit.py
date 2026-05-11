"""Tests for return-engine substitution audit harness."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_return_engine_substitution_audit import (  # noqa: E402
    audit_candidate,
    run_return_engine_substitution_audit,
)
from tests.test_return_engine_candidate_comparison import (  # noqa: E402
    CandidateFakeLoader,
)


def test_substitution_correctness() -> None:
    """Audit routes candidate symbols into the synthetic allocator."""
    result = audit_candidate(
        candidate_name="QQQ_SGOV",
        risk_on_ticker="QQQ",
        risk_off_ticker="SGOV",
        data_loader=CandidateFakeLoader(),
        initial_cash=100_000.0,
    )

    summary = result["summary"]
    assert summary["risk_on_ticker"] == "QQQ"
    assert summary["risk_off_ticker"] == "SGOV"
    assert summary["allocator_role"] == "return_engine"


def test_exposure_propagation_correctness() -> None:
    """Target exposure propagates into paced execution exposure."""
    result = audit_candidate(
        candidate_name="USD_UUP",
        risk_on_ticker="USD",
        risk_off_ticker="UUP",
        data_loader=CandidateFakeLoader(),
        initial_cash=100_000.0,
    )

    audit_frame = result["audit_frame"]
    assert audit_frame["target_exposure"].between(0.0, 1.0).all()
    assert audit_frame["execution_exposure"].between(0.0, 1.0).all()
    assert audit_frame["execution_exposure"].max() > 0.0


def test_signal_routing_correctness() -> None:
    """Signal states are generated from the candidate risk-on price series."""
    usd = audit_candidate(
        candidate_name="USD_UUP",
        risk_on_ticker="USD",
        risk_off_ticker="UUP",
        data_loader=CandidateFakeLoader(),
        initial_cash=100_000.0,
    )
    qqq = audit_candidate(
        candidate_name="QQQ_SGOV",
        risk_on_ticker="QQQ",
        risk_off_ticker="SGOV",
        data_loader=CandidateFakeLoader(),
        initial_cash=100_000.0,
    )

    assert usd["summary"]["risk_on_ticker"] != qqq["summary"]["risk_on_ticker"]
    assert usd["signal_frame"].index.equals(qqq["signal_frame"].index)


def test_no_lookahead_behavior() -> None:
    """Changing future candidate prices does not alter an earlier audit row."""
    loader = CandidateFakeLoader()
    changed = CandidateFakeLoader()
    changed.frames["QQQ"].loc[changed.frames["QQQ"].index[900]:, "close"] = 1.0

    baseline = audit_candidate(
        candidate_name="QQQ_SGOV",
        risk_on_ticker="QQQ",
        risk_off_ticker="SGOV",
        data_loader=loader,
        initial_cash=100_000.0,
    )
    future_changed = audit_candidate(
        candidate_name="QQQ_SGOV",
        risk_on_ticker="QQQ",
        risk_off_ticker="SGOV",
        data_loader=changed,
        initial_cash=100_000.0,
    )

    timestamp = baseline["audit_frame"].index[100]
    pd.testing.assert_series_equal(
        baseline["audit_frame"].loc[timestamp],
        future_changed["audit_frame"].loc[timestamp],
    )


def test_output_generation() -> None:
    """The audit harness writes all required outputs."""
    output_dir = Path("outputs/test_return_engine_substitution_audit")

    summary = run_return_engine_substitution_audit(
        output_dir=output_dir,
        data_loader=CandidateFakeLoader(),
    )

    assert set(summary["candidate"]) == {
        "USD_UUP",
        "QQQ_SGOV",
        "SOXX_SGOV",
        "TQQQ_SGOV",
    }
    for name in [
        "audit_summary.csv",
        "substitution_audit_report.md",
        "exposure_trace_comparison.png",
        "target_exposure_comparison.png",
        "participation_timeline_comparison.png",
        "return_contribution_comparison.png",
        "defensive_state_comparison.png",
        "candidate_signal_comparison.png",
    ]:
        assert (output_dir / name).exists()


def test_deterministic_repeatability() -> None:
    """Repeated audits over the same inputs produce identical summaries."""
    first = run_return_engine_substitution_audit(
        output_dir=Path("outputs/test_return_engine_substitution_repeat_first"),
        data_loader=CandidateFakeLoader(),
    )
    second = run_return_engine_substitution_audit(
        output_dir=Path("outputs/test_return_engine_substitution_repeat_second"),
        data_loader=CandidateFakeLoader(),
    )

    pd.testing.assert_frame_equal(first, second)
