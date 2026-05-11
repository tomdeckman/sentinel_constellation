"""Audit return-engine candidate substitution plumbing.

This diagnostics harness validates whether substituted return-engine candidates
are routed, signaled, exposed, paced, and contributed as intended before the
candidate benchmark results are interpreted economically.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from run_return_engine_candidate_comparison import (
    CandidateComparisonDataLoader,
    candidate_config,
)
from run_return_engine_defensive_comparison import (
    build_return_engine_defensive_frames,
)
from run_trend_structure_comparison import _prepare_allocator_data
from run_ura_sgov_backtest import _json_ready_metrics, _validate_stage_frame

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.metrics import MetricsEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker

matplotlib.use("Agg")

AUDIT_CANDIDATES = (
    ("USD_UUP", "USD", "UUP"),
    ("QQQ_SGOV", "QQQ", "SGOV"),
    ("SOXX_SGOV", "SOXX", "SGOV"),
    ("TQQQ_SGOV", "TQQQ", "SGOV"),
)

RETURN_ENGINE_WEIGHT = 0.40


class ReturnEngineSubstitutionAuditError(RuntimeError):
    """Raised when return-engine substitution audit cannot complete."""


def run_return_engine_substitution_audit(
    *,
    output_dir: Path = Path("outputs/return_engine_substitution_audit"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run return-engine substitution audit and write outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or CandidateComparisonDataLoader()
    results = {
        name: audit_candidate(
            candidate_name=name,
            risk_on_ticker=risk_on,
            risk_off_ticker=risk_off,
            data_loader=loader,
            initial_cash=initial_cash,
        )
        for name, risk_on, risk_off in AUDIT_CANDIDATES
    }
    summary = pd.DataFrame([result["summary"] for result in results.values()])
    summary.to_csv(output_dir / "audit_summary.csv", index=False)
    _write_report(summary, output_dir / "substitution_audit_report.md")
    _write_charts(results, output_dir)
    return summary


def audit_candidate(
    *,
    candidate_name: str,
    risk_on_ticker: str,
    risk_off_ticker: str,
    data_loader: YahooFinanceDataLoader,
    initial_cash: float,
) -> dict[str, Any]:
    """Audit one return-engine candidate through the locked sleeve pipeline."""
    config = candidate_config(candidate_name, risk_on_ticker, risk_off_ticker)
    prepared = _prepare_allocator_data(config, data_loader=data_loader)
    signal_frame, exposure_frame, _ = build_return_engine_defensive_frames(
        "return_engine_conservative_recovery",
        "return_engine",
        prepared["indicators"],
    )
    _validate_stage_frame(signal_frame, stage=f"{candidate_name} signals")
    _validate_stage_frame(exposure_frame, stage=f"{candidate_name} exposure")
    pacing_frame = PacingEngine(
        max_step=config.max_step,
        max_step_up=config.max_step_up,
        max_step_down=config.max_step_down,
    ).generate_target_frame(exposure_frame)
    execution_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=prepared["risk_on"],
        risk_off_ohlcv=prepared["risk_off"],
        pacing=pacing_frame,
    )
    ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=prepared["risk_on"],
        risk_off_ohlcv=prepared["risk_off"],
        execution_plan=execution_plan,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(ledger)))
    aligned_risk_on = prepared["risk_on"].reindex(ledger.index).ffill()
    aligned_risk_off = prepared["risk_off"].reindex(ledger.index).ffill()
    raw_risk_on_return = aligned_risk_on["close"].pct_change().fillna(0.0)
    raw_risk_off_return = aligned_risk_off["close"].pct_change().fillna(0.0)
    execution_exposure = (
        pacing_frame["execution_target_exposure"].reindex(ledger.index).ffill()
    )
    target_exposure = exposure_frame["final_target_exposure"].reindex(ledger.index)
    contribution = ledger["daily_return"].astype(float) * RETURN_ENGINE_WEIGHT
    audit_frame = pd.DataFrame(
        {
            "target_exposure": target_exposure.ffill().fillna(0.0),
            "execution_exposure": execution_exposure.ffill().fillna(0.0),
            "pacing_lag": (
                target_exposure.ffill().fillna(0.0)
                - execution_exposure.ffill().fillna(0.0)
            ).abs(),
            "portfolio_daily_return": ledger["daily_return"].astype(float),
            "weighted_return_contribution": contribution,
            "risk_on_daily_return": raw_risk_on_return,
            "risk_off_daily_return": raw_risk_off_return,
            "defensive_state": target_exposure.ffill().fillna(0.0).eq(0.0),
            "participating": execution_exposure.ffill().fillna(0.0).gt(0.0),
        },
        index=ledger.index,
    )
    signal_state = signal_frame["trend_state"].reindex(ledger.index).ffill()
    return {
        "summary": _summary_row(
            candidate_name=candidate_name,
            config=config,
            prepared=prepared,
            signal_frame=signal_frame,
            exposure_frame=exposure_frame,
            pacing_frame=pacing_frame,
            execution_plan=execution_plan,
            ledger=ledger,
            audit_frame=audit_frame,
            signal_state=signal_state,
            metrics=metrics,
        ),
        "audit_frame": audit_frame,
        "signal_state": signal_state,
        "ledger": ledger,
        "signal_frame": signal_frame,
        "exposure_frame": exposure_frame,
        "pacing_frame": pacing_frame,
        "execution_plan": execution_plan,
    }


def _summary_row(
    *,
    candidate_name: str,
    config: Any,
    prepared: dict[str, pd.DataFrame],
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
    pacing_frame: pd.DataFrame,
    execution_plan: pd.DataFrame,
    ledger: pd.DataFrame,
    audit_frame: pd.DataFrame,
    signal_state: pd.Series,
    metrics: dict[str, float | None],
) -> dict[str, Any]:
    major_rallies = audit_frame["risk_on_daily_return"] > audit_frame[
        "risk_on_daily_return"
    ].quantile(0.80)
    return {
        "candidate": candidate_name,
        "risk_on_ticker": config.risk_on_ticker,
        "risk_off_ticker": config.risk_off_ticker,
        "allocator_role": config.allocator_role,
        "max_step": config.max_step,
        "max_step_up": config.max_step_up,
        "max_step_down": config.max_step_down,
        "start_date_used": ledger.index.min().date().isoformat(),
        "end_date_used": ledger.index.max().date().isoformat(),
        "indicator_rows": int(len(prepared["indicators"])),
        "execution_rows": int(len(execution_plan)),
        "raw_risk_on_total_return": _total_return(prepared["risk_on"]["close"]),
        "raw_risk_off_total_return": _total_return(prepared["risk_off"]["close"]),
        "sleeve_total_return": metrics["total_return"],
        "sleeve_cagr": metrics["cagr"],
        "average_target_exposure": float(
            exposure_frame["final_target_exposure"].astype(float).mean()
        ),
        "average_execution_exposure": float(
            pacing_frame["execution_target_exposure"].astype(float).mean()
        ),
        "average_pacing_lag": float(audit_frame["pacing_lag"].mean()),
        "full_exposure_pct": float(audit_frame["execution_exposure"].eq(1.0).mean()),
        "partial_exposure_pct": float(
            (
                audit_frame["execution_exposure"].gt(0.0)
                & audit_frame["execution_exposure"].lt(1.0)
            ).mean()
        ),
        "defensive_pct": float(audit_frame["execution_exposure"].eq(0.0).mean()),
        "bullish_signal_pct": float(signal_state.eq("strong_trend").mean()),
        "recovery_signal_pct": float(
            signal_state.astype(str).str.contains("recovery").mean()
        ),
        "rejected_recovery_pct": float(
            signal_state.astype(str).str.startswith("rejected").mean()
        ),
        "major_rally_participation_pct": float(
            audit_frame.loc[major_rallies, "participating"].mean()
            if major_rallies.any()
            else 0.0
        ),
        "weighted_return_contribution": float(
            audit_frame["weighted_return_contribution"].sum()
        ),
        "symbol_routing_ok": bool(
            config.risk_on_ticker in candidate_name
            and prepared["risk_on"].index.equals(prepared["risk_off"].index)
        ),
        "same_bar_execution_detected": bool(
            (execution_plan["decision_timestamp"] >= execution_plan.index).any()
            if "decision_timestamp" in execution_plan.columns
            else False
        ),
    }


def _total_return(prices: pd.Series) -> float:
    prices = prices.astype(float).dropna()
    if len(prices) < 2:
        return 0.0
    return float(prices.iloc[-1] / prices.iloc[0] - 1.0)


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Return-Engine Substitution Audit",
        "",
        "This report audits candidate substitution plumbing before interpreting "
        "economically implausible benchmark results.",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Diagnostics",
        "",
        *_diagnostic_lines(summary),
        "",
        "This audit is diagnostics only. It does not modify strategy logic.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _diagnostic_lines(summary: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    for _, row in summary.iterrows():
        issues: list[str] = []
        if not row["symbol_routing_ok"]:
            issues.append("symbol routing mismatch")
        if row["average_execution_exposure"] < 0.10:
            issues.append("execution exposure heavily suppressed")
        if row["defensive_pct"] > 0.80:
            issues.append("defensive state dominates")
        if row["average_pacing_lag"] > 0.10:
            issues.append("pacing lag elevated")
        if row["major_rally_participation_pct"] < 0.50:
            issues.append("major-rally participation weak")
        lines.append(
            "- "
            f"{row['candidate']}: target {row['average_target_exposure']:.2%}, "
            f"execution {row['average_execution_exposure']:.2%}, "
            f"defensive {row['defensive_pct']:.2%}, "
            f"raw return {row['raw_risk_on_total_return']:.2%}"
            f"{' [' + ', '.join(issues) + ']' if issues else ''}"
        )
    return lines


def _write_charts(results: dict[str, dict[str, Any]], output_dir: Path) -> None:
    _line_chart(
        {
            name: result["audit_frame"]["execution_exposure"]
            for name, result in results.items()
        },
        output_dir / "exposure_trace_comparison.png",
        title="Execution Exposure Trace Comparison",
        ylabel="Execution Exposure",
    )
    _line_chart(
        {
            name: result["audit_frame"]["target_exposure"]
            for name, result in results.items()
        },
        output_dir / "target_exposure_comparison.png",
        title="Target Exposure Comparison",
        ylabel="Target Exposure",
    )
    _line_chart(
        {
            name: result["audit_frame"]["participating"].astype(float)
            for name, result in results.items()
        },
        output_dir / "participation_timeline_comparison.png",
        title="Participation Timeline Comparison",
        ylabel="Participating",
    )
    _line_chart(
        {
            name: result["audit_frame"]["weighted_return_contribution"].cumsum()
            for name, result in results.items()
        },
        output_dir / "return_contribution_comparison.png",
        title="Cumulative Weighted Return Contribution",
        ylabel="Contribution",
    )
    _line_chart(
        {
            name: result["audit_frame"]["defensive_state"].astype(float)
            for name, result in results.items()
        },
        output_dir / "defensive_state_comparison.png",
        title="Defensive State Comparison",
        ylabel="Defensive",
    )
    _state_chart(results, output_dir / "candidate_signal_comparison.png")


def _line_chart(
    series: dict[str, pd.Series],
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(series)
    axis = frame.plot(figsize=(11, 5))
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def _state_chart(results: dict[str, dict[str, Any]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    state_map = {
        "strong_trend": 3.0,
        "return_engine_conservative_recovery": 2.0,
        "recovery_high": 2.0,
        "recovery_low": 1.5,
        "rejected_recovery_high": 1.0,
        "rejected_recovery_low": 1.0,
        "defensive": 0.0,
    }
    frame = pd.DataFrame(
        {
            name: result["signal_state"].astype(str).map(state_map).fillna(0.0)
            for name, result in results.items()
        }
    )
    axis = frame.plot(figsize=(11, 5))
    axis.set_title("Candidate Signal State Comparison")
    axis.set_ylabel("Encoded Signal State")
    axis.grid(True, alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/return_engine_substitution_audit")),
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_return_engine_substitution_audit(output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()
