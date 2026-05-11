"""Compare return-engine candidates inside the locked constellation frontier.

This harness changes only the return_engine sleeve and keeps the rest of the
architecture fixed: static role weights, non-return-engine allocators,
asymmetric pacing, deterministic next-bar execution, and the locked
return_engine_conservative_recovery behavior.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

import matplotlib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allocator_registry import AllocatorConfig, load_allocator_config
from run_constellation import (
    allocator_weights_from_roles,
    build_weighted_constellation,
)
from run_recovery_persistence_comparison import _format_pct
from run_recovery_quality_comparison import quality_diagnostics
from run_return_engine_defensive_comparison import (
    _return_engine_diagnostics,
    build_return_engine_defensive_frames,
)
from run_staged_participation_comparison import (
    _exposure_distribution,
    _exposure_distribution_chart,
    _run_allocator_from_frames,
)
from run_trend_structure_comparison import (
    ROLE_WEIGHTS,
    TrendStructureComparisonError,
    _comparison_chart,
    _count_changes,
    _drawdown_curve,
    _mean_diagnostic,
    _prepare_allocator_data,
)
from run_ura_sgov_backtest import _json_ready_metrics

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.metrics import MetricsEngine

matplotlib.use("Agg")

NON_RETURN_ALLOCATORS = (
    "URA_SGOV",
    "MOO_SGOV",
    "EEM_UUP",
    "BDRY_SGOV",
    "FXA_FXY",
)

RETURN_ENGINE_CANDIDATES = (
    ("USD_UUP", "USD", "UUP"),
    ("QQQ_SGOV", "QQQ", "SGOV"),
    ("SOXX_SGOV", "SOXX", "SGOV"),
    ("TQQQ_SGOV", "TQQQ", "SGOV"),
    ("IBIT_SGOV", "IBIT", "SGOV"),
)

REFERENCE_TICKERS = ("SPY", "BTC-USD")


class CandidateComparisonDataLoader(YahooFinanceDataLoader):
    """Comparison-only loader that extends the supported ticker allowlist."""

    allowed_tickers: ClassVar[frozenset[str]] = (
        YahooFinanceDataLoader.allowed_tickers
        | {"QQQ", "SOXX", "TQQQ", "IBIT", "SPY", "BTC-USD"}
    )


class ReturnEngineCandidateComparisonError(RuntimeError):
    """Raised when return-engine candidate comparison cannot complete."""


def run_return_engine_candidate_comparison(
    *,
    output_dir: Path = Path("outputs/return_engine_candidate_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run return-engine candidate comparison and write outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or CandidateComparisonDataLoader()
    non_return_configs = [load_allocator_config(name) for name in NON_RETURN_ALLOCATORS]

    rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    curves: dict[str, pd.Series] = {}
    drawdowns: dict[str, pd.Series] = {}
    exposure_distributions: dict[str, pd.Series] = {}
    contribution_rows: list[dict[str, Any]] = []
    candidate_results: dict[str, dict[str, Any]] = {}

    for candidate_name, risk_on, risk_off in RETURN_ENGINE_CANDIDATES:
        config = candidate_config(candidate_name, risk_on, risk_off)
        try:
            result = _run_candidate(
                return_engine_config=config,
                non_return_configs=non_return_configs,
                loader=loader,
                initial_cash=initial_cash,
            )
        except TrendStructureComparisonError as exc:
            result = _skipped_candidate_result(
                config=config,
                loader=loader,
                reason=str(exc),
            )
        candidate_results[candidate_name] = result
        rows.append(result["summary"])
        coverage_rows.append(result["coverage"])
        if result["constellation_ledger"] is not None:
            ledger = result["constellation_ledger"]
            curves[candidate_name] = ledger["portfolio_value"]
            drawdowns[candidate_name] = _drawdown_curve(ledger["portfolio_value"])
            exposure_distributions[candidate_name] = _exposure_distribution(
                result["exposure_frames"]
            )
            contribution_rows.append(
                {
                    "candidate": candidate_name,
                    "return_engine_drawdown_contribution": result["summary"][
                        "return_engine_drawdown_contribution"
                    ],
                    "return_engine_recovery_contribution": result["summary"][
                        "return_engine_recovery_contribution"
                    ],
                }
            )

    summary = pd.DataFrame(rows)
    summary = _add_correlation_columns(summary, candidate_results, loader)
    summary.to_csv(output_dir / "summary.csv", index=False)
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(output_dir / "candidate_data_coverage.csv", index=False)
    _write_report(summary, output_dir / "return_engine_candidate_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Return-Engine Candidate Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Return-Engine Candidate Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Return-Engine Candidate Underwater Comparison",
        ylabel="Underwater",
    )
    _exposure_distribution_chart(
        exposure_distributions,
        output_dir / "exposure_distribution_comparison.png",
    )
    _return_engine_contribution_chart(
        pd.DataFrame(contribution_rows),
        output_dir / "return_engine_contribution_comparison.png",
    )
    return summary


def candidate_config(
    allocator_name: str,
    risk_on_ticker: str,
    risk_off_ticker: str,
) -> AllocatorConfig:
    """Create a comparison-only return-engine allocator config."""
    return AllocatorConfig(
        allocator_name=allocator_name,
        risk_on_ticker=risk_on_ticker,
        risk_off_ticker=risk_off_ticker,
        signal_structure="trend_no_neutral",
        pacing_parameters={
            "max_step": 0.10,
            "max_step_up": 0.20,
            "max_step_down": 0.10,
        },
        start_date="2021-01-01",
        benchmark_definitions=(),
        allocator_role="return_engine",
    )


def _run_candidate(
    *,
    return_engine_config: AllocatorConfig,
    non_return_configs: list[AllocatorConfig],
    loader: YahooFinanceDataLoader,
    initial_cash: float,
) -> dict[str, Any]:
    configs = [return_engine_config, *non_return_configs]
    roles = {config.allocator_name: config.allocator_role for config in configs}
    allocator_weights = allocator_weights_from_roles(
        allocator_names=[config.allocator_name for config in configs],
        allocator_roles=roles,
        role_weights=ROLE_WEIGHTS,
    )
    prepared = {
        config.allocator_name: _prepare_allocator_data(config, data_loader=loader)
        for config in configs
    }

    ledgers: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    exposures: dict[str, pd.DataFrame] = {}
    diagnostics: list[dict[str, float | None]] = []
    for config in configs:
        signal_frame, exposure_frame, brake_frame = (
            build_return_engine_defensive_frames(
                "return_engine_conservative_recovery",
                roles[config.allocator_name],
                prepared[config.allocator_name]["indicators"],
            )
        )
        result = _run_allocator_from_frames(
            config=config,
            risk_on=prepared[config.allocator_name]["risk_on"],
            risk_off=prepared[config.allocator_name]["risk_off"],
            signal_frame=signal_frame,
            exposure_frame=exposure_frame,
            initial_cash=initial_cash,
        )
        ledgers[config.allocator_name] = result["portfolio_ledger"]
        signals[config.allocator_name] = signal_frame
        exposures[config.allocator_name] = exposure_frame
        diagnostics.append(
            quality_diagnostics(
                prepared[config.allocator_name]["indicators"],
                signal_frame,
                exposure_frame,
            )
        )
        if config.allocator_role == "return_engine":
            return_engine_brake = brake_frame

    constellation = build_weighted_constellation(
        ledgers,
        allocator_weights=allocator_weights,
        allocator_roles=roles,
        initial_value=initial_cash,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(constellation)))
    summary = _summary_row(
        candidate_name=return_engine_config.allocator_name,
        metrics=metrics,
        signals=signals,
        exposures=exposures,
        diagnostics=diagnostics,
        return_engine_diagnostics=_return_engine_diagnostics(
            ledger=ledgers[return_engine_config.allocator_name],
            signal_frame=signals[return_engine_config.allocator_name],
            brake_frame=return_engine_brake,
            weight=allocator_weights[return_engine_config.allocator_name],
        ),
        constellation=constellation,
    )
    return {
        "constellation_ledger": constellation,
        "status": "completed",
        "summary": summary,
        "coverage": _coverage_row(return_engine_config.allocator_name, constellation),
        "exposure_frames": exposures,
        "return_engine_ledger": ledgers[return_engine_config.allocator_name],
    }


def _skipped_candidate_result(
    *,
    config: AllocatorConfig,
    loader: YahooFinanceDataLoader,
    reason: str,
) -> dict[str, Any]:
    coverage = _raw_coverage_row(config, loader, status="insufficient_history")
    summary = {
        "candidate": config.allocator_name,
        "CAGR": None,
        "total_return": None,
        "max_drawdown": None,
        "Sharpe": None,
        "Sortino": None,
        "ulcer_index": None,
        "time_underwater": None,
        "average_exposure": None,
        "percentage_time_full_exposure": None,
        "percentage_time_partial_exposure": None,
        "percentage_time_defensive": None,
        "number_of_regime_changes": None,
        "number_of_exposure_changes": None,
        "percentage_major_rallies_captured": None,
        "failed_recovery_exposure_cost": None,
        "start_date_used": coverage["start_date_used"],
        "end_date_used": coverage["end_date_used"],
        "data_coverage_days": coverage["data_coverage_days"],
        "return_engine_drawdown_contribution": None,
        "return_engine_recovery_contribution": None,
        "brake_trigger_count": None,
        "average_brake_duration": None,
        "recovery_cooldown_days": None,
        "skip_reason": reason,
    }
    return {
        "constellation_ledger": None,
        "status": "skipped",
        "summary": summary,
        "coverage": coverage,
        "exposure_frames": {},
        "return_engine_ledger": None,
    }


def _summary_row(
    *,
    candidate_name: str,
    metrics: dict[str, float | None],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    diagnostics: list[dict[str, float | None]],
    return_engine_diagnostics: dict[str, float | int | None],
    constellation: pd.DataFrame,
) -> dict[str, Any]:
    all_exposure = pd.concat(
        [frame["final_target_exposure"].astype(float) for frame in exposures.values()]
    )
    return {
        "candidate": candidate_name,
        "CAGR": metrics.get("cagr"),
        "total_return": metrics.get("total_return"),
        "max_drawdown": metrics.get("max_drawdown"),
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "ulcer_index": metrics.get("ulcer_index"),
        "time_underwater": metrics.get("time_underwater_pct"),
        "average_exposure": float(all_exposure.mean()),
        "percentage_time_full_exposure": float((all_exposure == 1.0).mean()),
        "percentage_time_partial_exposure": float(
            ((all_exposure > 0.0) & (all_exposure < 1.0)).mean()
        ),
        "percentage_time_defensive": float((all_exposure == 0.0).mean()),
        "number_of_regime_changes": sum(
            _count_changes(frame["trend_state"]) for frame in signals.values()
        ),
        "number_of_exposure_changes": sum(
            _count_changes(frame["final_target_exposure"])
            for frame in exposures.values()
        ),
        "percentage_major_rallies_captured": _mean_diagnostic(
            diagnostics,
            "percentage_major_rallies_captured",
        ),
        "failed_recovery_exposure_cost": _mean_diagnostic(
            diagnostics,
            "failed_recovery_exposure_cost",
        ),
        "start_date_used": constellation.index.min().date().isoformat(),
        "end_date_used": constellation.index.max().date().isoformat(),
        "data_coverage_days": int(len(constellation)),
        **return_engine_diagnostics,
    }


def _coverage_row(candidate_name: str, constellation: pd.DataFrame) -> dict[str, Any]:
    return {
        "candidate": candidate_name,
        "start_date_used": constellation.index.min().date().isoformat(),
        "end_date_used": constellation.index.max().date().isoformat(),
        "data_coverage_days": int(len(constellation)),
        "status": "completed",
    }


def _raw_coverage_row(
    config: AllocatorConfig,
    loader: YahooFinanceDataLoader,
    *,
    status: str,
) -> dict[str, Any]:
    try:
        risk_on = loader.fetch_ohlcv(config.risk_on_ticker, start=config.start_date)
        risk_off = loader.fetch_ohlcv(config.risk_off_ticker, start=config.start_date)
        overlap = risk_on.index.intersection(risk_off.index).sort_values()
    except Exception:
        overlap = pd.DatetimeIndex([])
    return {
        "candidate": config.allocator_name,
        "start_date_used": (
            overlap.min().date().isoformat() if len(overlap) else None
        ),
        "end_date_used": overlap.max().date().isoformat() if len(overlap) else None,
        "data_coverage_days": int(len(overlap)),
        "status": status,
    }


def _add_correlation_columns(
    summary: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    loader: YahooFinanceDataLoader,
) -> pd.DataFrame:
    enriched = summary.copy()
    baseline_returns = results["USD_UUP"]["constellation_ledger"]["daily_return"]
    enriched["correlation_to_baseline"] = [
        None
        if results[candidate]["constellation_ledger"] is None
        else _aligned_correlation(
            results[candidate]["constellation_ledger"]["daily_return"],
            baseline_returns,
        )
        for candidate in enriched["candidate"]
    ]
    enriched["correlation_to_SPY"] = [
        None
        if results[candidate]["constellation_ledger"] is None
        else
        _reference_correlation(
            results[candidate]["constellation_ledger"]["daily_return"],
            "SPY",
            loader,
        )
        for candidate in enriched["candidate"]
    ]
    enriched["correlation_to_BTC_if_available"] = [
        None
        if results[candidate]["constellation_ledger"] is None
        else
        _reference_correlation(
            results[candidate]["constellation_ledger"]["daily_return"],
            "BTC-USD",
            loader,
        )
        for candidate in enriched["candidate"]
    ]
    return enriched


def _reference_correlation(
    returns: pd.Series,
    ticker: str,
    loader: YahooFinanceDataLoader,
) -> float | None:
    try:
        reference = loader.fetch_ohlcv(ticker)
    except Exception:
        return None
    reference_returns = reference["close"].astype(float).pct_change().dropna()
    return _aligned_correlation(returns, reference_returns)


def _aligned_correlation(left: pd.Series, right: pd.Series) -> float | None:
    frame = pd.concat([left.astype(float), right.astype(float)], axis=1).dropna()
    if len(frame) < 2:
        return None
    return float(frame.iloc[:, 0].corr(frame.iloc[:, 1]))


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    baseline = summary.loc[summary["candidate"] == "USD_UUP"].iloc[0]
    lines = [
        "# Return-Engine Candidate Comparison",
        "",
        "This report compares return-engine candidates while holding the locked "
        "Constellation architecture constant.",
        "It is structural research, not optimization or parameter search.",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Diagnostics",
        "",
        _diagnostic_lines(summary, baseline),
        "",
        "## Interpretation",
        "",
        "Candidates with short histories, especially IBIT, must be interpreted "
        "as short-overlap diagnostics rather than full-history conclusions.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _diagnostic_lines(summary: pd.DataFrame, baseline: pd.Series) -> str:
    lines: list[str] = []
    for _, row in summary.iterrows():
        if pd.isna(row["CAGR"]):
            lines.append(
                "- "
                f"{row['candidate']}: skipped "
                f"({row.get('skip_reason', 'insufficient history')})"
            )
            continue
        cagr_delta = float(row["CAGR"]) - float(baseline["CAGR"])
        drawdown_delta = abs(float(row["max_drawdown"])) - abs(
            float(baseline["max_drawdown"])
        )
        flags = []
        if row["CAGR"] >= 0.20:
            flags.append("exceeds 20% CAGR")
        if abs(float(row["max_drawdown"])) < 0.35:
            flags.append("drawdown below 35%")
        if abs(float(row["max_drawdown"])) <= 0.30:
            flags.append("near/below 30% drawdown")
        if row["Sharpe"] > baseline["Sharpe"] and row["Sortino"] > baseline["Sortino"]:
            flags.append("better Sharpe/Sortino")
        if cagr_delta > 0.0 and drawdown_delta > 0.03:
            flags.append("return bought with larger drawdown")
        if row["data_coverage_days"] < baseline["data_coverage_days"] * 0.75:
            flags.append("short-overlap history")
        lines.append(
            "- "
            f"{row['candidate']}: CAGR delta {_format_pct(cagr_delta)}, "
            f"drawdown delta {_format_pct(drawdown_delta)}, "
            f"coverage {int(row['data_coverage_days'])} days"
            f"{' [' + ', '.join(flags) + ']' if flags else ''}"
        )
    return "\n".join(lines)


def _return_engine_contribution_chart(frame: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    data = frame.set_index("candidate")
    axis = data.plot(kind="bar", figsize=(10, 5))
    axis.set_title("Return-Engine Contribution Comparison")
    axis.set_ylabel("Weighted Return Contribution")
    axis.grid(True, axis="y", alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/return_engine_candidate_comparison")),
    )
    parser.add_argument(
        "--initial-cash",
        "--initial_cash",
        type=float,
        default=100_000.0,
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_return_engine_candidate_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
