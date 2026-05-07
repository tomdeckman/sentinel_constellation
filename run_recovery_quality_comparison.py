"""Compare deterministic recovery quality filters.

This harness keeps recovery quality filtering local. It reuses existing
allocator configs, asymmetric pacing, deterministic execution, metrics, and
static role-based constellation construction.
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

from allocator_registry import AllocatorConfig, load_allocator_config
from run_constellation import (
    allocator_weights_from_roles,
    build_weighted_constellation,
    load_allocator_roles,
)
from run_recovery_persistence_comparison import _format_pct
from run_staged_participation_comparison import (
    _average_boolean_run_length,
    _exposure_distribution,
    _exposure_distribution_chart,
    _momentum_score_from_returns,
    _regime_state_for_exposure,
    _run_allocator_from_frames,
    _safe_ratio,
)
from run_trend_structure_comparison import (
    ACTIVE_ALLOCATORS,
    ROLE_WEIGHTS,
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

QUALITY_STRUCTURES = (
    "staged_progressive_recovery_baseline",
    "recovery_quality_short_momentum",
    "recovery_quality_drawdown_floor",
    "recovery_quality_sustained_rebound",
    "recovery_quality_breadth_quorum",
    "recovery_quality_combined",
)


class RecoveryQualityComparisonError(RuntimeError):
    """Raised when recovery quality comparison cannot complete."""


def run_recovery_quality_comparison(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/recovery_quality_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run fixed recovery quality filters and write comparison outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()
    configs = [load_allocator_config(name) for name in allocator_names]
    roles = load_allocator_roles(list(allocator_names))
    allocator_weights = allocator_weights_from_roles(
        allocator_names=list(allocator_names),
        allocator_roles=roles,
        role_weights=ROLE_WEIGHTS,
    )
    prepared = {
        config.allocator_name: _prepare_allocator_data(config, data_loader=loader)
        for config in configs
    }

    rows: list[dict[str, Any]] = []
    curves: dict[str, pd.Series] = {}
    drawdowns: dict[str, pd.Series] = {}
    exposure_distributions: dict[str, pd.Series] = {}
    quality_timelines: dict[str, pd.Series] = {}
    for structure_name in QUALITY_STRUCTURES:
        result = _run_structure(
            structure_name=structure_name,
            configs=configs,
            prepared=prepared,
            allocator_weights=allocator_weights,
            roles=roles,
            initial_cash=initial_cash,
        )
        rows.append(result["summary"])
        ledger = result["constellation_ledger"]
        curves[structure_name] = ledger["portfolio_value"]
        drawdowns[structure_name] = _drawdown_curve(ledger["portfolio_value"])
        exposure_distributions[structure_name] = _exposure_distribution(
            result["exposure_frames"]
        )
        quality_timelines[structure_name] = _quality_timeline(
            result["signal_frames"]
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(summary, output_dir / "recovery_quality_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Recovery Quality Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Recovery Quality Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Recovery Quality Underwater Comparison",
        ylabel="Underwater",
    )
    _exposure_distribution_chart(
        exposure_distributions,
        output_dir / "exposure_distribution_comparison.png",
    )
    _comparison_chart(
        quality_timelines,
        output_dir / "recovery_quality_timeline.png",
        title="Recovery Quality Timeline",
        ylabel="Share of Allocators in Accepted Recovery",
    )
    return summary


def build_recovery_quality_frames(
    structure_name: str,
    indicators: pd.DataFrame,
    *,
    breadth_quorum: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build local signal/exposure frames for one quality filter."""
    if structure_name not in QUALITY_STRUCTURES:
        raise RecoveryQualityComparisonError(
            f"Unknown recovery quality structure: {structure_name}"
        )
    rows: list[dict[str, str | int]] = []
    exposures: list[dict[str, float | str]] = []
    return_60d = indicators["close"].pct_change(60)
    return_20d = indicators["close"].pct_change(20)
    return_10d = indicators["close"].pct_change(10)
    drawdown_60d = (
        indicators["close"] / indicators["close"].rolling(60, min_periods=1).max()
        - 1.0
    )
    quorum = (
        breadth_quorum.reindex(indicators.index).fillna(False)
        if breadth_quorum is not None
        else None
    )
    for timestamp, row in indicators.iterrows():
        close = float(row["close"])
        sma_200 = float(row["sma_200"])
        ret_60 = float(return_60d.loc[timestamp])
        ret_20 = float(return_20d.loc[timestamp])
        ret_10 = float(return_10d.loc[timestamp])
        dd_60 = float(drawdown_60d.loc[timestamp])
        base_state, base_exposure = _base_progressive_state(
            above_sma=close > sma_200,
            return_60d=ret_60,
        )
        allowed = _quality_filter_allowed(
            structure_name=structure_name,
            base_state=base_state,
            return_20d=ret_20,
            return_10d=ret_10,
            drawdown_60d=dd_60,
            quorum=bool(quorum.loc[timestamp]) if quorum is not None else False,
        )
        state = base_state
        target = base_exposure
        if base_state.startswith("recovery") and not allowed:
            state = f"rejected_{base_state}"
            target = 0.0
        rows.append(
            {
                "regime_state": _regime_state_for_exposure(target),
                "momentum_score": _momentum_score_from_returns(row),
                "trend_state": state,
                "drawdown_state": "normal",
            }
        )
        exposures.append(
            {
                "regime_state": _regime_state_for_exposure(target),
                "raw_target_exposure": target,
                "drawdown_cap": 1.0,
                "final_target_exposure": target,
                "reason": state,
            }
        )
    return (
        pd.DataFrame(rows, index=indicators.index),
        pd.DataFrame(exposures, index=indicators.index),
    )


def _base_progressive_state(
    *,
    above_sma: bool,
    return_60d: float,
) -> tuple[str, float]:
    if above_sma:
        return "strong_trend", 1.0
    if return_60d > 0.20:
        return "recovery_high", 0.75
    if return_60d > 0.10:
        return "recovery_low", 0.5
    return "defensive", 0.0


def _quality_filter_allowed(
    *,
    structure_name: str,
    base_state: str,
    return_20d: float,
    return_10d: float,
    drawdown_60d: float,
    quorum: bool,
) -> bool:
    if not base_state.startswith("recovery"):
        return True
    if structure_name == "staged_progressive_recovery_baseline":
        return True
    if structure_name == "recovery_quality_short_momentum":
        return return_20d > 0.0
    if structure_name == "recovery_quality_drawdown_floor":
        return drawdown_60d > -0.15
    if structure_name == "recovery_quality_sustained_rebound":
        return return_20d > 0.0 and return_10d > -0.03
    if structure_name == "recovery_quality_breadth_quorum":
        return quorum
    return return_20d > 0.0 and return_10d > -0.03 and drawdown_60d > -0.15


def _run_structure(
    *,
    structure_name: str,
    configs: list[AllocatorConfig],
    prepared: dict[str, dict[str, pd.DataFrame]],
    allocator_weights: dict[str, float],
    roles: dict[str, str | None],
    initial_cash: float,
) -> dict[str, Any]:
    breadth = (
        _breadth_quorum(prepared)
        if structure_name == "recovery_quality_breadth_quorum"
        else {}
    )
    ledgers: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    exposures: dict[str, pd.DataFrame] = {}
    diagnostics: list[dict[str, float | None]] = []
    for config in configs:
        data = prepared[config.allocator_name]
        signal_frame, exposure_frame = build_recovery_quality_frames(
            structure_name,
            data["indicators"],
            breadth_quorum=breadth.get(config.allocator_name),
        )
        result = _run_allocator_from_frames(
            config=config,
            risk_on=data["risk_on"],
            risk_off=data["risk_off"],
            signal_frame=signal_frame,
            exposure_frame=exposure_frame,
            initial_cash=initial_cash,
        )
        ledgers[config.allocator_name] = result["portfolio_ledger"]
        signals[config.allocator_name] = signal_frame
        exposures[config.allocator_name] = exposure_frame
        diagnostics.append(
            quality_diagnostics(data["indicators"], signal_frame, exposure_frame)
        )

    constellation = build_weighted_constellation(
        ledgers,
        allocator_weights=allocator_weights,
        allocator_roles=roles,
        initial_value=initial_cash,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(constellation)))
    return {
        "constellation_ledger": constellation,
        "signal_frames": signals,
        "exposure_frames": exposures,
        "summary": _summary_row(
            structure_name=structure_name,
            metrics=metrics,
            signals=signals,
            exposures=exposures,
            diagnostics=diagnostics,
        ),
    }


def _breadth_quorum(
    prepared: dict[str, dict[str, pd.DataFrame]],
) -> dict[str, pd.Series]:
    baseline_recovery: dict[str, pd.Series] = {}
    for allocator_name, data in prepared.items():
        signal_frame, _ = build_recovery_quality_frames(
            "staged_progressive_recovery_baseline",
            data["indicators"],
        )
        baseline_recovery[allocator_name] = signal_frame["trend_state"].astype(
            str
        ).str.startswith("recovery")
    recovery_matrix = (
        pd.DataFrame(baseline_recovery).astype("boolean").fillna(False).astype(bool)
    )
    quorum = recovery_matrix.sum(axis=1) >= 2
    return {
        allocator_name: quorum.reindex(series.index).fillna(False)
        for allocator_name, series in baseline_recovery.items()
    }


def quality_diagnostics(
    indicators: pd.DataFrame,
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
) -> dict[str, float | None]:
    """Calculate quality, rejection, and failed recovery diagnostics."""
    exposure = exposure_frame["final_target_exposure"].astype(float)
    state = signal_frame["trend_state"].astype(str)
    accepted = state.str.startswith("recovery")
    rejected = state.str.startswith("rejected_recovery")
    recovery_candidates = accepted | rejected
    future_60d = indicators["close"].shift(-60) / indicators["close"] - 1.0
    future_20d = indicators["close"].shift(-20) / indicators["close"] - 1.0
    major_rallies = future_60d > 0.15
    failed_recovery = accepted & (future_20d < 0.0)
    false_positive_rate = _safe_ratio(int(failed_recovery.sum()), int(accepted.sum()))
    return {
        "percentage_major_rallies_captured": _safe_ratio(
            int((major_rallies & (exposure > 0.0)).sum()),
            int(major_rallies.sum()),
        ),
        "recovery_participation_effectiveness": _mean_or_none(exposure[accepted]),
        "recovery_exposure_efficiency": _safe_ratio(
            float(exposure[accepted].sum()),
            int(accepted.sum()),
        ),
        "failed_recovery_exposure_cost": _failed_recovery_cost(
            exposure=exposure,
            future_20d=future_20d,
            failed_recovery=failed_recovery,
        ),
        "recovery_false_positive_rate": false_positive_rate,
        "recovery_filter_rejection_rate": _safe_ratio(
            int(rejected.sum()),
            int(recovery_candidates.sum()),
        ),
        "average_recovery_duration": _average_boolean_run_length(accepted),
    }


def _summary_row(
    *,
    structure_name: str,
    metrics: dict[str, float | None],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    diagnostics: list[dict[str, float | None]],
) -> dict[str, Any]:
    all_exposure = pd.concat(
        [frame["final_target_exposure"].astype(float) for frame in exposures.values()]
    )
    return {
        "structure_name": structure_name,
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
        "recovery_participation_effectiveness": _mean_diagnostic(
            diagnostics,
            "recovery_participation_effectiveness",
        ),
        "recovery_exposure_efficiency": _mean_diagnostic(
            diagnostics,
            "recovery_exposure_efficiency",
        ),
        "failed_recovery_exposure_cost": _mean_diagnostic(
            diagnostics,
            "failed_recovery_exposure_cost",
        ),
        "recovery_false_positive_rate": _mean_diagnostic(
            diagnostics,
            "recovery_false_positive_rate",
        ),
        "recovery_filter_rejection_rate": _mean_diagnostic(
            diagnostics,
            "recovery_filter_rejection_rate",
        ),
        "average_recovery_duration": _mean_diagnostic(
            diagnostics,
            "average_recovery_duration",
        ),
    }


def _failed_recovery_cost(
    *,
    exposure: pd.Series,
    future_20d: pd.Series,
    failed_recovery: pd.Series,
) -> float | None:
    costs = (exposure * future_20d).loc[failed_recovery].dropna()
    if costs.empty:
        return None
    return float(costs.mean())


def _mean_or_none(series: pd.Series) -> float | None:
    values = series.dropna()
    if values.empty:
        return None
    return float(values.mean())


def _quality_timeline(signals: dict[str, pd.DataFrame]) -> pd.Series:
    states = pd.DataFrame(
        {
            name: frame["trend_state"].astype(str).str.startswith("recovery")
            for name, frame in signals.items()
        }
    )
    return states.mean(axis=1)


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    baseline = summary.loc[
        summary["structure_name"] == "staged_progressive_recovery_baseline"
    ].iloc[0]
    lines = [
        "# Recovery Quality Comparison",
        "",
        "This report compares fixed recovery quality filters.",
        "It is structural experimentation, not optimization.",
        "",
        "## Structures",
        "",
        "- staged_progressive_recovery_baseline: unfiltered progressive recovery",
        "- recovery_quality_short_momentum: require 20-day return > 0%",
        "- recovery_quality_drawdown_floor: require 60-day drawdown better than -15%",
        "- recovery_quality_sustained_rebound: require 20d > 0% and 10d > -3%",
        "- recovery_quality_breadth_quorum: require at least two allocators recovering",
        "- recovery_quality_combined: require momentum and drawdown quality",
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
        "Quality filters should reduce failed recovery cost without simply "
        "abandoning recovery participation. Breadth confirmation is useful only if "
        "it improves quality more than it suppresses isolated but valid rebounds.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _diagnostic_lines(summary: pd.DataFrame, baseline: pd.Series) -> str:
    lines: list[str] = []
    for _, row in summary.iterrows():
        capture_delta = _numeric_delta(
            row["percentage_major_rallies_captured"],
            baseline["percentage_major_rallies_captured"],
        )
        drawdown_delta = _numeric_delta(
            abs(float(row["max_drawdown"])),
            abs(float(baseline["max_drawdown"])),
        )
        cagr_delta = _numeric_delta(row["CAGR"], baseline["CAGR"])
        rejection_rate = row["recovery_filter_rejection_rate"]
        suppresses = not pd.isna(rejection_rate) and rejection_rate > 0.50
        failed_cost = row["failed_recovery_exposure_cost"]
        baseline_failed_cost = baseline["failed_recovery_exposure_cost"]
        improves_quality = (
            not pd.isna(failed_cost)
            and not pd.isna(baseline_failed_cost)
            and failed_cost >= baseline_failed_cost
        )
        sharpe_quality = (
            not pd.isna(row["Sharpe"])
            and not pd.isna(baseline["Sharpe"])
            and row["Sharpe"] >= baseline["Sharpe"]
            and cagr_delta is not None
            and cagr_delta > -0.01
        )
        lines.append(
            "- "
            f"{row['structure_name']}: capture delta {_format_pct(capture_delta)}, "
            f"drawdown delta {_format_pct(drawdown_delta)}, "
            f"failed cost {_format_pct(row['failed_recovery_exposure_cost'])}"
            f"{' [suppresses recovery]' if suppresses else ''}"
            f"{' [quality improvement]' if improves_quality else ''}"
            f"{' [Sharpe/Sortino candidate]' if sharpe_quality else ''}"
        )
    return "\n".join(lines)


def _numeric_delta(value: Any, baseline: Any) -> float | None:
    if pd.isna(value) or pd.isna(baseline):
        return None
    return float(value) - float(baseline)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/recovery_quality_comparison")),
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
    run_recovery_quality_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
