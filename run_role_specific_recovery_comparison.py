"""Compare deterministic role-specific recovery participation structures.

This harness keeps role-specific recovery behavior local to this file. It
reuses existing allocator configs, static role weights, asymmetric pacing,
deterministic next-bar execution, portfolio accounting, and metrics.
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
from run_recovery_quality_comparison import (
    _base_progressive_state,
    _mean_or_none,
    _numeric_delta,
    build_recovery_quality_frames,
    quality_diagnostics,
)
from run_staged_participation_comparison import (
    _average_boolean_run_length,
    _exposure_distribution,
    _exposure_distribution_chart,
    _momentum_score_from_returns,
    _regime_state_for_exposure,
    _run_allocator_from_frames,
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

ROLE_RECOVERY_STRUCTURES = (
    "recovery_quality_combined_baseline",
    "return_engine_aggressive_recovery",
    "stabilizer_defensive_recovery",
    "diversifier_filtered_recovery",
    "asymmetric_role_recovery",
)


class RoleSpecificRecoveryComparisonError(RuntimeError):
    """Raised when role-specific recovery comparison cannot complete."""


def run_role_specific_recovery_comparison(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/role_specific_recovery_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run fixed role-specific recovery structures and write outputs."""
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
    role_timelines: dict[str, pd.Series] = {}
    for structure_name in ROLE_RECOVERY_STRUCTURES:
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
        role_timelines[structure_name] = _role_weighted_exposure_timeline(
            result["exposure_frames"],
            allocator_weights,
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(summary, output_dir / "role_specific_recovery_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Role-Specific Recovery Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Role-Specific Recovery Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Role-Specific Recovery Underwater Comparison",
        ylabel="Underwater",
    )
    _exposure_distribution_chart(
        exposure_distributions,
        output_dir / "exposure_distribution_comparison.png",
    )
    _comparison_chart(
        role_timelines,
        output_dir / "role_exposure_timeline.png",
        title="Role-Weighted Exposure Timeline",
        ylabel="Role-Weighted Allocator Exposure",
    )
    return summary


def build_role_specific_recovery_frames(
    structure_name: str,
    allocator_role: str | None,
    indicators: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build local signal/exposure frames for one structure and role."""
    if structure_name not in ROLE_RECOVERY_STRUCTURES:
        raise RoleSpecificRecoveryComparisonError(
            f"Unknown role-specific recovery structure: {structure_name}"
        )

    policy = _policy_for_role(structure_name, allocator_role)
    if policy == "combined":
        return build_recovery_quality_frames("recovery_quality_combined", indicators)
    if policy == "progressive":
        return build_recovery_quality_frames(
            "staged_progressive_recovery_baseline",
            indicators,
        )
    if policy == "strict_diversifier":
        return _build_custom_quality_frames(indicators, drawdown_floor=-0.10)
    return _build_strong_trend_only_frames(indicators)


def _policy_for_role(structure_name: str, allocator_role: str | None) -> str:
    if structure_name == "recovery_quality_combined_baseline":
        return "combined"
    if structure_name in {
        "return_engine_aggressive_recovery",
        "asymmetric_role_recovery",
    }:
        if allocator_role == "return_engine":
            return "progressive"
        if allocator_role == "stabilizer":
            return "strong_trend_only"
        return "combined"
    if structure_name == "stabilizer_defensive_recovery":
        return "strong_trend_only" if allocator_role == "stabilizer" else "combined"
    if structure_name == "diversifier_filtered_recovery":
        if allocator_role == "diversifier":
            return "strict_diversifier"
        return "combined"
    raise RoleSpecificRecoveryComparisonError(
        f"Unknown role-specific recovery structure: {structure_name}"
    )


def _build_custom_quality_frames(
    indicators: pd.DataFrame,
    *,
    drawdown_floor: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, str | int]] = []
    exposures: list[dict[str, float | str]] = []
    return_60d = indicators["close"].pct_change(60)
    return_20d = indicators["close"].pct_change(20)
    return_10d = indicators["close"].pct_change(10)
    drawdown_60d = (
        indicators["close"] / indicators["close"].rolling(60, min_periods=1).max()
        - 1.0
    )

    for timestamp, row in indicators.iterrows():
        close = float(row["close"])
        sma_200 = float(row["sma_200"])
        base_state, base_exposure = _base_progressive_state(
            above_sma=close > sma_200,
            return_60d=float(return_60d.loc[timestamp]),
        )
        allowed = (
            float(return_20d.loc[timestamp]) > 0.0
            and float(return_10d.loc[timestamp]) > -0.03
            and float(drawdown_60d.loc[timestamp]) > drawdown_floor
        )
        state = base_state
        target = base_exposure
        if base_state.startswith("recovery") and not allowed:
            state = f"rejected_{base_state}"
            target = 0.0
        rows.append(_signal_row(row, target, state))
        exposures.append(_exposure_row(target, state))

    return pd.DataFrame(rows, index=indicators.index), pd.DataFrame(
        exposures,
        index=indicators.index,
    )


def _build_strong_trend_only_frames(
    indicators: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, str | int]] = []
    exposures: list[dict[str, float | str]] = []
    for _, row in indicators.iterrows():
        target = 1.0 if float(row["close"]) > float(row["sma_200"]) else 0.0
        state = "strong_trend" if target == 1.0 else "defensive"
        rows.append(_signal_row(row, target, state))
        exposures.append(_exposure_row(target, state))
    return pd.DataFrame(rows, index=indicators.index), pd.DataFrame(
        exposures,
        index=indicators.index,
    )


def _signal_row(row: pd.Series, target: float, state: str) -> dict[str, str | int]:
    return {
        "regime_state": _regime_state_for_exposure(target),
        "momentum_score": _momentum_score_from_returns(row),
        "trend_state": state,
        "drawdown_state": "normal",
    }


def _exposure_row(target: float, state: str) -> dict[str, float | str]:
    return {
        "regime_state": _regime_state_for_exposure(target),
        "raw_target_exposure": target,
        "drawdown_cap": 1.0,
        "final_target_exposure": target,
        "reason": state,
    }


def _run_structure(
    *,
    structure_name: str,
    configs: list[AllocatorConfig],
    prepared: dict[str, dict[str, pd.DataFrame]],
    allocator_weights: dict[str, float],
    roles: dict[str, str | None],
    initial_cash: float,
) -> dict[str, Any]:
    ledgers: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    exposures: dict[str, pd.DataFrame] = {}
    diagnostics: list[dict[str, float | None]] = []
    for config in configs:
        data = prepared[config.allocator_name]
        allocator_role = roles.get(config.allocator_name)
        signal_frame, exposure_frame = build_role_specific_recovery_frames(
            structure_name,
            allocator_role,
            data["indicators"],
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
    role_diagnostics = _role_diagnostics(
        ledgers=ledgers,
        signals=signals,
        exposures=exposures,
        allocator_weights=allocator_weights,
        roles=roles,
    )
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
            role_diagnostics=role_diagnostics,
        ),
    }


def _role_diagnostics(
    *,
    ledgers: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    allocator_weights: dict[str, float],
    roles: dict[str, str | None],
) -> dict[str, float | None]:
    recovery_contributions: list[float] = []
    drawdown_contributions: list[float] = []
    recovery_durations: list[float] = []

    for allocator_name, ledger in ledgers.items():
        weight = allocator_weights[allocator_name]
        state = signals[allocator_name]["trend_state"].astype(str)
        recovery = (
            state.str.startswith("recovery")
            .reindex(ledger.index)
            .astype("boolean")
            .fillna(False)
            .astype(bool)
        )
        contribution = ledger["daily_return"].astype(float) * weight
        recovery_contributions.append(float(contribution.loc[recovery].sum()))
        drawdown_contributions.append(
            _role_drawdown_contribution(contribution, recovery=recovery)
        )
        duration = _average_boolean_run_length(recovery)
        if duration is not None:
            recovery_durations.append(duration)

    return {
        "role_specific_recovery_contribution": _mean_or_none(
            pd.Series(recovery_contributions, dtype=float)
        ),
        "role_specific_drawdown_contribution": _mean_or_none(
            pd.Series(drawdown_contributions, dtype=float)
        ),
        "role_specific_recovery_duration": _mean_or_none(
            pd.Series(recovery_durations, dtype=float)
        ),
    }


def _role_drawdown_contribution(
    contribution: pd.Series,
    *,
    recovery: pd.Series,
) -> float:
    losses = contribution.loc[recovery & (contribution < 0.0)]
    if losses.empty:
        return 0.0
    return float(losses.sum())


def _summary_row(
    *,
    structure_name: str,
    metrics: dict[str, float | None],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    diagnostics: list[dict[str, float | None]],
    role_diagnostics: dict[str, float | None],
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
        "role_specific_recovery_contribution": role_diagnostics[
            "role_specific_recovery_contribution"
        ],
        "role_specific_drawdown_contribution": role_diagnostics[
            "role_specific_drawdown_contribution"
        ],
        "role_specific_recovery_duration": role_diagnostics[
            "role_specific_recovery_duration"
        ],
    }


def _role_weighted_exposure_timeline(
    exposures: dict[str, pd.DataFrame],
    allocator_weights: dict[str, float],
) -> pd.Series:
    weighted = {
        name: frame["final_target_exposure"].astype(float) * allocator_weights[name]
        for name, frame in exposures.items()
    }
    return pd.DataFrame(weighted).sum(axis=1)


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    baseline = summary.loc[
        summary["structure_name"] == "recovery_quality_combined_baseline"
    ].iloc[0]
    lines = [
        "# Role-Specific Recovery Comparison",
        "",
        "This report compares fixed role-specific recovery participation rules.",
        "It preserves static role weights and is structural experimentation, not "
        "optimization.",
        "",
        "## Structures",
        "",
        "- recovery_quality_combined_baseline: combined quality filter for all roles",
        "- return_engine_aggressive_recovery: return engine unfiltered, "
        "diversifiers combined, stabilizer trend-only",
        "- stabilizer_defensive_recovery: stabilizer trend-only, others combined",
        "- diversifier_filtered_recovery: diversifiers use a tighter -10% "
        "60-day drawdown floor",
        "- asymmetric_role_recovery: return engine unfiltered, diversifiers "
        "combined, stabilizer trend-only",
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
        "Return engines are tested with looser recovery participation because "
        "their role is participation efficiency. Diversifiers are tested with "
        "stricter filtering to reduce failed rebounds. Stabilizers are tested "
        "with trend-only behavior because their role is survivability. Treat "
        "improvements cautiously when they come from materially higher average "
        "exposure or higher drawdown.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _diagnostic_lines(summary: pd.DataFrame, baseline: pd.Series) -> str:
    lines: list[str] = []
    for _, row in summary.iterrows():
        cagr_delta = _numeric_delta(row["CAGR"], baseline["CAGR"])
        drawdown_delta = _numeric_delta(
            abs(float(row["max_drawdown"])),
            abs(float(baseline["max_drawdown"])),
        )
        exposure_delta = _numeric_delta(
            row["average_exposure"],
            baseline["average_exposure"],
        )
        capture_delta = _numeric_delta(
            row["percentage_major_rallies_captured"],
            baseline["percentage_major_rallies_captured"],
        )
        higher_drawdown = drawdown_delta is not None and drawdown_delta > 0.02
        higher_exposure = exposure_delta is not None and exposure_delta > 0.03
        lines.append(
            "- "
            f"{row['structure_name']}: CAGR delta {_format_pct(cagr_delta)}, "
            f"capture delta {_format_pct(capture_delta)}, "
            f"drawdown delta {_format_pct(drawdown_delta)}, "
            f"exposure delta {_format_pct(exposure_delta)}, "
            "recovery contribution "
            f"{_format_pct(row['role_specific_recovery_contribution'])}"
            f"{' [higher drawdown]' if higher_drawdown else ''}"
            f"{' [higher exposure]' if higher_exposure else ''}"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/role_specific_recovery_comparison")),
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
    run_role_specific_recovery_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
