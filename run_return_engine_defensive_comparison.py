"""Compare targeted return-engine defensive brake structures.

This harness tests deterministic defensive brakes only for the return_engine
allocator role. It preserves static role weights, asymmetric pacing, existing
allocator configs, deterministic next-bar execution, and the locked
recovery_quality_combined frontier for all non-return-engine allocators.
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

RETURN_ENGINE_DEFENSIVE_STRUCTURES = (
    "recovery_quality_combined_baseline",
    "return_engine_failed_recovery_brake",
    "return_engine_drawdown_brake",
    "return_engine_two_step_defense",
    "return_engine_recovery_cooldown",
    "return_engine_conservative_recovery",
)


class ReturnEngineDefensiveComparisonError(RuntimeError):
    """Raised when return-engine defensive comparison cannot complete."""


def run_return_engine_defensive_comparison(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/return_engine_defensive_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run fixed return-engine defensive brake structures and write outputs."""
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
    brake_timelines: dict[str, pd.Series] = {}
    for structure_name in RETURN_ENGINE_DEFENSIVE_STRUCTURES:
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
        brake_timelines[structure_name] = _brake_timeline(result["brake_frames"])

    summary = _add_tradeoff_column(pd.DataFrame(rows))
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(summary, output_dir / "return_engine_defensive_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Return-Engine Defensive Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Return-Engine Defensive Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Return-Engine Defensive Underwater Comparison",
        ylabel="Underwater",
    )
    _exposure_distribution_chart(
        exposure_distributions,
        output_dir / "exposure_distribution_comparison.png",
    )
    _comparison_chart(
        brake_timelines,
        output_dir / "return_engine_brake_timeline.png",
        title="Return-Engine Brake Timeline",
        ylabel="Brake Active",
    )
    return summary


def build_return_engine_defensive_frames(
    structure_name: str,
    allocator_role: str | None,
    indicators: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build signal, exposure, and brake frames for one role-aware structure."""
    if structure_name not in RETURN_ENGINE_DEFENSIVE_STRUCTURES:
        raise ReturnEngineDefensiveComparisonError(
            f"Unknown return-engine defensive structure: {structure_name}"
        )
    if allocator_role != "return_engine" or structure_name.endswith("_baseline"):
        signal, exposure = build_recovery_quality_frames(
            "recovery_quality_combined",
            indicators,
        )
        return signal, exposure, _empty_brake_frame(indicators.index)
    return _build_return_engine_brake_frames(structure_name, indicators)


def _build_return_engine_brake_frames(
    structure_name: str,
    indicators: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, str | int]] = []
    exposures: list[dict[str, float | str]] = []
    brakes: list[dict[str, bool | int | str]] = []
    return_60d = indicators["close"].pct_change(60)
    return_20d = indicators["close"].pct_change(20)
    return_10d = indicators["close"].pct_change(10)
    drawdown_60d = (
        indicators["close"] / indicators["close"].rolling(60, min_periods=1).max()
        - 1.0
    )
    cooldown_remaining = 0

    for timestamp, row in indicators.iterrows():
        close = float(row["close"])
        sma_200 = float(row["sma_200"])
        ret_60 = float(return_60d.loc[timestamp])
        ret_20 = float(return_20d.loc[timestamp])
        ret_10 = float(return_10d.loc[timestamp])
        dd_60 = float(drawdown_60d.loc[timestamp])
        base_state, base_target = _combined_recovery_state(
            close=close,
            sma_200=sma_200,
            return_60d=ret_60,
            return_20d=ret_20,
            return_10d=ret_10,
            drawdown_60d=dd_60,
        )
        target, state, brake_active, brake_reason, cooldown_remaining = _apply_brake(
            structure_name=structure_name,
            base_state=base_state,
            base_target=base_target,
            return_10d=ret_10,
            drawdown_60d=dd_60,
            cooldown_remaining=cooldown_remaining,
        )
        rows.append(_signal_row(row, target, state))
        exposures.append(_exposure_row(target, state))
        brakes.append(
            {
                "brake_active": brake_active,
                "brake_reason": brake_reason,
                "cooldown_remaining": cooldown_remaining,
            }
        )

    return (
        pd.DataFrame(rows, index=indicators.index),
        pd.DataFrame(exposures, index=indicators.index),
        pd.DataFrame(brakes, index=indicators.index),
    )


def _combined_recovery_state(
    *,
    close: float,
    sma_200: float,
    return_60d: float,
    return_20d: float,
    return_10d: float,
    drawdown_60d: float,
) -> tuple[str, float]:
    state, target = _base_progressive_state(
        above_sma=close > sma_200,
        return_60d=return_60d,
    )
    if not state.startswith("recovery"):
        return state, target
    # Brake variants intentionally inspect the recovery candidate before the
    # short-momentum quality gate; otherwise a 10-day failed-recovery brake
    # could never trigger because recovery_quality_combined already rejects it.
    del return_10d
    allowed = return_20d > 0.0 and drawdown_60d > -0.15
    return (state, target) if allowed else (f"rejected_{state}", 0.0)


def _apply_brake(
    *,
    structure_name: str,
    base_state: str,
    base_target: float,
    return_10d: float,
    drawdown_60d: float,
    cooldown_remaining: int,
) -> tuple[float, str, bool, str, int]:
    if not base_state.startswith("recovery"):
        return base_target, base_state, False, "none", max(cooldown_remaining - 1, 0)

    failed = return_10d < -0.05
    drawdown = drawdown_60d < -0.12
    if structure_name == "return_engine_failed_recovery_brake" and failed:
        return 0.0, "return_engine_failed_recovery_brake", True, "failed", 0
    if structure_name == "return_engine_drawdown_brake" and drawdown:
        return 0.0, "return_engine_drawdown_brake", True, "drawdown", 0
    if structure_name == "return_engine_two_step_defense":
        if failed and drawdown:
            return 0.0, "return_engine_two_step_force_exit", True, "both", 0
        if failed or drawdown:
            return min(base_target, 0.5), "return_engine_two_step_cap", True, "cap", 0
    if structure_name == "return_engine_recovery_cooldown":
        if cooldown_remaining > 0:
            return (
                0.0,
                "return_engine_recovery_cooldown",
                True,
                "cooldown",
                cooldown_remaining - 1,
            )
        if failed or drawdown:
            return 0.0, "return_engine_cooldown_trigger", True, "trigger", 10
    if structure_name == "return_engine_conservative_recovery":
        target = 0.5 if base_target >= 0.75 else 0.25
        return target, "return_engine_conservative_recovery", True, "conservative", 0
    return base_target, base_state, False, "none", 0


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


def _empty_brake_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "brake_active": False,
            "brake_reason": "none",
            "cooldown_remaining": 0,
        },
        index=index,
    )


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
    brakes: dict[str, pd.DataFrame] = {}
    diagnostics: list[dict[str, float | None]] = []
    for config in configs:
        data = prepared[config.allocator_name]
        signal_frame, exposure_frame, brake_frame = (
            build_return_engine_defensive_frames(
                structure_name,
                roles.get(config.allocator_name),
                data["indicators"],
            )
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
        brakes[config.allocator_name] = brake_frame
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
    return_engine = _return_engine_name(roles)
    return {
        "constellation_ledger": constellation,
        "signal_frames": signals,
        "exposure_frames": exposures,
        "brake_frames": brakes,
        "summary": _summary_row(
            structure_name=structure_name,
            metrics=metrics,
            signals=signals,
            exposures=exposures,
            diagnostics=diagnostics,
            return_engine_diagnostics=_return_engine_diagnostics(
                ledger=ledgers[return_engine],
                signal_frame=signals[return_engine],
                brake_frame=brakes[return_engine],
                weight=allocator_weights[return_engine],
            ),
        ),
    }


def _return_engine_name(roles: dict[str, str | None]) -> str:
    for allocator_name, role in roles.items():
        if role == "return_engine":
            return allocator_name
    raise ReturnEngineDefensiveComparisonError("No return_engine allocator found")


def _return_engine_diagnostics(
    *,
    ledger: pd.DataFrame,
    signal_frame: pd.DataFrame,
    brake_frame: pd.DataFrame,
    weight: float,
) -> dict[str, float | int | None]:
    contribution = ledger["daily_return"].astype(float) * weight
    drawdown = _drawdown_curve(ledger["portfolio_value"])
    recovery = (
        signal_frame["trend_state"]
        .astype(str)
        .str.contains("recovery|brake|cooldown", regex=True)
        .reindex(ledger.index)
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )
    brake_active = (
        brake_frame["brake_active"]
        .reindex(ledger.index)
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )
    return {
        "return_engine_drawdown_contribution": float(
            contribution.loc[drawdown <= -0.10].sum()
            if (drawdown <= -0.10).any()
            else contribution.loc[drawdown < 0.0].sum()
        ),
        "return_engine_recovery_contribution": float(contribution.loc[recovery].sum()),
        "brake_trigger_count": _count_brake_triggers(brake_active),
        "average_brake_duration": _average_boolean_run_length(brake_active),
        "recovery_cooldown_days": int(
            brake_frame["brake_reason"].astype(str).eq("cooldown").sum()
        ),
    }


def _count_brake_triggers(mask: pd.Series) -> int:
    prior = False
    count = 0
    for value in mask.astype(bool):
        if value and not prior:
            count += 1
        prior = bool(value)
    return count


def _summary_row(
    *,
    structure_name: str,
    metrics: dict[str, float | None],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    diagnostics: list[dict[str, float | None]],
    return_engine_diagnostics: dict[str, float | int | None],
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
        "failed_recovery_exposure_cost": _mean_diagnostic(
            diagnostics,
            "failed_recovery_exposure_cost",
        ),
        **return_engine_diagnostics,
    }


def _add_tradeoff_column(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = summary.loc[
        summary["structure_name"] == "recovery_quality_combined_baseline"
    ].iloc[0]
    result = summary.copy()
    result["CAGR_lost_vs_drawdown_saved"] = [
        _tradeoff(row, baseline) for _, row in summary.iterrows()
    ]
    return result


def _tradeoff(row: pd.Series, baseline: pd.Series) -> float | None:
    cagr_lost = float(baseline["CAGR"]) - float(row["CAGR"])
    drawdown_saved = abs(float(baseline["max_drawdown"])) - abs(
        float(row["max_drawdown"])
    )
    if drawdown_saved <= 0.0:
        return None
    return cagr_lost / drawdown_saved


def _brake_timeline(brakes: dict[str, pd.DataFrame]) -> pd.Series:
    active = pd.DataFrame(
        {
            name: frame["brake_active"].astype(bool)
            for name, frame in brakes.items()
        }
    )
    return active.mean(axis=1)


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    baseline = summary.loc[
        summary["structure_name"] == "recovery_quality_combined_baseline"
    ].iloc[0]
    lines = [
        "# Return-Engine Defensive Comparison",
        "",
        "This report compares fixed defensive brakes applied only to the "
        "return_engine allocator role.",
        "It is structural diagnostics/research, not production or live trading "
        "logic.",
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
        "These structures ask whether return-engine drawdown can be reduced "
        "without killing its recovery contribution. Improvements that save "
        "drawdown but materially reduce CAGR should remain deferred.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _diagnostic_lines(summary: pd.DataFrame, baseline: pd.Series) -> str:
    lines: list[str] = []
    for _, row in summary.iterrows():
        cagr_delta = _numeric_delta(row["CAGR"], baseline["CAGR"])
        drawdown_saved = abs(float(baseline["max_drawdown"])) - abs(
            float(row["max_drawdown"])
        )
        recovery_delta = _numeric_delta(
            row["return_engine_recovery_contribution"],
            baseline["return_engine_recovery_contribution"],
        )
        sharpe_ok = row["Sharpe"] >= baseline["Sharpe"] and (
            cagr_delta is not None and cagr_delta > -0.01
        )
        material_cagr_loss = cagr_delta is not None and cagr_delta < -0.015
        lines.append(
            "- "
            f"{row['structure_name']}: CAGR delta {_format_pct(cagr_delta)}, "
            f"drawdown saved {_format_pct(drawdown_saved)}, "
            f"return-engine recovery delta {_format_pct(recovery_delta)}, "
            f"brake triggers {int(row['brake_trigger_count'])}"
            f"{' [Sharpe/Sortino candidate]' if sharpe_ok else ''}"
            f"{' [material CAGR loss]' if material_cagr_loss else ''}"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/return_engine_defensive_comparison")),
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
    run_return_engine_defensive_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
