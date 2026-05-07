"""Compare fixed staged participation structures for Sentinel Constellation.

This harness keeps staged participation logic local to this file. It reuses the
existing allocator configs, pacing, execution, portfolio accounting, metrics,
and static role-based constellation construction.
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
from run_trend_structure_comparison import (
    ACTIVE_ALLOCATORS,
    ROLE_WEIGHTS,
    _comparison_chart,
    _count_changes,
    _drawdown_curve,
    _mean_diagnostic,
    _prepare_allocator_data,
)
from run_ura_sgov_backtest import _json_ready_metrics, _validate_stage_frame

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.metrics import MetricsEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker

matplotlib.use("Agg")

STAGED_STRUCTURES = (
    "binary_price_only",
    "staged_recovery",
    "staged_delayed_exit",
    "staged_progressive_recovery",
)


class StagedParticipationComparisonError(RuntimeError):
    """Raised when staged participation comparison cannot complete."""


def run_staged_participation_comparison(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/staged_participation_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run all staged participation structures and write comparison outputs."""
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
    for structure_name in STAGED_STRUCTURES:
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

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(summary, output_dir / "participation_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Staged Participation Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Staged Participation Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Staged Participation Underwater Comparison",
        ylabel="Underwater",
    )
    _exposure_distribution_chart(
        exposure_distributions,
        output_dir / "exposure_distribution_comparison.png",
    )
    return summary


def build_staged_frames(
    structure_name: str,
    indicators: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build local signal and exposure frames for one staged structure."""
    if structure_name not in STAGED_STRUCTURES:
        raise StagedParticipationComparisonError(
            f"Unknown staged structure: {structure_name}"
        )
    rows: list[dict[str, str | int]] = []
    exposures: list[dict[str, float | str]] = []
    prior_in_trend = False
    below_sma_count = 0
    return_60d = indicators["close"].pct_change(60)
    for timestamp, row in indicators.iterrows():
        close = float(row["close"])
        sma_200 = float(row["sma_200"])
        ret_60 = float(return_60d.loc[timestamp])
        above_sma = close > sma_200
        state, target, prior_in_trend, below_sma_count = _staged_state(
            structure_name=structure_name,
            above_sma=above_sma,
            return_60d=ret_60,
            prior_in_trend=prior_in_trend,
            below_sma_count=below_sma_count,
        )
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

    signal_frame = pd.DataFrame(rows, index=indicators.index)
    exposure_frame = pd.DataFrame(exposures, index=indicators.index)
    return signal_frame, exposure_frame


def _staged_state(
    *,
    structure_name: str,
    above_sma: bool,
    return_60d: float,
    prior_in_trend: bool,
    below_sma_count: int,
) -> tuple[str, float, bool, int]:
    if structure_name == "binary_price_only":
        return (
            ("strong_trend", 1.0, True, 0)
            if above_sma
            else ("defensive", 0.0, False, below_sma_count)
        )

    if structure_name == "staged_recovery":
        if above_sma:
            return "strong_trend", 1.0, True, 0
        if return_60d > 0.15:
            return "recovery", 0.5, False, below_sma_count
        return "defensive", 0.0, False, below_sma_count

    if structure_name == "staged_delayed_exit":
        if above_sma:
            return "strong_trend", 1.0, True, 0
        if prior_in_trend:
            below_sma_count += 1
            if below_sma_count < 5:
                return "hold_trend", 1.0, True, below_sma_count
            prior_in_trend = False
        if return_60d > 0.15:
            return "recovery", 0.5, prior_in_trend, below_sma_count
        return "defensive", 0.0, prior_in_trend, below_sma_count

    if above_sma:
        return "strong_trend", 1.0, True, 0
    if return_60d > 0.20:
        return "recovery_high", 0.75, False, below_sma_count
    if return_60d > 0.10:
        return "recovery_low", 0.5, False, below_sma_count
    return "defensive", 0.0, False, below_sma_count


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
        signal_frame, exposure_frame = build_staged_frames(
            structure_name,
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
        diagnostics.append(staged_diagnostics(signal_frame, exposure_frame))

    constellation = build_weighted_constellation(
        ledgers,
        allocator_weights=allocator_weights,
        allocator_roles=roles,
        initial_value=initial_cash,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(constellation)))
    return {
        "constellation_ledger": constellation,
        "exposure_frames": exposures,
        "summary": _summary_row(
            structure_name=structure_name,
            metrics=metrics,
            signals=signals,
            exposures=exposures,
            diagnostics=diagnostics,
        ),
    }


def _run_allocator_from_frames(
    *,
    config: AllocatorConfig,
    risk_on: pd.DataFrame,
    risk_off: pd.DataFrame,
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
    initial_cash: float,
) -> dict[str, pd.DataFrame]:
    _validate_stage_frame(signal_frame, stage=f"{config.allocator_name} signals")
    _validate_stage_frame(exposure_frame, stage=f"{config.allocator_name} exposure")
    pacing_frame = PacingEngine(
        max_step=config.max_step,
        max_step_up=config.max_step_up,
        max_step_down=config.max_step_down,
    ).generate_target_frame(exposure_frame)
    execution_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        pacing=pacing_frame,
    )
    portfolio_ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    return {"portfolio_ledger": portfolio_ledger}


def staged_diagnostics(
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
) -> dict[str, float | None]:
    """Calculate recovery and persistence diagnostics."""
    exposure = exposure_frame["final_target_exposure"].astype(float)
    recovery = signal_frame["trend_state"].astype(str).str.startswith("recovery")
    full = exposure == 1.0
    partial = (exposure > 0.0) & (exposure < 1.0)
    defensive = exposure == 0.0
    return {
        "recovery_participation_effectiveness": _mean_or_none(exposure[recovery]),
        "average_recovery_duration": _average_boolean_run_length(recovery),
        "recovery_exposure_efficiency": _safe_ratio(
            float(exposure[recovery].sum()),
            int(recovery.sum()),
        ),
        "percentage_major_rallies_captured": float((full | partial).mean()),
        "average_full_exposure_duration": _average_boolean_run_length(full),
        "average_partial_exposure_duration": _average_boolean_run_length(partial),
        "average_defensive_duration": _average_boolean_run_length(defensive),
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
        "recovery_participation_effectiveness": _mean_diagnostic(
            diagnostics,
            "recovery_participation_effectiveness",
        ),
        "average_recovery_duration": _mean_diagnostic(
            diagnostics,
            "average_recovery_duration",
        ),
        "recovery_exposure_efficiency": _mean_diagnostic(
            diagnostics,
            "recovery_exposure_efficiency",
        ),
        "percentage_major_rallies_captured": _mean_diagnostic(
            diagnostics,
            "percentage_major_rallies_captured",
        ),
        "average_full_exposure_duration": _mean_diagnostic(
            diagnostics,
            "average_full_exposure_duration",
        ),
        "average_partial_exposure_duration": _mean_diagnostic(
            diagnostics,
            "average_partial_exposure_duration",
        ),
        "average_defensive_duration": _mean_diagnostic(
            diagnostics,
            "average_defensive_duration",
        ),
    }


def _exposure_distribution(exposures: dict[str, pd.DataFrame]) -> pd.Series:
    all_exposure = pd.concat(
        [frame["final_target_exposure"].astype(float) for frame in exposures.values()]
    )
    return pd.Series(
        {
            "full": float((all_exposure == 1.0).mean()),
            "partial": float(((all_exposure > 0.0) & (all_exposure < 1.0)).mean()),
            "defensive": float((all_exposure == 0.0).mean()),
        }
    )


def _exposure_distribution_chart(
    distributions: dict[str, pd.Series],
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(distributions).T.loc[:, ["full", "partial", "defensive"]]
    axis = frame.plot(kind="bar", stacked=True, figsize=(10, 5))
    axis.set_title("Exposure Distribution Comparison")
    axis.set_xlabel("Structure")
    axis.set_ylabel("Share of Allocator Days")
    axis.grid(True, axis="y", alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def _regime_state_for_exposure(target: float) -> str:
    if target >= 1.0:
        return "bullish"
    if target > 0.0:
        return "neutral"
    return "bearish"


def _momentum_score_from_returns(row: pd.Series) -> int:
    score = 0
    for column in ["momentum_3m", "momentum_6m"]:
        value = float(row[column])
        score += 1 if value > 0.0 else -1 if value < 0.0 else 0
    return score


def _average_boolean_run_length(mask: pd.Series) -> float | None:
    lengths: list[int] = []
    current = 0
    for value in mask.astype(bool):
        if value:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    if not lengths:
        return None
    return float(sum(lengths) / len(lengths))


def _mean_or_none(series: pd.Series) -> float | None:
    if series.empty:
        return None
    return float(series.mean())


def _safe_ratio(numerator: float, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Staged Participation Comparison",
        "",
        "This report compares fixed staged participation structures.",
        "It is structural experimentation, not optimization.",
        "",
        "## Structures",
        "",
        "- binary_price_only: 100% above the 200-day SMA, otherwise 0%",
        "- staged_recovery: 100% above SMA, 50% during fast recovery below SMA",
        "- staged_delayed_exit: hold 100% for four closes below SMA, then exit",
        "- staged_progressive_recovery: 75% or 50% recovery exposure by 60-day return",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Recovery states can improve upside participation before full trend "
        "confirmation returns, but they can also add exposure during failed "
        "rebounds. Treat this as structural research, not parameter tuning.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/staged_participation_comparison")),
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
    run_staged_participation_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
