"""Compare deterministic recovery persistence structures.

This harness tests recovery persistence, decay, and hysteresis rules without
modifying core signal, exposure, pacing, execution, portfolio, or metrics logic.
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

RECOVERY_STRUCTURES = (
    "staged_progressive_recovery_baseline",
    "recovery_persistence_3",
    "recovery_persistence_5",
    "recovery_decay",
    "recovery_hysteresis",
)


class RecoveryPersistenceComparisonError(RuntimeError):
    """Raised when recovery persistence comparison cannot complete."""


def run_recovery_persistence_comparison(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/recovery_persistence_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run fixed recovery persistence structures and write comparison outputs."""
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
    recovery_timelines: dict[str, pd.Series] = {}
    for structure_name in RECOVERY_STRUCTURES:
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
        recovery_timelines[structure_name] = _recovery_timeline(
            result["signal_frames"]
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(summary, output_dir / "recovery_persistence_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Recovery Persistence Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Recovery Persistence Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Recovery Persistence Underwater Comparison",
        ylabel="Underwater",
    )
    _exposure_distribution_chart(
        exposure_distributions,
        output_dir / "exposure_distribution_comparison.png",
    )
    _comparison_chart(
        recovery_timelines,
        output_dir / "recovery_state_timeline.png",
        title="Recovery State Timeline",
        ylabel="Share of Allocators in Recovery State",
    )
    return summary


def build_recovery_persistence_frames(
    structure_name: str,
    indicators: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build local signal/exposure frames for one recovery persistence rule."""
    if structure_name not in RECOVERY_STRUCTURES:
        raise RecoveryPersistenceComparisonError(
            f"Unknown recovery structure: {structure_name}"
        )
    rows: list[dict[str, str | int]] = []
    exposures: list[dict[str, float | str]] = []
    state = _PersistenceState()
    return_60d = indicators["close"].pct_change(60)
    return_10d = indicators["close"].pct_change(10)
    for timestamp, row in indicators.iterrows():
        close = float(row["close"])
        sma_200 = float(row["sma_200"])
        ret_60 = float(return_60d.loc[timestamp])
        ret_10 = float(return_10d.loc[timestamp])
        exposure_state, target = _recovery_state(
            structure_name=structure_name,
            above_sma=close > sma_200,
            return_60d=ret_60,
            return_10d=ret_10,
            state=state,
        )
        rows.append(
            {
                "regime_state": _regime_state_for_exposure(target),
                "momentum_score": _momentum_score_from_returns(row),
                "trend_state": exposure_state,
                "drawdown_state": "normal",
            }
        )
        exposures.append(
            {
                "regime_state": _regime_state_for_exposure(target),
                "raw_target_exposure": target,
                "drawdown_cap": 1.0,
                "final_target_exposure": target,
                "reason": exposure_state,
            }
        )
    return (
        pd.DataFrame(rows, index=indicators.index),
        pd.DataFrame(exposures, index=indicators.index),
    )


class _PersistenceState:
    """Mutable local state for one allocator's recovery sequence."""

    def __init__(self) -> None:
        self.previous_recovery_exposure = 0.0
        self.persistence_days = 0
        self.decay_days = 0
        self.in_hysteresis_recovery = False
        self.hysteresis_exposure = 0.0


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


def _recovery_state(
    *,
    structure_name: str,
    above_sma: bool,
    return_60d: float,
    return_10d: float,
    state: _PersistenceState,
) -> tuple[str, float]:
    base_state, base_exposure = _base_progressive_state(
        above_sma=above_sma,
        return_60d=return_60d,
    )
    if structure_name == "staged_progressive_recovery_baseline":
        _reset_non_hysteresis_state(state, base_state, base_exposure)
        return base_state, base_exposure

    if structure_name == "recovery_persistence_3":
        return _persistence_state(
            base_state=base_state,
            base_exposure=base_exposure,
            return_60d=return_60d,
            state=state,
            max_days=3,
        )
    if structure_name == "recovery_persistence_5":
        return _persistence_state(
            base_state=base_state,
            base_exposure=base_exposure,
            return_60d=return_60d,
            state=state,
            max_days=5,
        )
    if structure_name == "recovery_decay":
        return _decay_state(
            base_state=base_state,
            base_exposure=base_exposure,
            return_60d=return_60d,
            state=state,
        )
    return _hysteresis_state(
        base_state=base_state,
        base_exposure=base_exposure,
        return_60d=return_60d,
        return_10d=return_10d,
        state=state,
    )


def _reset_non_hysteresis_state(
    state: _PersistenceState,
    base_state: str,
    base_exposure: float,
) -> None:
    state.persistence_days = 0
    state.decay_days = 0
    state.previous_recovery_exposure = (
        base_exposure if base_state.startswith("recovery") else 0.0
    )


def _persistence_state(
    *,
    base_state: str,
    base_exposure: float,
    return_60d: float,
    state: _PersistenceState,
    max_days: int,
) -> tuple[str, float]:
    if base_state in {"strong_trend", "recovery_high", "recovery_low"}:
        state.persistence_days = 0
        state.previous_recovery_exposure = (
            base_exposure if base_state.startswith("recovery") else 0.0
        )
        return base_state, base_exposure
    if return_60d < 0.0:
        _reset_non_hysteresis_state(state, base_state, 0.0)
        return "defensive", 0.0
    if state.previous_recovery_exposure > 0.0 and state.persistence_days < max_days:
        state.persistence_days += 1
        return f"persistence_{state.persistence_days}", state.previous_recovery_exposure
    _reset_non_hysteresis_state(state, base_state, 0.0)
    return "defensive", 0.0


def _decay_state(
    *,
    base_state: str,
    base_exposure: float,
    return_60d: float,
    state: _PersistenceState,
) -> tuple[str, float]:
    if base_state in {"strong_trend", "recovery_high", "recovery_low"}:
        state.decay_days = 0
        state.previous_recovery_exposure = (
            base_exposure if base_state.startswith("recovery") else 0.0
        )
        return base_state, base_exposure
    if return_60d < 0.0:
        _reset_non_hysteresis_state(state, base_state, 0.0)
        return "defensive", 0.0
    if state.previous_recovery_exposure > 0.0:
        state.decay_days += 1
        if state.decay_days <= 3:
            return f"decay_50_{state.decay_days}", 0.5
        if state.decay_days <= 6:
            return f"decay_25_{state.decay_days - 3}", 0.25
    _reset_non_hysteresis_state(state, base_state, 0.0)
    return "defensive", 0.0


def _hysteresis_state(
    *,
    base_state: str,
    base_exposure: float,
    return_60d: float,
    return_10d: float,
    state: _PersistenceState,
) -> tuple[str, float]:
    if base_state == "strong_trend":
        state.in_hysteresis_recovery = False
        state.hysteresis_exposure = 0.0
        return base_state, base_exposure
    if base_state.startswith("recovery"):
        state.in_hysteresis_recovery = True
        state.hysteresis_exposure = base_exposure
        return base_state, base_exposure
    if state.in_hysteresis_recovery and return_60d >= 0.05 and return_10d >= -0.07:
        return "hysteresis_recovery", state.hysteresis_exposure
    state.in_hysteresis_recovery = False
    state.hysteresis_exposure = 0.0
    return "defensive", 0.0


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
        signal_frame, exposure_frame = build_recovery_persistence_frames(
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
        diagnostics.append(
            recovery_diagnostics(data["indicators"], signal_frame, exposure_frame)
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


def recovery_diagnostics(
    indicators: pd.DataFrame,
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
) -> dict[str, float | None]:
    """Calculate persistence, recovery, and failed-recovery diagnostics."""
    exposure = exposure_frame["final_target_exposure"].astype(float)
    state = signal_frame["trend_state"].astype(str)
    recovery = state.str.contains("recovery|persistence|decay", regex=True)
    full = exposure == 1.0
    partial = (exposure > 0.0) & (exposure < 1.0)
    future_60d = indicators["close"].shift(-60) / indicators["close"] - 1.0
    future_20d = indicators["close"].shift(-20) / indicators["close"] - 1.0
    major_rallies = future_60d > 0.15
    failed_recovery = recovery & (future_20d < 0.0)
    return {
        "percentage_major_rallies_captured": _safe_ratio(
            int((major_rallies & (exposure > 0.0)).sum()),
            int(major_rallies.sum()),
        ),
        "recovery_participation_effectiveness": _mean_or_none(exposure[recovery]),
        "average_recovery_duration": _average_boolean_run_length(recovery),
        "recovery_exposure_efficiency": _safe_ratio(
            float(exposure[recovery].sum()),
            int(recovery.sum()),
        ),
        "failed_recovery_exposure_cost": _failed_recovery_cost(
            exposure=exposure,
            future_20d=future_20d,
            failed_recovery=failed_recovery,
        ),
        "average_persistence_days": _average_boolean_run_length(
            state.str.contains("persistence|decay|hysteresis", regex=True)
        ),
        "recovery_exit_lag": _recovery_exit_lag(recovery, exposure),
        "average_full_exposure_duration": _average_boolean_run_length(full),
        "average_partial_exposure_duration": _average_boolean_run_length(partial),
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
        "average_recovery_duration": _mean_diagnostic(
            diagnostics,
            "average_recovery_duration",
        ),
        "recovery_exposure_efficiency": _mean_diagnostic(
            diagnostics,
            "recovery_exposure_efficiency",
        ),
        "failed_recovery_exposure_cost": _mean_diagnostic(
            diagnostics,
            "failed_recovery_exposure_cost",
        ),
        "average_persistence_days": _mean_diagnostic(
            diagnostics,
            "average_persistence_days",
        ),
        "recovery_exit_lag": _mean_diagnostic(diagnostics, "recovery_exit_lag"),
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


def _recovery_exit_lag(recovery: pd.Series, exposure: pd.Series) -> float | None:
    lags: list[int] = []
    in_recovery = False
    lag = 0
    for is_recovery, value in zip(recovery.astype(bool), exposure, strict=True):
        if is_recovery:
            in_recovery = True
            lag = 0
            continue
        if in_recovery and value > 0.0:
            lag += 1
            continue
        if in_recovery:
            lags.append(lag)
            in_recovery = False
            lag = 0
    if not lags:
        return None
    return float(sum(lags) / len(lags))


def _recovery_timeline(signals: dict[str, pd.DataFrame]) -> pd.Series:
    states = pd.DataFrame(
        {
            name: frame["trend_state"].astype(str).str.contains(
                "recovery|persistence|decay",
                regex=True,
            )
            for name, frame in signals.items()
        }
    )
    return states.mean(axis=1)


def _mean_or_none(series: pd.Series) -> float | None:
    values = series.dropna()
    if values.empty:
        return None
    return float(values.mean())


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    max_drawdown = summary.set_index("structure_name")["max_drawdown"]
    baseline_drawdown = abs(max_drawdown["staged_progressive_recovery_baseline"])
    lines = [
        "# Recovery Persistence Comparison",
        "",
        "This report compares fixed recovery persistence structures.",
        "It is structural experimentation, not optimization.",
        "",
        "## Structures",
        "",
        "- staged_progressive_recovery_baseline: 75%/50% recovery exposure",
        "- recovery_persistence_3: persist prior recovery exposure up to 3 days",
        "- recovery_persistence_5: persist prior recovery exposure up to 5 days",
        "- recovery_decay: 50% for 3 days, then 25% for 3 days",
        "- recovery_hysteresis: remain in recovery until 60d < 5% or 10d < -7%",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Diagnostics",
        "",
        _diagnostic_lines(summary, baseline_drawdown),
        "",
        "## Interpretation",
        "",
        "Persistence is useful only if it improves rally capture more than it raises "
        "failed-recovery cost and drawdown. Structures that improve CAGR mostly by "
        "raising exposure should be treated cautiously.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _diagnostic_lines(summary: pd.DataFrame, baseline_drawdown: float) -> str:
    lines: list[str] = []
    for _, row in summary.iterrows():
        drawdown_cost = abs(float(row["max_drawdown"])) - baseline_drawdown
        materially_worse = drawdown_cost > 0.02
        lines.append(
            "- "
            f"{row['structure_name']}: rally capture "
            f"{_format_pct(row['percentage_major_rallies_captured'])}, "
            "failed recovery cost "
            f"{_format_pct(row['failed_recovery_exposure_cost'])}, "
            f"drawdown cost {_format_pct(drawdown_cost)}"
            f"{' [drawdown caution]' if materially_worse else ''}"
        )
    return "\n".join(lines)


def _format_pct(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:,.2f}%"


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/recovery_persistence_comparison")),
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
    run_recovery_persistence_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
