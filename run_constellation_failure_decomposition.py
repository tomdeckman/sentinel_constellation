"""Decompose failures inside the recovery_quality_combined frontier.

This diagnostics harness re-runs the locked recovery_quality_combined frontier
through the existing pipeline and analyzes drawdowns, recoveries, underwater
persistence, correlation clustering, and exposure transition behavior. It does
not modify strategy logic.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allocator_registry import AllocatorConfig, load_allocator_config
from run_constellation import (
    align_allocator_ledgers,
    allocator_weights_from_roles,
    build_weighted_constellation,
    load_allocator_roles,
)
from run_recovery_quality_comparison import build_recovery_quality_frames
from run_trend_structure_comparison import (
    ACTIVE_ALLOCATORS,
    ROLE_WEIGHTS,
    _drawdown_curve,
    _prepare_allocator_data,
)
from run_ura_sgov_backtest import _json_ready_metrics, _validate_stage_frame

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.metrics import MetricsEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker

matplotlib.use("Agg")


class FailureDecompositionError(RuntimeError):
    """Raised when failure decomposition cannot complete."""


def run_constellation_failure_decomposition(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/failure_decomposition"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run recovery_quality_combined and write failure decomposition outputs."""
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

    pipeline = _run_frontier_pipeline(
        configs=configs,
        prepared=prepared,
        roles=roles,
        allocator_weights=allocator_weights,
        initial_cash=initial_cash,
    )
    attribution = build_failure_decomposition(
        constellation=pipeline["constellation"],
        ledgers=pipeline["ledgers"],
        signals=pipeline["signals"],
        exposures=pipeline["exposures"],
        pacing=pipeline["pacing"],
        allocator_weights=allocator_weights,
        roles=roles,
    )
    summary = pd.DataFrame([_summary_row(attribution)])
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(
        attribution=attribution,
        output_path=output_dir / "failure_decomposition_report.md",
    )
    _write_charts(attribution, output_dir)
    return summary


def _run_frontier_pipeline(
    *,
    configs: list[AllocatorConfig],
    prepared: dict[str, dict[str, pd.DataFrame]],
    roles: dict[str, str | None],
    allocator_weights: dict[str, float],
    initial_cash: float,
) -> dict[str, Any]:
    ledgers: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    exposures: dict[str, pd.DataFrame] = {}
    pacing_frames: dict[str, pd.DataFrame] = {}
    for config in configs:
        data = prepared[config.allocator_name]
        signal_frame, exposure_frame = build_recovery_quality_frames(
            "recovery_quality_combined",
            data["indicators"],
        )
        result = _run_allocator_pipeline(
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
        pacing_frames[config.allocator_name] = result["pacing_frame"]

    aligned_ledgers = align_allocator_ledgers(ledgers)
    constellation = build_weighted_constellation(
        aligned_ledgers,
        allocator_weights=allocator_weights,
        allocator_roles=roles,
        initial_value=initial_cash,
    )
    return {
        "constellation": constellation,
        "ledgers": aligned_ledgers,
        "signals": signals,
        "exposures": exposures,
        "pacing": pacing_frames,
    }


def _run_allocator_pipeline(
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
    ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    return {
        "pacing_frame": pacing_frame,
        "execution_plan": execution_plan,
        "portfolio_ledger": ledger,
    }


def build_failure_decomposition(
    *,
    constellation: pd.DataFrame,
    ledgers: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    pacing: dict[str, pd.DataFrame],
    allocator_weights: dict[str, float],
    roles: dict[str, str | None],
) -> dict[str, Any]:
    """Build deterministic attribution and failure diagnostics."""
    aligned_ledgers = align_allocator_ledgers(ledgers)
    returns = _returns_frame(aligned_ledgers)
    contributions = _contribution_frame(returns, allocator_weights)
    role_contributions = _role_contribution_frame(contributions, roles)
    drawdown = _drawdown_curve(constellation["portfolio_value"])
    major_drawdown = _major_drawdown_mask(drawdown)
    recovery = (drawdown < 0.0) & (constellation["daily_return"].astype(float) > 0.0)
    exposure = _exposure_frame(exposures, constellation.index)
    pacing_lag = _pacing_lag_frame(pacing, constellation.index)
    underwater_periods = _underwater_periods(
        drawdown=drawdown,
        contributions=contributions,
        returns=returns,
        exposure=exposure,
        pacing_lag=pacing_lag,
    )
    rolling_corr = rolling_allocator_correlation(returns)
    role_corr = role_contributions.corr().fillna(0.0)
    allocator_drawdown = contributions.loc[major_drawdown].sum().sort_values()
    allocator_recovery = contributions.loc[recovery].sum().sort_values(ascending=False)
    role_drawdown = role_contributions.loc[major_drawdown].sum().sort_values()
    role_recovery = role_contributions.loc[recovery].sum().sort_values(
        ascending=False
    )
    synchronized_failure = (returns.lt(0.0).mean(axis=1) >= 0.67).reindex(
        constellation.index
    )
    diversification_failure = (
        synchronized_failure & (rolling_corr > 0.50).reindex(constellation.index)
    ).fillna(False)

    return {
        "constellation": constellation,
        "returns": returns,
        "contributions": contributions,
        "role_contributions": role_contributions,
        "drawdown": drawdown,
        "major_drawdown_mask": major_drawdown,
        "recovery_mask": recovery,
        "exposure": exposure,
        "pacing_lag": pacing_lag,
        "underwater_periods": underwater_periods,
        "allocator_drawdown_contribution": allocator_drawdown,
        "allocator_recovery_contribution": allocator_recovery,
        "role_drawdown_contribution": role_drawdown,
        "role_recovery_contribution": role_recovery,
        "rolling_correlation": rolling_corr,
        "role_correlation": role_corr,
        "pacing_lag_estimate": float(pacing_lag.stack().mean()),
        "defensive_persistence_estimate": defensive_persistence_estimate(
            exposure=exposure,
            returns=returns,
        ),
        "synchronized_allocator_failure_rate": float(synchronized_failure.mean()),
        "diversification_failure_rate": float(diversification_failure.mean()),
        "rolling_correlation_statistics": rolling_correlation_statistics(
            rolling_corr
        ),
        "recovery_capture_efficiency": recovery_capture_efficiency(
            contributions=contributions,
            recovery=recovery,
        ),
        "missed_rally_decomposition": missed_rally_decomposition(
            returns=returns,
            exposure=exposure,
        ),
    }


def _returns_frame(ledgers: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: ledger["daily_return"].astype(float)
            for name, ledger in ledgers.items()
        }
    )


def _contribution_frame(
    returns: pd.DataFrame,
    allocator_weights: dict[str, float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: returns[name] * allocator_weights[name]
            for name in returns.columns
        },
        index=returns.index,
    )


def _role_contribution_frame(
    contributions: pd.DataFrame,
    roles: dict[str, str | None],
) -> pd.DataFrame:
    role_names = ["return_engine", "diversifier", "stabilizer"]
    data: dict[str, pd.Series] = {}
    for role in role_names:
        members = [name for name in contributions if roles.get(name) == role]
        data[role] = (
            contributions[members].sum(axis=1)
            if members
            else pd.Series(0.0, index=contributions.index)
        )
    return pd.DataFrame(data, index=contributions.index)


def _major_drawdown_mask(drawdown: pd.Series) -> pd.Series:
    mask = drawdown <= -0.10
    if mask.any():
        return mask
    return drawdown < 0.0


def _exposure_frame(
    exposures: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            name: exposure["final_target_exposure"].astype(float)
            for name, exposure in exposures.items()
        }
    )
    return frame.reindex(index).ffill().fillna(0.0)


def _pacing_lag_frame(
    pacing: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            name: (
                pace["final_target_exposure"].astype(float)
                - pace["execution_target_exposure"].astype(float)
            ).abs()
            for name, pace in pacing.items()
        }
    )
    return frame.reindex(index).ffill().fillna(0.0)


def _underwater_periods(
    *,
    drawdown: pd.Series,
    contributions: pd.DataFrame,
    returns: pd.DataFrame,
    exposure: pd.DataFrame,
    pacing_lag: pd.DataFrame,
) -> pd.DataFrame:
    periods: list[dict[str, Any]] = []
    underwater = drawdown < 0.0
    start: pd.Timestamp | None = None
    for timestamp, is_underwater in underwater.items():
        if is_underwater and start is None:
            start = pd.Timestamp(timestamp)
        if not is_underwater and start is not None:
            periods.append(
                _underwater_row(
                    start=start,
                    end=pd.Timestamp(timestamp),
                    drawdown=drawdown.loc[start:timestamp],
                    contributions=contributions.loc[start:timestamp],
                    returns=returns.loc[start:timestamp],
                    exposure=exposure.loc[start:timestamp],
                    pacing_lag=pacing_lag.loc[start:timestamp],
                )
            )
            start = None
    if start is not None:
        periods.append(
            _underwater_row(
                start=start,
                end=pd.Timestamp(drawdown.index[-1]),
                drawdown=drawdown.loc[start:],
                contributions=contributions.loc[start:],
                returns=returns.loc[start:],
                exposure=exposure.loc[start:],
                pacing_lag=pacing_lag.loc[start:],
            )
        )
    return pd.DataFrame(periods).sort_values(
        ["duration_days", "max_drawdown"],
        ascending=[False, True],
    )


def _underwater_row(
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    drawdown: pd.Series,
    contributions: pd.DataFrame,
    returns: pd.DataFrame,
    exposure: pd.DataFrame,
    pacing_lag: pd.DataFrame,
) -> dict[str, Any]:
    avg_exposure = float(exposure.mean(axis=1).mean())
    avg_pacing_lag = float(pacing_lag.mean(axis=1).mean())
    synchronized = float((returns.lt(0.0).mean(axis=1) >= 0.67).mean())
    recovery_loss = float(contributions.where(exposure > 0.0).sum(axis=1).min())
    cause = classify_underwater_cause(
        avg_exposure=avg_exposure,
        avg_pacing_lag=avg_pacing_lag,
        synchronized_failure_rate=synchronized,
        recovery_loss=recovery_loss,
    )
    return {
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "duration_days": int(len(drawdown)),
        "max_drawdown": float(drawdown.min()),
        "average_exposure": avg_exposure,
        "average_pacing_lag": avg_pacing_lag,
        "synchronized_failure_rate": synchronized,
        "cause": cause,
    }


def classify_underwater_cause(
    *,
    avg_exposure: float,
    avg_pacing_lag: float,
    synchronized_failure_rate: float,
    recovery_loss: float,
) -> str:
    """Classify an underwater period with deterministic diagnostics rules."""
    if synchronized_failure_rate >= 0.50:
        return "synchronized_allocator_weakness"
    if avg_pacing_lag >= 0.08:
        return "pacing_lag"
    if avg_exposure <= 0.25:
        return "defensive_persistence"
    if avg_exposure <= 0.45:
        return "insufficient_participation"
    if recovery_loss < -0.01:
        return "failed_recovery_participation"
    return "late_exit_or_slow_reentry"


def rolling_allocator_correlation(
    returns: pd.DataFrame,
    *,
    window: int = 63,
) -> pd.Series:
    """Calculate average rolling pairwise allocator correlation."""
    values: list[float] = []
    index: list[pd.Timestamp] = []
    for end in range(window, len(returns) + 1):
        window_frame = returns.iloc[end - window : end]
        corr = window_frame.corr()
        upper = corr.where(
            pd.DataFrame(
                [[i < j for j in range(len(corr))] for i in range(len(corr))],
                index=corr.index,
                columns=corr.columns,
            )
        ).stack()
        values.append(float(upper.mean()) if not upper.empty else 0.0)
        index.append(pd.Timestamp(returns.index[end - 1]))
    return pd.Series(values, index=pd.DatetimeIndex(index, name=returns.index.name))


def rolling_correlation_statistics(rolling_corr: pd.Series) -> dict[str, float]:
    values = rolling_corr.dropna()
    if values.empty:
        return {"mean": 0.0, "max": 0.0, "p95": 0.0}
    return {
        "mean": float(values.mean()),
        "max": float(values.max()),
        "p95": float(values.quantile(0.95)),
    }


def defensive_persistence_estimate(
    *,
    exposure: pd.DataFrame,
    returns: pd.DataFrame,
) -> float:
    avg_exposure = exposure.mean(axis=1)
    avg_return = returns.mean(axis=1)
    return float(((avg_exposure <= 0.25) & (avg_return > 0.0)).mean())


def recovery_capture_efficiency(
    *,
    contributions: pd.DataFrame,
    recovery: pd.Series,
) -> float:
    positive_available = contributions.clip(lower=0.0).sum(axis=1)
    captured = contributions.sum(axis=1).clip(lower=0.0)
    denominator = positive_available.loc[recovery].sum()
    if denominator == 0.0:
        return 0.0
    return float(captured.loc[recovery].sum() / denominator)


def missed_rally_decomposition(
    *,
    returns: pd.DataFrame,
    exposure: pd.DataFrame,
) -> dict[str, float]:
    rallies = returns.mean(axis=1) > returns.mean(axis=1).quantile(0.80)
    if not rallies.any():
        return {
            "insufficient_participation": 0.0,
            "defensive_persistence": 0.0,
            "pacing_or_transition": 0.0,
        }
    avg_exposure = exposure.mean(axis=1)
    return {
        "insufficient_participation": float(((avg_exposure < 0.50) & rallies).mean()),
        "defensive_persistence": float(((avg_exposure <= 0.25) & rallies).mean()),
        "pacing_or_transition": float(
            (((avg_exposure > 0.25) & (avg_exposure < 0.75)) & rallies).mean()
        ),
    }


def _summary_row(attribution: dict[str, Any]) -> dict[str, Any]:
    periods = attribution["underwater_periods"]
    metrics = _json_ready_metrics(
        asdict(MetricsEngine().calculate(attribution["constellation"]))
    )
    return {
        "frontier": "recovery_quality_combined",
        "total_return": metrics["total_return"],
        "CAGR": metrics["cagr"],
        "max_drawdown": metrics["max_drawdown"],
        "Sharpe": metrics["sharpe_ratio"],
        "Sortino": metrics["sortino_ratio"],
        "allocator_drawdown_contribution": _json_series(
            attribution["allocator_drawdown_contribution"]
        ),
        "allocator_recovery_contribution": _json_series(
            attribution["allocator_recovery_contribution"]
        ),
        "role_drawdown_contribution": _json_series(
            attribution["role_drawdown_contribution"]
        ),
        "role_recovery_contribution": _json_series(
            attribution["role_recovery_contribution"]
        ),
        "average_underwater_duration": _average_underwater_duration(periods),
        "top_10_underwater_periods": periods.head(10).to_json(orient="records"),
        "pacing_lag_estimate": attribution["pacing_lag_estimate"],
        "defensive_persistence_estimate": attribution[
            "defensive_persistence_estimate"
        ],
        "synchronized_allocator_failure_rate": attribution[
            "synchronized_allocator_failure_rate"
        ],
        "diversification_failure_rate": attribution["diversification_failure_rate"],
        "rolling_correlation_statistics": json.dumps(
            attribution["rolling_correlation_statistics"],
            sort_keys=True,
        ),
        "recovery_capture_efficiency": attribution["recovery_capture_efficiency"],
        "missed_rally_decomposition": json.dumps(
            attribution["missed_rally_decomposition"],
            sort_keys=True,
        ),
    }


def _average_underwater_duration(periods: pd.DataFrame) -> float:
    if periods.empty:
        return 0.0
    return float(periods["duration_days"].mean())


def _json_series(series: pd.Series) -> str:
    return json.dumps({str(key): float(value) for key, value in series.items()})


def _write_report(*, attribution: dict[str, Any], output_path: Path) -> None:
    summary = _summary_row(attribution)
    dominant_drawdown = attribution["allocator_drawdown_contribution"].idxmin()
    dominant_recovery = attribution["allocator_recovery_contribution"].idxmax()
    dominant_role_drawdown = attribution["role_drawdown_contribution"].idxmin()
    dominant_underwater = _dominant_underwater_cause(attribution["underwater_periods"])
    target = _improvement_target(attribution, dominant_underwater)
    lines = [
        "# Constellation Failure Decomposition",
        "",
        "This diagnostics report analyzes the locked recovery_quality_combined "
        "frontier. It does not alter strategy logic.",
        "",
        "## Summary",
        "",
        pd.DataFrame([summary]).to_markdown(index=False),
        "",
        "## Dominant Diagnostics",
        "",
        f"- Largest allocator drawdown contribution: `{dominant_drawdown}`",
        f"- Largest allocator recovery contribution: `{dominant_recovery}`",
        f"- Largest role drawdown contribution: `{dominant_role_drawdown}`",
        f"- Dominant underwater cause: `{dominant_underwater}`",
        f"- Pacing lag estimate: {summary['pacing_lag_estimate']:.4f}",
        "- Synchronized allocator failure rate: "
        f"{summary['synchronized_allocator_failure_rate']:.2%}",
        "- Diversification failure rate: "
        f"{summary['diversification_failure_rate']:.2%}",
        "",
        "## Suggested Research Focus",
        "",
        f"The next structural research target should be `{target}`.",
        "",
        "These diagnostics distinguish between participation, diversification, "
        "pacing, allocator selection, correlation structure, and defensive "
        "behavior. They are not optimizer instructions.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _dominant_underwater_cause(periods: pd.DataFrame) -> str:
    if periods.empty:
        return "none"
    return str(periods["cause"].value_counts().idxmax())


def _improvement_target(attribution: dict[str, Any], dominant_cause: str) -> str:
    if attribution["pacing_lag_estimate"] >= 0.08:
        return "pacing"
    if attribution["diversification_failure_rate"] >= 0.25:
        return "correlation_structure"
    if dominant_cause in {
        "insufficient_participation",
        "defensive_persistence",
    }:
        return "participation"
    if dominant_cause == "synchronized_allocator_weakness":
        return "diversification"
    if dominant_cause == "failed_recovery_participation":
        return "defensive_behavior"
    return "allocator_selection"


def _write_charts(attribution: dict[str, Any], output_dir: Path) -> None:
    _bar_chart(
        attribution["allocator_drawdown_contribution"],
        output_dir / "drawdown_attribution.png",
        title="Allocator Drawdown Contribution",
        ylabel="Weighted Return Contribution",
    )
    _bar_chart(
        attribution["allocator_recovery_contribution"],
        output_dir / "recovery_attribution.png",
        title="Allocator Recovery Contribution",
        ylabel="Weighted Return Contribution",
    )
    _underwater_chart(
        attribution["underwater_periods"],
        output_dir / "underwater_period_analysis.png",
    )
    _heatmap(
        attribution["returns"].corr().fillna(0.0),
        output_dir / "allocator_correlation_heatmap.png",
    )
    _transition_chart(
        attribution["exposure"],
        attribution["pacing_lag"],
        output_dir / "exposure_transition_analysis.png",
    )
    _bar_chart(
        pd.concat(
            [
                attribution["role_drawdown_contribution"].rename("drawdown"),
                attribution["role_recovery_contribution"].rename("recovery"),
            ],
            axis=1,
        ),
        output_dir / "role_contribution_analysis.png",
        title="Role Contribution Analysis",
        ylabel="Weighted Return Contribution",
    )


def _bar_chart(
    data: pd.Series | pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    import matplotlib.pyplot as plt

    axis = data.plot(kind="bar", figsize=(10, 5))
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, axis="y", alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def _underwater_chart(periods: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    frame = periods.head(10).copy()
    if frame.empty:
        frame = pd.DataFrame({"label": ["none"], "duration_days": [0]})
    else:
        frame["label"] = frame["start"] + " to " + frame["end"]
    axis = frame.set_index("label")["duration_days"].plot(kind="barh", figsize=(10, 5))
    axis.set_title("Top Underwater Period Durations")
    axis.set_xlabel("Days")
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def _heatmap(frame: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(frame.values, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axis.set_xticks(range(len(frame.columns)), frame.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(frame.index)), frame.index)
    axis.set_title("Allocator Return Correlation")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _transition_chart(
    exposure: pd.DataFrame,
    pacing_lag: pd.DataFrame,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(
        {
            "average_exposure": exposure.mean(axis=1),
            "average_pacing_lag": pacing_lag.mean(axis=1),
        }
    )
    axis = frame.plot(figsize=(10, 5))
    axis.set_title("Exposure Transition and Pacing Lag")
    axis.set_ylabel("Exposure / Lag")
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
        default=str(Path("outputs/failure_decomposition")),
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
    run_constellation_failure_decomposition(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
