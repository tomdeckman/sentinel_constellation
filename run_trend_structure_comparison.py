"""Compare fixed trend participation structures for the active constellation.

This harness is structural experimentation only. It keeps trend rules local to
this file and reuses the existing pipeline layers, allocator configs, asymmetric
pacing, and static role-based constellation construction.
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
from run_signal_variant_comparison import _drawdown_state, _momentum_score
from run_ura_sgov_backtest import (
    MIN_LOOKBACK_ROWS,
    _filter_and_align_loaded_data,
    _json_ready_metrics,
    _validate_loaded_data,
    _validate_stage_frame,
    calculate_indicator_frame,
)

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.exposure import ExposureEngine
from sentinel_constellation.metrics import MetricsEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker

matplotlib.use("Agg")

ACTIVE_ALLOCATORS = (
    "URA_SGOV",
    "MOO_SGOV",
    "USD_UUP",
    "EEM_UUP",
    "BDRY_SGOV",
    "FXA_FXY",
)
TREND_STRUCTURES = (
    "slope_confirmed",
    "price_only",
    "recovery_accelerated",
    "delayed_exit",
)
ROLE_WEIGHTS = {
    "return_engine": 0.40,
    "diversifier": 0.50,
    "stabilizer": 0.10,
}


class TrendStructureComparisonError(RuntimeError):
    """Raised when trend structure comparison cannot complete."""


def run_trend_structure_comparison(
    *,
    allocator_names: tuple[str, ...] = ACTIVE_ALLOCATORS,
    output_dir: Path = Path("outputs/trend_structure_comparison"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run all fixed trend structures and write comparison outputs."""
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
    summary_rows: list[dict[str, Any]] = []
    curves: dict[str, pd.Series] = {}
    drawdowns: dict[str, pd.Series] = {}
    for structure_name in TREND_STRUCTURES:
        result = _run_structure(
            structure_name=structure_name,
            configs=configs,
            prepared=prepared,
            allocator_weights=allocator_weights,
            roles=roles,
            initial_cash=initial_cash,
        )
        summary_rows.append(result["summary"])
        curves[structure_name] = result["constellation_ledger"]["portfolio_value"]
        drawdowns[structure_name] = _drawdown_curve(
            result["constellation_ledger"]["portfolio_value"]
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    _write_report(summary, output_dir / "participation_report.md")
    _comparison_chart(
        curves,
        output_dir / "equity_curve_comparison.png",
        title="Trend Structure Equity Comparison",
        ylabel="Portfolio Value",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "drawdown_comparison.png",
        title="Trend Structure Drawdown Comparison",
        ylabel="Drawdown",
    )
    _comparison_chart(
        drawdowns,
        output_dir / "underwater_curve_comparison.png",
        title="Trend Structure Underwater Comparison",
        ylabel="Underwater",
    )
    return summary


def build_trend_signal_frame(
    structure_name: str,
    indicators: pd.DataFrame,
) -> pd.DataFrame:
    """Build a two-state signal frame for one fixed trend participation rule."""
    if structure_name not in TREND_STRUCTURES:
        raise TrendStructureComparisonError(
            f"Unknown trend structure: {structure_name}"
        )
    rows: list[dict[str, str | int]] = []
    prior_bullish = False
    below_sma_count = 0
    return_60d = indicators["close"].pct_change(60)
    for timestamp, row in indicators.iterrows():
        close = float(row["close"])
        sma_200 = float(row["sma_200"])
        slope = float(row["sma_200_slope"])
        above_sma = close > sma_200
        if structure_name == "slope_confirmed":
            bullish = above_sma and slope > 0.0
        elif structure_name == "price_only":
            bullish = above_sma
        elif structure_name == "recovery_accelerated":
            bullish = above_sma or float(return_60d.loc[timestamp]) > 0.15
        else:
            bullish, prior_bullish, below_sma_count = _delayed_exit_state(
                above_sma=above_sma,
                prior_bullish=prior_bullish,
                below_sma_count=below_sma_count,
            )

        if structure_name != "delayed_exit":
            prior_bullish = bullish

        rows.append(
            {
                "regime_state": "bullish" if bullish else "bearish",
                "momentum_score": _momentum_score(row),
                "trend_state": "uptrend" if bullish else "downtrend",
                "drawdown_state": _drawdown_state(float(row["rolling_drawdown"])),
            }
        )
    if not rows:
        raise TrendStructureComparisonError(f"{structure_name} produced no signals")
    return pd.DataFrame(rows, index=indicators.index)


def _delayed_exit_state(
    *,
    above_sma: bool,
    prior_bullish: bool,
    below_sma_count: int,
) -> tuple[bool, bool, int]:
    if above_sma:
        return True, True, 0
    if prior_bullish:
        below_sma_count += 1
        if below_sma_count >= 5:
            return False, False, below_sma_count
        return True, True, below_sma_count
    return False, False, below_sma_count


def _prepare_allocator_data(
    config: AllocatorConfig,
    *,
    data_loader: YahooFinanceDataLoader,
) -> dict[str, pd.DataFrame]:
    risk_on = data_loader.fetch_ohlcv(config.risk_on_ticker, start=config.start_date)
    risk_off = data_loader.fetch_ohlcv(config.risk_off_ticker, start=config.start_date)
    _validate_loaded_data(risk_on=risk_on, risk_off=risk_off)
    risk_on, risk_off, _ = _filter_and_align_loaded_data(
        risk_on=risk_on,
        risk_off=risk_off,
        start_date=config.start_date,
        end_date=None,
    )
    indicators = calculate_indicator_frame(risk_on)
    _validate_stage_frame(indicators, stage=f"{config.allocator_name} indicators")
    if len(indicators) < MIN_LOOKBACK_ROWS:
        raise TrendStructureComparisonError(
            f"{config.allocator_name} lacks minimum lookback history"
        )
    return {"risk_on": risk_on, "risk_off": risk_off, "indicators": indicators}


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
        result = _run_allocator_structure(
            structure_name=structure_name,
            config=config,
            risk_on=data["risk_on"],
            risk_off=data["risk_off"],
            indicators=data["indicators"],
            initial_cash=initial_cash,
        )
        ledgers[config.allocator_name] = result["portfolio_ledger"]
        signals[config.allocator_name] = result["signal_frame"]
        exposures[config.allocator_name] = result["exposure_frame"]
        diagnostics.append(
            trend_diagnostics(
                indicators=data["indicators"],
                signal_frame=result["signal_frame"],
            )
        )

    constellation = build_weighted_constellation(
        ledgers,
        allocator_weights=allocator_weights,
        allocator_roles=roles,
        initial_value=initial_cash,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(constellation)))
    summary = _summary_row(
        structure_name=structure_name,
        metrics=metrics,
        signals=signals,
        exposures=exposures,
        diagnostics=diagnostics,
    )
    return {"constellation_ledger": constellation, "summary": summary}


def _run_allocator_structure(
    *,
    structure_name: str,
    config: AllocatorConfig,
    risk_on: pd.DataFrame,
    risk_off: pd.DataFrame,
    indicators: pd.DataFrame,
    initial_cash: float,
) -> dict[str, pd.DataFrame]:
    signal_frame = build_trend_signal_frame(structure_name, indicators)
    _validate_stage_frame(signal_frame, stage=f"{config.allocator_name} signals")
    exposure_frame = ExposureEngine().generate_target_frame(signal_frame)
    _validate_stage_frame(exposure_frame, stage=f"{config.allocator_name} exposure")
    pacing_frame = PacingEngine(
        max_step=config.max_step,
        max_step_up=config.max_step_up,
        max_step_down=config.max_step_down,
    ).generate_target_frame(exposure_frame)
    _validate_stage_frame(pacing_frame, stage=f"{config.allocator_name} pacing")
    execution_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        pacing=pacing_frame,
    )
    _validate_stage_frame(execution_plan, stage=f"{config.allocator_name} execution")
    portfolio_ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    _validate_stage_frame(portfolio_ledger, stage=f"{config.allocator_name} portfolio")
    return {
        "portfolio_ledger": portfolio_ledger,
        "signal_frame": signal_frame,
        "exposure_frame": exposure_frame,
    }


def trend_diagnostics(
    *,
    indicators: pd.DataFrame,
    signal_frame: pd.DataFrame,
) -> dict[str, float | None]:
    """Calculate participation diagnostics for one allocator signal stream."""
    aligned = indicators.join(signal_frame[["regime_state"]], how="inner")
    above_sma = aligned["close"] > aligned["sma_200"]
    slope_negative = aligned["sma_200_slope"] <= 0.0
    future_60d = aligned["close"].shift(-60) / aligned["close"] - 1.0
    major_rallies = future_60d > 0.15
    return {
        "average_recovery_re_entry_lag": _average_lag(
            trigger=above_sma & ~above_sma.shift(1, fill_value=False),
            target=aligned["regime_state"] == "bullish",
        ),
        "average_bearish_exit_lag": _average_lag(
            trigger=(~above_sma) & above_sma.shift(1, fill_value=False),
            target=aligned["regime_state"] == "bearish",
        ),
        "percentage_major_rallies_missed": _safe_mean(
            major_rallies & (aligned["regime_state"] != "bullish"),
            denominator=major_rallies,
        ),
        "percentage_days_above_200sma_slope_negative": float(
            (above_sma & slope_negative).mean()
        ),
    }


def _average_lag(*, trigger: pd.Series, target: pd.Series) -> float | None:
    lags: list[int] = []
    for position, is_trigger in enumerate(trigger.to_numpy()):
        if not is_trigger:
            continue
        future_target = target.iloc[position:]
        matches = future_target[future_target]
        if not matches.empty:
            lags.append(int(target.index.get_loc(matches.index[0]) - position))
    if not lags:
        return None
    return float(sum(lags) / len(lags))


def _safe_mean(series: pd.Series, *, denominator: pd.Series) -> float | None:
    count = int(denominator.sum())
    if count == 0:
        return None
    return float(series.sum() / count)


def _summary_row(
    *,
    structure_name: str,
    metrics: dict[str, float | None],
    signals: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    diagnostics: list[dict[str, float | None]],
) -> dict[str, Any]:
    return {
        "structure_name": structure_name,
        "CAGR": metrics.get("cagr"),
        "total_return": metrics.get("total_return"),
        "max_drawdown": metrics.get("max_drawdown"),
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "ulcer_index": metrics.get("ulcer_index"),
        "time_underwater": metrics.get("time_underwater_pct"),
        "average_exposure": _average_exposure(exposures),
        "average_days_risk_on": _average_run_length(signals, "bullish"),
        "average_days_risk_off": _average_run_length(signals, "bearish"),
        "number_of_regime_changes": sum(
            _count_changes(frame["regime_state"]) for frame in signals.values()
        ),
        "number_of_exposure_changes": sum(
            _count_changes(frame["final_target_exposure"])
            for frame in exposures.values()
        ),
        "average_recovery_re_entry_lag": _mean_diagnostic(
            diagnostics,
            "average_recovery_re_entry_lag",
        ),
        "average_bearish_exit_lag": _mean_diagnostic(
            diagnostics,
            "average_bearish_exit_lag",
        ),
        "percentage_major_rallies_missed": _mean_diagnostic(
            diagnostics,
            "percentage_major_rallies_missed",
        ),
        "percentage_days_above_200sma_slope_negative": _mean_diagnostic(
            diagnostics,
            "percentage_days_above_200sma_slope_negative",
        ),
    }


def _average_exposure(exposures: dict[str, pd.DataFrame]) -> float:
    values = [
        float(frame["final_target_exposure"].mean())
        for frame in exposures.values()
    ]
    return float(sum(values) / len(values))


def _average_run_length(signals: dict[str, pd.DataFrame], state: str) -> float | None:
    lengths: list[int] = []
    for frame in signals.values():
        lengths.extend(_run_lengths(frame["regime_state"], state))
    if not lengths:
        return None
    return float(sum(lengths) / len(lengths))


def _run_lengths(series: pd.Series, value: str) -> list[int]:
    lengths: list[int] = []
    current = 0
    for item in series:
        if item == value:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def _mean_diagnostic(
    diagnostics: list[dict[str, float | None]],
    key: str,
) -> float | None:
    values = [item[key] for item in diagnostics if item[key] is not None]
    if not values:
        return None
    return float(sum(float(value) for value in values) / len(values))


def _count_changes(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int((series != series.shift()).sum() - 1)


def _drawdown_curve(portfolio_value: pd.Series) -> pd.Series:
    return portfolio_value / portfolio_value.cummax() - 1.0


def _comparison_chart(
    curves: dict[str, pd.Series],
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    for label, curve in curves.items():
        axis.plot(curve.index, curve, label=label)
    axis.set_title(title)
    axis.set_xlabel("Date")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _write_report(summary: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Trend Participation Structure Comparison",
        "",
        "This report compares fixed trend participation structures.",
        "It is structural experimentation, not optimization.",
        "",
        "## Structures",
        "",
        "- slope_confirmed: close > 200-day SMA and SMA slope > 0",
        "- price_only: close > 200-day SMA",
        "- recovery_accelerated: close > 200-day SMA or 60-day return > 15%",
        "- delayed_exit: close > 200-day SMA with five-day delayed bearish exit",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Use this to inspect recovery lag, missed major rallies, and the cost of "
        "slope confirmation. Stronger results here are hypotheses for review, not "
        "permission to tune parameters.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("outputs/trend_structure_comparison")),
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
    run_trend_structure_comparison(
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
    )


if __name__ == "__main__":
    main()
