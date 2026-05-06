"""Compare fixed URA/SGOV signal variants without optimization.

This harness reuses the existing backtest layers and keeps variant rules local
to this file. It is diagnostic comparison only, not parameter search.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from run_ura_sgov_backtest import (
    MIN_LOOKBACK_ROWS,
    RISK_OFF_TICKER,
    RISK_ON_TICKER,
    _filter_and_align_loaded_data,
    _json_ready_metrics,
    _save_equity_curve,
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
from sentinel_constellation.signals import SignalEngine

logger = logging.getLogger(__name__)

VARIANT_NAMES = (
    "current_baseline",
    "trend_only",
    "trend_no_neutral",
    "slope_only",
    "recovery_filter",
)


class VariantComparisonError(RuntimeError):
    """Raised when variant comparison cannot complete."""


def run_variant_comparison(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    initial_cash: float = 100_000.00,
    max_step: float = 0.10,
    output_dir: Path = Path("outputs/variant_comparison"),
    data_loader: YahooFinanceDataLoader | None = None,
) -> pd.DataFrame:
    """Run all fixed signal variants and write aggregate comparison outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()

    logger.info("Stage start: load and align data")
    risk_on = loader.fetch_ohlcv(RISK_ON_TICKER, start=start_date, end=end_date)
    risk_off = loader.fetch_ohlcv(RISK_OFF_TICKER, start=start_date, end=end_date)
    _validate_loaded_data(risk_on=risk_on, risk_off=risk_off)
    risk_on, risk_off, effective_start = _filter_and_align_loaded_data(
        risk_on=risk_on,
        risk_off=risk_off,
        start_date=start_date,
        end_date=end_date,
    )
    logger.info(
        "Stage end: load and align data rows risk_on=%s risk_off=%s effective_start=%s",
        len(risk_on),
        len(risk_off),
        effective_start.date(),
    )

    indicator_frame = calculate_indicator_frame(risk_on)
    _validate_stage_frame(indicator_frame, stage="indicators")
    if len(indicator_frame) < MIN_LOOKBACK_ROWS:
        raise VariantComparisonError(
            "Minimum lookback history not available after warmup: "
            f"{len(indicator_frame)}"
        )

    summary_rows: list[dict[str, float | str | None]] = []
    equity_curves: dict[str, pd.Series] = {}
    for variant_name in VARIANT_NAMES:
        logger.info("Variant start: %s", variant_name)
        result = _run_variant(
            variant_name=variant_name,
            indicator_frame=indicator_frame,
            risk_on=risk_on,
            risk_off=risk_off,
            initial_cash=initial_cash,
            max_step=max_step,
            output_dir=output_dir / variant_name,
        )
        summary_rows.append(
            _summary_row(
                variant_name=variant_name,
                metrics=result["metrics"],
                portfolio_ledger=result["portfolio_ledger"],
                signal_frame=result["signal_frame"],
                exposure_frame=result["exposure_frame"],
            )
        )
        equity_curves[variant_name] = result["portfolio_ledger"]["portfolio_value"]
        logger.info("Variant end: %s", variant_name)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    _save_equity_curve_comparison(
        equity_curves,
        output_dir / "equity_curve_comparison.png",
    )
    return summary


def _run_variant(
    *,
    variant_name: str,
    indicator_frame: pd.DataFrame,
    risk_on: pd.DataFrame,
    risk_off: pd.DataFrame,
    initial_cash: float,
    max_step: float,
    output_dir: Path,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    signal_frame = build_variant_signal_frame(variant_name, indicator_frame)
    _validate_stage_frame(signal_frame, stage=f"{variant_name} signals")

    exposure_frame = ExposureEngine().generate_target_frame(signal_frame)
    _validate_stage_frame(exposure_frame, stage=f"{variant_name} exposure")

    pacing_frame = PacingEngine(max_step=max_step).generate_target_frame(exposure_frame)
    _validate_stage_frame(pacing_frame, stage=f"{variant_name} pacing")

    execution_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        pacing=pacing_frame,
    )
    _validate_stage_frame(execution_plan, stage=f"{variant_name} execution")

    portfolio_ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    _validate_stage_frame(portfolio_ledger, stage=f"{variant_name} portfolio")

    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(portfolio_ledger)))
    _write_variant_outputs(
        output_dir=output_dir,
        metrics=metrics,
        portfolio_ledger=portfolio_ledger,
        execution_plan=execution_plan,
        signal_frame=signal_frame,
        exposure_frame=exposure_frame,
        pacing_frame=pacing_frame,
    )

    return {
        "metrics": metrics,
        "portfolio_ledger": portfolio_ledger,
        "execution_plan": execution_plan,
        "signal_frame": signal_frame,
        "exposure_frame": exposure_frame,
        "pacing_frame": pacing_frame,
    }


def build_variant_signal_frame(
    variant_name: str,
    indicators: pd.DataFrame,
) -> pd.DataFrame:
    """Build a signal frame for one fixed diagnostic variant."""
    if variant_name == "current_baseline":
        return SignalEngine().generate_signal_frame(indicators)

    rows: list[dict[str, str | int]] = []
    for _, row in indicators.iterrows():
        trend_state = _trend_state(row)
        drawdown_state = _drawdown_state(float(row["rolling_drawdown"]))
        momentum_score = _momentum_score(row)
        regime_state = _variant_regime_state(
            variant_name=variant_name,
            row=row,
            trend_state=trend_state,
            drawdown_state=drawdown_state,
            momentum_score=momentum_score,
        )
        rows.append(
            {
                "regime_state": regime_state,
                "momentum_score": momentum_score,
                "trend_state": trend_state,
                "drawdown_state": drawdown_state,
            }
        )
    if not rows:
        raise VariantComparisonError(f"{variant_name} produced no signal rows")
    return pd.DataFrame(rows, index=indicators.index)


def _variant_regime_state(
    *,
    variant_name: str,
    row: pd.Series,
    trend_state: str,
    drawdown_state: str,
    momentum_score: int,
) -> str:
    if drawdown_state == "severe":
        return "bearish"

    if variant_name == "trend_only":
        if trend_state == "uptrend":
            return "bullish"
        if trend_state == "downtrend":
            return "bearish"
        return "neutral"

    if variant_name == "trend_no_neutral":
        return "bullish" if trend_state == "uptrend" else "bearish"

    if variant_name == "slope_only":
        slope = float(row["sma_200_slope"])
        if slope > 0:
            return "bullish"
        if slope < 0:
            return "bearish"
        return "neutral"

    if variant_name == "recovery_filter":
        if drawdown_state == "elevated":
            return "neutral" if momentum_score >= 1 else "bearish"
        if momentum_score >= 1 and trend_state == "uptrend":
            return "bullish"
        if momentum_score <= -1 and trend_state != "uptrend":
            return "bearish"
        return "neutral"

    raise VariantComparisonError(f"Unknown variant: {variant_name}")


def _trend_state(row: pd.Series) -> str:
    close = float(row["close"])
    sma_200 = float(row["sma_200"])
    slope = float(row["sma_200_slope"])
    if close > sma_200 and slope > 0:
        return "uptrend"
    if close < sma_200 and slope < 0:
        return "downtrend"
    return "mixed"


def _drawdown_state(rolling_drawdown: float) -> str:
    if rolling_drawdown <= -0.20:
        return "severe"
    if rolling_drawdown <= -0.10:
        return "elevated"
    return "normal"


def _momentum_score(row: pd.Series) -> int:
    score = 0
    for column in ["momentum_3m", "momentum_6m"]:
        value = float(row[column])
        score += 1 if value > 0 else -1 if value < 0 else 0
    return score


def _write_variant_outputs(
    *,
    output_dir: Path,
    metrics: dict[str, float | None],
    portfolio_ledger: pd.DataFrame,
    execution_plan: pd.DataFrame,
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
    pacing_frame: pd.DataFrame,
) -> None:
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=False)
    portfolio_ledger.to_csv(output_dir / "portfolio_ledger.csv", index_label="date")
    execution_plan.to_csv(output_dir / "execution_plan.csv")
    signal_frame.to_csv(output_dir / "signal_frame.csv")
    exposure_frame.to_csv(output_dir / "exposure_frame.csv")
    pacing_frame.to_csv(output_dir / "pacing_frame.csv")
    _save_equity_curve(portfolio_ledger, output_dir / "equity_curve.png")


def _summary_row(
    *,
    variant_name: str,
    metrics: dict[str, float | None],
    portfolio_ledger: pd.DataFrame,
    signal_frame: pd.DataFrame,
    exposure_frame: pd.DataFrame,
) -> dict[str, float | str | None]:
    del portfolio_ledger
    return {
        "variant_name": variant_name,
        "total_return": metrics.get("total_return"),
        "CAGR": metrics.get("cagr"),
        "max_drawdown": metrics.get("max_drawdown"),
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "total_turnover": metrics.get("total_turnover"),
        "average_exposure": float(exposure_frame["final_target_exposure"].mean()),
        "number_of_regime_changes": _count_changes(signal_frame["regime_state"]),
        "number_of_exposure_changes": _count_changes(
            exposure_frame["final_target_exposure"]
        ),
    }


def _count_changes(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int((series != series.shift()).sum() - 1)


def _save_equity_curve_comparison(
    equity_curves: dict[str, pd.Series],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    for variant_name, curve in equity_curves.items():
        axis.plot(curve.index, curve, label=variant_name)
    axis.set_title("Signal Variant Equity Curve Comparison")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio Value")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", "--start_date", dest="start_date", default=None)
    parser.add_argument("--end-date", "--end_date", dest="end_date", default=None)
    parser.add_argument(
        "--initial-cash",
        "--initial_cash",
        type=float,
        default=100_000.00,
    )
    parser.add_argument("--max-step", "--max_step", type=float, default=0.10)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="outputs/variant_comparison",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    run_variant_comparison(
        start_date=args.start_date,
        end_date=args.end_date,
        initial_cash=args.initial_cash,
        max_step=args.max_step,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
