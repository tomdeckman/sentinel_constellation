"""Run the first URA/SGOV Sentinel Constellation backtest.

This script is intentionally a thin orchestration layer. It wires together the
existing modules and writes reproducible artifacts under ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.exposure import ExposureEngine
from sentinel_constellation.metrics import MetricsEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker
from sentinel_constellation.signals import SignalEngine

logger = logging.getLogger(__name__)

RISK_ON_TICKER = "URA"
RISK_OFF_TICKER = "SGOV"
MIN_LOOKBACK_ROWS = 200


class BacktestRunnerError(RuntimeError):
    """Raised when the URA/SGOV backtest runner cannot complete."""


def calculate_indicator_frame(risk_on_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Calculate the indicator columns required by the signal layer."""
    _validate_ohlcv_input(risk_on_ohlcv, label="risk_on")
    close = pd.to_numeric(risk_on_ohlcv["close"], errors="coerce")
    sma_200 = close.rolling(MIN_LOOKBACK_ROWS, min_periods=MIN_LOOKBACK_ROWS).mean()
    indicators = pd.DataFrame(
        {
            "close": close,
            "momentum_3m": close.pct_change(63),
            "momentum_6m": close.pct_change(126),
            "sma_200": sma_200,
            "sma_200_slope": sma_200.diff(),
            "rolling_drawdown": (
                close
                / close.rolling(
                    MIN_LOOKBACK_ROWS,
                    min_periods=MIN_LOOKBACK_ROWS,
                ).max()
                - 1.0
            ),
        },
        index=risk_on_ohlcv.index,
    )
    return indicators.dropna()


def run_backtest(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    initial_cash: float = 100_000.00,
    max_step: float = 0.10,
    output_dir: Path = Path("outputs"),
    data_loader: YahooFinanceDataLoader | None = None,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    """Run the deterministic URA/SGOV backtest pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()

    logger.info("Stage start: load data")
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
        "Stage end: load data rows risk_on=%s risk_off=%s effective_start=%s",
        len(risk_on),
        len(risk_off),
        effective_start.date(),
    )

    logger.info("Stage start: calculate indicators")
    indicator_frame = calculate_indicator_frame(risk_on)
    _validate_stage_frame(indicator_frame, stage="indicators")
    if len(indicator_frame) < MIN_LOOKBACK_ROWS:
        raise BacktestRunnerError(
            "Minimum lookback history not available after warmup: "
            f"{len(indicator_frame)}"
        )
    logger.info("Stage end: calculate indicators rows=%s", len(indicator_frame))

    logger.info("Stage start: generate signals")
    signal_frame = SignalEngine().generate_signal_frame(indicator_frame)
    _validate_stage_frame(signal_frame, stage="signals")
    logger.info("Stage end: generate signals rows=%s", len(signal_frame))

    logger.info("Stage start: generate exposure targets")
    exposure_frame = ExposureEngine().generate_target_frame(signal_frame)
    _validate_stage_frame(exposure_frame, stage="exposure")
    logger.info("Stage end: generate exposure targets rows=%s", len(exposure_frame))

    logger.info("Stage start: generate paced execution targets")
    pacing_frame = PacingEngine(max_step=max_step).generate_target_frame(
        exposure_frame
    )
    _validate_stage_frame(pacing_frame, stage="pacing")
    logger.info(
        "Stage end: generate paced execution targets rows=%s",
        len(pacing_frame),
    )

    logger.info("Stage start: generate execution plan")
    execution_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        pacing=pacing_frame,
    )
    _validate_stage_frame(execution_plan, stage="execution")
    logger.info("Stage end: generate execution plan rows=%s", len(execution_plan))

    logger.info("Stage start: generate portfolio ledger")
    portfolio_ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    _validate_stage_frame(portfolio_ledger, stage="portfolio")
    logger.info("Stage end: generate portfolio ledger rows=%s", len(portfolio_ledger))

    logger.info("Stage start: calculate metrics")
    metrics = MetricsEngine().calculate(portfolio_ledger)
    metrics_dict = _json_ready_metrics(asdict(metrics))
    logger.info("Stage end: calculate metrics")

    logger.info("Stage start: write outputs")
    _write_outputs(
        output_dir=output_dir,
        metrics=metrics_dict,
        portfolio_ledger=portfolio_ledger,
        execution_plan=execution_plan,
        signal_frame=signal_frame,
        exposure_frame=exposure_frame,
        pacing_frame=pacing_frame,
    )
    logger.info("Stage end: write outputs")

    return {
        "metrics": metrics_dict,
        "portfolio_ledger": portfolio_ledger,
        "execution_plan": execution_plan,
        "signal_frame": signal_frame,
        "exposure_frame": exposure_frame,
        "pacing_frame": pacing_frame,
    }


def _write_outputs(
    *,
    output_dir: Path,
    metrics: dict[str, float],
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


def _save_equity_curve(portfolio_ledger: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(portfolio_ledger.index, portfolio_ledger["portfolio_value"])
    axis.set_title("Sentinel Constellation URA/SGOV Equity Curve")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio Value")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _json_ready_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    return {
        key: value if math.isfinite(float(value)) else None
        for key, value in metrics.items()
    }


def _validate_loaded_data(*, risk_on: pd.DataFrame, risk_off: pd.DataFrame) -> None:
    _validate_ohlcv_input(risk_on, label="risk_on")
    _validate_ohlcv_input(risk_off, label="risk_off")
    if risk_on.empty or risk_off.empty:
        raise BacktestRunnerError("Loaded dataframes must not be empty")

    overlap = risk_on.index.intersection(risk_off.index)
    if overlap.empty:
        raise BacktestRunnerError("Risk-on and risk-off date ranges do not overlap")


def _filter_and_align_loaded_data(
    *,
    risk_on: pd.DataFrame,
    risk_off: pd.DataFrame,
    start_date: str | None,
    end_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    requested_start = pd.Timestamp(start_date) if start_date is not None else None
    requested_end = pd.Timestamp(end_date) if end_date is not None else None

    overlap = risk_on.index.intersection(risk_off.index).sort_values()
    if overlap.empty:
        raise BacktestRunnerError("Risk-on and risk-off date ranges do not overlap")

    first_overlap = pd.Timestamp(overlap[0])
    effective_start = first_overlap
    if requested_start is not None:
        if requested_start < first_overlap:
            logger.warning(
                "Requested start_date %s is before first overlapping date %s; "
                "using %s",
                requested_start.date(),
                first_overlap.date(),
                first_overlap.date(),
            )
        else:
            effective_start = requested_start

    common_dates = overlap[overlap >= effective_start]
    if requested_end is not None:
        common_dates = common_dates[common_dates <= requested_end]

    if common_dates.empty:
        raise BacktestRunnerError(
            "No overlapping risk-on/risk-off dates remain after filtering"
        )

    return (
        risk_on.loc[common_dates].copy(),
        risk_off.loc[common_dates].copy(),
        pd.Timestamp(common_dates[0]),
    )


def _validate_ohlcv_input(data: pd.DataFrame, *, label: str) -> None:
    if data.empty:
        raise BacktestRunnerError(f"{label} dataframe is empty")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise BacktestRunnerError(f"{label} dataframe must use a DatetimeIndex")
    if not data.index.is_monotonic_increasing:
        raise BacktestRunnerError(f"{label} dataframe must be sorted ascending")
    if data.index.has_duplicates:
        raise BacktestRunnerError(f"{label} dataframe must not contain duplicates")
    required = {"open", "high", "low", "close", "adj_close", "volume"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise BacktestRunnerError(f"{label} dataframe missing columns: {missing}")


def _validate_stage_frame(frame: pd.DataFrame, *, stage: str) -> None:
    if frame.empty:
        raise BacktestRunnerError(f"{stage} stage produced an empty dataframe")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise BacktestRunnerError(f"{stage} stage must use a DatetimeIndex")
    if not frame.index.is_monotonic_increasing:
        raise BacktestRunnerError(f"{stage} stage timestamps are not sorted")
    if frame.index.has_duplicates:
        raise BacktestRunnerError(f"{stage} stage timestamps contain duplicates")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the URA/SGOV runner."""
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
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    try:
        run_backtest(
            start_date=args.start_date,
            end_date=args.end_date,
            initial_cash=args.initial_cash,
            max_step=args.max_step,
        )
    except Exception:
        logger.exception("Backtest pipeline failed validation or execution")
        raise


if __name__ == "__main__":
    main()
