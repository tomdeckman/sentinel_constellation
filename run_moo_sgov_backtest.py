"""Run the MOO/SGOV trend-no-neutral allocator prototype.

This is a single allocator prototype. It reuses the existing pipeline layers and
keeps the MOO signal rule local to this file.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from analyze_moo_sgov_outputs import analyze_moo_sgov_outputs
from run_ura_sgov_backtest import (
    MIN_LOOKBACK_ROWS,
    _filter_and_align_loaded_data,
    _json_ready_metrics,
    _save_equity_curve,
    _validate_loaded_data,
    _validate_stage_frame,
    _write_outputs,
    calculate_indicator_frame,
)

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.exposure import ExposureEngine
from sentinel_constellation.metrics import MetricsEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker

logger = logging.getLogger(__name__)

RISK_ON_TICKER = "MOO"
RISK_OFF_TICKER = "SGOV"


class MooSgovBacktestError(RuntimeError):
    """Raised when the MOO/SGOV prototype cannot complete."""


def build_moo_signal_frame(indicators: pd.DataFrame) -> pd.DataFrame:
    """Build the fixed trend-no-neutral signal frame for MOO/SGOV."""
    rows: list[dict[str, str | int]] = []
    for _, row in indicators.iterrows():
        bullish = float(row["close"]) > float(row["sma_200"]) and float(
            row["sma_200_slope"]
        ) > 0.0
        regime_state = "bullish" if bullish else "bearish"
        rows.append(
            {
                "regime_state": regime_state,
                "momentum_score": _momentum_score(row),
                "trend_state": "uptrend" if bullish else "downtrend",
                "drawdown_state": _drawdown_state(float(row["rolling_drawdown"])),
            }
        )
    if not rows:
        raise MooSgovBacktestError("MOO signal frame is empty")
    return pd.DataFrame(rows, index=indicators.index)


def run_moo_sgov_backtest(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    initial_cash: float = 100_000.00,
    max_step: float = 0.10,
    output_dir: Path = Path("outputs/moo_sgov"),
    data_loader: YahooFinanceDataLoader | None = None,
    generate_reports: bool = True,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    """Run the deterministic MOO/SGOV prototype pipeline."""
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
        raise MooSgovBacktestError(
            "Minimum lookback history not available after warmup: "
            f"{len(indicator_frame)}"
        )
    logger.info("Stage end: calculate indicators rows=%s", len(indicator_frame))

    logger.info("Stage start: generate MOO trend-no-neutral signals")
    signal_frame = build_moo_signal_frame(indicator_frame)
    _validate_stage_frame(signal_frame, stage="signals")
    logger.info("Stage end: generate signals rows=%s", len(signal_frame))

    exposure_frame = ExposureEngine().generate_target_frame(signal_frame)
    _validate_stage_frame(exposure_frame, stage="exposure")

    pacing_frame = PacingEngine(max_step=max_step).generate_target_frame(
        exposure_frame
    )
    _validate_stage_frame(pacing_frame, stage="pacing")

    execution_plan = ExecutionEngine().generate_plan_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        pacing=pacing_frame,
    )
    _validate_stage_frame(execution_plan, stage="execution")

    portfolio_ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    _validate_stage_frame(portfolio_ledger, stage="portfolio")

    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(portfolio_ledger)))
    _write_outputs(
        output_dir=output_dir,
        metrics=metrics,
        portfolio_ledger=portfolio_ledger,
        execution_plan=execution_plan,
        signal_frame=signal_frame,
        exposure_frame=exposure_frame,
        pacing_frame=pacing_frame,
    )
    _save_equity_curve(portfolio_ledger, output_dir / "equity_curve.png")

    if generate_reports:
        analyze_moo_sgov_outputs(output_dir)

    return {
        "metrics": metrics,
        "portfolio_ledger": portfolio_ledger,
        "execution_plan": execution_plan,
        "signal_frame": signal_frame,
        "exposure_frame": exposure_frame,
        "pacing_frame": pacing_frame,
    }


def _momentum_score(row: pd.Series) -> int:
    score = 0
    for column in ["momentum_3m", "momentum_6m"]:
        value = float(row[column])
        score += 1 if value > 0 else -1 if value < 0 else 0
    return score


def _drawdown_state(rolling_drawdown: float) -> str:
    if rolling_drawdown <= -0.20:
        return "severe"
    if rolling_drawdown <= -0.10:
        return "elevated"
    return "normal"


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
    parser.add_argument("--output-dir", "--output_dir", default="outputs/moo_sgov")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    run_moo_sgov_backtest(
        start_date=args.start_date,
        end_date=args.end_date,
        initial_cash=args.initial_cash,
        max_step=args.max_step,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
