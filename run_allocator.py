"""Run one configured Sentinel Constellation allocator."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allocator_registry import AllocatorConfig, load_allocator_config
from run_signal_variant_comparison import build_variant_signal_frame
from run_ura_sgov_backtest import (
    MIN_LOOKBACK_ROWS,
    _filter_and_align_loaded_data,
    _json_ready_metrics,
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


class AllocatorRunnerError(RuntimeError):
    """Raised when a configured allocator run cannot complete."""


def run_configured_allocator(
    config: AllocatorConfig,
    *,
    end_date: str | None = None,
    initial_cash: float = 100_000.00,
    output_root: Path = Path("outputs"),
    data_loader: YahooFinanceDataLoader | None = None,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    """Run the full pipeline for one allocator config."""
    output_dir = output_root / config.allocator_name
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()

    logger.info("Allocator %s stage start: load data", config.allocator_name)
    risk_on = loader.fetch_ohlcv(
        config.risk_on_ticker,
        start=config.start_date,
        end=end_date,
    )
    risk_off = loader.fetch_ohlcv(
        config.risk_off_ticker,
        start=config.start_date,
        end=end_date,
    )
    _validate_loaded_data(risk_on=risk_on, risk_off=risk_off)
    risk_on, risk_off, effective_start = _filter_and_align_loaded_data(
        risk_on=risk_on,
        risk_off=risk_off,
        start_date=config.start_date,
        end_date=end_date,
    )
    logger.info(
        "Allocator %s stage end: load data risk_on=%s risk_off=%s effective_start=%s",
        config.allocator_name,
        len(risk_on),
        len(risk_off),
        effective_start.date(),
    )

    logger.info("Allocator %s stage start: indicators", config.allocator_name)
    indicator_frame = calculate_indicator_frame(risk_on)
    _validate_stage_frame(indicator_frame, stage=f"{config.allocator_name} indicators")
    if len(indicator_frame) < MIN_LOOKBACK_ROWS:
        raise AllocatorRunnerError(
            f"{config.allocator_name} lacks minimum lookback history after warmup: "
            f"{len(indicator_frame)}"
        )
    logger.info(
        "Allocator %s stage end: indicators rows=%s",
        config.allocator_name,
        len(indicator_frame),
    )

    signal_frame = build_variant_signal_frame(
        config.signal_structure,
        indicator_frame,
    )
    _validate_stage_frame(signal_frame, stage=f"{config.allocator_name} signals")

    exposure_frame = ExposureEngine().generate_target_frame(signal_frame)
    _validate_stage_frame(exposure_frame, stage=f"{config.allocator_name} exposure")

    pacing_frame = PacingEngine(max_step=config.max_step).generate_target_frame(
        exposure_frame
    )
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

    return {
        "metrics": metrics,
        "portfolio_ledger": portfolio_ledger,
        "execution_plan": execution_plan,
        "signal_frame": signal_frame,
        "exposure_frame": exposure_frame,
        "pacing_frame": pacing_frame,
    }


def run_allocator(
    config_name_or_path: str | Path,
    *,
    end_date: str | None = None,
    initial_cash: float = 100_000.00,
    output_root: Path = Path("outputs"),
    data_loader: YahooFinanceDataLoader | None = None,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    """Load an allocator config and run it."""
    config = load_allocator_config(config_name_or_path)
    return run_configured_allocator(
        config,
        end_date=end_date,
        initial_cash=initial_cash,
        output_root=output_root,
        data_loader=data_loader,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocator", help="Allocator config name or JSON path")
    parser.add_argument("--end-date", "--end_date", dest="end_date", default=None)
    parser.add_argument(
        "--initial-cash",
        "--initial_cash",
        type=float,
        default=100_000.00,
    )
    parser.add_argument("--output-root", "--output_root", default="outputs")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    run_allocator(
        args.allocator,
        end_date=args.end_date,
        initial_cash=args.initial_cash,
        output_root=Path(args.output_root),
    )


if __name__ == "__main__":
    main()
