"""Generate observational paper-tracking logs for Constellation Core.

This runner freezes the locked Core frontier for observation only. It does not
place trades, connect to brokers, optimize, or modify strategy behavior.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allocator_registry import AllocatorConfig, load_allocator_config
from run_constellation import (
    allocator_weights_from_roles,
    build_weighted_constellation,
    load_allocator_roles,
)
from run_constellation_data_validation import common_symbol_dates
from run_return_engine_defensive_comparison import (
    build_return_engine_defensive_frames,
)
from run_trend_structure_comparison import (
    ROLE_WEIGHTS,
    _drawdown_curve,
    _prepare_allocator_data,
)
from run_ura_sgov_backtest import _validate_stage_frame

from sentinel_constellation.data import YahooFinanceDataLoader
from sentinel_constellation.execution import ExecutionEngine
from sentinel_constellation.pacing import PacingEngine
from sentinel_constellation.portfolio import PortfolioTracker

CORE_ALLOCATORS = (
    "USD_UUP",
    "URA_SGOV",
    "MOO_SGOV",
    "BDRY_SGOV",
    "FXA_FXY",
    "EEM_UUP",
)

QA_OK = "OK_TO_PAPER_TRACK"
QA_STALE = "STALE_DATA_BLOCK"
QA_ALIGNMENT = "DATA_ALIGNMENT_BLOCK"
QA_MISSING_PRICE = "MISSING_PRICE_BLOCK"
QA_REPORT_ERROR = "REPORT_VALIDATION_ERROR"

PORTFOLIO_SCHEMA = (
    "date",
    "portfolio_value",
    "daily_return",
    "cumulative_return",
    "drawdown",
    "return_engine_exposure",
    "diversifier_exposure",
    "stabilizer_exposure",
    "cash_sgov_allocation",
    "warnings",
    "operational_status",
)
SIGNAL_SCHEMA = (
    "date",
    "allocator",
    "role",
    "regime_state",
    "trend_state",
    "recovery_state",
    "defensive_state",
    "warnings",
    "operational_status",
)
EXPOSURE_SCHEMA = (
    "date",
    "allocator",
    "role",
    "role_weight",
    "target_exposure",
    "actual_exposure",
    "risk_off_exposure",
    "warnings",
    "operational_status",
)
QA_SCHEMA = (
    "date",
    "completed_candle_check",
    "stale_data_check",
    "symbol_alignment_check",
    "same_bar_execution_check",
    "schema_validation_check",
    "warnings",
    "operational_status",
)


class CorePaperRunnerError(RuntimeError):
    """Raised when Constellation Core paper logs cannot be generated."""


def run_constellation_core_paper(
    *,
    output_dir: Path = Path("logs/constellation_core_paper"),
    report_path: Path = Path("reports/constellation_core_daily_summary.csv"),
    initial_cash: float = 100_000.00,
    data_loader: YahooFinanceDataLoader | None = None,
    as_of_date: pd.Timestamp | None = None,
    stale_after_days: int = 5,
) -> dict[str, pd.DataFrame]:
    """Generate daily observational paper-tracking CSV outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()
    configs = [load_allocator_config(name) for name in CORE_ALLOCATORS]
    roles = load_allocator_roles(CORE_ALLOCATORS)
    allocator_weights = allocator_weights_from_roles(
        allocator_names=list(CORE_ALLOCATORS),
        allocator_roles=roles,
        role_weights=ROLE_WEIGHTS,
    )
    pipeline = _run_core_pipeline(
        configs=configs,
        roles=roles,
        allocator_weights=allocator_weights,
        data_loader=loader,
        initial_cash=initial_cash,
        as_of_date=as_of_date or pd.Timestamp.today().normalize(),
    )
    operational_as_of = as_of_date or pd.Timestamp.today().normalize()
    status, warnings, checks = validate_operational_state(
        latest_dates={
            symbol: frame.index.max()
            for symbol, frame in pipeline["prepared_symbols"].items()
        },
        execution_plans=pipeline["execution_plans"],
        as_of_date=operational_as_of,
        stale_after_days=stale_after_days,
        synchronized_latest_date=common_symbol_dates(
            pipeline["prepared_symbols"],
        ).max(),
    )
    portfolio = build_paper_portfolio_log(
        constellation=pipeline["constellation"],
        ledgers=pipeline["ledgers"],
        exposures=pipeline["exposures"],
        roles=roles,
        allocator_weights=allocator_weights,
        warnings=warnings,
        operational_status=status,
    )
    signal_log = build_signal_log(
        signals=pipeline["signals"],
        roles=roles,
        warnings=warnings,
        operational_status=status,
    )
    exposure_log = build_exposure_log(
        exposures=pipeline["exposures"],
        ledgers=pipeline["ledgers"],
        roles=roles,
        allocator_weights=allocator_weights,
        warnings=warnings,
        operational_status=status,
    )
    qa_log = build_qa_log(
        dates=portfolio["date"],
        checks=checks,
        warnings=warnings,
        operational_status=status,
    )
    try:
        validate_output_schema(portfolio, PORTFOLIO_SCHEMA)
        validate_output_schema(signal_log, SIGNAL_SCHEMA)
        validate_output_schema(exposure_log, EXPOSURE_SCHEMA)
        validate_output_schema(qa_log, QA_SCHEMA)
    except CorePaperRunnerError:
        status = QA_REPORT_ERROR
        warnings = "report validation failed"
        portfolio["operational_status"] = status
        portfolio["warnings"] = warnings
        signal_log["operational_status"] = status
        signal_log["warnings"] = warnings
        exposure_log["operational_status"] = status
        exposure_log["warnings"] = warnings
        qa_log["operational_status"] = status
        qa_log["warnings"] = warnings
        qa_log["schema_validation_check"] = False

    portfolio.to_csv(
        output_dir / "constellation_core_paper_portfolio.csv",
        index=False,
    )
    signal_log.to_csv(
        output_dir / "constellation_core_paper_signal_log.csv",
        index=False,
    )
    exposure_log.to_csv(
        output_dir / "constellation_core_paper_exposure_log.csv",
        index=False,
    )
    qa_log.to_csv(
        output_dir / "constellation_core_paper_operational_qa.csv",
        index=False,
    )
    portfolio.tail(1).to_csv(report_path, index=False)
    return {
        "portfolio": portfolio,
        "signal_log": signal_log,
        "exposure_log": exposure_log,
        "qa_log": qa_log,
    }


def _run_core_pipeline(
    *,
    configs: list[AllocatorConfig],
    roles: dict[str, str | None],
    allocator_weights: dict[str, float],
    data_loader: YahooFinanceDataLoader,
    initial_cash: float,
    as_of_date: pd.Timestamp,
) -> dict[str, Any]:
    ledgers: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    exposures: dict[str, pd.DataFrame] = {}
    execution_plans: dict[str, pd.DataFrame] = {}
    prepared_risk_on: dict[str, pd.DataFrame] = {}
    prepared_symbols: dict[str, pd.DataFrame] = {}
    completed_cutoff = pd.Timestamp(as_of_date).normalize()
    for config in configs:
        prepared = _prepare_allocator_data(config, data_loader=data_loader)
        prepared = {
            name: frame.loc[frame.index < completed_cutoff].copy()
            for name, frame in prepared.items()
        }
        signal_frame, exposure_frame, _ = build_return_engine_defensive_frames(
            "return_engine_conservative_recovery",
            roles[config.allocator_name],
            prepared["indicators"],
        )
        result = _run_allocator_pipeline(
            config=config,
            risk_on=prepared["risk_on"],
            risk_off=prepared["risk_off"],
            signal_frame=signal_frame,
            exposure_frame=exposure_frame,
            initial_cash=initial_cash,
        )
        ledgers[config.allocator_name] = result["portfolio_ledger"]
        signals[config.allocator_name] = signal_frame
        exposures[config.allocator_name] = exposure_frame
        execution_plans[config.allocator_name] = result["execution_plan"]
        prepared_risk_on[config.allocator_name] = prepared["risk_on"]
        prepared_symbols[config.risk_on_ticker] = prepared["risk_on"]
        prepared_symbols[config.risk_off_ticker] = prepared["risk_off"]
    constellation = build_weighted_constellation(
        ledgers,
        allocator_weights=allocator_weights,
        allocator_roles=roles,
        initial_value=initial_cash,
    )
    return {
        "constellation": constellation,
        "ledgers": ledgers,
        "signals": signals,
        "exposures": exposures,
        "execution_plans": execution_plans,
        "prepared_risk_on": prepared_risk_on,
        "prepared_symbols": prepared_symbols,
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
    portfolio_ledger = PortfolioTracker(initial_cash=initial_cash).build_ledger_frame(
        risk_on_ohlcv=risk_on,
        risk_off_ohlcv=risk_off,
        execution_plan=execution_plan,
    )
    return {
        "execution_plan": execution_plan,
        "portfolio_ledger": portfolio_ledger,
    }


def validate_operational_state(
    *,
    latest_dates: dict[str, pd.Timestamp],
    execution_plans: dict[str, pd.DataFrame],
    as_of_date: pd.Timestamp,
    stale_after_days: int,
    synchronized_latest_date: pd.Timestamp | None = None,
) -> tuple[str, str, dict[str, bool]]:
    """Return operational paper status, warnings, and check booleans."""
    latest = pd.DatetimeIndex(latest_dates.values())
    if synchronized_latest_date is None:
        synchronized_latest = latest.max() if len(set(latest)) == 1 else pd.NaT
    else:
        synchronized_latest = pd.Timestamp(synchronized_latest_date)
    aligned = bool(pd.notna(synchronized_latest))
    completed_candle = bool(aligned and synchronized_latest < as_of_date)
    stale = bool(
        aligned and int((as_of_date - synchronized_latest).days) <= stale_after_days
    )
    same_bar = not any(
        (plan["execution_timestamp"] <= plan.index).any()
        for plan in execution_plans.values()
    )
    checks = {
        "completed_candle_check": completed_candle,
        "stale_data_check": stale,
        "symbol_alignment_check": aligned,
        "same_bar_execution_check": same_bar,
        "schema_validation_check": True,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if not aligned:
        return QA_ALIGNMENT, "; ".join(failed), checks
    if not completed_candle:
        return QA_MISSING_PRICE, "; ".join(failed), checks
    if not stale:
        return QA_STALE, "; ".join(failed), checks
    if not same_bar:
        return QA_REPORT_ERROR, "; ".join(failed), checks
    return QA_OK, "", checks


def build_paper_portfolio_log(
    *,
    constellation: pd.DataFrame,
    ledgers: dict[str, pd.DataFrame],
    exposures: dict[str, pd.DataFrame],
    roles: dict[str, str | None],
    allocator_weights: dict[str, float],
    warnings: str,
    operational_status: str,
) -> pd.DataFrame:
    """Build the daily paper portfolio observation log."""
    frame = constellation.copy()
    frame["cumulative_return"] = frame["portfolio_value"] / frame[
        "portfolio_value"
    ].iloc[0] - 1.0
    frame["drawdown"] = _drawdown_curve(frame["portfolio_value"])
    actual_exposure = pd.DataFrame(
        {
            name: ledger["risk_on_weight"]
            .astype(float)
            .reindex(frame.index)
            .ffill()
            .fillna(0.0)
            for name, ledger in ledgers.items()
        }
    )
    target_exposure = pd.DataFrame(
        {
            name: exposure["final_target_exposure"]
            .astype(float)
            .reindex(frame.index)
            .ffill()
            .fillna(0.0)
            for name, exposure in exposures.items()
        }
    )
    for allocator in CORE_ALLOCATORS:
        frame[f"{allocator}_target_exposure"] = target_exposure[allocator]
        frame[f"{allocator}_actual_exposure"] = actual_exposure[allocator]
    for role in ["return_engine", "diversifier", "stabilizer"]:
        members = [name for name in CORE_ALLOCATORS if roles[name] == role]
        frame[f"{role}_exposure"] = sum(
            actual_exposure[name] * allocator_weights[name] for name in members
        )
    role_cols = [
        f"{role}_exposure"
        for role in ["return_engine", "diversifier", "stabilizer"]
    ]
    frame["cash_sgov_allocation"] = 1.0 - frame[role_cols].sum(axis=1)
    frame["warnings"] = warnings
    frame["operational_status"] = operational_status
    frame = frame.reset_index().rename(columns={"index": "date"})
    return frame


def build_signal_log(
    *,
    signals: dict[str, pd.DataFrame],
    roles: dict[str, str | None],
    warnings: str,
    operational_status: str,
) -> pd.DataFrame:
    """Build allocator regime and state observations."""
    rows: list[dict[str, Any]] = []
    for allocator, signal in signals.items():
        for date, row in signal.iterrows():
            trend_state = str(row["trend_state"])
            rows.append(
                {
                    "date": pd.Timestamp(date).date().isoformat(),
                    "allocator": allocator,
                    "role": roles[allocator],
                    "regime_state": row["regime_state"],
                    "trend_state": trend_state,
                    "recovery_state": "recovery" in trend_state,
                    "defensive_state": trend_state.startswith("rejected")
                    or trend_state == "defensive",
                    "warnings": warnings,
                    "operational_status": operational_status,
                }
            )
    return pd.DataFrame(rows)


def build_exposure_log(
    *,
    exposures: dict[str, pd.DataFrame],
    ledgers: dict[str, pd.DataFrame],
    roles: dict[str, str | None],
    allocator_weights: dict[str, float],
    warnings: str,
    operational_status: str,
) -> pd.DataFrame:
    """Build allocator target and actual exposure observations."""
    rows: list[dict[str, Any]] = []
    for allocator, exposure in exposures.items():
        actual = (
            ledgers[allocator]["risk_on_weight"]
            .reindex(exposure.index)
            .ffill()
            .fillna(0.0)
        )
        for date, row in exposure.iterrows():
            actual_value = float(actual.loc[date]) if date in actual.index else 0.0
            rows.append(
                {
                    "date": pd.Timestamp(date).date().isoformat(),
                    "allocator": allocator,
                    "role": roles[allocator],
                    "role_weight": allocator_weights[allocator],
                    "target_exposure": float(row["final_target_exposure"]),
                    "actual_exposure": actual_value,
                    "risk_off_exposure": 1.0 - actual_value,
                    "warnings": warnings,
                    "operational_status": operational_status,
                }
            )
    return pd.DataFrame(rows)


def build_qa_log(
    *,
    dates: pd.Series,
    checks: dict[str, bool],
    warnings: str,
    operational_status: str,
) -> pd.DataFrame:
    """Build daily operational QA status rows."""
    rows = []
    for date in dates:
        row = {"date": pd.Timestamp(date).date().isoformat(), **checks}
        row["warnings"] = warnings
        row["operational_status"] = operational_status
        rows.append(row)
    return pd.DataFrame(rows)


def validate_output_schema(
    frame: pd.DataFrame,
    required_columns: tuple[str, ...],
) -> None:
    """Validate that required columns are present in a paper output."""
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise CorePaperRunnerError(f"Missing required output columns: {missing}")


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default=str(Path("logs/constellation_core_paper")),
    )
    parser.add_argument(
        "--report-path",
        "--report_path",
        default=str(Path("reports/constellation_core_daily_summary.csv")),
    )
    parser.add_argument("--initial-cash", "--initial_cash", type=float, default=100_000)
    parser.add_argument("--stale-after-days", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_constellation_core_paper(
        output_dir=Path(args.output_dir),
        report_path=Path(args.report_path),
        initial_cash=args.initial_cash,
        stale_after_days=args.stale_after_days,
    )


if __name__ == "__main__":
    main()
