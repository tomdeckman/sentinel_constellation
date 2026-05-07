"""Run one configured Sentinel Constellation allocator."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allocator_registry import AllocatorConfig, load_allocator_config
from analyze_signal_behavior import analyze_signal_behavior
from analyze_ura_sgov_outputs import analyze_outputs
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
    generate_reports: bool = True,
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
    if generate_reports:
        generate_allocator_reports(config=config, output_dir=output_dir)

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
    generate_reports: bool = True,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    """Load an allocator config and run it."""
    config = load_allocator_config(config_name_or_path)
    return run_configured_allocator(
        config,
        end_date=end_date,
        initial_cash=initial_cash,
        output_root=output_root,
        data_loader=data_loader,
        generate_reports=generate_reports,
    )


def generate_allocator_reports(*, config: AllocatorConfig, output_dir: Path) -> None:
    """Generate validation, diagnostics, and benchmark reports for one allocator."""
    analyze_outputs(output_dir)
    analyze_signal_behavior(output_dir)
    write_pacing_diagnostics(output_dir)
    comparison = analyze_allocator_benchmarks(config=config, output_dir=output_dir)
    if comparison.empty:
        raise AllocatorRunnerError(f"{config.allocator_name} benchmark report is empty")


def write_pacing_diagnostics(output_dir: Path) -> dict[str, float | None]:
    """Write simple pacing diagnostics from existing pacing output."""
    pacing = pd.read_csv(output_dir / "pacing_frame.csv", parse_dates=["date"])
    pacing = pacing.set_index("date").sort_index()
    diagnostics = pacing_diagnostics(pacing)
    pd.DataFrame([diagnostics]).to_csv(
        output_dir / "pacing_diagnostics.csv",
        index=False,
    )
    re_risk = _format_days(diagnostics["average_re_risk_duration"])
    de_risk = _format_days(diagnostics["average_de_risk_duration"])
    ramping = _format_pct(diagnostics["time_spent_ramping_exposure"])
    lines = [
        "# Pacing Diagnostics",
        "",
        "This report inspects paced exposure transitions. It is not optimization.",
        "",
        f"- Average re-risk duration: {re_risk}",
        f"- Average de-risk duration: {de_risk}",
        f"- Time spent ramping exposure: {ramping}",
        "",
    ]
    (output_dir / "pacing_diagnostics.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    return diagnostics


def pacing_diagnostics(pacing: pd.DataFrame) -> dict[str, float | None]:
    """Calculate deterministic diagnostics for re-risk/de-risk pacing runs."""
    if pacing.empty:
        raise AllocatorRunnerError("pacing diagnostics require non-empty pacing output")
    required = {"pacing_action", "execution_target_exposure", "final_target_exposure"}
    missing = sorted(required - set(pacing.columns))
    if missing:
        raise AllocatorRunnerError(f"pacing output missing columns: {missing}")

    actions = pacing["pacing_action"].astype(str)
    ramping = (
        pacing["execution_target_exposure"].astype(float)
        != pacing["final_target_exposure"].astype(float)
    )
    return {
        "average_re_risk_duration": _average_action_run_length(actions, "increase"),
        "average_de_risk_duration": _average_action_run_length(actions, "decrease"),
        "time_spent_ramping_exposure": float(ramping.mean()),
    }


def _average_action_run_length(actions: pd.Series, action: str) -> float | None:
    run_lengths: list[int] = []
    current = 0
    for value in actions:
        if value == action:
            current += 1
        elif current:
            run_lengths.append(current)
            current = 0
    if current:
        run_lengths.append(current)
    if not run_lengths:
        return None
    return float(sum(run_lengths) / len(run_lengths))


def analyze_allocator_benchmarks(
    *,
    config: AllocatorConfig,
    output_dir: Path,
) -> pd.DataFrame:
    """Build fixed benchmark comparisons for a configured allocator."""
    portfolio_ledger = _read_portfolio_ledger(output_dir / "portfolio_ledger.csv")
    execution_plan = _read_execution_plan(output_dir / "execution_plan.csv")
    benchmark_ledgers = build_allocator_benchmark_ledgers(
        config=config,
        execution_plan=execution_plan,
        portfolio_ledger=portfolio_ledger,
    )
    strategy_metrics = _metrics_from_ledger(portfolio_ledger)
    risk_on_benchmark = f"buy_and_hold_{config.risk_on_ticker}"
    risk_on_metrics = _metrics_from_ledger(benchmark_ledgers[risk_on_benchmark])

    rows = [
        _benchmark_comparison_row(
            strategy_name="strategy",
            metrics=strategy_metrics,
            risk_on_metrics=risk_on_metrics,
            risk_on_ticker=config.risk_on_ticker,
        )
    ]
    equity_curves = {"strategy": portfolio_ledger["portfolio_value"]}
    for benchmark_name, benchmark_ledger in benchmark_ledgers.items():
        rows.append(
            _benchmark_comparison_row(
                strategy_name=benchmark_name,
                metrics=_metrics_from_ledger(benchmark_ledger),
                risk_on_metrics=risk_on_metrics,
                risk_on_ticker=config.risk_on_ticker,
            )
        )
        equity_curves[benchmark_name] = benchmark_ledger["portfolio_value"]

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "benchmark_comparison.csv", index=False)
    _write_benchmark_report(
        config=config,
        comparison=comparison,
        output_path=output_dir / "benchmark_report.md",
    )
    _write_benchmark_chart(
        config=config,
        equity_curves=equity_curves,
        output_path=output_dir / "benchmark_equity_curves.png",
    )
    return comparison


def build_allocator_benchmark_ledgers(
    *,
    config: AllocatorConfig,
    execution_plan: pd.DataFrame,
    portfolio_ledger: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build configured static benchmark ledgers from recorded execution prices."""
    prices = _benchmark_prices(
        execution_plan=execution_plan,
        portfolio_ledger=portfolio_ledger,
    )
    initial_value = float(portfolio_ledger["portfolio_value"].iloc[0])
    return {
        benchmark_name: _static_weight_ledger(
            prices=prices,
            risk_on_weight=_benchmark_weight(benchmark_name, config=config),
            initial_value=initial_value,
        )
        for benchmark_name in config.benchmark_definitions
    }


def _benchmark_weight(benchmark_name: str, *, config: AllocatorConfig) -> float:
    static_50_50 = f"static_50_50_{config.risk_on_ticker}_{config.risk_off_ticker}"
    static_60_40 = f"static_60_40_{config.risk_on_ticker}_{config.risk_off_ticker}"
    if benchmark_name == f"buy_and_hold_{config.risk_on_ticker}":
        return 1.0
    if benchmark_name == f"buy_and_hold_{config.risk_off_ticker}":
        return 0.0
    if benchmark_name == static_50_50:
        return 0.5
    if benchmark_name == static_60_40:
        return 0.6
    raise AllocatorRunnerError(
        f"Unsupported benchmark {benchmark_name!r} for {config.allocator_name}"
    )


def _benchmark_prices(
    *,
    execution_plan: pd.DataFrame,
    portfolio_ledger: pd.DataFrame,
) -> pd.DataFrame:
    required = {"execution_timestamp", "risk_on_open", "risk_off_open"}
    missing = sorted(required - set(execution_plan.columns))
    if missing:
        raise AllocatorRunnerError(f"execution_plan missing columns: {missing}")
    prices = execution_plan.loc[
        :,
        ["execution_timestamp", "risk_on_open", "risk_off_open"],
    ].copy()
    prices["execution_timestamp"] = pd.to_datetime(prices["execution_timestamp"])
    prices = prices.drop_duplicates("execution_timestamp", keep="last")
    prices = prices.set_index("execution_timestamp").sort_index()
    aligned_dates = prices.index.intersection(portfolio_ledger.index)
    if len(aligned_dates) < 2:
        raise AllocatorRunnerError("Not enough same-date benchmark observations")
    return prices.loc[aligned_dates]


def _static_weight_ledger(
    *,
    prices: pd.DataFrame,
    risk_on_weight: float,
    initial_value: float,
) -> pd.DataFrame:
    risk_off_weight = 1.0 - risk_on_weight
    risk_on_return = prices["risk_on_open"].pct_change().fillna(0.0)
    risk_off_return = prices["risk_off_open"].pct_change().fillna(0.0)
    daily_return = risk_on_weight * risk_on_return + risk_off_weight * risk_off_return
    portfolio_value = initial_value * (1.0 + daily_return).cumprod()
    return pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "daily_return": daily_return,
            "turnover": 0.0,
        },
        index=pd.DatetimeIndex(prices.index, name="date"),
    )


def _benchmark_comparison_row(
    *,
    strategy_name: str,
    metrics: dict[str, float | None],
    risk_on_metrics: dict[str, float | None],
    risk_on_ticker: str,
) -> dict[str, Any]:
    total_return = metrics.get("total_return")
    max_drawdown = metrics.get("max_drawdown")
    risk_on_return = risk_on_metrics.get("total_return")
    risk_on_drawdown = risk_on_metrics.get("max_drawdown")
    return {
        "strategy_name": strategy_name,
        "total_return": total_return,
        "CAGR": metrics.get("cagr"),
        "max_drawdown": max_drawdown,
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "volatility": metrics.get("volatility"),
        f"outperformance_vs_buy_and_hold_{risk_on_ticker}": _safe_difference(
            total_return,
            risk_on_return,
        ),
        f"drawdown_reduction_vs_buy_and_hold_{risk_on_ticker}": _safe_difference(
            max_drawdown,
            risk_on_drawdown,
        ),
        "return_drawdown_ratio": _return_drawdown_ratio(total_return, max_drawdown),
    }


def _read_portfolio_ledger(path: Path) -> pd.DataFrame:
    ledger = pd.read_csv(path, parse_dates=["date"])
    return ledger.set_index("date").sort_index()


def _read_execution_plan(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        parse_dates=["decision_timestamp", "execution_timestamp"],
    )


def _metrics_from_ledger(ledger: pd.DataFrame) -> dict[str, float | None]:
    return _json_ready_metrics(asdict(MetricsEngine().calculate(ledger)))


def _safe_difference(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(left - right)


def _return_drawdown_ratio(
    total_return: float | None,
    max_drawdown: float | None,
) -> float | None:
    if total_return is None or max_drawdown is None or max_drawdown == 0.0:
        return None
    return float(total_return / abs(max_drawdown))


def _format_days(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.2f} days"


def _format_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:,.2f}%"


def _write_benchmark_report(
    *,
    config: AllocatorConfig,
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    lines = [
        f"# {config.allocator_name} Benchmark Comparison",
        "",
        "This report compares the allocator against fixed benchmarks.",
        "It is diagnostic, not optimization.",
        "",
        "## Benchmarks",
        "",
        "\n".join(f"- {name}" for name in config.benchmark_definitions),
        "",
        "## Comparison Table",
        "",
        comparison.to_markdown(index=False),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_benchmark_chart(
    *,
    config: AllocatorConfig,
    equity_curves: dict[str, pd.Series],
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    for label, curve in equity_curves.items():
        axis.plot(curve.index, curve, label=label)
    axis.set_title(f"{config.allocator_name} Strategy vs Benchmarks")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio Value")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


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
