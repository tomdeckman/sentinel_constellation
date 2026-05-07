"""Generate reports for the MOO/SGOV allocator prototype outputs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from analyze_signal_behavior import analyze_signal_behavior
from analyze_ura_sgov_outputs import analyze_outputs
from run_ura_sgov_backtest import _json_ready_metrics

from sentinel_constellation.metrics import MetricsEngine

BENCHMARK_WEIGHTS = {
    "buy_and_hold_MOO": 1.0,
    "buy_and_hold_SGOV": 0.0,
    "static_50_50_MOO_SGOV": 0.5,
    "static_60_40_MOO_SGOV": 0.6,
}


class MooSgovAnalysisError(RuntimeError):
    """Raised when MOO/SGOV analysis cannot complete."""


def analyze_moo_sgov_outputs(output_dir: Path = Path("outputs/moo_sgov")) -> Path:
    """Generate validation, signal diagnostics, and benchmark reports."""
    analyze_outputs(output_dir)
    analyze_signal_behavior(output_dir)
    benchmark = analyze_moo_sgov_benchmarks(output_dir)
    if benchmark.empty:
        raise MooSgovAnalysisError("Benchmark comparison is empty")
    return output_dir / "benchmark_report.md"


def analyze_moo_sgov_benchmarks(output_dir: Path) -> pd.DataFrame:
    """Compare the MOO/SGOV strategy output against simple benchmarks."""
    ledger = _read_portfolio_ledger(output_dir / "portfolio_ledger.csv")
    execution = _read_execution_plan(output_dir / "execution_plan.csv")
    benchmark_ledgers = build_moo_benchmark_ledgers(
        execution_plan=execution,
        portfolio_ledger=ledger,
    )
    strategy_metrics = _metrics_from_ledger(ledger)
    moo_metrics = _metrics_from_ledger(benchmark_ledgers["buy_and_hold_MOO"])
    rows = [
        _comparison_row(
            strategy_name="strategy",
            metrics=strategy_metrics,
            moo_metrics=moo_metrics,
        )
    ]
    equity_curves = {"strategy": ledger["portfolio_value"]}
    for benchmark_name, benchmark_ledger in benchmark_ledgers.items():
        rows.append(
            _comparison_row(
                strategy_name=benchmark_name,
                metrics=_metrics_from_ledger(benchmark_ledger),
                moo_metrics=moo_metrics,
            )
        )
        equity_curves[benchmark_name] = benchmark_ledger["portfolio_value"]

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "benchmark_comparison.csv", index=False)
    _write_benchmark_report(comparison, output_dir / "benchmark_report.md")
    _write_benchmark_chart(equity_curves, output_dir / "benchmark_equity_curves.png")
    return comparison


def build_moo_benchmark_ledgers(
    *,
    execution_plan: pd.DataFrame,
    portfolio_ledger: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build MOO/SGOV benchmark ledgers from recorded execution prices."""
    prices = _benchmark_prices(
        execution_plan=execution_plan,
        portfolio_ledger=portfolio_ledger,
    )
    initial_value = float(portfolio_ledger["portfolio_value"].iloc[0])
    return {
        benchmark_name: _static_weight_ledger(
            prices=prices,
            risk_on_weight=weight,
            initial_value=initial_value,
        )
        for benchmark_name, weight in BENCHMARK_WEIGHTS.items()
    }


def _benchmark_prices(
    *,
    execution_plan: pd.DataFrame,
    portfolio_ledger: pd.DataFrame,
) -> pd.DataFrame:
    required = {"execution_timestamp", "risk_on_open", "risk_off_open"}
    missing = sorted(required - set(execution_plan.columns))
    if missing:
        raise MooSgovAnalysisError(f"execution_plan missing columns: {missing}")
    prices = execution_plan.loc[
        :,
        ["execution_timestamp", "risk_on_open", "risk_off_open"],
    ].copy()
    prices["execution_timestamp"] = pd.to_datetime(prices["execution_timestamp"])
    prices = prices.drop_duplicates("execution_timestamp", keep="last")
    prices = prices.set_index("execution_timestamp").sort_index()
    aligned_dates = prices.index.intersection(portfolio_ledger.index)
    if len(aligned_dates) < 2:
        raise MooSgovAnalysisError("Not enough same-date benchmark observations")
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


def _comparison_row(
    *,
    strategy_name: str,
    metrics: dict[str, float | None],
    moo_metrics: dict[str, float | None],
) -> dict[str, Any]:
    total_return = metrics.get("total_return")
    max_drawdown = metrics.get("max_drawdown")
    moo_return = moo_metrics.get("total_return")
    moo_drawdown = moo_metrics.get("max_drawdown")
    return {
        "strategy_name": strategy_name,
        "total_return": total_return,
        "CAGR": metrics.get("cagr"),
        "max_drawdown": max_drawdown,
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "volatility": metrics.get("volatility"),
        "outperformance_vs_buy_and_hold_MOO": _safe_difference(
            total_return,
            moo_return,
        ),
        "drawdown_reduction_vs_buy_and_hold_MOO": _safe_difference(
            max_drawdown,
            moo_drawdown,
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


def _write_benchmark_report(comparison: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# MOO/SGOV Benchmark Comparison",
        "",
        "This report compares the MOO/SGOV prototype against fixed benchmarks.",
        "It is diagnostic, not optimization.",
        "",
        "## Benchmarks",
        "",
        "- buy-and-hold MOO",
        "- buy-and-hold SGOV",
        "- static 50/50 MOO/SGOV",
        "- static 60/40 MOO/SGOV",
        "",
        "## Comparison Table",
        "",
        comparison.to_markdown(index=False),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_benchmark_chart(
    equity_curves: dict[str, pd.Series],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    for label, curve in equity_curves.items():
        axis.plot(curve.index, curve, label=label)
    axis.set_title("MOO/SGOV Strategy vs Benchmarks")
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
    parser.add_argument("--output-dir", "--output_dir", default="outputs/moo_sgov")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    analyze_moo_sgov_outputs(Path(args.output_dir))


if __name__ == "__main__":
    main()
