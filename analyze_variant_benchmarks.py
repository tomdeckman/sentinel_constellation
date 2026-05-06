"""Compare signal variants against simple URA/SGOV benchmarks.

This report reads existing ``outputs/variant_comparison`` artifacts only. It
does not call data loaders or modify strategy logic.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from run_ura_sgov_backtest import _json_ready_metrics

from sentinel_constellation.metrics import MetricsEngine

BENCHMARK_WEIGHTS = {
    "buy_and_hold_URA": 1.0,
    "buy_and_hold_SGOV": 0.0,
    "static_50_50_URA_SGOV": 0.5,
    "static_60_40_URA_SGOV": 0.6,
}
REQUIRED_VARIANT_FILES = (
    "metrics.json",
    "portfolio_ledger.csv",
    "execution_plan.csv",
)


class BenchmarkComparisonError(RuntimeError):
    """Raised when benchmark comparison cannot complete."""


def analyze_variant_benchmarks(
    output_dir: Path = Path("outputs/variant_comparison"),
) -> pd.DataFrame:
    """Generate benchmark comparison artifacts for each variant."""
    variant_dirs = _variant_directories(output_dir)
    rows: list[dict[str, Any]] = []
    equity_curves: dict[str, pd.Series] = {}
    for variant_dir in variant_dirs:
        variant_name = variant_dir.name
        variant_ledger = _read_portfolio_ledger(variant_dir / "portfolio_ledger.csv")
        execution_plan = _read_execution_plan(variant_dir / "execution_plan.csv")
        benchmark_ledgers = build_benchmark_ledgers(
            execution_plan=execution_plan,
            variant_ledger=variant_ledger,
        )
        variant_metrics = _metrics_from_ledger(variant_ledger)
        ura_metrics = _metrics_from_ledger(benchmark_ledgers["buy_and_hold_URA"])
        rows.append(
            _comparison_row(
                variant_name=variant_name,
                strategy_name="strategy",
                metrics=variant_metrics,
                ura_metrics=ura_metrics,
            )
        )
        equity_curves[f"{variant_name}: strategy"] = variant_ledger[
            "portfolio_value"
        ]
        for benchmark_name, benchmark_ledger in benchmark_ledgers.items():
            benchmark_metrics = _metrics_from_ledger(benchmark_ledger)
            rows.append(
                _comparison_row(
                    variant_name=variant_name,
                    strategy_name=benchmark_name,
                    metrics=benchmark_metrics,
                    ura_metrics=ura_metrics,
                )
            )
            equity_curves[f"{variant_name}: {benchmark_name}"] = benchmark_ledger[
                "portfolio_value"
            ]

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "benchmark_comparison.csv", index=False)
    _write_report(comparison, output_dir / "benchmark_report.md")
    _write_equity_chart(equity_curves, output_dir / "benchmark_equity_curves.png")
    return comparison


def build_benchmark_ledgers(
    *,
    execution_plan: pd.DataFrame,
    variant_ledger: pd.DataFrame,
    initial_value: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Build benchmark ledgers from recorded execution-plan prices."""
    prices = _benchmark_prices(
        execution_plan=execution_plan,
        variant_ledger=variant_ledger,
    )
    start_value = (
        float(initial_value)
        if initial_value is not None
        else float(variant_ledger["portfolio_value"].iloc[0])
    )
    return {
        name: _static_weight_ledger(
            prices=prices,
            risk_on_weight=weight,
            initial_value=start_value,
        )
        for name, weight in BENCHMARK_WEIGHTS.items()
    }


def _benchmark_prices(
    *,
    execution_plan: pd.DataFrame,
    variant_ledger: pd.DataFrame,
) -> pd.DataFrame:
    required = {"execution_timestamp", "risk_on_open", "risk_off_open"}
    missing = sorted(required - set(execution_plan.columns))
    if missing:
        raise BenchmarkComparisonError(f"execution_plan missing columns: {missing}")
    prices = execution_plan.loc[
        :,
        ["execution_timestamp", "risk_on_open", "risk_off_open"],
    ].copy()
    prices["execution_timestamp"] = pd.to_datetime(prices["execution_timestamp"])
    prices = prices.drop_duplicates("execution_timestamp", keep="last")
    prices = prices.set_index("execution_timestamp").sort_index()
    aligned_dates = prices.index.intersection(variant_ledger.index)
    if len(aligned_dates) < 2:
        raise BenchmarkComparisonError("Not enough same-date benchmark observations")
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


def _variant_directories(output_dir: Path) -> list[Path]:
    if not output_dir.exists():
        raise BenchmarkComparisonError(f"Missing output directory: {output_dir}")
    variant_dirs = [
        path
        for path in output_dir.iterdir()
        if path.is_dir()
        and all((path / required).exists() for required in REQUIRED_VARIANT_FILES)
    ]
    if not variant_dirs:
        raise BenchmarkComparisonError("No variant output directories found")
    return sorted(variant_dirs, key=lambda path: path.name)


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


def _comparison_row(
    *,
    variant_name: str,
    strategy_name: str,
    metrics: dict[str, float | None],
    ura_metrics: dict[str, float | None],
) -> dict[str, Any]:
    total_return = metrics.get("total_return")
    max_drawdown = metrics.get("max_drawdown")
    ura_return = ura_metrics.get("total_return")
    ura_drawdown = ura_metrics.get("max_drawdown")
    return {
        "variant_name": variant_name,
        "strategy_name": strategy_name,
        "total_return": total_return,
        "CAGR": metrics.get("cagr"),
        "max_drawdown": max_drawdown,
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "volatility": metrics.get("volatility"),
        "outperformance_vs_buy_and_hold_URA": _safe_difference(
            total_return,
            ura_return,
        ),
        "drawdown_reduction_vs_buy_and_hold_URA": _safe_difference(
            max_drawdown,
            ura_drawdown,
        ),
        "return_drawdown_ratio": _return_drawdown_ratio(total_return, max_drawdown),
    }


def _safe_difference(
    left: float | None,
    right: float | None,
) -> float | None:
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


def _write_report(comparison: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Variant Benchmark Comparison",
        "",
        "This report compares strategy variants against fixed benchmark allocations.",
        "It is diagnostic, not optimization.",
        "",
        "## Interpretation",
        "",
        "- Positive outperformance means the row beat buy-and-hold URA "
        "on total return.",
        "- Positive drawdown reduction means the row had a less severe "
        "max drawdown than URA.",
        "- Return/drawdown ratio is total return divided by absolute max drawdown.",
        "",
        "## Comparison Table",
        "",
        comparison.to_markdown(index=False),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_equity_chart(
    equity_curves: dict[str, pd.Series],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(11, 6))
    for label, curve in equity_curves.items():
        if ": strategy" in label or "buy_and_hold_URA" in label:
            axis.plot(curve.index, curve, label=label)
    axis.set_title("Variant Strategy vs Buy-and-Hold URA")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio Value")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def file_hash(path: Path) -> str:
    """Return a deterministic file hash for tests."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="outputs/variant_comparison",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    analyze_variant_benchmarks(Path(args.output_dir))


if __name__ == "__main__":
    main()
