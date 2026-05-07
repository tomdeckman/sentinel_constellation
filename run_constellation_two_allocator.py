"""Combine URA/SGOV and MOO/SGOV allocator ledgers into a simple constellation.

This portfolio-level prototype reads existing allocator output ledgers only. It
does not rerun data, signals, execution, portfolio accounting, or backtests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import pandas as pd
from run_ura_sgov_backtest import _json_ready_metrics

from sentinel_constellation.metrics import MetricsEngine

matplotlib.use("Agg")

DEFAULT_URA_LEDGER = Path(
    "outputs/variant_comparison/trend_no_neutral/portfolio_ledger.csv"
)
DEFAULT_MOO_LEDGER = Path("outputs/moo_sgov/portfolio_ledger.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/constellation_two_allocator")


class ConstellationPrototypeError(RuntimeError):
    """Raised when constellation construction cannot complete."""


def run_constellation_two_allocator(
    *,
    ura_ledger_path: Path = DEFAULT_URA_LEDGER,
    moo_ledger_path: Path = DEFAULT_MOO_LEDGER,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    initial_value: float = 100_000.00,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    """Build the equal-weight two-allocator constellation ledger and reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ura_ledger = _read_allocator_ledger(ura_ledger_path, label="URA allocator")
    moo_ledger = _read_allocator_ledger(moo_ledger_path, label="MOO allocator")
    ura_aligned, moo_aligned = _align_ledgers(ura_ledger, moo_ledger)

    constellation = build_daily_rebalanced_constellation(
        ura_ledger=ura_aligned,
        moo_ledger=moo_aligned,
        initial_value=initial_value,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(constellation)))
    correlation = _allocator_return_correlation(ura_aligned, moo_aligned)
    metrics["allocator_daily_return_correlation"] = correlation

    benchmarks = build_constellation_benchmarks(
        ura_ledger=ura_aligned,
        moo_ledger=moo_aligned,
        initial_value=initial_value,
    )
    benchmark_comparison = _benchmark_comparison(
        constellation=constellation,
        benchmarks=benchmarks,
    )

    _write_outputs(
        output_dir=output_dir,
        constellation=constellation,
        metrics=metrics,
        benchmark_comparison=benchmark_comparison,
        correlation=correlation,
    )
    return {
        "constellation_ledger": constellation,
        "metrics": metrics,
        "benchmark_comparison": benchmark_comparison,
    }


def build_daily_rebalanced_constellation(
    *,
    ura_ledger: pd.DataFrame,
    moo_ledger: pd.DataFrame,
    initial_value: float,
) -> pd.DataFrame:
    """Build a daily rebalanced 50/50 allocator blend."""
    daily_return = (
        0.5 * ura_ledger["daily_return"].astype(float)
        + 0.5 * moo_ledger["daily_return"].astype(float)
    )
    daily_return.iloc[0] = 0.0
    portfolio_value = initial_value * (1.0 + daily_return).cumprod()
    return pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "ura_allocator_weight": 0.5,
            "moo_allocator_weight": 0.5,
            "ura_allocator_value": portfolio_value * 0.5,
            "moo_allocator_value": portfolio_value * 0.5,
            "daily_return": daily_return,
            "turnover": 0.0,
        },
        index=pd.DatetimeIndex(ura_ledger.index, name="date"),
    )


def build_constellation_benchmarks(
    *,
    ura_ledger: pd.DataFrame,
    moo_ledger: pd.DataFrame,
    initial_value: float,
) -> dict[str, pd.DataFrame]:
    """Build ledger-only benchmark curves for the constellation report."""
    return {
        "buy_and_hold_URA": _standalone_allocator_curve(
            ledger=ura_ledger,
            initial_value=initial_value,
        ),
        "buy_and_hold_MOO": _standalone_allocator_curve(
            ledger=moo_ledger,
            initial_value=initial_value,
        ),
        "static_50_50_URA_MOO": build_daily_rebalanced_constellation(
            ura_ledger=ura_ledger,
            moo_ledger=moo_ledger,
            initial_value=initial_value,
        ),
        "static_50_50_allocator_no_daily_rebalance": _no_rebalance_blend(
            ura_ledger=ura_ledger,
            moo_ledger=moo_ledger,
            initial_value=initial_value,
        ),
    }


def _standalone_allocator_curve(
    *,
    ledger: pd.DataFrame,
    initial_value: float,
) -> pd.DataFrame:
    daily_return = ledger["daily_return"].astype(float).copy()
    daily_return.iloc[0] = 0.0
    portfolio_value = initial_value * (1.0 + daily_return).cumprod()
    return pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "daily_return": daily_return,
            "turnover": 0.0,
        },
        index=pd.DatetimeIndex(ledger.index, name="date"),
    )


def _no_rebalance_blend(
    *,
    ura_ledger: pd.DataFrame,
    moo_ledger: pd.DataFrame,
    initial_value: float,
) -> pd.DataFrame:
    ura_growth = ura_ledger["portfolio_value"] / ura_ledger["portfolio_value"].iloc[0]
    moo_growth = moo_ledger["portfolio_value"] / moo_ledger["portfolio_value"].iloc[0]
    portfolio_value = initial_value * (0.5 * ura_growth + 0.5 * moo_growth)
    daily_return = portfolio_value.pct_change().fillna(0.0)
    return pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "daily_return": daily_return,
            "turnover": 0.0,
        },
        index=pd.DatetimeIndex(ura_ledger.index, name="date"),
    )


def _benchmark_comparison(
    *,
    constellation: pd.DataFrame,
    benchmarks: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = [
        _comparison_row("constellation_daily_rebalanced", constellation),
    ]
    rows.extend(
        _comparison_row(benchmark_name, benchmark)
        for benchmark_name, benchmark in benchmarks.items()
    )
    return pd.DataFrame(rows)


def _comparison_row(name: str, ledger: pd.DataFrame) -> dict[str, float | str | None]:
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(ledger)))
    return {
        "benchmark_name": name,
        "total_return": metrics.get("total_return"),
        "CAGR": metrics.get("cagr"),
        "max_drawdown": metrics.get("max_drawdown"),
        "volatility": metrics.get("volatility"),
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "ulcer_index": metrics.get("ulcer_index"),
        "time_underwater": metrics.get("time_underwater_pct"),
        "benchmark_note": _benchmark_note(name),
    }


def _benchmark_note(name: str) -> str:
    if name in {"buy_and_hold_URA", "buy_and_hold_MOO", "static_50_50_URA_MOO"}:
        return "ledger-only proxy; raw ETF prices are not read by this prototype"
    if name == "static_50_50_allocator_no_daily_rebalance":
        return "true no-rebalance blend of the two allocator ledgers"
    return "daily rebalanced constellation portfolio"


def _read_allocator_ledger(path: Path, *, label: str) -> pd.DataFrame:
    if not path.exists():
        raise ConstellationPrototypeError(f"Missing {label} ledger: {path}")
    ledger = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    _validate_allocator_ledger(ledger, label=label)
    return ledger


def _validate_allocator_ledger(ledger: pd.DataFrame, *, label: str) -> None:
    if ledger.empty:
        raise ConstellationPrototypeError(f"{label} ledger is empty")
    if ledger.index.has_duplicates:
        raise ConstellationPrototypeError(f"{label} ledger has duplicate dates")
    required = {"portfolio_value", "daily_return"}
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise ConstellationPrototypeError(f"{label} ledger missing columns: {missing}")
    if ledger["portfolio_value"].isna().any() or ledger["daily_return"].isna().any():
        raise ConstellationPrototypeError(f"{label} ledger contains NaN values")


def _align_ledgers(
    ura_ledger: pd.DataFrame,
    moo_ledger: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    overlap = ura_ledger.index.intersection(moo_ledger.index).sort_values()
    if len(overlap) < 2:
        raise ConstellationPrototypeError("Allocator ledgers do not overlap enough")
    return ura_ledger.loc[overlap].copy(), moo_ledger.loc[overlap].copy()


def _allocator_return_correlation(
    ura_ledger: pd.DataFrame,
    moo_ledger: pd.DataFrame,
) -> float | None:
    correlation = ura_ledger["daily_return"].corr(moo_ledger["daily_return"])
    if pd.isna(correlation):
        return None
    return float(correlation)


def file_hash(path: Path) -> str:
    """Return a stable SHA-256 hash for mutation-safety tests."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_outputs(
    *,
    output_dir: Path,
    constellation: pd.DataFrame,
    metrics: dict[str, float | None],
    benchmark_comparison: pd.DataFrame,
    correlation: float | None,
) -> None:
    constellation.to_csv(output_dir / "constellation_ledger.csv", index_label="date")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=False)
    benchmark_comparison.to_csv(output_dir / "benchmark_comparison.csv", index=False)
    _write_report(
        output_dir / "constellation_report.md",
        metrics=metrics,
        correlation=correlation,
        benchmark_comparison=benchmark_comparison,
    )
    _line_chart(
        constellation["portfolio_value"],
        output_dir / "equity_curve.png",
        title="Two-Allocator Constellation Equity Curve",
        ylabel="Portfolio Value",
    )
    drawdown = (
        constellation["portfolio_value"] / constellation["portfolio_value"].cummax()
        - 1.0
    )
    _line_chart(
        drawdown,
        output_dir / "drawdown_curve.png",
        title="Two-Allocator Constellation Drawdown",
        ylabel="Drawdown",
    )


def _write_report(
    output_path: Path,
    *,
    metrics: dict[str, float | None],
    correlation: float | None,
    benchmark_comparison: pd.DataFrame,
) -> None:
    lines = [
        "# Two-Allocator Constellation Report",
        "",
        "This report combines existing URA/SGOV and MOO/SGOV allocator ledgers.",
        "It is portfolio-level diagnostics, not optimization.",
        "",
        "## Summary",
        "",
        f"- Total return: {_format_pct(metrics.get('total_return'))}",
        f"- CAGR: {_format_pct(metrics.get('cagr'))}",
        f"- Max drawdown: {_format_pct(metrics.get('max_drawdown'))}",
        f"- Volatility: {_format_pct(metrics.get('volatility'))}",
        f"- Sharpe: {_format_number(metrics.get('sharpe_ratio'))}",
        f"- Sortino: {_format_number(metrics.get('sortino_ratio'))}",
        f"- Ulcer index: {_format_number(metrics.get('ulcer_index'))}",
        f"- Time underwater: {_format_pct(metrics.get('time_underwater_pct'))}",
        f"- Allocator return correlation: {_format_number(correlation)}",
        "",
        "## Benchmark Caveat",
        "",
        "This script is restricted to allocator ledger inputs only. Raw URA and MOO "
        "buy-and-hold asset prices are not available from those ledgers, so the "
        "buy-and-hold URA, buy-and-hold MOO, and static 50/50 URA/MOO rows are "
        "allocator-ledger proxies rather than raw ETF buy-and-hold benchmarks.",
        "",
        "## Benchmark Comparison",
        "",
        benchmark_comparison.to_markdown(index=False),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _line_chart(
    series_or_frame: pd.Series | pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    if isinstance(series_or_frame, pd.DataFrame):
        for column in series_or_frame.columns:
            axis.plot(series_or_frame.index, series_or_frame[column], label=column)
        axis.legend(fontsize="small")
    else:
        axis.plot(series_or_frame.index, series_or_frame)
    axis.set_title(title)
    axis.set_xlabel("Date")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _format_number(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.4f}"


def _format_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:,.2f}%"


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ura-ledger", default=str(DEFAULT_URA_LEDGER))
    parser.add_argument("--moo-ledger", default=str(DEFAULT_MOO_LEDGER))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--initial-value", type=float, default=100_000.00)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_constellation_two_allocator(
        ura_ledger_path=Path(args.ura_ledger),
        moo_ledger_path=Path(args.moo_ledger),
        output_dir=Path(args.output_dir),
        initial_value=args.initial_value,
    )


if __name__ == "__main__":
    main()
