"""Generate a behavioral validation report from URA/SGOV backtest outputs.

This script reads existing files under ``outputs/`` and performs behavioral
inspection only. It does not call data loading, backtesting, strategy, or
portfolio modules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


class ValidationReportError(RuntimeError):
    """Raised when output artifacts fail behavioral validation."""


REQUIRED_FILES = (
    "metrics.json",
    "portfolio_ledger.csv",
    "execution_plan.csv",
    "signal_frame.csv",
    "exposure_frame.csv",
    "pacing_frame.csv",
)


def analyze_outputs(output_dir: Path = Path("outputs")) -> Path:
    """Read output artifacts, validate behavior, and write a markdown report."""
    artifacts = _load_artifacts(output_dir)
    _validate_artifacts(artifacts)
    report = _build_report(artifacts)
    report_path = output_dir / "validation_report.md"
    report_path.write_text(report, encoding="utf-8")
    _write_charts(output_dir=output_dir, artifacts=artifacts)
    return report_path


def _load_artifacts(output_dir: Path) -> dict[str, Any]:
    missing = [name for name in REQUIRED_FILES if not (output_dir / name).exists()]
    if missing:
        raise ValidationReportError(f"Missing required output files: {missing}")

    with (output_dir / "metrics.json").open(encoding="utf-8") as handle:
        metrics = json.load(handle)

    return {
        "metrics": metrics,
        "portfolio_ledger": _read_csv_with_datetime_index(
            output_dir / "portfolio_ledger.csv",
            index_column="date",
        ),
        "execution_plan": _read_csv_with_datetime_index(
            output_dir / "execution_plan.csv",
            index_column="decision_timestamp",
        ),
        "signal_frame": _read_csv_with_datetime_index(
            output_dir / "signal_frame.csv",
            index_column="date",
        ),
        "exposure_frame": _read_csv_with_datetime_index(
            output_dir / "exposure_frame.csv",
            index_column="date",
        ),
        "pacing_frame": _read_csv_with_datetime_index(
            output_dir / "pacing_frame.csv",
            index_column="date",
        ),
    }


def _read_csv_with_datetime_index(path: Path, *, index_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if index_column not in frame.columns:
        raise ValidationReportError(f"{path.name} missing {index_column} column")
    frame[index_column] = pd.to_datetime(frame[index_column])
    return frame.set_index(index_column)


def _validate_artifacts(artifacts: dict[str, Any]) -> None:
    for name in [
        "portfolio_ledger",
        "execution_plan",
        "signal_frame",
        "exposure_frame",
        "pacing_frame",
    ]:
        _validate_index(artifacts[name], label=name)

    portfolio = artifacts["portfolio_ledger"]
    execution = artifacts["execution_plan"]
    exposure = artifacts["exposure_frame"]
    pacing = artifacts["pacing_frame"]

    _require_columns(
        portfolio,
        [
            "portfolio_value",
            "risk_on_weight",
            "risk_off_weight",
            "daily_return",
            "turnover",
        ],
        label="portfolio_ledger",
    )
    _require_columns(
        execution,
        ["execution_timestamp", "execution_target_exposure"],
        label="execution_plan",
    )
    _require_columns(exposure, ["final_target_exposure"], label="exposure_frame")
    _require_columns(pacing, ["execution_target_exposure"], label="pacing_frame")

    _validate_exposure_bounds(exposure["final_target_exposure"], label="exposure")
    _validate_exposure_bounds(
        pacing["execution_target_exposure"],
        label="pacing exposure",
    )
    _validate_exposure_bounds(portfolio["risk_on_weight"], label="risk_on_weight")
    _validate_exposure_bounds(portfolio["risk_off_weight"], label="risk_off_weight")

    execution_timestamps = pd.to_datetime(execution["execution_timestamp"])
    if (execution_timestamps == execution.index).any():
        raise ValidationReportError("Same-bar execution detected")
    if (execution_timestamps <= execution.index).any():
        raise ValidationReportError(
            "Execution timestamps must be after decision timestamps"
        )

    weight_sum = portfolio["risk_on_weight"] + portfolio["risk_off_weight"]
    if ((weight_sum - 1.0).abs() > 1e-9).any():
        raise ValidationReportError("Risk-on and risk-off weights must sum to 1.00")

    if portfolio["portfolio_value"].isna().any():
        raise ValidationReportError("Portfolio values contain NaN")


def _validate_index(frame: pd.DataFrame, *, label: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValidationReportError(f"{label} must use a DatetimeIndex")
    if frame.index.has_duplicates:
        raise ValidationReportError(f"{label} contains duplicate timestamps")
    if not frame.index.is_monotonic_increasing:
        raise ValidationReportError(f"{label} timestamps must be sorted")


def _require_columns(frame: pd.DataFrame, columns: list[str], *, label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValidationReportError(f"{label} missing columns: {missing}")


def _validate_exposure_bounds(series: pd.Series, *, label: str) -> None:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or ((numeric < 0.0) | (numeric > 1.0)).any():
        raise ValidationReportError(f"{label} outside 0.00 to 1.00")


def _build_report(artifacts: dict[str, Any]) -> str:
    metrics = artifacts["metrics"]
    portfolio = artifacts["portfolio_ledger"]
    signal = artifacts["signal_frame"]
    exposure = artifacts["exposure_frame"]
    drawdown = (
        portfolio["portfolio_value"] / portfolio["portfolio_value"].cummax() - 1.0
    )
    largest_drawdown = _largest_drawdown_period(drawdown)
    regime_pct = signal["regime_state"].value_counts(normalize=True)
    exposure_buckets = _exposure_bucket_percentages(exposure["final_target_exposure"])
    worst_days = portfolio.nsmallest(10, "daily_return")
    highest_turnover = portfolio.nlargest(10, "turnover")

    lines = [
        "# URA/SGOV Behavioral Validation Report",
        "",
        "This report inspects existing backtest outputs. It is not optimization.",
        "",
        "## Summary",
        "",
        "- Date range: "
        f"{portfolio.index.min().date()} to {portfolio.index.max().date()}",
        f"- Starting value: {_format_number(portfolio['portfolio_value'].iloc[0])}",
        f"- Ending value: {_format_number(portfolio['portfolio_value'].iloc[-1])}",
        f"- Total return: {_format_pct(metrics.get('total_return'))}",
        f"- Max drawdown: {_format_pct(metrics.get('max_drawdown'))}",
        f"- Sharpe: {_format_number(metrics.get('sharpe_ratio'))}",
        f"- Sortino: {_format_number(metrics.get('sortino_ratio'))}",
        f"- Total turnover: {_format_number(metrics.get('total_turnover'))}",
        f"- Average exposure: {_format_pct(exposure['final_target_exposure'].mean())}",
        f"- Max exposure: {_format_pct(exposure['final_target_exposure'].max())}",
        f"- Min exposure: {_format_pct(exposure['final_target_exposure'].min())}",
        "- Number of exposure changes: "
        f"{_count_changes(exposure['final_target_exposure'])}",
        f"- Number of regime changes: {_count_changes(signal['regime_state'])}",
        f"- Largest drawdown period: {largest_drawdown}",
        "- Average daily turnover: "
        f"{_format_number(metrics.get('average_daily_turnover'))}",
        "",
        "## Regime Distribution",
        "",
        f"- Bullish days: {_format_pct(regime_pct.get('bullish', 0.0))}",
        f"- Neutral days: {_format_pct(regime_pct.get('neutral', 0.0))}",
        f"- Bearish days: {_format_pct(regime_pct.get('bearish', 0.0))}",
        "",
        "## Exposure Buckets",
        "",
    ]
    lines.extend(
        f"- {bucket}: {_format_pct(value)}"
        for bucket, value in exposure_buckets.items()
    )
    lines.extend(
        [
            "",
            "## Worst 10 Daily Returns",
            "",
            _markdown_table(
                worst_days,
                columns=["portfolio_value", "daily_return", "turnover"],
            ),
            "",
            "## Highest Turnover Days",
            "",
            _markdown_table(
                highest_turnover,
                columns=["portfolio_value", "daily_return", "turnover"],
            ),
            "",
            "## Validation Checks",
            "",
            "- Exposure values are within 0.00 to 1.00.",
            "- Execution timestamps are after decision timestamps.",
            "- No same-bar execution was detected.",
            "- Risk-on and risk-off weights sum to 1.00.",
            "- Portfolio values are populated.",
            "- Output timestamps are duplicate-free.",
        ]
    )
    return "\n".join(lines) + "\n"


def _largest_drawdown_period(drawdown: pd.Series) -> str:
    trough = drawdown.idxmin()
    if drawdown.loc[trough] == 0.0:
        return "No drawdown"
    peak = drawdown.loc[:trough][drawdown.loc[:trough] == 0.0].index.max()
    recovery_candidates = drawdown.loc[trough:][drawdown.loc[trough:] == 0.0]
    recovery = (
        recovery_candidates.index.min()
        if not recovery_candidates.empty
        else "unrecovered"
    )
    recovery_text = recovery if isinstance(recovery, str) else recovery.date()
    return f"{peak.date()} to {trough.date()} to {recovery_text}"


def _exposure_bucket_percentages(exposure: pd.Series) -> dict[str, float]:
    rounded = (exposure.astype(float) * 4).round() / 4
    return {
        "0%": float((rounded == 0.00).mean()),
        "25%": float((rounded == 0.25).mean()),
        "50%": float((rounded == 0.50).mean()),
        "75%": float((rounded == 0.75).mean()),
        "100%": float((rounded == 1.00).mean()),
    }


def _count_changes(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int((series != series.shift()).sum() - 1)


def _markdown_table(frame: pd.DataFrame, *, columns: list[str]) -> str:
    rows = ["| date | " + " | ".join(columns) + " |"]
    rows.append("| --- | " + " | ".join(["---"] * len(columns)) + " |")
    for timestamp, row in frame.iterrows():
        values = " | ".join(_format_number(row[column]) for column in columns)
        rows.append(f"| {timestamp.date()} | {values} |")
    return "\n".join(rows)


def _format_number(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.4f}"


def _format_pct(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:,.2f}%"


def _write_charts(*, output_dir: Path, artifacts: dict[str, Any]) -> None:
    portfolio = artifacts["portfolio_ledger"]
    signal = artifacts["signal_frame"]
    exposure = artifacts["exposure_frame"]
    drawdown = (
        portfolio["portfolio_value"] / portfolio["portfolio_value"].cummax() - 1.0
    )

    _line_chart(
        exposure["final_target_exposure"],
        output_dir / "exposure_history.png",
        title="Exposure History",
        ylabel="Exposure",
    )
    _line_chart(
        drawdown,
        output_dir / "drawdown_curve.png",
        title="Drawdown Curve",
        ylabel="Drawdown",
    )
    _line_chart(
        portfolio["turnover"],
        output_dir / "turnover_history.png",
        title="Turnover History",
        ylabel="Turnover",
    )
    _regime_distribution_chart(signal, output_dir / "regime_distribution.png")


def _line_chart(
    series: pd.Series,
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(series.index, series.astype(float))
    axis.set_title(title)
    axis.set_xlabel("Date")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _regime_distribution_chart(signal: pd.DataFrame, output_path: Path) -> None:
    counts = signal["regime_state"].value_counts().reindex(
        ["bullish", "neutral", "bearish"],
        fill_value=0,
    )
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(counts.index, counts.values)
    axis.set_title("Regime Distribution")
    axis.set_ylabel("Days")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    analyze_outputs(Path(args.output_dir))


if __name__ == "__main__":
    main()
