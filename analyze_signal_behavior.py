"""Generate signal behavior diagnostics from existing URA/SGOV outputs.

This script reads backtest artifacts only. It does not call data loading,
strategy, execution, portfolio, metrics, or backtesting modules.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


class SignalDiagnosticsError(RuntimeError):
    """Raised when signal diagnostics cannot be generated safely."""


REQUIRED_FILES = (
    "signal_frame.csv",
    "exposure_frame.csv",
    "pacing_frame.csv",
    "execution_plan.csv",
    "portfolio_ledger.csv",
)
VALID_REGIMES = {"bullish", "neutral", "bearish"}


def analyze_signal_behavior(output_dir: Path = Path("outputs")) -> Path:
    """Read outputs, validate behavior, and write signal diagnostics."""
    artifacts = _load_artifacts(output_dir)
    _validate_artifacts(artifacts)
    report = _build_report(artifacts)
    report_path = output_dir / "signal_diagnostics.md"
    report_path.write_text(report, encoding="utf-8")
    _write_charts(output_dir=output_dir, artifacts=artifacts)
    return report_path


def _load_artifacts(output_dir: Path) -> dict[str, pd.DataFrame]:
    missing = [name for name in REQUIRED_FILES if not (output_dir / name).exists()]
    if missing:
        raise SignalDiagnosticsError(f"Missing required output files: {missing}")

    return {
        "signal": _read_csv_with_datetime_index(
            output_dir / "signal_frame.csv",
            index_column="date",
        ),
        "exposure": _read_csv_with_datetime_index(
            output_dir / "exposure_frame.csv",
            index_column="date",
        ),
        "pacing": _read_csv_with_datetime_index(
            output_dir / "pacing_frame.csv",
            index_column="date",
        ),
        "execution": _read_csv_with_datetime_index(
            output_dir / "execution_plan.csv",
            index_column="decision_timestamp",
        ),
        "portfolio": _read_csv_with_datetime_index(
            output_dir / "portfolio_ledger.csv",
            index_column="date",
        ),
    }


def _read_csv_with_datetime_index(path: Path, *, index_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if index_column not in frame.columns:
        raise SignalDiagnosticsError(f"{path.name} missing {index_column} column")
    frame[index_column] = pd.to_datetime(frame[index_column])
    return frame.set_index(index_column)


def _validate_artifacts(artifacts: dict[str, pd.DataFrame]) -> None:
    for label, frame in artifacts.items():
        _validate_index(frame, label=label)

    signal = artifacts["signal"]
    exposure = artifacts["exposure"]
    pacing = artifacts["pacing"]
    execution = artifacts["execution"]
    portfolio = artifacts["portfolio"]

    _require_columns(signal, ["regime_state"], label="signal_frame")
    _require_columns(exposure, ["final_target_exposure"], label="exposure_frame")
    _require_columns(pacing, ["execution_target_exposure"], label="pacing_frame")
    _require_columns(
        execution,
        ["execution_timestamp", "execution_target_exposure"],
        label="execution_plan",
    )
    _require_columns(
        portfolio,
        ["portfolio_value", "daily_return", "risk_on_weight", "risk_off_weight"],
        label="portfolio_ledger",
    )

    invalid_regimes = sorted(set(signal["regime_state"].dropna()) - VALID_REGIMES)
    if invalid_regimes:
        raise SignalDiagnosticsError(f"Invalid regime labels: {invalid_regimes}")
    if signal["regime_state"].isna().any():
        raise SignalDiagnosticsError("Regime labels contain missing values")

    _validate_exposure_values(exposure["final_target_exposure"], label="exposure")
    _validate_exposure_values(
        pacing["execution_target_exposure"],
        label="paced exposure",
    )

    if portfolio["portfolio_value"].isna().any():
        raise SignalDiagnosticsError("Portfolio values contain missing values")
    if portfolio["daily_return"].isna().any():
        raise SignalDiagnosticsError("Portfolio returns contain missing values")

    execution_timestamps = pd.to_datetime(execution["execution_timestamp"])
    if (execution_timestamps <= execution.index).any():
        raise SignalDiagnosticsError("Future leakage: execution is not after decision")

    _validate_no_missing_timestamps(signal, exposure, label="signal/exposure")
    _validate_no_missing_timestamps(exposure, pacing, label="exposure/pacing")


def _validate_index(frame: pd.DataFrame, *, label: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SignalDiagnosticsError(f"{label} must use a DatetimeIndex")
    if frame.index.has_duplicates:
        raise SignalDiagnosticsError(f"{label} contains duplicate timestamps")
    if not frame.index.is_monotonic_increasing:
        raise SignalDiagnosticsError(f"{label} timestamps must be sorted")


def _require_columns(frame: pd.DataFrame, columns: list[str], *, label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SignalDiagnosticsError(f"{label} missing columns: {missing}")


def _validate_exposure_values(series: pd.Series, *, label: str) -> None:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or ((numeric < 0.0) | (numeric > 1.0)).any():
        raise SignalDiagnosticsError(f"{label} values must be within 0.00 and 1.00")


def _validate_no_missing_timestamps(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    label: str,
) -> None:
    missing_left = left.index.difference(right.index)
    missing_right = right.index.difference(left.index)
    if not missing_left.empty or not missing_right.empty:
        raise SignalDiagnosticsError(f"Missing timestamps between {label} outputs")


def _build_report(artifacts: dict[str, pd.DataFrame]) -> str:
    signal = artifacts["signal"]
    exposure = artifacts["exposure"]
    portfolio = artifacts["portfolio"]
    forward = _forward_returns_by_regime(signal, portfolio, horizons=(5, 20, 60))
    win_rate = _win_rate_by_regime(signal, portfolio, horizon=20)
    contribution = _exposure_adjusted_return_contribution(exposure, portfolio)
    regime_duration = _average_holding_duration(signal["regime_state"])
    regime_transitions = _transition_matrix(signal["regime_state"])
    exposure_transitions = _transition_matrix(
        _exposure_bucket_labels(exposure["final_target_exposure"])
    )
    bearish_to_bullish = _bearish_to_bullish_durations(signal["regime_state"])
    risk_off_reentry = _risk_off_before_reentry_durations(
        exposure["final_target_exposure"]
    )

    lines = [
        "# Signal Diagnostics Report",
        "",
        "This report diagnoses behavior from existing output files. "
        "It is not optimization.",
        "",
        "## Forward Returns By Regime",
        "",
        _markdown_table(forward),
        "",
        "## Win Rate By Regime",
        "",
        _markdown_table(win_rate.to_frame("win_rate")),
        "",
        "## Exposure-Adjusted Return Contribution",
        "",
        _markdown_table(contribution.to_frame("return_contribution")),
        "",
        "## Average Holding Duration By Regime",
        "",
        _markdown_table(regime_duration.to_frame("average_days")),
        "",
        "## Regime Transition Matrix",
        "",
        _markdown_table(regime_transitions),
        "",
        "## Exposure Transition Matrix",
        "",
        _markdown_table(exposure_transitions),
        "",
        "## Transition Timing",
        "",
        "- Average days from bearish to bullish transition: "
        f"{_format_number(_mean_or_none(bearish_to_bullish))}",
        "- Average fully risk-off days before re-entry: "
        f"{_format_number(_mean_or_none(risk_off_reentry))}",
        "",
        "## Validation Checks",
        "",
        "- Execution timestamps occur after decision timestamps.",
        "- Signal, exposure, and pacing timestamps are aligned.",
        "- Regime labels are valid.",
        "- Exposure values are within 0.00 and 1.00.",
    ]
    return "\n".join(lines) + "\n"


def _forward_returns_by_regime(
    signal: pd.DataFrame,
    portfolio: pd.DataFrame,
    *,
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    aligned = signal[["regime_state"]].join(
        portfolio[["portfolio_value"]],
        how="inner",
    )
    result: dict[str, pd.Series] = {}
    for horizon in horizons:
        forward_return = (
            aligned["portfolio_value"].shift(-horizon) / aligned["portfolio_value"]
            - 1.0
        )
        result[f"forward_{horizon}d"] = forward_return.groupby(
            aligned["regime_state"]
        ).mean()
    return pd.DataFrame(result).reindex(["bullish", "neutral", "bearish"])


def _win_rate_by_regime(
    signal: pd.DataFrame,
    portfolio: pd.DataFrame,
    *,
    horizon: int,
) -> pd.Series:
    aligned = signal[["regime_state"]].join(
        portfolio[["portfolio_value"]],
        how="inner",
    )
    forward_return = (
        aligned["portfolio_value"].shift(-horizon) / aligned["portfolio_value"] - 1.0
    )
    return (forward_return > 0.0).groupby(aligned["regime_state"]).mean().reindex(
        ["bullish", "neutral", "bearish"]
    )


def _exposure_adjusted_return_contribution(
    exposure: pd.DataFrame,
    portfolio: pd.DataFrame,
) -> pd.Series:
    aligned = exposure[["final_target_exposure"]].join(
        portfolio[["daily_return"]],
        how="inner",
    )
    contribution = aligned["final_target_exposure"] * aligned["daily_return"]
    buckets = _exposure_bucket_labels(aligned["final_target_exposure"])
    return contribution.groupby(buckets).sum()


def _average_holding_duration(series: pd.Series) -> pd.Series:
    runs = _run_lengths(series)
    if not runs:
        return pd.Series(dtype="float64")
    frame = pd.DataFrame(runs, columns=["state", "days"])
    return frame.groupby("state")["days"].mean()


def _run_lengths(series: pd.Series) -> list[tuple[Any, int]]:
    if series.empty:
        return []
    runs: list[tuple[Any, int]] = []
    current = series.iloc[0]
    length = 1
    for value in series.iloc[1:]:
        if value == current:
            length += 1
        else:
            runs.append((current, length))
            current = value
            length = 1
    runs.append((current, length))
    return runs


def _transition_matrix(series: pd.Series) -> pd.DataFrame:
    states = list(dict.fromkeys(series.dropna().tolist()))
    if not states:
        return pd.DataFrame()
    matrix = pd.DataFrame(0, index=states, columns=states, dtype="int64")
    previous = series.shift()
    changed = series[series != previous].dropna()
    previous_changed = previous.loc[changed.index].dropna()
    for timestamp, current in changed.loc[previous_changed.index].items():
        prior = previous_changed.loc[timestamp]
        matrix.loc[prior, current] += 1
    return matrix


def _bearish_to_bullish_durations(regime: pd.Series) -> list[int]:
    durations: list[int] = []
    last_bearish_date: pd.Timestamp | None = None
    prior = regime.iloc[0] if not regime.empty else None
    for timestamp, value in regime.items():
        if value == "bearish":
            last_bearish_date = timestamp
        if value == "bullish" and prior != "bullish" and last_bearish_date is not None:
            durations.append((timestamp - last_bearish_date).days)
            last_bearish_date = None
        prior = value
    return durations


def _risk_off_before_reentry_durations(exposure: pd.Series) -> list[int]:
    durations: list[int] = []
    risk_off_start: pd.Timestamp | None = None
    for timestamp, value in exposure.astype(float).items():
        if value == 0.0 and risk_off_start is None:
            risk_off_start = timestamp
        elif value > 0.0 and risk_off_start is not None:
            durations.append((timestamp - risk_off_start).days)
            risk_off_start = None
    return durations


def _exposure_bucket_labels(exposure: pd.Series) -> pd.Series:
    rounded = (exposure.astype(float) * 4).round() / 4
    return rounded.map(
        {
            0.00: "0%",
            0.25: "25%",
            0.50: "50%",
            0.75: "75%",
            1.00: "100%",
        }
    ).fillna("other")


def _mean_or_none(values: list[int]) -> float | None:
    if not values:
        return None
    return float(pd.Series(values).mean())


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No observations._"
    table = frame.copy()
    table.index = table.index.astype(str)
    table = table.reset_index(names="state")
    headers = table.columns.to_list()
    rows = ["| " + " | ".join(headers) + " |"]
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in table.iterrows():
        values = [
            str(value) if isinstance(value, str) else _format_number(value)
            for value in row
        ]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def _format_number(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.4f}"


def _write_charts(*, output_dir: Path, artifacts: dict[str, pd.DataFrame]) -> None:
    signal = artifacts["signal"]
    exposure = artifacts["exposure"]
    portfolio = artifacts["portfolio"]
    drawdown = (
        portfolio["portfolio_value"] / portfolio["portfolio_value"].cummax() - 1.0
    )
    rolling_sharpe = _rolling_sharpe(portfolio["daily_return"].astype(float))

    _regime_timeline_chart(signal, output_dir / "regime_timeline.png")
    _line_chart(
        exposure["final_target_exposure"],
        output_dir / "exposure_timeline.png",
        title="Exposure Timeline",
        ylabel="Exposure",
    )
    _line_chart(
        rolling_sharpe,
        output_dir / "rolling_sharpe.png",
        title="Rolling 63-Day Sharpe",
        ylabel="Sharpe",
    )
    _line_chart(
        drawdown,
        output_dir / "rolling_drawdown.png",
        title="Rolling Drawdown",
        ylabel="Drawdown",
    )


def _rolling_sharpe(returns: pd.Series, window: int = 63) -> pd.Series:
    mean = returns.rolling(window, min_periods=2).mean() * 252
    volatility = returns.rolling(window, min_periods=2).std() * (252**0.5)
    return mean / volatility


def _regime_timeline_chart(signal: pd.DataFrame, output_path: Path) -> None:
    mapping = {"bearish": -1, "neutral": 0, "bullish": 1}
    numeric = signal["regime_state"].map(mapping)
    figure, axis = plt.subplots(figsize=(10, 3))
    axis.step(numeric.index, numeric.values, where="post")
    axis.set_title("Regime Timeline")
    axis.set_xlabel("Date")
    axis.set_yticks([-1, 0, 1])
    axis.set_yticklabels(["bearish", "neutral", "bullish"])
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _line_chart(
    series: pd.Series,
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 3))
    axis.plot(series.index, series.astype(float))
    axis.set_title(title)
    axis.set_xlabel("Date")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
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
    analyze_signal_behavior(Path(args.output_dir))


if __name__ == "__main__":
    main()
