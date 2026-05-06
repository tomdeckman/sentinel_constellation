"""Run walk-forward validation for fixed URA/SGOV signal variants.

Train windows are included only for chronological realism and future
extensibility. No parameters are tuned or selected from train windows.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from run_signal_variant_comparison import (
    VARIANT_NAMES,
    _count_changes,
    _run_variant,
)
from run_ura_sgov_backtest import (
    MIN_LOOKBACK_ROWS,
    RISK_OFF_TICKER,
    RISK_ON_TICKER,
    _filter_and_align_loaded_data,
    _validate_loaded_data,
    _validate_stage_frame,
    calculate_indicator_frame,
)

from sentinel_constellation.data import YahooFinanceDataLoader

logger = logging.getLogger(__name__)


class WalkForwardValidationError(RuntimeError):
    """Raised when walk-forward validation cannot complete."""


def generate_rolling_windows(
    dates: pd.DatetimeIndex,
    *,
    train_window_years: int = 2,
    test_window_years: int = 1,
) -> list[dict[str, pd.Timestamp]]:
    """Generate chronological train/test windows from available dates."""
    if dates.empty:
        return []
    sorted_dates = dates.sort_values()
    first_date = pd.Timestamp(sorted_dates[0])
    last_date = pd.Timestamp(sorted_dates[-1])
    windows: list[dict[str, pd.Timestamp]] = []
    train_start = first_date
    while True:
        test_start = train_start + pd.DateOffset(years=train_window_years)
        test_end = test_start + pd.DateOffset(years=test_window_years) - pd.Timedelta(
            days=1
        )
        if test_end > last_date:
            break
        train_end = test_start - pd.Timedelta(days=1)
        windows.append(
            {
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
            }
        )
        train_start = train_start + pd.DateOffset(years=test_window_years)
    return windows


def run_walkforward_validation(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    initial_cash: float = 100_000.00,
    max_step: float = 0.10,
    train_window_years: int = 2,
    test_window_years: int = 1,
    output_dir: Path = Path("outputs/walkforward"),
    data_loader: YahooFinanceDataLoader | None = None,
) -> dict[str, pd.DataFrame]:
    """Evaluate fixed signal variants across rolling historical windows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = data_loader or YahooFinanceDataLoader()

    logger.info("Stage start: load and align data")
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
        "Stage end: load and align data rows risk_on=%s risk_off=%s effective_start=%s",
        len(risk_on),
        len(risk_off),
        effective_start.date(),
    )

    windows = generate_rolling_windows(
        risk_on.index.intersection(risk_off.index),
        train_window_years=train_window_years,
        test_window_years=test_window_years,
    )
    if not windows:
        raise WalkForwardValidationError("No complete walk-forward windows available")

    summary_rows: list[dict[str, object]] = []
    equity_curves: dict[str, pd.Series] = {
        variant: pd.Series(dtype="float64") for variant in VARIANT_NAMES
    }
    for window_number, window in enumerate(windows, start=1):
        window_name = f"window_{window_number:02d}"
        logger.info("Walk-forward window start: %s", window_name)
        risk_on_train_test = risk_on.loc[window["train_start"] : window["test_end"]]
        risk_off_train_test = risk_off.loc[window["train_start"] : window["test_end"]]
        train_test_dates = risk_on_train_test.index.intersection(
            risk_off_train_test.index
        )
        train_test_risk_on = risk_on.loc[train_test_dates]
        indicator_frame = calculate_indicator_frame(train_test_risk_on)
        indicator_frame = indicator_frame.loc[
            window["test_start"] : window["test_end"]
        ]
        _validate_stage_frame(indicator_frame, stage=f"{window_name} indicators")
        if len(indicator_frame) < 2:
            raise WalkForwardValidationError(
                f"{window_name} does not have enough post-warmup indicator rows"
            )

        test_dates = risk_on.loc[window["test_start"] : window["test_end"]].index
        test_dates = test_dates.intersection(
            risk_off.loc[window["test_start"] : window["test_end"]].index
        )
        if len(test_dates) < MIN_LOOKBACK_ROWS:
            raise WalkForwardValidationError(
                f"{window_name} does not have enough test dates"
            )
        test_risk_on = risk_on.loc[test_dates]
        test_risk_off = risk_off.loc[test_dates]

        for variant_name in VARIANT_NAMES:
            variant_output_dir = output_dir / window_name / variant_name
            result = _run_variant(
                variant_name=variant_name,
                indicator_frame=indicator_frame,
                risk_on=test_risk_on,
                risk_off=test_risk_off,
                initial_cash=initial_cash,
                max_step=max_step,
                output_dir=variant_output_dir,
            )
            row = _window_summary_row(
                window_name=window_name,
                window=window,
                variant_name=variant_name,
                result=result,
            )
            summary_rows.append(row)
            curve = result["portfolio_ledger"]["portfolio_value"]
            if equity_curves[variant_name].empty:
                equity_curves[variant_name] = curve
            else:
                equity_curves[variant_name] = pd.concat(
                    [equity_curves[variant_name], curve]
                )
        logger.info("Walk-forward window end: %s", window_name)

    walkforward_summary = pd.DataFrame(summary_rows)
    rolling_metrics = walkforward_summary.copy()
    variant_stability = _variant_stability(walkforward_summary)

    walkforward_summary.to_csv(output_dir / "walkforward_summary.csv", index=False)
    rolling_metrics.to_csv(output_dir / "rolling_metrics.csv", index=False)
    variant_stability.to_csv(output_dir / "variant_stability.csv", index=False)
    _save_walkforward_equity_curves(
        equity_curves,
        output_dir / "walkforward_equity_curves.png",
    )
    return {
        "walkforward_summary": walkforward_summary,
        "rolling_metrics": rolling_metrics,
        "variant_stability": variant_stability,
    }


def _window_summary_row(
    *,
    window_name: str,
    window: dict[str, pd.Timestamp],
    variant_name: str,
    result: dict[str, pd.DataFrame | dict[str, float | None]],
) -> dict[str, object]:
    metrics = result["metrics"]
    exposure_frame = result["exposure_frame"]
    signal_frame = result["signal_frame"]
    return {
        "window": window_name,
        "variant_name": variant_name,
        "train_start": window["train_start"].date().isoformat(),
        "train_end": window["train_end"].date().isoformat(),
        "test_start": window["test_start"].date().isoformat(),
        "test_end": window["test_end"].date().isoformat(),
        "total_return": metrics.get("total_return"),
        "CAGR": metrics.get("cagr"),
        "max_drawdown": metrics.get("max_drawdown"),
        "Sharpe": metrics.get("sharpe_ratio"),
        "Sortino": metrics.get("sortino_ratio"),
        "turnover": metrics.get("total_turnover"),
        "average_exposure": float(exposure_frame["final_target_exposure"].mean()),
        "number_of_regime_changes": _count_changes(signal_frame["regime_state"]),
        "number_of_exposure_changes": _count_changes(
            exposure_frame["final_target_exposure"]
        ),
    }


def _variant_stability(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for variant_name, group in summary.groupby("variant_name", sort=False):
        sharpe = pd.to_numeric(group["Sharpe"], errors="coerce")
        drawdown = pd.to_numeric(group["max_drawdown"], errors="coerce")
        total_return = pd.to_numeric(group["total_return"], errors="coerce")
        rows.append(
            {
                "variant_name": variant_name,
                "average_sharpe": float(sharpe.mean()),
                "sharpe_standard_deviation": float(sharpe.std(ddof=0)),
                "drawdown_consistency": float(drawdown.std(ddof=0)),
                "positive_period_percentage": float((total_return > 0).mean()),
                "worst_window_performance": float(total_return.min()),
            }
        )
    return pd.DataFrame(rows)


def _save_walkforward_equity_curves(
    equity_curves: dict[str, pd.Series],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    for variant_name, curve in equity_curves.items():
        if not curve.empty:
            axis.plot(curve.index, curve, label=variant_name)
    axis.set_title("Walk-Forward Equity Curves")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio Value")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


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
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="outputs/walkforward",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    run_walkforward_validation(
        start_date=args.start_date,
        end_date=args.end_date,
        initial_cash=args.initial_cash,
        max_step=args.max_step,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
