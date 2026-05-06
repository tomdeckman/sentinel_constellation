"""Portfolio performance and risk metrics.

The metrics layer consumes portfolio ledger outputs only. It does not call data
loaders, indicators, signal, exposure, pacing, execution, portfolio accounting,
backtesting, or live trading modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import ClassVar

import pandas as pd


class MetricsEngineError(RuntimeError):
    """Base exception for metrics failures."""


class MetricsValidationError(MetricsEngineError, ValueError):
    """Raised when portfolio ledger inputs violate the metrics contract."""


@dataclass(frozen=True, slots=True)
class PortfolioMetrics:
    """Summary metrics calculated from a portfolio ledger."""

    total_return: float
    cagr: float
    max_drawdown: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    ulcer_index: float
    total_turnover: float
    average_daily_turnover: float
    time_underwater_pct: float
    best_day: float
    worst_day: float


@dataclass(frozen=True, slots=True)
class MetricsEngine:
    """Calculate transparent deterministic metrics from portfolio ledgers."""

    annualization_factor: int = 252
    risk_free_rate: float = 0.00
    required_columns: ClassVar[tuple[str, ...]] = (
        "portfolio_value",
        "daily_return",
        "turnover",
    )

    def calculate(self, ledger: pd.DataFrame) -> PortfolioMetrics:
        """Calculate portfolio metrics from a validated ledger dataframe."""
        normalized = self._normalize_ledger(ledger)
        self.validate_ledger(normalized)

        portfolio_value = normalized["portfolio_value"].astype("float64")
        daily_return = normalized["daily_return"].astype("float64")
        turnover = normalized["turnover"].astype("float64")
        drawdown = portfolio_value / portfolio_value.cummax() - 1.0
        annual_rf_daily = self.risk_free_rate / self.annualization_factor
        excess_returns = daily_return - annual_rf_daily
        downside_returns = excess_returns[excess_returns < 0.0]

        total_return = portfolio_value.iloc[-1] / portfolio_value.iloc[0] - 1.0
        years = self._elapsed_years(normalized.index)
        cagr = (portfolio_value.iloc[-1] / portfolio_value.iloc[0]) ** (1 / years) - 1
        volatility = daily_return.std(ddof=1) * sqrt(self.annualization_factor)
        downside_deviation = downside_returns.std(ddof=1) * sqrt(
            self.annualization_factor
        )

        return PortfolioMetrics(
            total_return=float(total_return),
            cagr=float(cagr),
            max_drawdown=float(drawdown.min()),
            volatility=float(volatility),
            sharpe_ratio=self._safe_ratio(
                numerator=float(excess_returns.mean() * self.annualization_factor),
                denominator=float(volatility),
            ),
            sortino_ratio=self._safe_ratio(
                numerator=float(excess_returns.mean() * self.annualization_factor),
                denominator=float(downside_deviation),
            ),
            ulcer_index=float(sqrt(drawdown.pow(2).mean())),
            total_turnover=float(turnover.sum()),
            average_daily_turnover=float(turnover.mean()),
            time_underwater_pct=float((drawdown < 0.0).mean()),
            best_day=float(daily_return.max()),
            worst_day=float(daily_return.min()),
        )

    def calculate_frame(self, ledger: pd.DataFrame) -> pd.DataFrame:
        """Calculate metrics and return them as a single-row dataframe."""
        metrics = self.calculate(ledger)
        return pd.DataFrame([metrics.__dict__])

    def validate_ledger(self, ledger: pd.DataFrame) -> None:
        """Validate a normalized portfolio ledger before metric calculation."""
        if not isinstance(ledger.index, pd.DatetimeIndex):
            raise MetricsValidationError("Ledger must use a DatetimeIndex")

        if not ledger.index.is_monotonic_increasing:
            raise MetricsValidationError("Ledger timestamps must be sorted ascending")

        if ledger.index.has_duplicates:
            raise MetricsValidationError("Ledger timestamps must be duplicate-free")

        if len(ledger) < 2:
            raise MetricsValidationError("Ledger must contain at least two rows")

        missing = [
            column for column in self.required_columns if column not in ledger.columns
        ]
        if missing:
            raise MetricsValidationError(f"Ledger missing required columns: {missing}")

        portfolio_value = pd.to_numeric(ledger["portfolio_value"], errors="coerce")
        if portfolio_value.isna().any() or (portfolio_value <= 0.0).any():
            raise MetricsValidationError("Portfolio values must be positive")

        daily_return = pd.to_numeric(ledger["daily_return"], errors="coerce")
        if daily_return.isna().any():
            raise MetricsValidationError("Daily returns must not contain NaN values")

        turnover = pd.to_numeric(ledger["turnover"], errors="coerce")
        if turnover.isna().any():
            raise MetricsValidationError("Turnover must not contain NaN values")

    def _normalize_ledger(self, ledger: pd.DataFrame) -> pd.DataFrame:
        normalized = ledger.copy()
        if isinstance(normalized.index, pd.DatetimeIndex):
            return normalized

        if "date" not in normalized.columns:
            raise MetricsValidationError(
                "Ledger must provide either a DatetimeIndex or a date column"
            )
        normalized.index = pd.DatetimeIndex(
            pd.to_datetime(normalized["date"]),
            name="date",
        )
        return normalized

    @staticmethod
    def _elapsed_years(index: pd.DatetimeIndex) -> float:
        elapsed_days = max((index[-1] - index[0]).days, 1)
        return elapsed_days / 365.25

    @staticmethod
    def _safe_ratio(*, numerator: float, denominator: float) -> float:
        if pd.isna(denominator) or denominator == 0.0:
            return float("nan")
        return numerator / denominator
