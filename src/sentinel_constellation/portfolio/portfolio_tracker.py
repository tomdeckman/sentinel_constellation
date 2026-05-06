"""Target-weight portfolio accounting.

The portfolio layer consumes execution-plan outputs and normalized close prices
to produce a daily equity ledger. It does not fetch data, generate signals,
target exposure, pace trades, plan execution, calculate metrics, or simulate
broker-level fills.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pandas as pd


class PortfolioTrackerError(RuntimeError):
    """Base exception for portfolio accounting failures."""


class PortfolioValidationError(PortfolioTrackerError, ValueError):
    """Raised when portfolio accounting inputs violate the contract."""


@dataclass(frozen=True, slots=True)
class PortfolioSnapshot:
    """Daily target-weight portfolio accounting record."""

    date: pd.Timestamp
    portfolio_value: float
    risk_on_weight: float
    risk_off_weight: float
    risk_on_value: float
    risk_off_value: float
    daily_return: float
    turnover: float


@dataclass(frozen=True, slots=True)
class PortfolioTracker:
    """Simulate daily portfolio equity using target-weight accounting."""

    initial_cash: float = 100_000.00
    initial_risk_on_weight: float = 0.00
    weight_tolerance: float = 1e-9
    required_price_columns: ClassVar[tuple[str, ...]] = ("close",)
    required_execution_columns: ClassVar[tuple[str, ...]] = (
        "execution_timestamp",
        "execution_target_exposure",
        "risk_off_target_exposure",
    )

    def build_ledger(
        self,
        *,
        risk_on_ohlcv: pd.DataFrame,
        risk_off_ohlcv: pd.DataFrame,
        execution_plan: pd.DataFrame,
    ) -> list[PortfolioSnapshot]:
        """Build a daily portfolio ledger from execution plans and close prices."""
        self.validate_inputs(
            risk_on_ohlcv=risk_on_ohlcv,
            risk_off_ohlcv=risk_off_ohlcv,
            execution_plan=execution_plan,
        )

        common_dates = risk_on_ohlcv.index.intersection(risk_off_ohlcv.index)
        execution_by_date = self._execution_by_date(execution_plan)
        risk_on_returns = risk_on_ohlcv.loc[common_dates, "close"].pct_change()
        risk_off_returns = risk_off_ohlcv.loc[common_dates, "close"].pct_change()

        portfolio_value = float(self.initial_cash)
        risk_on_weight = float(self.initial_risk_on_weight)
        risk_off_weight = 1.0 - risk_on_weight
        snapshots: list[PortfolioSnapshot] = []

        for position, date in enumerate(common_dates):
            turnover = 0.0
            if date in execution_by_date:
                target_risk_on, target_risk_off = execution_by_date[date]
                turnover = abs(target_risk_on - risk_on_weight)
                risk_on_weight = target_risk_on
                risk_off_weight = target_risk_off

            if position == 0:
                daily_return = 0.0
            else:
                daily_return = (
                    risk_on_weight * float(risk_on_returns.loc[date])
                    + risk_off_weight * float(risk_off_returns.loc[date])
                )
                portfolio_value *= 1.0 + daily_return

            risk_on_value = portfolio_value * risk_on_weight
            risk_off_value = portfolio_value * risk_off_weight
            snapshots.append(
                PortfolioSnapshot(
                    date=pd.Timestamp(date),
                    portfolio_value=portfolio_value,
                    risk_on_weight=risk_on_weight,
                    risk_off_weight=risk_off_weight,
                    risk_on_value=risk_on_value,
                    risk_off_value=risk_off_value,
                    daily_return=daily_return,
                    turnover=turnover,
                )
            )

        return snapshots

    def build_ledger_frame(
        self,
        *,
        risk_on_ohlcv: pd.DataFrame,
        risk_off_ohlcv: pd.DataFrame,
        execution_plan: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build a daily portfolio ledger indexed by date."""
        snapshots = self.build_ledger(
            risk_on_ohlcv=risk_on_ohlcv,
            risk_off_ohlcv=risk_off_ohlcv,
            execution_plan=execution_plan,
        )
        return pd.DataFrame(
            {
                "date": [snapshot.date for snapshot in snapshots],
                "portfolio_value": [
                    snapshot.portfolio_value for snapshot in snapshots
                ],
                "risk_on_weight": [snapshot.risk_on_weight for snapshot in snapshots],
                "risk_off_weight": [
                    snapshot.risk_off_weight for snapshot in snapshots
                ],
                "risk_on_value": [snapshot.risk_on_value for snapshot in snapshots],
                "risk_off_value": [snapshot.risk_off_value for snapshot in snapshots],
                "daily_return": [snapshot.daily_return for snapshot in snapshots],
                "turnover": [snapshot.turnover for snapshot in snapshots],
            },
            index=pd.DatetimeIndex(
                [snapshot.date for snapshot in snapshots],
                name="date",
            ),
        )

    def validate_inputs(
        self,
        *,
        risk_on_ohlcv: pd.DataFrame,
        risk_off_ohlcv: pd.DataFrame,
        execution_plan: pd.DataFrame,
    ) -> None:
        """Validate price and execution-plan inputs before accounting."""
        self._validate_initial_state()
        self._validate_price_data(risk_on_ohlcv, label="risk_on")
        self._validate_price_data(risk_off_ohlcv, label="risk_off")
        self._validate_execution_plan(execution_plan)

        common_dates = risk_on_ohlcv.index.intersection(risk_off_ohlcv.index)
        if common_dates.empty:
            raise PortfolioValidationError("Risk-on and risk-off prices do not overlap")

        execution_timestamps = pd.DatetimeIndex(
            pd.to_datetime(execution_plan["execution_timestamp"])
        )
        missing_risk_on = execution_timestamps.difference(risk_on_ohlcv.index)
        missing_risk_off = execution_timestamps.difference(risk_off_ohlcv.index)
        if not missing_risk_on.empty or not missing_risk_off.empty:
            raise PortfolioValidationError(
                "Execution timestamps must exist in both price dataframes"
            )

    def _validate_price_data(self, data: pd.DataFrame, *, label: str) -> None:
        if not isinstance(data.index, pd.DatetimeIndex):
            raise PortfolioValidationError(f"{label} prices must use a DatetimeIndex")

        if not data.index.is_monotonic_increasing:
            raise PortfolioValidationError(f"{label} prices must be sorted ascending")

        if data.index.has_duplicates:
            raise PortfolioValidationError(
                f"{label} prices must not contain duplicate timestamps"
            )

        missing = [
            column
            for column in self.required_price_columns
            if column not in data.columns
        ]
        if missing:
            raise PortfolioValidationError(
                f"{label} prices missing required columns: {missing}"
            )

        close_prices = pd.to_numeric(data["close"], errors="coerce")
        if close_prices.isna().any():
            raise PortfolioValidationError(
                f"{label} close prices must not contain NaN values"
            )

    def _validate_execution_plan(self, execution_plan: pd.DataFrame) -> None:
        if not isinstance(execution_plan.index, pd.DatetimeIndex):
            raise PortfolioValidationError(
                "Execution plan must use a DatetimeIndex index"
            )

        if not execution_plan.index.is_monotonic_increasing:
            raise PortfolioValidationError("Execution plan must be sorted ascending")

        if execution_plan.index.has_duplicates:
            raise PortfolioValidationError(
                "Execution plan must not contain duplicate timestamps"
            )

        missing = [
            column
            for column in self.required_execution_columns
            if column not in execution_plan.columns
        ]
        if missing:
            raise PortfolioValidationError(
                f"Execution plan missing required fields: {missing}"
            )

        if execution_plan["execution_timestamp"].isna().any():
            raise PortfolioValidationError(
                "Execution timestamps must not contain NaN values"
            )

        risk_on = pd.to_numeric(
            execution_plan["execution_target_exposure"],
            errors="coerce",
        )
        risk_off = pd.to_numeric(
            execution_plan["risk_off_target_exposure"],
            errors="coerce",
        )
        if risk_on.isna().any() or risk_off.isna().any():
            raise PortfolioValidationError("Execution plan weights must not be NaN")

        invalid_weights = (
            (risk_on < 0.0)
            | (risk_on > 1.0)
            | (risk_off < 0.0)
            | (risk_off > 1.0)
        )
        if invalid_weights.any():
            raise PortfolioValidationError("Execution weights must be within [0, 1]")

        weight_sum = risk_on + risk_off
        if ((weight_sum - 1.0).abs() > self.weight_tolerance).any():
            raise PortfolioValidationError(
                "Risk-on and risk-off weights must sum to 1.00"
            )

        execution_timestamps = pd.DatetimeIndex(
            pd.to_datetime(execution_plan["execution_timestamp"])
        )
        if not execution_timestamps.is_monotonic_increasing:
            raise PortfolioValidationError(
                "Execution timestamps must be sorted ascending"
            )
        if execution_timestamps.has_duplicates:
            raise PortfolioValidationError(
                "Execution timestamps must not contain duplicates"
            )

    def _validate_initial_state(self) -> None:
        if pd.isna(self.initial_cash) or self.initial_cash <= 0.0:
            raise PortfolioValidationError("initial_cash must be greater than 0")
        self._validate_weight(self.initial_risk_on_weight, field_name="initial weight")

    @staticmethod
    def _validate_weight(value: float, *, field_name: str) -> None:
        if pd.isna(value) or value < 0.0 or value > 1.0:
            raise PortfolioValidationError(f"{field_name} must be within [0, 1]")

    @staticmethod
    def _execution_by_date(
        execution_plan: pd.DataFrame,
    ) -> dict[pd.Timestamp, tuple[float, float]]:
        execution_by_date: dict[pd.Timestamp, tuple[float, float]] = {}
        for _, row in execution_plan.iterrows():
            execution_by_date[pd.Timestamp(row["execution_timestamp"])] = (
                float(row["execution_target_exposure"]),
                float(row["risk_off_target_exposure"]),
            )
        return execution_by_date
