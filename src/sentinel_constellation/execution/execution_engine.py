"""Next-bar-open execution planning.

The execution planning layer consumes paced exposure targets and normalized
OHLCV data. It creates deterministic next-bar-open plans only; it does not size
shares, model fills, account for cash, update portfolios, or run backtests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import pandas as pd

from sentinel_constellation.pacing import PacingTarget

ExecutionAction = Literal["increase_risk_on", "decrease_risk_on", "hold"]


class ExecutionEngineError(RuntimeError):
    """Base exception for execution planning failures."""


class ExecutionValidationError(ExecutionEngineError, ValueError):
    """Raised when execution planning inputs violate the contract."""


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Point-in-time next-bar-open execution plan."""

    decision_timestamp: pd.Timestamp
    execution_timestamp: pd.Timestamp
    risk_on_open: float
    risk_off_open: float
    execution_target_exposure: float
    risk_off_target_exposure: float
    action: ExecutionAction


@dataclass(frozen=True, slots=True)
class ExecutionEngine:
    """Plan next-bar-open execution from paced exposure targets."""

    required_ohlcv_columns: ClassVar[tuple[str, ...]] = (
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    )
    required_pacing_columns: ClassVar[tuple[str, ...]] = (
        "execution_target_exposure",
    )

    def generate_plan(
        self,
        *,
        risk_on_ohlcv: pd.DataFrame,
        risk_off_ohlcv: pd.DataFrame,
        pacing: pd.DataFrame | list[PacingTarget],
    ) -> list[ExecutionPlan]:
        """Generate next-bar-open execution plans from paced targets."""
        pacing_frame = self._coerce_pacing_frame(pacing)
        self.validate_inputs(
            risk_on_ohlcv=risk_on_ohlcv,
            risk_off_ohlcv=risk_off_ohlcv,
            pacing=pacing_frame,
        )

        plans: list[ExecutionPlan] = []
        previous_target: float | None = None
        for decision_timestamp, row in pacing_frame.iterrows():
            execution_timestamp = self._next_execution_timestamp(
                decision_timestamp=pd.Timestamp(decision_timestamp),
                risk_on_index=risk_on_ohlcv.index,
            )
            if execution_timestamp is None:
                continue

            if execution_timestamp not in risk_off_ohlcv.index:
                raise ExecutionValidationError(
                    "Risk-off OHLCV is missing required execution date "
                    f"{execution_timestamp}"
                )

            target = float(row["execution_target_exposure"])
            risk_off_target = 1.0 - target
            plans.append(
                ExecutionPlan(
                    decision_timestamp=pd.Timestamp(decision_timestamp),
                    execution_timestamp=execution_timestamp,
                    risk_on_open=float(risk_on_ohlcv.loc[execution_timestamp, "open"]),
                    risk_off_open=float(
                        risk_off_ohlcv.loc[execution_timestamp, "open"]
                    ),
                    execution_target_exposure=target,
                    risk_off_target_exposure=risk_off_target,
                    action=self._action(
                        previous_target=previous_target,
                        target=target,
                    ),
                )
            )
            previous_target = target

        return plans

    def generate_plan_frame(
        self,
        *,
        risk_on_ohlcv: pd.DataFrame,
        risk_off_ohlcv: pd.DataFrame,
        pacing: pd.DataFrame | list[PacingTarget],
    ) -> pd.DataFrame:
        """Generate execution plans indexed by decision timestamp."""
        plans = self.generate_plan(
            risk_on_ohlcv=risk_on_ohlcv,
            risk_off_ohlcv=risk_off_ohlcv,
            pacing=pacing,
        )
        return pd.DataFrame(
            {
                "execution_timestamp": [
                    plan.execution_timestamp for plan in plans
                ],
                "risk_on_open": [plan.risk_on_open for plan in plans],
                "risk_off_open": [plan.risk_off_open for plan in plans],
                "execution_target_exposure": [
                    plan.execution_target_exposure for plan in plans
                ],
                "risk_off_target_exposure": [
                    plan.risk_off_target_exposure for plan in plans
                ],
                "action": [plan.action for plan in plans],
            },
            index=pd.DatetimeIndex(
                [plan.decision_timestamp for plan in plans],
                name="decision_timestamp",
            ),
        )

    def validate_inputs(
        self,
        *,
        risk_on_ohlcv: pd.DataFrame,
        risk_off_ohlcv: pd.DataFrame,
        pacing: pd.DataFrame,
    ) -> None:
        """Validate OHLCV and pacing inputs before execution planning."""
        self._validate_ohlcv(risk_on_ohlcv, label="risk_on")
        self._validate_ohlcv(risk_off_ohlcv, label="risk_off")
        self._validate_pacing(pacing)

        missing_decisions = pacing.index.difference(risk_on_ohlcv.index)
        if not missing_decisions.empty:
            raise ExecutionValidationError(
                "Pacing decision timestamps must exist in risk-on OHLCV index"
            )

    @classmethod
    def _coerce_pacing_frame(
        cls,
        pacing: pd.DataFrame | list[PacingTarget],
    ) -> pd.DataFrame:
        if isinstance(pacing, pd.DataFrame):
            return pacing.copy()

        rows: list[dict[str, float]] = []
        timestamps: list[pd.Timestamp] = []
        for target in pacing:
            try:
                timestamp = pd.Timestamp(target.timestamp)
                exposure = float(target.execution_target_exposure)
            except AttributeError as exc:
                raise ExecutionValidationError(
                    "Pacing target objects must expose timestamp and "
                    "execution_target_exposure"
                ) from exc
            timestamps.append(timestamp)
            rows.append({"execution_target_exposure": exposure})

        return pd.DataFrame(
            rows,
            index=pd.DatetimeIndex(timestamps, name="date"),
        )

    def _validate_ohlcv(self, data: pd.DataFrame, *, label: str) -> None:
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ExecutionValidationError(f"{label} OHLCV must use a DatetimeIndex")

        if not data.index.is_monotonic_increasing:
            raise ExecutionValidationError(f"{label} OHLCV must be sorted ascending")

        if data.index.has_duplicates:
            raise ExecutionValidationError(
                f"{label} OHLCV must not contain duplicate timestamps"
            )

        missing = [
            column
            for column in self.required_ohlcv_columns
            if column not in data.columns
        ]
        if missing:
            raise ExecutionValidationError(
                f"{label} OHLCV missing required columns: {missing}"
            )

        open_prices = pd.to_numeric(data["open"], errors="coerce")
        if open_prices.isna().any():
            raise ExecutionValidationError(
                f"{label} OHLCV open prices must not contain NaN values"
            )

    def _validate_pacing(self, pacing: pd.DataFrame) -> None:
        if not isinstance(pacing.index, pd.DatetimeIndex):
            raise ExecutionValidationError("Pacing input must use a DatetimeIndex")

        if not pacing.index.is_monotonic_increasing:
            raise ExecutionValidationError("Pacing input must be sorted ascending")

        if pacing.index.has_duplicates:
            raise ExecutionValidationError(
                "Pacing input must not contain duplicate timestamps"
            )

        missing = [
            column
            for column in self.required_pacing_columns
            if column not in pacing.columns
        ]
        if missing:
            raise ExecutionValidationError(
                f"Pacing input missing required fields: {missing}"
            )

        exposures = pd.to_numeric(
            pacing["execution_target_exposure"],
            errors="coerce",
        )
        if exposures.isna().any():
            raise ExecutionValidationError(
                "Pacing exposure values must not contain NaN values"
            )

        invalid = exposures[(exposures < 0.0) | (exposures > 1.0)]
        if not invalid.empty:
            raise ExecutionValidationError(
                "Execution target exposure values must be between 0.00 and 1.00"
            )

    @staticmethod
    def _next_execution_timestamp(
        *,
        decision_timestamp: pd.Timestamp,
        risk_on_index: pd.DatetimeIndex,
    ) -> pd.Timestamp | None:
        location = risk_on_index.get_loc(decision_timestamp)
        if not isinstance(location, int):
            raise ExecutionValidationError(
                "Decision timestamp must resolve to exactly one OHLCV row"
            )
        next_location = location + 1
        if next_location >= len(risk_on_index):
            return None
        return pd.Timestamp(risk_on_index[next_location])

    @staticmethod
    def _action(
        *,
        previous_target: float | None,
        target: float,
    ) -> ExecutionAction:
        if previous_target is None or target == previous_target:
            return "hold"
        if target > previous_target:
            return "increase_risk_on"
        return "decrease_risk_on"
