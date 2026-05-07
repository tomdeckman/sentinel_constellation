"""Pacing rules for moving toward target exposure.

The pacing layer consumes exposure-target outputs and converts final target
exposure into execution target exposure. It does not fetch data, compute
indicators, generate signals, execute trades, or account for portfolios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import pandas as pd

from sentinel_constellation.exposure import ExposureTarget

PacingAction = Literal["increase", "decrease", "hold", "direct", "emergency_de_risk"]


class PacingEngineError(RuntimeError):
    """Base exception for pacing failures."""


class PacingValidationError(PacingEngineError, ValueError):
    """Raised when exposure-target inputs violate the pacing contract."""


@dataclass(frozen=True, slots=True)
class PacingTarget:
    """Point-in-time paced exposure target for downstream execution planning."""

    timestamp: pd.Timestamp
    prior_execution_exposure: float
    final_target_exposure: float
    execution_target_exposure: float
    max_step: float
    max_step_up: float
    max_step_down: float
    pacing_action: PacingAction
    reason: str


@dataclass(frozen=True, slots=True)
class PacingEngine:
    """Apply deterministic max-step pacing to exposure targets."""

    max_step: float = 0.10
    max_step_up: float | None = None
    max_step_down: float | None = None
    emergency_de_risk: bool = False
    initial_execution_exposure: float = 0.00
    required_exposure_columns: ClassVar[tuple[str, ...]] = (
        "final_target_exposure",
    )

    def generate_targets(
        self,
        exposure_targets: list[ExposureTarget] | pd.DataFrame,
    ) -> list[PacingTarget]:
        """Generate paced execution exposure targets from exposure outputs."""
        self._validate_step_parameters()
        self._validate_exposure_value(
            self.initial_execution_exposure,
            field_name="initial_execution_exposure",
        )
        exposure_frame = self._coerce_exposure_frame(exposure_targets)
        self.validate_exposure_targets(exposure_frame)

        paced_targets: list[PacingTarget] = []
        prior = self.initial_execution_exposure
        for timestamp, row in exposure_frame.iterrows():
            final_target = float(row["final_target_exposure"])
            execution_target, action = self._pace_one_step(
                prior_execution_exposure=prior,
                final_target_exposure=final_target,
            )
            self._validate_exposure_value(
                execution_target,
                field_name="execution_target_exposure",
            )
            paced_target = PacingTarget(
                timestamp=pd.Timestamp(timestamp),
                prior_execution_exposure=prior,
                final_target_exposure=final_target,
                execution_target_exposure=execution_target,
                max_step=self.max_step,
                max_step_up=self.effective_max_step_up,
                max_step_down=self.effective_max_step_down,
                pacing_action=action,
                reason=self._reason(
                    prior_execution_exposure=prior,
                    final_target_exposure=final_target,
                    execution_target_exposure=execution_target,
                    action=action,
                ),
            )
            paced_targets.append(paced_target)
            prior = execution_target

        return paced_targets

    def generate_target_frame(
        self,
        exposure_targets: list[ExposureTarget] | pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate paced targets indexed by original exposure timestamps."""
        exposure_frame = self._coerce_exposure_frame(exposure_targets)
        paced_targets = self.generate_targets(exposure_frame)
        return pd.DataFrame(
            {
                "prior_execution_exposure": [
                    target.prior_execution_exposure for target in paced_targets
                ],
                "final_target_exposure": [
                    target.final_target_exposure for target in paced_targets
                ],
                "execution_target_exposure": [
                    target.execution_target_exposure for target in paced_targets
                ],
                "max_step": [target.max_step for target in paced_targets],
                "max_step_up": [target.max_step_up for target in paced_targets],
                "max_step_down": [target.max_step_down for target in paced_targets],
                "pacing_action": [target.pacing_action for target in paced_targets],
                "reason": [target.reason for target in paced_targets],
            },
            index=pd.DatetimeIndex(
                [target.timestamp for target in paced_targets],
                name=exposure_frame.index.name,
            ),
        )

    def validate_exposure_targets(self, exposure_targets: pd.DataFrame) -> None:
        """Validate exposure-target outputs before pacing."""
        if not isinstance(exposure_targets.index, pd.DatetimeIndex):
            raise PacingValidationError("Pacing inputs must use a DatetimeIndex")

        if not exposure_targets.index.is_monotonic_increasing:
            raise PacingValidationError("Pacing inputs must be sorted ascending")

        if exposure_targets.index.has_duplicates:
            raise PacingValidationError(
                "Pacing inputs must not contain duplicate timestamps"
            )

        missing = [
            column
            for column in self.required_exposure_columns
            if column not in exposure_targets.columns
        ]
        if missing:
            raise PacingValidationError(
                f"Missing required exposure fields: {missing}"
            )

        numeric = pd.to_numeric(
            exposure_targets["final_target_exposure"],
            errors="coerce",
        )
        if numeric.isna().any():
            raise PacingValidationError("Exposure targets must not contain NaN values")

        invalid = numeric[(numeric < 0.0) | (numeric > 1.0)]
        if not invalid.empty:
            raise PacingValidationError(
                "Final target exposure values must be between 0.00 and 1.00"
            )

    @classmethod
    def _coerce_exposure_frame(
        cls,
        exposure_targets: list[ExposureTarget] | pd.DataFrame,
    ) -> pd.DataFrame:
        if isinstance(exposure_targets, pd.DataFrame):
            return exposure_targets.copy()

        rows: list[dict[str, float]] = []
        timestamps: list[pd.Timestamp] = []
        for target in exposure_targets:
            try:
                timestamp = pd.Timestamp(target.timestamp)
                final_target = float(target.final_target_exposure)
            except AttributeError as exc:
                raise PacingValidationError(
                    "Exposure target objects must expose timestamp and "
                    "final_target_exposure"
                ) from exc
            timestamps.append(timestamp)
            rows.append({"final_target_exposure": final_target})

        return pd.DataFrame(
            rows,
            index=pd.DatetimeIndex(timestamps, name="date"),
        )

    def _pace_one_step(
        self,
        *,
        prior_execution_exposure: float,
        final_target_exposure: float,
    ) -> tuple[float, PacingAction]:
        if (
            self.emergency_de_risk
            and final_target_exposure == 0.0
            and prior_execution_exposure > 0.0
        ):
            return 0.0, "emergency_de_risk"

        delta = final_target_exposure - prior_execution_exposure
        if delta == 0.0:
            return prior_execution_exposure, "hold"
        step = (
            self.effective_max_step_up
            if delta > 0.0
            else self.effective_max_step_down
        )
        if abs(delta) <= step:
            return final_target_exposure, "direct"
        if delta > 0.0:
            return min(prior_execution_exposure + step, 1.0), "increase"
        return max(prior_execution_exposure - step, 0.0), "decrease"

    @property
    def effective_max_step_up(self) -> float:
        """Return the configured upward pacing step."""
        return self.max_step if self.max_step_up is None else self.max_step_up

    @property
    def effective_max_step_down(self) -> float:
        """Return the configured downward pacing step."""
        return self.max_step if self.max_step_down is None else self.max_step_down

    def _validate_step_parameters(self) -> None:
        self._validate_step_value(self.max_step, field_name="max_step")
        if self.max_step_up is not None:
            self._validate_step_value(self.max_step_up, field_name="max_step_up")
        if self.max_step_down is not None:
            self._validate_step_value(self.max_step_down, field_name="max_step_down")

    @staticmethod
    def _validate_step_value(value: float, *, field_name: str) -> None:
        if pd.isna(value):
            raise PacingValidationError(f"{field_name} must not be NaN")
        if value <= 0.0 or value > 1.0:
            raise PacingValidationError(f"{field_name} must be greater than 0 and <= 1")

    @staticmethod
    def _validate_exposure_value(value: float, *, field_name: str) -> None:
        if pd.isna(value):
            raise PacingValidationError(f"{field_name} must not be NaN")
        if value < 0.0 or value > 1.0:
            raise PacingValidationError(
                f"{field_name} must be between 0.00 and 1.00"
            )

    def _reason(
        self,
        *,
        prior_execution_exposure: float,
        final_target_exposure: float,
        execution_target_exposure: float,
        action: PacingAction,
    ) -> str:
        if action == "emergency_de_risk":
            return "Emergency de-risk override moved exposure directly to 0.00"
        if action == "hold":
            return "Prior execution exposure already matches final target"
        if action == "direct":
            return (
                "Target is within applicable max step; moved directly from "
                f"{prior_execution_exposure:.2f} to {execution_target_exposure:.2f}"
            )
        step = (
            self.effective_max_step_up
            if action == "increase"
            else self.effective_max_step_down
        )
        return (
            f"{action.capitalize()} exposure by max step {step:.2f} "
            f"toward final target {final_target_exposure:.2f}"
        )
