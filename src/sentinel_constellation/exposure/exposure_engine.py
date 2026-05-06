"""Exposure targeting from regime signal outputs.

The exposure layer converts signal-layer regime states into target exposure
levels. It does not fetch data, compute indicators, pace trades, execute orders,
or manage portfolios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pandas as pd

from sentinel_constellation.signals import RegimeSignal


class ExposureEngineError(RuntimeError):
    """Base exception for exposure targeting failures."""


class ExposureValidationError(ExposureEngineError, ValueError):
    """Raised when signal-layer outputs violate the exposure contract."""


@dataclass(frozen=True, slots=True)
class ExposureTarget:
    """Point-in-time target exposure derived from a regime signal."""

    timestamp: pd.Timestamp
    regime_state: str
    raw_target_exposure: float
    drawdown_cap: float
    final_target_exposure: float
    reason: str


@dataclass(frozen=True, slots=True)
class ExposureEngine:
    """Map signal regimes to simple drawdown-aware target exposures."""

    regime_targets: ClassVar[dict[str, float]] = {
        "bearish": 0.00,
        "neutral": 0.50,
        "bullish": 1.00,
    }
    drawdown_caps: ClassVar[dict[str, float]] = {
        "normal": 1.00,
        "elevated": 0.50,
        "severe": 0.25,
    }
    required_signal_columns: ClassVar[tuple[str, ...]] = (
        "regime_state",
        "drawdown_state",
    )

    def generate_targets(
        self,
        signals: list[RegimeSignal] | pd.DataFrame,
    ) -> list[ExposureTarget]:
        """Generate drawdown-aware target exposures from signal-layer outputs."""
        signal_frame = self._coerce_signal_frame(signals)
        self.validate_signals(signal_frame)

        targets: list[ExposureTarget] = []
        for timestamp, row in signal_frame.iterrows():
            regime_state = str(row["regime_state"])
            drawdown_state = str(row["drawdown_state"])
            raw_target = self.regime_targets[regime_state]
            drawdown_cap = self.drawdown_caps[drawdown_state]
            final_target = min(raw_target, drawdown_cap)
            self._validate_exposure_value(final_target)
            reason = self._reason(
                regime_state=regime_state,
                drawdown_state=drawdown_state,
                raw_target=raw_target,
                drawdown_cap=drawdown_cap,
                final_target=final_target,
            )
            targets.append(
                ExposureTarget(
                    timestamp=pd.Timestamp(timestamp),
                    regime_state=regime_state,
                    raw_target_exposure=raw_target,
                    drawdown_cap=drawdown_cap,
                    final_target_exposure=final_target,
                    reason=reason,
                )
            )

        return targets

    def generate_target_frame(
        self,
        signals: list[RegimeSignal] | pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate target exposures indexed by original signal timestamps."""
        signal_frame = self._coerce_signal_frame(signals)
        targets = self.generate_targets(signal_frame)
        return pd.DataFrame(
            {
                "regime_state": [target.regime_state for target in targets],
                "raw_target_exposure": [
                    target.raw_target_exposure for target in targets
                ],
                "drawdown_cap": [target.drawdown_cap for target in targets],
                "final_target_exposure": [
                    target.final_target_exposure for target in targets
                ],
                "reason": [target.reason for target in targets],
            },
            index=pd.DatetimeIndex(
                [target.timestamp for target in targets],
                name=signal_frame.index.name,
            ),
        )

    def validate_signals(self, signals: pd.DataFrame) -> None:
        """Validate signal-layer outputs before exposure targeting."""
        if not isinstance(signals.index, pd.DatetimeIndex):
            raise ExposureValidationError("Exposure inputs must use a DatetimeIndex")

        if not signals.index.is_monotonic_increasing:
            raise ExposureValidationError("Exposure inputs must be sorted ascending")

        if signals.index.has_duplicates:
            raise ExposureValidationError(
                "Exposure inputs must not contain duplicate timestamps"
            )

        missing = [
            column
            for column in self.required_signal_columns
            if column not in signals.columns
        ]
        if missing:
            raise ExposureValidationError(f"Missing required signal fields: {missing}")

        invalid_regimes = sorted(
            set(signals["regime_state"].dropna()) - set(self.regime_targets)
        )
        if invalid_regimes:
            raise ExposureValidationError(f"Invalid regime state: {invalid_regimes}")

        invalid_drawdowns = sorted(
            set(signals["drawdown_state"].dropna()) - set(self.drawdown_caps)
        )
        if invalid_drawdowns:
            raise ExposureValidationError(
                f"Invalid drawdown state: {invalid_drawdowns}"
            )

        if signals.loc[:, list(self.required_signal_columns)].isna().any().any():
            raise ExposureValidationError("Exposure inputs must not contain NaN values")

    @classmethod
    def _coerce_signal_frame(
        cls,
        signals: list[RegimeSignal] | pd.DataFrame,
    ) -> pd.DataFrame:
        if isinstance(signals, pd.DataFrame):
            return signals.copy()

        rows: list[dict[str, str]] = []
        timestamps: list[pd.Timestamp] = []
        for signal in signals:
            try:
                timestamp = pd.Timestamp(signal.timestamp)
                regime_state = signal.regime_state
                drawdown_state = signal.drawdown_state
            except AttributeError as exc:
                raise ExposureValidationError(
                    "Signal objects must expose timestamp, regime_state, "
                    "and drawdown_state"
                ) from exc
            timestamps.append(timestamp)
            rows.append(
                {
                    "regime_state": regime_state,
                    "drawdown_state": drawdown_state,
                }
            )

        return pd.DataFrame(
            rows,
            index=pd.DatetimeIndex(timestamps, name="date"),
        )

    @staticmethod
    def _validate_exposure_value(value: float) -> None:
        if pd.isna(value):
            raise ExposureValidationError("Exposure target must not be NaN")
        if value < 0.0 or value > 1.0:
            raise ExposureValidationError(
                f"Exposure target must be between 0.00 and 1.00: {value}"
            )

    @staticmethod
    def _reason(
        *,
        regime_state: str,
        drawdown_state: str,
        raw_target: float,
        drawdown_cap: float,
        final_target: float,
    ) -> str:
        if final_target < raw_target:
            return (
                f"{regime_state} regime capped by {drawdown_state} drawdown "
                f"from {raw_target:.2f} to {final_target:.2f}"
            )
        return (
            f"{regime_state} regime uses raw target {raw_target:.2f}; "
            f"{drawdown_state} drawdown cap is {drawdown_cap:.2f}"
        )
