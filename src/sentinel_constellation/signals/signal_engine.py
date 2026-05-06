"""Regime signal generation from precomputed indicator outputs.

This module consumes normalized market data plus indicator-layer outputs. It
does not fetch data, calculate indicators from raw prices, or make allocation
decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import pandas as pd

RegimeState = Literal["bearish", "neutral", "bullish"]
TrendState = Literal["downtrend", "mixed", "uptrend"]
DrawdownState = Literal["normal", "elevated", "severe"]


class SignalEngineError(RuntimeError):
    """Base exception for signal engine failures."""


class SignalValidationError(SignalEngineError, ValueError):
    """Raised when indicator inputs violate the signal contract."""


@dataclass(frozen=True, slots=True)
class RegimeSignal:
    """Point-in-time regime signal derived from historical indicator values."""

    timestamp: pd.Timestamp
    regime_state: RegimeState
    momentum_score: int
    trend_state: TrendState
    drawdown_state: DrawdownState


@dataclass(frozen=True, slots=True)
class SignalEngine:
    """Classify market regimes from simple, reusable indicator outputs."""

    min_history: int = 200
    max_nan_fraction: float = 0.05
    required_columns: ClassVar[tuple[str, ...]] = (
        "close",
        "momentum_3m",
        "momentum_6m",
        "sma_200",
        "sma_200_slope",
        "rolling_drawdown",
    )

    def generate_signals(self, indicators: pd.DataFrame) -> list[RegimeSignal]:
        """Generate one point-in-time regime signal for each valid input row."""
        self.validate_inputs(indicators)

        valid = indicators.loc[:, list(self.required_columns)].dropna()
        signals: list[RegimeSignal] = []
        for timestamp, row in valid.iterrows():
            momentum_score = self._momentum_score(
                three_month=float(row["momentum_3m"]),
                six_month=float(row["momentum_6m"]),
            )
            trend_state = self._trend_state(
                close=float(row["close"]),
                sma_200=float(row["sma_200"]),
                sma_200_slope=float(row["sma_200_slope"]),
            )
            drawdown_state = self._drawdown_state(float(row["rolling_drawdown"]))
            regime_state = self._regime_state(
                momentum_score=momentum_score,
                trend_state=trend_state,
                drawdown_state=drawdown_state,
            )
            signals.append(
                RegimeSignal(
                    timestamp=pd.Timestamp(timestamp),
                    regime_state=regime_state,
                    momentum_score=momentum_score,
                    trend_state=trend_state,
                    drawdown_state=drawdown_state,
                )
            )

        if not signals:
            raise SignalValidationError("No fully populated indicator rows available")
        return signals

    def generate_signal_frame(self, indicators: pd.DataFrame) -> pd.DataFrame:
        """Generate a dataframe of regime signals indexed by original timestamps."""
        signals = self.generate_signals(indicators)
        return pd.DataFrame(
            {
                "regime_state": [signal.regime_state for signal in signals],
                "momentum_score": [signal.momentum_score for signal in signals],
                "trend_state": [signal.trend_state for signal in signals],
                "drawdown_state": [signal.drawdown_state for signal in signals],
            },
            index=pd.DatetimeIndex(
                [signal.timestamp for signal in signals],
                name=indicators.index.name,
            ),
        )

    def validate_inputs(self, indicators: pd.DataFrame) -> None:
        """Validate indicator-layer outputs before regime classification."""
        if not isinstance(indicators.index, pd.DatetimeIndex):
            raise SignalValidationError("Signal inputs must use a DatetimeIndex")

        if not indicators.index.is_monotonic_increasing:
            raise SignalValidationError("Signal inputs must be sorted ascending")

        if indicators.index.has_duplicates:
            raise SignalValidationError(
                "Signal inputs must not contain duplicate dates"
            )

        if len(indicators) < self.min_history:
            raise SignalValidationError(
                f"Insufficient history: expected at least {self.min_history} rows"
            )

        missing = [
            column
            for column in self.required_columns
            if column not in indicators.columns
        ]
        if missing:
            raise SignalValidationError(
                f"Missing required indicator columns: {missing}"
            )

        required = indicators.loc[:, list(self.required_columns)]
        nan_fraction = required.isna().mean()
        heavy_nan_columns = nan_fraction[nan_fraction > self.max_nan_fraction]
        if not heavy_nan_columns.empty:
            columns = heavy_nan_columns.index.to_list()
            raise SignalValidationError(f"NaN-heavy indicator columns: {columns}")

        numeric = required.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().sum().sum() > required.isna().sum().sum():
            raise SignalValidationError("Signal inputs must be numeric")

    @staticmethod
    def _momentum_score(*, three_month: float, six_month: float) -> int:
        score = 0
        score += 1 if three_month > 0 else -1 if three_month < 0 else 0
        score += 1 if six_month > 0 else -1 if six_month < 0 else 0
        return score

    @staticmethod
    def _trend_state(
        *,
        close: float,
        sma_200: float,
        sma_200_slope: float,
    ) -> TrendState:
        if close > sma_200 and sma_200_slope > 0:
            return "uptrend"
        if close < sma_200 and sma_200_slope < 0:
            return "downtrend"
        return "mixed"

    @staticmethod
    def _drawdown_state(rolling_drawdown: float) -> DrawdownState:
        if rolling_drawdown <= -0.20:
            return "severe"
        if rolling_drawdown <= -0.10:
            return "elevated"
        return "normal"

    @staticmethod
    def _regime_state(
        *,
        momentum_score: int,
        trend_state: TrendState,
        drawdown_state: DrawdownState,
    ) -> RegimeState:
        if drawdown_state == "severe":
            return "bearish"
        if momentum_score <= -1 and trend_state != "uptrend":
            return "bearish"
        if momentum_score >= 1 and trend_state == "uptrend":
            return "bullish"
        return "neutral"
