"""Tests for drawdown-aware exposure targeting."""

from __future__ import annotations

import pandas as pd
import pytest

from sentinel_constellation.exposure import ExposureEngine, ExposureValidationError
from sentinel_constellation.signals import RegimeSignal


def _signal(
    timestamp: str,
    regime_state: str,
    drawdown_state: str = "normal",
) -> RegimeSignal:
    return RegimeSignal(
        timestamp=pd.Timestamp(timestamp),
        regime_state=regime_state,  # type: ignore[arg-type]
        momentum_score=0,
        trend_state="mixed",
        drawdown_state=drawdown_state,  # type: ignore[arg-type]
    )


def _signal_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "regime_state": ["bearish", "neutral", "bullish"],
            "drawdown_state": ["normal", "normal", "normal"],
        },
        index=pd.date_range("2024-01-01", periods=3, freq="D", name="date"),
    )


def test_bearish_maps_to_zero_exposure() -> None:
    """Bearish regime maps to 0.00 raw and final exposure."""
    target = ExposureEngine().generate_targets([_signal("2024-01-01", "bearish")])[
        -1
    ]

    assert target.raw_target_exposure == 0.00
    assert target.final_target_exposure == 0.00


def test_neutral_maps_to_half_exposure() -> None:
    """Neutral regime maps to 0.50 raw and final exposure."""
    target = ExposureEngine().generate_targets([_signal("2024-01-01", "neutral")])[
        -1
    ]

    assert target.raw_target_exposure == 0.50
    assert target.final_target_exposure == 0.50


def test_bullish_maps_to_full_exposure() -> None:
    """Bullish regime maps to 1.00 exposure when drawdown is normal."""
    target = ExposureEngine().generate_targets([_signal("2024-01-01", "bullish")])[
        -1
    ]

    assert target.raw_target_exposure == 1.00
    assert target.final_target_exposure == 1.00


def test_elevated_drawdown_caps_exposure() -> None:
    """Elevated drawdown caps an otherwise bullish target at 0.50."""
    target = ExposureEngine().generate_targets(
        [_signal("2024-01-01", "bullish", "elevated")]
    )[-1]

    assert target.raw_target_exposure == 1.00
    assert target.drawdown_cap == 0.50
    assert target.final_target_exposure == 0.50


def test_severe_drawdown_caps_exposure() -> None:
    """Severe drawdown caps an otherwise bullish target at 0.25."""
    target = ExposureEngine().generate_targets(
        [_signal("2024-01-01", "bullish", "severe")]
    )[-1]

    assert target.raw_target_exposure == 1.00
    assert target.drawdown_cap == 0.25
    assert target.final_target_exposure == 0.25


def test_exposure_remains_between_zero_and_one() -> None:
    """All configured regime and capped exposure values stay bounded."""
    frame = pd.DataFrame(
        {
            "regime_state": [
                "bearish",
                "neutral",
                "bullish",
                "bullish",
                "bullish",
            ],
            "drawdown_state": [
                "normal",
                "normal",
                "normal",
                "elevated",
                "severe",
            ],
        },
        index=pd.date_range("2024-01-01", periods=5, freq="D", name="date"),
    )

    targets = ExposureEngine().generate_target_frame(frame)

    assert targets["final_target_exposure"].between(0.0, 1.0).all()


def test_invalid_regime_raises_error() -> None:
    """Unknown regime states fail before exposure targeting."""
    frame = _signal_frame()
    frame.loc[frame.index[-1], "regime_state"] = "risk_on"

    with pytest.raises(ExposureValidationError, match="Invalid regime"):
        ExposureEngine().generate_targets(frame)


def test_invalid_drawdown_raises_error() -> None:
    """Unknown drawdown states fail before exposure targeting."""
    frame = _signal_frame()
    frame.loc[frame.index[-1], "drawdown_state"] = "panic"

    with pytest.raises(ExposureValidationError, match="Invalid drawdown"):
        ExposureEngine().generate_targets(frame)


def test_missing_signal_fields_raise_error() -> None:
    """Signal frames must provide the fields exposure targeting consumes."""
    frame = _signal_frame().drop(columns=["drawdown_state"])

    with pytest.raises(ExposureValidationError, match="Missing required"):
        ExposureEngine().generate_targets(frame)


def test_unsorted_timestamps_raise_error() -> None:
    """Exposure inputs must preserve sorted point-in-time order."""
    frame = _signal_frame().sort_index(ascending=False)

    with pytest.raises(ExposureValidationError, match="sorted ascending"):
        ExposureEngine().generate_targets(frame)


def test_nan_signal_values_raise_error() -> None:
    """NaN signal fields fail validation before producing exposure values."""
    frame = _signal_frame()
    frame.loc[frame.index[-1], "regime_state"] = pd.NA

    with pytest.raises(ExposureValidationError, match="NaN"):
        ExposureEngine().generate_targets(frame)


def test_no_lookahead_behavior() -> None:
    """Changing future signals does not alter an earlier exposure target."""
    baseline = pd.DataFrame(
        {
            "regime_state": ["neutral", "bullish", "bullish", "bullish"],
            "drawdown_state": ["normal", "normal", "normal", "normal"],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D", name="date"),
    )
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[2]:, "regime_state"] = "bearish"
    changed_future.loc[changed_future.index[2]:, "drawdown_state"] = "severe"

    baseline_targets = ExposureEngine().generate_target_frame(baseline)
    changed_targets = ExposureEngine().generate_target_frame(changed_future)

    pd.testing.assert_series_equal(
        baseline_targets.loc[pd.Timestamp("2024-01-02")],
        changed_targets.loc[pd.Timestamp("2024-01-02")],
    )
