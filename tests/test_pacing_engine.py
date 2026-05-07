"""Tests for max-step exposure pacing."""

from __future__ import annotations

import pandas as pd
import pytest

from sentinel_constellation.exposure import ExposureTarget
from sentinel_constellation.pacing import PacingEngine, PacingValidationError


def _exposure_frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"final_target_exposure": values},
        index=pd.date_range("2024-01-01", periods=len(values), freq="D", name="date"),
    )


def _exposure_target(timestamp: str, final_target_exposure: float) -> ExposureTarget:
    return ExposureTarget(
        timestamp=pd.Timestamp(timestamp),
        regime_state="neutral",
        raw_target_exposure=final_target_exposure,
        drawdown_cap=1.0,
        final_target_exposure=final_target_exposure,
        reason="test fixture",
    )


def test_gradual_increase() -> None:
    """Exposure increases by no more than max_step toward a higher target."""
    engine = PacingEngine(initial_execution_exposure=0.30)

    target = engine.generate_targets(_exposure_frame([0.80]))[-1]

    assert target.prior_execution_exposure == 0.30
    assert target.final_target_exposure == 0.80
    assert target.execution_target_exposure == pytest.approx(0.40)
    assert target.pacing_action == "increase"


def test_gradual_decrease() -> None:
    """Exposure decreases by no more than max_step toward a lower target."""
    engine = PacingEngine(initial_execution_exposure=0.80)

    target = engine.generate_targets(_exposure_frame([0.30]))[-1]

    assert target.execution_target_exposure == pytest.approx(0.70)
    assert target.pacing_action == "decrease"


def test_asymmetric_increase_behavior() -> None:
    """Exposure increases use max_step_up when asymmetric pacing is enabled."""
    engine = PacingEngine(
        initial_execution_exposure=0.30,
        max_step=0.10,
        max_step_up=0.20,
        max_step_down=0.10,
    )

    target = engine.generate_targets(_exposure_frame([0.80]))[-1]

    assert target.execution_target_exposure == pytest.approx(0.50)
    assert target.max_step_up == pytest.approx(0.20)
    assert target.max_step_down == pytest.approx(0.10)
    assert target.pacing_action == "increase"


def test_asymmetric_decrease_behavior() -> None:
    """Exposure decreases use max_step_down when asymmetric pacing is enabled."""
    engine = PacingEngine(
        initial_execution_exposure=0.80,
        max_step=0.10,
        max_step_up=0.20,
        max_step_down=0.10,
    )

    target = engine.generate_targets(_exposure_frame([0.30]))[-1]

    assert target.execution_target_exposure == pytest.approx(0.70)
    assert target.pacing_action == "decrease"


def test_backward_compatible_symmetric_behavior() -> None:
    """Supplying only max_step preserves the original symmetric behavior."""
    upward = PacingEngine(
        initial_execution_exposure=0.30,
        max_step=0.10,
    ).generate_targets(_exposure_frame([0.80]))[-1]
    downward = PacingEngine(
        initial_execution_exposure=0.80,
        max_step=0.10,
    ).generate_targets(_exposure_frame([0.30]))[-1]

    assert upward.execution_target_exposure == pytest.approx(0.40)
    assert downward.execution_target_exposure == pytest.approx(0.70)
    assert upward.max_step_up == pytest.approx(0.10)
    assert downward.max_step_down == pytest.approx(0.10)


def test_direct_move_when_within_max_step() -> None:
    """When the target is close enough, pacing moves directly to it."""
    engine = PacingEngine(initial_execution_exposure=0.30)

    target = engine.generate_targets(_exposure_frame([0.35]))[-1]

    assert target.execution_target_exposure == 0.35
    assert target.pacing_action == "direct"


def test_emergency_de_risk_behavior() -> None:
    """Emergency de-risk can move immediately to zero."""
    engine = PacingEngine(
        initial_execution_exposure=0.80,
        emergency_de_risk=True,
    )

    target = engine.generate_targets(_exposure_frame([0.00]))[-1]

    assert target.execution_target_exposure == 0.00
    assert target.pacing_action == "emergency_de_risk"


def test_no_emergency_de_risk_when_disabled() -> None:
    """A zero target still respects max_step when emergency mode is off."""
    engine = PacingEngine(
        initial_execution_exposure=0.80,
        emergency_de_risk=False,
    )

    target = engine.generate_targets(_exposure_frame([0.00]))[-1]

    assert target.execution_target_exposure == pytest.approx(0.70)
    assert target.pacing_action == "decrease"


def test_exposure_bounds() -> None:
    """Paced exposure values remain bounded between 0.00 and 1.00."""
    frame = _exposure_frame([1.00, 1.00, 0.00, 0.00])
    targets = PacingEngine(initial_execution_exposure=0.95).generate_target_frame(frame)

    assert targets["execution_target_exposure"].between(0.0, 1.0).all()
    assert targets["prior_execution_exposure"].between(0.0, 1.0).all()


def test_invalid_max_step_raises_error() -> None:
    """max_step must be positive and no greater than one."""
    with pytest.raises(PacingValidationError, match="max_step"):
        PacingEngine(max_step=0.00).generate_targets(_exposure_frame([0.50]))

    with pytest.raises(PacingValidationError, match="max_step"):
        PacingEngine(max_step=1.50).generate_targets(_exposure_frame([0.50]))


def test_no_lookahead_behavior() -> None:
    """Changing future targets does not alter an earlier paced target."""
    baseline = _exposure_frame([0.20, 0.80, 0.80, 0.80])
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[2]:, "final_target_exposure"] = 0.00

    baseline_targets = PacingEngine().generate_target_frame(baseline)
    changed_targets = PacingEngine().generate_target_frame(changed_future)

    pd.testing.assert_series_equal(
        baseline_targets.loc[pd.Timestamp("2024-01-02")],
        changed_targets.loc[pd.Timestamp("2024-01-02")],
    )


def test_asymmetric_no_lookahead_behavior() -> None:
    """Future asymmetric targets do not alter an earlier paced target."""
    baseline = _exposure_frame([0.00, 0.60, 0.60, 0.60])
    changed_future = baseline.copy()
    changed_future.loc[changed_future.index[2]:, "final_target_exposure"] = 0.00
    engine = PacingEngine(max_step=0.10, max_step_up=0.20, max_step_down=0.10)

    baseline_targets = engine.generate_target_frame(baseline)
    changed_targets = engine.generate_target_frame(changed_future)

    pd.testing.assert_series_equal(
        baseline_targets.loc[pd.Timestamp("2024-01-02")],
        changed_targets.loc[pd.Timestamp("2024-01-02")],
    )


def test_missing_exposure_fields_raise_error() -> None:
    """Pacing requires final_target_exposure from the exposure layer."""
    frame = _exposure_frame([0.50]).drop(columns=["final_target_exposure"])

    with pytest.raises(PacingValidationError, match="Missing required"):
        PacingEngine().generate_targets(frame)


def test_invalid_exposure_values_raise_error() -> None:
    """Exposure targets must already be bounded before pacing."""
    with pytest.raises(PacingValidationError, match="between"):
        PacingEngine().generate_targets(_exposure_frame([1.20]))

    with pytest.raises(PacingValidationError, match="between"):
        PacingEngine(initial_execution_exposure=-0.10).generate_targets(
            _exposure_frame([0.50])
        )


def test_nan_exposure_values_raise_error() -> None:
    """NaN target exposures fail validation."""
    with pytest.raises(PacingValidationError, match="NaN"):
        PacingEngine().generate_targets(_exposure_frame([float("nan")]))


def test_unsorted_timestamps_raise_error() -> None:
    """Pacing inputs must be sorted ascending."""
    frame = _exposure_frame([0.10, 0.20]).sort_index(ascending=False)

    with pytest.raises(PacingValidationError, match="sorted ascending"):
        PacingEngine().generate_targets(frame)


def test_duplicate_timestamps_raise_error() -> None:
    """Pacing inputs must not contain duplicate timestamps."""
    frame = _exposure_frame([0.10, 0.20])
    frame.index = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")],
        name="date",
    )

    with pytest.raises(PacingValidationError, match="duplicate"):
        PacingEngine().generate_targets(frame)


def test_accepts_exposure_target_objects() -> None:
    """The pacing engine can consume typed exposure target objects."""
    targets = [
        _exposure_target("2024-01-01", 0.50),
        _exposure_target("2024-01-02", 0.50),
    ]

    paced = PacingEngine().generate_targets(targets)

    assert [target.execution_target_exposure for target in paced] == [0.10, 0.20]
