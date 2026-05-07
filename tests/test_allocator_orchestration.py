"""Tests for allocator registry and scalable orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from allocator_registry import (  # noqa: E402
    load_allocator_config,
    registered_allocators,
)
from run_allocator import run_allocator  # noqa: E402
from run_constellation import (  # noqa: E402
    align_allocator_ledgers,
    allocator_weights_from_roles,
    build_equal_weight_constellation,
    normalize_role_weights,
    run_constellation,
)
from run_constellation_two_allocator import file_hash  # noqa: E402


class FakeLoader:
    """Deterministic in-memory loader for configured allocator tests."""

    def __init__(self) -> None:
        self.frames = {
            "BDRY": _ohlcv_frame(start_close=30.0, daily_step=0.05),
            "EEM": _ohlcv_frame(start_close=45.0, daily_step=0.04),
            "FXA": _ohlcv_frame(start_close=70.0, daily_step=0.025),
            "FXY": _ohlcv_frame(start_close=85.0, daily_step=0.005),
            "URA": _ohlcv_frame(start_close=100.0, daily_step=0.08),
            "MOO": _ohlcv_frame(start_close=80.0, daily_step=0.06),
            "PSCE": _ohlcv_frame(start_close=60.0, daily_step=0.09),
            "SGOV": _ohlcv_frame(start_close=50.0, daily_step=0.01),
            "USD": _ohlcv_frame(start_close=40.0, daily_step=0.12),
            "UUP": _ohlcv_frame(start_close=25.0, daily_step=0.015),
        }

    def fetch_ohlcv(
        self,
        ticker: str,
        *,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        del start, end
        return self.frames[ticker].copy()


def _ohlcv_frame(start_close: float, daily_step: float) -> pd.DataFrame:
    periods = 1200
    index = pd.date_range("2019-01-01", periods=periods, freq="D", name="date")
    cycle = pd.Series(
        [((position % 90) - 45) * 0.03 for position in range(periods)],
        index=index,
    )
    close = pd.Series(
        [start_close + daily_step * position for position in range(periods)],
        index=index,
    ) + cycle
    return pd.DataFrame(
        {
            "open": close - 0.05,
            "high": close + 0.25,
            "low": close - 0.25,
            "close": close,
            "adj_close": close,
            "volume": [1000] * periods,
        },
        index=index,
    )


def _write_allocator_ledger(
    output_root: Path,
    allocator_name: str,
    *,
    start: str,
    values: list[float],
) -> Path:
    allocator_dir = output_root / allocator_name
    allocator_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start, periods=len(values), freq="D", name="date")
    portfolio_value = pd.Series(values, index=dates, dtype="float64")
    ledger = pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": portfolio_value.to_numpy(),
            "daily_return": portfolio_value.pct_change().fillna(0.0).to_numpy(),
            "turnover": [0.0] * len(values),
        }
    )
    ledger.to_csv(allocator_dir / "portfolio_ledger.csv", index=False)
    return allocator_dir / "portfolio_ledger.csv"


def test_allocator_registration() -> None:
    """The default registry exposes the migrated allocator configs."""
    registry = registered_allocators()

    assert {
        "URA_SGOV",
        "MOO_SGOV",
        "PSCE_SGOV",
        "USD_UUP",
        "EEM_UUP",
        "BDRY_SGOV",
        "FXA_FXY",
    }.issubset(registry)


def test_config_loading() -> None:
    """Allocator configs expose the required orchestration fields."""
    config = load_allocator_config("MOO_SGOV")

    assert config.allocator_name == "MOO_SGOV"
    assert config.risk_on_ticker == "MOO"
    assert config.risk_off_ticker == "SGOV"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up == pytest.approx(0.20)
    assert config.max_step_down == pytest.approx(0.10)
    assert "buy_and_hold_MOO" in config.benchmark_definitions


def test_ura_sgov_config_migration() -> None:
    """URA/SGOV now uses the same two-state trend structure as MOO/SGOV."""
    config = load_allocator_config("URA_SGOV")

    assert config.allocator_name == "URA_SGOV"
    assert config.risk_on_ticker == "URA"
    assert config.risk_off_ticker == "SGOV"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up == pytest.approx(0.20)
    assert config.max_step_down == pytest.approx(0.10)


def test_psce_sgov_config_loading() -> None:
    """PSCE/SGOV uses the standardized two-state allocator architecture."""
    config = load_allocator_config("PSCE_SGOV")

    assert config.allocator_name == "PSCE_SGOV"
    assert config.risk_on_ticker == "PSCE"
    assert config.risk_off_ticker == "SGOV"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up is None
    assert config.max_step_down is None
    assert "buy_and_hold_PSCE" in config.benchmark_definitions


def test_usd_uup_config_loading() -> None:
    """USD/UUP uses the standardized two-state allocator architecture."""
    config = load_allocator_config("USD_UUP")

    assert config.allocator_name == "USD_UUP"
    assert config.risk_on_ticker == "USD"
    assert config.risk_off_ticker == "UUP"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up == pytest.approx(0.20)
    assert config.max_step_down == pytest.approx(0.10)
    assert "buy_and_hold_USD" in config.benchmark_definitions
    assert "static_60_40_USD_UUP" in config.benchmark_definitions


def test_eem_uup_config_loading() -> None:
    """EEM/UUP uses standardized trend rules and asymmetric pacing."""
    config = load_allocator_config("EEM_UUP")

    assert config.allocator_name == "EEM_UUP"
    assert config.risk_on_ticker == "EEM"
    assert config.risk_off_ticker == "UUP"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up == pytest.approx(0.20)
    assert config.max_step_down == pytest.approx(0.10)
    assert "buy_and_hold_EEM" in config.benchmark_definitions
    assert "static_60_40_EEM_UUP" in config.benchmark_definitions


def test_bdry_sgov_config_loading() -> None:
    """BDRY/SGOV uses standardized trend rules and asymmetric pacing."""
    config = load_allocator_config("BDRY_SGOV")

    assert config.allocator_name == "BDRY_SGOV"
    assert config.risk_on_ticker == "BDRY"
    assert config.risk_off_ticker == "SGOV"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up == pytest.approx(0.20)
    assert config.max_step_down == pytest.approx(0.10)
    assert "buy_and_hold_BDRY" in config.benchmark_definitions
    assert "static_60_40_BDRY_SGOV" in config.benchmark_definitions


def test_fxa_fxy_config_loading() -> None:
    """FXA/FXY uses standardized trend rules and asymmetric pacing."""
    config = load_allocator_config("FXA_FXY")

    assert config.allocator_name == "FXA_FXY"
    assert config.risk_on_ticker == "FXA"
    assert config.risk_off_ticker == "FXY"
    assert config.signal_structure == "trend_no_neutral"
    assert config.max_step == pytest.approx(0.10)
    assert config.max_step_up == pytest.approx(0.20)
    assert config.max_step_down == pytest.approx(0.10)
    assert "buy_and_hold_FXA" in config.benchmark_definitions
    assert "static_60_40_FXA_FXY" in config.benchmark_definitions


def test_allocator_role_assignment_correctness() -> None:
    """Initial research role assignments load from allocator configs."""
    expected = {
        "USD_UUP": "return_engine",
        "URA_SGOV": "diversifier",
        "MOO_SGOV": "diversifier",
        "BDRY_SGOV": "diversifier",
        "FXA_FXY": "diversifier",
        "EEM_UUP": "stabilizer",
    }

    observed = {
        allocator_name: load_allocator_config(allocator_name).allocator_role
        for allocator_name in expected
    }

    assert observed == expected


def test_role_weight_normalization() -> None:
    """Role weights are normalized deterministically when they do not sum to one."""
    normalized = normalize_role_weights(
        {"return_engine": 4.0, "diversifier": 5.0, "stabilizer": 1.0}
    )

    assert normalized["return_engine"] == pytest.approx(0.40)
    assert normalized["diversifier"] == pytest.approx(0.50)
    assert normalized["stabilizer"] == pytest.approx(0.10)
    assert sum(normalized.values()) == pytest.approx(1.0)


def test_role_based_allocator_weight_correctness() -> None:
    """Role allocations are split equally across allocators inside each role."""
    allocator_names = [
        "URA_SGOV",
        "MOO_SGOV",
        "USD_UUP",
        "EEM_UUP",
        "BDRY_SGOV",
        "FXA_FXY",
    ]
    roles = {
        allocator_name: load_allocator_config(allocator_name).allocator_role
        for allocator_name in allocator_names
    }

    weights = allocator_weights_from_roles(
        allocator_names=allocator_names,
        allocator_roles=roles,
        role_weights={
            "return_engine": 0.40,
            "diversifier": 0.50,
            "stabilizer": 0.10,
        },
    )

    assert weights["USD_UUP"] == pytest.approx(0.40)
    assert weights["EEM_UUP"] == pytest.approx(0.10)
    for allocator_name in ["URA_SGOV", "MOO_SGOV", "BDRY_SGOV", "FXA_FXY"]:
        assert weights[allocator_name] == pytest.approx(0.125)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_deterministic_repeatability() -> None:
    """Migrated URA allocator runs are deterministic over the same input data."""
    first = run_allocator(
        "URA_SGOV",
        output_root=Path("outputs/test_orchestration_repeat_first"),
        data_loader=FakeLoader(),
    )
    second = run_allocator(
        "URA_SGOV",
        output_root=Path("outputs/test_orchestration_repeat_second"),
        data_loader=FakeLoader(),
    )

    assert first["metrics"] == second["metrics"]
    pd.testing.assert_frame_equal(first["portfolio_ledger"], second["portfolio_ledger"])
    pd.testing.assert_frame_equal(first["signal_frame"], second["signal_frame"])


def test_ura_sgov_generates_no_neutral_regimes() -> None:
    """Trend-no-neutral URA config produces only bullish or bearish regimes."""
    result = run_allocator(
        "URA_SGOV",
        output_root=Path("outputs/test_orchestration_ura_no_neutral"),
        data_loader=FakeLoader(),
    )

    signal_frame = result["signal_frame"]
    assert set(signal_frame["regime_state"]).issubset({"bullish", "bearish"})
    assert "neutral" not in set(signal_frame["regime_state"])


def test_multi_allocator_alignment() -> None:
    """Constellation alignment uses the shared date intersection."""
    ledgers = {
        "ALLOC_A": pd.read_csv(
            _write_allocator_ledger(
                Path("outputs/test_orchestration_alignment"),
                "ALLOC_A",
                start="2024-01-01",
                values=[100.0, 101.0, 102.0, 103.0],
            ),
            parse_dates=["date"],
        ).set_index("date"),
        "ALLOC_B": pd.read_csv(
            _write_allocator_ledger(
                Path("outputs/test_orchestration_alignment"),
                "ALLOC_B",
                start="2024-01-03",
                values=[200.0, 202.0, 204.0, 206.0],
            ),
            parse_dates=["date"],
        ).set_index("date"),
    }

    aligned = align_allocator_ledgers(ledgers)

    assert aligned["ALLOC_A"].index.min() == pd.Timestamp("2024-01-03")
    assert aligned["ALLOC_A"].index.max() == pd.Timestamp("2024-01-04")
    assert aligned["ALLOC_A"].index.equals(aligned["ALLOC_B"].index)


def test_equal_weight_correctness() -> None:
    """Equal-weight constellation returns average allocator daily returns."""
    output_root = Path("outputs/test_orchestration_equal_weight")
    _write_allocator_ledger(
        output_root,
        "ALLOC_A",
        start="2024-01-01",
        values=[100.0, 110.0, 121.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_B",
        start="2024-01-01",
        values=[100.0, 100.0, 90.0],
    )
    result = run_constellation(
        ["ALLOC_A", "ALLOC_B"],
        output_root=output_root,
        output_dir=output_root / "constellation",
        initial_value=100.0,
    )
    ledger = result["constellation_ledger"]

    assert ledger["daily_return"].iloc[1] == pytest.approx(0.05)
    assert ledger["daily_return"].iloc[2] == pytest.approx(0.0)
    assert ledger["portfolio_value"].iloc[-1] == pytest.approx(105.0)
    weight_columns = [column for column in ledger.columns if column.endswith("_weight")]
    assert ledger.loc[:, weight_columns].sum(axis=1).sub(1.0).abs().max() < 1e-12


def test_equal_weight_fallback_behavior() -> None:
    """No supplied role weights preserves equal-weight construction."""
    output_root = Path("outputs/test_orchestration_equal_weight_fallback")
    _write_allocator_ledger(
        output_root,
        "URA_SGOV",
        start="2024-01-01",
        values=[100.0, 110.0, 121.0],
    )
    _write_allocator_ledger(
        output_root,
        "USD_UUP",
        start="2024-01-01",
        values=[100.0, 100.0, 90.0],
    )

    result = run_constellation(
        ["URA_SGOV", "USD_UUP"],
        output_root=output_root,
        output_dir=output_root / "constellation",
        initial_value=100.0,
    )

    ledger = result["constellation_ledger"]
    assert ledger["ura_sgov_weight"].iloc[0] == pytest.approx(0.50)
    assert ledger["usd_uup_weight"].iloc[0] == pytest.approx(0.50)
    assert ledger["daily_return"].iloc[1] == pytest.approx(0.05)


def test_role_weighted_constellation_deterministic_repeatability() -> None:
    """Role-weighted constellation runs are repeatable over identical ledgers."""
    output_root = Path("outputs/test_orchestration_role_repeatability")
    allocator_values = {
        "URA_SGOV": [100.0, 101.0, 102.0],
        "MOO_SGOV": [100.0, 102.0, 104.0],
        "USD_UUP": [100.0, 110.0, 121.0],
        "EEM_UUP": [100.0, 99.0, 101.0],
        "BDRY_SGOV": [100.0, 98.0, 99.0],
        "FXA_FXY": [100.0, 100.5, 101.0],
    }
    for allocator_name, values in allocator_values.items():
        _write_allocator_ledger(
            output_root,
            allocator_name,
            start="2024-01-01",
            values=values,
        )
    role_weights = {
        "return_engine": 0.40,
        "diversifier": 0.50,
        "stabilizer": 0.10,
    }

    first = run_constellation(
        list(allocator_values),
        output_root=output_root,
        output_dir=output_root / "constellation_first",
        initial_value=100.0,
        role_weights=role_weights,
    )
    second = run_constellation(
        list(allocator_values),
        output_root=output_root,
        output_dir=output_root / "constellation_second",
        initial_value=100.0,
        role_weights=role_weights,
    )

    pd.testing.assert_frame_equal(
        first["constellation_ledger"],
        second["constellation_ledger"],
    )
    pd.testing.assert_frame_equal(
        first["benchmark_comparison"],
        second["benchmark_comparison"],
    )
    ledger = first["constellation_ledger"]
    assert ledger["usd_uup_weight"].iloc[0] == pytest.approx(0.40)
    assert ledger["eem_uup_weight"].iloc[0] == pytest.approx(0.10)


def test_output_creation() -> None:
    """Constellation orchestration writes required portfolio artifacts."""
    output_root = Path("outputs/test_orchestration_output_creation")
    _write_allocator_ledger(
        output_root,
        "ALLOC_A",
        start="2024-01-01",
        values=[100.0, 101.0, 102.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_B",
        start="2024-01-01",
        values=[100.0, 99.0, 101.0],
    )
    output_dir = output_root / "constellation"

    run_constellation(
        ["ALLOC_A", "ALLOC_B"],
        output_root=output_root,
        output_dir=output_dir,
    )

    for name in [
        "constellation_ledger.csv",
        "metrics.json",
        "constellation_report.md",
        "equity_curve.png",
        "drawdown_curve.png",
    ]:
        assert (output_dir / name).exists()


def test_constellation_output_generation() -> None:
    """The migrated URA and MOO allocator outputs feed constellation reporting."""
    output_root = Path("outputs/test_orchestration_constellation_outputs")
    loader = FakeLoader()
    run_allocator("URA_SGOV", output_root=output_root, data_loader=loader)
    run_allocator("MOO_SGOV", output_root=output_root, data_loader=loader)

    run_constellation(
        ["URA_SGOV", "MOO_SGOV"],
        output_root=output_root,
        output_dir=output_root / "constellation",
    )

    for name in [
        "constellation_ledger.csv",
        "metrics.json",
        "constellation_report.md",
        "equity_curve.png",
        "drawdown_curve.png",
    ]:
        assert (output_root / "constellation" / name).exists()


def test_psce_sgov_output_generation() -> None:
    """PSCE allocator writes core, benchmark, validation, and diagnostic outputs."""
    output_root = Path("outputs/test_orchestration_psce_outputs")

    result = run_allocator(
        "PSCE_SGOV",
        output_root=output_root,
        data_loader=FakeLoader(),
    )

    assert set(result["signal_frame"]["regime_state"]).issubset(
        {"bullish", "bearish"}
    )
    output_dir = output_root / "PSCE_SGOV"
    for name in [
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
        "benchmark_comparison.csv",
        "benchmark_report.md",
        "validation_report.md",
        "signal_diagnostics.md",
        "pacing_diagnostics.csv",
        "pacing_diagnostics.md",
    ]:
        assert (output_dir / name).exists()


def test_usd_uup_output_generation() -> None:
    """USD allocator writes core, benchmark, validation, and diagnostic outputs."""
    output_root = Path("outputs/test_orchestration_usd_outputs")

    result = run_allocator(
        "USD_UUP",
        output_root=output_root,
        data_loader=FakeLoader(),
    )

    assert set(result["signal_frame"]["regime_state"]).issubset(
        {"bullish", "bearish"}
    )
    output_dir = output_root / "USD_UUP"
    comparison = pd.read_csv(output_dir / "benchmark_comparison.csv")
    assert set(comparison["strategy_name"]) == {
        "strategy",
        "buy_and_hold_USD",
        "buy_and_hold_UUP",
        "static_50_50_USD_UUP",
        "static_60_40_USD_UUP",
    }
    for name in [
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
        "benchmark_comparison.csv",
        "benchmark_report.md",
        "validation_report.md",
        "signal_diagnostics.md",
        "pacing_diagnostics.csv",
        "pacing_diagnostics.md",
    ]:
        assert (output_dir / name).exists()


def test_eem_uup_output_generation() -> None:
    """EEM allocator writes core, benchmark, validation, and pacing diagnostics."""
    output_root = Path("outputs/test_orchestration_eem_outputs")

    result = run_allocator(
        "EEM_UUP",
        output_root=output_root,
        data_loader=FakeLoader(),
    )

    assert set(result["signal_frame"]["regime_state"]).issubset(
        {"bullish", "bearish"}
    )
    output_dir = output_root / "EEM_UUP"
    comparison = pd.read_csv(output_dir / "benchmark_comparison.csv")
    assert set(comparison["strategy_name"]) == {
        "strategy",
        "buy_and_hold_EEM",
        "buy_and_hold_UUP",
        "static_50_50_EEM_UUP",
        "static_60_40_EEM_UUP",
    }
    for name in [
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
        "benchmark_comparison.csv",
        "benchmark_report.md",
        "validation_report.md",
        "signal_diagnostics.md",
        "pacing_diagnostics.csv",
        "pacing_diagnostics.md",
    ]:
        assert (output_dir / name).exists()


def test_bdry_sgov_output_generation() -> None:
    """BDRY allocator writes core, benchmark, validation, and pacing diagnostics."""
    output_root = Path("outputs/test_orchestration_bdry_outputs")

    result = run_allocator(
        "BDRY_SGOV",
        output_root=output_root,
        data_loader=FakeLoader(),
    )

    assert set(result["signal_frame"]["regime_state"]).issubset(
        {"bullish", "bearish"}
    )
    output_dir = output_root / "BDRY_SGOV"
    comparison = pd.read_csv(output_dir / "benchmark_comparison.csv")
    assert set(comparison["strategy_name"]) == {
        "strategy",
        "buy_and_hold_BDRY",
        "buy_and_hold_SGOV",
        "static_50_50_BDRY_SGOV",
        "static_60_40_BDRY_SGOV",
    }
    for name in [
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
        "benchmark_comparison.csv",
        "benchmark_report.md",
        "validation_report.md",
        "signal_diagnostics.md",
        "pacing_diagnostics.csv",
        "pacing_diagnostics.md",
    ]:
        assert (output_dir / name).exists()


def test_fxa_fxy_output_generation() -> None:
    """FXA allocator writes core, benchmark, validation, and pacing diagnostics."""
    output_root = Path("outputs/test_orchestration_fxa_outputs")

    result = run_allocator(
        "FXA_FXY",
        output_root=output_root,
        data_loader=FakeLoader(),
    )

    assert set(result["signal_frame"]["regime_state"]).issubset(
        {"bullish", "bearish"}
    )
    output_dir = output_root / "FXA_FXY"
    comparison = pd.read_csv(output_dir / "benchmark_comparison.csv")
    assert set(comparison["strategy_name"]) == {
        "strategy",
        "buy_and_hold_FXA",
        "buy_and_hold_FXY",
        "static_50_50_FXA_FXY",
        "static_60_40_FXA_FXY",
    }
    for name in [
        "metrics.json",
        "portfolio_ledger.csv",
        "execution_plan.csv",
        "signal_frame.csv",
        "exposure_frame.csv",
        "pacing_frame.csv",
        "equity_curve.png",
        "benchmark_comparison.csv",
        "benchmark_report.md",
        "validation_report.md",
        "signal_diagnostics.md",
        "pacing_diagnostics.csv",
        "pacing_diagnostics.md",
    ]:
        assert (output_dir / name).exists()


def test_active_stack_excludes_psce_and_adds_fxa_fxy() -> None:
    """Active constellation excludes PSCE and includes FXA/FXY."""
    output_root = Path("outputs/test_orchestration_active_stack")
    loader = FakeLoader()
    allocator_names = [
        "URA_SGOV",
        "MOO_SGOV",
        "USD_UUP",
        "EEM_UUP",
        "BDRY_SGOV",
        "FXA_FXY",
    ]
    for allocator_name in allocator_names:
        run_allocator(
            allocator_name,
            output_root=output_root,
            data_loader=loader,
        )

    first = run_constellation(
        allocator_names,
        output_root=output_root,
        output_dir=output_root / "constellation_first",
        initial_value=100.0,
    )
    second = run_constellation(
        allocator_names,
        output_root=output_root,
        output_dir=output_root / "constellation_second",
        initial_value=100.0,
    )

    ledger = first["constellation_ledger"]
    weight_columns = [
        f"{allocator_name.lower()}_weight" for allocator_name in allocator_names
    ]
    assert len(weight_columns) == 6
    assert "psce_sgov_weight" not in weight_columns
    assert "fxa_fxy_weight" in weight_columns
    assert ledger.loc[:, weight_columns].sum(axis=1).sub(1.0).abs().max() < 1e-12
    pd.testing.assert_frame_equal(ledger, second["constellation_ledger"])


def test_six_allocator_overlapping_date_alignment() -> None:
    """Six allocator constellation uses the common overlapping date range."""
    output_root = Path("outputs/test_orchestration_six_alignment")
    _write_allocator_ledger(
        output_root,
        "ALLOC_A",
        start="2024-01-01",
        values=[100.0, 101.0, 102.0, 103.0, 104.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_B",
        start="2024-01-02",
        values=[100.0, 99.0, 98.0, 100.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_C",
        start="2024-01-03",
        values=[50.0, 51.0, 52.0, 53.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_D",
        start="2024-01-03",
        values=[75.0, 74.0, 76.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_E",
        start="2024-01-02",
        values=[90.0, 91.0, 92.0, 93.0],
    )
    _write_allocator_ledger(
        output_root,
        "ALLOC_F",
        start="2024-01-03",
        values=[110.0, 111.0, 112.0],
    )

    result = run_constellation(
        ["ALLOC_A", "ALLOC_B", "ALLOC_C", "ALLOC_D", "ALLOC_E", "ALLOC_F"],
        output_root=output_root,
        output_dir=output_root / "constellation",
    )

    ledger = result["constellation_ledger"]
    assert ledger.index.min() == pd.Timestamp("2024-01-03")
    assert ledger.index.max() == pd.Timestamp("2024-01-05")


def test_no_allocator_logic_mutation() -> None:
    """Generic orchestration does not mutate existing allocator strategy files."""
    tracked_files = [
        Path("run_ura_sgov_backtest.py"),
        Path("run_moo_sgov_backtest.py"),
        Path("run_signal_variant_comparison.py"),
        Path("src/sentinel_constellation/signals/signal_engine.py"),
    ]
    before = {path: file_hash(path) for path in tracked_files}

    run_allocator(
        "URA_SGOV",
        output_root=Path("outputs/test_orchestration_no_mutation"),
        data_loader=FakeLoader(),
    )

    after = {path: file_hash(path) for path in tracked_files}
    assert before == after


def test_build_equal_weight_constellation_accepts_three_allocators() -> None:
    """Portfolio construction scales beyond the first two allocators."""
    dates = pd.date_range("2024-01-01", periods=3, freq="D", name="date")
    ledgers = {
        f"ALLOC_{name}": pd.DataFrame(
            {
                "portfolio_value": [100.0, 101.0, 102.0],
                "daily_return": [0.0, 0.01, 102.0 / 101.0 - 1.0],
            },
            index=dates,
        )
        for name in ["A", "B", "C"]
    }

    constellation = build_equal_weight_constellation(ledgers, initial_value=100.0)

    weight_columns = [
        column for column in constellation.columns if column.endswith("_weight")
    ]
    assert len(weight_columns) == 3
    assert (
        constellation.loc[:, weight_columns].sum(axis=1).sub(1.0).abs().max() < 1e-12
    )
