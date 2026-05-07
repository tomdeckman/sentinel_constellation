"""Build an equal-weight constellation portfolio from allocator outputs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allocator_registry import (
    AllocatorRegistryError,
    load_allocator_config,
    registered_allocators,
)
from run_ura_sgov_backtest import _json_ready_metrics

from sentinel_constellation.metrics import MetricsEngine

matplotlib.use("Agg")


class ConstellationRunnerError(RuntimeError):
    """Raised when constellation portfolio construction cannot complete."""


ROLE_NAMES = ("return_engine", "diversifier", "stabilizer")


def run_constellation(
    allocator_names: list[str] | tuple[str, ...],
    *,
    output_root: Path = Path("outputs"),
    output_dir: Path | None = None,
    initial_value: float = 100_000.00,
    role_weights: dict[str, float] | None = None,
) -> dict[str, pd.DataFrame | dict[str, float | None]]:
    """Load allocator ledgers and build a constellation portfolio."""
    if not allocator_names:
        raise ConstellationRunnerError("At least one allocator is required")

    ledgers = {
        allocator_name: _read_allocator_ledger(
            output_root / allocator_name / "portfolio_ledger.csv",
            allocator_name=allocator_name,
        )
        for allocator_name in allocator_names
    }
    aligned = align_allocator_ledgers(ledgers)
    roles = load_allocator_roles(allocator_names)
    effective_weights = allocator_weights_from_roles(
        allocator_names=list(aligned),
        allocator_roles=roles,
        role_weights=role_weights,
    )
    constellation = build_weighted_constellation(
        aligned,
        allocator_weights=effective_weights,
        allocator_roles=roles,
        initial_value=initial_value,
    )
    metrics = _json_ready_metrics(asdict(MetricsEngine().calculate(constellation)))
    metrics["allocator_average_pairwise_correlation"] = (
        _average_pairwise_correlation(aligned)
    )
    comparison = contribution_comparison(
        aligned,
        allocator_weights=effective_weights,
        allocator_roles=roles,
    )

    destination = output_dir or output_root / "constellation"
    destination.mkdir(parents=True, exist_ok=True)
    _write_constellation_outputs(
        output_dir=destination,
        constellation=constellation,
        metrics=metrics,
        allocator_names=list(aligned),
        allocator_weights=effective_weights,
        allocator_roles=roles,
        role_weights=role_weights,
        comparison=comparison,
    )
    return {
        "constellation_ledger": constellation,
        "metrics": metrics,
        "benchmark_comparison": comparison,
    }


def load_allocator_roles(
    allocator_names: list[str] | tuple[str, ...],
) -> dict[str, str | None]:
    """Load optional allocator roles from configs."""
    return {
        allocator_name: _allocator_role_or_none(allocator_name)
        for allocator_name in allocator_names
    }


def _allocator_role_or_none(allocator_name: str) -> str | None:
    try:
        return load_allocator_config(allocator_name).allocator_role
    except AllocatorRegistryError:
        return None


def align_allocator_ledgers(
    ledgers: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Align allocator ledgers to their common overlapping dates."""
    if not ledgers:
        raise ConstellationRunnerError("No allocator ledgers supplied")

    overlap: pd.DatetimeIndex | None = None
    for allocator_name, ledger in ledgers.items():
        _validate_allocator_ledger(ledger, allocator_name=allocator_name)
        overlap = (
            ledger.index
            if overlap is None
            else overlap.intersection(ledger.index).sort_values()
        )

    if overlap is None or len(overlap) < 2:
        raise ConstellationRunnerError("Allocator ledgers do not overlap enough")
    return {
        allocator_name: ledger.loc[overlap].copy()
        for allocator_name, ledger in ledgers.items()
    }


def build_equal_weight_constellation(
    ledgers: dict[str, pd.DataFrame],
    *,
    initial_value: float,
) -> pd.DataFrame:
    """Build an equal-weight daily rebalanced portfolio from allocator returns."""
    aligned = align_allocator_ledgers(ledgers)
    allocator_names = list(aligned)
    weight = 1.0 / len(allocator_names)
    returns = pd.DataFrame(
        {
            allocator_name: ledger["daily_return"].astype(float)
            for allocator_name, ledger in aligned.items()
        }
    )
    daily_return = returns.mean(axis=1)
    daily_return.iloc[0] = 0.0
    portfolio_value = initial_value * (1.0 + daily_return).cumprod()

    data: dict[str, pd.Series | float] = {
        "portfolio_value": portfolio_value,
        "daily_return": daily_return,
        "turnover": 0.0,
    }
    for allocator_name in allocator_names:
        normalized_name = allocator_name.lower()
        data[f"{normalized_name}_weight"] = weight
        data[f"{normalized_name}_value"] = portfolio_value * weight

    return pd.DataFrame(data, index=pd.DatetimeIndex(daily_return.index, name="date"))


def build_weighted_constellation(
    ledgers: dict[str, pd.DataFrame],
    *,
    allocator_weights: dict[str, float],
    allocator_roles: dict[str, str | None] | None = None,
    initial_value: float,
) -> pd.DataFrame:
    """Build a daily rebalanced constellation from static allocator weights."""
    aligned = align_allocator_ledgers(ledgers)
    _validate_allocator_weights(aligned, allocator_weights)
    roles = allocator_roles or {allocator_name: None for allocator_name in aligned}
    returns = pd.DataFrame(
        {
            allocator_name: ledger["daily_return"].astype(float)
            for allocator_name, ledger in aligned.items()
        }
    )
    daily_return = sum(
        returns[allocator_name] * allocator_weights[allocator_name]
        for allocator_name in aligned
    )
    daily_return.iloc[0] = 0.0
    portfolio_value = initial_value * (1.0 + daily_return).cumprod()

    data: dict[str, pd.Series | float] = {
        "portfolio_value": portfolio_value,
        "daily_return": daily_return,
        "turnover": 0.0,
    }
    for allocator_name in aligned:
        normalized_name = allocator_name.lower()
        weight = allocator_weights[allocator_name]
        contribution = returns[allocator_name] * weight
        data[f"{normalized_name}_weight"] = weight
        data[f"{normalized_name}_value"] = portfolio_value * weight
        data[f"{normalized_name}_return_contribution"] = contribution

    for role in ROLE_NAMES:
        role_allocators = [
            allocator_name
            for allocator_name in aligned
            if roles.get(allocator_name) == role
        ]
        role_weight = sum(allocator_weights[name] for name in role_allocators)
        role_contribution = (
            sum(returns[name] * allocator_weights[name] for name in role_allocators)
            if role_allocators
            else pd.Series(0.0, index=daily_return.index)
        )
        data[f"{role}_weight"] = role_weight
        data[f"{role}_return_contribution"] = role_contribution

    return pd.DataFrame(data, index=pd.DatetimeIndex(daily_return.index, name="date"))


def allocator_weights_from_roles(
    *,
    allocator_names: list[str],
    allocator_roles: dict[str, str | None],
    role_weights: dict[str, float] | None,
) -> dict[str, float]:
    """Resolve allocator weights from optional static role allocations."""
    if role_weights is None:
        equal_weight = 1.0 / len(allocator_names)
        return {allocator_name: equal_weight for allocator_name in allocator_names}

    normalized_roles = normalize_role_weights(role_weights)
    result: dict[str, float] = {}
    for role, role_weight in normalized_roles.items():
        role_allocators = [
            allocator_name
            for allocator_name in allocator_names
            if allocator_roles.get(allocator_name) == role
        ]
        if role_weight > 0.0 and not role_allocators:
            raise ConstellationRunnerError(f"No allocators assigned to role {role}")
        if role_allocators:
            allocator_weight = role_weight / len(role_allocators)
            result.update(
                {allocator_name: allocator_weight for allocator_name in role_allocators}
            )

    missing = [name for name in allocator_names if name not in result]
    if missing:
        raise ConstellationRunnerError(
            f"Allocators missing roles for role-weighted construction: {missing}"
        )
    return result


def normalize_role_weights(role_weights: dict[str, float]) -> dict[str, float]:
    """Normalize supplied static role weights to sum to one."""
    unknown = sorted(set(role_weights) - set(ROLE_NAMES))
    if unknown:
        raise ConstellationRunnerError(f"Unknown role weight fields: {unknown}")
    normalized = {role: float(role_weights.get(role, 0.0)) for role in ROLE_NAMES}
    if any(pd.isna(value) or value < 0.0 for value in normalized.values()):
        raise ConstellationRunnerError("Role weights must be non-negative numbers")
    total = sum(normalized.values())
    if total <= 0.0:
        raise ConstellationRunnerError("At least one role weight must be positive")
    return {role: value / total for role, value in normalized.items()}


def contribution_comparison(
    ledgers: dict[str, pd.DataFrame],
    *,
    allocator_weights: dict[str, float],
    allocator_roles: dict[str, str | None],
) -> pd.DataFrame:
    """Summarize static weights and arithmetic return contribution."""
    aligned = align_allocator_ledgers(ledgers)
    returns = pd.DataFrame(
        {
            allocator_name: ledger["daily_return"].astype(float)
            for allocator_name, ledger in aligned.items()
        }
    )
    rows: list[dict[str, Any]] = []
    for role in ROLE_NAMES:
        role_allocators = [
            name for name in aligned if allocator_roles.get(name) == role
        ]
        rows.append(
            {
                "row_type": "role",
                "name": role,
                "role": role,
                "effective_weight": sum(
                    allocator_weights[name] for name in role_allocators
                ),
                "total_return_contribution": float(
                    sum(
                        (returns[name] * allocator_weights[name]).sum()
                        for name in role_allocators
                    )
                ),
            }
        )
    for allocator_name in aligned:
        rows.append(
            {
                "row_type": "allocator",
                "name": allocator_name,
                "role": allocator_roles.get(allocator_name) or "unassigned",
                "effective_weight": allocator_weights[allocator_name],
                "total_return_contribution": float(
                    (returns[allocator_name] * allocator_weights[allocator_name]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _validate_allocator_weights(
    ledgers: dict[str, pd.DataFrame],
    allocator_weights: dict[str, float],
) -> None:
    missing = sorted(set(ledgers) - set(allocator_weights))
    extra = sorted(set(allocator_weights) - set(ledgers))
    if missing or extra:
        raise ConstellationRunnerError(
            f"Allocator weights mismatch missing={missing} extra={extra}"
        )
    if any(pd.isna(weight) or weight < 0.0 for weight in allocator_weights.values()):
        raise ConstellationRunnerError("Allocator weights must be non-negative")
    if abs(sum(allocator_weights.values()) - 1.0) > 1e-9:
        raise ConstellationRunnerError("Allocator weights must sum to 1.00")


def _read_allocator_ledger(path: Path, *, allocator_name: str) -> pd.DataFrame:
    if not path.exists():
        raise ConstellationRunnerError(
            f"Missing portfolio ledger for {allocator_name}: {path}"
        )
    ledger = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    _validate_allocator_ledger(ledger, allocator_name=allocator_name)
    return ledger


def _validate_allocator_ledger(
    ledger: pd.DataFrame,
    *,
    allocator_name: str,
) -> None:
    if ledger.empty:
        raise ConstellationRunnerError(f"{allocator_name} ledger is empty")
    if not isinstance(ledger.index, pd.DatetimeIndex):
        raise ConstellationRunnerError(f"{allocator_name} ledger needs DatetimeIndex")
    if not ledger.index.is_monotonic_increasing:
        raise ConstellationRunnerError(f"{allocator_name} ledger is unsorted")
    if ledger.index.has_duplicates:
        raise ConstellationRunnerError(f"{allocator_name} ledger has duplicates")
    missing = sorted({"portfolio_value", "daily_return"} - set(ledger.columns))
    if missing:
        raise ConstellationRunnerError(
            f"{allocator_name} ledger missing columns: {missing}"
        )
    if ledger["portfolio_value"].isna().any() or ledger["daily_return"].isna().any():
        raise ConstellationRunnerError(f"{allocator_name} ledger contains NaN values")


def _average_pairwise_correlation(
    ledgers: dict[str, pd.DataFrame],
) -> float | None:
    returns = pd.DataFrame(
        {
            allocator_name: ledger["daily_return"].astype(float)
            for allocator_name, ledger in ledgers.items()
        }
    )
    if len(returns.columns) < 2:
        return None
    correlations: list[float] = []
    matrix = returns.corr()
    for left_index, left_name in enumerate(returns.columns):
        for right_name in returns.columns[left_index + 1 :]:
            value = matrix.loc[left_name, right_name]
            if not pd.isna(value):
                correlations.append(float(value))
    if not correlations:
        return None
    return float(sum(correlations) / len(correlations))


def _write_constellation_outputs(
    *,
    output_dir: Path,
    constellation: pd.DataFrame,
    metrics: dict[str, float | None],
    allocator_names: list[str],
    allocator_weights: dict[str, float],
    allocator_roles: dict[str, str | None],
    role_weights: dict[str, float] | None,
    comparison: pd.DataFrame,
) -> None:
    constellation.to_csv(output_dir / "constellation_ledger.csv", index_label="date")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=False)
    comparison.to_csv(output_dir / "benchmark_comparison.csv", index=False)
    _write_report(
        output_dir / "constellation_report.md",
        metrics=metrics,
        allocator_names=allocator_names,
        constellation=constellation,
        allocator_weights=allocator_weights,
        allocator_roles=allocator_roles,
        role_weights=role_weights,
        comparison=comparison,
    )
    _line_chart(
        constellation["portfolio_value"],
        output_dir / "equity_curve.png",
        title="Constellation Equity Curve",
        ylabel="Portfolio Value",
    )
    drawdown = (
        constellation["portfolio_value"] / constellation["portfolio_value"].cummax()
        - 1.0
    )
    _line_chart(
        drawdown,
        output_dir / "drawdown_curve.png",
        title="Constellation Drawdown",
        ylabel="Drawdown",
    )


def _write_report(
    output_path: Path,
    *,
    metrics: dict[str, float | None],
    allocator_names: list[str],
    constellation: pd.DataFrame,
    allocator_weights: dict[str, float],
    allocator_roles: dict[str, str | None],
    role_weights: dict[str, float] | None,
    comparison: pd.DataFrame,
) -> None:
    active_role_weights = (
        normalize_role_weights(role_weights) if role_weights is not None else None
    )
    lines = [
        "# Constellation Portfolio Report",
        "",
        "This report combines existing allocator ledgers with static weights.",
        "It is research infrastructure, not optimization.",
        "",
        "## Allocators",
        "",
        "\n".join(
            "- "
            f"{allocator_name}: {allocator_roles.get(allocator_name) or 'unassigned'} "
            f"weight {_format_pct(allocator_weights[allocator_name])}"
            for allocator_name in allocator_names
        ),
        "",
        "## Role Allocations",
        "",
        _role_allocation_lines(active_role_weights),
        "",
        "## Contribution Summary",
        "",
        comparison.to_markdown(index=False),
        "",
        "## Date Range",
        "",
        f"- Start: {constellation.index[0].date()}",
        f"- End: {constellation.index[-1].date()}",
        "",
        "## Metrics",
        "",
        f"- Total return: {_format_pct(metrics.get('total_return'))}",
        f"- CAGR: {_format_pct(metrics.get('cagr'))}",
        f"- Max drawdown: {_format_pct(metrics.get('max_drawdown'))}",
        f"- Volatility: {_format_pct(metrics.get('volatility'))}",
        f"- Sharpe: {_format_number(metrics.get('sharpe_ratio'))}",
        f"- Sortino: {_format_number(metrics.get('sortino_ratio'))}",
        f"- Ulcer index: {_format_number(metrics.get('ulcer_index'))}",
        f"- Time underwater: {_format_pct(metrics.get('time_underwater_pct'))}",
        "- Average pairwise allocator correlation: "
        f"{_format_number(metrics.get('allocator_average_pairwise_correlation'))}",
        "",
        "## Construction",
        "",
        "The portfolio uses daily target-weight accounting with static allocator "
        "weights. When role weights are supplied, allocators are equally weighted "
        "inside each role. No dynamic weighting, optimizer behavior, volatility "
        "targeting, risk parity, leverage, ML, or parameter search is included.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _role_allocation_lines(role_weights: dict[str, float] | None) -> str:
    if role_weights is None:
        return "- Equal-weight fallback; no role weights supplied."
    return "\n".join(
        f"- {role}: {_format_pct(role_weights.get(role, 0.0))}" for role in ROLE_NAMES
    )


def _line_chart(
    series: pd.Series,
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(series.index, series)
    axis.set_title(title)
    axis.set_xlabel("Date")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _format_number(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.4f}"


def _format_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:,.2f}%"


def _default_allocator_names() -> list[str]:
    return [
        load_allocator_config(name).allocator_name
        for name in registered_allocators()
    ]


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allocators",
        nargs="*",
        default=None,
        help="Allocator names to combine. Defaults to all registered allocators.",
    )
    parser.add_argument("--output-root", "--output_root", default="outputs")
    parser.add_argument("--output-dir", "--output_dir", default=None)
    parser.add_argument("--initial-value", type=float, default=100_000.00)
    parser.add_argument("--return-engine-weight", type=float, default=None)
    parser.add_argument("--diversifier-weight", type=float, default=None)
    parser.add_argument("--stabilizer-weight", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_constellation(
        args.allocators or _default_allocator_names(),
        output_root=Path(args.output_root),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        initial_value=args.initial_value,
        role_weights=_role_weights_from_args(args),
    )


def _role_weights_from_args(args: argparse.Namespace) -> dict[str, float] | None:
    values = {
        "return_engine": args.return_engine_weight,
        "diversifier": args.diversifier_weight,
        "stabilizer": args.stabilizer_weight,
    }
    if all(value is None for value in values.values()):
        return None
    return {
        role: 0.0 if value is None else float(value)
        for role, value in values.items()
    }


if __name__ == "__main__":
    main()
