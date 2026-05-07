"""Allocator configuration registry for Sentinel Constellation research runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DIR = Path("allocator_configs")
SUPPORTED_SIGNAL_STRUCTURES = frozenset(
    {
        "current_baseline",
        "trend_only",
        "trend_no_neutral",
        "slope_only",
        "recovery_filter",
    }
)


class AllocatorRegistryError(RuntimeError):
    """Raised when allocator configuration cannot be loaded or validated."""


@dataclass(frozen=True, slots=True)
class AllocatorConfig:
    """Static allocator definition used by the generic orchestration runner."""

    allocator_name: str
    risk_on_ticker: str
    risk_off_ticker: str
    signal_structure: str
    pacing_parameters: dict[str, float]
    start_date: str | None
    benchmark_definitions: tuple[str, ...]

    @property
    def max_step(self) -> float:
        """Return the configured pacing max step."""
        return float(self.pacing_parameters.get("max_step", 0.10))


def load_allocator_config(
    name_or_path: str | Path,
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
) -> AllocatorConfig:
    """Load one allocator config by registered name or JSON path."""
    path = _resolve_config_path(name_or_path, config_dir=config_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AllocatorRegistryError(f"Allocator config not found: {path}") from exc
    except json.JSONDecodeError as exc:
        msg = f"Allocator config is not valid JSON: {path}"
        raise AllocatorRegistryError(msg) from exc

    if not isinstance(raw, dict):
        raise AllocatorRegistryError(f"Allocator config must be a JSON object: {path}")
    return _config_from_mapping(raw, source=path)


def registered_allocators(config_dir: Path = DEFAULT_CONFIG_DIR) -> dict[str, Path]:
    """Return available allocator config names and paths."""
    if not config_dir.exists():
        msg = f"Missing allocator config directory: {config_dir}"
        raise AllocatorRegistryError(msg)
    configs = {
        path.stem: path
        for path in sorted(config_dir.glob("*.json"))
        if path.is_file()
    }
    if not configs:
        raise AllocatorRegistryError(f"No allocator configs found in {config_dir}")
    return configs


def _resolve_config_path(name_or_path: str | Path, *, config_dir: Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.suffix:
        return candidate
    return config_dir / f"{candidate.name}.json"


def _config_from_mapping(raw: dict[str, Any], *, source: Path) -> AllocatorConfig:
    required = {
        "allocator_name",
        "risk_on_ticker",
        "risk_off_ticker",
        "signal_structure",
        "pacing_parameters",
        "start_date",
        "benchmark_definitions",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise AllocatorRegistryError(f"{source} missing required fields: {missing}")

    allocator_name = _required_string(raw, "allocator_name", source=source)
    signal_structure = _required_string(raw, "signal_structure", source=source)
    if signal_structure not in SUPPORTED_SIGNAL_STRUCTURES:
        raise AllocatorRegistryError(
            f"{source} uses unsupported signal_structure: {signal_structure}"
        )

    pacing_parameters = raw["pacing_parameters"]
    if not isinstance(pacing_parameters, dict):
        raise AllocatorRegistryError(f"{source} pacing_parameters must be an object")
    max_step = float(pacing_parameters.get("max_step", 0.10))
    if max_step <= 0.0 or max_step > 1.0:
        raise AllocatorRegistryError(f"{source} max_step must be in (0.0, 1.0]")

    benchmark_definitions = raw["benchmark_definitions"]
    if not isinstance(benchmark_definitions, list) or not all(
        isinstance(item, str) and item for item in benchmark_definitions
    ):
        raise AllocatorRegistryError(
            f"{source} benchmark_definitions must be a list of strings"
        )

    start_date = raw["start_date"]
    if start_date is not None and not isinstance(start_date, str):
        raise AllocatorRegistryError(f"{source} start_date must be a string or null")

    return AllocatorConfig(
        allocator_name=allocator_name,
        risk_on_ticker=_required_string(raw, "risk_on_ticker", source=source).upper(),
        risk_off_ticker=_required_string(raw, "risk_off_ticker", source=source).upper(),
        signal_structure=signal_structure,
        pacing_parameters={"max_step": max_step},
        start_date=start_date,
        benchmark_definitions=tuple(benchmark_definitions),
    )


def _required_string(raw: dict[str, Any], key: str, *, source: Path) -> str:
    value = raw[key]
    if not isinstance(value, str) or not value:
        raise AllocatorRegistryError(f"{source} {key} must be a non-empty string")
    return value
