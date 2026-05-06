# Sentinel Constellation

Sentinel Constellation is an early-stage Python project scaffold for a modular
macro-cycle ETF allocator framework.

This repository currently contains only package structure, development tooling,
configuration scaffolding, and placeholder modules. It intentionally does not
implement trading logic, live execution, optimization, machine learning, broker
integrations, dashboards, or multi-allocator orchestration.

## Development Setup

Requires Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run Checks

```powershell
pytest
ruff check .
ruff format .
```

## Implementation Path

Start incrementally by defining stable interfaces before adding behavior:

1. Data loading contracts in `src/sentinel_constellation/data/`.
2. Indicator calculations in `src/sentinel_constellation/indicators/`.
3. Signal generation in `src/sentinel_constellation/signals/`.
4. Exposure and pacing rules in `src/sentinel_constellation/exposure/` and
   `src/sentinel_constellation/pacing/`.
5. Portfolio accounting, metrics, and validation last.

Keep each layer testable in isolation and avoid coupling early modules to broker
APIs or live trading concerns.
