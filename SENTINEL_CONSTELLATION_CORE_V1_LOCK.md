# Sentinel Constellation Core V1 Lock

Status date: 2026-05-12

This lock freezes Sentinel Constellation Core for observational paper tracking.
It does not enable live trading, broker connectivity, order routing, optimizer
behavior, parameter sweeps, leverage changes, or Constellation Offensive
blending.

## Locked Frontier

```text
return_engine_conservative_recovery
```

The return engine uses conservative recovery participation:

```text
recovery_high: 50%
recovery_low: 25%
strong_trend: 100%
```

Diversifiers and the stabilizer remain on the quality-filtered recovery
frontier.

## Core Stack

```text
USD_UUP  = return_engine
URA_SGOV = diversifier
MOO_SGOV = diversifier
BDRY_SGOV = diversifier
FXA_FXY = diversifier
EEM_UUP = stabilizer
```

## Static Role Weights

```text
return_engine = 40%
diversifier = 50%
stabilizer = 10%
```

Allocators remain equally weighted inside each role.

## Paper Observation Policy

The Core paper runner writes observational logs only:

```powershell
python run_constellation_core_paper.py
```

Outputs are written under:

```text
logs/constellation_core_paper/
reports/constellation_core_daily_summary.csv
```

Operational QA may block a run from being considered trackable. A blocked run
still writes files so the reason is visible and auditable.

## Operational Statuses

```text
OK_TO_PAPER_TRACK
STALE_DATA_BLOCK
DATA_ALIGNMENT_BLOCK
MISSING_PRICE_BLOCK
REPORT_VALIDATION_ERROR
```

## Prohibited During Core V1 Observation

- No strategy logic changes.
- No allocator config changes.
- No live trading.
- No broker APIs.
- No optimization.
- No parameter sweeps.
- No dynamic weighting.
- No Constellation Offensive blending.

Core V1 is survivability-first. Offensive research remains separate.
