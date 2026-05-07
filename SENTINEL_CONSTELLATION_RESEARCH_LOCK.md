# Sentinel Constellation Research Lock

Status date: 2026-05-07

This document freezes the current staged participation research conclusion
before adding more complexity. It does not change production logic, allocator
configs, or portfolio construction. Prior research harnesses remain available
for inspection and reproduction.

## Active Allocator Stack

The current active constellation stack is:

```text
URA_SGOV
MOO_SGOV
USD_UUP
EEM_UUP
BDRY_SGOV
FXA_FXY
```

`PSCE_SGOV` remains in the research bench but is excluded from the active stack
because it is currently considered correlation-redundant with other commodity
and energy-sensitive sleeves.

## Static Role Weights

The active role map remains:

```text
return_engine: USD_UUP
diversifier: URA_SGOV, MOO_SGOV, BDRY_SGOV, FXA_FXY
stabilizer: EEM_UUP
```

The active static role allocation remains:

```text
return_engine = 40%
diversifier = 50%
stabilizer = 10%
```

Allocators remain equally weighted within each role. No optimizer, dynamic
weighting, leverage, or parameter search is part of this lock.

## Current Preferred Candidate

The current Sentinel Constellation research frontier is:

```text
recovery_quality_combined
```

This candidate preserves staged progressive recovery, but only allows recovery
exposure when all of the following quality filters pass:

```text
20-day return > 0%
10-day return > -3%
current drawdown from 60-day high > -15%
```

The preferred interpretation is robustness-first: accept a modest reduction in
major-rally capture in exchange for better drawdown behavior, better Sharpe and
Sortino, and reduced failed-recovery exposure.

## Research Summary

Metrics below are from the current local comparison outputs and should be read
as research diagnostics, not live trading claims.

| Structure | CAGR | Max Drawdown | Sharpe | Sortino | Research Status |
| --- | ---: | ---: | ---: | ---: | --- |
| binary_price_only | 15.48% | -31.07% | 0.710 | 0.961 | Superseded; too binary and lower return quality |
| staged_progressive_recovery | 16.08% | -35.13% | 0.726 | 0.996 | Superseded by quality-filtered recovery |
| recovery_quality_combined | 16.55% | -32.20% | 0.745 | 1.017 | Current preferred robustness-first frontier |
| return_engine_aggressive_recovery / asymmetric_role_recovery | 16.96% | -34.15% | 0.757 | 1.036 | Deferred; better return metrics but drawdown cost is too high |

## Why Staged Progressive Recovery Was Superseded

`staged_progressive_recovery` established that partial recovery participation
can help compared with a purely binary structure. However, it still accepted
too many weak rebounds. The later `recovery_quality_combined` filter retained
the useful recovery participation concept while improving max drawdown,
Sharpe, Sortino, and failed-recovery cost.

## Why Recovery Persistence Was Rejected

Recovery persistence tested whether partial recovery exposure should be held
after the recovery trigger faded. The result was not attractive:

```text
recovery_persistence_3 CAGR: 15.66%, max drawdown: -35.88%
recovery_persistence_5 CAGR: 15.65%, max drawdown: -35.88%
recovery_decay CAGR: 15.77%, max drawdown: -35.64%
recovery_hysteresis CAGR: 15.87%, max drawdown: -35.88%
```

Persistence added sticky exposure during poor rebounds. It did not improve the
participation/drawdown tradeoff versus the staged progressive baseline, and it
performed worse than quality filtering. The conclusion is simple: do not hold
weak recoveries longer.

## Why Role-Specific Aggressive Recovery Is Deferred

`return_engine_aggressive_recovery` and `asymmetric_role_recovery` improved
CAGR and Sharpe:

```text
CAGR: 16.96%
Sharpe: 0.757
Sortino: 1.036
```

But they increased max drawdown to roughly `-34.15%`, compared with
`-32.20%` for `recovery_quality_combined`. That tradeoff conflicts with the
current robustness-first research posture. Role-specific recovery remains a
deferred idea, not the active frontier.

## Known Limitations

The current preferred candidate is not a finished system:

- CAGR remains below the long-term 20% target.
- Max drawdown remains above the desired sub-30% target.
- Time underwater remains high, around 94% in the current comparison window.
- Rally capture still needs improvement.

These limitations should guide the next research phase. They should not be
used as a license to add optimizer behavior, dynamic weights, leverage, ML,
broker logic, or unbounded feature complexity.

## Locked Conclusion

The next Sentinel Constellation research phase should start from
`recovery_quality_combined`.

Prior harnesses should remain in the repository for reproducibility and
comparison, but the current frontier is quality-filtered recovery participation,
not persistence and not aggressive role-specific recovery.
