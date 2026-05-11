# Sentinel Constellation Research Lock

Status date: 2026-05-10

This document freezes the current staged participation and return-engine
defense research conclusion before adding more complexity. It does not change
production logic, allocator configs, or portfolio construction. Prior research
harnesses remain available for inspection and reproduction.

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
return_engine_conservative_recovery
```

This candidate preserves the `recovery_quality_combined` behavior for
diversifiers and the stabilizer, while applying a conservative recovery scale
only to the return engine:

```text
return_engine recovery_high: 50% instead of 75%
return_engine recovery_low: 25% instead of 50%
return_engine strong_trend: 100%
```

The preferred interpretation remains robustness-first: keep quality-filtered
recovery participation, but reduce return-engine recovery damage because
`USD_UUP` is both the dominant recovery contributor and dominant drawdown
source.

## Research Summary

Metrics below are from the current local comparison outputs and should be read
as research diagnostics, not live trading claims.

| Structure | CAGR | Max Drawdown | Sharpe | Sortino | Research Status |
| --- | ---: | ---: | ---: | ---: | --- |
| binary_price_only | 15.48% | -31.07% | 0.710 | 0.961 | Superseded; too binary and lower return quality |
| staged_progressive_recovery | 16.08% | -35.13% | 0.726 | 0.996 | Superseded by quality-filtered recovery |
| recovery_quality_combined | 16.55% | -32.20% | 0.745 | 1.017 | Superseded by conservative return-engine recovery |
| return_engine_conservative_recovery | 16.62% | -31.21% | 0.748 | 1.018 | Current preferred robustness-first frontier |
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

## Why Recovery Quality Combined Was Superseded

`recovery_quality_combined` remains the foundation of the current frontier, but
failure decomposition showed the return engine was both the largest source of
recovery contribution and the largest source of drawdown contribution. The
return-engine defensive comparison then showed that conservative return-engine
recovery improved the robustness profile without reducing major-rally capture:

```text
recovery_quality_combined CAGR: 16.55%
return_engine_conservative_recovery CAGR: 16.62%
recovery_quality_combined max drawdown: -32.20%
return_engine_conservative_recovery max drawdown: -31.21%
recovery_quality_combined failed recovery cost: -6.23%
return_engine_conservative_recovery failed recovery cost: -5.84%
```

This is a clean structural improvement: it keeps the same static role weights
and keeps diversifiers/stabilizer on the quality-filtered frontier, while
reducing return-engine recovery exposure during the most failure-prone state.

## Why Hard Brakes, Cooldowns, and Drawdown Brakes Were Rejected

The hard brake variants did not improve the frontier cleanly:

```text
return_engine_failed_recovery_brake: no active improvement versus baseline
return_engine_drawdown_brake: lower CAGR, weaker Sharpe/Sortino, no drawdown improvement
return_engine_two_step_defense: lower CAGR, no drawdown improvement
return_engine_recovery_cooldown: materially weaker CAGR and worse drawdown
```

Those structures either triggered too rarely, suppressed valid return-engine
participation, or added defensive persistence after the useful recovery window
had passed. They remain preserved as research harness outputs, but they are not
the current frontier.

## Known Limitations

The current preferred candidate is not a finished system:

- CAGR remains below the long-term 20% target.
- Max drawdown remains slightly above the desired sub-30% target.
- Time underwater remains high, around 94% in the current comparison window.
- Rally capture still needs improvement.

These limitations should guide the next research phase. They should not be
used as a license to add optimizer behavior, dynamic weights, leverage, ML,
broker logic, or unbounded feature complexity.

## Locked Conclusion

The next Sentinel Constellation research phase should start from
`return_engine_conservative_recovery`.

Prior harnesses should remain in the repository for reproducibility and
comparison, but the current frontier is conservative return-engine recovery on
top of quality-filtered recovery participation, not persistence, hard brakes,
cooldowns, drawdown brakes, or aggressive role-specific recovery.
