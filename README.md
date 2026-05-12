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

## Data Layer

The current implementation supports daily Yahoo Finance OHLCV downloads for
`URA` and `SGOV` only. Use `YahooFinanceDataLoader.fetch_ohlcv()` to retrieve a
validated `pandas.DataFrame`; cache files are written under `data/cache/`.

Expected dataframe schema:

```text
index: DatetimeIndex named "date", timezone-naive UTC dates, sorted ascending
columns: open, high, low, close, adj_close, volume
dtypes: price columns float64, volume int64
```

The loader owns column normalization, duplicate-date cleanup, deterministic
ordering, validation, logging, and cache reads/writes. Future indicators,
signals, exposure, and portfolio modules should consume this normalized
dataframe directly and should not call `yfinance` themselves.

## Signal Layer

The signal layer consumes normalized market data plus precomputed
indicator-layer outputs. It does not call Yahoo Finance, calculate indicators
from raw price history, or make allocation decisions.

Expected input dataframe:

```text
index: sorted DatetimeIndex with no duplicate timestamps
columns: close, momentum_3m, momentum_6m, sma_200, sma_200_slope, rolling_drawdown
history: at least 200 rows by default
```

Each generated `RegimeSignal` contains:

```text
timestamp
regime_state: bearish | neutral | bullish
momentum_score: -2 through 2
trend_state: downtrend | mixed | uptrend
drawdown_state: normal | elevated | severe
```

Regime definitions are intentionally simple:

```text
bullish: positive 3-month/6-month momentum with price above a rising 200-day SMA
bearish: severe drawdown, or negative momentum confirmed by a non-uptrend
neutral: conflicting or incomplete regime evidence
```

The engine operates row by row on already-computed historical indicator values,
preserves the original timestamps, and avoids using future rows when
classifying any timestamp. Downstream exposure, pacing, execution, portfolio,
and validation modules should consume these signal objects or the generated
signal dataframe; they should not duplicate regime logic.

## Exposure Layer

The exposure layer consumes signal-layer outputs only. It does not call Yahoo
Finance, data loaders, indicator functions, pacing, execution, portfolio, or
backtesting code.

Expected input:

```text
RegimeSignal objects, or a sorted signal dataframe indexed by DatetimeIndex
required fields: regime_state, drawdown_state
```

Base regime mapping:

```text
bearish -> 0.00
neutral -> 0.50
bullish -> 1.00
```

Drawdown caps:

```text
severe -> cap final exposure at 0.25
elevated -> cap final exposure at 0.50
normal -> allow the full regime-based target
```

Each `ExposureTarget` contains:

```text
timestamp
regime_state
raw_target_exposure
drawdown_cap
final_target_exposure
reason
```

Exposure values are always validated to remain between `0.00` and `1.00`.
Downstream pacing modules should consume `final_target_exposure` and decide how
quickly to move toward it. Execution and portfolio modules should remain
further downstream and should not duplicate these mapping rules.

## Pacing Layer

The pacing layer consumes exposure-target outputs only. It does not call Yahoo
Finance, data loaders, indicators, the signal engine, execution, portfolio, or
backtesting code.

Expected input:

```text
ExposureTarget objects, or a sorted exposure dataframe indexed by DatetimeIndex
required field: final_target_exposure
```

Max-step behavior:

```text
default max_step: 0.10
target above prior execution exposure -> increase by at most max_step
target below prior execution exposure -> decrease by at most max_step
target within max_step -> move directly to target
```

Emergency override:

```text
default emergency_de_risk: False
if emergency_de_risk=True and final_target_exposure is 0.00, move directly to 0.00
```

Each `PacingTarget` contains:

```text
timestamp
prior_execution_exposure
final_target_exposure
execution_target_exposure
max_step
pacing_action
reason
```

Paced exposure values are validated to remain between `0.00` and `1.00`.
Downstream execution planning should consume `execution_target_exposure`.
Portfolio accounting should remain downstream of execution and should not
duplicate pacing rules.

## Execution Planning Layer

The execution planning layer consumes pacing-layer outputs plus normalized
OHLCV data for the risk-on and risk-off assets. It does not call Yahoo Finance,
data loaders, indicators, signal generation, exposure targeting, portfolio
accounting, or backtesting code.

Expected input:

```text
risk-on OHLCV dataframe: normalized schema with an open column
risk-off OHLCV dataframe: normalized schema with an open column
pacing dataframe: sorted DatetimeIndex with execution_target_exposure
```

Timing rule:

```text
decision at timestamp T -> planned execution at timestamp T+1 next bar open
same-bar execution is never allowed
drop the final decision row when no next bar is available
```

Each `ExecutionPlan` contains:

```text
decision_timestamp
execution_timestamp
risk_on_open
risk_off_open
execution_target_exposure
risk_off_target_exposure
action
```

`risk_off_target_exposure` is always `1.00 - execution_target_exposure`.
Downstream portfolio accounting should consume execution plans and decide how
to model fills, shares, cash, and equity. Those concerns intentionally remain
outside this layer.

## Portfolio Accounting Layer

The portfolio accounting layer consumes execution-plan outputs plus normalized
close prices for the risk-on and risk-off assets. It does not call Yahoo
Finance, data loaders, indicators, signal generation, exposure targeting,
pacing, execution planning, metrics, backtesting orchestration, or live trading
code.

Expected input:

```text
risk-on OHLCV dataframe: sorted DatetimeIndex with close
risk-off OHLCV dataframe: sorted DatetimeIndex with close
execution plan dataframe: execution_timestamp, execution_target_exposure, risk_off_target_exposure
```

Target-weight accounting assumptions:

```text
default initial_cash: 100000.00
initial weights: 0.00 risk-on, 1.00 risk-off
weight changes apply only on execution_timestamp
weights carry forward between execution dates
daily returns use close-to-close asset returns and current target weights
turnover is absolute change in risk-on weight on execution dates
```

Each `PortfolioSnapshot` contains:

```text
date
portfolio_value
risk_on_weight
risk_off_weight
risk_on_value
risk_off_value
daily_return
turnover
```

Limitations are explicit: no share sizing, commissions, slippage, taxes, cash
drag, trade-fill modeling, broker simulation, or metrics calculations.
Downstream metrics modules should consume the portfolio ledger and calculate
CAGR, drawdown, Sharpe, and related statistics separately.

## Metrics Layer

The metrics layer consumes portfolio ledger outputs only. It does not call data
loaders, indicators, signals, exposure targeting, pacing, execution planning,
portfolio accounting, backtesting orchestration, optimization, plotting, or
live trading code.

Expected input:

```text
portfolio ledger dataframe with a DatetimeIndex or date column
required fields: portfolio_value, daily_return, turnover
minimum rows: 2
```

Assumptions:

```text
annualization factor: 252
default risk_free_rate: 0.00
portfolio values must be positive
daily returns and turnover must be populated
```

Metric definitions:

```text
total_return: final portfolio value / initial portfolio value - 1
CAGR: annualized total return over elapsed calendar days
max_drawdown: minimum portfolio value / prior peak - 1
volatility: sample daily return standard deviation * sqrt(252)
Sharpe ratio: annualized mean excess return / annualized volatility
Sortino ratio: annualized mean excess return / annualized downside deviation
ulcer index: sqrt(mean(drawdown squared))
total_turnover: sum of daily turnover
average_daily_turnover: mean daily turnover
time_underwater_pct: share of days below prior portfolio peaks
best_day: maximum daily return
worst_day: minimum daily return
```

Downstream validation, reporting, or research modules should consume the typed
`PortfolioMetrics` object or the one-row metrics dataframe. Metrics remain
separate from accounting so performance reporting does not hide trading or
portfolio assumptions.

## URA/SGOV Backtest Runner

The first end-to-end runner lives at `run_ura_sgov_backtest.py`. It orchestrates
the existing single-purpose layers for one transparent URA risk-on / SGOV
risk-off workflow.

Run it from the repository root:

```powershell
python run_ura_sgov_backtest.py --start-date 2015-01-01 --end-date 2024-12-31 --initial-cash 100000 --max-step 0.10
```

Pipeline architecture:

```text
Yahoo Finance data loader
-> indicator columns required by the signal contract
-> signal engine
-> exposure engine
-> pacing engine
-> execution planner
-> portfolio tracker
-> metrics engine
```

Outputs are written under `outputs/`:

```text
metrics.json
portfolio_ledger.csv
execution_plan.csv
signal_frame.csv
exposure_frame.csv
pacing_frame.csv
equity_curve.png
```

The runner validates non-empty inputs, overlapping date ranges, minimum
lookback history, and sorted duplicate-free timestamps at each pipeline stage.
Execution still follows the next-bar-open rule, so decisions never execute on
the same bar.

When `--start-date` is supplied, cached data is still filtered by the runner
before indicators are calculated. If SGOV starts later than the requested date,
the runner logs a warning and uses the first overlapping URA/SGOV date. Because
the current indicators require a 200-day warmup, the first signal appears only
after that effective start has enough lookback history.

Current limitations:

```text
single URA/SGOV workflow only
no parameter search
no optimizer behavior
no multi-allocator orchestration
no share sizing, cash drag, commissions, slippage, taxes, or broker fills
no live trading or broker APIs
plotting is limited to a simple matplotlib equity curve
```

## Behavioral Validation Report

After running the URA/SGOV backtest, generate a behavioral inspection report:

```powershell
python analyze_ura_sgov_outputs.py --output-dir outputs
```

The script reads existing backtest artifacts and writes:

```text
outputs/validation_report.md
outputs/exposure_history.png
outputs/drawdown_curve.png
outputs/turnover_history.png
outputs/regime_distribution.png
```

The report summarizes date range, ending value, total return, drawdown, Sharpe,
Sortino, turnover, exposure behavior, regime distribution, worst daily returns,
highest turnover days, and the largest drawdown period.

This is behavioral inspection, not optimization. It is meant to catch silent
strategy problems such as invalid exposure, same-bar execution, broken weight
sums, duplicate timestamps, and missing portfolio values before any tuning is
considered.

## Signal Diagnostics

Generate a signal behavior diagnostics report after a backtest has written its
outputs:

```powershell
python analyze_signal_behavior.py --output-dir outputs
```

The script reads existing output files and writes:

```text
outputs/signal_diagnostics.md
outputs/regime_timeline.png
outputs/exposure_timeline.png
outputs/rolling_sharpe.png
outputs/rolling_drawdown.png
```

The diagnostics summarize forward 5-day, 20-day, and 60-day returns by regime,
win rate by regime, exposure-adjusted return contribution, average holding
duration, regime and exposure transition matrices, bearish-to-bullish timing,
and fully risk-off time before re-entry.

Use this to understand structural behavior before changing logic. It can reveal
weak regimes, excessive transitions, delayed re-entry, or exposure patterns that
deserve review. It is not an optimizer, and the results should not be used for
parameter tuning without out-of-sample validation.

## Signal Variant Comparison

Run fixed signal-structure comparisons without changing the baseline signal
engine:

```powershell
python run_signal_variant_comparison.py --start-date 2021-01-01 --end-date 2024-12-31 --initial-cash 100000 --max-step 0.10
```

The harness compares these explicitly coded variants:

```text
current_baseline
trend_only
trend_no_neutral
slope_only
recovery_filter
```

Each variant writes outputs under:

```text
outputs/variant_comparison/<variant_name>/
```

The aggregate files are:

```text
outputs/variant_comparison/summary.csv
outputs/variant_comparison/equity_curve_comparison.png
```

Use this as diagnostic comparison of structural ideas, not optimization. A
better-looking variant is a hypothesis to inspect, not a tuned answer. Avoid
selecting rules purely from this in-sample comparison without separate
out-of-sample validation.

## Variant Benchmark Comparison

After running signal variant comparison, compare each variant against simple
URA/SGOV benchmarks:

```powershell
python analyze_variant_benchmarks.py --output-dir outputs/variant_comparison
```

The report reads existing variant outputs and writes:

```text
outputs/variant_comparison/benchmark_comparison.csv
outputs/variant_comparison/benchmark_report.md
outputs/variant_comparison/benchmark_equity_curves.png
```

Benchmarks:

```text
buy-and-hold URA
buy-and-hold SGOV
static 50/50 URA/SGOV
static 60/40 URA/SGOV
```

Use this to inspect whether a variant adds value over simply holding URA, and
whether it reduces drawdown enough to justify lower return or added turnover.
This is diagnostic reporting, not optimization; do not tune rules to beat these
benchmarks without separate validation.

## MOO/SGOV Prototype

The first additional allocator prototype uses `MOO` as risk-on and `SGOV` as
risk-off. It uses the same fixed trend-no-neutral structure:

```text
bullish: close > 200-day SMA and 200-day SMA slope > 0
bearish/risk-off: otherwise
```

Run it from the repository root:

```powershell
python run_moo_sgov_backtest.py --start-date 2021-01-01 --end-date 2024-12-31 --initial-cash 100000 --max-step 0.10
```

Outputs are written under `outputs/moo_sgov/`:

```text
metrics.json
portfolio_ledger.csv
execution_plan.csv
signal_frame.csv
exposure_frame.csv
pacing_frame.csv
equity_curve.png
validation_report.md
signal_diagnostics.md
benchmark_report.md
benchmark_comparison.csv
benchmark_equity_curves.png
```

You can regenerate reports from existing outputs without rerunning the backtest:

```powershell
python analyze_moo_sgov_outputs.py --output-dir outputs/moo_sgov
```

Benchmarks are buy-and-hold MOO, buy-and-hold SGOV, static 50/50 MOO/SGOV, and
static 60/40 MOO/SGOV. This prototype is diagnostic only: no optimization, ML,
new indicators, live trading, broker APIs, or multi-allocator orchestration are
included.

## Walk-Forward Validation

Run fixed signal variants across rolling historical windows:

```powershell
python run_walkforward_validation.py --start-date 2018-01-01 --end-date 2024-12-31 --initial-cash 100000 --max-step 0.10
```

The harness uses two-year train windows followed by one-year test windows.
Train windows are included only for chronological realism and future
extensibility. No parameters are tuned, optimized, selected, or searched from
the train windows.

Outputs are written under:

```text
outputs/walkforward/
```

Aggregate files:

```text
walkforward_summary.csv
rolling_metrics.csv
variant_stability.csv
walkforward_equity_curves.png
```

Use this to compare structural consistency across time: average Sharpe, Sharpe
stability, drawdown consistency, positive-period percentage, and worst-window
performance. Treat strong results as robustness evidence to investigate, not as
permission to tune rules to the historical sample.

## Two-Allocator Constellation Prototype

The first portfolio-level constellation test combines two existing allocator
ledgers:

```text
50% URA/SGOV trend_no_neutral allocator
50% MOO/SGOV allocator
```

Run it only after those allocator outputs already exist:

```powershell
python run_constellation_two_allocator.py --ura-ledger outputs/variant_comparison/trend_no_neutral/portfolio_ledger.csv --moo-ledger outputs/moo_sgov/portfolio_ledger.csv --output-dir outputs/constellation_two_allocator
```

The script reads allocator ledgers only. It does not rerun data loading,
indicators, signals, exposure, pacing, execution planning, or individual
allocator backtests. Dates are aligned to the overlapping ledger range, then the
portfolio is rebalanced daily to 50/50 target weights.

Outputs are written under `outputs/constellation_two_allocator/`:

```text
constellation_ledger.csv
metrics.json
benchmark_comparison.csv
constellation_report.md
equity_curve.png
drawdown_curve.png
```

Use this to inspect diversification benefit at the portfolio level: total
return, CAGR, max drawdown, volatility, Sharpe, Sortino, ulcer index, time
underwater, and the correlation between allocator daily returns. Lower
correlation with comparable drawdown-adjusted return is useful evidence that
the allocator pair may diversify each other.

This is portfolio-level diagnostics, not optimization. The prototype preserves
independent allocator behavior and does not choose weights from history. Because
it is restricted to existing allocator ledgers, the buy-and-hold URA, buy-and-
hold MOO, and static 50/50 URA/MOO benchmark rows are ledger-only proxies rather
than raw ETF buy-and-hold benchmarks.

## Allocator Orchestration

Allocator definitions now live in `allocator_configs/` and are loaded through
`allocator_registry.py`. A config defines:

```text
allocator_name
risk_on_ticker
risk_off_ticker
signal_structure
pacing_parameters
start_date
benchmark_definitions
```

The migrated allocator configs are:

```text
URA_SGOV
MOO_SGOV
PSCE_SGOV
USD_UUP
EEM_UUP
BDRY_SGOV
FXA_FXY
```

Both migrated allocators use the standardized two-state trend structure:

```text
bullish: close > 200-day SMA and 200-day SMA slope > 0
bearish/risk-off: otherwise
```

The neutral regime was removed from `URA_SGOV` to make allocator behavior easier
to compare across the constellation and to reduce intermediate exposure churn.
This is a structural simplification, not optimization: pacing, execution timing,
portfolio accounting, benchmark reporting, diagnostics, and all downstream
research infrastructure remain unchanged.

Selected allocators can optionally use asymmetric pacing:

```text
max_step_up: faster re-risking step
max_step_down: slower de-risking step
```

The initial research setting for `URA_SGOV`, `MOO_SGOV`, and `USD_UUP` is
`max_step_up = 0.20` and `max_step_down = 0.10`. Configs that only define
`max_step` keep the original symmetric behavior. The intent is to improve
participation during recoveries while preserving deliberate defensive exits.
This creates a participation-versus-survivability tradeoff: faster re-risking
may catch rebounds sooner, but it can also re-enter during failed rallies.
Treat this as structural experimentation, not optimizer-style tuning.

Allocator reports include pacing diagnostics:

```text
average re-risk duration
average de-risk duration
time spent ramping exposure
```

Run one allocator from its config:

```powershell
python run_allocator.py URA_SGOV --output-root outputs
python run_allocator.py MOO_SGOV --output-root outputs
```

This writes each allocator under:

```text
outputs/<allocator_name>/
```

The generic runner preserves the existing layer order: data loading, indicators,
signals, exposure, pacing, execution planning, portfolio accounting, metrics,
and output writing. It does not add optimizer behavior, parameter search,
dynamic allocation, leverage, live trading, broker APIs, ML, or multithreading.

Build a constellation portfolio from completed allocator outputs:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV --output-root outputs
```

The constellation runner reads existing `portfolio_ledger.csv` files, aligns
all allocators on overlapping dates, and builds a daily rebalanced equal-weight
portfolio across every included allocator. Outputs are written under:

```text
outputs/constellation/
```

To add a new allocator, create a JSON config in `allocator_configs/`, choose one
of the supported fixed signal structures, then run `python run_allocator.py
<ALLOCATOR_NAME>`. The framework is meant to scale allocator research while
preserving allocator independence. It is still research infrastructure, not a
production trading system.

## PSCE/SGOV Allocator

`PSCE_SGOV` adds a small-cap energy cycle sleeve to the constellation:

```text
risk-on: PSCE
risk-off: SGOV
signal: standardized trend_no_neutral
```

The rationale is diversification across a different commodity-linked equity
cycle. Uranium and broad agribusiness can behave differently from small-cap
energy producers, so PSCE gives the constellation another independent
macro-cycle expression while keeping the same defensive SGOV fallback.

Run it through the generic allocator workflow:

```powershell
python run_allocator.py PSCE_SGOV --output-root outputs
```

Outputs are written under `outputs/PSCE_SGOV/` and include metrics, portfolio
ledger, execution plan, signal/exposure/pacing frames, validation report, signal
diagnostics, benchmark comparison, and equity curve. Benchmarks are buy-and-hold
PSCE, buy-and-hold SGOV, static 50/50 PSCE/SGOV, and static 60/40 PSCE/SGOV.

After running the allocator, include it in the constellation:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV PSCE_SGOV --output-root outputs
```

The allocator expansion workflow stays intentionally simple: add a config,
reuse the standardized two-state trend architecture, run the allocator, then
rerun the equal-weight constellation. This expands allocator independence
without optimization, parameter tuning, ML, leverage, broker APIs, or live
trading.

## USD/UUP Allocator

`USD_UUP` adds a semiconductor/liquidity-cycle sleeve to the constellation:

```text
risk-on: USD
risk-off: UUP
signal: standardized trend_no_neutral
```

The rationale is to test a different macro driver from uranium, agriculture,
and energy. Semiconductors often respond to liquidity cycles, capital spending,
AI/data-center demand, and risk appetite in ways that can diverge from
commodity-linked allocators. `UUP` is used as the defensive/risk-off asset to
represent U.S. dollar strength and liquidity stress periods rather than short
duration Treasury collateral.

Important caveat: `USD` is a 2x daily leveraged semiconductor ETF. Daily
resetting creates path dependency, compounding drag, and potentially large
tracking differences versus a simple two-times long semiconductor exposure over
multi-day horizons. This allocator is a research prototype only; it does not add
leverage management, volatility targeting, broker controls, or live-trading
safeguards.

Run it through the generic allocator workflow:

```powershell
python run_allocator.py USD_UUP --output-root outputs
```

Outputs are written under `outputs/USD_UUP/` and include metrics, portfolio
ledger, execution plan, signal/exposure/pacing frames, validation report, signal
diagnostics, benchmark comparison, and equity curve. Benchmarks are buy-and-hold
USD, buy-and-hold UUP, static 50/50 USD/UUP, and static 60/40 USD/UUP.

Include it in the expanded constellation:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV PSCE_SGOV USD_UUP --output-root outputs
```

## EEM/UUP Allocator

`EEM_UUP` adds an emerging-markets / dollar-liquidity sleeve:

```text
risk-on: EEM
risk-off: UUP
signal: standardized trend_no_neutral
pacing: asymmetric
```

The rationale is to add an allocator whose macro driver is tied to global
liquidity, dollar cycles, emerging-market growth, and cross-border risk
appetite. This can behave differently from uranium, agriculture, energy, and
semiconductor themes. `UUP` is the defensive/risk-off leg because U.S. dollar
strength often coincides with tighter global liquidity and pressure on emerging
markets.

Run it through the same allocator workflow:

```powershell
python run_allocator.py EEM_UUP --output-root outputs
```

Outputs are written under `outputs/EEM_UUP/` and include metrics, portfolio
ledger, execution plan, signal/exposure/pacing frames, validation report, signal
diagnostics, pacing diagnostics, benchmark comparison, and equity curve.
Benchmarks are buy-and-hold EEM, buy-and-hold UUP, static 50/50 EEM/UUP, and
static 60/40 EEM/UUP.

Include it in the expanded constellation:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV PSCE_SGOV USD_UUP EEM_UUP --output-root outputs
```

This follows the same expansion pattern: add a config, reuse existing pipeline
layers, run the allocator, then rerun the equal-weight constellation. No dynamic
weighting, parameter search, ML, leverage, broker APIs, or live trading are
introduced.

## BDRY/SGOV Allocator

`BDRY_SGOV` adds a shipping / dry bulk freight-cycle sleeve:

```text
risk-on: BDRY
risk-off: SGOV
signal: standardized trend_no_neutral
pacing: asymmetric
```

The rationale is to test an allocator tied to global trade volumes, commodity
movement, vessel supply/demand, and freight-rate cycles. Those drivers can
diverge from uranium, agriculture, energy equities, semiconductors, and
emerging markets. `SGOV` remains the defensive/risk-off asset to keep the
allocator parked in short-duration Treasury collateral when the freight cycle is
not in an uptrend.

Important caveat: `BDRY` tracks dry bulk freight futures, not shipping equities.
Its returns can be materially affected by futures roll yield, contango,
backwardation, contract liquidity, index methodology, and tracking differences
versus spot freight rates or shipping stocks. Treat this as a research prototype
only; no futures-specific risk controls, roll modeling, liquidity modeling, or
live-trading safeguards are included.

Run it through the same allocator workflow:

```powershell
python run_allocator.py BDRY_SGOV --output-root outputs
```

Outputs are written under `outputs/BDRY_SGOV/` and include metrics, portfolio
ledger, execution plan, signal/exposure/pacing frames, validation report, signal
diagnostics, pacing diagnostics, benchmark comparison, and equity curve.
Benchmarks are buy-and-hold BDRY, buy-and-hold SGOV, static 50/50 BDRY/SGOV,
and static 60/40 BDRY/SGOV.

Include it in the expanded constellation:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV PSCE_SGOV USD_UUP EEM_UUP BDRY_SGOV --output-root outputs
```

## FXA/FXY Allocator

`FXA_FXY` adds an AUD/JPY carry/risk sleeve:

```text
risk-on: FXA
risk-off: FXY
signal: standardized trend_no_neutral
pacing: asymmetric
```

The rationale is to add a foreign-exchange macro driver that is more orthogonal
to the current commodity, equity, shipping, emerging-market, and semiconductor
sleeves. Australian dollar exposure often behaves like a global growth,
commodity-demand, and carry-sensitive risk asset, while Japanese yen exposure
has historically acted more defensively during risk-off, deleveraging, and
liquidity-stress episodes.

Run it through the same allocator workflow:

```powershell
python run_allocator.py FXA_FXY --output-root outputs
```

Outputs are written under `outputs/FXA_FXY/` and include metrics, portfolio
ledger, execution plan, signal/exposure/pacing frames, validation report, signal
diagnostics, pacing diagnostics, benchmark comparison, and equity curve.
Benchmarks are buy-and-hold FXA, buy-and-hold FXY, static 50/50 FXA/FXY, and
static 60/40 FXA/FXY.

The active constellation excludes `PSCE_SGOV` and adds `FXA_FXY`:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV USD_UUP EEM_UUP BDRY_SGOV FXA_FXY --output-root outputs
```

`PSCE_SGOV` remains in the research bench, but is excluded from the active
constellation for now due to correlation redundancy with other commodity and
energy-sensitive sleeves. This is a structural research choice, not an
optimization result.

## Role-Based Constellation Weighting

The constellation runner supports optional static allocator roles:

```text
return_engine
diversifier
stabilizer
```

The initial research map is:

```text
return_engine: USD_UUP
diversifier: URA_SGOV, MOO_SGOV, BDRY_SGOV, FXA_FXY
stabilizer: EEM_UUP
```

The initial static role allocation is:

```text
return_engine: 40%
diversifier: 50%
stabilizer: 10%
```

Allocators remain equally weighted inside each role. If no role weights are
passed, the runner keeps the original equal-weight behavior.

Run the active role-weighted constellation:

```powershell
python run_constellation.py --allocators URA_SGOV MOO_SGOV USD_UUP EEM_UUP BDRY_SGOV FXA_FXY --return-engine-weight 0.40 --diversifier-weight 0.50 --stabilizer-weight 0.10 --output-root outputs
```

Role weighting is structural portfolio engineering, not optimization. The goal
is to improve participation efficiency without letting one sleeve dominate the
entire portfolio. The tradeoff is explicit: a larger return-engine allocation
can improve upside participation, while diversifier and stabilizer sleeves aim
to preserve survivability when the primary growth/risk engine struggles. No
dynamic weighting, volatility targeting, risk parity, ML, leverage, or parameter
search is included.

## Current Research Frontier

The current Sentinel Constellation research frontier is documented in
`SENTINEL_CONSTELLATION_RESEARCH_LOCK.md`.

Preferred structural candidate:

```text
return_engine_conservative_recovery
```

This candidate keeps `recovery_quality_combined` for diversifiers and the
stabilizer, while reducing only return-engine recovery exposure:

```text
return_engine recovery_high: 50% instead of 75%
return_engine recovery_low: 25% instead of 50%
return_engine strong_trend: 100%
```

It supersedes `recovery_quality_combined` because the return-engine defensive
comparison improved CAGR, max drawdown, Sharpe, Sortino, ulcer index, and
failed recovery exposure cost while preserving major-rally capture. It is the
current robustness-first frontier, not production or live trading logic.

Current conclusion:

```text
staged_progressive_recovery: useful but too permissive
recovery_persistence: rejected; sticky exposure during weak rebounds
recovery_quality_combined: useful foundation, superseded by return-engine scaling
hard brakes / cooldowns / drawdown brakes: rejected or deferred
return_engine_conservative_recovery: preferred current research candidate
```

Known limitations remain: CAGR is still below the long-term 20% target, max
drawdown remains slightly above the desired sub-30% target, time underwater is still
high, and rally capture still needs improvement. The next phase should start
from this documented frontier rather than layering complexity onto scattered
experimental outputs.

## Constellation Core Paper Observation

`SENTINEL_CONSTELLATION_CORE_V1_LOCK.md` freezes the current Core frontier for
daily paper observation:

```text
preferred candidate: return_engine_conservative_recovery
return_engine: USD_UUP
diversifiers: URA_SGOV, MOO_SGOV, BDRY_SGOV, FXA_FXY
stabilizer: EEM_UUP
role weights: 40% return_engine, 50% diversifier, 10% stabilizer
```

Generate observational paper logs:

```powershell
python run_constellation_core_paper.py
```

Outputs are written under `logs/constellation_core_paper/`:

```text
constellation_core_paper_portfolio.csv
constellation_core_paper_signal_log.csv
constellation_core_paper_exposure_log.csv
constellation_core_paper_operational_qa.csv
```

The latest daily summary is also written to:

```text
reports/constellation_core_daily_summary.csv
```

The paper runner tracks portfolio value, daily and cumulative returns,
drawdown, allocator target and actual exposures, role exposure, cash/risk-off
allocation, allocator regime state, recovery/defensive state, warnings, and
operational status. It validates completed-candle usage, stale data, symbol
alignment, no same-bar execution, deterministic output shape, and required
schemas.

## Constellation Data Maintenance

Before relying on paper-observation logs, validate the active Core symbol cache:

```powershell
python run_constellation_data_validation.py
```

Outputs are written under `outputs/constellation_data_validation/`:

```text
symbol_data_summary.csv
alignment_matrix.csv
missing_data_report.csv
stale_symbol_report.csv
constellation_data_validation_report.md
```

The validation report audits `USD`, `UUP`, `URA`, `SGOV`, `MOO`, `BDRY`, `FXA`,
`FXY`, and `EEM` for latest available dates, overlapping synchronized dates,
missing rows, duplicate rows, malformed dates, timezone normalization,
adjusted-close integrity, stale symbols, and completed-candle availability.

Refresh the full Core cache when symbols are stale:

```powershell
python refresh_all_constellation_data.py
```

The refresh utility requests full historical data from `2000-01-01` by default
so the 200-day lookback remains available after a cache refresh. Optional cache
hygiene utilities are also available:

```powershell
python normalize_symbol_dates.py
python remove_duplicate_rows.py
```

Paper observation requires a synchronized completed date across all Core
symbols. If Yahoo provides an intraday/current-day row, the paper runner trims
observation outputs to the latest synchronized completed candle before
performing QA. A healthy daily paper run should end with:

```text
operational_status = OK_TO_PAPER_TRACK
completed_candle_check = True
stale_data_check = True
symbol_alignment_check = True
same_bar_execution_check = True
schema_validation_check = True
```

Operational statuses:

```text
OK_TO_PAPER_TRACK
STALE_DATA_BLOCK
DATA_ALIGNMENT_BLOCK
MISSING_PRICE_BLOCK
REPORT_VALIDATION_ERROR
```

This is paper tracking only. It does not place trades, connect to brokers,
modify strategy behavior, tune parameters, or blend with Constellation
Offensive. Offensive research remains a separate research track; Core V1 is
survivability-first observation infrastructure.

## Failure Decomposition Analysis

The failure decomposition harness analyzes where the remaining weaknesses in
the locked `recovery_quality_combined` frontier originate:

```powershell
python run_constellation_failure_decomposition.py
```

It reuses the existing allocator configs, static role weights, asymmetric
pacing, deterministic next-bar execution, and current recovery quality frontier
behavior. It does not alter strategy logic.

Outputs are written under `outputs/failure_decomposition/`:

```text
summary.csv
failure_decomposition_report.md
drawdown_attribution.png
recovery_attribution.png
underwater_period_analysis.png
allocator_correlation_heatmap.png
exposure_transition_analysis.png
role_contribution_analysis.png
```

The diagnostics decompose allocator and role drawdown contribution, recovery
contribution, underwater period causes, rolling allocator correlation, role
correlation, pacing lag, defensive persistence, synchronized allocator weakness,
diversification failure, and missed rally participation. Use this to decide
whether the next research phase should focus on participation, diversification,
pacing, allocator selection, correlation structure, or defensive behavior.

This harness is diagnostic only. It is not optimization, parameter search,
dynamic weighting, leverage, ML, or live trading logic.

## Return-Engine Defensive Comparison

The return-engine defensive comparison harness tests targeted damage-control
rules for the `return_engine` role after failure decomposition identified
`USD_UUP` as both the largest recovery contributor and the largest drawdown
contributor:

```powershell
python run_return_engine_defensive_comparison.py
```

It preserves the active allocator stack, static role weights, asymmetric
pacing, deterministic next-bar execution, and the locked
`recovery_quality_combined` frontier for diversifiers and the stabilizer.
Only return-engine recovery behavior is varied inside the comparison harness.

It compares:

```text
recovery_quality_combined_baseline
return_engine_failed_recovery_brake
return_engine_drawdown_brake
return_engine_two_step_defense
return_engine_recovery_cooldown
return_engine_conservative_recovery
```

Outputs are written under `outputs/return_engine_defensive_comparison/`:

```text
summary.csv
return_engine_defensive_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
exposure_distribution_comparison.png
return_engine_brake_timeline.png
```

Use this to inspect whether return-engine drawdown can be reduced without
killing recovery contribution, and whether improvements come from true failed
recovery reduction or simply suppressing valid participation. This is
structural diagnostics and research only, not production/live trading logic.

## Return-Engine Candidate Comparison

The return-engine candidate comparison harness asks whether a stronger
return-engine asset can improve the locked frontier without changing the rest
of the Constellation architecture:

```powershell
python run_return_engine_candidate_comparison.py
```

It changes only the `return_engine` sleeve and preserves:

```text
return_engine weight = 40%
diversifier weight = 50%
stabilizer weight = 10%
```

The non-return-engine stack remains:

```text
URA_SGOV
MOO_SGOV
EEM_UUP
BDRY_SGOV
FXA_FXY
```

It compares:

```text
USD_UUP
QQQ_SGOV
SOXX_SGOV
TQQQ_SGOV
IBIT_SGOV
```

Candidate definitions are synthetic and comparison-only; permanent allocator
config files are not created. The harness keeps the locked
`return_engine_conservative_recovery` behavior, asymmetric pacing, role-based
weighting, and deterministic next-bar execution.

Outputs are written under `outputs/return_engine_candidate_comparison/`:

```text
summary.csv
return_engine_candidate_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
exposure_distribution_comparison.png
return_engine_contribution_comparison.png
candidate_data_coverage.csv
```

Use this to compare whether more return-engine horsepower improves CAGR,
drawdown, Sharpe/Sortino, rally capture, and return-engine contribution. This
is structural research, not optimization, threshold tuning, dynamic weighting,
leverage management, or live trading logic. Short-history candidates such as
`IBIT_SGOV` must be interpreted cautiously; the harness reports actual overlap
dates and skips full metrics when minimum lookback history is not available.

## Return-Engine Substitution Audit

The first return-engine candidate benchmark produced economically implausible
outputs for `QQQ_SGOV`, `SOXX_SGOV`, and `TQQQ_SGOV`. Before treating those
results as architectural evidence, run the substitution audit:

```powershell
python run_return_engine_substitution_audit.py
```

The audit validates that substituted return engines are routed through the
expected synthetic allocator, generate candidate-specific signals, propagate
target exposure into paced execution exposure, participate during rallies, and
contribute returns under the expected return-engine weight. It also checks for
accidental defensive suppression, excessive pacing lag, SGOV mapping mistakes,
and data-alignment issues.

Outputs are written under `outputs/return_engine_substitution_audit/`:

```text
audit_summary.csv
substitution_audit_report.md
exposure_trace_comparison.png
target_exposure_comparison.png
participation_timeline_comparison.png
return_contribution_comparison.png
defensive_state_comparison.png
candidate_signal_comparison.png
```

Do not interpret candidate benchmark results until this audit has been
reviewed. Implausible benchmark outputs should be treated as a plumbing risk
first and an economic conclusion second.

## Trend Participation Comparison

The trend participation comparison harness studies whether 200-day SMA slope
confirmation delays recovery re-entry or misses too much upside:

```powershell
python run_trend_structure_comparison.py
```

It compares four fixed structures across the active allocator stack:

```text
slope_confirmed: close > 200-day SMA and SMA slope > 0
price_only: close > 200-day SMA
recovery_accelerated: close > 200-day SMA or 60-day return > 15%
delayed_exit: close > 200-day SMA with bearish exit after 5 closes below SMA
```

The harness preserves asymmetric pacing, deterministic next-bar execution, and
static role-based constellation weighting. Outputs are written under
`outputs/trend_structure_comparison/`:

```text
summary.csv
participation_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
```

Use this to inspect recovery lag, bearish-exit lag, missed major rallies, and
the percentage of days above the 200-day SMA while slope confirmation remains
negative. The tradeoff is simple: slope confirmation may reduce false re-entry,
but it can also delay upside participation. This is structural experimentation,
not optimization or parameter search.

## Staged Participation Comparison

The staged participation harness studies recovery states between fully
defensive and fully risk-on behavior:

```powershell
python run_staged_participation_comparison.py
```

It compares:

```text
binary_price_only: 100% above 200-day SMA, otherwise 0%
staged_recovery: 100% above SMA, 50% when below SMA with 60-day return > 15%
staged_delayed_exit: hold 100% for fewer than 5 closes below SMA, then exit
staged_progressive_recovery: 75% above 20% 60-day return, 50% above 10%
```

The rationale is to evolve beyond binary trend logic without adding optimizer
behavior. Recovery states can participate earlier in rebounds, while still
keeping defensive architecture when price action remains weak. The survivability
tradeoff is that partial recovery exposure may also participate in failed
rallies.

Outputs are written under `outputs/staged_participation_comparison/`:

```text
summary.csv
participation_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
exposure_distribution_comparison.png
```

Use this to inspect recovery participation effectiveness, recovery duration,
partial-exposure efficiency, major-rally capture, and exposure persistence. It
is structural experimentation, not optimization, parameter tuning, or a live
trading rule change.

## Recovery Persistence Comparison

The recovery persistence harness studies whether partial recovery exposure can
be held briefly after the initial recovery trigger fades, without accepting the
larger drawdown penalty seen in blunt delayed exits:

```powershell
python run_recovery_persistence_comparison.py
```

It compares:

```text
staged_progressive_recovery_baseline
recovery_persistence_3
recovery_persistence_5
recovery_decay
recovery_hysteresis
```

Persistence keeps prior recovery exposure for a fixed number of days, but exits
immediately if the 60-day return turns negative. Decay steps exposure down from
50% to 25% before exiting. Hysteresis remains in recovery until the 60-day
return drops below 5% or the 10-day return falls below -7%.

Outputs are written under `outputs/recovery_persistence_comparison/`:

```text
summary.csv
recovery_persistence_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
exposure_distribution_comparison.png
recovery_state_timeline.png
```

Use this to compare rally capture improvement versus drawdown cost, failed
recovery exposure cost, persistence stickiness, and whether stronger results
come from better participation or merely higher average exposure. This is
structural experimentation, not optimization, ML, parameter search, or a live
trading rule change.

## Recovery Quality Comparison

The recovery quality harness studies the next step after persistence testing:
do not hold weak recoveries longer; instead, allow partial recovery exposure
only when the rebound shows better structural quality.

```powershell
python run_recovery_quality_comparison.py
```

It compares:

```text
staged_progressive_recovery_baseline
recovery_quality_short_momentum
recovery_quality_drawdown_floor
recovery_quality_sustained_rebound
recovery_quality_breadth_quorum
recovery_quality_combined
```

The baseline keeps staged progressive recovery: 100% above the 200-day SMA,
75% when below the SMA with a 60-day return above 20%, and 50% when below the
SMA with a 60-day return above 10%. The quality filters keep that structure but
reject recovery exposure when short momentum, drawdown condition, sustained
rebound quality, or cross-allocator breadth is not strong enough.

Persistence was rejected as a research direction because it added sticky
exposure during poor rebounds and did not improve the participation/drawdown
tradeoff. Quality filtering is different: it does not extend recovery exposure
after signals fade. It asks whether the original recovery entry should be
accepted at all.

Outputs are written under `outputs/recovery_quality_comparison/`:

```text
summary.csv
recovery_quality_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
exposure_distribution_comparison.png
recovery_quality_timeline.png
```

Use this to compare failed recovery cost versus lost rally capture, identify
filters that merely suppress exposure, and inspect whether breadth confirmation
helps or hurts. This is structural experimentation, not optimization, ML,
parameter search, dynamic weighting, or a live trading rule change.

## Role-Specific Recovery Comparison

The role-specific recovery harness tests whether recovery participation should
differ by allocator role after combined recovery quality filtering improved the
participation/survivability tradeoff:

```powershell
python run_role_specific_recovery_comparison.py
```

It preserves the static constellation role weights:

```text
return_engine = 40%
diversifier = 50%
stabilizer = 10%
```

It compares:

```text
recovery_quality_combined_baseline
return_engine_aggressive_recovery
stabilizer_defensive_recovery
diversifier_filtered_recovery
asymmetric_role_recovery
```

The return engine is tested with looser staged progressive recovery because its
job is participation efficiency. Diversifiers are tested with quality filters,
including a stricter drawdown floor, because their job is orthogonal
participation without accepting every weak rebound. The stabilizer is tested
with trend-only behavior because its job is survivability rather than recovery
capture.

This follows the recovery quality result without adding optimization. The test
does not alter role weights, introduce dynamic allocation, tune parameters, add
leverage, or change allocator configs.

Outputs are written under `outputs/role_specific_recovery_comparison/`:

```text
summary.csv
role_specific_recovery_report.md
equity_curve_comparison.png
drawdown_comparison.png
underwater_curve_comparison.png
exposure_distribution_comparison.png
role_exposure_timeline.png
```

Use this to inspect whether improvements come from structural specialization
or simply from higher average exposure, and to decide whether return engines,
diversifiers, and stabilizers should use distinct recovery participation
policies. This is structural experimentation, not optimization, ML, dynamic
weighting, leverage, or a live trading rule change.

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
