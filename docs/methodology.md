# Methodology & limitations

**Conventions.** Losses are reported as positive numbers. Returns are simple returns on adjusted close
(total return); positions are valued at raw close (or live price). Portfolio return r_p = Σ wᵢ rᵢ with
weights wᵢ = MVᵢ / NAV (NAV includes cash; shorts are negative). Mixed calendars (equities vs 24/7 crypto)
are aligned on common dates, so a Monday return for BTC spans the weekend (correct per trading day).

## VaR / ES (`risk/var.py`)
- **Historical**: quantile of current-weight P&L over the last `window` days, `np.quantile(method="lower")`
  (conservative). ES = mean of losses ≥ VaR. Multi-day horizon uses overlapping h-day sums (not √h).
  95% CI via bootstrap. Warns if < 5 tail observations.
- **Parametric**: VaR = −μh + z·σ√h with Ledoit-Wolf covariance (shrinkage; eigenvalue-clipped to PSD).
  ES = −μh + σ√h·φ(z)/(1−α). Assumes normality → understates fat tails.
- **Monte Carlo**: multivariate normal via Cholesky, antithetic variates, seeded. The slow path uses
  *common random numbers* keyed on the model version so VaR doesn't flicker from sampling noise.
- **FHS** (`risk/extra.py`): GARCH(1,1) per asset → standardized residual *vectors* (keeps cross-asset
  dependence) rescaled to next-day forecast vol; EWMA fallback if the fit fails.
- **EVT**: peaks-over-threshold GPD fit on the worst 10%; ES undefined (NaN→null) when shape ξ ≥ 1.
- **Component VaR** (parametric Euler, sums to total) and **component ES** (historical Euler over tail
  scenarios, sums exactly to ES).

## Validation (`risk/backtest.py`)
Rolling forecasts use only data before day t (tested for look-ahead). Kupiec POF, Christoffersen
independence and conditional coverage, binomial traffic-light zones (green < 95%, yellow < 99.99%).
Uses current weights over history (pseudo-portfolio) — real P&L would include trading.

## Stress (`risk/stress.py`)
Historical replay is point-to-point on current holdings; assets without data at either end are listed
as missing and excluded from `coverage` (never silently zero). Hypothetical shocks per symbol, or a
market shock transmitted through OLS beta.

## Real-time semantics (`stream/`)
Prices are *state*, not events: the worker keeps the latest price per instrument and recomputes every
`interval` (250 ms) when dirty, plus a heartbeat so staleness is detected when ticks stop.
Snapshot-to-snapshot VaR changes reflect NAV/weights; the return history/covariance update on a schedule
(`live.model_refresh_s`) via an atomic hot-swap. At-least-once delivery with idempotent consumers
(tick trade-id dedupe, event_id on positions, latest-wins snapshots). Leader fencing: a stale ingest
leader's ticks (older epoch) are rejected.

## Options and rates in the live portfolio (`stream/riskworker.py`)
Option positions are keys like `SPY|2027-06-18|P|640` (100 shares/contract, European BSM with the configured
risk-free rate and dividend yield). Volatility defaults to the underlying's 60-day realized vol (no IV feed on free
data); you can **override it per contract** (`IV` command / `POST /api/iv`, stored as an event in the log) and it is flagged `*` in the UI. **Historical VaR/ES is full revaluation**: each historical scenario moves the
underlying and ages the option one trading day, so gamma, convexity and floors/caps are captured (a protective
put or collar visibly bounds the loss). **Parametric VaR and component risk are delta-equivalent** (gamma
ignored). The **slow path (MC/FHS/EVT) is delta-gamma**: each simulated return adds 0.5 x dollar-gamma x r^2, so short-gamma books show
the extra tail risk (tested to track full revaluation more closely than delta-only). Greeks are reported in dollars (delta $,
gamma $ per 1% move, vega $ per vol point, theta $/day). Stress shocks (per-symbol, beta-mapped market, vol
shift, parallel rate move) reprice options in full; historical-scenario replay applies each scenario's underlying move and reprices options in full (vol and rates held unless you overlay
`vol_shift` / `rate_bp`, e.g. `STRESS covid_2020 VOL 20`); an option whose underlying lacks data for the window is reported as missing and lowers `coverage`.
Bond ETFs use configured *approximate effective durations* (`pricing.durations`): DV01 = MV x duration x 1bp and
rate shocks are linear in duration (no convexity term). Treat both as first-order estimates.
Trades: option fills default to the model price; cash moves by qty x multiplier x price. `trading.allow_margin:
false` blocks any trade that takes cash below `trading.min_cash`; the leverage limit applies to gross premium +
asset value.

## Known limitations
Free data is delayed/unofficial and can be wrong. No survivorship-bias correction (yfinance lists current
tickers only). Historical-VaR component allocation is noisy (use component ES). Option vols are realized (not implied); American early exercise is not modeled in the live path. SQLite lease/event log are single-host.
Spin-offs/mergers are not detected (only split/dividend restatements trigger a full refetch).
