"""`lab` command line."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from lab.config import Config, load_config
from lab.data.cache import BarCache
from lab.data.provider import Provider, ProviderError, YFinance
from lab.data.providers.extra import CoinbaseCandles, FallbackProvider
from lab.data.quality import calendar_gaps, check_bars, has_errors
from lab.errors import LabError
from lab.portfolio.loader import load, market_values
from lab.reports.backtest_chart import render_html as _backtest_chart_html
from lab.risk import limits as risk_limits
from lab.risk import stress as stress_mod
from lab.risk.backtest import BacktestResult, backtest_multi
from lab.risk.backtest import backtest as run_backtest
from lab.risk.var import VarSpec, component_var, var
from lab.stats.returns import returns

app = typer.Typer(no_args_is_help=True, help="Market data + portfolio risk (not investment advice).")


@app.command("native-info")
def native_info() -> None:
    """Show whether the native C++ extension is active and its configuration."""
    from lab.native import HAVE_NATIVE, _core, get_threads
    console.print(f"HAVE_NATIVE={HAVE_NATIVE}")
    if HAVE_NATIVE and _core is not None:
        console.print(f"version={_core.version}")
        console.print(f"threads={get_threads()}")
svc = typer.Typer(no_args_is_help=True, help="Run individual distributed services (Kafka bus).")
app.add_typer(svc, name="svc")
console = Console()
PositionsDb = Annotated[str, typer.Option(envvar="LAB_POSITIONS_DB",
                                           help="SQLite path or postgresql:// URL (prefer the env var: keeps the password out of argv)")]
LeaseOpt = Annotated[str, typer.Option(envvar="LAB_LEASE", help="SQLite path (single host) or redis:// URL (multi-host)")]
KafkaOpt = Annotated[str, typer.Option(envvar="LAB_KAFKA", help="Kafka bootstrap servers")]


def _provider() -> Provider:
    return FallbackProvider([YFinance(), CoinbaseCandles()])


def _fetch(symbols: list[str], days: int, offline: bool, db: str, start: date | None = None
           ) -> dict[str, pd.DataFrame]:
    cache = BarCache(db)
    prov = None if offline else _provider()
    end = date.today() + timedelta(days=1)
    s = start or end - timedelta(days=days)
    out = {}
    for sym in symbols:
        try:
            out[sym] = cache.get(prov, sym, s, end)
        except ProviderError as e:
            raise _fail_provider(e) from e
    return out


def _telemetry(cfg: Config, service: str) -> None:
    """Enable OTLP tracing if configured (config `telemetry` or OTEL_EXPORTER_OTLP_ENDPOINT)."""
    from lab import telemetry
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or cfg.telemetry.endpoint
    if (cfg.telemetry.enabled or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")) and endpoint:
        telemetry.setup(service, endpoint, cfg.telemetry.sample)
        console.print(f"[dim]tracing on: {service} -> {endpoint} (sample {cfg.telemetry.sample:.0%})[/dim]")


def _warn_options(spec: Any) -> None:
    if spec.options:
        console.print(f"[yellow]note: {len(spec.options)} option position(s) ignored here; options are valued "
                      "and risk-managed in `lab serve` (full revaluation)[/yellow]")


def _fail(e: LabError) -> typer.Exit:
    console.print(f"[red]{e.code}: {e}[/red]")
    return typer.Exit(2)


def _fail_provider(e: ProviderError) -> typer.Exit:
    console.print(f"[red]{e}[/red]")
    return typer.Exit(3)


def _adv_shares(data: dict[str, pd.DataFrame], db: str) -> pd.Series:
    """20d average daily volume in *units held*. yfinance reports crypto volume in USD notional;
    Coinbase candles report base units, so normalize using the recorded source."""
    cache = BarCache(db)
    out = {}
    for s, d in data.items():
        v = d["volume"]
        if s.endswith("-USD") and (cache.source(s) or "").startswith("yfinance"):
            v = v / d["close"]
        out[s] = float(v.tail(20).mean())
    return pd.Series(out)


def _model(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    px = pd.DataFrame({s: d["adj_close"] for s, d in data.items()}).dropna()   # common dates
    last = pd.Series({s: float(d["close"].dropna().iloc[-1]) for s, d in data.items()})
    return returns(px), last


@app.command()
def refresh(symbols: list[str], days: int | None = None, db: str | None = None) -> None:
    """Download/update daily bars into the local cache (yfinance, falling back to Coinbase for crypto)."""
    cfg = load_config()
    data = _fetch([s.upper() for s in symbols], days or cfg.data.history_days, False, db or cfg.data.db)
    for s, df in data.items():
        console.print(f"{s}: {len(df)} bars, last {df.index.max().date() if len(df) else '-'}")


@app.command()
def quality(symbols: list[str], db: str | None = None) -> None:
    """Data-quality checks (structure, outliers, stale, split suspicion, missing exchange sessions)."""
    cfg = load_config()
    data = _fetch([s.upper() for s in symbols], cfg.data.history_days, True, db or cfg.data.db)
    bad = False
    for s, df in data.items():
        issues = check_bars(df, s)
        if not s.endswith("-USD") and "=" not in s:
            issues += calendar_gaps(df, s)
        bad |= has_errors(issues)
        for i in issues:
            console.print(f"[{'red' if i.severity == 'ERROR' else 'yellow'}]{i.severity}[/] {i.code} {i.message}")
        if not issues:
            console.print(f"[green]OK[/green] {s}")
    raise typer.Exit(2 if bad else 0)


@app.command(name="var")
def var_cmd(portfolio: Path, confidence: float | None = None, horizon: int | None = None,
            window: int | None = None, method: str = "all", offline: bool = False,
            db: str | None = None, strict: bool = True, as_json: bool = False) -> None:
    """VaR / ES for a portfolio YAML. method: historical|parametric|monte_carlo|all."""
    cfg = load_config()
    confidence = confidence if confidence is not None else cfg.risk.confidence
    horizon = horizon if horizon is not None else cfg.risk.horizon_days
    window = window if window is not None else cfg.risk.window
    try:
        spec = load(portfolio)
        _warn_options(spec)
        data = _fetch(list(spec.qty), cfg.data.history_days, offline, db or cfg.data.db)
        for s, df in data.items():
            issues = check_bars(df, s)
            for i in issues:
                console.print(f"[yellow]{i.severity} {i.message}[/yellow]", highlight=False)
            if strict and has_errors(issues):
                raise typer.Exit(2)
        rets, last = _model(data)
        mv = market_values(spec, last)
        nav = float(mv.sum() + spec.cash)
        methods = ["historical", "parametric", "monte_carlo"] if method == "all" else [method]
        results = [var(mv, rets, VarSpec(confidence, horizon, m, window, cfg.risk.mc_paths,  # type: ignore[arg-type]
                       cfg.risk.seed, cfg.risk.bootstrap_reps if m == "historical" else 0), cash=spec.cash)
                   for m in methods]
        cv = component_var(mv, rets, confidence, spec.cash)
        breaches = risk_limits.check(nav, results[0].var_pct_nav, mv, cfg.limits.model_dump())
        if as_json:
            console.print_json(json.dumps({"nav": nav, "obs": len(rets), "results": [
                {"method": r.method, "var_abs": r.var_abs, "var_pct": r.var_pct_nav, "es_abs": r.es_abs,
                 "es_pct": r.es_pct_nav, "ci": r.ci_var, "fingerprint": r.fingerprint} for r in results],
                "breaches": [b.rule for b in breaches]}))
            return
        console.print(f"[bold]{spec.name}[/bold] NAV ${nav:,.2f}  gross ${mv.abs().sum():,.2f}  "
                      f"obs {len(rets)}  as-of {rets.index.max().date()}  source yfinance (delayed)")
        t = Table("method", "VaR $", "VaR %NAV", "ES $", "ES %NAV", "95% CI (VaR%)", "warnings")
        for r in results:
            ci = f"{r.ci_var[0]:.2%}-{r.ci_var[1]:.2%}" if r.ci_var else "-"
            t.add_row(r.method, f"{r.var_abs:,.0f}", f"{r.var_pct_nav:.2%}", f"{r.es_abs:,.0f}",
                      f"{r.es_pct_nav:.2%}", ci, "; ".join(r.warnings) or "-")
        console.print(t)
        for b in breaches:
            f = "{:.2f}x" if b.rule == "leverage" else "{:.2%}"
            console.print(f"[red]LIMIT BREACH[/red] {b.rule}: {f.format(b.value)} > {f.format(b.limit)}")
        ct = Table("asset", "MV $", "weight", "component VaR $", "% of risk")
        for s in cv.index:
            ct.add_row(s, f"{mv[s]:,.0f}", f"{mv[s] / nav:.1%}", f"{cv.component_var[s]:,.0f}", f"{cv.pct[s]:.1%}")
        console.print(ct)
    except LabError as e:
        raise _fail(e) from e


def _zone_style(zone: str) -> str:
    return {"green": "green", "yellow": "yellow", "red": "red"}.get(zone, "white")


@app.command()
def backtest(portfolio: Path, confidence: float | None = None, window: int = 250,
             method: str = "all", offline: bool = False, days: int = 1500,
             db: str | None = None, mc_paths: int = 10_000,
             publish: bool = False) -> None:
    """Rolling out-of-sample VaR backtest (Kupiec, Christoffersen, traffic light).

    method: all | historical | parametric | monte_carlo | fhs | evt | comma-list.
    --publish saves a Chart.js breach timeline artifact.
    """
    cfg = load_config()
    try:
        spec = load(portfolio)
        data = _fetch(list(spec.qty), days, offline, db or cfg.data.db)
        rets, last = _model(data)
        mv = market_values(spec, last)
        nav = float(mv.sum() + spec.cash)
        conf = confidence or cfg.risk.confidence

        if method == "all":
            methods = ["historical", "parametric", "monte_carlo"]
        else:
            methods = [m.strip() for m in method.split(",")]

        # single-method fast path: use legacy function (unchanged behaviour)
        if len(methods) == 1 and methods[0] in ("historical", "parametric"):
            port_rets = rets @ (mv / nav)
            bt = run_backtest(port_rets, conf, window, methods[0])
            results: dict[str, BacktestResult] = {methods[0]: bt}
        else:
            port_rets = rets @ (mv / nav)
            results = backtest_multi(port_rets, rets, mv, conf, window, methods,
                                     mc_paths=mc_paths)

        t = Table("method", "forecasts", "exceptions", "expected",
                  "Kupiec p", "indep p", "cond.cov p", "zone",
                  title=f"VaR Backtest — {spec.name}  ({conf:.0%} confidence)")
        for mname, bt in results.items():
            full = mname in ("fhs", "evt")
            t.add_row(
                mname,
                "—" if full else str(bt.n),
                str(bt.exceptions),
                f"{bt.expected:.1f}",
                f"{bt.kupiec.p_value:.3f}",
                f"{bt.independence.p_value:.3f}",
                f"{bt.cond_coverage.p_value:.3f}",
                f"[{(z := _zone_style(bt.zone))}]{bt.zone}[/{z}]",
            )
        console.print(t)
        console.print("[dim]constant current weights; p<0.05 => rejected; fhs/evt = full-sample only[/dim]")

        if publish or len(methods) > 1:
            html = _backtest_chart_html(results, spec.name, conf)
            chart_path = Path("/tmp") / f"backtest_{spec.name}.html"
            chart_path.write_text(html)
            console.print(f"[dim]chart -> {chart_path}[/dim]")

    except LabError as e:
        raise _fail(e) from e


@app.command()
def stress(portfolio: Path, scenario: str = "all", shock: Annotated[list[str] | None, typer.Option()] = None,
           market_shock: float | None = None, offline: bool = False, db: str | None = None) -> None:
    """Stress: historical scenarios (name|all), --shock SYM=-0.2, or --market-shock -0.2 (beta to SPY)."""
    cfg = load_config()
    try:
        spec = load(portfolio)
        first = min(s for s, _ in stress_mod.SCENARIOS.values()) if scenario == "all" else \
            stress_mod.SCENARIOS[scenario][0]
        data = _fetch(list(spec.qty), 0, offline, db or cfg.data.db, start=first - timedelta(days=10))
        last = pd.Series({s: float(d["close"].dropna().iloc[-1]) for s, d in data.items()})
        mv = market_values(spec, last)
        nav = float(mv.sum() + spec.cash)
        adj = {s: d["adj_close"] for s, d in data.items()}
        res = []
        if shock is not None:
            res.append(stress_mod.hypothetical("custom", mv, {k.upper(): float(v) for k, v in
                                                              (x.split("=") for x in shock)}, nav))
        if market_shock is not None:
            r = returns(pd.DataFrame(adj).dropna())
            res.append(stress_mod.beta_shock(f"market {market_shock:+.0%} (beta to SPY)", mv, r, "SPY", market_shock, nav))
        if shock is None and market_shock is None:
            names = list(stress_mod.SCENARIOS) if scenario == "all" else [scenario]
            res += [stress_mod.historical(n, mv, adj, *stress_mod.SCENARIOS[n], nav) for n in names]
        t = Table("scenario", "P&L $", "% NAV", "coverage", "missing data")
        for x in sorted(res, key=lambda r: r.total):
            t.add_row(x.name, f"{x.total:,.0f}", f"{x.pct_nav:.1%}", f"{x.coverage:.0%}", ", ".join(x.missing) or "-")
        console.print(t)
    except (LabError, KeyError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2) from e


@app.command()
def liquidity(portfolio: Path, participation: float = 0.2, offline: bool = False, db: str | None = None) -> None:
    """Days-to-liquidate (at % of 20d ADV) and half-spread cost (Corwin-Schultz estimate)."""
    from lab.risk.extra import corwin_schultz_spread, liquidity_report
    cfg = load_config()
    spec = load(portfolio)
    data = _fetch(list(spec.qty), 120, offline, db or cfg.data.db)
    adv = _adv_shares(data, db or cfg.data.db)
    spread = pd.Series({s: corwin_schultz_spread(d["high"].tail(60), d["low"].tail(60)) for s, d in data.items()})
    last = pd.Series({s: float(d["close"].iloc[-1]) for s, d in data.items()})
    rep = liquidity_report(pd.Series(spec.qty), adv, last, spread, participation)
    t = Table("asset", "qty", "ADV(20d)", "days to liquidate", "half-spread cost $")
    for s, r in rep.iterrows():
        t.add_row(str(s), f"{r.qty:,.4g}", f"{r.adv_shares:,.0f}", f"{r.days_to_liquidate:.3f}", f"{r.half_spread_cost:,.2f}")
    console.print(t)


@app.command()
def greeks(spot: float, strike: float, years: float, rate: float, vol: float, put: bool = False,
           div: float = 0.0, market_price: float | None = None, american: bool = False) -> None:
    """Black-Scholes-Merton price + Greeks (and implied vol if --market-price)."""
    from lab.pricing import options
    g = options.bsm(spot, strike, years, rate, vol, not put, div)
    t = Table("price", "delta", "gamma", "vega/1%", "theta/day", "rho/1%")
    t.add_row(f"{g.price:.4f}", f"{g.delta:.4f}", f"{g.gamma:.5f}", f"{g.vega / 100:.4f}", f"{g.theta / 365:.4f}", f"{g.rho / 100:.4f}")
    console.print(t)
    if american:
        console.print(f"American (CRR 400 steps): {options.american_crr(spot, strike, years, rate, vol, not put, div):.4f}")
    if market_price is not None:
        iv = options.implied_vol(market_price, spot, strike, years, rate, not put, div)
        console.print(f"implied vol: {'n/a (no-arbitrage violation)' if np.isnan(iv) else f'{iv:.2%}'}")


def _fetch_spot(sym: str) -> float:
    """Fetch last price via yfinance; raises typer.Exit(1) on failure."""
    try:
        import yfinance as yf
        return float(yf.Ticker(sym).fast_info.get("last_price")
                     or yf.download(sym, period="1d", progress=False)["Close"].iloc[-1])
    except Exception:  # noqa: BLE001
        console.print("[red]Could not fetch spot price — ensure network access.[/red]")
        raise typer.Exit(1)


@app.command()
def chain(symbol: str, expiry: str | None = None, rate: float = 0.05, div: float = 0.0,
          calls: bool = True, puts: bool = True) -> None:
    """Display option chain for SYMBOL (OMON-style: bid/ask/IV/volume/OI per strike)."""
    import math

    from lab.data.options_chain import OptionsChainFetcher
    sym = symbol.upper()
    spot = _fetch_spot(sym)
    fetcher = OptionsChainFetcher(ttl_seconds=0)   # fresh fetch
    quotes = fetcher.fetch(sym, spot, rate, div)
    if not quotes:
        console.print(f"[yellow]No option quotes found for {sym}[/yellow]")
        raise typer.Exit(0)
    # filter by requested expiry
    if expiry:
        exp_filter = date.fromisoformat(expiry)
        quotes = [q for q in quotes if q.expiry == exp_filter]
    # default: nearest expiry
    if not expiry:
        nearest = min({q.expiry for q in quotes})
        quotes = [q for q in quotes if q.expiry == nearest]
    quotes = sorted(quotes, key=lambda q: (q.expiry, q.strike, not q.call))
    t = Table("Expiry", "Strike", "Type", "Bid", "Ask", "IV %", "Volume", "OI", title=f"{sym} option chain  spot={spot:.2f}")
    for q in quotes:
        if (q.call and not calls) or (not q.call and not puts):
            continue
        pts = fetcher.compute_ivs([q], spot, rate, div)
        iv_str = f"{pts[0].iv:.1%}" if pts else "—"
        t.add_row(str(q.expiry), f"{q.strike:g}", "C" if q.call else "P",
                  f"{q.bid:.2f}", f"{q.ask:.2f}", iv_str,
                  f"{q.volume:,}", f"{q.open_interest:,}")
    console.print(t)
    _ = math.nan   # suppress F401


@app.command()
def surface(symbol: str, rate: float = 0.05, div: float = 0.0) -> None:
    """Display implied vol surface for SYMBOL: ATM term structure + smile at nearest 2 expiries."""
    import yfinance as yf

    from lab.data.options_chain import OptionsChainFetcher
    from lab.pricing.vol_surface import VolSurface
    sym = symbol.upper()
    spot = _fetch_spot(sym)
    fetcher = OptionsChainFetcher(ttl_seconds=0)
    quotes = fetcher.fetch(sym, spot, rate, div)
    points = fetcher.compute_ivs(quotes, spot, rate, div)
    if len(points) < 6:
        console.print(f"[yellow]Too few IV points ({len(points)}) to calibrate surface for {sym}[/yellow]")
        raise typer.Exit(0)
    # rough realized vol fallback from yfinance
    try:
        hist = yf.Ticker(sym).history(period="1y")["Close"].pct_change().dropna()
        fallback = float(hist.std() * (252 ** 0.5))
    except Exception:  # noqa: BLE001
        fallback = 0.20
    surf = VolSurface.calibrate(points, fallback_iv=fallback)
    if surf.n_slices == 0:
        console.print("[yellow]Surface calibration produced no slices (sparse data).[/yellow]")
        raise typer.Exit(0)
    # ATM term structure
    ts = surf.atm_term_structure()
    t1 = Table("Expiry (days)", "T (years)", "ATM IV", title=f"{sym} vol surface  spot={spot:.2f}  slices={surf.n_slices}")
    for T_yr, atm_iv in ts:
        t1.add_row(f"{T_yr * 365:.0f}", f"{T_yr:.3f}", f"{atm_iv:.1%}")
    console.print(t1)
    # Smile at nearest 1–2 expiries
    for shown, (T_yr, _atm) in enumerate(ts[:2]):
        smile = surf.smile_at(T_yr)
        t2 = Table("Log-moneyness k", "Approx strike", "IV", title=f"Smile at T≈{T_yr * 365:.0f} d")
        for k, iv in smile:
            K_approx = spot * (1 + k)   # rough linear approx for display
            t2.add_row(f"{k:+.3f}", f"{K_approx:.1f}", f"{iv:.1%}")
        console.print(t2)
    console.print(f"[dim]Calibrated from {len(points)} IV points  |  realized vol fallback {fallback:.1%}[/dim]")


@app.command()
def curve(coupon: float = 0.04, years: int = 10, face: float = 100.0, asof: str | None = None) -> None:
    """US Treasury par curve (FRED, needs FRED_API_KEY) -> zero curve -> bond DV01 / key-rate DV01."""
    from lab.data.providers.extra import Fred
    from lab.pricing import bonds
    try:
        par = Fred().par_curve(date.fromisoformat(asof) if asof else date.today())
    except ProviderError as e:
        raise _fail_provider(e) from e
    full: dict[float, float] = {float(m): float(np.interp(m, sorted(par), [par[k] for k in sorted(par)]))
                                for m in range(1, 31)}
    zero = bonds.bootstrap_zero(full)
    t = Table("maturity", "par %", "zero %")
    for m in (1, 2, 3, 5, 7, 10, 30):
        t.add_row(f"{m}y", f"{full[float(m)] * 100:.3f}", f"{zero[float(m)] * 100:.3f}")
    console.print(t)
    ytm = bonds.interp_curve(full, years)
    _mac, mod, conv = bonds.duration_convexity(face, coupon, years, ytm)
    console.print(f"{years}y {coupon:.2%} bond @ {ytm:.3%}: price {bonds.price(face, coupon, years, ytm):.3f}  "
                  f"mod.dur {mod:.2f}  convexity {conv:.1f}  DV01 {bonds.dv01(face, coupon, years, ytm):.4f}")
    krd = bonds.key_rate_dv01(face, coupon, years, zero)
    console.print("key-rate DV01: " + "  ".join(f"{int(k)}y {v:.4f}" for k, v in krd.items()))


@app.command()
def news(symbol: str, n: int = 10) -> None:
    """Latest headlines (Google News RSS, no key)."""
    from lab.data.providers.extra import market_news
    try:
        for i in market_news(symbol.upper())[:n]:
            console.print(f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(i.published))}  {i.title}\n    [dim]{i.link}[/dim]", highlight=False)
    except ProviderError as e:
        raise _fail_provider(e) from e


@app.command()
def filings(ticker: str, n: int = 8) -> None:
    """Recent SEC filings (needs SEC_USER_AGENT='Your Name your@email' per SEC policy)."""
    from lab.data.providers.extra import Edgar
    try:
        for f in Edgar().filings(ticker, n=n):
            console.print(f"{f.filed}  {f.form:5}  {f.url}")
    except ProviderError as e:
        raise _fail_provider(e) from e


@app.command()
def factors(portfolio: Path, offline: bool = False, db: str | None = None) -> None:
    """Fama-French 3-factor regression of the portfolio (HAC errors) + beta/idiosyncratic split."""
    from lab.data.providers.extra import FamaFrench
    from lab.risk.extra import factor_regression
    cfg = load_config()
    try:
        spec = load(portfolio)
        data = _fetch(list(spec.qty), 900, offline, db or cfg.data.db)
        rets, last = _model(data)
        mv = market_values(spec, last)
        pr = rets @ (mv / (mv.sum() + spec.cash))
        pr.index = pr.index.normalize()
        ff = FamaFrench().factors()
        ff.index = ff.index.normalize()
        out = factor_regression(pr, ff)
        t = Table("term", "coef", "std err (HAC)", "t")
        for k, r in out.iterrows():
            t.add_row(str(k), f"{r.coef:.5f}", "-" if np.isnan(r.se) else f"{r.se:.5f}", "-" if np.isnan(r.t) else f"{r.t:.2f}")
        console.print(t)
        console.print(f"[dim]overlap {ff.index.max().date()} is the latest French-library date (publishes with a lag)[/dim]")
    except (LabError, ProviderError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2) from e


@app.command()
def live(portfolio: Path, source: str = "coinbase", seconds: float = 0, interval: float | None = None,
         confidence: float | None = None, db: str | None = None) -> None:
    """Terminal live risk dashboard (single process). source: coinbase | binance | sim."""
    from rich.live import Live

    from lab.stream.bus import InMemoryBus
    from lab.stream.ingest import binance, coinbase
    from lab.stream.normalize import Normalizer
    from lab.stream.riskworker import FastRiskWorker
    from lab.stream.sim.generator import SimConfig
    from lab.stream.sim.generator import run as sim_run

    cfg = load_config()
    spec = load(portfolio)
    data = _fetch(list(spec.qty), cfg.data.history_days, False, db or cfg.data.db)
    rets, last = _model(data)
    live_syms = {s for s in spec.qty if s.endswith("-USD")} if source in ("coinbase", "binance") else set(spec.qty)

    async def main() -> None:
        bus = InMemoryBus()
        norm = Normalizer(bus)
        worker = FastRiskWorker(spec.name, pd.Series(spec.qty), spec.cash, rets, last,
                                confidence or cfg.risk.confidence, cfg.risk.window, cfg.live.stale_after_s,
                                live_syms, interval or cfg.live.interval, limits=cfg.limits.model_dump(),
                                heartbeat_s=cfg.live.heartbeat_s)
        snaps, raw = bus.subscribe("risk.fast"), bus.subscribe("ticks.raw")
        tasks = [asyncio.create_task(norm.run(raw)), asyncio.create_task(worker.run(bus))]
        if source == "coinbase":
            tasks.append(asyncio.create_task(coinbase.run(bus, sorted(live_syms))))
        elif source == "binance":
            tasks.append(asyncio.create_task(binance.run(bus, sorted(live_syms))))
        else:
            tasks.append(asyncio.create_task(sim_run(bus, SimConfig(dict(last)))))
        end = time.time() + seconds if seconds else None
        lat: list[float] = []
        try:
            with Live(console=console, refresh_per_second=4) as lv:
                while end is None or time.time() < end:
                    s = await snaps.get()
                    lat.append(s.latency_ms)
                    t = Table(title=f"{s.portfolio} #{s.seq}  NAV ${s.nav:,.2f}  P&L since start ${s.pnl_since_start:+,.2f}"
                                    f"  vs close ${s.pnl_vs_close:+,.2f}")
                    t.add_column("metric")
                    t.add_column("value", justify="right")
                    t.add_row("VaR hist / param", f"{s.var['historical']:.2%} / {s.var['parametric']:.2%}")
                    t.add_row("ES hist / param", f"{s.es['historical']:.2%} / {s.es['parametric']:.2%}")
                    t.add_row("tick->snapshot ms (last/p50)", f"{s.latency_ms:.0f} / {sorted(lat)[len(lat) // 2]:.0f}")
                    t.add_row("compute ms", f"{s.compute_ms:.2f}")
                    t.add_row("ticks ok/dup/bad", f"{norm.stats['ok']}/{norm.stats['dup']}/{norm.stats['bad']}")
                    t.add_row("static / stale", f"{', '.join(s.static) or '-'} / {', '.join(s.stale) or '-'}")
                    t.add_row("breaches", "; ".join(s.breaches) or "-")
                    t.add_row("top risk", ", ".join(f"{k} {v:,.0f}" for k, v in s.top_contrib.items()))
                    lv.update(t)
        finally:
            for x in tasks:
                x.cancel()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


# ----------------------------- gateway / distributed services -----------------------------
def _make_bus(kind: str, kafka: str) -> Any:
    from lab.stream.bus import InMemoryBus
    if kind == "memory":
        return InMemoryBus()
    from lab.stream.kafka_bus import KafkaBus
    b = KafkaBus(kafka)
    b.ensure_topics()
    return b


def _deps(portfolios: list[Path], source: str, extra: list[str] | None, positions_db: str, db: str | None,
          scenarios: bool, record: bool, embedded: bool, bus: Any, cfg: Config,
          lease: str = "data/lease.sqlite") -> Any:
    from lab.data.lake import Lake
    from lab.data.providers.extra import market_news
    from lab.gateway.app import GatewayDeps
    from lab.positions.open import open_store
    from lab.risk.extra import corwin_schultz_spread
    from lab.stream.sessions import is_equity_symbol, us_equity_open

    specs = [load(pth) for pth in portfolios]
    names = [sp.name for sp in specs]
    if len(set(names)) != len(names) or "ALL" in names:
        console.print(f"[red]portfolio names must be unique and not 'ALL': {names}[/red]")
        raise typer.Exit(2)
    spec = specs[0]
    unders = {k.split("|")[0] for sp in specs for k in sp.options}
    universe = sorted({*(k for sp in specs for k in sp.qty), *unders, *(s.upper() for s in (extra or []))})
    dbp = db or cfg.data.db
    data = _fetch(universe, cfg.data.history_days, False, dbp)
    rets, last = _model(data)
    store = open_store(positions_db)
    for sp in specs:
        store.seed(sp.name, {**sp.qty, **sp.options}, sp.cash)
    srcs = {x.strip() for x in source.split(",")}
    live: set[str] | None = None
    if srcs & {"coinbase", "binance", "alpaca", "finnhub"}:
        live = set()
        if srcs & {"coinbase", "binance"}:
            live |= {s for s in universe if s.endswith("-USD")}
        if srcs & {"alpaca", "finnhub"}:
            live |= {s for s in universe if is_equity_symbol(s)}
    hist_px = None
    if scenarios:
        full = _fetch(universe, 0, False, dbp, start=date(2008, 8, 1))
        hist_px = {s: d["adj_close"] for s, d in full.items()}
    adv = _adv_shares(data, dbp)
    spread = pd.Series({s: corwin_schultz_spread(d["high"].tail(60), d["low"].tail(60)) for s, d in data.items()})

    def refresh() -> pd.DataFrame:
        return _model(_fetch(universe, cfg.data.history_days, False, dbp))[0]

    def add_symbol(sym: str) -> tuple[pd.Series, float]:
        end = date.today() + timedelta(days=1)
        d = BarCache(dbp).get(_provider(), sym, end - timedelta(days=cfg.data.history_days), end)
        if d.empty:
            raise ProviderError(f"{sym}: no data")
        return d["adj_close"], float(d["close"].dropna().iloc[-1])

    return GatewayDeps(spec.name, store, rets, last, cfg, source, live, Lake("data/lake") if record else None,
                       refresh_fn=refresh, lease_path=lease, add_symbol_fn=add_symbol,
                       embedded=embedded, bus=bus, hist_px=hist_px, adv=adv, spread=spread,
                       news_fn=market_news, market="SPY" if "SPY" in universe else universe[0],
                       extra_names=names[1:],
                       session_fn=us_equity_open if srcs & {"alpaca", "finnhub"} else None)


@app.command()
def serve(portfolio: list[Path], source: str = "coinbase", port: int = 8765,
          extra: Annotated[list[str] | None, typer.Option(help="extra tradable symbols")] = None,
          positions_db: PositionsDb = "data/positions.sqlite", lease: LeaseOpt = "data/lease.sqlite",
          db: str | None = None, bus: str = "memory",
          kafka: KafkaOpt = "127.0.0.1:19092", scenarios: bool = True, record: bool = False) -> None:
    """Gateway + engine + web terminal at http://127.0.0.1:PORT. Pass several portfolio files to serve
    them side by side (plus a read-only `ALL` aggregate). source: coinbase|binance|alpaca|finnhub|sim|none,
    or a comma list such as `coinbase,alpaca` (live crypto + live equities; equity keys via env vars).
    --bus kafka routes every message through the broker; --record writes ticks to the Parquet lake."""
    import uvicorn

    from lab.gateway.app import create_app
    cfg = load_config()
    _telemetry(cfg, "risklab")
    deps = _deps(portfolio, source, extra, positions_db, db, scenarios, record, True, _make_bus(bus, kafka), cfg, lease)
    console.print(f"[green]RiskLab terminal:[/green] http://127.0.0.1:{port}  (Ctrl+C to stop)")
    if os.environ.get("LAB_API_KEY"):
        console.print(f"[yellow]API key required for writes:[/yellow] open http://127.0.0.1:{port}/?key=<LAB_API_KEY> once")
    uvicorn.run(create_app(deps), host="127.0.0.1", port=port, log_level="warning")


@svc.command("ingest")
def svc_ingest(portfolio: list[Path], source: str = "coinbase", kafka: KafkaOpt = "127.0.0.1:19092",
               extra: Annotated[list[str] | None, typer.Option()] = None, db: str | None = None,
               positions_db: PositionsDb = "data/positions.sqlite", lease: LeaseOpt = "data/lease.sqlite",
               metrics_port: Annotated[int, typer.Option(envvar="LAB_METRICS_PORT", help="0 = off")] = 0) -> None:
    """Ingest service: exchange feed -> ticks.raw (leader-elected, fenced). Run N copies for HA."""
    import prometheus_client

    from lab.stream.engine import Engine
    if metrics_port:
        prometheus_client.start_http_server(metrics_port, addr="127.0.0.1")
    cfg = load_config()
    _telemetry(cfg, "risklab-ingest")
    deps = _deps(portfolio, source, extra, positions_db, db, False, False, False, None, cfg, lease)

    async def main() -> None:
        bus = _make_bus("kafka", kafka)
        eng = Engine(bus, deps)
        try:
            await asyncio.gather(*eng._ingest_tasks())
        finally:
            deps.store.close()
    asyncio.run(main())


@svc.command("engine")
def svc_engine(portfolio: list[Path], source: str = "coinbase", kafka: KafkaOpt = "127.0.0.1:19092",
               extra: Annotated[list[str] | None, typer.Option()] = None, db: str | None = None,
               positions_db: PositionsDb = "data/positions.sqlite", lease: LeaseOpt = "data/lease.sqlite",
               metrics_port: Annotated[int, typer.Option(envvar="LAB_METRICS_PORT", help="0 = off")] = 0) -> None:
    """Engine service: normalizer + fast risk worker + alerts + bars + slow path (no ingest)."""
    import prometheus_client

    from lab.stream.engine import Engine
    if metrics_port:
        prometheus_client.start_http_server(metrics_port, addr="127.0.0.1")
    cfg = load_config()
    _telemetry(cfg, "risklab-engine")
    deps = _deps(portfolio, source, extra, positions_db, db, False, False, False, None, cfg, lease)

    async def main() -> None:
        eng = Engine(_make_bus("kafka", kafka), deps)
        eng.start(ingest=False)
        try:
            await asyncio.Event().wait()
        finally:
            deps.store.close()
    asyncio.run(main())


@svc.command("gateway")
def svc_gateway(portfolio: list[Path], source: str = "coinbase", port: int = 8765, kafka: KafkaOpt = "127.0.0.1:19092",
                extra: Annotated[list[str] | None, typer.Option()] = None, db: str | None = None,
                positions_db: PositionsDb = "data/positions.sqlite", lease: LeaseOpt = "data/lease.sqlite") -> None:
    """Gateway service only (REST/WS/UI); consumes risk streams from Kafka."""
    import uvicorn

    from lab.gateway.app import create_app
    cfg = load_config()
    _telemetry(cfg, "risklab-gateway")
    deps = _deps(portfolio, source, extra, positions_db, db, True, False, False, _make_bus("kafka", kafka), cfg, lease)
    if os.environ.get("LAB_API_KEY"):
        console.print(f"[yellow]API key required for writes:[/yellow] open http://127.0.0.1:{port}/?key=<LAB_API_KEY> once")
    uvicorn.run(create_app(deps), host="127.0.0.1", port=port, log_level="warning")


@app.command()
def replay(portfolio: Path, lake: str = "data/lake", every: int = 20, offline: bool = True,
           db: str | None = None) -> None:
    """Deterministically replay recorded ticks (from `serve --record`) twice; prove identical results."""
    from lab.data.lake import Lake
    from lab.stream.replay import fingerprint, frame_to_ticks
    from lab.stream.replay import replay as run_replay
    from lab.stream.riskworker import FastRiskWorker

    cfg = load_config()
    spec = load(portfolio)
    ticks = sorted(frame_to_ticks(Lake(lake).read("ticks")), key=lambda t: (t.recv_ts, t.seq))
    if not ticks:
        console.print("[red]no recorded ticks; run `lab serve --record` first[/red]")
        raise typer.Exit(2)
    rets, last = _model(_fetch(list(spec.qty), cfg.data.history_days, offline, db or cfg.data.db))

    def once() -> list[Any]:
        w = FastRiskWorker(spec.name, pd.Series(spec.qty), spec.cash, rets, last, cfg.risk.confidence,
                           cfg.risk.window, 1e12, set(spec.qty))
        return run_replay(ticks, w, every)
    a, b = once(), once()
    fa, fb = [fingerprint(s) for s in a], [fingerprint(s) for s in b]
    digest = hashlib.sha256("".join(fa).encode()).hexdigest()[:16]
    last_s = a[-1] if a else None
    console.print(f"{len(ticks)} ticks -> {len(a)} snapshots; deterministic={fa == fb}; digest {digest}")
    if last_s:
        console.print(f"final NAV ${last_s.nav:,.2f}  VaR {last_s.var['historical']:.2%}")


@app.command()
def bench(assets: int = 50, portfolios: int = 500, ticks: int = 200_000) -> None:
    """Micro-benchmarks: normalizer & aggregator throughput, fast-path compute, batched VaR, slow path."""
    from lab.risk.extra import batch_hist_var
    from lab.stream.aggregate import BarAggregator
    from lab.stream.bus import InMemoryBus
    from lab.stream.contracts import Tick
    from lab.stream.normalize import Normalizer
    from lab.stream.riskworker import FastRiskWorker
    from lab.stream.slow import slow_job

    rng = np.random.default_rng(0)
    t = Table("benchmark", "result")
    n = Normalizer(InMemoryBus())
    n.bus.subscribe("ticks.norm")
    t0 = time.perf_counter()
    for i in range(ticks):
        n.process(Tick("BTC-USD", 100 + (i % 7) * 0.01, 1.0, 0.0, 0.0, "s", i + 1, str(i)))
    norm_rate = ticks / (time.perf_counter() - t0)
    t.add_row("normalizer", f"{norm_rate:,.0f} ticks/s")
    agg = BarAggregator(1, 2.0)
    t0 = time.perf_counter()
    for i in range(ticks):
        agg.process(Tick("BTC-USD", 100.0, 1.0, i * 0.001, 0.0, "s"))
    agg_rate = ticks / (time.perf_counter() - t0)
    t.add_row("bar aggregator", f"{agg_rate:,.0f} ticks/s")
    # Native ingestion raw throughput (bypasses Python Tick dataclass overhead)
    from lab.native import HAVE_NATIVE
    from lab.native import _core as _nc
    if HAVE_NATIVE and _nc is not None:
        _nn = _nc.Normalizer()
        t0 = time.perf_counter()
        for i in range(ticks):
            _nn.process("BTC-USD", 100 + (i % 7) * 0.01, 1.0, 0.0, "s", i + 1, str(i), 0)
        nn_rate = ticks / (time.perf_counter() - t0)
        t.add_row("normalizer (native kernel only)", f"{nn_rate:,.0f} ticks/s  ({nn_rate/norm_rate:.1f}x)")
        _na = _nc.BarAggregator(1, 2.0)
        t0 = time.perf_counter()
        for i in range(ticks):
            _na.process("BTC-USD", 100.0, 1.0, i * 0.001, i)
        na_rate = ticks / (time.perf_counter() - t0)
        t.add_row("bar aggregator (native kernel only)", f"{na_rate:,.0f} ticks/s  ({na_rate/agg_rate:.1f}x)")
    syms = [f"S{i}" for i in range(assets)]
    A = rng.normal(size=(assets, assets))
    R = pd.DataFrame(rng.multivariate_normal(np.zeros(assets), A @ A.T * 1e-5, 750), columns=syms)
    w = FastRiskWorker("b", pd.Series(rng.uniform(1, 10, assets), index=syms), 1000.0, R,
                       pd.Series(100.0, index=syms), window=500)
    w.compute()
    t0 = time.perf_counter()
    for _ in range(200):
        w.compute()
    t.add_row(f"fast compute ({assets} assets, 1 portfolio)", f"{(time.perf_counter() - t0) / 200 * 1000:.2f} ms")
    W = rng.normal(size=(portfolios, assets))
    t0 = time.perf_counter()
    batch_hist_var(R.to_numpy()[-500:], W)
    t.add_row(f"batched hist VaR ({portfolios} portfolios x {assets} assets)", f"{(time.perf_counter() - t0) * 1000:.1f} ms")
    inp = w.slow_inputs()
    inp["paths"] = 50_000
    t0 = time.perf_counter()
    res = slow_job(inp)
    t.add_row("slow path (MC+FHS+EVT+comp ES)", f"{(time.perf_counter() - t0) * 1000:.0f} ms  errors={list(res['errors'])}")
    console.print(t)


@app.command()
def kafka(bootstrap: str = "127.0.0.1:19092") -> None:
    """Check the local Kafka broker (start it with `make kafka-up`)."""
    from confluent_kafka.admin import AdminClient
    try:
        md = AdminClient({"bootstrap.servers": bootstrap}).list_topics(timeout=5)
        console.print(f"[green]broker ok[/green] {len(md.brokers)} broker(s), topics: {', '.join(sorted(md.topics)) or '-'}")
    except Exception as e:
        console.print(f"[red]no broker at {bootstrap}: {e}[/red]  (run `make kafka-up`)")
        raise typer.Exit(3) from e


@app.command()
def loadtest(rate: int = 20_000, seconds: float = 15.0, assets: int = 20, portfolios_note: bool = True) -> None:
    """Drive the full in-process pipeline (generator -> normalizer -> bars -> fast worker -> snapshots)
    at `rate` ticks/s and report sustained throughput, tick->snapshot latency and drops."""
    from lab.positions.store import PositionStore
    from lab.stream.bus import InMemoryBus
    from lab.stream.engine import Engine, EngineDeps
    from lab.stream.sim.generator import SimConfig
    from lab.stream.sim.generator import run as sim_run

    async def main() -> None:
        rng = np.random.default_rng(0)
        syms = [f"S{i}" for i in range(assets)]
        A = rng.normal(size=(assets, assets))
        R = pd.DataFrame(rng.multivariate_normal(np.zeros(assets), A @ A.T * 1e-5, 750), columns=syms)
        last = pd.Series(100.0, index=syms)
        cfg = Config()
        cfg.slow.enabled, cfg.live.model_refresh_s = False, 0
        store = PositionStore()
        store.seed("lt", {s: 10.0 for s in syms}, 1000.0)
        bus = InMemoryBus(maxsize=50_000)
        eng = Engine(bus, EngineDeps("lt", store, R, last, cfg, "none"))
        snaps = bus.subscribe("risk.fast")
        eng.start(ingest=False)
        batch = max(1, rate // 500)
        gen = asyncio.create_task(sim_run(bus, SimConfig(dict(last), rate_hz=rate, batch=batch, vol_per_s=0.0005)))
        t0, lat, n_snap = time.time(), [], 0
        while time.time() - t0 < seconds:
            try:
                s = await asyncio.wait_for(snaps.get(), 1.0)
            except TimeoutError:
                continue
            n_snap += 1
            if time.time() - t0 > 3:               # skip warmup
                lat.append(s.latency_ms)
        el = time.time() - t0
        gen.cancel()
        eng.stop()
        ok = eng.norm.stats["ok"] if eng.norm else 0
        q = np.percentile(lat, [50, 95, 99]) if lat else [float("nan")] * 3
        t = Table("metric", "value")
        t.add_row("target rate", f"{rate:,} ticks/s ({assets} instruments)")
        t.add_row("sustained (normalized)", f"{ok / el:,.0f} ticks/s")
        t.add_row("snapshots", f"{n_snap / el:.1f}/s")
        t.add_row("tick->snapshot p50/p95/p99", f"{q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} ms")
        t.add_row("bus messages dropped", f"{bus.dropped:,}")
        t.add_row("task restarts", str(eng.counters or 0))
        console.print(t)
    asyncio.run(main())


if __name__ == "__main__":
    app()
