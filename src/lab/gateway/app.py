"""Gateway: REST + WebSocket fan-out + terminal UI. Consumes risk streams from the bus; writes
position events to the event log. Engine is embedded (single process) or external (Kafka)."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from fastapi import FastAPI, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from lab import telemetry
from lab.data.providers.extra import market_news
from lab.errors import InsufficientHistory, LabError
from lab.positions.store import LIMIT_KEYS, VersionConflict
from lab.pricing.options import bsm
from lab.pricing.spec import OptionSpec, parse_option
from lab.risk import stress as stress_mod
from lab.risk.backtest import backtest_multi
from lab.risk.extra import liquidity_report, risk_decomposition
from lab.stream.bus import InMemoryBus
from lab.stream.engine import AGG, Engine, EngineDeps, UniverseUnavailable

STATIC = Path(__file__).parent / "static" / "index.html"


@dataclass
class GatewayDeps(EngineDeps):
    embedded: bool = True                    # run the engine inside this process
    bus: Any = None                          # InMemoryBus | KafkaBus
    hist_px: dict[str, pd.Series] | None = None
    adv: pd.Series | None = None
    spread: pd.Series | None = None
    news_fn: Callable[[str], list[Any]] | None = None
    market: str = "SPY"


class TradeIn(BaseModel):
    portfolio: str | None = None
    symbol: str = Field(min_length=1, max_length=64)
    qty: float
    price: float | None = None
    event_id: str | None = None
    expected_version: int | None = None

    @field_validator("qty")
    @classmethod
    def _qty(cls, v: float) -> float:
        if not math.isfinite(v) or v == 0:
            raise ValueError("qty must be finite and non-zero")
        return v

    @field_validator("price")
    @classmethod
    def _price(cls, v: float | None) -> float | None:
        if v is not None and (not math.isfinite(v) or v <= 0):
            raise ValueError("price must be positive")
        return v


class CashIn(BaseModel):
    portfolio: str | None = None
    amount: float
    event_id: str | None = None

    @field_validator("amount")
    @classmethod
    def _amt(cls, v: float) -> float:
        if not math.isfinite(v) or v == 0:
            raise ValueError("amount must be finite and non-zero")
        return v


class IvIn(BaseModel):
    portfolio: str | None = None
    symbol: str = Field(min_length=1, max_length=64)
    iv: float | None = None                        # fraction (0.25 = 25%); null clears the override


class LimitIn(BaseModel):
    portfolio: str | None = None
    name: str
    value: float | None = None                     # null clears the override


class NewPortfolioIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    cash: float = Field(default=0.0, ge=0)
    positions: dict[str, float] = Field(default_factory=dict)


class UniverseIn(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z0-9.\-=^]{1,15}$")


def _err(code: str, msg: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": msg}}, status_code=status)


def _clean(o: Any) -> Any:
    """JSON-safe: NaN/inf -> None (EVT ES can legitimately be infinite)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    return o


def create_app(deps: GatewayDeps) -> FastAPI:
    clients: set[asyncio.Queue[str]] = set()
    latest_fast: dict[str, str] = {}
    latest_slow: dict[str, str] = {}
    latest_slow_data: dict[str, Any] = {}            # decoded version of latest_slow (avoids re-parse)
    snaps: dict[str, Any] = {}                       # latest RiskSnapshot per portfolio
    alerts: dict[str, dict[str, Any]] = {}
    bars: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=900))
    ctx: dict[str, Any] = {"engine": None}

    def _get_eng() -> Engine | None:
        return ctx["engine"]  # type: ignore[no-any-return]

    reg = CollectorRegistry()
    m_snaps = Counter("lab_snapshots_total", "fast snapshots", registry=reg)
    m_lat = Histogram("lab_tick_to_snapshot_ms", "tick->snapshot latency", registry=reg,
                      buckets=(10, 25, 50, 100, 250, 500, 1000, 2500))
    m_comp = Gauge("lab_compute_ms", "last fast compute ms", registry=reg)
    m_cli = Gauge("lab_ws_clients", "websocket clients", registry=reg)
    m_alr = Gauge("lab_alerts_active", "active alerts", registry=reg)
    m_tick = Gauge("lab_ticks", "normalizer counters", ["status"], registry=reg)
    m_rst = Gauge("lab_task_restarts", "supervisor restarts", ["task"], registry=reg)
    m_drop = Gauge("lab_bus_dropped", "messages dropped by bounded queues", registry=reg)

    def broadcast(t: str, d: Any) -> str:
        msg = json.dumps({"t": t, "d": _clean(d)}, allow_nan=False)
        for q in list(clients):
            if q.full():
                q.get_nowait()                      # conflate: slow clients only see the newest
            q.put_nowait(msg)
        return msg

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        bus = deps.bus or InMemoryBus()
        ctx["bus"] = bus
        qs = {t: bus.subscribe(t) for t in ("risk.fast", "risk.slow", "risk.alerts", "bars.1s", "feed.status")}
        tasks: list[asyncio.Task[Any]] = []
        if deps.embedded:
            eng = Engine(bus, deps)
            tasks += eng.start()
            ctx["engine"] = eng

        async def pump(topic: str) -> None:
            while True:
                m = await qs[topic].get()
                if topic == "risk.fast":
                    latest_fast[m.portfolio] = broadcast("fast", asdict(m))
                    snaps[m.portfolio] = m
                    ctx["last_snapshot_ts"] = time.time()
                    m_snaps.inc()
                    m_lat.observe(max(0.0, m.latency_ms))
                    m_comp.set(m.compute_ms)
                    if m.traceparent:
                        sp = telemetry.start("gateway.publish", m.traceparent, clients=len(clients),
                                             portfolio=m.portfolio)
                        if sp is not None:
                            sp.end()
                elif topic == "risk.slow":
                    slow_d = asdict(m)
                    latest_slow_data[m.portfolio] = _clean(slow_d)
                    latest_slow[m.portfolio] = broadcast("slow", slow_d)
                elif topic == "risk.alerts":
                    alerts[m.alert_id] = asdict(m)
                    broadcast("alert", asdict(m))
                elif topic == "bars.1s":
                    bars[m.instrument].append(asdict(m))
                else:
                    broadcast("status", {"source": m[0], "state": m[1], "ts": m[2]})
        tasks += [asyncio.create_task(pump(t)) for t in qs]
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            if deps.embedded and ctx["engine"]:
                ctx["engine"].stop()
            deps.store.close()

    app = FastAPI(title="RiskLab gateway", lifespan=lifespan)

    api_key = os.environ.get("LAB_API_KEY", "").strip()

    def _key_ok(given: str | None) -> bool:
        return not api_key or (given is not None and hmac.compare_digest(given, api_key))

    @app.middleware("http")
    async def _auth(request: Request, call_next: Callable[[Request], Any]) -> Response:
        if request.method == "POST" and not _key_ok(request.headers.get("x-api-key")):
            return _err("UNAUTHORIZED", "missing or invalid X-API-Key", 401)
        return await call_next(request)  # type: ignore[no-any-return]

    @app.exception_handler(LabError)
    async def _lab(_: Request, e: LabError) -> JSONResponse:
        return _err(e.code, str(e), 409 if isinstance(e, VersionConflict) else 400)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, e: RequestValidationError) -> JSONResponse:
        # never echo `input` back: it can hold inf/NaN, which are not JSON-serializable
        msg = "; ".join(f"{'.'.join(str(x) for x in d['loc'])}: {d['msg']}" for d in e.errors())
        return _err("INVALID_REQUEST", msg, 422)

    # ------------------------------------------------------------------ helpers
    def pf_names() -> list[str]:
        eng = _get_eng()
        names = eng.all_names() if eng else [deps.name, *deps.extra_names]
        if not eng and len(names) > 1:
            names = [*names, AGG]
        return list(dict.fromkeys([*names, *snaps]))   # also portfolios seen on an external engine's bus

    def resolve(portfolio: str | None) -> str | None:
        name = portfolio or deps.name
        return name if name in pf_names() else None

    def bad_pf(portfolio: str | None) -> JSONResponse:
        return _err("UNKNOWN_PORTFOLIO", f"unknown portfolio {portfolio!r}; known: {', '.join(pf_names())}", 404)

    def pstate(name: str) -> Any:
        if name == AGG:
            return deps.store.aggregate([deps.name, *deps.extra_names])
        return deps.store.state(name)

    def prices() -> dict[str, float]:
        base = {s_: float(v) for s_, v in deps.last.items()}
        for snap in [snaps.get(deps.name), *snaps.values()]:
            if snap is not None:
                return {**base, **snap.prices}
        return base

    def symbols() -> list[str]:
        return list(deps.rets.columns)                  # dynamic: the universe can grow at runtime

    def option_spec(sym: str) -> OptionSpec | None:
        return parse_option(sym)

    def theoretical(spec: OptionSpec, px: dict[str, float], pf: str | None = None) -> float:
        """Model price (BSM) used when a trade/valuation has no quoted option price: your IV override
        for this contract if set, else the underlying's realized vol."""
        pc = deps.cfg.pricing
        r = deps.rets[spec.underlying].tail(pc.vol_window)
        vol = max(float(r.std(ddof=1)) * math.sqrt(252), 0.05)
        if pf is not None:
            vol = pstate(pf).iv.get(spec.key, vol)
        return float(bsm(px[spec.underlying], spec.strike, spec.years(), pc.risk_free, vol, spec.call,
                         pc.div_yield).price)

    def unit(sym: str, px: dict[str, float], pf: str) -> tuple[float, float]:
        """(price per unit, contract multiplier). Held options use the latest snapshot's price."""
        spec = option_spec(sym)
        if spec is None:
            return px[sym], 1.0
        snap = snaps.get(pf) or snaps.get(deps.name)
        held = snap.positions.get(sym) if snap else None
        return (held["px"] if held else theoretical(spec, px, pf)), spec.multiplier

    def current(pf: str) -> tuple[dict[str, float], float, dict[str, float]]:
        st = pstate(pf)
        px = prices()
        mv = {}
        for s_, q in st.qty.items():
            u, m = unit(s_, px, pf)
            mv[s_] = q * m * u
        return st.qty, st.cash, mv

    # ------------------------------------------------------------------ meta
    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return STATIC.read_text()

    @app.get("/healthz")
    async def health() -> JSONResponse:
        """503 when risk snapshots stopped arriving (engine/broker down) — liveness of the *data*, not
        just of this process."""
        eng = _get_eng()
        ts = ctx.get("last_snapshot_ts")
        age = None if ts is None else time.time() - ts
        limit = 3 * deps.cfg.live.heartbeat_s + 1.0
        ok = age is None or age <= limit              # None = still starting up
        body = {"ok": ok, "state": "starting" if age is None else ("ok" if ok else "stale"),
                "snapshot_age_s": None if age is None else round(age, 2),
                "ticks": eng.norm.stats if eng and eng.norm else {}, "clients": len(clients),
                "restarts": eng.counters if eng else {},
                "alerts": len([a for a in alerts.values() if a["state"] != "resolved"])}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        eng = _get_eng()
        m_cli.set(len(clients))
        m_alr.set(len([a for a in alerts.values() if a["state"] != "resolved"]))
        m_drop.set(getattr(ctx.get("bus"), "dropped", 0))
        if eng and eng.norm:
            for k, v in eng.norm.stats.items():
                m_tick.labels(k).set(v)
            for k, v in eng.counters.items():
                m_rst.labels(k).set(v)
        return Response(generate_latest(reg), media_type="text/plain; version=0.0.4")

    # ------------------------------------------------------------------ portfolio state
    @app.get("/api/state")
    async def state(portfolio: str | None = None) -> JSONResponse:
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        st = pstate(pf)
        return JSONResponse({"portfolio": pf, "version": st.version, "qty": st.qty, "cash": st.cash,
                             "universe": symbols(), "read_only": pf == AGG, "iv": st.iv, "limits": st.limits})

    @app.get("/api/limits")
    async def get_limits(portfolio: str | None = None) -> JSONResponse:
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        base = deps.cfg.limits.model_dump()
        ov = {} if pf == AGG else pstate(pf).limits
        return JSONResponse({"portfolio": pf, "defaults": base, "overrides": ov, "effective": {**base, **ov}})

    @app.post("/api/limits")
    async def set_limit(li: LimitIn) -> JSONResponse:
        """Persist a per-portfolio risk limit (an event in the log). Applies to alerts and the breach
        list immediately; `value: null` reverts to the config default."""
        pf = resolve(li.portfolio)
        if pf is None:
            return bad_pf(li.portfolio)
        if pf == AGG:
            return _err("READ_ONLY", "ALL is a read-only aggregate; set limits per portfolio", 422)
        if li.name not in LIMIT_KEYS:
            return _err("INVALID_LIMIT", f"limit must be one of {', '.join(LIMIT_KEYS)}", 422)
        if li.value is not None and not (math.isfinite(li.value) and li.value > 0):
            return _err("INVALID_LIMIT", "limit must be a positive number (or null to clear)", 422)
        ev, _ = deps.store.append(pf, "LIMIT", str(uuid.uuid4()), li.name, price=li.value)
        return JSONResponse({"version": ev.version, "name": li.name, "value": li.value})

    @app.post("/api/iv")
    async def set_iv(i: IvIn) -> JSONResponse:
        """Override the implied vol used to price/risk one option contract (an event in the log)."""
        pf = resolve(i.portfolio)
        if pf is None:
            return bad_pf(i.portfolio)
        if pf == AGG:
            return _err("READ_ONLY", "ALL is a read-only aggregate; set IV per portfolio", 422)
        try:
            spec = option_spec(i.symbol.strip().upper())
        except ValueError as e:
            return _err("INVALID_OPTION", str(e), 422)
        if spec is None:
            return _err("INVALID_OPTION", "IV overrides apply to option contracts (UND|YYYY-MM-DD|C/P|STRIKE)", 422)
        if spec.underlying not in symbols():
            return _err("UNKNOWN_SYMBOL", f"underlying {spec.underlying} is not in the tradable universe", 422)
        if i.iv is not None and not (math.isfinite(i.iv) and 0.01 <= i.iv <= 5.0):
            return _err("INVALID_IV", "iv must be between 0.01 and 5.0 (as a fraction, e.g. 0.25 = 25%)", 422)
        ev, _ = deps.store.append(pf, "IV", str(uuid.uuid4()), spec.key, price=i.iv)
        return JSONResponse({"version": ev.version, "symbol": spec.key, "iv": i.iv})

    @app.get("/api/portfolios")
    async def portfolios() -> list[dict[str, Any]]:
        """One row per portfolio (plus the aggregate `ALL` when there are several)."""
        out = []
        for n in pf_names():
            s_ = snaps.get(n)
            open_alerts = sum(1 for a in alerts.values() if a["portfolio"] == n and a["state"] != "resolved")
            out.append({"name": n, "read_only": n == AGG, "alerts": open_alerts,
                        **({"nav": s_.nav, "pnl_since_start": s_.pnl_since_start, "var_hist": s_.var["historical"],
                            "es_hist": s_.es["historical"], "gross": s_.gross, "positions": len(s_.positions),
                            "unreliable": s_.unreliable} if s_ else {"nav": None})})
        return [_clean(r) for r in out]

    @app.post("/api/portfolios")
    async def create_portfolio(p: NewPortfolioIn) -> JSONResponse:
        """Create a new portfolio (embedded engine): seeds its event log and starts a risk worker."""
        eng = _get_eng()
        if eng is None:
            return _err("UNAVAILABLE", "creating portfolios needs the embedded engine", 409)
        name = p.name
        if name == AGG or name in pf_names():
            return _err("PORTFOLIO_EXISTS", f"{name} already exists or is reserved", 409)
        for k in p.positions:
            try:
                sp = option_spec(k.upper())
            except ValueError as e:
                return _err("INVALID_OPTION", str(e), 422)
            if (sp.underlying if sp else k.upper()) not in symbols():
                return _err("UNKNOWN_SYMBOL", f"{k} is not in the tradable universe", 422)
        for k, q in p.positions.items():
            if q != 0:
                deps.store.append(name, "SET", f"seed:{name}:{k.upper()}", k.upper(), q)
        deps.store.append(name, "CASH", f"seed:{name}:cash", cash_delta=p.cash)
        eng.add_portfolio(name)
        return JSONResponse({"name": name, "portfolios": pf_names()})

    @app.get("/api/snapshot")
    async def snapshot(portfolio: str | None = None) -> JSONResponse:
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        if pf not in snaps:
            return _err("NO_SNAPSHOT", "no snapshot yet", 503)
        return JSONResponse(_clean(asdict(snaps[pf])))

    @app.get("/api/slow")
    async def slow(portfolio: str | None = None) -> JSONResponse:
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        if pf not in latest_slow_data:
            return _err("NO_SNAPSHOT", "no slow-path snapshot yet", 503)
        return JSONResponse(latest_slow_data[pf])

    @app.get("/api/alerts")
    async def get_alerts(portfolio: str | None = None) -> list[dict[str, Any]]:
        return [a for a in alerts.values() if a["state"] != "resolved" and (portfolio is None or a["portfolio"] == portfolio)]

    @app.post("/api/alerts/{alert_id}/ack")
    async def ack(alert_id: str) -> JSONResponse:
        a = alerts.get(alert_id)
        if a is None or a["state"] != "open":
            return _err("NOT_FOUND", "no open alert with that id", 404)
        ctx["bus"].publish("alerts.cmd", ("ack", alert_id))
        return JSONResponse({"ok": True})

    # ------------------------------------------------------------------ trading
    @app.post("/api/trade")
    async def trade(t: TradeIn) -> JSONResponse:
        pf = resolve(t.portfolio)
        if pf is None:
            return bad_pf(t.portfolio)
        if pf == AGG:
            return _err("READ_ONLY", "ALL is a read-only aggregate; trade in a specific portfolio", 422)
        sym = t.symbol.strip().upper()
        try:
            spec = option_spec(sym)
        except ValueError as e:
            return _err("INVALID_OPTION", str(e), 422)
        if spec is not None:
            if spec.underlying not in symbols():
                return _err("UNKNOWN_SYMBOL", f"underlying {spec.underlying} is not in the tradable universe", 422)
            if spec.years() <= 0:
                return _err("INVALID_OPTION", "option has expired", 422)
        elif sym not in symbols():
            return _err("UNKNOWN_SYMBOL", f"{sym} is not in the tradable universe", 422)
        px = prices()
        mult = spec.multiplier if spec else 1.0
        price = t.price if t.price is not None else (theoretical(spec, px, pf) if spec else px[sym])
        st = deps.store.state(pf)
        qty_new = dict(st.qty)
        qty_new[sym] = qty_new.get(sym, 0.0) + t.qty

        def val(s_: str, q: float) -> float:
            u_, m_ = (price, mult) if s_ == sym else unit(s_, px, pf)
            return q * m_ * u_
        gross_old = sum(abs(val(s_, q)) for s_, q in st.qty.items())
        gross_new = sum(abs(val(s_, q)) for s_, q in qty_new.items())
        cash_new = st.cash - t.qty * price * mult
        nav_new = sum(val(s_, q) for s_, q in qty_new.items()) + cash_new
        lim = {**deps.cfg.limits.model_dump(), **st.limits}["leverage"]
        if gross_new > gross_old and (nav_new <= 0 or gross_new / nav_new > lim):
            return _err("LEVERAGE_LIMIT", f"trade would take gross leverage to "
                        f"{gross_new / nav_new if nav_new > 0 else float('inf'):.2f}x (limit {lim:.2f}x)", 422)
        tc = deps.cfg.trading
        if not tc.allow_margin and cash_new < tc.min_cash and cash_new < st.cash:
            return _err("CASH_LIMIT", f"trade would take cash to {cash_new:,.2f} (minimum {tc.min_cash:,.2f}; "
                        "margin disabled)", 422)
        ev, created = deps.store.append(pf, "TRADE", t.event_id or str(uuid.uuid4()), sym,
                                        t.qty, price, cash_delta=-t.qty * price * mult,
                                        expected_version=t.expected_version)
        return JSONResponse({"event_id": ev.event_id, "version": ev.version, "price": ev.price,
                             "created": created, "multiplier": mult, "portfolio": pf})

    @app.post("/api/cash")
    async def cash(c: CashIn) -> JSONResponse:
        pf = resolve(c.portfolio)
        if pf is None:
            return bad_pf(c.portfolio)
        if pf == AGG:
            return _err("READ_ONLY", "ALL is a read-only aggregate", 422)
        _, cash_, mv_d = current(pf)
        if c.amount < 0 and sum(mv_d.values()) + cash_ + c.amount <= 0:
            return _err("INSUFFICIENT_EQUITY", "withdrawal would make NAV non-positive", 422)
        if c.amount < 0 and not deps.cfg.trading.allow_margin and cash_ + c.amount < deps.cfg.trading.min_cash:
            return _err("CASH_LIMIT", "withdrawal would breach the minimum cash (margin disabled)", 422)
        ev, created = deps.store.append(pf, "CASH", c.event_id or str(uuid.uuid4()),
                                        cash_delta=c.amount)
        return JSONResponse({"event_id": ev.event_id, "version": ev.version, "created": created})

    @app.post("/api/universe")
    async def add_universe(u: UniverseIn) -> JSONResponse:
        """Add a tradable symbol at runtime (embedded engine): fetches history, rebuilds the model."""
        eng = _get_eng()
        if eng is None:
            return _err("UNAVAILABLE", "runtime universe changes need the embedded engine", 409)
        sym = u.symbol.upper()
        try:
            added = await eng.add_symbol(sym)
        except ValueError as e:
            return _err("INSUFFICIENT_HISTORY", str(e), 422)
        except UniverseUnavailable as e:
            return _err("UNAVAILABLE", str(e), 409)
        except Exception as e:  # noqa: BLE001
            return _err("PROVIDER_DOWN", f"could not load {sym}: {type(e).__name__}: {e}", 502)
        return JSONResponse({"symbols": symbols(), "added": added})

    # ------------------------------------------------------------------ analytics
    @app.get("/api/stress")
    async def stress(scenario: str = "", market_shock: float | None = None, shock: str = "",
                     vol_shift: float = 0.0, rate_bp: float = 0.0, portfolio: str | None = None) -> JSONResponse:
        """Hypothetical: per-symbol shocks / market shock via beta / vol shift / parallel rate move, with
        options fully repriced. Historical: scenario replay (options listed as missing data)."""
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        qty, cash_, mv_d = current(pf)
        if not qty:
            return _err("EMPTY_PORTFOLIO", "no positions to stress", 422)
        nav = float(sum(mv_d.values()) + cash_)
        rows: list[dict[str, Any]] = []
        overlay = vol_shift != 0 or rate_bp != 0
        custom = bool(shock) or market_shock is not None or (overlay and not scenario)
        if custom:
            shocks: dict[str, float] = {}
            if shock:
                try:
                    shocks = {k.upper(): float(v) for k, v in (x.split(":") for x in shock.split(","))}
                except ValueError:
                    return _err("INVALID_REQUEST", "shock format: SYM:-0.2,SYM2:0.1", 422)
            if market_shock is not None:
                if deps.market not in deps.rets.columns:
                    return _err("NO_MARKET", f"{deps.market} not in universe; cannot beta-map", 422)
                m = deps.rets[deps.market]
                mvar = m.var()
                for s_ in symbols():
                    if s_ not in shocks:
                        shocks[s_] = (float(deps.rets[s_].cov(m) / mvar) * market_shock
                                      if mvar > 0 else 0.0)
            parts = ([f"shock {shock}"] if shock else []) + ([f"market {market_shock:+.0%}"] if market_shock is not None else []) \
                + ([f"vol {vol_shift:+.0%}"] if vol_shift else []) + ([f"rates {rate_bp:+.0f}bp"] if rate_bp else [])
            eng = _get_eng()
            wk = eng.workers.get(pf) if eng is not None else None
            if wk is not None:
                r = wk.stress_pnl(shocks, vol_shift, rate_bp)
                tot, missing = float(r["total"]), []             # type: ignore[arg-type]
            else:                                                # external engine: linear approximation
                dur = deps.cfg.pricing.durations
                tot = sum(v * shocks.get(s_, 0.0) - v * dur.get(s_, 0.0) * rate_bp / 1e4
                          for s_, v in mv_d.items() if option_spec(s_) is None)
                missing = [s_ for s_ in mv_d if option_spec(s_) is not None]
            rows.append({"name": " + ".join(parts), "pnl": tot, "pct_nav": tot / nav if nav else 0.0,
                         "coverage": 1.0 if not missing else 0.0, "missing": missing})
        if scenario or not custom:
            if deps.hist_px is None:
                return _err("NO_HISTORY", "historical scenarios need cached history", 422)
            names = list(stress_mod.SCENARIOS) if scenario in ("", "all") else [scenario]
            if any(n not in stress_mod.SCENARIOS for n in names):
                return _err("UNKNOWN_SCENARIO", f"known: {', '.join(stress_mod.SCENARIOS)}", 422)
            mv = pd.Series(mv_d, dtype=float)
            eng2: Engine | None = ctx["engine"]
            wk2 = eng2.workers.get(pf) if eng2 is not None else None
            suffix = ("" if not vol_shift else f" + vol {vol_shift:+.0%}") + ("" if not rate_bp else f" + rates {rate_bp:+.0f}bp")
            for n in names:
                if wk2 is None:                         # external engine: linear replay, options = missing data
                    h = stress_mod.historical(n, mv, deps.hist_px, *stress_mod.SCENARIOS[n], nav)
                    rows.append({"name": h.name, "pnl": h.total, "pct_nav": h.pct_nav, "coverage": h.coverage,
                                 "missing": h.missing})
                    continue
                # replay the scenario's underlying moves and fully reprice options (vol/rates held unless overlaid)
                rets_s, no_data = stress_mod.scenario_returns(deps.hist_px, symbols(), *stress_mod.SCENARIOS[n])
                r = wk2.stress_pnl(rets_s, vol_shift, rate_bp)
                lacks = {k for k in mv_d if (sp_.underlying if (sp_ := option_spec(k)) else k) in no_data}
                gross = sum(abs(v) for v in mv_d.values()) or 1.0
                tot2 = float(r["total"])                # type: ignore[arg-type]
                rows.append({"name": n + suffix, "pnl": tot2, "pct_nav": tot2 / nav if nav else 0.0,
                             "coverage": 1.0 - sum(abs(mv_d[k]) for k in lacks) / gross, "missing": sorted(lacks)})
        return JSONResponse(_clean(sorted(rows, key=lambda r: r["pnl"])))

    @app.get("/api/corr")
    async def corr(portfolio: str | None = None) -> JSONResponse:
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        qty, _, _ = current(pf)
        cols = [s_ for s_ in symbols() if s_ in qty] or symbols()
        c = deps.rets[cols].dropna().corr()
        return JSONResponse(_clean({"symbols": cols, "matrix": c.round(4).values.tolist()}))

    @app.get("/api/backtest")
    async def backtest_ep(portfolio: str | None = None,
                          confidence: float = Query(0.99, ge=0.9, le=0.999),
                          window: int = Query(250, ge=30, le=2000),
                          methods: str = "historical,parametric,monte_carlo",
                          mc_paths: int = Query(5_000, ge=100, le=50_000)) -> JSONResponse:
        """Rolling out-of-sample VaR backtest (hist / parametric / MC)."""
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        qty, cash_, mv_d = current(pf)
        if not qty:
            return _err("EMPTY_PORTFOLIO", "no positions to backtest", 422)
        mv = pd.Series(mv_d, dtype=float)
        nav = float(mv.sum() + cash_)
        if nav <= 0:
            return _err("ZERO_NAV", "portfolio has zero NAV", 422)
        weights = (mv / nav).reindex(deps.rets.columns).fillna(0.0)
        port_rets = deps.rets @ weights
        method_list = [m.strip() for m in methods.split(",") if m.strip()]
        try:
            results = await asyncio.to_thread(
                backtest_multi, port_rets, deps.rets, mv, confidence, window, method_list, mc_paths
            )
        except InsufficientHistory as e:
            return _err("INSUFFICIENT_HISTORY", str(e), 422)
        out = []
        for name, bt in results.items():
            s = bt.series.tail(600)
            out.append({
                "name": name,
                "n": bt.n,
                "exceptions": bt.exceptions,
                "expected": round(bt.expected, 1),
                "breach_rate": round(bt.exceptions / bt.n, 5) if bt.n else 0.0,
                "kupiec_p": round(bt.kupiec.p_value, 4),
                "indep_p": round(bt.independence.p_value, 4),
                "cc_p": round(bt.cond_coverage.p_value, 4),
                "zone": bt.zone,
                "series": [
                    {"date": str(d)[:10], "ret": round(float(r["ret"]), 6),
                     "var": round(float(r["var"]), 6), "exception": int(r["exception"])}
                    for d, r in s.iterrows()
                ],
            })
        return JSONResponse({"portfolio": pf, "confidence": confidence,
                             "window": window, "methods": out})

    @app.get("/api/pnl")
    async def pnl_attribution(portfolio: str | None = None) -> JSONResponse:
        """Per-position P&L vs prior close + systematic/idiosyncratic factor split."""
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        snap = snaps.get(pf)
        if snap is None:
            return _err("NO_SNAPSHOT", "no snapshot yet — wait for the first compute cycle", 404)
        if not snap.positions:
            return _err("EMPTY_PORTFOLIO", "no positions", 422)

        nav = snap.nav
        total_pnl = snap.pnl_vs_close

        rows: list[dict[str, Any]] = []
        for sym, pos in snap.positions.items():
            live_px = snap.prices.get(sym, pos["px"])
            close_px = float(deps.last.get(sym, live_px))
            pnl = pos["qty"] * (live_px - close_px)
            dpx_pct = (live_px / close_px - 1.0) if close_px > 0 else 0.0
            rows.append({
                "symbol": sym,
                "qty": round(pos["qty"], 4),
                "px": round(live_px, 4),
                "close": round(close_px, 4),
                "dpx_pct": round(dpx_pct, 6),
                "pnl": round(pnl, 2),
                "pnl_pct_nav": round(pnl / nav, 6) if nav else 0.0,
                "pnl_share": round(pnl / total_pnl, 4) if total_pnl else 0.0,
                "is_option": bool(pos.get("opt")),
            })
        rows.sort(key=lambda r: abs(r["pnl"]), reverse=True)

        # factor attribution: systematic (market beta) vs idiosyncratic
        factor: dict[str, Any] | None = None
        if deps.market in deps.rets.columns and nav > 0:
            mkt_close = float(deps.last.get(deps.market, 0.0))
            mkt_live = snap.prices.get(deps.market, mkt_close)
            mkt_ret = (mkt_live / mkt_close - 1.0) if mkt_close > 0 else 0.0
            mkt_r = deps.rets[deps.market].dropna().tail(60)
            systematic = 0.0
            if len(mkt_r) > 20 and mkt_r.var() > 0:
                for sym, pos in snap.positions.items():
                    if pos.get("opt") or sym not in deps.rets.columns:
                        continue
                    r = deps.rets[sym].dropna().tail(60)
                    if len(r) > 20:
                        beta = float(r.cov(mkt_r) / mkt_r.var())
                        systematic += pos["mv"] * beta * mkt_ret
            factor = {
                "market": deps.market,
                "market_ret": round(mkt_ret, 6),
                "systematic_pnl": round(systematic, 2),
                "idio_pnl": round(total_pnl - systematic, 2),
            }

        return JSONResponse(_clean({
            "portfolio": pf,
            "nav": round(nav, 2),
            "pnl_vs_close": round(total_pnl, 2),
            "pnl_since_start": round(snap.pnl_since_start, 2),
            "positions": rows,
            "factor": factor,
        }))

    @app.get("/api/analytics")
    async def analytics(portfolio: str | None = None) -> JSONResponse:
        pf = resolve(portfolio)
        if pf is None:
            return bad_pf(portfolio)
        qty, cash_, mv_d = current(pf)
        if not qty:
            return _err("EMPTY_PORTFOLIO", "no positions", 422)
        nav = sum(mv_d.values()) + cash_
        assets = {s_: v for s_, v in mv_d.items() if s_ in deps.rets.columns}
        out: dict[str, Any] = {}
        if deps.market in deps.rets.columns and nav > 0 and assets:
            out["factor"] = risk_decomposition(pd.Series({s_: v / nav for s_, v in assets.items()}), deps.rets,
                                               deps.market)
            out["market"] = deps.market
        if deps.adv is not None:
            out["liquidity"] = liquidity_report(pd.Series({s_: q for s_, q in qty.items() if s_ in assets}),
                                                deps.adv, deps.last, deps.spread).fillna(-1).to_dict("index")
        dur = deps.cfg.pricing.durations
        rate_pos = {s_: {"mv": v, "duration": dur[s_], "dv01": v * dur[s_] * 1e-4} for s_, v in assets.items() if s_ in dur}
        if rate_pos:
            out["rates"] = {"dv01": sum(p["dv01"] for p in rate_pos.values()), "positions": rate_pos,
                            "note": "approximate effective durations from config (pricing.durations)"}
        snap = snaps.get(pf)
        if snap is not None and snap.greeks and any(snap.greeks.values()):
            out["greeks"] = snap.greeks
        return JSONResponse(_clean(out))

    @app.get("/api/bars/{symbol}")
    async def get_bars(symbol: str, n: int = 300) -> JSONResponse:
        sym = symbol.upper()
        if sym not in symbols():
            return _err("UNKNOWN_SYMBOL", f"{sym} not in universe", 422)
        return JSONResponse(list(bars[sym])[-max(1, min(n, 900)):])

    @app.get("/api/news")
    async def news(symbol: str) -> JSONResponse:
        sym = symbol.strip().upper()
        if sym not in symbols():
            return _err("UNKNOWN_SYMBOL", f"{sym} not in universe", 422)
        fn = deps.news_fn or market_news
        try:
            items = await asyncio.get_running_loop().run_in_executor(None, fn, sym)
        except Exception as e:  # noqa: BLE001
            return _err("PROVIDER_DOWN", f"news unavailable: {type(e).__name__}", 502)
        return JSONResponse([asdict(i) if hasattr(i, "__dataclass_fields__") else i for i in items])

    @app.post("/api/model/refresh")
    async def refresh() -> JSONResponse:
        eng = _get_eng()
        if eng is None or not await eng.refresh_now():
            return _err("UNAVAILABLE", "model refresh not available", 409)
        return JSONResponse({"ok": True, "cov_version": eng.worker.model_version if eng.worker else 0})

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        origin = sock.headers.get("origin")
        if origin and urlparse(origin).netloc != sock.headers.get("host"):
            await sock.close(code=1008)          # block cross-site WebSocket hijacking
            return
        if not _key_ok(sock.query_params.get("key") or sock.headers.get("x-api-key")):
            await sock.close(code=1008)
            return
        await sock.accept()
        q: asyncio.Queue[str] = asyncio.Queue(8)
        clients.add(q)
        try:
            for table in (latest_fast, latest_slow):
                for m_ in list(table.values()):
                    await sock.send_text(m_)               # snapshot-on-connect, every portfolio
            for a in alerts.values():
                if a["state"] != "resolved":
                    await sock.send_text(json.dumps({"t": "alert", "d": _clean(a)}))
            while True:
                await sock.send_text(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            clients.discard(q)

    ctx["started"] = time.time()
    return app
