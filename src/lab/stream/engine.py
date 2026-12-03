"""Engine: assembles normalizer, fast worker, alerts, slow path, bars, sink and ingest around a bus.
Runs embedded in the gateway process or standalone (`lab svc ...`) — same code either way."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from lab.config import Config
from lab.data.lake import Lake
from lab.positions.store import BaseStore, PositionState
from lab.stream.aggregate import BarAggregator
from lab.stream.alerts import AlertEngine, Rule
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import RiskSnapshot, Tick
from lab.stream.ingest import binance, coinbase, equities
from lab.stream.lease import LeaderGate
from lab.stream.normalize import Normalizer
from lab.stream.redis_lease import open_lease
from lab.stream.replay import ParquetSink
from lab.stream.riskworker import FastRiskWorker
from lab.stream.sessions import is_equity_symbol
from lab.stream.sim.generator import SimConfig
from lab.stream.sim.generator import run as sim_run
from lab.stream.slow import SlowService, make_process_pool
from lab.stream.supervisor import supervise

AGG = "ALL"                                      # read-only aggregate of every portfolio


class UniverseUnavailable(RuntimeError):
    """Runtime symbol add is not configured for this engine."""


@dataclass
class EngineDeps:
    name: str
    store: BaseStore
    rets: pd.DataFrame
    last: pd.Series
    cfg: Config
    source: str = "none"                        # coinbase | binance | sim | none
    live_syms: set[str] | None = None
    lake: Lake | None = None
    executor_factory: Callable[[], Executor] | None = None
    refresh_fn: Callable[[], pd.DataFrame] | None = None
    lease_path: str | None = None
    add_symbol_fn: Callable[[str], tuple[pd.Series, float]] | None = None   # symbol -> (adj close history, last)
    extra_names: list[str] = field(default_factory=list)   # additional portfolios besides `name`
    session_fn: Callable[[str, float], bool] | None = None   # market-open test for live equity symbols


@dataclass
class Engine:
    bus: InMemoryBus
    deps: EngineDeps
    workers: dict[str, FastRiskWorker] = field(default_factory=dict)
    norm: Normalizer | None = None
    alerts: AlertEngine | None = None
    counters: dict[str, int] = field(default_factory=dict)
    tasks: list[asyncio.Task[Any]] = field(default_factory=list)
    versions: dict[str, Any] = field(default_factory=dict)
    ingest_tasks: list[asyncio.Task[Any]] = field(default_factory=list)
    _rebuild: dict[str, asyncio.Event] = field(default_factory=dict)
    _executor: Executor | None = None
    _sup: Callable[[str, Callable[[], Any]], asyncio.Task[Any]] | None = None

    # ---- portfolios ----
    @property
    def worker(self) -> FastRiskWorker | None:
        """The primary portfolio's worker (single-portfolio compatibility)."""
        return self.workers.get(self.deps.name)

    def names(self) -> list[str]:
        return [self.deps.name, *self.deps.extra_names]

    def all_names(self) -> list[str]:
        n = self.names()
        return [*n, AGG] if len(n) > 1 else n

    def _load(self, name: str) -> PositionState:
        """State of a portfolio; `ALL` aggregates every portfolio (version = sum, so any event bumps it)."""
        d = self.deps
        return d.store.aggregate(self.names(), AGG) if name == AGG else d.store.state(name)

    def eff_limits(self, st: PositionState) -> dict[str, float]:
        """Config limits overlaid with this portfolio's persisted overrides (aggregate uses config only)."""
        return {**self.deps.cfg.limits.model_dump(), **st.limits}

    # ---- construction ----
    def build_worker(self, name: str | None = None) -> FastRiskWorker:
        name = name or self.deps.name
        d, c = self.deps, self.deps.cfg
        st = self._load(name)
        qty, cash, marker = st.qty, st.cash, st.version
        universe = list(d.rets.columns)
        live = d.live_syms if d.live_syms is not None else (set(universe) if "sim" in self.sources() else set())
        w = FastRiskWorker(name, pd.Series(dict.fromkeys(universe, 0.0)), cash, d.rets, d.last,
                           c.risk.confidence, c.risk.window, c.live.stale_after_s, live,
                           c.live.interval, c.live.budget_ms, self.eff_limits(st), c.live.heartbeat_s, c.pricing,
                           d.session_fn)
        w.set_state(qty, cash, st.iv)
        if self.alerts is not None:
            self.alerts.set_rules(name, self.rules(self.eff_limits(st)))
        w.start_nav = float(w.qty @ w.px + w.cash)
        self.versions[name] = marker
        return w

    def rules(self, lim: dict[str, float] | None = None) -> list[Rule]:
        lim = lim or self.deps.cfg.limits.model_dump()
        return [Rule("var_pct_nav", lim["var_pct_nav"]), Rule("leverage", lim["leverage"]),
                Rule("single_name", lim["single_name"]), Rule("unreliable", 0.5, "critical", debounce_n=2),
                Rule("nav_nonpositive", 0.5, "critical", debounce_n=1)]

    # ---- tasks ----
    async def _worker_task(self, name: str) -> None:
        ev = self._rebuild.setdefault(name, asyncio.Event())
        while True:
            w = self.workers[name] = self.build_worker(name)   # rebuilt from the event log on every (re)start
            run = asyncio.create_task(w.run(self.bus))
            rebuild = asyncio.create_task(ev.wait())           # set when the universe changes
            done, pending = await asyncio.wait({run, rebuild}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            if run in done:
                run.result()                                   # crash -> raises -> supervisor restarts us
            ev.clear()

    async def add_symbol(self, sym: str) -> bool:
        """Extend the tradable universe at runtime (embedded mode): fetch history, rebuild the models,
        and (for crypto) resubscribe the live feed. Returns False if already present."""
        d = self.deps
        if sym in d.rets.columns:
            return False
        if d.add_symbol_fn is None:
            raise UniverseUnavailable("runtime symbol add not configured")
        from lab.stats.returns import returns as to_returns
        adj, last = await asyncio.get_running_loop().run_in_executor(None, d.add_symbol_fn, sym)
        r = to_returns(adj.dropna().to_frame(sym))[sym]
        joined = d.rets.join(r, how="inner")            # window limited by the new symbol's history
        if len(joined) < 60:
            raise ValueError(f"{sym}: only {len(joined)} overlapping return observations; need >= 60")
        d.rets = joined
        d.last = pd.concat([d.last, pd.Series({sym: last})])
        srcs = self.sources()
        if (sym.endswith("-USD") and srcs & {"coinbase", "binance"}) or (
                is_equity_symbol(sym) and srcs & {"alpaca", "finnhub"}):
            d.live_syms = {*(d.live_syms or set()), sym}
            old = set(self.ingest_tasks)
            for t in old:
                t.cancel()
            self.tasks = [t for t in self.tasks if t not in old and not t.done()]
            self.ingest_tasks = self._ingest_tasks()
            self.tasks += self.ingest_tasks
        for ev in self._rebuild.values():
            ev.set()
        return True

    def _start_portfolio(self, name: str) -> None:
        if self._sup is None:
            raise RuntimeError("Engine not started — call start() before add_portfolio()")
        suffix = "" if name == self.deps.name else f":{name}"
        self.tasks.append(self._sup(f"worker{suffix}", lambda: self._worker_task(name)))
        if self.deps.cfg.slow.enabled:
            self.tasks.append(self._sup(f"slow{suffix}", lambda: self._slow_task(name)))

    def add_portfolio(self, name: str) -> bool:
        """Start tracking another portfolio (its events must already be in the store). Returns False
        if it already exists. Adding the second portfolio also starts the aggregate `ALL` view."""
        if name in self.all_names():
            return False
        self.deps.extra_names.append(name)
        self._start_portfolio(name)
        if len(self.names()) == 2:
            self._start_portfolio(AGG)
        return True

    async def _sync_positions(self, period: float = 0.1) -> None:
        while True:
            await asyncio.sleep(period)
            for name in self.all_names():
                w = self.workers.get(name)
                if w is None:
                    continue
                st = self._load(name)
                if st.version != self.versions.get(name):
                    w.set_state(st.qty, st.cash, st.iv)
                    w.limits = self.eff_limits(st)            # limit overrides apply immediately
                    if self.alerts is not None:
                        self.alerts.set_rules(name, self.rules(w.limits))
                    self.versions[name] = st.version

    async def _alert_task(self) -> None:
        if self.alerts is None:
            raise RuntimeError("alerts bus not initialised — call start() first")
        snaps, cmd = self.bus.subscribe("risk.fast"), self.bus.subscribe("alerts.cmd")

        async def cmds() -> None:
            while True:
                m = await cmd.get()
                if isinstance(m, tuple) and m[0] == "ack" and self.alerts:
                    a = self.alerts.ack(m[1])
                    if a:
                        self.bus.publish("risk.alerts", a)
        t = asyncio.create_task(cmds())
        try:
            while True:
                s: RiskSnapshot = await snaps.get()
                for ev in self.alerts.update(s):
                    self.bus.publish("risk.alerts", ev)
        finally:
            t.cancel()

    async def _bars_task(self) -> None:
        agg, q = BarAggregator(1, 2.0, fill_gaps=False), self.bus.subscribe("ticks.norm")
        while True:
            t: Tick = await q.get()
            for b in agg.process(t):
                self.bus.publish("bars.1s", b)

    def _slow_executor(self) -> Executor:
        if self._executor is None:
            c = self.deps.cfg.slow
            self._executor = self.deps.executor_factory() if self.deps.executor_factory else make_process_pool(c.workers)
        return self._executor

    async def _slow_task(self, name: str) -> None:
        c = self.deps.cfg.slow
        svc = SlowService(self._slow_executor(), c.interval, c.timeout)

        def inputs() -> dict[str, Any]:
            d = self.workers[name].slow_inputs()
            d["paths"] = c.paths
            return d
        while name not in self.workers:
            await asyncio.sleep(0.05)
        await svc.run(self.bus, inputs)

    async def _refresh_task(self) -> None:
        d = self.deps
        period = d.cfg.live.model_refresh_s
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(period)
            if not self.workers or d.refresh_fn is None:
                continue
            try:
                rets = await loop.run_in_executor(None, d.refresh_fn)
                for w in self.workers.values():
                    w.swap_model(rets, d.cfg.risk.window)
                self.bus.publish("feed.status", ("model", "refreshed", time.time()))
            except Exception as e:  # noqa: BLE001 - keep serving with the old model
                self.bus.publish("feed.status", ("model", f"refresh_failed:{type(e).__name__}", time.time()))

    async def refresh_now(self) -> bool:
        d = self.deps
        if not self.workers or d.refresh_fn is None:
            return False
        rets = await asyncio.get_running_loop().run_in_executor(None, d.refresh_fn)
        for w in self.workers.values():
            w.swap_model(rets, d.cfg.risk.window)
        return True

    def sources(self) -> set[str]:
        return {x.strip() for x in self.deps.source.split(",") if x.strip()}

    def _ingest_tasks(self) -> list[asyncio.Task[Any]]:
        """One ingest per configured source (comma-separated, e.g. "coinbase,alpaca"); crypto feeds get
        the *-USD symbols, equity feeds the equity/ETF symbols. Each real feed is leader-elected."""
        d, out = self.deps, []
        live = d.live_syms or set()
        crypto = sorted(s for s in live if s.endswith("-USD"))
        eq = sorted(s for s in live if is_equity_symbol(s))
        for src in sorted(self.sources()):
            gate = None
            if d.lease_path and src in ("coinbase", "binance", "alpaca", "finnhub"):
                gate = LeaderGate(open_lease(d.lease_path, f"ingest-{src}"), f"{src}-{id(self)}")
                out.append(asyncio.create_task(gate.keep()))
            if src == "coinbase" and crypto:
                out.append(asyncio.create_task(coinbase.run(self.bus, crypto, gate=gate)))
            elif src == "binance" and crypto:
                out.append(asyncio.create_task(binance.run(self.bus, crypto, gate=gate)))
            elif src == "alpaca" and eq:
                out.append(asyncio.create_task(equities.run_alpaca(self.bus, eq, gate=gate)))
            elif src == "finnhub" and eq:
                out.append(asyncio.create_task(equities.run_finnhub(self.bus, eq, gate=gate)))
            elif src == "sim":
                out.append(asyncio.create_task(sim_run(self.bus, SimConfig(dict(d.last)))))
        return out

    def start(self, ingest: bool = True) -> list[asyncio.Task[Any]]:
        d = self.deps
        self.norm = Normalizer(self.bus)
        self.alerts = AlertEngine(self.rules())
        raw = self.bus.subscribe("ticks.raw")

        def sup(name: str, f: Callable[[], Any]) -> asyncio.Task[Any]:
            return asyncio.create_task(supervise(name, f, self.bus, self.counters))
        self._sup = sup
        self.tasks = [sup("normalizer", lambda: self.norm.run(raw)),  # type: ignore[union-attr]
                      sup("positions", self._sync_positions), sup("alerts", self._alert_task),
                      sup("bars", self._bars_task)]
        for name in self.all_names():
            self._start_portfolio(name)
        if d.cfg.live.model_refresh_s > 0 and d.refresh_fn is not None:
            self.tasks.append(sup("model", self._refresh_task))
        if d.lake is not None:
            sink = ParquetSink(d.lake)
            self.tasks.append(sup("sink", lambda: sink.run(self.bus)))
        if ingest:
            self.ingest_tasks = self._ingest_tasks()
            self.tasks += self.ingest_tasks
        return self.tasks

    def stop(self) -> None:
        for t in self.tasks:
            t.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
