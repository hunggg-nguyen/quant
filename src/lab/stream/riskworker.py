"""Fast-path risk worker: latest-wins price state, dirty flag, coalesced recompute, snapshots."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.stats import norm

from lab import telemetry
from lab.config import PricingCfg
from lab.data.options_chain import OptionsChainFetcher
from lab.native import HAVE_NATIVE, _core
from lab.pricing.options import bsm, bsm_vec
from lab.pricing.spec import OptionSpec, parse_option
from lab.pricing.vol_surface import VolSurface
from lab.risk import limits as risk_limits
from lab.stats.returns import cov
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import RiskSnapshot, Tick


@dataclass
class OptEval:
    """Valuation of the option book at one instant."""
    mv: float = 0.0
    gross: float = 0.0
    delta_expo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gamma_expo: np.ndarray = field(default_factory=lambda: np.zeros(0))   # $ gamma per unit return^2, per asset
    pnl_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    greeks: dict[str, float] = field(default_factory=lambda: dict.fromkeys(
        ("delta_usd", "gamma_usd_1pct", "vega_usd_pt", "theta_usd_day"), 0.0))
    rows: dict[str, dict[str, float]] = field(default_factory=dict)


class FastRiskWorker:
    def __init__(self, name: str, qty: pd.Series, cash: float, rets: pd.DataFrame,
                 last_close: pd.Series, confidence: float = 0.99, window: int = 500,
                 stale_after: float = 10.0, live_symbols: set[str] | None = None,
                 interval: float = 0.25, budget_ms: float = 200.0,
                 limits: dict[str, float] | None = None, heartbeat_s: float = 2.0,
                 pricing: PricingCfg | None = None,
                 session_fn: Callable[[str, float], bool] | None = None) -> None:
        self.limits = limits
        self.session_fn = session_fn                   # (symbol, now) -> market open?
        self.pricing = pricing or PricingCfg()
        self.opts: dict[str, tuple[OptionSpec, float]] = {}
        self.iv: dict[str, float] = {}                 # per-option implied-vol overrides (from the event log)
        self.vol_surfaces: dict[str, VolSurface] = {}  # per-underlying smile surface (refreshed async)
        self._chain_fetcher = OptionsChainFetcher()
        self._surface_last_refresh = 0.0
        self._surface_refresh_interval = 300.0
        self.heartbeat_s = heartbeat_s
        self.last_pub = 0.0
        self.name, self.cash, self.conf = name, cash, confidence
        self.syms = list(qty.index)
        self.qty = qty.to_numpy(dtype=float)
        r = rets[self.syms].dropna().iloc[-window:]
        self.R = r.to_numpy()                       # cached once per cov_version
        self.sigma = cov(r, "lw").to_numpy()
        self.mu = r.mean().to_numpy()
        self.n_obs = len(r)
        self.close = last_close[self.syms].to_numpy(dtype=float)
        self.px = self.close.copy()
        self.tick_ts = np.zeros(len(self.syms))     # recv_ts of last live tick per symbol
        self.live = live_symbols if live_symbols is not None else set(self.syms)
        self.idx = {s: i for i, s in enumerate(self.syms)}
        self.stale_after, self.interval, self.budget_ms = stale_after, interval, budget_ms
        self.dirty = False
        self.newest_recv = 0.0
        self.seq = 0
        self.start_nav = float(self.qty @ self.px + cash)
        self.interval_now = interval
        self.model_version = 1
        self.pos_version = 0
        self._tp: str | None = None
        self._set_rvol()

    # --- state updates (cheap, O(1) per tick) ---------------------------------------------
    def on_tick(self, t: Tick) -> None:
        i = self.idx.get(t.instrument)
        if i is None:
            return
        self.px[i] = t.price           # latest wins; intermediate ticks are intentionally dropped
        self.tick_ts[i] = t.recv_ts
        self.newest_recv = max(self.newest_recv, t.recv_ts)
        if t.traceparent:
            self._tp = t.traceparent                    # newest sampled tick feeding the next snapshot
        self.dirty = True

    def _set_rvol(self) -> None:
        """Annualized realized vol per asset: the vol used to price options that have no quoted IV."""
        w = self.pricing.vol_window
        self.rvol = np.maximum(self.R[-w:].std(axis=0, ddof=1) * np.sqrt(252), 0.05)

    def option_vol(self, spec: OptionSpec) -> float:
        """IV for this contract: user override > smile surface > realized vol fallback."""
        ov = self.iv.get(spec.key)
        if ov is not None:
            return float(ov)
        surface = self.vol_surfaces.get(spec.underlying)
        if surface is not None:
            u = self.idx[spec.underlying]
            S = float(self.px[u])
            T = spec.years(time.time())
            iv = surface(spec.strike, T, S, self.pricing.risk_free, self.pricing.div_yield)
            if 0.005 < iv < 5.0:
                return iv
        return float(self.rvol[self.idx[spec.underlying]])

    def _opt_eval(self, now: float) -> OptEval:
        """Value/Greeks/scenario P&L of option positions. Full revaluation over the historical
        scenarios: each scenario return moves the underlying and ages the option one trading day."""
        if HAVE_NATIVE and _core is not None and self.opts:
            return self._opt_eval_native(now)
        return self._opt_eval_py(now)

    def _opt_eval_native(self, now: float) -> OptEval:
        r_, q_ = self.pricing.risk_free, self.pricing.div_yield
        out = OptEval(delta_expo=np.zeros(len(self.syms)), gamma_expo=np.zeros(len(self.syms)),
                      pnl_s=np.zeros(len(self.R)))
        M = len(self.opts)
        S_arr   = np.empty(M, dtype=np.float64)
        K_arr   = np.empty(M, dtype=np.float64)
        Tm_arr  = np.empty(M, dtype=np.float64)
        r_arr   = np.full(M, r_, dtype=np.float64)
        vol_arr = np.empty(M, dtype=np.float64)
        q_arr   = np.full(M, q_, dtype=np.float64)
        call_arr = np.empty(M, dtype=np.uint8)
        mult_arr = np.empty(M, dtype=np.float64)
        und_arr  = np.empty(M, dtype=np.int64)
        for j, (_, (spec, qty)) in enumerate(self.opts.items()):
            u = self.idx[spec.underlying]
            S_arr[j]    = float(self.px[u])
            K_arr[j]    = spec.strike
            Tm_arr[j]   = spec.years(now)
            vol_arr[j]  = self.option_vol(spec)
            call_arr[j] = 1 if spec.call else 0
            mult_arr[j] = qty * spec.multiplier
            und_arr[j]  = u
        pnl_s, price0, delta, gamma, vega, theta, _ = _core.options_reval(
            np.ascontiguousarray(self.R, dtype=np.float64),
            S_arr, K_arr, Tm_arr, r_arr, vol_arr, q_arr,
            call_arr, mult_arr, und_arr, 1.0 / 252,
        )
        out.pnl_s = pnl_s
        for j, (key, (spec, qty)) in enumerate(self.opts.items()):
            u = self.idx[spec.underlying]
            m = mult_arr[j]
            S = float(self.px[u])
            out.mv    += m * price0[j]
            out.gross += abs(m * price0[j])
            out.delta_expo[u]           += m * delta[j] * S
            out.gamma_expo[u]           += m * gamma[j] * S * S
            out.greeks["delta_usd"]     += m * delta[j] * S
            out.greeks["gamma_usd_1pct"] += m * gamma[j] * S * S * 0.01
            out.greeks["vega_usd_pt"]   += m * vega[j] * 0.01
            out.greeks["theta_usd_day"] += m * theta[j] / 365.0
            out.rows[key] = {"qty": float(qty), "px": price0[j], "mv": m * price0[j],
                             "delta": delta[j], "iv": vol_arr[j],
                             "opt": 1.0, "iv_set": 1.0 if key in self.iv else 0.0}
        return out

    def _opt_eval_py(self, now: float) -> OptEval:
        r_, q_ = self.pricing.risk_free, self.pricing.div_yield
        out = OptEval(delta_expo=np.zeros(len(self.syms)), gamma_expo=np.zeros(len(self.syms)),
                      pnl_s=np.zeros(len(self.R)))
        for key, (spec, qty) in self.opts.items():
            u = self.idx[spec.underlying]
            S, T, vol = float(self.px[u]), spec.years(now), self.option_vol(spec)
            g = bsm(S, spec.strike, T, r_, vol, spec.call, q_)
            m = qty * spec.multiplier
            out.mv += m * g.price
            out.gross += abs(m * g.price)
            out.delta_expo[u] += m * g.delta * S
            out.gamma_expo[u] += m * g.gamma * S * S
            out.greeks["delta_usd"] += m * g.delta * S
            out.greeks["gamma_usd_1pct"] += m * g.gamma * S * S * 0.01
            out.greeks["vega_usd_pt"] += m * g.vega * 0.01
            out.greeks["theta_usd_day"] += m * g.theta / 365.0
            scen = S * (1.0 + self.R[:, u])
            new = bsm_vec(scen, spec.strike, max(T - 1 / 252, 0.0), r_, vol, spec.call, q_)
            out.pnl_s += m * (new - g.price)
            out.rows[key] = {"qty": float(qty), "px": g.price, "mv": m * g.price, "delta": g.delta,
                             "iv": vol, "opt": 1.0, "iv_set": 1.0 if key in self.iv else 0.0}
        return out

    def stress_pnl(self, shocks: dict[str, float], vol_shift: float = 0.0, rate_bp: float = 0.0,
                   now: float | None = None) -> dict[str, object]:
        """Full-revaluation stress: asset returns `shocks` (symbol->fraction), vol shift (absolute),
        and a parallel rate move (bp) applied through bond-ETF durations. Options are repriced."""
        now = time.time() if now is None else now
        pnl: dict[str, float] = {}
        for s, i in self.idx.items():
            if self.qty[i] == 0:
                continue
            mv = float(self.qty[i] * self.px[i])
            dur = self.pricing.durations.get(s, 0.0)
            pnl[s] = mv * shocks.get(s, 0.0) - mv * dur * rate_bp / 1e4
        for key, (spec, qty) in self.opts.items():
            u = self.idx[spec.underlying]
            S, T, vol = float(self.px[u]), spec.years(now), self.option_vol(spec)
            base = bsm(S, spec.strike, T, self.pricing.risk_free, vol, spec.call, self.pricing.div_yield).price
            new = bsm(S * (1 + shocks.get(spec.underlying, 0.0)), spec.strike, T, self.pricing.risk_free,
                      max(vol + vol_shift, 0.01), spec.call, self.pricing.div_yield).price
            pnl[key] = qty * spec.multiplier * (new - base)
        return {"pnl": pnl, "total": float(sum(pnl.values()))}

    def swap_model(self, rets: pd.DataFrame, window: int = 500) -> None:
        """Hot-swap returns/covariance atomically (built off to the side, then assigned)."""
        r = rets[self.syms].dropna().iloc[-window:]
        R, sigma, mu = r.to_numpy(), cov(r, "lw").to_numpy(), r.mean().to_numpy()
        self.R, self.sigma, self.mu, self.n_obs = R, sigma, mu, len(r)
        self._set_rvol()
        self.model_version += 1
        self.dirty = True

    def slow_inputs(self) -> dict[str, object]:
        """Consistent copy for the slow-path pool (copy-on-read so mid-compute updates can't tear).
        Options enter the slow path delta-equivalent (the fast path revalues them in full)."""
        opt = self._opt_eval(time.time())
        mv = self.qty * self.px + opt.delta_expo
        # NAV is preserved: premium value minus its delta-equivalent exposure goes into "cash"
        return {"name": self.name, "syms": list(self.syms), "R": self.R.copy(), "mv": mv.copy(),
                "gamma": opt.gamma_expo.copy(),
                "cash": float(self.cash) + opt.mv - float(opt.delta_expo.sum()),
                "conf": self.conf,
                "model_version": self.model_version,
                "pos_version": self.pos_version}

    def set_state(self, qty: dict[str, float], cash: float, iv: dict[str, float] | None = None) -> None:
        """Apply a position-state change (from the event log). Cash deposits shift the P&L baseline
        so only market moves show as P&L; trades at market leave NAV unchanged."""
        now = time.time()
        if iv is not None:
            self.iv = dict(iv)
        new_qty = np.array([qty.get(s, 0.0) for s in self.syms])
        old_nav = float(self.qty @ self.px + self.cash + self._opt_eval(now).mv)
        self.opts = {}
        for k, v in qty.items():
            spec = parse_option(k)
            if spec is not None and spec.underlying in self.idx and v != 0:
                self.opts[k] = (spec, v)
        self.qty, self.cash = new_qty, cash
        new_nav = float(self.qty @ self.px + self.cash + self._opt_eval(now).mv)
        self.start_nav += new_nav - old_nav
        self.pos_version += 1
        self.dirty = True

    # --- compute (pure given state) -------------------------------------------------------
    def compute(self, now: float | None = None) -> RiskSnapshot:
        t0 = time.perf_counter()
        now = time.time() if now is None else now
        mv = self.qty * self.px
        opt = self._opt_eval(now)
        nav = float(mv.sum() + opt.mv + self.cash)
        bad_nav = nav <= 0
        w = np.zeros_like(mv) if bad_nav else mv / nav
        w_eff = np.zeros_like(mv) if bad_nav else (mv + opt.delta_expo) / nav     # delta-equivalent exposure
        p = self.R @ w + (np.zeros(len(self.R)) if bad_nav else opt.pnl_s / nav)
        q = np.quantile(p, 1 - self.conf, method="lower")
        hv, he = float(-q), float(-p[p <= q].mean())
        z = norm.ppf(self.conf)
        sp = float(np.sqrt(w_eff @ self.sigma @ w_eff))
        mp = float(w_eff @ self.mu)
        pv = -mp + z * sp
        pe = -mp + sp * norm.pdf(z) / (1 - self.conf)
        comp = w_eff * (z * (self.sigma @ w_eff) / sp) * nav if sp > 0 else np.zeros_like(w)
        stale, static, closed = {}, [], []
        stale_mv = 0.0
        for s, i in self.idx.items():
            if s not in self.live:
                static.append(s)
            elif self.session_fn is not None and not self.session_fn(s, now):
                closed.append(s)                       # quiet because the market is shut: not stale
            else:
                age = now - self.tick_ts[i] if self.tick_ts[i] else float("inf")
                if age > self.stale_after:
                    stale[s] = round(age, 1) if np.isfinite(age) else -1.0
                    stale_mv += abs(mv[i])
        unreliable = bad_nav or bool(stale_mv / max(1e-12, np.abs(mv).sum()) > 0.25)
        br = [f"{b.rule}={b.value:.3f}>{b.limit:.3f}"
              for b in risk_limits.check(nav, hv, pd.Series(mv, index=self.syms), self.limits)]
        self.seq += 1
        cms = (time.perf_counter() - t0) * 1000
        return RiskSnapshot(
            self.name, self.seq, now, self.newest_recv, nav, float(np.abs(mv).sum() + opt.gross),
            nav - self.start_nav, float(self.qty @ (self.px - self.close)),
            {"historical": hv, "parametric": pv}, {"historical": he, "parametric": pe},
            {"historical": hv * nav, "parametric": pv * nav},
            dict(zip(self.syms, comp.round(2).tolist(), strict=True)), stale, static,
            unreliable, self.interval_now > self.interval, cms,
            (now - self.newest_recv) * 1000 if self.newest_recv else 0.0, br,
            positions={**{s: {"qty": float(self.qty[i]), "px": float(self.px[i]),
                              "mv": float(mv[i]), "w": float(w[i])} for s, i in self.idx.items()
                          if self.qty[i] != 0},
                       **{k: {**v, "w": (v["mv"] / nav if nav > 0 else 0.0)}
                          for k, v in opt.rows.items()}},
            cov_version=self.model_version, prices=dict(zip(self.syms, self.px.tolist(), strict=True)),
            greeks=dict(opt.greeks), closed=closed)

    # --- vol surface refresh (background, non-blocking) ---------------------------
    async def refresh_vol_surfaces(self) -> None:
        """Fetch option chains and re-calibrate vol surfaces for all underlyings with open options."""
        now = time.time()
        if now - self._surface_last_refresh < self._surface_refresh_interval:
            return
        self._surface_last_refresh = now
        underlyings = {spec.underlying for spec, _ in self.opts.values()}
        for underlying in underlyings:
            u = self.idx.get(underlying)
            if u is None:
                continue
            S = float(self.px[u])
            fallback = float(self.rvol[u])
            try:
                quotes = await asyncio.to_thread(
                    self._chain_fetcher.fetch, underlying, S,
                    self.pricing.risk_free, self.pricing.div_yield,
                )
                points = self._chain_fetcher.compute_ivs(
                    quotes, S, self.pricing.risk_free, self.pricing.div_yield,
                )
                if len(points) >= 6:
                    self.vol_surfaces[underlying] = VolSurface.calibrate(points, fallback)
            except Exception:  # noqa: BLE001, S110
                pass  # surface stays at previous value; option_vol falls back to rvol

    # --- loop ----------------------------------------------------------------------------
    async def run(self, bus: InMemoryBus) -> None:
        ticks = bus.subscribe("ticks.norm")

        async def consume() -> None:
            while True:
                self.on_tick(await ticks.get())

        task = asyncio.create_task(consume())
        try:
            while True:
                await asyncio.sleep(self.interval_now)
                now = time.time()
                # publish on change, and on a heartbeat so staleness is detected when ticks STOP
                if self.opts:
                    asyncio.create_task(self.refresh_vol_surfaces())
                if self.dirty or self.seq == 0 or now - self.last_pub >= self.heartbeat_s:
                    self.dirty = False
                    self.last_pub = now
                    tp, self._tp = self._tp, None
                    span = telemetry.start("risk.compute", tp, portfolio=self.name) if tp else None
                    snap = self.compute()
                    if span is not None:
                        span.set_attribute("compute_ms", snap.compute_ms)
                        span.set_attribute("tick_to_snapshot_ms", snap.latency_ms)
                        span.set_attribute("nav", snap.nav)
                        snap = replace(snap, traceparent=telemetry.inject(span))
                        span.end()
                    # adaptive coalescing: back off when compute exceeds budget, recover after
                    if snap.compute_ms > self.budget_ms:
                        self.interval_now = min(1.0, self.interval_now * 2)
                    else:
                        self.interval_now = max(self.interval, self.interval_now / 2)
                    bus.publish("risk.fast", snap)
        finally:
            task.cancel()
            bus.unsubscribe("ticks.norm", ticks)
