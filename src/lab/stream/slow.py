"""Slow-path risk: MC (common random numbers), FHS (GARCH), EVT, historical component ES.
Runs in an executor (process pool by default) so it never blocks the fast path."""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from lab.risk.extra import component_es, evt_var_es, fhs_var, monte_carlo_crn
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import SlowSnapshot


def _watch_parent(parent_pid: int) -> None:
    """Pool-worker initializer: exit if the engine dies (kill -9 would otherwise orphan workers)."""
    def loop() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(0)
            time.sleep(1.0)
    threading.Thread(target=loop, daemon=True, name="parent-watchdog").start()


def make_process_pool(workers: int) -> ProcessPoolExecutor:
    """Spawn-based pool (no forkserver, no fork-with-threads hazards) whose workers die with the parent."""
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                               initializer=_watch_parent, initargs=(os.getpid(),))


def slow_job(inp: dict[str, Any]) -> dict[str, Any]:
    """Pure function of its input (picklable; top-level for process pools)."""
    # Limit native threads to 1 inside spawn workers to avoid oversubscription
    # with the ProcessPoolExecutor.
    from lab.native import set_threads
    set_threads(1)
    t0 = time.perf_counter()
    syms: list[str] = inp["syms"]
    r = pd.DataFrame(inp["R"], columns=syms)
    mv = pd.Series(inp["mv"], index=syms)
    gamma = pd.Series(inp.get("gamma", np.zeros(len(syms))), index=syms)
    held = mv[(mv != 0) | (gamma != 0)]               # a delta-neutral straddle still carries gamma risk
    g_held = gamma.reindex(held.index)
    out: dict[str, Any] = {"var": {}, "es": {}, "comp_es": {}, "tail": {}, "errors": {}}
    cash, conf = inp["cash"], inp["conf"]
    if held.empty or held.sum() + cash <= 0:
        out["errors"]["all"] = "no positions or non-positive NAV"
    else:
        rr = r[held.index]
        jobs: dict[str, Callable[[], Any]] = {
            "monte_carlo": lambda: monte_carlo_crn(held, rr, conf, cash, inp.get("paths", 50_000),
                                                   inp["model_version"], g_held),
            "fhs": lambda: fhs_var(held, rr, conf, cash, gamma_usd=g_held),
        }
        for name, fn in jobs.items():
            try:
                res = fn()
                out["var"][name], out["es"][name] = res.var_pct_nav, res.es_pct_nav
            except Exception as e:  # noqa: BLE001 - isolate failures per method
                out["errors"][name] = f"{type(e).__name__}: {e}"
        try:
            nav = held.sum() + cash
            p = rr.to_numpy() @ (held.to_numpy() / nav) + 0.5 * (rr.to_numpy() ** 2) @ (g_held.to_numpy() / nav)
            v, es_v, xi, beta = evt_var_es(p, conf)
            out["var"]["evt"], out["es"]["evt"] = v, es_v
            out["tail"] = {"xi": xi, "beta": beta}
        except Exception as e:  # noqa: BLE001
            out["errors"]["evt"] = f"{type(e).__name__}: {e}"
        try:
            ce = component_es(held, rr, conf, cash)
            out["comp_es"] = {k: float(v) for k, v in ce["component_es"].items()}
        except Exception as e:  # noqa: BLE001
            out["errors"]["comp_es"] = f"{type(e).__name__}: {e}"
    out["compute_ms"] = (time.perf_counter() - t0) * 1000
    out["nan_safe"] = True
    for sect in ("var", "es"):
        out[sect] = {k: (None if not np.isfinite(v) else float(v)) for k, v in out[sect].items()}
    return out


class SlowService:
    def __init__(self, executor: Executor, interval: float = 10.0, timeout: float = 60.0,
                 nav_tol: float = 0.005) -> None:
        self.ex, self.interval, self.timeout, self.nav_tol = executor, interval, timeout, nav_tol
        self.seq = 0
        self.last_key: tuple[int, int, int] | None = None
        self.in_flight = False
        self.skipped = 0

    def _key(self, inp: dict[str, Any]) -> tuple[int, int, int]:
        nav = float(np.sum(inp["mv"]) + inp["cash"])
        bucket = round(np.log(max(nav, 1e-9)) / self.nav_tol)     # recompute on ~0.5% NAV moves
        return inp["model_version"], inp["pos_version"], bucket

    async def compute_once(self, inp: dict[str, Any]) -> SlowSnapshot | None:
        key = self._key(inp)
        if key == self.last_key or self.in_flight:            # coalesce identical / overlapping jobs
            self.skipped += 1
            return None
        self.in_flight = True
        try:
            loop = asyncio.get_running_loop()
            res = await asyncio.wait_for(loop.run_in_executor(self.ex, slow_job, inp), self.timeout)
        except TimeoutError:
            res = {"var": {}, "es": {}, "comp_es": {}, "tail": {}, "errors": {"all": "timeout"},
                   "compute_ms": self.timeout * 1000}
        finally:
            self.in_flight = False
        self.last_key = key
        self.seq += 1
        nav = float(np.sum(inp["mv"]) + inp["cash"])
        return SlowSnapshot(inp["name"], self.seq, time.time(), inp["model_version"], nav, res["var"],
                            res["es"], res["comp_es"], res["tail"], res["errors"], res["compute_ms"])

    async def run(self, bus: InMemoryBus, get_inputs: Callable[[], dict[str, Any]]) -> None:
        while True:
            snap = await self.compute_once(get_inputs())
            if snap:
                bus.publish("risk.slow", snap)
            await asyncio.sleep(self.interval)
