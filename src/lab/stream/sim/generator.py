"""Synthetic tick generator (GBM) with optional fault injection, for tests and load."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace

import numpy as np

from lab import telemetry
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick


@dataclass
class SimConfig:
    start: dict[str, float]
    vol_per_s: float = 0.0005
    rate_hz: float = 200.0
    seed: int = 1
    p_dup: float = 0.0
    p_bad: float = 0.0
    p_reorder: float = 0.0
    n_ticks: int | None = None
    batch: int = 1                  # ticks emitted per loop iteration (high-rate load tests)
    _id: int = field(default=0, init=False)


async def run(bus: InMemoryBus, cfg: SimConfig) -> None:
    rng = np.random.default_rng(cfg.seed)
    px = dict(cfg.start)
    syms = list(px)
    seq = dict.fromkeys(syms, 0)
    n, prev = 0, None
    chunk = max(1, cfg.batch)
    while cfg.n_ticks is None or n < cfg.n_ticks:
        # random numbers drawn per chunk (vectorized): per-tick numpy calls would cap the rate near 15k/s
        idx = rng.integers(len(syms), size=chunk)
        steps = np.exp(rng.normal(0, cfg.vol_per_s, chunk))
        u = rng.random((chunk, 4))
        now = time.time()
        for k in range(chunk):
            if cfg.n_ticks is not None and n >= cfg.n_ticks:
                break
            s = syms[idx[k]]
            px[s] *= float(steps[k])
            seq[s] += 1
            price = px[s]
            if u[k, 0] < cfg.p_bad:
                price = float("nan") if u[k, 1] < 0.5 else -1.0
            t = Tick(s, price, 0.01, now, now, "sim", seq[s], f"{s}-{seq[s]}")
            out = [t]
            if u[k, 2] < cfg.p_dup:
                out.append(t)
            if prev is not None and u[k, 3] < cfg.p_reorder:
                out = [*out, replace(prev, trade_id=f"{prev.trade_id}L")]  # late tick, new id
            prev = t
            for m in out:
                bus.publish("ticks.raw", telemetry.stamp(m))
            n += 1
        await asyncio.sleep(chunk / cfg.rate_hz)
