import asyncio
import time

import numpy as np
import pandas as pd
import pytest

from lab.risk.var import VarSpec, var
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.ingest.coinbase import parse
from lab.stream.normalize import Normalizer
from lab.stream.riskworker import FastRiskWorker
from lab.stream.sim.generator import SimConfig
from lab.stream.sim.generator import run as sim_run


def tick(sym="A", px=100.0, seq=1, tid="1", src="s", ts=None):
    ts = ts or time.time()
    return Tick(sym, px, 1.0, ts, ts, src, seq, tid)


def test_normalizer_dedupe_order_bad_band():
    bus = InMemoryBus()
    dlq = bus.subscribe("dlq.ticks")
    n = Normalizer(bus)
    assert n.process(tick(seq=1, tid="a"))
    assert not n.process(tick(seq=2, tid="a"))                 # duplicate trade id
    assert not n.process(tick(seq=1, tid="b"))                 # out-of-order / stale seq
    assert not n.process(tick(px=float("nan"), seq=3, tid="c"))
    assert not n.process(tick(px=-5, seq=4, tid="d"))
    assert not n.process(tick(px=200, seq=5, tid="e"))         # +100% jump -> quarantined
    assert n.process(tick(px=101, seq=6, tid="f"))
    assert n.stats == {"ok": 2, "dup": 1, "bad": 2, "band": 1, "stale_seq": 1, "fenced": 0}
    assert dlq.qsize() == 3


def test_coinbase_parse():
    m = {"type": "ticker", "product_id": "BTC-USD", "price": "100.5", "last_size": "0.1",
         "sequence": 7, "trade_id": 9, "time": "2026-01-01T00:00:00.123456Z"}
    t = parse(m, 1.0)
    assert t and t.price == 100.5 and t.seq == 7 and t.trade_id == "9" and t.exchange_ts > 1e9
    assert parse({"type": "subscriptions"}, 1.0) is None


def mk_worker(**kw):
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800),
                     columns=["A", "B"])
    qty = pd.Series({"A": 60.0, "B": 40.0})
    return FastRiskWorker("p", qty, 100.0, r, pd.Series({"A": 100.0, "B": 100.0}), window=500, **kw), r


def test_fast_path_matches_batch_engine():
    w, r = mk_worker()
    snap = w.compute()
    mv = pd.Series({"A": 6000.0, "B": 4000.0})
    for m in ("historical", "parametric"):
        b = var(mv, r, VarSpec(method=m, window=500), cash=100.0)
        assert snap.var[m] == pytest.approx(b.var_pct_nav, rel=1e-9)
        assert snap.es[m] == pytest.approx(b.es_pct_nav, rel=1e-9)
    assert snap.nav == pytest.approx(10100.0)


def test_nav_and_pnl_follow_prices_and_staleness():
    w, _ = mk_worker(stale_after=5.0)
    now = time.time()
    w.on_tick(tick("A", 110.0, ts=now))
    s = w.compute(now)
    assert s.nav == pytest.approx(60 * 110 + 40 * 100 + 100)
    assert s.pnl_since_start == pytest.approx(600.0) and "B" in s.stale and "A" not in s.stale
    assert w.compute(now + 60).unreliable is True       # everything stale -> flagged, not silent


def test_unknown_instrument_ignored_and_dirty_flag():
    w, _ = mk_worker()
    w.on_tick(tick("ZZZ", 1.0))
    assert not w.dirty
    w.on_tick(tick("A", 101.0))
    assert w.dirty


def test_pipeline_coalesces_latest_wins_and_survives_faults():
    async def go():
        bus = InMemoryBus()
        norm = Normalizer(bus)
        w, _ = mk_worker(interval=0.05)
        snaps, raw = bus.subscribe("risk.fast"), bus.subscribe("ticks.raw")
        ts = [asyncio.create_task(norm.run(raw)), asyncio.create_task(w.run(bus))]
        cfg = SimConfig({"A": 100.0, "B": 100.0}, rate_hz=2000, n_ticks=1000,
                        p_dup=0.05, p_bad=0.02, p_reorder=0.05)
        await sim_run(bus, cfg)
        await asyncio.sleep(0.2)
        for t in ts:
            t.cancel()
        return norm, snaps, w
    norm, snaps, w = asyncio.run(go())
    assert norm.stats["dup"] > 0 and norm.stats["bad"] > 0 and norm.stats["stale_seq"] > 0
    assert 1 < snaps.qsize() < 200            # ~1000 ticks coalesced into far fewer snapshots
    last = None
    while not snaps.empty():
        last = snaps.get_nowait()
    assert last is not None and np.isfinite(last.nav) and last.nav > 0
    assert last.nav == pytest.approx(float(w.qty @ w.px + w.cash), rel=1e-9)  # latest-wins state


from lab.config import Config
from lab.positions.store import PositionStore
from lab.stream.engine import Engine, EngineDeps, UniverseUnavailable


def _engine(n=200, source="none", fn=None):
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.01, (n, 2)), columns=["A", "B"])
    store = PositionStore()
    store.seed("p", {"A": 1.0}, 1000.0)
    deps = EngineDeps("p", store, rets, pd.Series({"A": 100.0, "B": 50.0}), Config(), source,
                      add_symbol_fn=fn)
    return Engine(InMemoryBus(), deps)


def _prices(n, seed=1):
    return pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n))))


def test_add_symbol_existing_and_unconfigured():
    async def go():
        e = _engine()
        assert await e.add_symbol("A") is False
        with pytest.raises(UniverseUnavailable):
            await e.add_symbol("NEW")
    asyncio.run(go())


def test_add_symbol_rejects_short_overlap():
    async def go():
        e = _engine(fn=lambda s: (_prices(30), 101.0))
        with pytest.raises(ValueError, match="overlapping return observations"):
            await e.add_symbol("NEW")
        assert "NEW" not in e.deps.rets.columns
    asyncio.run(go())


def test_add_symbol_extends_model_and_triggers_rebuild_without_feed_restart():
    async def go():
        e = _engine(fn=lambda s: (_prices(200), 123.0))
        ev = e._rebuild["p"] = asyncio.Event()
        assert await e.add_symbol("NEW") is True
        assert "NEW" in e.deps.rets.columns and e.deps.last["NEW"] == 123.0
        assert ev.is_set() and e.ingest_tasks == []
    asyncio.run(go())


def test_add_symbol_crypto_restarts_feed_and_drops_cancelled_tasks():
    async def go():
        e = _engine(source="coinbase", fn=lambda s: (_prices(200), 5.0))
        old = asyncio.create_task(asyncio.sleep(3600))
        e.ingest_tasks, e.tasks = [old], [old]
        new = asyncio.create_task(asyncio.sleep(3600))
        e._ingest_tasks = lambda: [new]
        assert await e.add_symbol("ZZ-USD") is True
        await asyncio.sleep(0)
        assert old.cancelled() and old not in e.tasks and new in e.tasks
        assert "ZZ-USD" in e.deps.live_syms
        new.cancel()
    asyncio.run(go())
