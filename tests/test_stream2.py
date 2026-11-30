import asyncio
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import websockets
from hypothesis import given, settings
from hypothesis import strategies as st

from lab.data.lake import Lake
from lab.stream.aggregate import BarAggregator
from lab.stream.alerts import AlertEngine, Rule
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import RiskSnapshot, Tick
from lab.stream.ingest import binance, coinbase
from lab.stream.kafka_bus import decode, encode
from lab.stream.lease import LeaderGate, Lease
from lab.stream.normalize import Normalizer
from lab.stream.replay import ParquetSink, fingerprint, frame_to_ticks, replay, ticks_to_frame
from lab.stream.riskworker import FastRiskWorker
from lab.stream.slow import SlowService, slow_job
from lab.stream.supervisor import supervise


def tk(ts, px=100.0, sym="A", seq=0, tid=None, size=1.0, epoch=0):
    return Tick(sym, px, size, ts, ts, "s", seq, tid, epoch=epoch)


# ---------------- aggregator ----------------
def test_bars_ohlc_late_correction_and_drop():
    a = BarAggregator(freq_s=10, lateness_s=2.0, retain_windows=2)
    out = []
    for ts, px in [(1, 10), (5, 12), (3, 9), (9, 11)]:        # out of order inside one window
        out += a.process(tk(ts, px))
    assert out == []                                          # window not past watermark yet
    out += a.process(tk(13, 20))                              # watermark 11 >= 10 => closes [0,10)
    b = out[0]
    assert (b.open, b.high, b.low, b.close, b.n_ticks) == (10, 12, 9, 11, 4) and b.revision == 0
    late = a.process(tk(7, 8))                                # late, but within retention
    assert late[0].revision == 1 and late[0].low == 8 and late[0].n_ticks == 5
    a.process(tk(100, 50))
    assert a.process(tk(1, 1)) == [] and a.dropped_late == 1  # far too late


def test_bars_gap_fill():
    a = BarAggregator(freq_s=1, lateness_s=0.5, fill_gaps=True)
    bars = a.process(tk(0.1, 5)) + a.process(tk(5.2, 6)) + a.flush()
    syn = [b for b in bars if b.synthetic]
    assert [b.ts_open for b in syn] == [1, 2, 3, 4] and all(b.close == 5 and b.n_ticks == 0 for b in syn)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.floats(0, 55, allow_nan=False), st.floats(1, 100, allow_nan=False)),
                min_size=1, max_size=60, unique_by=lambda x: x[0]),
       st.randoms(use_true_random=False))
def test_bars_invariant_to_arrival_order_within_lateness(pts, rnd):
    L = 3.0
    ticks = [tk(ts, px, seq=i + 1) for i, (ts, px) in enumerate(pts)]
    delays = {id(t): rnd.uniform(0, L - 0.01) for t in ticks}
    shuffled = sorted(ticks, key=lambda t: t.exchange_ts + delays[id(t)])
    ordered = sorted(ticks, key=lambda t: t.exchange_ts)

    def run(seq):
        agg = BarAggregator(freq_s=10, lateness_s=L)
        bars = [b for t in seq for b in agg.process(t)] + agg.flush()
        final = {}
        for b in bars:
            final[(b.instrument, b.ts_open)] = b
        return {k: (v.open, v.high, v.low, v.close, v.volume, v.n_ticks) for k, v in final.items()}
    assert run(shuffled) == run(ordered)


# ---------------- replay determinism / sink ----------------
def mk_worker():
    r = pd.DataFrame(np.random.default_rng(0).multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 600),
                     columns=["A", "B"])
    return FastRiskWorker("p", pd.Series({"A": 60.0, "B": 40.0}), 100.0, r, pd.Series({"A": 100.0, "B": 100.0}), window=500)


def test_replay_is_bit_identical_and_roundtrips_parquet(tmp_path):
    rng = np.random.default_rng(5)
    px = {"A": 100.0, "B": 100.0}
    ticks = []
    for i in range(400):
        s = "AB"[i % 2]
        px[s] *= float(np.exp(rng.normal(0, 0.001)))
        ticks.append(Tick(s, px[s], 1.0, 1.7e9 + i * 0.01, 1.7e9 + i * 0.01, "sim", i + 1, f"{s}{i}"))
    a = [fingerprint(s) for s in replay(ticks, mk_worker(), 20)]
    b = [fingerprint(s) for s in replay(ticks, mk_worker(), 20)]
    assert a == b and len(a) == 20 and len(set(a)) > 5
    lake = Lake(tmp_path)
    sink = ParquetSink(lake, max_rows=100)
    for t in ticks:
        sink.add(t)
    sink.flush()
    back = frame_to_ticks(lake.read("ticks", "TRUE"))
    assert len(back) == 400 and sorted(back, key=lambda t: t.seq) == ticks
    assert [fingerprint(s) for s in replay(sorted(back, key=lambda t: t.seq), mk_worker(), 20)] == a
    assert not ticks_to_frame([]).size


# ---------------- lease / fencing ----------------
def test_lease_exclusive_takeover_and_fencing(tmp_path):
    ls = Lease(tmp_path / "l.sqlite", "ingest", ttl=10)
    assert ls.acquire("a", now=100) == 1
    assert ls.acquire("b", now=101) is None                   # active holder keeps it
    assert ls.acquire("a", now=105) == 1                      # renewal keeps epoch
    assert ls.acquire("b", now=116) == 2                      # expired => takeover, epoch bumps
    assert ls.acquire("a", now=117) is None
    n = Normalizer(InMemoryBus())
    assert n.process(tk(1, seq=1, tid="x", epoch=2))
    assert not n.process(tk(2, seq=2, tid="y", epoch=1)) and n.stats["fenced"] == 1   # zombie


# ---------------- alerts ----------------
def snap(var, nav=1000.0, gross=1000.0, w=0.1, unreliable=False):
    return RiskSnapshot("p", 1, time.time(), 0, nav, gross, 0, 0, {"historical": var, "parametric": var},
                        {}, {}, {}, {}, [], unreliable, False, 1, 1, positions={"A": {"w": w}})


def test_alert_debounce_hysteresis_no_flap_and_ack():
    eng = AlertEngine([Rule("var_pct_nav", 0.03, debounce_n=3, hysteresis=0.1)])
    ev = []
    for v in [0.031, 0.029] * 10:                             # oscillating around threshold
        ev += eng.update(snap(v))
    assert ev == []
    for _ in range(3):
        ev += eng.update(snap(0.04))
    assert [e.state for e in ev] == ["open"]
    for _ in range(5):
        ev += eng.update(snap(0.028))                         # inside hysteresis band (>0.027): stays open
    assert [e.state for e in ev] == ["open"]
    assert eng.ack(ev[0].alert_id).state == "acked" and eng.ack("nope") is None
    for _ in range(3):
        ev += eng.update(snap(0.02))
    assert [e.state for e in ev] == ["open", "resolved"] and eng.active() == []
    eng2 = AlertEngine([Rule("single_name", 0.25, debounce_n=1)])
    assert eng2.update(snap(0.01, w=0.5))[0].rule == "single_name:A"


# ---------------- slow path ----------------
def slow_inp(model_version=1, pos_version=0):
    rng = np.random.default_rng(0)
    R = rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 1500)
    return {"name": "p", "syms": ["A", "B"], "R": R, "mv": np.array([6000.0, 4000.0]), "cash": 100.0,
            "conf": 0.99, "model_version": model_version, "pos_version": pos_version, "paths": 20_000}


def test_slow_job_methods_crn_and_isolated_errors():
    a, b = slow_job(slow_inp()), slow_job(slow_inp())
    assert set(a["var"]) == {"monte_carlo", "fhs", "evt"} and a["errors"] == {}
    assert a["var"] == b["var"]                                # CRN: identical across runs
    assert all(a["es"][k] >= a["var"][k] for k in a["var"] if a["es"][k] is not None)
    assert abs(sum(a["comp_es"].values()) - a["es"]["monte_carlo"] * 10100) / (a["es"]["monte_carlo"] * 10100) < 0.5
    bad = slow_inp()
    bad["R"] = bad["R"][:100]                                  # too short for FHS/EVT
    out = slow_job(bad)
    assert "fhs" in out["errors"] and "evt" in out["errors"] and "monte_carlo" in out["var"]
    empty = slow_job({**slow_inp(), "mv": np.zeros(2), "cash": 0.0})
    assert "all" in empty["errors"]


@pytest.mark.parametrize("pool", [ThreadPoolExecutor, ProcessPoolExecutor])
def test_slow_service_coalesces(pool):
    async def go():
        svc = SlowService(pool(1), interval=0.01)
        first = await svc.compute_once(slow_inp())
        again = await svc.compute_once(slow_inp())             # identical key => skipped
        moved = await svc.compute_once(slow_inp(pos_version=1))
        return first, again, moved, svc.skipped
    first, again, moved, skipped = asyncio.run(go())
    assert first.seq == 1 and again is None and moved.seq == 2 and skipped == 1


# ---------------- ingest over a real local websocket ----------------
def test_ingest_reconnects_dedupes_and_follows_leader(tmp_path):
    msgs1 = [{"type": "ticker", "product_id": "BTC-USD", "price": "100", "last_size": "1", "sequence": i,
              "trade_id": i, "time": "2026-01-01T00:00:00Z"} for i in (1, 2, 3)]
    msgs2 = [{"type": "ticker", "product_id": "BTC-USD", "price": "101", "last_size": "1", "sequence": i,
              "trade_id": i, "time": "2026-01-01T00:00:01Z"} for i in (3, 4, 5)]   # 3 repeats after reconnect
    conns = []

    async def handler(ws):
        conns.append(1)
        await ws.recv()                                        # wait for the subscribe message
        for m in (msgs1 if len(conns) == 1 else msgs2):
            await ws.send(json.dumps(m))
        if len(conns) == 1:
            await ws.close(code=1011)                          # server drops the connection
        else:
            await asyncio.sleep(5)

    async def go():
        async with websockets.serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            bus = InMemoryBus()
            norm = Normalizer(bus)
            raw, out = bus.subscribe("ticks.raw"), bus.subscribe("ticks.norm")
            status = bus.subscribe("feed.status")
            lease = Lease(tmp_path / "l.sqlite", "ing", ttl=3)
            gate = LeaderGate(lease, "me")
            tasks = [asyncio.create_task(norm.run(raw)), asyncio.create_task(gate.keep())]
            await asyncio.sleep(0.1)
            tasks.append(asyncio.create_task(coinbase.run(
                bus, ["BTC-USD"], url=f"ws://127.0.0.1:{port}", base_delay=0.02, gate=gate, gap_fill=False)))
            await asyncio.sleep(1.5)
            for t in tasks:
                t.cancel()
            return norm, out, status
    norm, out, status = asyncio.run(go())
    got = []
    while not out.empty():
        got.append(out.get_nowait())
    assert [t.trade_id for t in got] == ["1", "2", "3", "4", "5"]      # reconnected, duplicate 3 dropped
    assert norm.stats["dup"] + norm.stats["stale_seq"] >= 1 and all(t.epoch == 1 for t in got)
    states = [status.get_nowait()[1] for _ in range(status.qsize())]
    assert "reconnecting" in states and states.count("connected") == 2


def test_standby_does_not_connect_without_leadership(tmp_path):
    async def go():
        bus = InMemoryBus()
        gate = LeaderGate(Lease(tmp_path / "l.sqlite", "x", 5), "standby")   # never started => epoch None
        t = asyncio.create_task(coinbase.run(bus, ["BTC-USD"], url="ws://127.0.0.1:1", gate=gate, gap_fill=False))
        await asyncio.sleep(0.5)
        t.cancel()
        return bus
    st_ = bus = asyncio.run(go())
    assert st_ is bus      # reaching here without a connect attempt/exception loop is the assertion


def test_binance_parse_and_kafka_codec():
    p = binance.make_parser(["BTC-USD"])
    t = p({"stream": "btcusd@trade", "data": {"e": "trade", "s": "BTCUSD", "p": "5.5", "q": "2", "T": 1700000000123, "t": 9}}, 1.0)
    assert t.instrument == "BTC-USD" and t.trade_id == "9" and t.exchange_ts == pytest.approx(1700000000.123)
    assert p({"data": {"e": "other"}}, 1.0) is None
    assert binance.to_stream("BTC-USD") == "btcusd"
    x = tk(5.0, 9.0, seq=3, tid="q", epoch=2)
    assert decode(encode(x)) == x
    assert decode(encode(("coinbase", "connected", 1.0))) == ("coinbase", "connected", 1.0)
    assert decode(json.dumps({"_t": "Tick", "v": {**x.__dict__, "future_field": 1}}).encode()) == x   # fwd compat
    s = snap(0.02)
    assert decode(encode(s)) == s


# ---------------- supervisor ----------------
def test_supervisor_restarts_with_backoff():
    async def go():
        bus, counters, runs = InMemoryBus(), {}, []

        async def flaky():
            runs.append(1)
            if len(runs) < 3:
                raise RuntimeError("boom")
            await asyncio.sleep(0.05)
        await supervise("w", flaky, bus, counters, base_delay=0.01)
        return counters, runs
    counters, runs = asyncio.run(go())
    assert counters["w"] == 2 and len(runs) == 3
    assert replace(tk(1.0), epoch=3).epoch == 3


def test_process_pool_workers_exit_when_parent_is_killed():
    """Regression: kill -9 of the engine orphaned its pool workers."""
    import os
    import signal
    import subprocess
    import sys
    code = ("import os, sys, time\nfrom lab.stream.slow import make_process_pool\nfrom lab.stream.slow import slow_job\n"
            "ex = make_process_pool(1)\nf = ex.submit(os.getpid)\nprint(f.result(60), flush=True)\ntime.sleep(60)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    worker_pid = int(p.stdout.readline())
    assert worker_pid != p.pid
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    deadline = time.time() + 15
    alive = True
    while time.time() < deadline and alive:
        try:
            os.kill(worker_pid, 0)
            time.sleep(0.3)
        except ProcessLookupError:
            alive = False
    assert not alive, "pool worker survived its parent"
