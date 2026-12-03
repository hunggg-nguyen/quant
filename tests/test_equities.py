import asyncio
import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
import websockets

from lab.config import Config
from lab.positions.store import PositionStore
from lab.stream.bus import InMemoryBus
from lab.stream.engine import Engine, EngineDeps
from lab.stream.ingest import equities
from lab.stream.normalize import Normalizer
from lab.stream.riskworker import FastRiskWorker
from lab.stream.sessions import is_equity_symbol, us_equity_open


def ts(s):
    return datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp()


# ------------------------------------------------------------------ parsers
def test_alpaca_parse_arrays_skips_noise_and_malformed():
    msg = [{"T": "success", "msg": "authenticated"},
           {"T": "t", "S": "AAPL", "i": 96921, "p": 126.55, "s": 100, "t": "2026-11-17T15:51:44.208Z"},
           {"T": "t", "S": "SPY", "i": 5, "s": 1, "t": "2026-11-17T15:51:45Z"},            # no price
           {"T": "q", "S": "AAPL", "bp": 1.0},
           {"T": "t", "S": "MSFT", "i": 7, "p": "412.1", "s": 3, "t": "2026-11-17T15:51:46Z"}]
    out = equities.alpaca_parse(msg, 5.0)
    assert [(t.instrument, t.price, t.trade_id, t.source) for t in out] == [
        ("AAPL", 126.55, "96921", "alpaca"), ("MSFT", 412.1, "7", "alpaca")]
    assert out[0].exchange_ts == pytest.approx(ts("2026-11-17T15:51:44.208"))
    assert equities.alpaca_parse([{"T": "success"}], 1.0) is None and equities.alpaca_parse("junk", 1.0) is None


def test_finnhub_parse_trades_pings_and_synthetic_ids():
    assert equities.finnhub_parse({"type": "ping"}, 1.0) is None
    msg = {"type": "trade", "data": [{"p": 189.5, "s": "AAPL", "t": 1763391000123, "v": 10},
                                      {"p": 189.6, "s": "AAPL", "t": 1763391000456, "v": 5}, {"s": "X"}]}
    out = equities.finnhub_parse(msg, 9.0)
    assert len(out) == 2 and out[0].exchange_ts == pytest.approx(1763391000.123) and out[0].source == "finnhub"
    assert out[0].trade_id != out[1].trade_id
    n = Normalizer(InMemoryBus())
    assert n.process(out[0]) and not n.process(out[0])                                    # overlap deduped by synthetic id


# ------------------------------------------------------------------ sessions
def test_us_equity_sessions_holidays_and_non_equities():
    assert us_equity_open("AAPL", ts("2026-11-17T15:00:00"))                               # Tue 10:00 ET
    assert not us_equity_open("AAPL", ts("2026-11-17T22:00:00"))                           # after close
    assert not us_equity_open("SPY", ts("2026-11-21T15:00:00"))                            # Saturday
    assert not us_equity_open("SPY", ts("2026-11-26T15:00:00"))                            # Thanksgiving
    assert not us_equity_open("SPY", ts("2026-11-27T18:30:00"))                            # half-day (closes 13:00 ET)
    assert us_equity_open("BTC-USD", ts("2026-11-21T15:00:00")) and us_equity_open("EURUSD=X", ts("2026-11-21T15:00:00"))
    assert is_equity_symbol("AAPL") and not is_equity_symbol("BTC-USD") and not is_equity_symbol("SPY|2027-06-18|C|1")


def mk_worker(session_fn=None, live=("A", "B")):
    r = pd.DataFrame(np.random.default_rng(0).multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 600), columns=["A", "B"])
    return FastRiskWorker("p", pd.Series({"A": 60.0, "B": 40.0}), 100.0, r, pd.Series({"A": 100.0, "B": 100.0}),
                          window=500, stale_after=1.0, live_symbols=set(live), session_fn=session_fn)


def test_closed_market_is_not_stale_but_open_silence_is():
    w = mk_worker(session_fn=lambda s, now: s != "A")                 # A's market is shut, B's is open
    s = w.compute(time.time() + 30)                                   # 30 s with no ticks at all
    assert s.closed == ["A"] and set(s.stale) == {"B"}               # silent-but-closed A is fine; B is genuinely stale
    assert s.unreliable is True                                       # B holds 40% of exposure and is stale
    w2 = mk_worker(session_fn=lambda s, now: False)                  # whole market closed (weekend)
    s2 = w2.compute(time.time() + 30)
    assert set(s2.closed) == {"A", "B"} and s2.stale == {} and s2.unreliable is False
    w3 = mk_worker(session_fn=None)                                   # no session logic (crypto/sim): silence = stale
    assert set(w3.compute(time.time() + 30).stale) == {"A", "B"} and w3.compute().closed == []


# ------------------------------------------------------------------ fake venue servers
async def serve(handler):
    return await websockets.serve(handler, "127.0.0.1", 0)


def test_alpaca_end_to_end_auth_subscribe_trades_over_a_websocket():
    seen = {}

    async def handler(ws):
        await ws.send(json.dumps([{"T": "success", "msg": "connected"}]))
        auth = json.loads(await ws.recv())
        seen["auth"] = auth
        await ws.send(json.dumps([{"T": "success", "msg": "authenticated"}]))
        seen["sub"] = json.loads(await ws.recv())
        await ws.send(json.dumps([{"T": "t", "S": "AAPL", "i": 1, "p": 200.0, "s": 10, "t": "2026-11-17T15:00:00Z"},
                                  {"T": "t", "S": "SPY", "i": 2, "p": 600.0, "s": 5, "t": "2026-11-17T15:00:01Z"}]))
        await asyncio.sleep(5)

    async def go():
        srv = await serve(handler)
        bus = InMemoryBus()
        out, status = bus.subscribe("ticks.raw"), bus.subscribe("feed.status")
        task = asyncio.create_task(equities.run_alpaca(bus, ["AAPL", "SPY"], url=f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}",
                                                       key="K", secret="S", open_timeout=1))
        await asyncio.sleep(1.0)
        task.cancel()
        srv.close()
        return [out.get_nowait() for _ in range(out.qsize())], [status.get_nowait()[1] for _ in range(status.qsize())]
    ticks, st = asyncio.run(go())
    assert seen["auth"] == {"action": "auth", "key": "K", "secret": "S"}
    assert seen["sub"] == {"action": "subscribe", "trades": ["AAPL", "SPY"]}
    assert [(t.instrument, t.price) for t in ticks] == [("AAPL", 200.0), ("SPY", 600.0)] and "connected" in st


def test_alpaca_bad_credentials_stop_cleanly_without_a_retry_storm():
    connects = []

    async def handler(ws):
        connects.append(1)
        await ws.send(json.dumps([{"T": "success", "msg": "connected"}]))
        await ws.recv()
        await ws.send(json.dumps([{"T": "error", "code": 402, "msg": "auth failed"}]))
        await asyncio.sleep(1)

    async def go():
        srv = await serve(handler)
        bus = InMemoryBus()
        status = bus.subscribe("feed.status")
        await asyncio.wait_for(equities.run_alpaca(bus, ["AAPL"], url=f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}",
                                                   key="bad", secret="bad", base_delay=0.01, open_timeout=1), 5)
        await asyncio.sleep(0.3)
        srv.close()
        return [status.get_nowait()[1] for _ in range(status.qsize())]
    st = asyncio.run(go())                                            # run_alpaca RETURNED (did not loop forever)
    assert "auth_failed" in st and len(connects) == 1


def test_missing_credentials_report_and_stay_idle(monkeypatch):
    for k in ("ALPACA_KEY_ID", "ALPACA_SECRET_KEY", "FINNHUB_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    async def go():
        bus = InMemoryBus()
        status = bus.subscribe("feed.status")
        await asyncio.wait_for(equities.run_alpaca(bus, ["AAPL"], url="ws://127.0.0.1:1"), 2)
        await asyncio.wait_for(equities.run_finnhub(bus, ["AAPL"], url="ws://127.0.0.1:1"), 2)
        return [status.get_nowait()[:2] for _ in range(status.qsize())]
    assert asyncio.run(go()) == [("alpaca", "no_credentials"), ("finnhub", "no_credentials")]


def test_finnhub_end_to_end_token_subscriptions_pings_and_reconnect_dedupe():
    seen = {"paths": [], "subs": []}
    frames = {"type": "trade", "data": [{"p": 100.5, "s": "AAPL", "t": 1763391000123, "v": 10}]}

    async def handler(ws):
        seen["paths"].append(ws.request.path)
        for _ in range(2):
            seen["subs"].append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "ping"}))
        await ws.send(json.dumps(frames))
        if len(seen["paths"]) == 1:
            await ws.close(code=1011)                                 # drop: client must reconnect and resubscribe
        else:
            await ws.send(json.dumps(frames))                         # same trade replayed after reconnect
            await asyncio.sleep(3)

    async def go():
        srv = await serve(handler)
        bus = InMemoryBus()
        n = Normalizer(bus)
        raw, out = bus.subscribe("ticks.raw"), bus.subscribe("ticks.norm")
        t1 = asyncio.create_task(n.run(raw))
        t2 = asyncio.create_task(equities.run_finnhub(bus, ["AAPL", "SPY"], url=f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}",
                                                      token="TOK", base_delay=0.02, open_timeout=1))
        await asyncio.sleep(1.5)
        for t in (t1, t2):
            t.cancel()
        srv.close()
        return [out.get_nowait() for _ in range(out.qsize())], n.stats
    ticks, stats = asyncio.run(go())
    assert all("token=TOK" in p for p in seen["paths"]) and len(seen["paths"]) >= 2
    assert seen["subs"][:2] == [{"type": "subscribe", "symbol": "AAPL"}, {"type": "subscribe", "symbol": "SPY"}]
    assert len(ticks) == 1 and ticks[0].price == 100.5 and stats["dup"] >= 1            # replay after reconnect deduped


def test_engine_routes_symbols_to_the_right_sources(monkeypatch):
    calls = {}

    async def fake(name, bus, syms, **kw):
        calls[name] = list(syms)

    async def cb(bus, syms, **kw):
        await fake("coinbase", bus, syms)

    async def al(bus, syms, **kw):
        await fake("alpaca", bus, syms)

    async def fh(bus, syms, **kw):
        await fake("finnhub", bus, syms)
    monkeypatch.setattr("lab.stream.engine.coinbase.run", cb)
    monkeypatch.setattr("lab.stream.engine.equities.run_alpaca", al)
    monkeypatch.setattr("lab.stream.engine.equities.run_finnhub", fh)

    async def go(source):
        calls.clear()
        r = pd.DataFrame(np.zeros((70, 4)), columns=["BTC-USD", "AAPL", "SPY", "EURUSD=X"])
        d = EngineDeps("p", PositionStore(), r, pd.Series(1.0, index=r.columns), Config(), source,
                       {"BTC-USD", "AAPL", "SPY", "EURUSD=X"})
        eng = Engine(InMemoryBus(), d)
        for t in eng._ingest_tasks():
            await t
        return dict(calls)
    assert asyncio.run(go("coinbase,alpaca")) == {"coinbase": ["BTC-USD"], "alpaca": ["AAPL", "SPY"]}   # FX excluded from both
    assert asyncio.run(go("finnhub")) == {"finnhub": ["AAPL", "SPY"]}
    assert asyncio.run(go("none")) == {}


def test_session_out_of_range_assumes_open_but_real_bugs_surface(monkeypatch):
    import lab.stream.sessions as S

    class Cal:
        def __init__(self, exc): self.exc = exc
        def is_open_on_minute(self, *a, **k): raise self.exc
    monkeypatch.setattr(S, "_xnys", lambda: Cal(ValueError("out of bounds")))
    assert S.us_equity_open("SPY", 0.0) is True
    monkeypatch.setattr(S, "_xnys", lambda: Cal(TypeError("bug")))
    with pytest.raises(TypeError):
        S.us_equity_open("SPY", 0.0)
