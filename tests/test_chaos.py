"""Network-fault tests for the ingest path: silent stalls, blackholes and reset storms."""
import asyncio
import json
import time

import websockets

from lab.stream.bus import InMemoryBus
from lab.stream.ingest import coinbase
from lab.stream.normalize import Normalizer
from tests.chaos import ChaosProxy


async def feed_server():
    counter = {"id": 0}

    async def handler(ws):
        await ws.recv()                                   # subscribe
        while True:
            counter["id"] += 1
            await ws.send(json.dumps({"type": "ticker", "product_id": "BTC-USD", "price": "100",
                                      "last_size": "1", "sequence": counter["id"], "trade_id": counter["id"],
                                      "time": "2026-01-01T00:00:00Z"}))
            await asyncio.sleep(0.02)
    return await websockets.serve(handler, "127.0.0.1", 0), counter


def test_ingest_survives_blackhole_and_reset_storm():
    async def go():
        srv, _ = await feed_server()
        proxy = ChaosProxy(srv.sockets[0].getsockname()[1])
        await proxy.start()
        bus = InMemoryBus()
        norm = Normalizer(bus)
        raw, out, status = bus.subscribe("ticks.raw"), bus.subscribe("ticks.norm"), bus.subscribe("feed.status")
        tasks = [asyncio.create_task(norm.run(raw)),
                 asyncio.create_task(coinbase.run(bus, ["BTC-USD"], stall_s=0.4, url=f"ws://127.0.0.1:{proxy.port}",
                                                  base_delay=0.02, gap_fill=False, open_timeout=0.5))]
        timeline = {}

        async def count_for(sec):
            n0 = out.qsize()
            await asyncio.sleep(sec)
            return out.qsize() - n0
        timeline["healthy"] = await count_for(1.0)
        proxy.mode = "blackhole"                           # silent stall: TCP stays up, nothing flows
        timeline["blackhole"] = await count_for(2.0)
        proxy.mode = "pass"
        proxy.drop_all()
        t0 = time.time()
        while out.qsize() == sum(timeline.values()) and time.time() - t0 < 10:
            await asyncio.sleep(0.05)
        timeline["recovery_s"] = time.time() - t0
        for _ in range(8):                                  # reset storm: connections killed repeatedly
            proxy.mode = "reset"
            proxy.drop_all()
            await asyncio.sleep(0.15)
        proxy.mode = "pass"
        n_before = out.qsize()
        await asyncio.sleep(2.0)
        timeline["after_storm"] = out.qsize() - n_before
        states = []
        while not status.empty():
            states.append(status.get_nowait()[1])
        ids = []
        while not out.empty():
            ids.append(int(out.get_nowait().trade_id))
        for t in tasks:
            t.cancel()
        proxy_conns = len(proxy.conns)
        await proxy.stop()
        srv.close()
        return timeline, states, ids, norm.stats, proxy_conns
    tl, states, ids, stats, _ = asyncio.run(go())
    assert tl["healthy"] > 20                              # ~50 ticks/s flowing
    assert tl["blackhole"] <= 3                            # blackhole really stopped the flow
    assert tl["recovery_s"] < 5, tl                        # watchdog + reconnect restored it
    assert tl["after_storm"] > 20                          # survived the reset storm
    assert states.count("reconnecting") >= 3 and states.count("connected") >= 2
    assert len(ids) == len(set(ids)) and ids == sorted(ids)   # no duplicates, still ordered after reconnects
    assert stats["bad"] == 0 and stats["band"] == 0
