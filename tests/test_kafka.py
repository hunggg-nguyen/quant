"""Integration tests against a real broker. Skipped automatically when none is running
(`make kafka-up` starts one on 127.0.0.1:19092)."""
import asyncio
import time
import uuid

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lab.config import Config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.store import PositionStore
from lab.stream.contracts import Tick

BOOT = "127.0.0.1:19092"


def broker_up() -> bool:
    try:
        from confluent_kafka.admin import AdminClient
        AdminClient({"bootstrap.servers": BOOT}).list_topics(timeout=2)
        return True
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not broker_up(), reason="no Kafka broker at 127.0.0.1:19092")


def test_roundtrip_ordering_per_key_and_backpressure():
    from lab.stream.kafka_bus import KafkaBus
    topic = f"t.{uuid.uuid4().hex[:8]}"

    async def go():
        bus = KafkaBus(BOOT, "test")
        bus.ensure_topics({topic: 3})
        q = bus.subscribe(topic, maxsize=100)
        await asyncio.sleep(3)                                  # consumer group join
        for i in range(60):
            bus.publish(topic, Tick("A" if i % 2 else "B", 100.0 + i, 1.0, float(i), float(i), "s", i + 1, str(i)))
        bus.flush()
        got = []
        end = time.time() + 15
        while len(got) < 60 and time.time() < end:
            try:
                got.append(await asyncio.wait_for(q.get(), 1))
            except TimeoutError:
                pass
        bus.close()
        return got
    got = asyncio.run(go())
    assert len(got) == 60
    for sym in "AB":                                            # per-key ordering preserved
        seqs = [t.seq for t in got if t.instrument == sym]
        assert seqs == sorted(seqs)


def test_full_pipeline_through_kafka_sim_feed():
    """sim ticks -> Kafka -> normalizer -> worker -> Kafka -> gateway -> REST, all via the broker."""
    from lab.stream.kafka_bus import KafkaBus
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800), columns=["A", "B"])
    cfg = Config()
    cfg.live.interval = 0.05
    cfg.live.heartbeat_s = 0.2
    cfg.slow.enabled = False
    cfg.live.model_refresh_s = 0
    store = PositionStore()
    store.seed("p", {"A": 60.0}, 4000.0)
    bus = KafkaBus(BOOT, f"it{uuid.uuid4().hex[:6]}")
    bus.ensure_topics()
    deps = GatewayDeps("p", store, rets, pd.Series({"A": 100.0, "B": 100.0}), cfg, "sim", {"A", "B"}, bus=bus)
    with TestClient(create_app(deps)) as c:
        end, snap = time.time() + 40, None
        while time.time() < end and snap is None:
            r = c.get("/api/snapshot")
            snap = r.json() if r.status_code == 200 else None
            time.sleep(0.3)
        assert snap is not None, "no snapshot arrived through Kafka"
        assert snap["nav"] > 0 and snap["schema_v"] == 1 and "A" in snap["positions"]
        assert c.post("/api/trade", json={"symbol": "B", "qty": 5, "price": 100}).status_code == 200
        end = time.time() + 20
        while time.time() < end and "B" not in (c.get("/api/snapshot").json().get("positions", {})):
            time.sleep(0.3)
        assert c.get("/api/snapshot").json()["positions"]["B"]["qty"] == 5.0
        assert c.get("/healthz").json()["ticks"]["ok"] > 0
    bus.close()


def test_multi_portfolio_through_kafka():
    """Two portfolios + the ALL aggregate, every snapshot routed through the broker."""
    from lab.stream.kafka_bus import KafkaBus
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800), columns=["A", "B"])
    cfg = Config()
    cfg.live.interval, cfg.live.heartbeat_s, cfg.slow.enabled, cfg.live.model_refresh_s = 0.05, 0.2, False, 0
    store = PositionStore()
    store.seed("p1", {"A": 60.0}, 4000.0)
    store.seed("p2", {"B": 30.0}, 1000.0)
    bus = KafkaBus(BOOT, f"mp{uuid.uuid4().hex[:6]}")
    bus.ensure_topics()
    deps = GatewayDeps("p1", store, rets, pd.Series({"A": 100.0, "B": 100.0}), cfg, "sim", {"A", "B"},
                       bus=bus, extra_names=["p2"])
    with TestClient(create_app(deps)) as c:
        end = time.time() + 45
        rows = {}
        while time.time() < end and not all(rows.get(n, {}).get("nav") for n in ("p1", "p2", "ALL")):
            rows = {r["name"]: r for r in c.get("/api/portfolios").json()}
            time.sleep(0.4)
        assert all(rows[n]["nav"] for n in ("p1", "p2", "ALL")), rows
        assert rows["ALL"]["nav"] == pytest.approx(rows["p1"]["nav"] + rows["p2"]["nav"], rel=2e-3)
        assert c.post("/api/trade", json={"portfolio": "p2", "symbol": "A", "qty": 5, "price": 100}).status_code == 200
        end = time.time() + 20
        while time.time() < end and "A" not in c.get("/api/snapshot", params={"portfolio": "p2"}).json().get("positions", {}):
            time.sleep(0.3)
        assert c.get("/api/snapshot", params={"portfolio": "p2"}).json()["positions"]["A"]["qty"] == 5.0
        assert c.get("/api/snapshot", params={"portfolio": "p1"}).json()["positions"]["A"]["qty"] == 60.0
    bus.close()
