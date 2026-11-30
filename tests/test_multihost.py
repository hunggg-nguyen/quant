"""Multi-host infrastructure tests against real Postgres + Redis (`make multihost-up`). Auto-skipped otherwise."""
import asyncio
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lab.config import Config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.open import open_store
from lab.positions.store import PositionStore, VersionConflict
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.lease import LeaderGate
from lab.stream.normalize import Normalizer
from lab.stream.redis_lease import RedisLease, open_lease
from tests.test_gateway2 import snap, wait

REDIS = "redis://127.0.0.1:16379/15"
PWFILE = Path(__file__).resolve().parents[1] / "deploy" / ".pg_password"


def pg_url():
    return f"postgresql://lab:{PWFILE.read_text().strip()}@127.0.0.1:15432/lab" if PWFILE.exists() else None


def pg_up():
    try:
        import psycopg
        u = pg_url()
        return bool(u) and psycopg.connect(u, connect_timeout=2).close() is None
    except Exception:  # noqa: BLE001
        return False


def redis_up():
    try:
        import redis
        return bool(redis.Redis.from_url(REDIS, socket_connect_timeout=1).ping())
    except Exception:  # noqa: BLE001
        return False


needs_pg = pytest.mark.skipif(not pg_up(), reason="no Postgres (make multihost-up)")
needs_redis = pytest.mark.skipif(not redis_up(), reason="no Redis (make multihost-up)")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=needs_pg)])
def make_store(request, tmp_path):
    if request.param == "sqlite":
        f = tmp_path / "s.sqlite"
        return lambda: PositionStore(f)
    return lambda: open_store(pg_url())


def pf():
    return f"t{uuid.uuid4().hex[:10]}"                       # unique portfolio => reruns never collide


# --------------------------------------------------------------------- store contract (both backends)
def test_store_contract_on_every_backend(make_store):
    s, p = make_store(), pf()
    s.seed(p, {"A": 10.0}, 1000.0)
    s.seed(p, {"A": 999.0}, 5.0)                                          # restart re-seed is a no-op
    opt = "A|2027-06-18|C|100"
    e1, c1 = s.append(p, "TRADE", f"{p}-t1", "B", 2.0, 50.0)
    assert (c1, s.append(p, "TRADE", f"{p}-t1", "B", 2.0, 50.0)[1]) == (True, False)
    with pytest.raises(VersionConflict):
        s.append(p, "TRADE", f"{p}-t2", "B", 1.0, 10.0, expected_version=1)
    s.append(p, "IV", f"{p}-iv", opt, price=0.4)
    s.append(p, "LIMIT", f"{p}-lm", "leverage", price=1.5)
    st = s.state(p)
    assert st.qty == {"A": 10.0, "B": 2.0} and st.cash == pytest.approx(900.0)
    assert st.iv == {opt: 0.4} and st.limits == {"leverage": 1.5} and st.version == e1.version + 2
    assert make_store().state(p) == st                                    # a second "host" sees identical state
    s.append(p, "TRADE", f"{p}-t3", "B", -2.0, 60.0)
    assert "B" not in s.state(p).qty
    q = pf()
    s.seed(q, {"A": 5.0}, 10.0)
    agg = s.aggregate([p, q])
    assert agg.qty["A"] == 15.0 and agg.cash == pytest.approx(s.state(p).cash + 10.0)


def test_concurrent_appends_are_serialized_and_idempotent(make_store):
    s, p = make_store(), pf()
    errs: list[Exception] = []

    def worker(k):
        st = make_store()                                                 # each thread = its own store/connection
        try:
            for i in range(20):
                st.append(p, "CASH", f"{p}-{k}-{i}", cash_delta=1.0)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs, errs[:2]
    st = s.state(p)
    assert st.version == 160 and st.cash == pytest.approx(160.0)          # every append landed exactly once
    import json
    versions = [e["version"] for e in json.loads(s.dump(p))]
    assert versions == list(range(1, 161))                                 # contiguous, strictly ordered
    created = []
    dup = f"{p}-same"

    def race():
        created.append(make_store().append(p, "CASH", dup, cash_delta=5.0)[1])
    rs = [threading.Thread(target=race) for _ in range(12)]
    [t.start() for t in rs]
    [t.join() for t in rs]
    assert created.count(True) == 1 and s.state(p).cash == pytest.approx(165.0)   # duplicate event applied once


@needs_pg
def test_postgres_reader_survives_a_dropped_connection():
    import psycopg
    s, p = open_store(pg_url()), pf()
    s.seed(p, {"A": 1.0}, 5.0)
    assert s.state(p).cash == 5.0
    with psycopg.connect(pg_url(), autocommit=True) as admin:              # kill every other session of ours
        admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename='lab' AND pid <> pg_backend_pid()")
    assert s.state(p).cash == 5.0                                          # reconnected transparently
    assert s.append(p, "CASH", f"{p}-after", cash_delta=1.0)[1] is True


# --------------------------------------------------------------------- Redis lease
@needs_redis
def test_redis_lease_exclusive_renew_expire_takeover_and_fencing():
    name = f"ing-{uuid.uuid4().hex[:6]}"
    a, b = RedisLease(REDIS, name, ttl=0.5), RedisLease(REDIS, name, ttl=0.5)
    assert a.acquire("a") == 1 and b.acquire("b") is None                  # exclusive
    assert a.acquire("a") == 1                                             # renewal keeps the epoch
    time.sleep(0.7)                                                        # a stops renewing => TTL expiry
    assert b.acquire("b") == 2 and a.acquire("a") is None                  # takeover bumps the fencing epoch
    b.release("b")
    assert a.acquire("a") == 3                                             # released => immediately available
    n = Normalizer(InMemoryBus())
    now = time.time()
    assert n.process(Tick("X", 1.0, 1.0, now, now, "s", 1, "1", epoch=3))
    assert not n.process(Tick("X", 1.0, 1.0, now, now, "s", 2, "2", epoch=2)) and n.stats["fenced"] == 1   # zombie leader
    assert isinstance(open_lease(REDIS, "x"), RedisLease) and open_lease("data/x.sqlite", "x").__class__.__name__ == "Lease"


def test_redis_unreachable_means_never_lead():
    dead = RedisLease("redis://127.0.0.1:1/0", "x", ttl=1)
    assert dead.acquire("me") is None                                      # can't prove leadership => don't lead


@needs_redis
def test_leader_gates_elect_one_and_fail_over_with_a_higher_epoch():
    name = f"gate-{uuid.uuid4().hex[:6]}"

    async def go():
        g1 = LeaderGate(RedisLease(REDIS, name, ttl=0.6), "h1")
        g2 = LeaderGate(RedisLease(REDIS, name, ttl=0.6), "h2")
        t1 = asyncio.create_task(g1.keep())
        await asyncio.sleep(0.1)
        t2 = asyncio.create_task(g2.keep())
        await asyncio.sleep(0.5)
        first = (g1.epoch, g2.epoch)
        t1.cancel()                                                        # leader host dies (releases in finally)
        await asyncio.sleep(1.5)
        second = (g1.epoch, g2.epoch)
        t2.cancel()
        return first, second
    (e1, e2), (_f1, f2) = asyncio.run(go())
    assert e1 == 1 and e2 is None                                          # exactly one leader
    assert f2 is not None and f2 > e1                                      # follower took over with a higher epoch


# --------------------------------------------------------------------- two "hosts" sharing Postgres
@needs_pg
def test_two_gateways_on_different_stores_see_each_others_trades():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800), columns=["A", "B"])
    p = pf()
    cfg = Config()
    cfg.live.interval, cfg.live.heartbeat_s, cfg.slow.enabled, cfg.live.model_refresh_s = 0.05, 0.2, False, 0

    def host():
        store = open_store(pg_url())
        store.seed(p, {"A": 60.0}, 4000.0)
        return TestClient(create_app(GatewayDeps(p, store, rets, pd.Series({"A": 100.0, "B": 100.0}), cfg, "none", set()))), store
    (ca, sa), (cb, sb) = host(), host()
    assert sa is not sb
    with ca, cb:
        wait(lambda: snap(ca) and snap(cb))
        assert ca.post("/api/trade", json={"symbol": "B", "qty": 7, "price": 100}).status_code == 200      # host A trades
        wait(lambda: (x := snap(cb)) and "B" in x["positions"] and x)                                     # host B's engine sees it
        assert snap(cb)["positions"]["B"]["qty"] == 7.0 and snap(cb)["nav"] == pytest.approx(snap(ca)["nav"], rel=1e-6)
        assert cb.post("/api/limits", json={"name": "leverage", "value": 1.2}).status_code == 200
        wait(lambda: ca.get("/api/state").json()["limits"] == {"leverage": 1.2})                          # and settings flow back
