import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lab.config import Config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.store import PositionStore
from lab.stream.riskworker import FastRiskWorker


def rets(n=800, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], n), columns=["A", "B"])


def client(source="none", cfg=None, **kw):
    cfg = cfg or Config()
    cfg.live.interval = 0.05
    cfg.live.heartbeat_s = 0.05 if kw.pop("hb", True) else 60.0
    cfg.slow.enabled = kw.pop("slow", False)
    cfg.live.model_refresh_s = 0
    store = PositionStore()
    store.seed("p", {"A": 60.0}, 4000.0)
    deps = GatewayDeps("p", store, rets(), pd.Series({"A": 100.0, "B": 100.0}), cfg, source,
                       {"A", "B"} if source == "sim" else set(), market="A", **kw)
    return TestClient(create_app(deps)), deps


def wait(fn, timeout=8.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out waiting")


def snap(c):
    r = c.get("/api/snapshot")
    return r.json() if r.status_code == 200 else None


def test_leverage_limit_and_trade_reaches_snapshot():
    c, _ = client()
    with c:
        wait(lambda: snap(c))
        r = c.post("/api/trade", json={"symbol": "B", "qty": 200, "price": 100})
        assert r.status_code == 422 and r.json()["error"]["code"] == "LEVERAGE_LIMIT"
        assert c.post("/api/trade", json={"symbol": "A", "qty": -10, "price": 100}).status_code == 200   # de-risking ok
        assert c.post("/api/trade", json={"symbol": "B", "qty": 10, "price": 100}).status_code == 200
        s = wait(lambda: (x := snap(c)) and "B" in x["positions"] and x)
        assert s["positions"]["A"]["qty"] == 50.0 and s["nav"] == pytest.approx(10000.0)
        assert c.post("/api/cash", json={"amount": -50_000}).json()["error"]["code"] == "INSUFFICIENT_EQUITY"


def test_stress_corr_analytics_news():
    hp = pd.Series(np.linspace(100, 60, 200), index=pd.date_range("2020-01-01", periods=200, tz="UTC"))
    items = [{"title": "t", "link": "http://x", "published": 1.0, "source": "s"}]
    c, _ = client(hist_px={"A": hp}, adv=pd.Series({"A": 1000.0}), news_fn=lambda s: items)
    with c:
        wait(lambda: snap(c))
        r = c.get("/api/stress", params={"shock": "A:-0.1"}).json()
        assert r[0]["pnl"] == pytest.approx(-600.0)
        ms = c.get("/api/stress", params={"market_shock": -0.2}).json()
        assert ms[0]["pnl"] == pytest.approx(-1200.0, rel=0.02)             # market == A => beta 1
        sc = c.get("/api/stress", params={"scenario": "covid_2020"}).json()
        assert sc[0]["pnl"] < 0 and sc[0]["coverage"] == 1.0
        assert c.get("/api/stress", params={"scenario": "nope"}).json()["error"]["code"] == "UNKNOWN_SCENARIO"
        assert c.get("/api/stress", params={"shock": "garbage"}).status_code == 422
        co = c.get("/api/corr").json()
        assert co["symbols"] == ["A"] and co["matrix"] == [[1.0]]
        an = c.get("/api/analytics").json()
        assert an["factor"]["beta"] == pytest.approx(0.6, abs=1e-9)      # 60% invested, rest cash
        assert an["liquidity"]["A"]["days_to_liquidate"] == pytest.approx(60 / (0.2 * 1000))
        assert c.get("/api/news", params={"symbol": "A"}).json() == items
        assert c.get("/api/news", params={"symbol": "ZZ"}).status_code == 422


def test_news_provider_failure_is_502():
    def boom(_):
        raise RuntimeError("down")
    c, _ = client(news_fn=boom)
    with c:
        assert c.get("/api/news", params={"symbol": "A"}).status_code == 502


def test_alert_lifecycle_and_metrics():
    cfg = Config()
    cfg.limits.var_pct_nav = 1e-6              # guaranteed breach
    c, _ = client(cfg=cfg)
    with c:
        al = wait(lambda: [a for a in c.get("/api/alerts").json() if a["rule"] == "var_pct_nav"])
        assert al[0]["state"] == "open" and al[0]["severity"] == "warning"
        assert c.post(f"/api/alerts/{al[0]['alert_id']}/ack").status_code == 200
        wait(lambda: any(a["state"] == "acked" for a in c.get("/api/alerts").json()))
        assert c.post("/api/alerts/nope/ack").status_code == 404
        m = c.get("/metrics").text
        assert "lab_snapshots_total" in m and "lab_tick_to_snapshot_ms_bucket" in m and 'lab_ticks{status="ok"}' in m


def test_bars_and_slow_path_with_sim_feed():
    c, _ = client("sim", slow=True, executor_factory=lambda: ThreadPoolExecutor(1))
    c.app.router.lifespan_context  # noqa: B018
    with c:
        s = wait(lambda: c.get("/api/slow").status_code == 200 and c.get("/api/slow").json(), 20)
        assert "monte_carlo" in s["var"] and s["model_version"] == 1
        b = wait(lambda: (r := c.get("/api/bars/A").json()) and r, 15)
        assert b[0]["freq_s"] == 1 and b[0]["high"] >= b[0]["low"]
        assert c.get("/api/bars/ZZZ").status_code == 422


def test_worker_crash_restarts_from_event_log(monkeypatch):
    calls = {"n": 0}
    orig = FastRiskWorker.compute

    def flaky(self, now=None):
        calls["n"] += 1
        if calls["n"] == 2:                      # the recompute triggered by the trade
            raise RuntimeError("injected crash")
        return orig(self, now)
    monkeypatch.setattr(FastRiskWorker, "compute", flaky)
    c, deps = client()
    with c:
        wait(lambda: snap(c))
        assert c.post("/api/trade", json={"symbol": "B", "qty": 5, "price": 100}).status_code == 200
        wait(lambda: c.get("/healthz").json()["restarts"].get("worker", 0) >= 1)
        # state rebuilt from the log: the post-crash worker still has the trade
        s = wait(lambda: (x := snap(c)) and "B" in x["positions"] and x)
        assert s["positions"]["B"]["qty"] == 5.0 and s["positions"]["A"]["qty"] == 60.0
        assert deps.store.state("p").qty == {"A": 60.0, "B": 5.0}


def test_model_refresh_bumps_cov_version():
    c, deps = client()
    deps.refresh_fn = lambda: rets(seed=9)
    with c:
        v0 = wait(lambda: snap(c))["cov_version"]
        assert c.post("/api/model/refresh").json()["ok"]
        wait(lambda: snap(c)["cov_version"] == v0 + 1)
    c2, _ = client()
    with c2:
        assert c2.post("/api/model/refresh").status_code == 409          # no refresh_fn configured


def test_stale_detected_when_feed_goes_silent():
    cfg = Config()
    cfg.live.stale_after_s = 0.2
    c, _ = client("sim", cfg=cfg)            # sim feed ticks, then we stop it by pointing at a silent live set
    with c:
        wait(lambda: snap(c))
    c2, deps = client(cfg=Config())
    deps.live_syms = {"A", "B"}              # live symbols that never tick => must show stale, not "fine"
    deps.cfg.live.stale_after_s = 0.1
    with c2:
        s = wait(lambda: (x := snap(c2)) and x["stale"] and x)
        assert set(s["stale"]) == {"A", "B"}


def test_healthz_reports_stale_data_with_503():
    from lab.stream.bus import InMemoryBus
    from lab.stream.contracts import RiskSnapshot
    bus = InMemoryBus()
    cfg = Config()
    cfg.live.heartbeat_s = 0.05                       # staleness limit = 3*0.05 + 1 = 1.15 s
    store = PositionStore()
    store.seed("p", {"A": 1.0}, 0.0)
    deps = GatewayDeps("p", store, rets(), pd.Series({"A": 100.0, "B": 100.0}), cfg, "none", set(),
                       embedded=False, bus=bus)         # no engine: nothing publishes unless we do
    with TestClient(create_app(deps)) as c:
        r = c.get("/healthz")
        assert r.status_code == 200 and r.json()["state"] == "starting"
        bus.publish("risk.fast", RiskSnapshot("p", 1, time.time(), 0, 1.0, 1.0, 0, 0, {"historical": .01, "parametric": .01},
                                              {}, {}, {}, {}, [], False, False, 1, 1))
        wait(lambda: c.get("/healthz").json()["state"] == "ok")
        time.sleep(1.4)
        r = c.get("/healthz")
        assert r.status_code == 503 and r.json()["state"] == "stale" and r.json()["snapshot_age_s"] > 1.15


def test_stress_zero_market_variance_does_not_crash():
    """market_shock with constant market returns (zero variance) must return 200, not 500."""
    rng = np.random.default_rng(99)
    r = pd.DataFrame({
        "A": np.zeros(300),                        # zero variance market
        "B": rng.normal(0, 0.01, 300),
    })
    store = PositionStore()
    store.seed("p", {"A": 60.0, "B": 40.0}, 4000.0)
    cfg = Config()
    cfg.live.interval = 0.05
    cfg.slow.enabled = False
    deps = GatewayDeps("p", store, r, pd.Series({"A": 100.0, "B": 100.0}),
                       cfg, "sim", {"A", "B"}, market="A")
    with TestClient(create_app(deps)) as c:
        wait(lambda: snap(c))
        resp = c.get("/api/stress", params={"market_shock": -0.1})
        assert resp.status_code == 200
        result = resp.json()
        assert isinstance(result, list) and len(result) > 0


@pytest.mark.parametrize("params", [{"mc_paths": 10**9}, {"mc_paths": 1}, {"window": 5},
                                    {"window": 10**6}, {"confidence": 0.5}, {"confidence": 1.0}])
def test_backtest_rejects_out_of_range_params(params):
    c, _ = client()
    with c:
        r = c.get("/api/backtest", params=params)
        assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"


def test_api_key_guards_posts_and_ws(monkeypatch):
    monkeypatch.setenv("LAB_API_KEY", "k-123")
    c, _ = client()
    with c:
        assert c.get("/api/state").status_code == 200                       # reads stay open
        r = c.post("/api/cash", json={"amount": 1.0})
        assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"
        assert c.post("/api/cash", json={"amount": 1.0}, headers={"X-API-Key": "nope"}).status_code == 401
        assert c.post("/api/alerts/x/ack").status_code == 401               # parameterised route covered
        assert c.post("/api/cash", json={"amount": 1.0}, headers={"X-API-Key": "k-123"}).status_code == 200
        with pytest.raises(Exception), c.websocket_connect("/ws"):  # noqa: B017
            pass
        with c.websocket_connect("/ws?key=k-123") as ws:
            assert ws.receive_json()["t"] in {"fast", "slow", "alert", "status"}


def test_no_api_key_keeps_everything_open(monkeypatch):
    monkeypatch.delenv("LAB_API_KEY", raising=False)
    c, _ = client()
    with c:
        assert c.post("/api/cash", json={"amount": 1.0}).status_code == 200
