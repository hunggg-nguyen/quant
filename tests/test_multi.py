from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lab.config import Config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.store import PositionStore
from tests.test_gateway2 import rets, wait


def multi(cfg=None, slow=False, **kw):
    cfg = cfg or Config()
    cfg.live.interval, cfg.live.heartbeat_s = 0.05, 0.1
    cfg.slow.enabled, cfg.slow.interval, cfg.live.model_refresh_s = slow, 0.3, 0
    store = PositionStore()
    store.seed("p1", {"A": 60.0}, 4000.0)
    store.seed("p2", {"B": 30.0}, 1000.0)
    deps = GatewayDeps("p1", store, rets(), pd.Series({"A": 100.0, "B": 100.0}), cfg, "none", set(),
                       extra_names=["p2"], market="A", **kw)
    return TestClient(create_app(deps)), deps


def rows(c):
    return {r["name"]: r for r in c.get("/api/portfolios").json()}


def ready(c, names=("p1", "p2", "ALL")):
    return wait(lambda: (r := rows(c)) and all(n in r and r[n].get("nav") for n in names) and r)


def test_lists_portfolios_with_aggregate_and_isolated_state():
    c, _ = multi()
    with c:
        r = ready(c)
        assert set(r) == {"p1", "p2", "ALL"} and r["ALL"]["read_only"] and not r["p1"]["read_only"]
        assert r["p1"]["nav"] == pytest.approx(10_000.0) and r["p2"]["nav"] == pytest.approx(4_000.0)
        assert r["ALL"]["nav"] == pytest.approx(14_000.0)
        assert c.get("/api/state", params={"portfolio": "p2"}).json()["qty"] == {"B": 30.0}
        assert c.get("/api/state", params={"portfolio": "ALL"}).json()["qty"] == {"A": 60.0, "B": 30.0}
        assert c.get("/api/state").json()["portfolio"] == "p1"                       # default = primary
        assert c.get("/api/state", params={"portfolio": "nope"}).json()["error"]["code"] == "UNKNOWN_PORTFOLIO"
        s2 = c.get("/api/snapshot", params={"portfolio": "p2"}).json()
        assert s2["portfolio"] == "p2" and set(s2["positions"]) == {"B"}


def test_trades_stay_in_their_portfolio_and_roll_up_into_all():
    c, _ = multi()
    with c:
        ready(c)
        assert c.post("/api/trade", json={"portfolio": "p2", "symbol": "A", "qty": 5, "price": 100}).status_code == 200
        assert c.get("/api/state", params={"portfolio": "p1"}).json()["qty"] == {"A": 60.0}      # untouched
        assert c.get("/api/state", params={"portfolio": "p2"}).json()["qty"] == {"B": 30.0, "A": 5.0}
        wait(lambda: rows(c)["ALL"]["positions"] == 2 and
             c.get("/api/snapshot", params={"portfolio": "ALL"}).json()["positions"]["A"]["qty"] == 65.0)
        assert c.get("/api/snapshot", params={"portfolio": "p2"}).json()["nav"] == pytest.approx(4_000.0)  # at market
        for body in ({"portfolio": "ALL", "symbol": "A", "qty": 1}, ):
            r = c.post("/api/trade", json=body)
            assert r.status_code == 422 and r.json()["error"]["code"] == "READ_ONLY"
        assert c.post("/api/cash", json={"portfolio": "ALL", "amount": 5}).json()["error"]["code"] == "READ_ONLY"
        assert c.post("/api/trade", json={"portfolio": "zzz", "symbol": "A", "qty": 1}).status_code == 404
        assert c.post("/api/cash", json={"portfolio": "p2", "amount": 500}).status_code == 200
        wait(lambda: rows(c)["p2"]["nav"] == pytest.approx(4_500.0))


def test_leverage_limit_is_per_portfolio():
    c, _ = multi()
    with c:
        ready(c)
        # p2 NAV 4000: +3x position blocked even though ALL has plenty of equity
        r = c.post("/api/trade", json={"portfolio": "p2", "symbol": "A", "qty": 200, "price": 100})
        assert r.status_code == 422 and r.json()["error"]["code"] == "LEVERAGE_LIMIT"


def test_create_portfolio_at_runtime_and_aggregate_follows():
    c, _ = multi()
    with c:
        ready(c)
        r = c.post("/api/portfolios", json={"name": "p3", "cash": 5000, "positions": {"A": 10}})
        assert r.status_code == 200 and "p3" in r.json()["portfolios"]
        wait(lambda: rows(c).get("p3", {}).get("nav"))
        assert rows(c)["p3"]["nav"] == pytest.approx(6_000.0)
        wait(lambda: rows(c)["ALL"]["nav"] == pytest.approx(20_000.0))
        assert c.post("/api/portfolios", json={"name": "p3"}).status_code == 409
        assert c.post("/api/portfolios", json={"name": "ALL"}).status_code == 409
        assert c.post("/api/portfolios", json={"name": "bad name!"}).status_code == 422
        assert c.post("/api/portfolios", json={"name": "p4", "positions": {"ZZZ": 1}}).json()["error"]["code"] == "UNKNOWN_SYMBOL"
        assert c.post("/api/portfolios", json={"name": "p5", "positions": {"A|2027-06-18|X|100": 1}}).status_code == 422
        assert "p4" not in rows(c) and "p5" not in rows(c)                       # rejected => nothing created


def test_aggregate_es_is_subadditive_and_stress_is_per_portfolio():
    c, _ = multi()
    with c:
        r = ready(c)
        es = {n: r[n]["es_hist"] * r[n]["nav"] for n in ("p1", "p2", "ALL")}
        assert es["ALL"] <= es["p1"] + es["p2"] + 1e-6                            # diversification, never a penalty
        sh = {n: c.get("/api/stress", params={"portfolio": n, "shock": "A:-0.1"}).json()[0]["pnl"]
              for n in ("p1", "p2", "ALL")}
        assert sh["p1"] == pytest.approx(-600.0) and sh["p2"] == pytest.approx(0.0) and sh["ALL"] == pytest.approx(-600.0)
        assert c.get("/api/analytics", params={"portfolio": "p2"}).json()["factor"]["beta"] != 0


def test_alerts_are_tagged_and_filterable_per_portfolio():
    cfg = Config()
    cfg.limits.var_pct_nav = 1e-6
    c, _ = multi(cfg=cfg)
    with c:
        wait(lambda: {a["portfolio"] for a in c.get("/api/alerts").json()} >= {"p1", "p2"}, 15)
        only2 = c.get("/api/alerts", params={"portfolio": "p2"}).json()
        assert only2 and {a["portfolio"] for a in only2} == {"p2"}
        assert rows(c)["p2"]["alerts"] >= 1


def test_websocket_replays_every_portfolio_on_connect():
    c, _ = multi()
    with c:
        ready(c)
        seen = set()
        with c.websocket_connect("/ws") as ws:
            for _ in range(12):
                m = ws.receive_json()
                if m["t"] == "fast":
                    seen.add(m["d"]["portfolio"])
                if seen >= {"p1", "p2", "ALL"}:
                    break
        assert seen >= {"p1", "p2", "ALL"}


def test_slow_path_runs_per_portfolio():
    c, _ = multi(slow=True, executor_factory=lambda: ThreadPoolExecutor(2))
    with c:
        for n in ("p1", "p2", "ALL"):
            s = wait(lambda n=n: (r := c.get("/api/slow", params={"portfolio": n})).status_code == 200 and r.json(), 30)
            assert s["portfolio"] == n and "monte_carlo" in s["var"]
