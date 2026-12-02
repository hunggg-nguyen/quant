import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lab.config import Config, load_config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.store import PositionError, PositionStore, VersionConflict


def test_store_idempotent_ordered_rebuild_and_conflict(tmp_path):
    s = PositionStore(tmp_path / "p.sqlite")
    s.seed("p", {"A": 10.0}, 1000.0)
    s.seed("p", {"A": 999.0}, 5.0)                        # re-seed after restart is a no-op
    e1, c1 = s.append("p", "TRADE", "t1", "B", 2.0, 50.0)
    e2, c2 = s.append("p", "TRADE", "t1", "B", 2.0, 50.0)   # duplicate event_id
    assert c1 and not c2 and e1.version == e2.version
    st = s.state("p")
    assert st.qty == {"A": 10.0, "B": 2.0} and st.cash == pytest.approx(900.0)
    with pytest.raises(VersionConflict):
        s.append("p", "TRADE", "t2", "B", 1.0, 10.0, expected_version=1)
    s.append("p", "TRADE", "t3", "B", -2.0, 60.0)          # close out B => removed from state
    assert "B" not in s.state("p").qty
    # rebuild from a reopened db equals live state (log is the truth)
    assert PositionStore(tmp_path / "p.sqlite").state("p") == s.state("p")
    for bad in (("TRADE", "x", None, 1.0, 5.0), ("TRADE", "y", "A", 0.0, 5.0),
                ("TRADE", "z", "A", 1.0, -1.0), ("NOPE", "w", "A", 1.0, 1.0)):
        with pytest.raises(PositionError):
            s.append("p", bad[0], bad[1], bad[2], bad[3], bad[4])


def make_client():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800),
                     columns=["A", "B"])
    store = PositionStore()
    store.seed("p", {"A": 60.0}, 4000.0)
    cfg = Config()
    cfg.live.interval = 0.05
    cfg.slow.enabled = False
    deps = GatewayDeps("p", store, r, pd.Series({"A": 100.0, "B": 100.0}), cfg, "sim", {"A", "B"})
    return TestClient(create_app(deps))


def test_gateway_trade_flow_and_errors():
    with make_client() as c:
        st = c.get("/api/state").json()
        assert st["qty"] == {"A": 60.0} and st["cash"] == 4000.0
        with c.websocket_connect("/ws") as ws:
            m = ws.receive_json()
            while m["t"] != "fast":
                m = ws.receive_json()
            snap = m["d"]
            assert snap["portfolio"] == "p" and snap["nav"] > 0
            assert snap["schema_v"] == 1 and "A" in snap["positions"]
        r = c.post("/api/trade", json={"symbol": "b", "qty": 5, "price": 100, "event_id": "e1"})
        assert r.status_code == 200 and r.json()["created"] is True
        again = c.post("/api/trade", json={"symbol": "B", "qty": 5, "price": 100, "event_id": "e1"})
        assert again.json()["created"] is False                       # idempotent
        st = c.get("/api/state").json()
        assert st["qty"] == {"A": 60.0, "B": 5.0} and st["cash"] == pytest.approx(3500.0)
        assert c.post("/api/trade", json={"symbol": "ZZZ", "qty": 1}).json()["error"]["code"] == "UNKNOWN_SYMBOL"
        assert c.post("/api/trade", json={"symbol": "A", "qty": 0}).status_code == 422
        inf = c.post("/api/trade", content=b'{"symbol":"A","qty":1e999}',
                     headers={"content-type": "application/json"})
        assert inf.status_code == 422 and inf.json()["error"]["code"] == "INVALID_REQUEST"
        v = c.post("/api/trade", json={"symbol": "A", "qty": 1, "price": 1, "expected_version": 0})
        assert v.status_code == 409 and v.json()["error"]["code"] == "VERSION_CONFLICT"
        assert c.post("/api/cash", json={"amount": 100.0}).status_code == 200
        assert c.get("/").status_code == 200 and "RISKLAB" in c.get("/").text
        assert c.get("/healthz").json()["ok"]


def test_ws_rejects_foreign_origin():
    with make_client() as c, pytest.raises(Exception), c.websocket_connect(  # noqa: B017
            "/ws", headers={"origin": "http://evil.example"}):
        pass


def test_config_defaults_and_validation(tmp_path):
    assert load_config(tmp_path / "missing.yaml").risk.confidence == 0.99
    f = tmp_path / "c.yaml"
    f.write_text("risk: {confidence: 1.5}\n")
    with pytest.raises(Exception):  # noqa: B017
        load_config(f)
    assert load_config("configs/default.yaml").limits.single_name == 0.25


def test_aggregate_no_phantom_positions(tmp_path):
    """Long 1 unit in p1 and short 1 unit in p2 → ALL aggregate qty is empty, not a float residual."""
    s = PositionStore(tmp_path / "pos.sqlite")
    s.seed("p1", {"A": 1.0}, 1000.0)
    s.seed("p2", {"A": -1.0}, 1000.0)
    agg = s.aggregate("ALL", ["p1", "p2"])
    assert "A" not in agg.qty, f"phantom position: {agg.qty.get('A')}"
