import pytest

from lab.positions.store import PositionError, PositionStore
from lab.pricing import options
from lab.pricing.spec import OptionSpec
from tests.test_gateway2 import snap, wait
from tests.test_multi import multi, ready, rows
from tests.test_options_live import CALL, EXP, worker


def test_store_iv_and_limit_events_project_validate_and_persist(tmp_path):
    f = tmp_path / "s.sqlite"
    s = PositionStore(f)
    s.seed("p", {"A": 1.0}, 100.0)
    s.append("p", "IV", "i1", CALL, price=0.30)
    s.append("p", "LIMIT", "l1", "var_pct_nav", price=0.05)
    s.append("p", "LIMIT", "l2", "leverage", price=1.5)
    st = s.state("p")
    assert st.iv == {CALL: 0.30} and st.limits == {"var_pct_nav": 0.05, "leverage": 1.5} and st.cash == 100.0
    s.append("p", "IV", "i2", CALL, price=None)                       # clear
    s.append("p", "LIMIT", "l3", "leverage", price=None)
    st = s.state("p")
    assert st.iv == {} and st.limits == {"var_pct_nav": 0.05}
    assert s.append("p", "IV", "i1", CALL, price=0.9)[1] is False      # idempotent by event_id
    reopened = PositionStore(f).state("p")
    assert reopened == st                                              # rebuilt from the log
    for args in (("IV", "x", "AAPL", 0.3), ("IV", "x", CALL, 9.0), ("IV", "x", CALL, 0.001),
                 ("LIMIT", "x", "bogus", 1.0), ("LIMIT", "x", "leverage", -1.0)):
        with pytest.raises(PositionError):
            s.append("p", args[0], args[1], args[2], price=args[3])
    s.seed("q", {}, 0.0)
    s.append("q", "IV", "qi", CALL, price=0.4)
    agg = s.aggregate(["p", "q"])
    assert agg.iv == {CALL: 0.4} and agg.limits == {}                  # limits are per-portfolio


def test_worker_uses_iv_override_for_price_var_and_flag():
    w = worker()
    w.set_state({CALL: 2.0}, 50_000.0)
    base = w.compute()
    assert base.positions[CALL]["iv_set"] == 0.0
    w.set_state({CALL: 2.0}, 50_000.0, {CALL: 0.60})
    s = w.compute()
    spec = OptionSpec("A", EXP, True, 100.0)
    expect = options.bsm(100.0, 100.0, spec.years(s.computed_at), 0.04, 0.60, True, 0.0).price
    assert s.positions[CALL]["iv"] == 0.60 and s.positions[CALL]["iv_set"] == 1.0
    assert s.positions[CALL]["px"] == pytest.approx(expect, rel=1e-6)
    assert s.greeks["vega_usd_pt"] != base.greeks["vega_usd_pt"]
    w.set_state({CALL: 2.0}, 50_000.0, {})
    assert w.compute().positions[CALL]["iv_set"] == 0.0                # cleared => realized vol again


def test_iv_endpoint_end_to_end_and_validation():
    c, _ = multi()
    with c:
        ready(c)
        assert c.post("/api/trade", json={"portfolio": "p1", "symbol": CALL, "qty": 1}).status_code == 200
        wait(lambda: CALL in c.get("/api/snapshot", params={"portfolio": "p1"}).json()["positions"])
        r = c.post("/api/iv", json={"portfolio": "p1", "symbol": CALL.lower(), "iv": 0.45})
        assert r.status_code == 200 and r.json()["symbol"] == CALL
        row = wait(lambda: (x := c.get("/api/snapshot", params={"portfolio": "p1"}).json()["positions"][CALL])
                   and x["iv_set"] == 1.0 and x)
        assert row["iv"] == 0.45
        assert c.get("/api/state", params={"portfolio": "p1"}).json()["iv"] == {CALL: 0.45}
        # a trade with no price now defaults to the *override* model price, not realized vol
        t = c.post("/api/trade", json={"portfolio": "p1", "symbol": CALL, "qty": 1}).json()
        spec = OptionSpec("A", EXP, True, 100.0)
        assert t["price"] == pytest.approx(options.bsm(100.0, 100.0, spec.years(), 0.04, 0.45, True).price, rel=0.02)
        for body, code, status in (({"symbol": "A", "iv": 0.3}, "INVALID_OPTION", 422),
                                   ({"symbol": CALL, "iv": 9.0}, "INVALID_IV", 422),
                                   ({"symbol": "ZZZ|2027-06-18|C|10", "iv": 0.3}, "UNKNOWN_SYMBOL", 422),
                                   ({"symbol": CALL, "iv": 0.3, "portfolio": "ALL"}, "READ_ONLY", 422),
                                   ({"symbol": CALL, "iv": 0.3, "portfolio": "nope"}, "UNKNOWN_PORTFOLIO", 404)):
            r = c.post("/api/iv", json=body)
            assert r.status_code == status and r.json()["error"]["code"] == code, (body, r.text)
        assert c.post("/api/iv", json={"portfolio": "p1", "symbol": CALL, "iv": None}).status_code == 200
        wait(lambda: c.get("/api/snapshot", params={"portfolio": "p1"}).json()["positions"][CALL]["iv_set"] == 0.0)
        assert c.get("/api/state", params={"portfolio": "p2"}).json()["iv"] == {}      # other portfolio untouched


def test_limits_are_per_portfolio_persisted_and_drive_alerts_and_trading():
    c, deps = multi()
    with c:
        ready(c)
        d = c.get("/api/limits", params={"portfolio": "p1"}).json()
        assert d["overrides"] == {} and d["effective"] == d["defaults"]
        assert c.post("/api/limits", json={"portfolio": "p1", "name": "var_pct_nav", "value": 1e-6}).status_code == 200
        wait(lambda: any(a["rule"] == "var_pct_nav" for a in c.get("/api/alerts", params={"portfolio": "p1"}).json()), 15)
        p1 = [a for a in c.get("/api/alerts", params={"portfolio": "p1"}).json() if a["rule"] == "var_pct_nav"]
        p2 = [a for a in c.get("/api/alerts", params={"portfolio": "p2"}).json() if a["rule"] == "var_pct_nav"]
        assert p1 and all(a["threshold"] == 1e-6 for a in p1)            # p1 uses its override...
        assert all(a["threshold"] == 0.03 for a in p2)                  # ...p2 still uses the config default
        assert c.get("/api/limits", params={"portfolio": "p1"}).json()["overrides"] == {"var_pct_nav": 1e-6}
        s = c.get("/api/snapshot", params={"portfolio": "p1"}).json()
        assert any(b.startswith("var_pct_nav") for b in s["breaches"])                 # breach list follows too
        # leverage override changes the trade guard for that portfolio only
        assert c.post("/api/limits", json={"portfolio": "p2", "name": "leverage", "value": 0.5}).status_code == 200
        r = c.post("/api/trade", json={"portfolio": "p2", "symbol": "A", "qty": 10, "price": 100})
        assert r.status_code == 422 and "limit 0.50x" in r.json()["error"]["message"]
        assert c.post("/api/trade", json={"portfolio": "p1", "symbol": "B", "qty": 10, "price": 100}).status_code == 200
        # clearing reverts to config defaults and the alert resolves
        assert c.post("/api/limits", json={"portfolio": "p1", "name": "var_pct_nav", "value": None}).status_code == 200
        wait(lambda: not any(a["rule"] == "var_pct_nav" for a in c.get("/api/alerts", params={"portfolio": "p1"}).json()), 15)
        for body, code in (({"name": "nope", "value": 1}, "INVALID_LIMIT"), ({"name": "leverage", "value": -2}, "INVALID_LIMIT"),
                           ({"name": "leverage", "value": 2, "portfolio": "ALL"}, "READ_ONLY")):
            assert c.post("/api/limits", json=body).json()["error"]["code"] == code
        assert deps.store.state("p2").limits == {"leverage": 0.5}                      # persisted in the log


def test_limit_overrides_survive_engine_restart_via_event_log():
    c, deps = multi()
    deps.store.append("p1", "LIMIT", "pre", "var_pct_nav", price=1e-6)                 # set before the engine starts
    with c:
        wait(lambda: any(a["rule"] == "var_pct_nav" for a in c.get("/api/alerts", params={"portfolio": "p1"}).json()), 15)
        assert rows(c)["p1"]["alerts"] >= 1 and snap(c) is not None
