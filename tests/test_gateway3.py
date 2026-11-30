import numpy as np
import pandas as pd
import pytest

from lab.config import Config
from lab.pricing import options
from lab.pricing.spec import OptionSpec
from tests.test_gateway2 import client, snap, wait

OPT = "A|2027-06-18|C|100"


def test_option_trade_theoretical_price_cash_and_greeks():
    c, _ = client()
    with c:
        s0 = wait(lambda: snap(c))
        r = c.post("/api/trade", json={"symbol": OPT.lower(), "qty": 2}).json()      # no price => model price
        assert r["multiplier"] == 100.0 and r["price"] > 0
        st = c.get("/api/state").json()
        assert st["qty"][OPT] == 2.0 and st["cash"] == pytest.approx(4000 - 2 * 100 * r["price"], rel=1e-9)
        s1 = wait(lambda: (x := snap(c)) and OPT in x["positions"] and x)
        assert s1["nav"] == pytest.approx(s0["nav"], abs=3.0)                         # bought at fair value
        row = s1["positions"][OPT]
        assert row["opt"] == 1.0 and 0 < row["delta"] < 1 and row["iv"] >= 0.05
        assert s1["greeks"]["delta_usd"] == pytest.approx(2 * 100 * row["delta"] * 100.0, rel=1e-3)
        an = c.get("/api/analytics").json()
        assert an["greeks"]["vega_usd_pt"] > 0
        # selling it back flattens the position
        assert c.post("/api/trade", json={"symbol": OPT, "qty": -2, "price": r["price"]}).status_code == 200
        assert OPT not in c.get("/api/state").json()["qty"]


def test_option_validation_errors():
    c, _ = client()
    with c:
        wait(lambda: snap(c))
        for key, code in (("A|2027-06-18|Z|100", "INVALID_OPTION"), ("A|2027-06-18|C|-5", "INVALID_OPTION"),
                          ("A|2020-01-01|C|100", "INVALID_OPTION"), ("ZZZ|2027-06-18|C|100", "UNKNOWN_SYMBOL"),
                          ("A|garbage|C|100", "INVALID_OPTION")):
            r = c.post("/api/trade", json={"symbol": key, "qty": 1})
            assert r.status_code == 422 and r.json()["error"]["code"] == code, (key, r.text)


def test_cash_policy_blocks_margin_but_allows_selling():
    cfg = Config()
    cfg.trading.allow_margin = False
    c, _ = client(cfg=cfg)
    with c:
        wait(lambda: snap(c))
        r = c.post("/api/trade", json={"symbol": "B", "qty": 50, "price": 100})       # needs 5000, has 4000
        assert r.status_code == 422 and r.json()["error"]["code"] == "CASH_LIMIT"
        assert c.post("/api/trade", json={"symbol": "B", "qty": 30, "price": 100}).status_code == 200
        assert c.post("/api/trade", json={"symbol": "A", "qty": -10, "price": 100}).status_code == 200
        assert c.post("/api/cash", json={"amount": -5000}).json()["error"]["code"] == "CASH_LIMIT"


def test_stress_reprices_options_with_vol_shift_and_rates_dv01():
    cfg = Config()
    cfg.pricing.durations = {"B": 8.0}
    c, _ = client(cfg=cfg)
    with c:
        wait(lambda: snap(c))
        assert c.post("/api/trade", json={"symbol": OPT, "qty": 2}).status_code == 200
        assert c.post("/api/trade", json={"symbol": "B", "qty": 30, "price": 100}).status_code == 200
        s = wait(lambda: (x := snap(c)) and OPT in x["positions"] and "B" in x["positions"] and x)
        iv = s["positions"][OPT]["iv"]
        spec = OptionSpec("A", pd.Timestamp("2027-06-18").date(), True, 100.0)
        T = spec.years()
        base = options.bsm(100.0, 100.0, T, 0.04, iv, True).price
        shocked = options.bsm(90.0, 100.0, T, 0.04, iv + 0.05, True).price
        r = c.get("/api/stress", params={"shock": "A:-0.1", "vol_shift": 0.05}).json()[0]
        assert r["pnl"] == pytest.approx(60 * 100 * -0.1 + 2 * 100 * (shocked - base), rel=0.02)
        rate = c.get("/api/stress", params={"rate_bp": 100}).json()[0]
        assert rate["pnl"] == pytest.approx(-30 * 100 * 8.0 * 0.01, rel=1e-3) and "rates +100bp" in rate["name"]
        an = c.get("/api/analytics").json()
        assert an["rates"]["dv01"] == pytest.approx(30 * 100 * 8.0 * 1e-4, rel=1e-3)
        hs = c.get("/api/stress", params={"scenario": "covid_2020"})
        assert hs.status_code == 422                                                  # no history configured here


def test_runtime_universe_add_rebuilds_model_and_allows_trading():
    rng = np.random.default_rng(3)
    calls = []

    def add(sym):
        calls.append(sym)
        if sym == "BAD":
            raise RuntimeError("no data")
        if sym == "SHORT":
            return pd.Series(100 + np.arange(30.0), index=range(30)), 100.0
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 801))), index=range(801)), 87.5
    c, deps = client()
    deps.add_symbol_fn = add
    with c:
        wait(lambda: snap(c))
        assert c.post("/api/trade", json={"symbol": "C", "qty": 1, "price": 90}).json()["error"]["code"] == "UNKNOWN_SYMBOL"
        r = c.post("/api/universe", json={"symbol": "c"}).json()
        assert r["added"] is True and "C" in r["symbols"]
        assert c.post("/api/universe", json={"symbol": "C"}).json()["added"] is False
        assert c.post("/api/universe", json={"symbol": "bad symbol!"}).status_code == 422
        assert c.post("/api/universe", json={"symbol": "SHORT"}).status_code == 422
        assert c.post("/api/universe", json={"symbol": "BAD"}).status_code == 502
        wait(lambda: (x := snap(c)) and "C" in x["prices"] and x["cov_version"] >= 1)
        assert snap(c)["prices"]["C"] == pytest.approx(87.5)
        assert c.post("/api/trade", json={"symbol": "C", "qty": 4}).status_code == 200      # default price = last
        s = wait(lambda: (x := snap(c)) and "C" in x["positions"] and x)
        assert s["positions"]["C"]["qty"] == 4.0 and s["positions"]["A"]["qty"] == 60.0     # state preserved
        assert "C" in c.get("/api/state").json()["universe"]


def test_historical_stress_replays_scenarios_and_reprices_options_with_overlays():
    idx = pd.date_range("2020-01-01", periods=200, tz="UTC")
    hp = pd.Series(np.linspace(100, 60, 200), index=idx)                         # A falls 40% through COVID window
    c, _ = client(hist_px={"A": hp})
    with c:
        wait(lambda: snap(c))
        assert c.post("/api/trade", json={"symbol": OPT, "qty": 2}).status_code == 200
        wait(lambda: (x := snap(c)) and OPT in x["positions"])
        r = c.get("/api/stress", params={"scenario": "covid_2020"}).json()[0]
        a_ret = hp[:"2020-03-23"].iloc[-1] / hp[:"2020-02-19"].iloc[-1] - 1
        iv = snap(c)["positions"][OPT]["iv"]
        spec = OptionSpec("A", pd.Timestamp("2027-06-18").date(), True, 100.0)
        T = spec.years()
        opt_pnl = 2 * 100 * (options.bsm(100 * (1 + a_ret), 100.0, T, 0.04, iv, True).price
                             - options.bsm(100.0, 100.0, T, 0.04, iv, True).price)
        assert r["pnl"] == pytest.approx(60 * 100 * a_ret + opt_pnl, rel=0.02)    # stock + repriced option
        assert r["coverage"] == pytest.approx(1.0) and r["missing"] == []          # options are NOT 'missing' anymore
        # a vol spike during the crash adds to the (long-vega) option's value
        v = c.get("/api/stress", params={"scenario": "covid_2020", "vol_shift": 0.2}).json()
        assert len(v) == 1 and v[0]["pnl"] > r["pnl"] and "vol +20%" in v[0]["name"]
        # an underlying with no history for the window is reported as missing and lowers coverage
        assert c.post("/api/trade", json={"symbol": "B", "qty": 10, "price": 100}).status_code == 200
        wait(lambda: (x := snap(c)) and "B" in x["positions"])
        r2 = c.get("/api/stress", params={"scenario": "covid_2020"}).json()[0]
        assert r2["missing"] == ["B"] and 0 < r2["coverage"] < 1
