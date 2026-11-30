import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lab.config import PricingCfg
from lab.pricing import options
from lab.pricing.spec import OptionSpec, parse_option
from lab.stream.riskworker import FastRiskWorker

EXP = date(2027, 6, 18)
CALL = OptionSpec("A", EXP, True, 100.0).key
PUT = OptionSpec("A", EXP, False, 95.0).key


def worker(cash=100_000.0, n=1500, seed=0, pricing=None):
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.multivariate_normal([0, 0], [[1.5e-4, 3e-5], [3e-5, 4e-4]], n), columns=["A", "B"])
    return FastRiskWorker("p", pd.Series({"A": 0.0, "B": 0.0}), cash, r, pd.Series({"A": 100.0, "B": 100.0}),
                          window=1000, pricing=pricing or PricingCfg(vol_window=60))


def test_option_key_parse_and_errors():
    assert parse_option("AAPL") is None and parse_option("BTC-USD") is None
    o = parse_option("aapl|2027-01-15|c|250.5")
    assert o and o.underlying == "AAPL" and o.call and o.strike == 250.5 and o.key == "AAPL|2027-01-15|C|250.5"
    for bad in ("A|2027-01-15|X|100", "A|2027-01-15|C", "A|2027-01-15|C|-5", "A|not-a-date|C|100"):
        with pytest.raises(ValueError):
            parse_option(bad)
    assert OptionSpec("A", date(2020, 1, 1), True, 1).years() == 0.0          # expired


def test_option_enters_nav_greeks_and_positions():
    w = worker()
    w.set_state({CALL: 2.0}, 100_000.0)
    s = w.compute()
    spec = OptionSpec("A", EXP, True, 100.0)
    vol = w.option_vol(spec)
    g = options.bsm(100.0, 100.0, spec.years(s.computed_at), 0.04, vol, True, 0.0)
    assert s.nav == pytest.approx(100_000 + 2 * 100 * g.price, rel=1e-6)
    assert s.positions[CALL]["delta"] == pytest.approx(g.delta, rel=1e-6) and s.positions[CALL]["opt"] == 1.0
    assert s.greeks["delta_usd"] == pytest.approx(2 * 100 * g.delta * 100.0, rel=1e-6)
    assert s.greeks["gamma_usd_1pct"] > 0 and s.greeks["vega_usd_pt"] > 0 and s.greeks["theta_usd_day"] < 0
    assert s.top_contrib["A"] > 0                                           # risk attributed to the underlying
    assert s.gross == pytest.approx(2 * 100 * g.price, rel=1e-6)


def test_historical_var_is_full_revaluation_of_the_option():
    w = worker()
    w.set_state({CALL: 3.0}, 50_000.0)
    s = w.compute()
    spec = OptionSpec("A", EXP, True, 100.0)
    vol = w.option_vol(spec)
    sims = w.R[:, 0]                              # same scenario returns the worker uses
    expect = options.option_var(100.0, 100.0, spec.years(s.computed_at), 0.04, vol, True, 3.0 * 100,
                                sims, conf=0.99, horizon=1 / 252, method="full")
    assert s.var_abs["historical"] == pytest.approx(expect, rel=1e-6)


def test_protective_put_reduces_var_and_option_pnl_is_convex():
    stock = worker()
    stock.set_state({"A": 500.0}, 50_000.0)
    hedged = worker()
    hedged.set_state({"A": 500.0, PUT: 5.0}, 50_000.0 - 5 * 100 * options.bsm(
        100.0, 95.0, OptionSpec("A", EXP, False, 95.0).years(), 0.04, hedged.option_vol(OptionSpec("A", EXP, False, 95.0)),
        False).price)
    a, b = stock.compute(), hedged.compute()
    assert a.nav == pytest.approx(b.nav, rel=2e-3)                          # premium paid from cash
    assert b.var["historical"] < a.var["historical"]
    # long call has bounded loss: premium (+ theta) caps the worst scenario even for a -50% underlying
    w = worker()
    w.set_state({CALL: 1.0}, 0.0)
    w.R = w.R.copy()
    w.R[0, 0] = -0.5
    s = w.compute()
    assert s.var_abs["historical"] <= s.nav * 1.0 + 1e-6


def test_trading_option_at_theoretical_price_keeps_nav_and_pnl():
    w = worker()
    now = time.time()
    s0 = w.compute(now)
    spec = OptionSpec("A", EXP, True, 100.0)
    px = options.bsm(100.0, 100.0, spec.years(now), 0.04, w.option_vol(spec), True, 0.0).price
    w.set_state({CALL: 4.0}, 100_000.0 - 4 * 100 * px)
    s1 = w.compute(now)
    assert s1.nav == pytest.approx(s0.nav, abs=0.5) and abs(s1.pnl_since_start) < 0.5


def test_stress_full_reval_vol_and_rates():
    p = PricingCfg(durations={"B": 10.0})
    w = worker(pricing=p)
    w.set_state({"A": 100.0, "B": 50.0, CALL: 2.0}, 10_000.0)
    r = w.stress_pnl({"A": -0.10})
    spec = OptionSpec("A", EXP, True, 100.0)
    vol, T = w.option_vol(spec), spec.years()
    base = options.bsm(100.0, 100.0, T, 0.04, vol, True).price
    down = options.bsm(90.0, 100.0, T, 0.04, vol, True).price
    assert r["pnl"]["A"] == pytest.approx(-1000.0)
    assert r["pnl"][CALL] == pytest.approx(2 * 100 * (down - base), rel=1e-4) and r["pnl"][CALL] < 0
    up = w.stress_pnl({}, vol_shift=0.10)
    assert up["pnl"][CALL] > 0 and up["pnl"]["A"] == 0                      # long vega
    rate = w.stress_pnl({}, rate_bp=100)
    assert rate["pnl"]["B"] == pytest.approx(-50 * 100 * 10.0 * 100 / 1e4)  # -mv*dur*1%
    assert rate["total"] == pytest.approx(rate["pnl"]["B"])


def test_unknown_underlying_and_expired_option_are_handled():
    w = worker()
    w.set_state({"ZZZ|2027-06-18|C|10": 1.0, OptionSpec("A", date(2020, 1, 1), True, 90.0).key: 1.0}, 1000.0)
    s = w.compute()
    assert "ZZZ|2027-06-18|C|10" not in s.positions                         # unknown underlying ignored, not a crash
    assert s.positions["A|2020-01-01|C|90"]["px"] == pytest.approx(10.0)   # expired: intrinsic value
    assert np.isfinite(s.var["historical"]) and np.isfinite(s.nav)


def test_slow_inputs_are_nav_preserving_delta_equivalent():
    w = worker()
    w.set_state({"A": 100.0, CALL: 2.0}, 20_000.0)
    inp = w.slow_inputs()
    nav_slow = float(np.sum(inp["mv"]) + inp["cash"])
    assert nav_slow == pytest.approx(w.compute().nav, rel=1e-9)


def test_slow_path_delta_gamma_tracks_full_reval_better_than_delta_only():
    from lab.risk.var import VarSpec, var
    from lab.stream.slow import slow_job
    w = worker(n=3000, seed=2)
    # short ATM calls: strongly negative gamma => delta-only understates the tail
    w.set_state({"A": 0.0, CALL: -20.0}, 100_000.0)
    fast = w.compute().var["historical"]                                  # full revaluation
    inp = w.slow_inputs()
    inp["paths"] = 200_000  # native RNG needs more paths for stable ordering
    assert inp["gamma"].min() < 0 and inp["gamma"][1] == 0.0               # short gamma on A, none on B
    dg = slow_job(inp)["var"]["monte_carlo"]
    no_gamma = dict(inp)
    no_gamma["gamma"] = np.zeros_like(inp["gamma"])
    delta_only = slow_job(no_gamma)["var"]["monte_carlo"]
    assert abs(dg - fast) < abs(delta_only - fast)                         # delta-gamma is closer to truth
    assert dg > delta_only                                                 # short gamma => more tail risk
    # long ATM straddle: delta ~ small, long gamma => risk (and VaR) lower than delta-only suggests
    w2 = worker(n=3000, seed=2)
    w2.set_state({CALL: 10.0, PUT: 10.0}, 100_000.0)
    long_g = slow_job({**w2.slow_inputs(), "paths": 40_000})["var"]["monte_carlo"]
    flat_g = slow_job({**w2.slow_inputs(), "paths": 40_000, "gamma": np.zeros(2)})["var"]["monte_carlo"]
    assert long_g < flat_g
    # the var() hook itself: gamma term is exact on a known distribution (historical)
    r = pd.DataFrame({"A": np.linspace(-0.05, 0.05, 101)})
    base = var(pd.Series({"A": 100.0}), r, VarSpec(confidence=0.95, window=101), cash=0.0).var_abs
    g = var(pd.Series({"A": 100.0}), r, VarSpec(confidence=0.95, window=101), cash=0.0,
            gamma_usd=pd.Series({"A": -2000.0})).var_abs
    assert g > base
