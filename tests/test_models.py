import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.stats import t as student_t

from lab.errors import InsufficientHistory
from lab.pricing import bonds, options
from lab.risk.extra import (
    batch_hist_var,
    beta,
    component_es,
    corwin_schultz_spread,
    evt_var_es,
    fhs_var,
    liquidity_report,
    risk_decomposition,
)
from lab.risk.var import VarSpec, var


def synth(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], n), columns=["A", "B"])


def test_component_es_sums_to_total_es():
    r = synth()
    mv = pd.Series({"A": 600.0, "B": 400.0})
    ce = component_es(mv, r, 0.99)
    tot = var(mv, r, VarSpec(method="historical", window=len(r))).es_abs
    assert ce.component_es.sum() == pytest.approx(tot, rel=1e-9)
    assert ce.pct.sum() == pytest.approx(1.0)


def test_evt_recovers_heavy_tail():
    x = student_t.rvs(3, size=50_000, random_state=0) * 0.01
    v, e, xi, _ = evt_var_es(x, 0.999)
    true = -student_t.ppf(0.001, 3) * 0.01
    assert v == pytest.approx(true, rel=0.15) and e > v
    assert 0.2 < xi < 0.5                      # t(3) tail index = 1/3
    with pytest.raises(InsufficientHistory):
        evt_var_es(x[:100], 0.99)


def test_fhs_reacts_to_current_volatility():
    rng = np.random.default_rng(0)
    calm = rng.normal(0, 0.005, 900)
    hot = rng.normal(0, 0.03, 100)
    r = pd.DataFrame({"A": np.concatenate([calm, hot])})
    mv = pd.Series({"A": 1000.0})
    hist = var(mv, r, VarSpec(method="historical", window=1000)).var_pct_nav
    f = fhs_var(mv, r, 0.99)
    f2 = fhs_var(mv, r, 0.99)
    assert f.var_pct_nav == f2.var_pct_nav                  # seeded => reproducible
    assert f.es_pct_nav >= f.var_pct_nav > 0 and f.var_pct_nav > 0.5 * hist


def test_liquidity_and_spread():
    q = pd.Series({"A": 1000.0, "B": 50.0})
    out = liquidity_report(q, pd.Series({"A": 5000.0, "B": 1000.0}), pd.Series({"A": 10.0, "B": 100.0}),
                           pd.Series({"A": 0.002, "B": 0.0}))
    assert out.days_to_liquidate["A"] == pytest.approx(1.0)
    assert out.half_spread_cost["A"] == pytest.approx(1000 * 10 * 0.001)
    flat = pd.Series(np.full(50, 100.0))
    assert corwin_schultz_spread(flat, flat) == 0.0


def test_beta_and_decomposition():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0, 0.01, 2000))
    a = 1.5 * m + rng.normal(0, 0.002, 2000)
    assert beta(a, m) == pytest.approx(1.5, rel=0.02)
    assert beta(a, m, dimson=True) == pytest.approx(1.5, rel=0.05)
    rets = pd.DataFrame({"M": m, "A": a})
    d = risk_decomposition(pd.Series({"A": 1.0}), rets, "M")
    assert d["beta"] == pytest.approx(1.5, rel=0.02) and d["r2"] > 0.9


def test_batch_hist_var_matches_single():
    r = synth(1000)
    W = np.array([[0.6, 0.4], [0.2, 0.8], [1.0, 0.0]])
    b = batch_hist_var(r.to_numpy(), W)
    for i, w in enumerate(W):
        s = var(pd.Series({"A": w[0] * 1000, "B": w[1] * 1000}), r, VarSpec(window=1000)).var_pct_nav
        assert b[i] == pytest.approx(s, rel=1e-9)


def test_bsm_known_values_parity_greeks_iv():
    g = options.bsm(100, 100, 1, 0.05, 0.2)
    assert g.price == pytest.approx(10.4506, abs=1e-3) and g.delta == pytest.approx(0.6368, abs=1e-3)
    c, p = options.bsm(100, 95, 0.5, 0.03, 0.25, True, 0.01), options.bsm(100, 95, 0.5, 0.03, 0.25, False, 0.01)
    assert c.price - p.price == pytest.approx(100 * np.exp(-0.005) - 95 * np.exp(-0.015), abs=1e-9)
    h = 1e-4
    up, dn = options.bsm(100 + h, 100, 1, .05, .2), options.bsm(100 - h, 100, 1, .05, .2)
    assert (up.price - dn.price) / (2 * h) == pytest.approx(g.delta, abs=1e-5)
    assert (up.delta - dn.delta) / (2 * h) == pytest.approx(g.gamma, abs=1e-5)
    assert options.implied_vol(g.price, 100, 100, 1, 0.05) == pytest.approx(0.2, abs=1e-7)
    assert np.isnan(options.implied_vol(0.0001, 100, 50, 1, 0.05))            # below intrinsic
    assert options.bsm(100, 90, 0, 0.05, 0.2).price == 10.0                    # T -> 0
    assert options.bsm(100, 90, 1, 0.05, 0.0).delta == pytest.approx(1.0, abs=0.1)
    assert options.american_crr(100, 100, 1, 0.05, 0.2, False) > options.bsm(100, 100, 1, .05, .2, False).price
    assert options.american_crr(100, 100, 1, 0.05, 0.2, True) == pytest.approx(g.price, abs=0.05)


def test_option_var_methods_ordering():
    sims = np.random.default_rng(0).normal(0, 0.02, 4000)
    args = (100, 100, 0.25, 0.03, 0.3, True, 10)
    full = options.option_var(*args, sims, method="full")
    dg = options.option_var(*args, sims, method="delta_gamma")
    d = options.option_var(*args, sims, method="delta")
    assert full > 0 and abs(dg - full) / full < 0.1 and d > 0


def test_bonds():
    p = bonds.price(100, 0.05, 10, 0.05)
    assert p == pytest.approx(100.0, abs=1e-9)                    # par bond
    assert bonds.yield_from_price(p * 0.9, 100, 0.05, 10) > 0.05
    mac, mod, _conv = bonds.duration_convexity(100, 0.05, 10, 0.05)
    assert mac == pytest.approx(7.989, abs=0.01) and mod == pytest.approx(mac / 1.025)
    assert bonds.dv01(100, 0.05, 10, 0.05) == pytest.approx(mod * 100 * 1e-4, rel=0.01)
    z = bonds.bootstrap_zero({1: 0.03, 2: 0.035, 3: 0.04})
    assert z[1] == pytest.approx(0.03) and z[3] > 0.04
    par3 = (1 - 1 / (1 + z[3]) ** 3) / sum(1 / (1 + z[k]) ** k for k in (1, 2, 3))
    assert par3 == pytest.approx(0.04, abs=1e-9)
    curve = {i: 0.04 for i in range(1, 31)}
    krd = bonds.key_rate_dv01(100, 0.04, 10, bonds.bootstrap_zero(curve))
    assert krd[10] == max(krd.values()) and sum(krd.values()) == pytest.approx(bonds.dv01(100, 0.04, 10, 0.04), rel=0.05)
    assert norm.cdf(0) == 0.5


def test_factor_regression_recovers_loadings():
    from lab.risk.extra import factor_regression
    rng = np.random.default_rng(1)
    n = 1500
    idx = pd.date_range("2020-01-01", periods=n)
    f = pd.DataFrame({"Mkt-RF": rng.normal(0, 0.01, n), "SMB": rng.normal(0, 0.005, n),
                      "HML": rng.normal(0, 0.005, n), "RF": 0.0001}, index=idx)
    p = pd.Series(0.0002 + 1.2 * f["Mkt-RF"] + 0.5 * f["SMB"] - 0.3 * f["HML"] + f["RF"]
                  + rng.normal(0, 0.002, n), index=idx)
    out = factor_regression(p, f)
    assert out.loc["Mkt-RF", "coef"] == pytest.approx(1.2, abs=0.05)
    assert out.loc["SMB", "coef"] == pytest.approx(0.5, abs=0.1)
    assert out.loc["HML", "coef"] == pytest.approx(-0.3, abs=0.1)
    assert out.loc["alpha", "coef"] == pytest.approx(0.0002, abs=0.0003) and out.loc["R2", "coef"] > 0.9
    assert (out["se"].dropna() > 0).all()
    with pytest.raises(InsufficientHistory):
        factor_regression(p.iloc[:20], f)


def test_corwin_schultz_single_row_returns_nan():
    """Single-row input cannot form a pair; must return nan, not crash."""
    import math
    s = pd.Series([100.0])
    assert math.isnan(corwin_schultz_spread(s, s))


def test_factor_regression_collinear_factors_no_crash():
    """Duplicate factor column (rank-deficient X) must not raise LinAlgError."""
    from lab.risk.extra import factor_regression
    rng = np.random.default_rng(2)
    n = 300
    idx = pd.date_range("2021-01-01", periods=n)
    mkt = rng.normal(0, 0.01, n)
    # SMB is an exact copy of Mkt-RF → perfectly collinear
    f = pd.DataFrame({"Mkt-RF": mkt, "SMB": mkt, "RF": 0.0001}, index=idx)
    p = pd.Series(0.0001 + 1.0 * mkt + rng.normal(0, 0.002, n), index=idx)
    out = factor_regression(p, f)   # must not raise
    assert "alpha" in out.index
    assert np.isfinite(out.loc["alpha", "coef"])
    assert np.isfinite(out.loc["R2", "coef"])
