import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from lab.errors import InsufficientHistory, NavNonPositive
from lab.risk.var import VarSpec, component_var, var
from lab.stats.returns import cov, returns


def synth(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    c = np.array([[1.0, 0.3], [0.3, 4.0]]) * 1e-4
    x = rng.multivariate_normal([0, 0], c, n)
    return pd.DataFrame(x, columns=["A", "B"]), c


def test_parametric_matches_closed_form():
    r, _ = synth()
    mv = pd.Series({"A": 600.0, "B": 400.0})
    res = var(mv, r, VarSpec(method="parametric", window=2000))
    w = np.array([0.6, 0.4])
    s = r.cov().to_numpy()
    expect = -(w @ r.mean().to_numpy()) + norm.ppf(0.99) * np.sqrt(w @ s @ w)
    assert res.var_pct_nav == pytest.approx(expect, rel=0.02)  # LW shrinkage tolerance


def test_methods_agree_and_es_ge_var():
    r, _ = synth(5000)
    mv = pd.Series({"A": 500.0, "B": 500.0})
    out = {m: var(mv, r, VarSpec(method=m, window=5000)) for m in
           ("historical", "parametric", "monte_carlo")}
    for res in out.values():
        assert res.es_abs >= res.var_abs > 0
    vs = [x.var_pct_nav for x in out.values()]
    assert max(vs) / min(vs) < 1.15


def test_hand_calc_historical():
    r = pd.DataFrame({"A": np.linspace(-0.05, 0.05, 101)})
    res = var(pd.Series({"A": 100.0}), r, VarSpec(confidence=0.95, window=101))
    assert res.var_pct_nav == pytest.approx(0.045, abs=1e-9)  # 5th pct: index 5 of 101 pts = -0.045


def test_scaling_and_monotonic():
    r, _ = synth()
    mv = pd.Series({"A": 600.0, "B": 400.0})
    a = var(mv, r, VarSpec(method="parametric", window=2000))
    b = var(mv * 3, r, VarSpec(method="parametric", window=2000))
    assert b.var_abs == pytest.approx(3 * a.var_abs, rel=1e-9)
    hi = var(mv, r, VarSpec(confidence=0.995, method="parametric", window=2000))
    assert hi.var_abs > a.var_abs


def test_component_sums_to_total():
    r, _ = synth()
    mv = pd.Series({"A": 600.0, "B": 400.0})
    cv = component_var(mv, r - r.mean())
    w = np.array([0.6, 0.4])
    total = norm.ppf(0.99) * np.sqrt(w @ cov(r - r.mean(), "lw").to_numpy() @ w) * 1000
    assert cv.component_var.sum() == pytest.approx(total, rel=1e-9)


def test_nav_nonpositive_raises():
    r, _ = synth()
    with pytest.raises(NavNonPositive):
        var(pd.Series({"A": -100.0, "B": 50.0}), r, VarSpec())


def test_cov_psd_and_returns_guard():
    r, _ = synth()
    assert np.linalg.eigvalsh(cov(r, "ewma")).min() >= -1e-12
    with pytest.raises(ValueError):
        returns(pd.DataFrame({"x": [1.0, -1.0, 2.0]}), "log")


def test_component_var_zero_vol_returns_zeros():
    """Zero-variance portfolio (flat prices) must not raise ZeroDivisionError."""
    r = pd.DataFrame({"A": np.zeros(100)})          # all returns are 0 → zero variance
    cv = component_var(pd.Series({"A": 1000.0}), r)
    assert cv.shape == (1, 3)
    assert (cv == 0.0).all().all()


def test_var_missing_symbol_raises_insufficient_history():
    """Symbol in positions_mv absent from rets.columns → InsufficientHistory, not KeyError."""
    r = pd.DataFrame({"A": np.random.default_rng(0).normal(0, 0.01, 200)})
    with pytest.raises(InsufficientHistory, match="no return history for"):
        var(pd.Series({"A": 500.0, "NEW": 500.0}), r, VarSpec())


def test_component_var_missing_symbol_raises_insufficient_history():
    """Symbol in positions_mv absent from rets.columns → InsufficientHistory, not KeyError."""
    r = pd.DataFrame({"A": np.random.default_rng(0).normal(0, 0.01, 200)})
    with pytest.raises(InsufficientHistory, match="no return history for"):
        component_var(pd.Series({"A": 500.0, "NEW": 500.0}), r)
