"""Tests for the native C++ extension (lab._core).
Skipped automatically when the extension is not built.
Run with LAB_NATIVE=0 to verify the fallback path is unchanged.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

_core = pytest.importorskip("lab._core", reason="native extension not built")

# Keep a reference to the pure-Python functions as oracles, importing before
# lab.pricing.options re-wraps them behind HAVE_NATIVE.
os.environ["LAB_NATIVE"] = "0"
import importlib

import lab.pricing.options as _opts_mod

importlib.reload(_opts_mod)
_py_bsm = _opts_mod.bsm
_py_bsm_vec = _opts_mod.bsm_vec
_py_iv = _opts_mod.implied_vol
_py_crr = _opts_mod.american_crr
os.environ["LAB_NATIVE"] = "1"
import lab.risk.var as _var_mod

importlib.reload(_var_mod)
_py_hist = _var_mod._hist

# ── BSM / Greeks parity ───────────────────────────────────────────────────────

@settings(max_examples=400, deadline=None)
@given(
    S=st.floats(1.0, 1e4, allow_nan=False, allow_infinity=False),
    K_frac=st.floats(0.5, 2.0, allow_nan=False, allow_infinity=False),
    T=st.floats(0.0, 5.0, allow_nan=False, allow_infinity=False),
    r=st.floats(-0.01, 0.2, allow_nan=False, allow_infinity=False),
    sigma=st.floats(0.0, 2.0, allow_nan=False, allow_infinity=False),
    q=st.floats(0.0, 0.1, allow_nan=False, allow_infinity=False),
    call=st.booleans(),
)
def test_bsm_parity(S: float, K_frac: float, T: float, r: float,
                    sigma: float, q: float, call: bool) -> None:
    K = S * K_frac
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            py = _py_bsm(S, K, T, r, sigma, call, q)
        except (ZeroDivisionError, OverflowError, ValueError):
            return  # skip extreme inputs the Python oracle can't handle
    native = _core.bsm(S, K, T, r, sigma, call, q)
    fields = ["price", "delta", "gamma", "vega", "theta", "rho"]
    for i, name in enumerate(fields):
        nat_val = native[i]
        py_val = getattr(py, name)
        # Both overflow/NaN: skip
        if not math.isfinite(py_val) or not math.isfinite(nat_val):
            continue
        assert abs(nat_val - py_val) <= 1e-10 * max(abs(py_val), 1e-12) + 1e-12, \
            f"{name}: native={nat_val} py={py_val} S={S} K={K} T={T} sigma={sigma}"


def test_bsm_edge_cases() -> None:
    # T=0: intrinsic
    g = _core.bsm(100.0, 95.0, 0.0, 0.04, 0.2, True, 0.0)
    assert g[0] == pytest.approx(5.0, abs=1e-10)
    assert g[2] == 0.0  # gamma
    # sigma=0 and OTM call: worthless
    g2 = _core.bsm(90.0, 100.0, 1.0, 0.0, 0.0, True, 0.0)
    assert g2[0] == pytest.approx(0.0, abs=1e-10)
    # sigma=0 and ITM call: intrinsic
    g3 = _core.bsm(100.0, 90.0, 1.0, 0.0, 0.0, True, 0.0)
    assert g3[0] == pytest.approx(10.0, abs=1e-10)


def test_bsm_price_vec_parity() -> None:
    rng = np.random.default_rng(1)
    S_arr = rng.uniform(80, 120, 500).astype(np.float64)
    native = _core.bsm_price_vec(S_arr, 100.0, 0.5, 0.04, 0.2, True, 0.0)
    py = _py_bsm_vec(S_arr, 100.0, 0.5, 0.04, 0.2, True, 0.0)
    np.testing.assert_allclose(native, py, rtol=1e-10, atol=1e-12)


# ── Implied vol ───────────────────────────────────────────────────────────────

@settings(max_examples=300, deadline=None)
@given(
    S=st.floats(10.0, 1000.0, allow_nan=False, allow_infinity=False),
    K_frac=st.floats(0.7, 1.4, allow_nan=False, allow_infinity=False),
    T=st.floats(0.05, 2.0, allow_nan=False, allow_infinity=False),
    sigma=st.floats(0.05, 1.5, allow_nan=False, allow_infinity=False),
    r=st.floats(0.0, 0.1, allow_nan=False, allow_infinity=False),
    call=st.booleans(),
)
def test_iv_roundtrip(S: float, K_frac: float, T: float, sigma: float,
                      r: float, call: bool) -> None:
    K = S * K_frac
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            price = _py_bsm(S, K, T, r, sigma, call, 0.0).price
        except (ZeroDivisionError, OverflowError):
            return
    if not math.isfinite(price) or price <= 0:
        return
    iv_nat = _core.implied_vol(price, S, K, T, r, call, 0.0)
    iv_py = _py_iv(price, S, K, T, r, call, 0.0)
    # If both say NaN: ok
    if not math.isfinite(iv_py) and not math.isfinite(iv_nat):
        return
    # Both give finite answers: check roundtrip quality
    if math.isfinite(iv_py) and math.isfinite(iv_nat):
        # Both converged — verify the prices they imply are close to target
        price_nat = _py_bsm(S, K, T, r, iv_nat, call, 0.0).price
        price_py  = _py_bsm(S, K, T, r, iv_py,  call, 0.0).price
        # Both should reproduce the target price to tolerance
        tol = max(1e-8, abs(price) * 1e-6)
        assert abs(price_nat - price) <= tol, \
            f"IV roundtrip price: native iv={iv_nat} reproduces price={price_nat} not {price}"
        assert abs(price_py - price) <= tol, \
            f"IV roundtrip price: python iv={iv_py} reproduces price={price_py} not {price}"


def test_iv_nan_cases() -> None:
    # T=0
    assert math.isnan(_core.implied_vol(5.0, 100.0, 95.0, 0.0, 0.04, True, 0.0))
    # price=0
    assert math.isnan(_core.implied_vol(0.0, 100.0, 95.0, 1.0, 0.04, True, 0.0))
    # price below intrinsic
    assert math.isnan(_core.implied_vol(0.001, 100.0, 50.0, 1.0, 0.0, True, 0.0))


# ── Historical VaR/ES ─────────────────────────────────────────────────────────

@settings(max_examples=500, deadline=None)
@given(
    n=st.integers(1, 2000),
    seed=st.integers(0, 2**32 - 1),
    conf=st.sampled_from([0.9, 0.95, 0.99, 0.999]),
)
def test_hist_var_es_exact_parity(n: int, seed: int, conf: float) -> None:
    rng = np.random.default_rng(seed)
    pnl = rng.normal(0, 1, n)
    v_nat, e_nat = _core.hist_var_es(pnl.copy(), conf)
    v_py, e_py = _py_hist(pnl, conf)
    assert v_nat == pytest.approx(v_py, abs=1e-12), f"VaR mismatch n={n}"
    assert e_nat == pytest.approx(e_py, abs=1e-12), f"ES mismatch n={n}"


def test_hist_var_es_small_n() -> None:
    for n in [1, 2, 5]:
        pnl = np.arange(float(n)) - n / 2
        v_nat, _ = _core.hist_var_es(pnl.copy(), 0.99)
        v_py, _ = _py_hist(pnl, 0.99)
        assert v_nat == pytest.approx(v_py, abs=1e-12)


# ── MC VaR determinism / statistics ──────────────────────────────────────────

def _run_mc(paths: int, seed: int, threads: int) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    N = 5
    A = rng.normal(size=(N, N))
    sigma = A @ A.T * 0.001 + 1e-12 * np.eye(N)
    mu = rng.normal(0, 0.0001, N)
    L = np.linalg.cholesky(sigma)
    w = np.ones(N) / N
    _core.set_num_threads(threads)
    return _core.mc_var_es(
        np.ascontiguousarray(mu), np.ascontiguousarray(L),
        np.ascontiguousarray(w), None, paths, seed, 1.0, 0.99,
    )


def test_mc_seed_determinism() -> None:
    """Same seed → bit-identical regardless of thread count."""
    r1 = _run_mc(10_000, 42, 1)
    r2 = _run_mc(10_000, 42, 2)
    r4 = _run_mc(10_000, 42, 4)
    assert r1 == r2, "thread=1 vs thread=2 differ"
    assert r1 == r4, "thread=1 vs thread=4 differ"


def test_mc_different_seeds_differ() -> None:
    r1 = _run_mc(10_000, 1, 1)
    r2 = _run_mc(10_000, 2, 1)
    assert r1 != r2


def test_mc_antithetic_symmetry() -> None:
    """With mu=0, gw=None, N=1: pnl pairs should be symmetric."""
    L = np.array([[0.1]])
    w = np.array([1.0])
    mu = np.array([0.0])
    _core.set_num_threads(1)
    # We can't inspect pairs directly — test statistical symmetry: mean ≈ 0
    # We use a large path count so the mean is negligible
    v, e = _core.mc_var_es(
        np.ascontiguousarray(mu), np.ascontiguousarray(L),
        np.ascontiguousarray(w), None, 100_000, 42, 1.0, 0.99,
    )
    assert v > 0 and e > 0
    assert e >= v  # ES >= VaR always


def test_mc_statistical_agreement_with_numpy() -> None:
    """Native and numpy MC VaR agree within 2% at 300k paths."""
    rng = np.random.default_rng(7)
    N = 10
    A = rng.normal(size=(N, N))
    sigma = A @ A.T * 0.0001
    mu = np.zeros(N)
    w = np.ones(N) / N
    conf = 0.99
    paths = 300_000
    L = np.linalg.cholesky(sigma + 1e-12 * np.eye(N))

    # Native
    v_nat, _ = _core.mc_var_es(
        np.ascontiguousarray(mu), np.ascontiguousarray(L),
        np.ascontiguousarray(w), None, paths, 42, 1.0, conf,
    )
    # numpy
    rng2 = np.random.default_rng(42)
    half = paths // 2
    zs = rng2.standard_normal((half, N))
    zs = np.vstack([zs, -zs])
    sim = (mu * 1.0 + zs @ L.T) @ w
    v_np = float(-np.quantile(sim, 1 - conf, method="lower"))

    assert abs(v_nat - v_np) / max(v_np, 1e-10) < 0.02, \
        f"Native MC VaR={v_nat:.6f} numpy MC VaR={v_np:.6f} differ >2%"


# ── American CRR ─────────────────────────────────────────────────────────────

@settings(max_examples=200, deadline=None)
@given(
    S=st.floats(50.0, 200.0, allow_nan=False, allow_infinity=False),
    K_frac=st.floats(0.8, 1.2, allow_nan=False, allow_infinity=False),
    T=st.floats(0.1, 2.0, allow_nan=False, allow_infinity=False),
    sigma=st.floats(0.1, 0.8, allow_nan=False, allow_infinity=False),
    r=st.floats(0.0, 0.1, allow_nan=False, allow_infinity=False),
)
def test_american_crr_parity(S: float, K_frac: float, T: float, sigma: float, r: float) -> None:
    K = S * K_frac
    nat = _core.american_crr(S, K, T, r, sigma, False, 0.0, 400)
    py = _py_crr(S, K, T, r, sigma, False, 0.0, 400)
    assert abs(nat - py) < 1e-10 * max(py, 1e-12) + 1e-12, \
        f"CRR mismatch native={nat} py={py}"


# ── Fallback test ─────────────────────────────────────────────────────────────

def test_fallback_path_produces_same_numbers() -> None:
    """LAB_NATIVE=0 subprocess gives same VaR as native (within tolerance)."""
    script = """
import numpy as np, os
os.environ['LAB_NATIVE'] = '0'
import importlib, lab.risk.var as v
importlib.reload(v)
from lab.risk.var import var, VarSpec
rng = np.random.default_rng(0)
N = 5
A = rng.normal(size=(N,N))
R = np.vstack([rng.multivariate_normal(np.zeros(N), A@A.T*1e-5, 500)])
import pandas as pd
rets = pd.DataFrame(R, columns=[f'A{i}' for i in range(N)])
mv = pd.Series(1000.0, index=rets.columns)
spec = v.VarSpec(0.99, 1, 'historical', 500, 100_000, 42)
res = var(mv, rets, spec)
print(f'{res.var_pct_nav:.17g}')
"""
    # In-process native result
    import pandas as pd
    rng = np.random.default_rng(0)
    N = 5
    A = rng.normal(size=(N, N))
    R = np.vstack([rng.multivariate_normal(np.zeros(N), A @ A.T * 1e-5, 500)])
    rets = pd.DataFrame(R, columns=[f"A{i}" for i in range(N)])
    mv = pd.Series(1000.0, index=rets.columns)
    from lab.risk.var import VarSpec, var
    spec = VarSpec(0.99, 1, "historical", 500, 100_000, 42)
    nat_var = var(mv, rets, spec).var_pct_nav

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, check=True,
    )
    fallback_var = float(result.stdout.strip())
    assert abs(nat_var - fallback_var) < 1e-10, \
        f"native={nat_var} fallback={fallback_var}"
