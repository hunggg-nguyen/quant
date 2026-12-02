"""Rolling out-of-sample VaR backtest + Kupiec / Christoffersen tests + traffic light."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2, norm

from lab.errors import InsufficientHistory
from lab.native import HAVE_NATIVE, _core
from lab.stats.returns import cov


@dataclass(frozen=True)
class TestResult:
    stat: float
    p_value: float


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * np.log(y)


def kupiec(exceptions: np.ndarray, p: float) -> TestResult:
    n, x = len(exceptions), int(np.sum(exceptions))
    pi = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = max(0.0, -2 * (ll0 - ll1))
    return TestResult(lr, float(chi2.sf(lr, 1)))


def christoffersen(exceptions: np.ndarray, p: float) -> tuple[TestResult, TestResult]:
    """Returns (independence, conditional coverage)."""
    e = np.asarray(exceptions, dtype=int)
    a, b = e[:-1], e[1:]
    n00 = int(((a == 0) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
           + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))
    lr_ind = max(0.0, -2 * (ll0 - ll1))
    lr_cc = kupiec(e, p).stat + lr_ind
    return (TestResult(lr_ind, float(chi2.sf(lr_ind, 1))),
            TestResult(lr_cc, float(chi2.sf(lr_cc, 2))))


def traffic_light(x: int, n: int, p: float) -> str:
    """Basel-style zones from the binomial CDF: green <95%, yellow <99.99%, else red."""
    cum = float(binom.cdf(x, n, p))
    return "green" if cum < 0.95 else "yellow" if cum < 0.9999 else "red"


@dataclass(frozen=True)
class BacktestResult:
    method: str
    n: int
    exceptions: int
    expected: float
    kupiec: TestResult
    independence: TestResult
    cond_coverage: TestResult
    zone: str
    series: pd.DataFrame


@dataclass(frozen=True)
class BacktestSummary:
    name: str
    confidence: float
    window: int
    date_range: tuple[str, str]
    results: dict[str, BacktestResult]


def backtest(port_rets: pd.Series, confidence: float = 0.99, window: int = 250,
             method: str = "historical", min_forecasts: int = 100) -> BacktestResult:
    """Forecast for day t uses only returns before t (no look-ahead).

    port_rets: daily returns of the constant-weight portfolio (pseudo-history).
    """
    r = port_rets.dropna()
    if len(r) - window < min_forecasts:
        raise InsufficientHistory(f"{len(r) - window} forecasts; need >= {min_forecasts}")
    p = 1 - confidence
    a = r.to_numpy()
    fc = np.empty(len(a) - window)
    for k, t in enumerate(range(window, len(a))):
        h = a[t - window:t]
        if method == "historical":
            fc[k] = -np.quantile(h, p, method="lower")
        elif method == "parametric":
            fc[k] = -h.mean() + norm.ppf(confidence) * h.std(ddof=1)
        else:
            raise ValueError(method)
    actual = a[window:]
    exc = (actual < -fc).astype(int)
    kp = kupiec(exc, p)
    ind, cc = christoffersen(exc, p)
    df = pd.DataFrame({"ret": actual, "var": fc, "exception": exc}, index=r.index[window:])
    return BacktestResult(method, len(exc), int(exc.sum()), len(exc) * p, kp, ind, cc,
                          traffic_light(int(exc.sum()), len(exc), p), df)


def _mc_rolling_var(rets: pd.DataFrame, w: np.ndarray, window: int,
                    confidence: float, paths: int, seed: int) -> np.ndarray:
    """Rolling MC VaR using asset-level returns + current weights. Returns forecast array."""
    T, N = rets.shape
    n_fc = T - window
    fc = np.empty(n_fc)
    mu_arr = np.empty(N)
    for k in range(n_fc):
        block = rets.iloc[k:k + window].to_numpy()
        mu_arr[:] = block.mean(axis=0)
        sigma = cov(pd.DataFrame(block), "lw").to_numpy()
        try:
            L = np.linalg.cholesky(sigma + 1e-12 * np.eye(N))
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.maximum(np.diag(sigma), 1e-10)))
        if HAVE_NATIVE and _core is not None:
            v, _ = _core.mc_var_es(
                np.ascontiguousarray(mu_arr, dtype=np.float64),
                np.ascontiguousarray(L, dtype=np.float64),
                np.ascontiguousarray(w, dtype=np.float64),
                None, paths, seed + k, 1.0, confidence,
            )
        else:
            rng = np.random.default_rng(seed + k)
            half = paths // 2
            zs = rng.standard_normal((half, N))
            zs = np.vstack([zs, -zs])
            sim = (mu_arr + zs @ L.T) @ w
            v = float(-np.quantile(sim, 1 - confidence, method="lower"))
        fc[k] = max(v, 0.0)
    return fc


def _full_sample_result(port_rets: pd.Series, var_est: float, method: str,
                        confidence: float) -> BacktestResult:
    """Wrap a single-number VaR estimate as a BacktestResult for display/charting."""
    a = port_rets.to_numpy()
    p = 1 - confidence
    fc = np.full(len(a), var_est)
    exc = (a < -fc).astype(int)
    kp = kupiec(exc, p)
    ind, cc = christoffersen(exc, p)
    df = pd.DataFrame({"ret": a, "var": fc, "exception": exc}, index=port_rets.index)
    return BacktestResult(method, len(exc), int(exc.sum()), len(exc) * p, kp, ind, cc,
                          traffic_light(int(exc.sum()), len(exc), p), df)


_ALL_DEFAULT = ["historical", "parametric", "monte_carlo"]


def _make_bt_result(method: str, fc: np.ndarray, actual: np.ndarray,
                    index: pd.Index, p: float) -> BacktestResult:
    exc = (actual < -fc).astype(int)
    kp = kupiec(exc, p)
    ind, cc = christoffersen(exc, p)
    df = pd.DataFrame({"ret": actual, "var": fc, "exception": exc}, index=index)
    return BacktestResult(method, len(exc), int(exc.sum()), len(exc) * p, kp, ind, cc,
                          traffic_light(int(exc.sum()), len(exc), p), df)


def backtest_multi(
    port_rets: pd.Series,
    rets: pd.DataFrame,
    mv: pd.Series,
    confidence: float = 0.99,
    window: int = 250,
    methods: list[str] | None = None,
    mc_paths: int = 10_000,
    seed: int = 42,
    min_forecasts: int = 100,
) -> dict[str, BacktestResult]:
    """Run multiple VaR backtest methods and return one BacktestResult per method.

    Rolling methods (hist/parametric/mc): re-estimated at each step — true out-of-sample.
    Full-sample methods (fhs/evt): single estimate vs entire series — indicative only.
    """
    methods = methods if methods is not None else list(_ALL_DEFAULT)
    r = port_rets.dropna()
    if len(r) - window < min_forecasts:
        raise InsufficientHistory(f"{len(r) - window} forecasts; need >= {min_forecasts}")

    p = 1 - confidence
    a = r.to_numpy()
    n_fc = len(a) - window
    results: dict[str, BacktestResult] = {}

    # ── rolling methods ──────────────────────────────────────────────────────
    # Pre-compute common arrays for the rolling loops
    fc_hist: np.ndarray | None = None
    fc_param: np.ndarray | None = None

    if "historical" in methods or "parametric" in methods:
        fc_h = np.empty(n_fc)
        fc_q = np.empty(n_fc)
        for k, t in enumerate(range(window, len(a))):
            h = a[t - window:t]
            fc_h[k] = -np.quantile(h, p, method="lower")
            fc_q[k] = -h.mean() + norm.ppf(confidence) * h.std(ddof=1)
        fc_hist, fc_param = fc_h, fc_q

    actual = a[window:]
    if "historical" in methods and fc_hist is not None:
        results["historical"] = _make_bt_result("historical", fc_hist, actual, r.index[window:], p)

    if "parametric" in methods and fc_param is not None:
        results["parametric"] = _make_bt_result("parametric", fc_param, actual, r.index[window:], p)

    if "monte_carlo" in methods:
        # align rets to port_rets dates, then slice to same window coverage
        r_aligned = rets.reindex(r.index).dropna()
        nav = float(mv.sum())
        if nav > 0 and len(r_aligned) >= window + min_forecasts:
            w = (mv / nav).reindex(r_aligned.columns).fillna(0.0).to_numpy()
            # use only the overlapping tail
            r_mc = r_aligned.iloc[-(len(a)):].reset_index(drop=True)
            port_mc = r_mc.to_numpy() @ w
            fc_mc = _mc_rolling_var(r_mc, w, window, confidence, mc_paths, seed)
            actual_mc = port_mc[window:]
            idx = r.index[window:][:len(actual_mc)]
            results["monte_carlo"] = _make_bt_result(
                "monte_carlo", fc_mc[:len(idx)], actual_mc[:len(idx)], idx, p)

    # ── full-sample methods ──────────────────────────────────────────────────
    if "fhs" in methods:
        try:
            from lab.risk.extra import fhs_var
            res = fhs_var(mv, rets.reindex(r.index).dropna(), confidence, cash=0.0)
            results["fhs"] = _full_sample_result(r, res.var_pct_nav, "fhs", confidence)
        except Exception as _exc:  # noqa: BLE001
            import logging as _log
            _log.getLogger(__name__).debug("backtest: fhs skipped — %s", _exc)

    if "evt" in methods:
        try:
            from lab.risk.extra import evt_var_es
            var_evt, _, _xi, _beta = evt_var_es(a, confidence)
            results["evt"] = _full_sample_result(r, var_evt, "evt", confidence)
        except Exception as _exc:  # noqa: BLE001
            import logging as _log
            _log.getLogger(__name__).debug("backtest: evt skipped — %s", _exc)

    return results
