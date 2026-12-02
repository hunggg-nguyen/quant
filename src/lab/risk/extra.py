"""Additional risk models: component ES (historical), EVT/GPD tails, filtered historical simulation,
liquidity, factor/beta decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from lab.errors import InsufficientHistory
from lab.native import HAVE_NATIVE, _core
from lab.risk.var import RiskResult, _hist, _weights


def component_es(mv: pd.Series, rets: pd.DataFrame, conf: float = 0.99, cash: float = 0.0
                 ) -> pd.DataFrame:
    """Historical Euler allocation of ES: mean of each position's P&L over the tail scenarios.
    Components sum exactly to total ES (a true allocation, unlike noisy historical component VaR)."""
    r = rets[mv.index].dropna()
    w, nav = _weights(pd.concat([mv, pd.Series({"__cash__": cash})]))
    w = w.drop("__cash__")
    p = r.to_numpy() @ w.to_numpy()
    q = np.quantile(p, 1 - conf, method="lower")
    tail = p <= q
    comp = -(r.to_numpy()[tail] * w.to_numpy()).mean(axis=0) * nav
    out = pd.DataFrame({"component_es": comp}, index=w.index)
    out["pct"] = out["component_es"] / out["component_es"].sum()
    return out


def evt_var_es(pnl_pct: np.ndarray, conf: float = 0.99, tail_frac: float = 0.10
               ) -> tuple[float, float, float, float]:
    """Peaks-over-threshold GPD fit. Returns (VaR, ES, xi, beta) as positive loss fractions.
    ES is NaN when xi >= 1 (infinite mean)."""
    loss = -np.asarray(pnl_pct, dtype=float)
    n = len(loss)
    u = float(np.quantile(loss, 1 - tail_frac))
    exc = loss[loss > u] - u
    if len(exc) < 30:
        raise InsufficientHistory(f"only {len(exc)} tail exceedances; need >= 30 for GPD fit")
    xi, _, beta = genpareto.fit(exc, floc=0)
    ratio = (n / len(exc)) * (1 - conf)
    var = u + beta * np.log(1 / ratio) if abs(xi) < 1e-9 else u + beta / xi * (ratio ** (-xi) - 1)
    es = float("nan") if xi >= 1 else float((var + beta - xi * u) / (1 - xi))
    return float(var), es, float(xi), float(beta)


def fhs_var(mv: pd.Series, rets: pd.DataFrame, conf: float = 0.99, cash: float = 0.0,
            paths: int = 20_000, seed: int | None = 42, gamma_usd: pd.Series | None = None) -> RiskResult:
    """Filtered historical simulation: GARCH(1,1) per asset -> standardized residual vectors
    (preserving cross-sectional dependence) rescaled to next-day forecast vol."""
    from arch import arch_model

    r = rets[mv.index].dropna()
    if len(r) < 250:
        raise InsufficientHistory(f"{len(r)} obs; FHS needs >= 250")
    w, nav = _weights(pd.concat([mv, pd.Series({"__cash__": cash})]))
    w = w.drop("__cash__")
    z = np.empty(r.shape)
    sig_next = np.empty(r.shape[1])
    mu = r.mean().to_numpy()
    warns: list[str] = []
    for j, col in enumerate(r.columns):
        x = r[col].to_numpy() * 100
        try:
            res = arch_model(x, mean="constant", vol="garch", p=1, q=1, rescale=False).fit(
                disp="off", show_warning=False)
            if res.convergence_flag != 0:
                raise RuntimeError("no convergence")
            z[:, j] = (x - res.params["mu"]) / res.conditional_volatility
            sig_next[j] = float(np.sqrt(res.forecast(horizon=1).variance.iloc[-1, 0])) / 100
            mu[j] = res.params["mu"] / 100
        except Exception:  # noqa: BLE001 - fall back to EWMA vol if GARCH fails
            lam = 0.94
            wts = lam ** np.arange(len(x) - 1, -1, -1)
            var_e = float((wts * (x - x.mean()) ** 2).sum() / wts.sum())
            z[:, j] = (x - x.mean()) / np.sqrt(var_e)
            sig_next[j] = np.sqrt(var_e) / 100
            warns.append(f"{col}: GARCH failed, EWMA fallback")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(z), paths)
    ret_sim = mu + z[idx] * sig_next
    sim = ret_sim @ w.to_numpy()
    if gamma_usd is not None:
        sim = sim + 0.5 * (ret_sim ** 2) @ (gamma_usd.reindex(w.index).fillna(0.0) / nav).to_numpy()
    v, e = _hist(sim, conf)
    return RiskResult(v * nav, v, e * nav, e, len(r), "fhs", None, warns, "")


def monte_carlo_crn(mv: pd.Series, rets: pd.DataFrame, conf: float, cash: float, paths: int,
                    model_version: int, gamma_usd: pd.Series | None = None) -> RiskResult:
    """MC VaR with common random numbers: the shock matrix depends only on (model_version, paths,
    n_assets), so VaR changes between runs reflect portfolio/price moves, never sampling noise."""
    from lab.risk.var import VarSpec, var
    return var(mv, rets, VarSpec(conf, 1, "monte_carlo", len(rets), paths, seed=model_version),
               cash=cash, gamma_usd=gamma_usd)


def liquidity_report(qty: pd.Series, adv_shares: pd.Series, last: pd.Series,
                     spread_frac: pd.Series | None = None, participation: float = 0.2
                     ) -> pd.DataFrame:
    """Days to liquidate at `participation` of ADV, plus half-spread liquidation cost ($)."""
    adv = adv_shares.reindex(qty.index)
    days = (qty.abs() / (participation * adv)).replace([np.inf], np.nan)
    out = pd.DataFrame({"qty": qty, "adv_shares": adv, "days_to_liquidate": days})
    if spread_frac is not None:
        s = spread_frac.reindex(qty.index).fillna(0.0)
        out["half_spread_cost"] = (qty.abs() * last.reindex(qty.index) * s / 2)
    return out


def corwin_schultz_spread(high: pd.Series, low: pd.Series) -> float:
    """Average bid-ask spread (fraction of price) from daily high/low (Corwin-Schultz 2012)."""
    if len(high) < 2:
        return float("nan")
    h, lo = np.log(high.to_numpy()), np.log(low.to_numpy())
    beta = (h[:-1] - lo[:-1]) ** 2 + (h[1:] - lo[1:]) ** 2
    gamma = (np.maximum(h[:-1], h[1:]) - np.minimum(lo[:-1], lo[1:])) ** 2
    den = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / den - np.sqrt(gamma / den)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return float(np.clip(spread, 0, None).mean())


def beta(asset: pd.Series, market: pd.Series, dimson: bool = False) -> float:
    """OLS beta; Dimson adds lead/lag market terms (fixes non-synchronous trading bias)."""
    if not dimson:
        d = pd.concat([asset, market], axis=1).dropna()
        return float(np.cov(d.iloc[:, 0], d.iloc[:, 1])[0, 1] / d.iloc[:, 1].var())
    x = pd.concat([asset, market.shift(1), market, market.shift(-1)], axis=1).dropna()
    X = np.column_stack([np.ones(len(x)), x.iloc[:, 1:].to_numpy()])
    coef = np.linalg.lstsq(X, x.iloc[:, 0].to_numpy(), rcond=None)[0]
    return float(coef[1:].sum())


def risk_decomposition(w: pd.Series, rets: pd.DataFrame, market: str) -> dict[str, float]:
    """Systematic vs idiosyncratic variance of the portfolio wrt `market`, plus beta and R^2."""
    r = rets.dropna()
    p = r[w.index] @ w
    m = r[market]
    b = float(np.cov(p, m)[0, 1] / m.var())
    sys_var = b**2 * float(m.var())
    tot = float(p.var())
    return {"beta": b, "r2": sys_var / tot if tot else 0.0, "systematic_vol": sys_var**0.5,
            "idio_vol": max(tot - sys_var, 0.0) ** 0.5,
            "tracking_error": float((p - m).std() * np.sqrt(252))}


def batch_hist_var(R: np.ndarray, W: np.ndarray, conf: float = 0.99) -> np.ndarray:
    """Historical VaR for P portfolios in one BLAS call. R: (T,N) returns, W: (P,N) weights.
    Returns (P,) VaR fractions. This is the multi-portfolio fast path."""
    L = R @ W.T                                   # (T, P) scenario P&Ls
    if HAVE_NATIVE and _core is not None:
        L_c = np.ascontiguousarray(L, dtype=np.float64)
        return np.asarray(_core.batch_hist_var(L_c, conf))
    return np.asarray(-np.quantile(L, 1 - conf, axis=0, method="lower"))


def factor_regression(port_rets: pd.Series, factors: pd.DataFrame, rf_col: str = "RF",
                      lags: int = 5) -> pd.DataFrame:
    """Fama-French style regression of excess portfolio returns on factor columns, with
    Newey-West (HAC) standard errors. Returns coef / se / t per term plus an R^2 row."""
    d = pd.concat([port_rets.rename("p"), factors], axis=1, join="inner").dropna()
    if len(d) < 60:
        raise InsufficientHistory(f"{len(d)} overlapping observations; need >= 60")
    fcols = [c for c in factors.columns if c != rf_col]
    y = (d["p"] - d[rf_col]).to_numpy() if rf_col in d else d["p"].to_numpy()
    X = np.column_stack([np.ones(len(d)), d[fcols].to_numpy()])
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)        # stable for rank-deficient X
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += w * (G + G.T)
    XtX_pinv = np.linalg.pinv(X.T @ X)                    # pinv for HAC sandwich only
    cov_b = XtX_pinv @ S @ XtX_pinv
    se = np.sqrt(np.diag(cov_b))
    r2 = 1 - (e @ e) / (((y - y.mean()) ** 2).sum())
    out = pd.DataFrame({"coef": b, "se": se, "t": b / se}, index=["alpha", *fcols])
    out.loc["R2"] = [r2, np.nan, np.nan]
    return out
