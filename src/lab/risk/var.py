"""VaR / ES: historical, parametric (normal), Monte Carlo. Losses are reported positive."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from lab.errors import InsufficientHistory, InvalidSpec, NavNonPositive
from lab.native import HAVE_NATIVE, _core
from lab.stats.returns import cov

Method = Literal["historical", "parametric", "monte_carlo"]


@dataclass(frozen=True)
class VarSpec:
    confidence: float = 0.99
    horizon_days: int = 1
    method: Method = "historical"
    window: int = 500
    mc_paths: int = 100_000
    seed: int | None = 42
    bootstrap_reps: int = 0

    def validate(self) -> None:
        if not 0.5 < self.confidence < 1:
            raise InvalidSpec("confidence must be in (0.5, 1)")
        if not 1 <= self.horizon_days <= 252:
            raise InvalidSpec("horizon_days must be in [1, 252]")


@dataclass(frozen=True)
class RiskResult:
    var_abs: float
    var_pct_nav: float
    es_abs: float
    es_pct_nav: float
    n_obs: int
    method: str
    ci_var: tuple[float, float] | None = None
    warnings: list[str] = field(default_factory=list)
    fingerprint: str = ""


def _hist(pnl_pct: np.ndarray, conf: float) -> tuple[float, float]:
    """VaR/ES as positive loss fractions from a sample of portfolio returns."""
    q = np.quantile(pnl_pct, 1 - conf, method="lower")  # conservative
    tail = pnl_pct[pnl_pct <= q]
    return float(-q), float(-tail.mean())


def _weights(positions_mv: pd.Series) -> tuple[pd.Series, float]:
    nav = float(positions_mv.sum())
    if nav <= 0:
        raise NavNonPositive(f"NAV={nav}; weights undefined")
    return positions_mv / nav, nav


def var(positions_mv: pd.Series, rets: pd.DataFrame, spec: VarSpec,
        cash: float = 0.0, gamma_usd: pd.Series | None = None) -> RiskResult:
    """positions_mv: market value per asset (negative = short). Cash adds to NAV, zero risk.

    gamma_usd (optional): dollar gamma per asset, so P&L gets a second-order term 0.5 * gamma_usd * r^2
    (options, delta-gamma). Applied to the historical and Monte Carlo methods; parametric stays linear."""
    spec.validate()
    missing = positions_mv.index.difference(rets.columns)
    if len(missing):
        raise InsufficientHistory(f"no return history for: {list(missing)}")
    rets = rets[positions_mv.index].dropna().iloc[-spec.window:]
    if len(rets) < 30:
        raise InsufficientHistory(f"{len(rets)} observations; need >= 30")
    w, nav = _weights(pd.concat([positions_mv, pd.Series({"__cash__": cash})]))
    w = w.drop("__cash__")
    gw = (gamma_usd.reindex(w.index).fillna(0.0) / nav).to_numpy() if gamma_usd is not None else None
    warns: list[str] = []
    h = spec.horizon_days
    conf = spec.confidence
    ci = None

    if spec.method == "historical":
        p = rets.to_numpy() @ w.to_numpy()
        if gw is not None:
            p = p + 0.5 * (rets.to_numpy() ** 2) @ gw          # delta-gamma second-order term
        if h > 1:  # overlapping h-day sums of log-ish returns (approx), not sqrt-scaling
            c = np.concatenate([[0], np.cumsum(p)])
            p = c[h:] - c[:-h]
        if len(p) * (1 - conf) < 5:
            warns.append("fewer than 5 tail observations; estimate is noisy")
        if HAVE_NATIVE and _core is not None:
            p_c = np.ascontiguousarray(p, dtype=np.float64)
            v, e = _core.hist_var_es(p_c, conf)
        else:
            v, e = _hist(p, conf)
        if spec.bootstrap_reps:
            rng = np.random.default_rng(spec.seed)
            bs = [_hist(rng.choice(p, len(p)), conf)[0] for _ in range(spec.bootstrap_reps)]
            ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    else:
        mu = rets.mean().to_numpy()
        sigma = cov(rets, "lw").to_numpy()
        mp = float(w.to_numpy() @ mu) * h
        sp = float(np.sqrt(w.to_numpy() @ sigma @ w.to_numpy() * h))
        if spec.method == "parametric":
            z = norm.ppf(conf)
            v = -mp + z * sp
            e = -mp + sp * norm.pdf(z) / (1 - conf)
        else:
            lchol = np.linalg.cholesky(sigma + 1e-12 * np.eye(len(sigma)))
            if HAVE_NATIVE and _core is not None:
                seed_val = spec.seed if spec.seed is not None else 42
                v, e = _core.mc_var_es(
                    np.ascontiguousarray(mu, dtype=np.float64),
                    np.ascontiguousarray(lchol, dtype=np.float64),
                    np.ascontiguousarray(w.to_numpy(), dtype=np.float64),
                    np.ascontiguousarray(gw, dtype=np.float64) if gw is not None else None,
                    spec.mc_paths, seed_val, float(h), conf,
                )
            else:
                rng = np.random.default_rng(spec.seed)
                half = spec.mc_paths // 2  # antithetic
                zs = rng.standard_normal((half, len(w)))
                zs = np.vstack([zs, -zs])
                ret_sim = mu * h + zs @ lchol.T * np.sqrt(h)
                sim = ret_sim @ w.to_numpy()
                if gw is not None:
                    sim = sim + 0.5 * (ret_sim ** 2) @ gw
                v, e = _hist(sim, conf)
                se = float(np.std(sim) / np.sqrt(len(sim)))
                warns.append(f"MC standard error of mean ~{se:.2e}")
    fp = hashlib.sha256(
        (str(spec) + str(rets.index[0]) + str(rets.index[-1]) + str(rets.shape)).encode()
    ).hexdigest()[:16]
    return RiskResult(v * nav, v, e * nav, e, len(rets), spec.method, ci, warns, fp)


def component_var(positions_mv: pd.Series, rets: pd.DataFrame, conf: float = 0.99,
                  cash: float = 0.0) -> pd.DataFrame:
    """Parametric Euler allocation. Components sum to total parametric VaR (zero-mean)."""
    missing = positions_mv.index.difference(rets.columns)
    if len(missing):
        raise InsufficientHistory(f"no return history for: {list(missing)}")
    rets = rets[positions_mv.index].dropna()
    w, nav = _weights(pd.concat([positions_mv, pd.Series({"__cash__": cash})]))
    w = w.drop("__cash__")
    s = cov(rets, "lw").to_numpy()
    wv = w.to_numpy()
    sp = float(np.sqrt(wv @ s @ wv))
    if sp == 0.0:
        return pd.DataFrame({"marginal": 0.0, "component_var": 0.0, "pct": 0.0}, index=w.index)
    z = norm.ppf(conf)
    marginal = z * (s @ wv) / sp
    comp = wv * marginal * nav
    total = comp.sum()
    return pd.DataFrame({"marginal": marginal, "component_var": comp,
                         "pct": comp / total}, index=w.index)
