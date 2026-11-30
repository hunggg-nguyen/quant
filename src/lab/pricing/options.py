"""Black-Scholes-Merton (with carry), Black-76, Garman-Kohlhagen, implied vol, CRR American."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from lab.native import HAVE_NATIVE, _core


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float      # per 1.00 (100 vol points) change in sigma
    theta: float     # per year
    rho: float


def bsm(S: float, K: float, T: float, r: float, sigma: float, call: bool = True,
        q: float = 0.0) -> Greeks:
    """q = dividend yield (or foreign rate for FX = Garman-Kohlhagen). Handles T->0, sigma->0."""
    sgn = 1.0 if call else -1.0
    if T <= 0 or sigma <= 0:
        fwd = S * math.exp(-q * max(T, 0)) - K * math.exp(-r * max(T, 0))
        price = max(sgn * fwd, 0.0)
        itm = (S > K) if call else (S < K)
        return Greeks(price, sgn * (1.0 if itm else 0.0) * math.exp(-q * max(T, 0)), 0.0, 0.0, 0.0, 0.0)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    eq, er = math.exp(-q * T), math.exp(-r * T)
    price = sgn * (S * eq * norm.cdf(sgn * d1) - K * er * norm.cdf(sgn * d2))
    delta = sgn * eq * norm.cdf(sgn * d1)
    gamma = eq * norm.pdf(d1) / (S * sq)
    vega = S * eq * norm.pdf(d1) * math.sqrt(T)
    theta = (-S * eq * norm.pdf(d1) * sigma / (2 * math.sqrt(T))
             - sgn * r * K * er * norm.cdf(sgn * d2) + sgn * q * S * eq * norm.cdf(sgn * d1))
    rho = sgn * K * T * er * norm.cdf(sgn * d2)
    return Greeks(price, delta, gamma, vega, theta, rho)


def bsm_vec(S: np.ndarray, K: float, T: float, r: float, sigma: float, call: bool = True,
            q: float = 0.0) -> np.ndarray:
    """Vectorized BSM price over an array of spot scenarios (full revaluation)."""
    sgn = 1.0 if call else -1.0
    S = np.asarray(S, dtype=float)
    if T <= 0 or sigma <= 0:
        fwd = S * math.exp(-q * max(T, 0)) - K * math.exp(-r * max(T, 0))
        return np.maximum(sgn * fwd, 0.0)
    sq = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    return np.asarray(sgn * (S * math.exp(-q * T) * norm.cdf(sgn * d1) - K * math.exp(-r * T) * norm.cdf(sgn * d2)))


def black76(F: float, K: float, T: float, r: float, sigma: float, call: bool = True) -> Greeks:
    """Options on futures: BSM with q = r on the forward."""
    return bsm(F, K, T, r, sigma, call, q=r)


def implied_vol(price: float, S: float, K: float, T: float, r: float, call: bool = True,
                q: float = 0.0) -> float:
    """Brent root-find; returns NaN (never raises) for no-arbitrage violations / unsolvable."""
    if HAVE_NATIVE and _core is not None:
        return float(_core.implied_vol(price, S, K, T, r, call, q))
    if T <= 0 or price <= 0:
        return float("nan")
    fwd = S * math.exp(-q * T) - K * math.exp(-r * T)
    lo_b = max(fwd if call else -fwd, 0.0)
    hi_b = S * math.exp(-q * T) if call else K * math.exp(-r * T)
    if price < lo_b - 1e-12 or price > hi_b + 1e-12:
        return float("nan")
    def _f(s: float) -> float:
        return bsm(S, K, T, r, s, call, q).price - price
    try:
        return float(brentq(_f, 1e-6, 10.0, xtol=1e-10))
    except ValueError:
        return float("nan")


def american_crr(S: float, K: float, T: float, r: float, sigma: float, call: bool = False,
                 q: float = 0.0, steps: int = 400) -> float:
    """Cox-Ross-Rubinstein binomial with early exercise."""
    if HAVE_NATIVE and _core is not None:
        return float(_core.american_crr(S, K, T, r, sigma, call, q, steps))
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    prices = S * u ** (steps - j) * d**j
    v = np.maximum(prices - K, 0) if call else np.maximum(K - prices, 0)
    for i in range(steps - 1, -1, -1):
        prices = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        ex = np.maximum(prices - K, 0) if call else np.maximum(K - prices, 0)
        v = np.maximum(v, ex)
    return float(v[0])


def delta_gamma_pnl(g: Greeks, dS: np.ndarray, qty: float = 1.0) -> np.ndarray:
    """Second-order P&L approximation for option position: qty*(delta*dS + 0.5*gamma*dS^2)."""
    return qty * (g.delta * dS + 0.5 * g.gamma * dS**2)


def option_var(S: float, K: float, T: float, r: float, sigma: float, call: bool, qty: float,
               ret_sims: np.ndarray, conf: float = 0.99, q: float = 0.0, horizon: float = 1 / 252,
               method: str = "full") -> float:
    """VaR ($) of an option position given simulated underlying returns (one-day).
    method: full (reprice each scenario) | delta_gamma | delta."""
    g0 = bsm(S, K, T, r, sigma, call, q)
    dS = S * ret_sims
    if method == "full":
        pnl = qty * (bsm_vec(S + dS, K, T - horizon, r, sigma, call, q) - g0.price)
    elif method == "delta_gamma":
        pnl = delta_gamma_pnl(g0, dS, qty)
    else:
        pnl = qty * g0.delta * dS
    return float(-np.quantile(pnl, 1 - conf, method="lower"))
