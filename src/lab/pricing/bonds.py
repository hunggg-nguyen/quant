"""Fixed-income analytics: price/yield/duration/convexity/DV01, curve bootstrap, key-rate DV01."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq


def cashflows(face: float, coupon: float, years: float, freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
    n = round(years * freq)
    t = np.arange(1, n + 1) / freq
    cf = np.full(n, face * coupon / freq)
    cf[-1] += face
    return t, cf


def price(face: float, coupon: float, years: float, ytm: float, freq: int = 2) -> float:
    t, cf = cashflows(face, coupon, years, freq)
    return float((cf / (1 + ytm / freq) ** (t * freq)).sum())


def yield_from_price(px: float, face: float, coupon: float, years: float, freq: int = 2) -> float:
    return float(brentq(lambda y: price(face, coupon, years, y, freq) - px, -0.05, 1.0))


def duration_convexity(face: float, coupon: float, years: float, ytm: float, freq: int = 2
                       ) -> tuple[float, float, float]:
    """(Macaulay duration, modified duration, convexity) in years."""
    t, cf = cashflows(face, coupon, years, freq)
    k = 1 + ytm / freq
    pv = cf / k ** (t * freq)
    p = pv.sum()
    mac = float((t * pv).sum() / p)
    conv = float((cf * t * (t + 1 / freq) / k ** (t * freq + 2)).sum() / p)
    return mac, mac / k, conv


def dv01(face: float, coupon: float, years: float, ytm: float, freq: int = 2) -> float:
    """Price change for a 1bp fall in yield, per `face`."""
    return price(face, coupon, years, ytm - 1e-4, freq) - price(face, coupon, years, ytm, freq)


def bootstrap_zero(par_yields: dict[float, float]) -> dict[float, float]:
    """Annual-pay par yields at integer maturities -> zero rates (iterative bootstrap).
    Maturities must be 1..N consecutive years (interpolate missing ones first)."""
    mats = sorted(par_yields)
    if mats != list(range(1, len(mats) + 1)):
        raise ValueError("par curve must have consecutive integer maturities starting at 1")
    zero: dict[float, float] = {}
    for n in mats:
        c = par_yields[n]
        pv_prev = sum(c / (1 + zero[k]) ** k for k in range(1, int(n)))
        zero[n] = ((1 + c) / (1 - pv_prev)) ** (1 / n) - 1
    return zero


def interp_curve(points: dict[float, float], t: float) -> float:
    xs = sorted(points)
    return float(np.interp(t, xs, [points[x] for x in xs]))


def key_rate_dv01(face: float, coupon: float, years: float, zero: dict[float, float],
                  buckets: Sequence[float] = (1, 2, 5, 10, 30), bump: float = 1e-4) -> dict[float, float]:
    """Key-rate DV01: price change for a 1bp *triangular* bump at each bucket of the zero curve."""
    t, cf = cashflows(face, coupon, years, 1)
    base = sum(c / (1 + interp_curve(zero, x)) ** x for x, c in zip(t, cf, strict=True))
    out = {}
    bk = list(buckets)
    for i, b in enumerate(bk):
        lo = bk[i - 1] if i else 0.0
        hi = bk[i + 1] if i + 1 < len(bk) else b + 1e9
        def bumped(x: float, b: float = b, lo: float = lo, hi: float = hi) -> float:
            if x <= lo or x >= hi:
                w = 0.0
            elif x <= b:
                w = (x - lo) / (b - lo) if b > lo else 1.0
            else:
                w = (hi - x) / (hi - b) if hi < 1e8 else 1.0
            return interp_curve(zero, x) + bump * w
        new = sum(c / (1 + bumped(x)) ** x for x, c in zip(t, cf, strict=True))
        out[b] = new - base
    return {k: -v for k, v in out.items()}
