"""Return construction and covariance estimation."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from lab.errors import InsufficientHistory


def returns(prices: pd.DataFrame, kind: Literal["log", "simple"] = "simple") -> pd.DataFrame:
    """Per-asset returns. Log fails on non-positive prices, so reject them explicitly."""
    if kind == "log":
        if (prices <= 0).any().any():
            raise ValueError("log returns need strictly positive prices; use kind='simple'")
        out = np.log(prices).diff()
    else:
        out = prices.pct_change(fill_method=None)
    return out.iloc[1:]


def cov(rets: pd.DataFrame, method: Literal["sample", "lw", "ewma"] = "lw",
        lam: float = 0.94) -> pd.DataFrame:
    """Covariance matrix, guaranteed symmetric PSD (eigenvalue clipped if needed)."""
    x = rets.dropna()
    if len(x) < 2:
        raise InsufficientHistory(f"need >=2 observations, got {len(x)}")
    a = x.to_numpy()
    if method == "sample":
        c = np.cov(a, rowvar=False, ddof=1)
    elif method == "lw":
        c = LedoitWolf().fit(a).covariance_
    elif method == "ewma":
        n = len(a)
        w = lam ** np.arange(n - 1, -1, -1)
        w /= w.sum()
        m = a - (w[:, None] * a).sum(0)
        c = (m * w[:, None]).T @ m
    else:
        raise ValueError(method)
    c = np.atleast_2d(c)
    c = (c + c.T) / 2
    vals, vecs = np.linalg.eigh(c)
    if vals.min() < 0:
        c = (vecs * np.clip(vals, 0, None)) @ vecs.T
    return pd.DataFrame(c, index=x.columns, columns=x.columns)
