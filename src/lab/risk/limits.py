"""Risk limit checks."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DEFAULT_LIMITS = {"var_pct_nav": 0.03, "leverage": 2.0, "single_name": 0.25}


@dataclass(frozen=True)
class Breach:
    rule: str
    value: float
    limit: float


def check(nav: float, var_pct: float, mv: pd.Series, limits: dict[str, float] | None = None
          ) -> list[Breach]:
    lim = {**DEFAULT_LIMITS, **(limits or {})}
    out = []
    if var_pct > lim["var_pct_nav"]:
        out.append(Breach("var_pct_nav", var_pct, lim["var_pct_nav"]))
    lev = float(mv.abs().sum() / nav)
    if lev > lim["leverage"]:
        out.append(Breach("leverage", lev, lim["leverage"]))
    top = float(mv.abs().max() / nav)
    if top > lim["single_name"]:
        out.append(Breach(f"single_name:{mv.abs().idxmax()}", top, lim["single_name"]))
    return out
