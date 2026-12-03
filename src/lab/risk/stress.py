"""Stress testing: historical replay and hypothetical shocks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from lab.risk.extra import beta as _beta

SCENARIOS: dict[str, tuple[date, date]] = {
    "gfc_lehman": (date(2008, 9, 12), date(2008, 10, 10)),
    "flash_crash_2010": (date(2010, 5, 5), date(2010, 5, 7)),
    "us_downgrade_2011": (date(2011, 7, 29), date(2011, 8, 8)),
    "volmageddon_2018": (date(2018, 1, 26), date(2018, 2, 8)),
    "q4_2018": (date(2018, 9, 28), date(2018, 12, 24)),
    "covid_2020": (date(2020, 2, 19), date(2020, 3, 23)),
    "rates_2022": (date(2022, 1, 3), date(2022, 10, 12)),
    "svb_2023": (date(2023, 3, 8), date(2023, 3, 17)),
    "luna_2022": (date(2022, 5, 5), date(2022, 5, 13)),
    "ftx_2022": (date(2022, 11, 7), date(2022, 11, 10)),
}


@dataclass(frozen=True)
class StressResult:
    name: str
    pnl: pd.Series          # per-asset P&L ($)
    total: float
    pct_nav: float
    coverage: float         # share of gross exposure that had data / was shocked
    missing: list[str]


def _result(name: str, mv: pd.Series, ret: pd.Series, nav: float, missing: list[str]) -> StressResult:
    pnl = (mv * ret.reindex(mv.index)).fillna(0.0)
    gross = float(mv.abs().sum())
    cov = 1.0 - float(mv[missing].abs().sum()) / gross if gross else 0.0
    total = float(pnl.sum())
    return StressResult(name, pnl, total, total / nav if nav else 0.0, cov, missing)


def scenario_returns(adj_close: dict[str, pd.Series], syms: list[str], start: date, end: date
                     ) -> tuple[dict[str, float], list[str]]:
    """Per-symbol return over [start, end] and the symbols with no data covering that window."""
    rets: dict[str, float] = {}
    missing: list[str] = []
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    for sym in syms:
        px = adj_close.get(sym)
        if px is None or px.empty or px.index.min() > s or px.index.max() < e:
            missing.append(sym)
            continue
        rets[sym] = float(px[:e].iloc[-1] / px[:s].iloc[-1] - 1)
    return rets, missing


def historical(name: str, mv: pd.Series, adj_close: dict[str, pd.Series], start: date, end: date,
               nav: float) -> StressResult:
    """Replay start->end asset returns on current holdings. Assets lacking data at either end are
    reported in `missing` (contributing 0) so coverage is explicit, never silently ignored."""
    rets, missing = {}, []
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    for sym in mv.index:
        px = adj_close.get(sym)
        if px is None or px.empty or px.index.min() > s or px.index.max() < e:
            missing.append(sym)
            continue
        p0, p1 = px[:s].iloc[-1], px[:e].iloc[-1]
        rets[sym] = p1 / p0 - 1
    return _result(name, mv, pd.Series(rets, dtype=float), nav, missing)


def hypothetical(name: str, mv: pd.Series, shocks: dict[str, float], nav: float,
                 default: float = 0.0) -> StressResult:
    ret = pd.Series({s: shocks.get(s, default) for s in mv.index})
    return _result(name, mv, ret, nav, [])


def beta_shock(name: str, mv: pd.Series, rets: pd.DataFrame, market: str, shock: float,
               nav: float) -> StressResult:
    """Market shock transmitted through each asset's OLS beta to `market`."""
    m = rets[market]
    ret = {s: _beta(rets[s], m) * shock for s in mv.index}
    return _result(name, mv, pd.Series(ret), nav, [])
