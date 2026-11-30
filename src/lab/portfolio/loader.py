"""Load + validate a portfolio YAML; value positions at latest close."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from lab.errors import InvalidSpec
from lab.pricing.spec import parse_option


@dataclass(frozen=True)
class PortfolioSpec:
    name: str
    base: str
    cash: float
    qty: dict[str, float]                     # underlying assets only
    options: dict[str, float] = field(default_factory=dict)   # option key -> contracts


def load(path: str | Path) -> PortfolioSpec:
    d = yaml.safe_load(Path(path).read_text())  # safe_load only
    if not isinstance(d, dict) or "positions" not in d:
        raise InvalidSpec("portfolio file needs a 'positions' list")
    qty: dict[str, float] = {}
    opts: dict[str, float] = {}
    for p in d["positions"]:
        sym = str(p["symbol"]).strip().upper()
        q = float(p["qty"])
        try:
            spec = parse_option(sym)
        except ValueError as e:
            raise InvalidSpec(str(e)) from e
        if spec is not None:
            opts[spec.key] = opts.get(spec.key, 0.0) + q
        else:
            qty[sym] = qty.get(sym, 0.0) + q  # merge duplicates
    qty = {s: q for s, q in qty.items() if q != 0}
    opts = {s: q for s, q in opts.items() if q != 0}
    if not qty and not opts:
        raise InvalidSpec("portfolio has no non-zero positions")
    cash = d.get("cash", {})
    return PortfolioSpec(d.get("name", "portfolio"), d.get("base", "USD"),
                         float(sum(cash.values())) if isinstance(cash, dict) else float(cash), qty, opts)


def market_values(spec: PortfolioSpec, last_prices: pd.Series) -> pd.Series:
    return pd.Series({s: q * float(last_prices[s]) for s, q in spec.qty.items()})
