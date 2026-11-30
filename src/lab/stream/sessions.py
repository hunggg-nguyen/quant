"""Market-session awareness: a quiet equity feed outside trading hours is *closed*, not *stale*."""
from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import pandas as pd


@lru_cache(maxsize=1)
def _xnys() -> Any:
    import exchange_calendars as xcals
    return xcals.get_calendar("XNYS")


def is_equity_symbol(sym: str) -> bool:
    """US-listed equity/ETF-like symbol (not crypto, FX, index or an option key)."""
    return not (sym.endswith("-USD") or "=" in sym or sym.startswith("^") or "|" in sym)


def us_equity_open(sym: str, ts: float) -> bool:
    """True if `sym` should be trading at epoch `ts`. 24/7 and non-US-equity symbols are always 'open'.
    Regular session only (no pre/post market), holidays and half-days from the NYSE calendar."""
    if not is_equity_symbol(sym):
        return True
    t = pd.Timestamp(datetime.fromtimestamp(ts, UTC))
    try:
        return bool(_xnys().is_open_on_minute(t, ignore_breaks=True))
    except Exception:  # noqa: BLE001 - outside the calendar's range: assume open rather than hide staleness
        return True
