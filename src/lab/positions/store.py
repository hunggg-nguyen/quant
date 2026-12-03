"""Event-sourced positions. An append-only log is the source of truth; state is a projection.

Event types: SET/TRADE/CASH (positions and cash), IV (per-option implied-vol override) and LIMIT
(per-portfolio risk-limit override). Settings are events too, so they are audited and replayable.

Guarantees: idempotent by event_id, strictly ordered per portfolio via `version`, optimistic
concurrency via expected_version, rebuild-from-log == live state. Storage backends (SQLite here,
Postgres in `positions/pg.py`) only implement a few primitives; all rules live in `BaseStore`.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lab.errors import LabError

LIMIT_KEYS = ("var_pct_nav", "leverage", "single_name")
EVENT_TYPES = {"SET", "TRADE", "CASH", "IV", "LIMIT"}


class PositionError(LabError):
    code = "POSITION_ERROR"


class VersionConflict(PositionError):
    code = "VERSION_CONFLICT"


@dataclass(frozen=True)
class PositionState:
    portfolio: str
    version: int
    qty: dict[str, float]
    cash: float
    iv: dict[str, float] = field(default_factory=dict)         # option key -> implied vol override
    limits: dict[str, float] = field(default_factory=dict)     # risk-limit overrides


@dataclass(frozen=True)
class Event:
    event_id: str
    portfolio: str
    version: int
    type: str
    symbol: str | None
    qty: float
    price: float | None
    cash_delta: float
    ts: float


DDL = """CREATE TABLE IF NOT EXISTS events(
  event_id TEXT PRIMARY KEY, portfolio TEXT NOT NULL, version INTEGER NOT NULL, type TEXT NOT NULL,
  symbol TEXT, qty REAL, price REAL, cash_delta REAL, ts REAL,
  UNIQUE(portfolio, version))"""
COLS = "event_id,portfolio,version,type,symbol,qty,price,cash_delta,ts"


def project(portfolio: str, events: list[Event]) -> PositionState:
    """Fold an event list into the current state (also the crash-recovery path)."""
    qty: dict[str, float] = {}
    iv: dict[str, float] = {}
    limits: dict[str, float] = {}
    cash, version = 0.0, 0
    for e in events:
        if e.type == "TRADE" and e.symbol:
            qty[e.symbol] = qty.get(e.symbol, 0.0) + e.qty
            if abs(qty[e.symbol]) < 1e-12:
                del qty[e.symbol]
        elif e.type == "SET" and e.symbol:
            qty[e.symbol] = e.qty
            if abs(e.qty) < 1e-12:
                del qty[e.symbol]
        elif e.type == "IV" and e.symbol:
            if e.price is None:
                iv.pop(e.symbol, None)
            else:
                iv[e.symbol] = e.price
        elif e.type == "LIMIT" and e.symbol:
            if e.price is None:
                limits.pop(e.symbol, None)
            else:
                limits[e.symbol] = e.price
        cash += e.cash_delta
        version = e.version
    return PositionState(portfolio, version, qty, cash, iv, limits)


class BaseStore(ABC):
    @abstractmethod
    def _atomic(self, portfolio: str) -> Any:
        """Context manager: a write transaction serialized per portfolio (yields a backend handle)."""

    @abstractmethod
    def _read(self) -> Any:
        """Context manager yielding a backend handle for reads."""

    @abstractmethod
    def _events(self, tx: Any, portfolio: str) -> list[Event]: ...

    @abstractmethod
    def _find(self, tx: Any, event_id: str) -> Event | None: ...

    @abstractmethod
    def _insert(self, tx: Any, e: Event) -> None: ...

    def close(self) -> None:
        """Release backend resources (no-op for SQLite)."""

    # ---- reads ----
    def state(self, portfolio: str) -> PositionState:
        with self._read() as tx:
            return project(portfolio, self._events(tx, portfolio))

    def aggregate(self, portfolios: list[str], name: str = "ALL") -> PositionState:
        """Read-only combined state of several portfolios (positions/cash summed, IV overrides merged;
        limits are per-portfolio so the aggregate has none)."""
        qty: dict[str, float] = {}
        iv: dict[str, float] = {}
        cash, version = 0.0, 0
        for p in portfolios:
            st = self.state(p)
            cash += st.cash
            version += st.version
            iv.update(st.iv)
            for k, v in st.qty.items():
                qty[k] = qty.get(k, 0.0) + v
        return PositionState(name, version, {k: v for k, v in qty.items() if abs(v) >= 1e-12}, cash, iv, {})

    # ---- writes ----
    @staticmethod
    def _validate(type_: str, symbol: str | None, qty: float, price: float | None,
                  cash_delta: float | None) -> float:
        """Rules for each event type; returns the cash delta to record."""
        if type_ not in EVENT_TYPES:
            raise PositionError(f"unknown event type {type_}")
        if type_ == "TRADE":
            if symbol is None or qty == 0 or price is None or price <= 0:
                raise PositionError("TRADE needs symbol, non-zero qty and positive price")
            return -qty * price if cash_delta is None else cash_delta
        if type_ == "CASH":
            if cash_delta is None:
                raise PositionError("CASH needs cash_delta")
            return cash_delta
        if type_ == "SET":
            if symbol is None:
                raise PositionError("SET needs symbol")
        elif type_ == "IV":
            if symbol is None or "|" not in symbol:
                raise PositionError("IV needs an option key as symbol")
            if price is not None and not 0.01 <= price <= 5.0:
                raise PositionError("IV must be between 0.01 and 5.0 (1% to 500%), or None to clear")
        elif type_ == "LIMIT":
            if symbol not in LIMIT_KEYS:
                raise PositionError(f"LIMIT symbol must be one of {LIMIT_KEYS}")
            if price is not None and not price > 0:
                raise PositionError("LIMIT must be positive, or None to clear")
        return 0.0

    def append(self, portfolio: str, type_: str, event_id: str, symbol: str | None = None,
               qty: float = 0.0, price: float | None = None, cash_delta: float | None = None,
               expected_version: int | None = None) -> tuple[Event, bool]:
        """Returns (event, created). Duplicate event_id => returns the original, created=False."""
        cd = self._validate(type_, symbol, qty, price, cash_delta)
        with self._atomic(portfolio) as tx:
            dup = self._find(tx, event_id)
            if dup:
                return dup, False
            evs = self._events(tx, portfolio)
            cur = evs[-1].version if evs else 0
            if expected_version is not None and expected_version != cur:
                raise VersionConflict(f"expected version {expected_version}, current {cur}")
            e = Event(event_id, portfolio, cur + 1, type_, symbol, qty, price, cd, time.time())
            self._insert(tx, e)
            return e, True

    def seed(self, portfolio: str, qty: dict[str, float], cash: float) -> None:
        """Initialize from a portfolio file only if the log is empty (idempotent restarts)."""
        if self.state(portfolio).version:
            return
        for s, q in qty.items():
            self.append(portfolio, "SET", f"seed:{portfolio}:{s}", s, q)
        self.append(portfolio, "CASH", f"seed:{portfolio}:cash", cash_delta=cash)

    def dump(self, portfolio: str) -> str:
        with self._read() as tx:
            return json.dumps([e.__dict__ for e in self._events(tx, portfolio)])


class PositionStore(BaseStore):
    """SQLite backend (single host; safe across threads and processes)."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.con = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=30)
        self.con.execute(DDL)
        self.lock = threading.Lock()

    @contextmanager
    def _atomic(self, portfolio: str) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.con.execute("BEGIN IMMEDIATE")          # cross-process write lock
            try:
                yield self.con
                self.con.execute("COMMIT")
            except BaseException:
                self.con.execute("ROLLBACK")
                raise

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            yield self.con

    def _events(self, tx: sqlite3.Connection, portfolio: str) -> list[Event]:
        rows = tx.execute(f"SELECT {COLS} FROM events WHERE portfolio=? ORDER BY version", (portfolio,)).fetchall()
        return [Event(*r) for r in rows]

    def _find(self, tx: sqlite3.Connection, event_id: str) -> Event | None:
        r = tx.execute(f"SELECT {COLS} FROM events WHERE event_id=?", (event_id,)).fetchone()
        return Event(*r) if r else None

    def _insert(self, tx: sqlite3.Connection, e: Event) -> None:
        tx.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)",
                   (e.event_id, e.portfolio, e.version, e.type, e.symbol, e.qty, e.price, e.cash_delta, e.ts))
