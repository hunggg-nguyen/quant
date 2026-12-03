"""Postgres backend for the position event log (multi-host). Same rules as the SQLite store — they live
in BaseStore — only storage primitives differ. Appends are serialized per portfolio with a Postgres
advisory lock, so any number of gateways on any number of hosts can write safely."""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg

from lab.positions.store import COLS, BaseStore, Event

DDL = """CREATE TABLE IF NOT EXISTS events(
  event_id TEXT PRIMARY KEY, portfolio TEXT NOT NULL, version INTEGER NOT NULL, type TEXT NOT NULL,
  symbol TEXT, qty DOUBLE PRECISION, price DOUBLE PRECISION, cash_delta DOUBLE PRECISION, ts DOUBLE PRECISION,
  UNIQUE(portfolio, version))"""


class _Reader:
    """Read handle that survives a dropped connection (Postgres restart, idle timeout): reconnect once, retry."""

    def __init__(self, store: PgPositionStore) -> None:
        self.store = store

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> psycopg.Cursor[Any]:
        try:
            return self.store._conn().execute(sql, params)
        except psycopg.OperationalError:
            self.store._local.con = None
            return self.store._conn().execute(sql, params)


class PgPositionStore(BaseStore):
    def __init__(self, url: str) -> None:
        self.url = url
        self._local = threading.local()
        self._all: list[psycopg.Connection[Any]] = []
        self._lock = threading.Lock()
        with psycopg.connect(url, autocommit=True) as con:
            con.execute(DDL)

    # reads: one cached autocommit connection per thread (the engine polls every ~100 ms)
    def _conn(self) -> psycopg.Connection[Any]:
        con = getattr(self._local, "con", None)
        if con is None or con.closed:
            con = self._local.con = psycopg.connect(self.url, autocommit=True)
            with self._lock:
                self._all.append(con)
        return con

    def close(self) -> None:
        with self._lock:
            conns, self._all = self._all, []
        for c in conns:
            if not c.closed:
                c.close()

    @contextmanager
    def _read(self) -> Iterator[_Reader]:
        yield _Reader(self)

    @contextmanager
    def _atomic(self, portfolio: str) -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(self.url) as con:           # commits on success, rolls back on error
            con.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (portfolio,))
            yield con

    def _events(self, tx: Any, portfolio: str) -> list[Event]:
        rows = tx.execute(f"SELECT {COLS} FROM events WHERE portfolio=%s ORDER BY version", (portfolio,)).fetchall()
        return [Event(*r) for r in rows]

    def _find(self, tx: Any, event_id: str) -> Event | None:
        r = tx.execute(f"SELECT {COLS} FROM events WHERE event_id=%s", (event_id,)).fetchone()
        return Event(*r) if r else None

    def _insert(self, tx: Any, e: Event) -> None:
        tx.execute("INSERT INTO events VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                   (e.event_id, e.portfolio, e.version, e.type, e.symbol, e.qty, e.price, e.cash_delta, e.ts))
