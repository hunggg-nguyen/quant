"""Open the right position-store backend from one string: a SQLite path or a postgresql:// URL."""
from __future__ import annotations

from lab.positions.store import BaseStore, PositionStore


def open_store(target: str) -> BaseStore:
    if target.startswith(("postgres://", "postgresql://")):
        from lab.positions.pg import PgPositionStore
        return PgPositionStore(target)
    return PositionStore(target)
