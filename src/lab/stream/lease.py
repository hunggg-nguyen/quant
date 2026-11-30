"""Leader lease with fencing tokens (SQLite; single-host). Swap for Redis/etcd when multi-host."""
from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import structlog

log = structlog.get_logger()


class Lease:
    def __init__(self, path: str | Path, name: str, ttl: float = 6.0) -> None:
        self.con = sqlite3.connect(str(path), isolation_level=None, timeout=5)
        self.con.execute("CREATE TABLE IF NOT EXISTS lease(name TEXT PRIMARY KEY, holder TEXT, "
                         "epoch INTEGER, expires REAL)")
        self.name, self.ttl = name, ttl

    def acquire(self, holder: str, now: float | None = None) -> int | None:
        """Returns the fencing epoch if `holder` is (now) leader, else None. Epoch strictly
        increases on every change of leader, so a stale leader's messages can be rejected."""
        now = time.time() if now is None else now
        self.con.execute("BEGIN IMMEDIATE")
        try:
            row = self.con.execute("SELECT holder, epoch, expires FROM lease WHERE name=?",
                                   (self.name,)).fetchone()
            if row is None:
                epoch = 1
            elif row[0] == holder and row[2] > now:
                epoch = row[1]                                    # renewal keeps epoch
            elif row[2] <= now:
                epoch = row[1] + 1                                # takeover
            else:
                self.con.execute("COMMIT")
                return None
            self.con.execute("INSERT OR REPLACE INTO lease VALUES (?,?,?,?)",
                             (self.name, holder, epoch, now + self.ttl))
            self.con.execute("COMMIT")
            return int(epoch)
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def release(self, holder: str) -> None:
        self.con.execute("UPDATE lease SET expires=0 WHERE name=? AND holder=?", (self.name, holder))


class LeaderGate:
    """Background keeper: `epoch` is the current fencing token or None when not leader."""

    def __init__(self, lease: Lease, holder: str) -> None:
        self.lease, self.holder = lease, holder
        self.epoch: int | None = None

    async def keep(self) -> None:
        try:
            while True:
                prev, self.epoch = self.epoch, self.lease.acquire(self.holder)
                if self.epoch != prev:                      # log only leadership changes
                    if self.epoch is None:
                        log.warning("lease.lost", holder=self.holder, previous_epoch=prev)
                    else:
                        log.info("lease.acquired", holder=self.holder, epoch=self.epoch)
                await asyncio.sleep(self.lease.ttl / 3)
        finally:
            self.lease.release(self.holder)
            self.epoch = None
