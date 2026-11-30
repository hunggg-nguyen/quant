"""Coinbase public ticker WebSocket ingest."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import httpx

from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.ingest.base import run_ws
from lab.stream.lease import LeaderGate

URL = "wss://ws-feed.exchange.coinbase.com"


def parse(msg: dict[str, Any], recv_ts: float) -> Tick | None:
    if msg.get("type") != "ticker" or "price" not in msg:
        return None
    try:
        ts = datetime.fromisoformat(msg["time"]).timestamp()
    except (KeyError, ValueError):
        ts = recv_ts
    return Tick(msg["product_id"], float(msg["price"]), float(msg.get("last_size") or 0),
                ts, recv_ts, "coinbase", int(msg.get("sequence", 0)), str(msg.get("trade_id")))


async def recent_trades(products: list[str], limit: int = 50) -> list[Tick]:
    """REST backfill after a reconnect; trade_ids line up with the ticker feed => deduped."""
    out: list[Tick] = []
    async with httpx.AsyncClient(timeout=10) as c:
        for p in products:
            r = await c.get(f"https://api.exchange.coinbase.com/products/{p}/trades",
                            params={"limit": limit})
            r.raise_for_status()
            for tr in reversed(r.json()):
                ts = datetime.fromisoformat(tr["time"]).timestamp()
                out.append(Tick(p, float(tr["price"]), float(tr["size"]), ts, time.time(),
                                "coinbase", 0, str(tr["trade_id"])))
    return out


async def run(bus: InMemoryBus, products: list[str], stall_s: float = 30.0, url: str = URL,
              base_delay: float = 1.0, gate: LeaderGate | None = None, gap_fill: bool = True,
              max_attempts: int | None = None, open_timeout: float = 5.0) -> None:
    await run_ws(bus, "coinbase", url,
                 [{"type": "subscribe", "product_ids": products, "channels": ["ticker"]}],
                 parse, stall_s, base_delay,
                 (lambda: recent_trades(products)) if gap_fill else None, gate, max_attempts, open_timeout)
