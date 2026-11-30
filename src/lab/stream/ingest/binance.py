"""Binance.US public trade stream (binance.com blocks some regions; .US works from the US)."""
from __future__ import annotations

import time
from typing import Any

import httpx

from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.ingest.base import run_ws
from lab.stream.lease import LeaderGate

BASE = "wss://stream.binance.us:9443/stream"


def to_stream(sym: str) -> str:
    return sym.replace("-", "").lower()                     # BTC-USD -> btcusd


def from_stream(s: str, known: dict[str, str]) -> str:
    return known.get(s.upper(), s.upper())


def make_parser(products: list[str]) -> Any:
    known = {p.replace("-", ""): p for p in products}

    def parse(msg: dict[str, Any], recv_ts: float) -> Tick | None:
        d = msg.get("data", msg)
        if d.get("e") != "trade":
            return None
        return Tick(from_stream(d["s"], known), float(d["p"]), float(d["q"]), d["T"] / 1000.0,
                    recv_ts, "binance", 0, str(d["t"]))
    return parse


async def recent_trades(products: list[str], limit: int = 50) -> list[Tick]:
    out: list[Tick] = []
    async with httpx.AsyncClient(timeout=10) as c:
        for p in products:
            r = await c.get("https://api.binance.us/api/v3/trades",
                            params={"symbol": p.replace("-", ""), "limit": limit})
            r.raise_for_status()
            for tr in r.json():
                out.append(Tick(p, float(tr["price"]), float(tr["qty"]), tr["time"] / 1000.0,
                                time.time(), "binance", 0, str(tr["id"])))
    return out


async def run(bus: InMemoryBus, products: list[str], stall_s: float = 30.0, base: str = BASE,
              base_delay: float = 1.0, gate: LeaderGate | None = None, gap_fill: bool = True,
              max_attempts: int | None = None) -> None:
    streams = "/".join(f"{to_stream(p)}@trade" for p in products)
    await run_ws(bus, "binance", f"{base}?streams={streams}", [], make_parser(products), stall_s,
                 base_delay, (lambda: recent_trades(products)) if gap_fill else None, gate,
                 max_attempts)
