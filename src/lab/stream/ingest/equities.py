"""Live US equity/ETF trade feeds: Alpaca (IEX, free tier) and Finnhub (free tier).

Credentials come from the environment (never logged):
  ALPACA_KEY_ID + ALPACA_SECRET_KEY   (alpaca.markets, free paper account; IEX feed only, ~2-3% of volume)
  FINNHUB_API_KEY                     (finnhub.io free key; <= 50 symbols, rate limited)
With no credentials the feed reports `no_credentials` on feed.status and stays idle (nothing crashes).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any

from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.ingest.base import FeedAuthError, run_ws
from lab.stream.lease import LeaderGate

ALPACA_URL = "wss://stream.data.alpaca.markets/v2/iex"
FINNHUB_URL = "wss://ws.finnhub.io"


# ----------------------------------------------------------------------------- Alpaca
def alpaca_parse(msg: Any, recv_ts: float) -> list[Tick] | None:
    """Alpaca sends JSON *arrays* of messages; trades have T == "t"."""
    out: list[Tick] = []
    for m in msg if isinstance(msg, list) else [msg]:
        if not isinstance(m, dict) or m.get("T") != "t":
            continue
        try:
            ts = datetime.fromisoformat(m["t"]).timestamp()
            out.append(Tick(m["S"], float(m["p"]), float(m.get("s", 0)), ts, recv_ts, "alpaca", 0, str(m.get("i"))))
        except (KeyError, ValueError, TypeError):
            continue                                   # malformed trade: skip it, keep the stream
    return out or None


def alpaca_handshake(symbols: list[str], key: str, secret: str) -> Any:
    async def hs(ws: Any) -> None:
        welcome = json.loads(await ws.recv())
        if not any(isinstance(m, dict) and m.get("msg") == "connected" for m in welcome):
            raise RuntimeError(f"unexpected alpaca welcome: {str(welcome)[:80]}")
        await ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))
        reply = json.loads(await ws.recv())
        if not any(isinstance(m, dict) and m.get("msg") == "authenticated" for m in reply):
            raise FeedAuthError(f"alpaca rejected credentials: {str(reply)[:80]}")
        await ws.send(json.dumps({"action": "subscribe", "trades": symbols}))
    return hs


async def run_alpaca(bus: InMemoryBus, symbols: list[str], url: str = ALPACA_URL, stall_s: float = 60.0,
                     base_delay: float = 1.0, gate: LeaderGate | None = None, max_attempts: int | None = None,
                     open_timeout: float = 5.0, key: str | None = None, secret: str | None = None) -> None:
    key = key or os.environ.get("ALPACA_KEY_ID")
    secret = secret or os.environ.get("ALPACA_SECRET_KEY")
    if not (key and secret):
        bus.publish("feed.status", ("alpaca", "no_credentials", time.time()))
        return
    await run_ws(bus, "alpaca", url, [], alpaca_parse, stall_s, base_delay, None, gate, max_attempts,
                 open_timeout, handshake=alpaca_handshake(symbols, key, secret))


# ----------------------------------------------------------------------------- Finnhub
def finnhub_parse(msg: Any, recv_ts: float) -> list[Tick] | None:
    """{"type":"trade","data":[{"p":price,"s":symbol,"t":ms,"v":volume}]}. No trade ids, so one is
    synthesized from (symbol, time, price, volume) to keep reconnect overlaps deduplicated."""
    if not isinstance(msg, dict) or msg.get("type") != "trade":
        return None                                    # ping / error / news frames
    out: list[Tick] = []
    for d in msg.get("data", []):
        try:
            ms = int(d["t"])
            out.append(Tick(d["s"], float(d["p"]), float(d.get("v", 0)), ms / 1000.0, recv_ts, "finnhub", 0,
                            f"{d['s']}-{ms}-{d['p']}-{d.get('v', 0)}"))
        except (KeyError, ValueError, TypeError):
            continue
    return out or None


def finnhub_handshake(symbols: list[str]) -> Any:
    async def hs(ws: Any) -> None:
        for s in symbols[:50]:                         # free-tier cap
            await ws.send(json.dumps({"type": "subscribe", "symbol": s}))
    return hs


async def run_finnhub(bus: InMemoryBus, symbols: list[str], url: str = FINNHUB_URL, stall_s: float = 60.0,
                      base_delay: float = 1.0, gate: LeaderGate | None = None, max_attempts: int | None = None,
                      open_timeout: float = 5.0, token: str | None = None) -> None:
    token = token or os.environ.get("FINNHUB_API_KEY")
    if not token:
        bus.publish("feed.status", ("finnhub", "no_credentials", time.time()))
        return
    await run_ws(bus, "finnhub", f"{url}?token={token}", [], finnhub_parse, stall_s, base_delay, None, gate,
                 max_attempts, open_timeout, handshake=finnhub_handshake(symbols))
