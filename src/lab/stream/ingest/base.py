"""Shared resilient WebSocket ingest loop: backoff+jitter, stall watchdog, gap-fill, leader gate."""
from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import structlog
import websockets

from lab import telemetry
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.lease import LeaderGate

log = structlog.get_logger()
Parser = Callable[[Any, float], Tick | list[Tick] | None]   # one message may carry several trades
Handshake = Callable[[Any], Awaitable[None]]


class FeedAuthError(Exception):
    """Credentials rejected by the venue: retrying would just hammer it, so the ingest stops."""
GapFill = Callable[[], Awaitable[list[Tick]]]


async def run_ws(bus: InMemoryBus, name: str, url: str, subscribe: list[dict[str, Any]],
                 parse: Parser, stall_s: float = 30.0, base_delay: float = 1.0,
                 gap_fill: GapFill | None = None, gate: LeaderGate | None = None,
                 max_attempts: int | None = None, open_timeout: float = 5.0,
                 handshake: Handshake | None = None) -> None:
    attempt = 0
    while max_attempts is None or attempt < max_attempts:
        if gate is not None and gate.epoch is None:             # passive standby: don't connect
            await asyncio.sleep(0.2)
            continue
        epoch = gate.epoch if gate is not None else 0
        try:
            async with websockets.connect(url, ping_interval=20, open_timeout=open_timeout) as ws:
                if handshake is not None:                       # venue-specific auth + subscribe
                    await handshake(ws)
                for m in subscribe:
                    await ws.send(json.dumps(m))
                bus.publish("feed.status", (name, "connected", time.time()))
                log.info("ingest.connected", source=name)
                if gap_fill is not None:
                    try:
                        for t in await gap_fill():               # overlap is deduped downstream
                            bus.publish("ticks.raw", replace(t, epoch=epoch or 0))
                    except Exception as e:  # noqa: BLE001 - gap-fill is best effort
                        log.warning("ingest.gapfill_failed", source=name, error=repr(e))
                attempt = 0
                while True:
                    raw = await asyncio.wait_for(ws.recv(), stall_s)  # silent stall => reconnect
                    if gate is not None and gate.epoch is None:
                        raise RuntimeError("lost leadership")
                    parsed = parse(json.loads(raw), time.time())
                    for tk in ([] if not parsed else parsed if isinstance(parsed, list) else [parsed]):
                        bus.publish("ticks.raw", telemetry.stamp(replace(tk, epoch=(gate.epoch or 0) if gate else 0)))
        except asyncio.CancelledError:
            raise
        except FeedAuthError as e:
            log.error("ingest.auth_failed", source=name, error=str(e))
            bus.publish("feed.status", (name, "auth_failed", time.time()))
            return
        except Exception as e:  # noqa: BLE001
            attempt += 1
            delay = base_delay * min(30.0, 2 ** min(attempt, 5)) * (0.5 + random.random() / 2)
            log.warning("ingest.reconnect", source=name, error=repr(e), in_s=round(delay, 2))
            bus.publish("feed.status", (name, "reconnecting", time.time()))
            await asyncio.sleep(delay)
