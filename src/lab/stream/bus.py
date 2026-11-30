"""Message bus interface + in-memory implementation (lite mode). Kafka/Redpanda impl plugs in here."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any


class InMemoryBus:
    """Broadcast pub/sub with bounded per-subscriber queues (drop-oldest => latest-wins)."""

    def __init__(self, maxsize: int = 10_000) -> None:
        self._subs: dict[str, list[asyncio.Queue[Any]]] = defaultdict(list)
        self.maxsize = maxsize
        self.dropped = 0

    def subscribe(self, topic: str) -> asyncio.Queue[Any]:
        q: asyncio.Queue[Any] = asyncio.Queue(self.maxsize)
        self._subs[topic].append(q)
        return q

    def unsubscribe(self, topic: str, q: asyncio.Queue[Any]) -> None:
        if q in self._subs[topic]:
            self._subs[topic].remove(q)

    def publish(self, topic: str, msg: Any) -> None:
        for q in self._subs[topic]:
            if q.full():
                q.get_nowait()
                self.dropped += 1
            q.put_nowait(msg)
