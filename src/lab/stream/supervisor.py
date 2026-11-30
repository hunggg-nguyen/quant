"""Task supervisor: restart crashed tasks with backoff, rebuilding state from the source of truth."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import structlog

from lab.stream.bus import InMemoryBus

log = structlog.get_logger()


async def supervise(name: str, factory: Callable[[], Awaitable[None]], bus: InMemoryBus,
                    counters: dict[str, int], base_delay: float = 0.5, max_delay: float = 10.0) -> None:
    delay = base_delay
    while True:
        try:
            await factory()
            return
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            counters[name] = counters.get(name, 0) + 1
            log.error("task.crashed", task=name, error=repr(e), restart_in=delay)
            bus.publish("feed.status", (name, "restarting", 0.0))
            await asyncio.sleep(delay)
            delay = min(max_delay, delay * 2)
