"""Tick normalizer: validate, dedupe, order-check, price-band quarantine."""
from __future__ import annotations

import asyncio
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from lab import telemetry
from lab.native import HAVE_NATIVE, _core
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick

# NormResult codes returned by _core.Normalizer.process()
_NORM_OK    = 0
_NORM_BAD   = 1
_NORM_DUP   = 2
_NORM_BAND  = 3


@dataclass
class Normalizer:
    bus: InMemoryBus
    band: float = 0.25                      # max |move| vs last accepted price per tick
    dedupe_size: int = 50_000
    last_px: dict[str, float] = field(default_factory=dict)
    last_seq: dict[tuple[str, str], int] = field(default_factory=dict)
    seen: OrderedDict[tuple[str, str, str], None] = field(default_factory=OrderedDict)
    stats: dict[str, int] = field(default_factory=lambda: {
        "ok": 0, "dup": 0, "bad": 0, "band": 0, "stale_seq": 0, "fenced": 0})
    max_epoch: dict[str, int] = field(default_factory=dict)

    _native: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if HAVE_NATIVE and _core is not None:
            self._native = _core.Normalizer(self.band, self.dedupe_size)

    def process(self, t: Tick) -> bool:
        if t.traceparent:                                 # sampled tick: record this hop
            span = telemetry.start("normalize", t.traceparent, instrument=t.instrument)
            before = dict(self.stats)
            ok = self._process(t)
            if span is not None:
                span.set_attribute("outcome", next((k for k in self.stats if self.stats[k] != before[k]), "?"))
                span.end()
            return ok
        return self._process(t)

    def _process(self, t: Tick) -> bool:
        if self._native is not None:
            return self._process_native(t)
        return self._process_py(t)

    def _process_native(self, t: Tick) -> bool:
        n = self._native
        assert n is not None
        result = n.process(
            t.instrument, t.price, t.size, t.exchange_ts,
            t.source, t.seq, t.trade_id or "", t.epoch,
        )
        if result == _NORM_OK:
            self.stats["ok"] += 1
            self.bus.publish("ticks.norm", t)
            return True
        if result == _NORM_BAD:
            self.stats["bad"] += 1
            self.bus.publish("dlq.ticks", (t, "bad_value"))
            return False
        if result == _NORM_DUP:
            self.stats["dup"] += 1
            return False
        if result == _NORM_BAND:
            self.stats["band"] += 1
            self.bus.publish("dlq.ticks", (t, "price_band"))
            return False
        # stale_seq (4) or fenced (5)
        key = "stale_seq" if result == 4 else "fenced"
        self.stats[key] += 1
        return False

    def _process_py(self, t: Tick) -> bool:
        if t.epoch:                                       # leader fencing: drop zombie publishers
            if t.epoch < self.max_epoch.get(t.source, 0):
                self.stats["fenced"] += 1
                return False
            self.max_epoch[t.source] = t.epoch
        if not (math.isfinite(t.price) and t.price > 0 and math.isfinite(t.size) and t.size >= 0):
            self.stats["bad"] += 1
            self.bus.publish("dlq.ticks", (t, "bad_value"))
            return False
        if t.trade_id is not None:
            key = (t.source, t.instrument, t.trade_id)
            if key in self.seen:
                self.stats["dup"] += 1
                return False
            self.seen[key] = None
            if len(self.seen) > self.dedupe_size:
                self.seen.popitem(last=False)
        if t.seq:
            sk = (t.source, t.instrument)
            if t.seq <= self.last_seq.get(sk, 0):
                self.stats["stale_seq"] += 1
                return False
            self.last_seq[sk] = t.seq
        prev = self.last_px.get(t.instrument)
        if prev is not None and abs(t.price / prev - 1) > self.band:
            self.stats["band"] += 1
            self.bus.publish("dlq.ticks", (t, "price_band"))
            return False
        self.last_px[t.instrument] = t.price
        self.stats["ok"] += 1
        self.bus.publish("ticks.norm", t)
        return True

    async def run(self, raw: asyncio.Queue[Tick]) -> None:
        while True:
            self.process(await raw.get())
