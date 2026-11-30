"""Deterministic replay + Parquet tick sink + real-time Replayer."""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, fields

import pandas as pd

from lab.data.lake import Lake
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import RiskSnapshot, Tick
from lab.stream.normalize import Normalizer
from lab.stream.riskworker import FastRiskWorker


def fingerprint(s: RiskSnapshot) -> str:
    """Hash of every field that is a pure function of inputs (excludes wall-clock compute time)."""
    d = asdict(s)
    for k in ("compute_ms", "interval"):
        d.pop(k, None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def replay(ticks: Iterable[Tick], worker: FastRiskWorker, every_n: int = 10) -> list[RiskSnapshot]:
    """Synchronous, clock-free replay: snapshot time = tick receive time => bit-identical reruns."""
    bus = InMemoryBus()
    norm = Normalizer(bus)
    q = bus.subscribe("ticks.norm")
    snaps, n = [], 0
    for t in ticks:
        if norm.process(t):
            worker.on_tick(q.get_nowait())
            n += 1
            if n % every_n == 0:
                snaps.append(worker.compute(now=t.recv_ts))
    return snaps


def ticks_to_frame(ticks: Iterable[Tick]) -> pd.DataFrame:
    return pd.DataFrame([asdict(t) for t in ticks])


def frame_to_ticks(df: pd.DataFrame) -> list[Tick]:
    names = [f.name for f in fields(Tick)]          # ignore partition columns like `date`
    out = []
    for r in df.to_dict("records"):
        d = {k: r[k] for k in names if k in r}
        tid = d.get("trade_id")
        d["trade_id"] = None if tid is None or (isinstance(tid, float) and pd.isna(tid)) else str(tid)
        for k in ("seq", "epoch", "schema_v"):
            if k in d:
                d[k] = int(d[k])
        if "delayed" in d:
            d["delayed"] = bool(d["delayed"])
        out.append(Tick(**d))
    return out


class ParquetSink:
    """Buffers normalized ticks and flushes atomic Parquet partitions."""

    def __init__(self, lake: Lake, max_rows: int = 5000, kind: str = "ticks") -> None:
        self.lake, self.max_rows, self.kind = lake, max_rows, kind
        self.buf: list[Tick] = []

    def add(self, t: Tick) -> None:
        self.buf.append(t)
        if len(self.buf) >= self.max_rows:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            self.lake.write(self.kind, ticks_to_frame(self.buf))
            self.buf = []

    async def run(self, bus: InMemoryBus, flush_s: float = 5.0) -> None:
        q = bus.subscribe("ticks.norm")
        last = asyncio.get_event_loop().time()
        try:
            while True:
                try:
                    self.add(await asyncio.wait_for(q.get(), flush_s))
                except TimeoutError:
                    pass
                if asyncio.get_event_loop().time() - last > flush_s:
                    self.flush()
                    last = asyncio.get_event_loop().time()
        finally:
            self.flush()


async def replayer(bus: InMemoryBus, ticks: list[Tick], speed: float = 1.0) -> None:
    """Publish recorded ticks to ticks.raw preserving relative timing (speed=inf => no sleeping)."""
    prev: float | None = None
    for t in sorted(ticks, key=lambda x: x.recv_ts):
        if prev is not None and speed != float("inf"):
            await asyncio.sleep(max(0.0, (t.recv_ts - prev) / speed))
        prev = t.recv_ts
        bus.publish("ticks.raw", t)
