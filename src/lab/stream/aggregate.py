"""Event-time bar aggregation with watermarks, late-tick corrections and gap fill."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from lab.native import HAVE_NATIVE, _core
from lab.stream.contracts import Bar, Tick


@dataclass
class _Acc:
    o: float; o_ts: float; o_seq: int
    c: float; c_ts: float; c_seq: int
    h: float; lo: float; vol: float; n: int; revision: int = 0


@dataclass
class BarAggregator:
    freq_s: int = 1
    lateness_s: float = 2.0
    retain_windows: int = 10            # closed windows kept for corrections
    fill_gaps: bool = False
    open: dict[tuple[str, float], _Acc] = field(default_factory=dict)
    closed: dict[tuple[str, float], _Acc] = field(default_factory=dict)
    watermark: float = -math.inf
    dropped_late: int = 0
    last_close: dict[str, float] = field(default_factory=dict)
    last_emitted_ws: dict[str, float] = field(default_factory=dict)

    _native: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if HAVE_NATIVE and _core is not None:
            self._native = _core.BarAggregator(
                self.freq_s, self.lateness_s, self.retain_windows, self.fill_gaps
            )

    def _bar(self, key: tuple[str, float], a: _Acc, synthetic: bool = False) -> Bar:
        return Bar(key[0], self.freq_s, key[1], a.o, a.h, a.lo, a.c, a.vol, a.n, a.revision, synthetic)

    @staticmethod
    def _upd(a: _Acc, t: Tick) -> None:
        if (t.exchange_ts, t.seq) < (a.o_ts, a.o_seq):
            a.o, a.o_ts, a.o_seq = t.price, t.exchange_ts, t.seq
        if (t.exchange_ts, t.seq) >= (a.c_ts, a.c_seq):
            a.c, a.c_ts, a.c_seq = t.price, t.exchange_ts, t.seq
        a.h, a.lo = max(a.h, t.price), min(a.lo, t.price)
        a.vol += t.size
        a.n += 1

    def process(self, t: Tick) -> list[Bar]:
        if self._native is not None:
            return self._process_native(t)
        return self._process_py(t)

    def _process_native(self, t: Tick) -> list[Bar]:
        raw = self._native.process(t.instrument, t.price, t.size, t.exchange_ts, t.seq)
        self.dropped_late = self._native.dropped_late
        return [Bar(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]) for r in raw]

    def _process_py(self, t: Tick) -> list[Bar]:
        out: list[Bar] = []
        ws = math.floor(t.exchange_ts / self.freq_s) * self.freq_s
        key = (t.instrument, float(ws))
        self.watermark = max(self.watermark, t.exchange_ts - self.lateness_s)
        if key in self.closed:                                   # late but within retention: correct
            a = self.closed[key]
            self._upd(a, t)
            a.revision += 1
            out.append(self._bar(key, a))
        elif key in self.open:
            self._upd(self.open[key], t)
        elif ws + self.freq_s <= self.watermark - self.retain_windows * self.freq_s:
            self.dropped_late += 1                               # too late even for corrections
        else:
            self.open[key] = _Acc(t.price, t.exchange_ts, t.seq, t.price, t.exchange_ts, t.seq,
                                  t.price, t.price, t.size, 1)
            if ws + self.freq_s <= self.watermark:               # window already past: late new bar
                pass
        out += self._close_ready()
        return out

    def _close_ready(self) -> list[Bar]:
        out = []
        for key in sorted((k for k in self.open if k[1] + self.freq_s <= self.watermark),
                          key=lambda k: (k[1], k[0])):
            a = self.open.pop(key)
            if self.fill_gaps:
                out += self._gaps(key)
            self.closed[key] = a
            self.last_close[key[0]] = a.c
            self.last_emitted_ws[key[0]] = key[1]
            out.append(self._bar(key, a))
        cutoff = self.watermark - self.retain_windows * self.freq_s
        for k in [k for k in self.closed if k[1] + self.freq_s < cutoff]:
            del self.closed[k]
        return out

    def _gaps(self, key: tuple[str, float]) -> list[Bar]:
        inst, ws = key
        prev = self.last_emitted_ws.get(inst)
        if prev is None:
            return []
        out = []
        w = prev + self.freq_s
        while w < ws:
            c = self.last_close[inst]
            out.append(Bar(inst, self.freq_s, w, c, c, c, c, 0.0, 0, 0, True))
            w += self.freq_s
        return out

    def flush(self) -> list[Bar]:
        if self._native is not None:
            raw = self._native.flush()
            return [Bar(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]) for r in raw]
        self.watermark = math.inf
        return self._close_ready()
