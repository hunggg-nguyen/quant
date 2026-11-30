"""Kafka bus: same publish/subscribe interface as InMemoryBus, backed by a Kafka-API broker.

Each subscribe() is an independent broadcast consumer (unique group). Producer is idempotent
(acks=all). Payloads are JSON with a type tag; dataclass contracts are versioned via schema_v."""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from dataclasses import asdict, fields, is_dataclass
from typing import Any

from confluent_kafka import Consumer, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic  # type: ignore[attr-defined]

from lab.stream.contracts import Alert, Bar, RiskSnapshot, SlowSnapshot, Tick

TYPES = {c.__name__: c for c in (Tick, Bar, RiskSnapshot, SlowSnapshot, Alert)}
TOPICS = {"ticks.raw": 6, "ticks.norm": 6, "risk.fast": 3, "risk.slow": 3, "risk.alerts": 3,
          "bars.1s": 3, "bars.1m": 3, "dlq.ticks": 1, "feed.status": 1}


def encode(msg: Any) -> bytes:
    if is_dataclass(msg) and not isinstance(msg, type):
        return json.dumps({"_t": type(msg).__name__, "v": asdict(msg)}, allow_nan=False).encode()
    return json.dumps({"_t": "raw", "v": msg}, default=lambda o: asdict(o) if is_dataclass(o) and not isinstance(o, type) else str(o)).encode()


def decode(b: bytes) -> Any:
    d = json.loads(b)
    if d["_t"] in TYPES:
        cls = TYPES[d["_t"]]
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d["v"].items() if k in names})     # tolerate added fields
    return tuple(d["v"]) if isinstance(d["v"], list) else d["v"]


def _key(msg: Any) -> bytes | None:
    k = getattr(msg, "instrument", None) or getattr(msg, "portfolio", None)
    return k.encode() if k else None


class KafkaBus:
    def __init__(self, bootstrap: str = "127.0.0.1:19092", group_prefix: str = "risklab") -> None:
        self.bootstrap, self.prefix = bootstrap, group_prefix
        self.producer = Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True,
                                  "acks": "all", "linger.ms": 5, "compression.type": "zstd"})
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._stops: dict[int, threading.Event] = {}
        self.dropped = 0

    def ensure_topics(self, topics: dict[str, int] | None = None) -> None:
        adm = AdminClient({"bootstrap.servers": self.bootstrap})
        for f in adm.create_topics([NewTopic(n, p, 1) for n, p in (topics or TOPICS).items()]).values():
            try:
                f.result(10)
            except KafkaException as e:
                if "TOPIC_ALREADY_EXISTS" not in str(e):
                    raise

    def publish(self, topic: str, msg: Any) -> None:
        self.producer.produce(topic, encode(msg), key=_key(msg))
        self.producer.poll(0)

    def flush(self, timeout: float = 10.0) -> None:
        self.producer.flush(timeout)

    def subscribe(self, topic: str, maxsize: int = 10_000, from_start: bool = False) -> asyncio.Queue[Any]:
        loop = asyncio.get_event_loop()
        q: asyncio.Queue[Any] = asyncio.Queue(maxsize)

        def push(m: Any) -> None:
            if q.full():
                q.get_nowait()
                self.dropped += 1
            q.put_nowait(m)

        stop = threading.Event()
        self._stops[id(q)] = stop

        def worker() -> None:
            c = Consumer({"bootstrap.servers": self.bootstrap, "group.id": f"{self.prefix}-{uuid.uuid4()}",
                          "auto.offset.reset": "earliest" if from_start else "latest",
                          "enable.auto.commit": False})
            c.subscribe([topic])
            try:
                while not (self._stop.is_set() or stop.is_set()):
                    m = c.poll(0.2)
                    val = m.value() if m is not None and not m.error() else None
                    if val is None:
                        continue
                    loop.call_soon_threadsafe(push, decode(val))
            finally:
                c.close()

        th = threading.Thread(target=worker, daemon=True, name=f"kafka-{topic}")
        th.start()
        self._threads.append(th)
        return q

    def unsubscribe(self, topic: str, q: asyncio.Queue[Any]) -> None:
        ev = self._stops.pop(id(q), None)
        if ev:
            ev.set()

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(2)
        self.producer.flush(5)
