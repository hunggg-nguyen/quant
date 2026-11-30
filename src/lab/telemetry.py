"""OpenTelemetry tracing across services. Zero overhead when disabled; when enabled, a small fraction of
ticks are sampled at ingest and their W3C `traceparent` rides on the message through the bus, so one
trace follows a tick: ingest -> normalizer -> risk compute -> gateway (even across Kafka/processes)."""
from __future__ import annotations

import random
import time
from dataclasses import replace
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.propagate import extract as _extract
from opentelemetry.propagate import inject as _inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span

_enabled = False
_sample = 0.01
_tracer: trace.Tracer | None = None


def setup(service: str, endpoint: str | None = None, sample: float = 0.01,
          exporter: SpanExporter | None = None) -> bool:
    """Enable tracing. `endpoint` = OTLP/gRPC collector (e.g. http://127.0.0.1:4317); `exporter` lets
    tests inject an in-memory exporter. Returns whether tracing is now on."""
    global _enabled, _sample, _tracer
    if exporter is None and not endpoint:
        _enabled = False
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=True)))
    _tracer = provider.get_tracer("lab")                 # private provider: never touches global state
    _sample, _enabled = sample, True
    return True


def enabled() -> bool:
    return _enabled


def shutdown() -> None:
    global _enabled
    _enabled = False


def inject(span: Span) -> str:
    carrier: dict[str, str] = {}
    _inject(carrier, context=trace.set_span_in_context(span))
    return carrier.get("traceparent", "")


def extract(traceparent: str | None) -> Context | None:
    return _extract({"traceparent": traceparent}) if traceparent else None


def start(name: str, parent: str | None = None, **attrs: Any) -> Span | None:
    """Start a span (child of `parent` traceparent if given). None when disabled."""
    if not _enabled or _tracer is None:
        return None
    span = _tracer.start_span(name, context=extract(parent))
    for k, v in attrs.items():
        span.set_attribute(k, v)
    return span


def stamp(t: Any) -> Any:
    """Ingest-side sampling: with probability `sample`, open a root span and attach its context to the
    tick. Cheap no-op when tracing is off or the tick isn't sampled."""
    if not _enabled or random.random() >= _sample:
        return t
    span = start("ingest.receive", source=t.source, instrument=t.instrument,
                 recv_lag_ms=max(0.0, (t.recv_ts - t.exchange_ts) * 1000))
    if span is None:
        return t
    tp = inject(span)
    span.end()
    return replace(t, traceparent=tp)


def now_ns() -> int:
    return time.time_ns()
