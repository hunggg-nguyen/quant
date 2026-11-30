
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lab import telemetry
from lab.config import Config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.store import PositionStore
from lab.stream.bus import InMemoryBus
from lab.stream.contracts import Tick
from lab.stream.kafka_bus import decode, encode
from lab.stream.normalize import Normalizer
from tests.test_gateway2 import rets, wait


@pytest.fixture()
def exporter():
    exp = InMemorySpanExporter()
    telemetry.setup("test", exporter=exp, sample=1.0)
    yield exp
    telemetry.shutdown()


def test_disabled_is_a_noop_and_unsampled_ticks_untouched():
    telemetry.shutdown()
    t = Tick("A", 1.0, 1.0, 1.0, 1.0, "s")
    assert telemetry.stamp(t) is t and telemetry.start("x") is None
    exp = InMemorySpanExporter()
    telemetry.setup("test", exporter=exp, sample=0.0)
    assert telemetry.stamp(t) is t and len(exp.get_finished_spans()) == 0
    telemetry.shutdown()


def test_traceparent_survives_kafka_codec_and_normalizer_records_outcome(exporter):
    t = telemetry.stamp(Tick("A", 100.0, 1.0, 1.0, 1.0, "s", 1, "1"))
    assert t.traceparent and decode(encode(t)) == t                      # crosses process boundaries intact
    n = Normalizer(InMemoryBus())
    assert n.process(t) and not n.process(t)                             # second is a duplicate
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"ingest.receive", "normalize"} <= set(spans)
    norm = [s for s in exporter.get_finished_spans() if s.name == "normalize"]
    assert [s.attributes["outcome"] for s in norm] == ["ok", "dup"]
    assert all(s.context.trace_id == spans["ingest.receive"].context.trace_id for s in norm)
    assert all(s.parent.span_id == spans["ingest.receive"].context.span_id for s in norm)


def test_one_trace_follows_a_tick_through_ingest_normalizer_worker_and_gateway(exporter):
    cfg = Config()
    cfg.live.interval, cfg.live.heartbeat_s, cfg.slow.enabled, cfg.live.model_refresh_s = 0.05, 0.3, False, 0
    store = PositionStore()
    store.seed("p", {"A": 60.0}, 4000.0)
    deps = GatewayDeps("p", store, rets(), pd.Series({"A": 100.0, "B": 100.0}), cfg, "sim", {"A", "B"})
    with TestClient(create_app(deps)) as c:
        wait(lambda: {s.name for s in exporter.get_finished_spans()} >= {"ingest.receive", "normalize",
                                                                          "risk.compute", "gateway.publish"}, 15)
        snap = c.get("/api/snapshot").json()
    spans = exporter.get_finished_spans()
    by_trace: dict[int, set[str]] = {}
    for s in spans:
        by_trace.setdefault(s.context.trace_id, set()).add(s.name)
    full = [tid for tid, names in by_trace.items() if {"ingest.receive", "normalize", "risk.compute",
                                                       "gateway.publish"} <= names]
    assert full, f"no single trace spans all four hops: {by_trace}"
    comp = next(s for s in spans if s.name == "risk.compute")
    pub = next(s for s in spans if s.name == "gateway.publish")
    assert comp.attributes["compute_ms"] >= 0 and "tick_to_snapshot_ms" in comp.attributes
    assert pub.parent.span_id == comp.context.span_id                    # gateway continues the compute span
    assert "traceparent" in snap                                         # clients can look the trace up
