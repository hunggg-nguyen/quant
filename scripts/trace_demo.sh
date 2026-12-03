#!/bin/bash
# Distributed tracing demo: ingest + engine + gateway as separate processes over Kafka, exporting
# OpenTelemetry spans to Jaeger; then checks that ONE trace spans all three services.
cd "$(dirname "$0")/.."
set -u
LAB="${LAB:-.venv/bin/lab}"
LOG=$(mktemp -d)
DB="$(mktemp -u).sqlite"
P=configs/portfolios/crypto.yaml
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317
make kafka-up >/dev/null 2>&1 || { echo "kafka-up failed" >&2; exit 1; }
make trace-up >/dev/null 2>&1 || { echo "trace-up failed" >&2; exit 1; }
for i in $(seq 1 30); do curl -s -m 1 localhost:16686/ >/dev/null && break; sleep 1; done
"$LAB" svc ingest $P --source sim > "$LOG/ingest.log" 2>&1 & INGEST=$!
"$LAB" svc engine $P --source sim --positions-db "$DB" > "$LOG/engine.log" 2>&1 & ENGINE=$!
"$LAB" svc gateway $P --source sim --port 8771 --positions-db "$DB" > "$LOG/gateway.log" 2>&1 & GATEWAY=$!
trap 'kill $INGEST $ENGINE $GATEWAY 2>/dev/null; wait 2>/dev/null' EXIT
for i in $(seq 1 60); do curl -s -m 2 localhost:8771/api/snapshot | grep -q nav && break; sleep 2; done
echo "services up; collecting traces for 25s ..."
sleep 25
python3 - <<'PY'
import json, urllib.request
def get(u):
    return json.load(urllib.request.urlopen(u, timeout=10))
services = get("http://127.0.0.1:16686/api/services")["data"]
print("services in Jaeger:", sorted(s for s in services if s.startswith("risklab")))
best = None
for svc in ("risklab-ingest",):
    for tr in get(f"http://127.0.0.1:16686/api/traces?service={svc}&limit=50&lookback=1h")["data"]:
        procs = {tr["processes"][s["processID"]]["serviceName"] for s in tr["spans"]}
        if best is None or len(procs) > len(best[0]):
            best = (procs, tr)
procs, tr = best
print("best trace spans", len(tr["spans"]), "spans across services:", sorted(procs))
for s in sorted(tr["spans"], key=lambda x: x["startTime"]):
    svc = tr["processes"][s["processID"]]["serviceName"]
    tags = {t["key"]: t["value"] for t in s["tags"] if t["key"] in ("outcome", "compute_ms", "tick_to_snapshot_ms", "instrument")}
    print(f"  {svc:18} {s['operationName']:16} {s['duration']/1000:7.2f} ms  {tags}")
assert {"risklab-ingest", "risklab-engine", "risklab-gateway"} <= procs, "trace did not cross all three processes"
print("OK: one trace crosses ingest -> engine -> gateway (3 OS processes via Kafka)")
PY
