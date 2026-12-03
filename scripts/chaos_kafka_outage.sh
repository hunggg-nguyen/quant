#!/bin/bash
# Chaos test: stop the Kafka broker mid-run, then restart it, and watch the system degrade and recover.
# Needs Docker. Uses a throw-away positions DB and port 8768 (localhost only).
cd "$(dirname "$0")/.."
set -u
LAB="${LAB:-.venv/bin/lab}"
LOG=$(mktemp)
DB="$(mktemp -u).sqlite"
make kafka-up >/dev/null 2>&1 || { echo "kafka-up failed" >&2; exit 1; }
"$LAB" serve configs/portfolios/crypto.yaml --source sim --bus kafka --no-scenarios --port 8768 --positions-db "$DB" > "$LOG" 2>&1 & SERVE=$!
trap 'kill $SERVE 2>/dev/null; wait 2>/dev/null' EXIT
snapq() { curl -s -m 3 localhost:8768/api/snapshot | python3 -c "import sys,json,time
try:
  s=json.load(sys.stdin);print('$1: seq',s['seq'],'age_s',round(time.time()-s['computed_at'],1))
except Exception: print('$1: no snapshot')"; }
for i in $(seq 1 60); do o=$(snapq up); echo "$o" | grep -q "seq" && break; sleep 2; done; echo "$o"
sleep 5; snapq healthy
echo "--- docker stop kafka (broker outage)"; docker stop risklab-kafka >/dev/null
for i in 1 2 3 4; do sleep 5; snapq "outage+$((i*5))s"; done
curl -s -m 3 localhost:8768/healthz | python3 -c "import sys,json;d=json.load(sys.stdin);print('healthz during outage:',d['state'],'age',d['snapshot_age_s'],'restarts',d['restarts'])"
echo "--- docker start kafka"; docker start risklab-kafka >/dev/null
for i in $(seq 1 40); do o=$(snapq recovering); echo "$o" | grep -q "age_s [01]\." && { echo "$o"; echo "recovered after ~$((i*3))s"; break; }; sleep 3; done
curl -s -m 3 localhost:8768/healthz | python3 -c "import sys,json;d=json.load(sys.stdin);print('healthz after:',d['state'],'restarts',d['restarts'])"
echo "--- trade after recovery"
curl -s -X POST localhost:8768/api/trade -H 'content-type: application/json' -d '{"symbol":"ETH-USD","qty":1,"event_id":"after-outage"}'; echo
sleep 4; curl -s localhost:8768/api/snapshot | python3 -c "import sys,json;s=json.load(sys.stdin);print('positions',{k:v['qty'] for k,v in s['positions'].items()})"
echo "--- error lines in log: $(grep -ciE 'traceback' "$LOG")"
