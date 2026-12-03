#!/bin/bash
# Multi-host HA demo on one machine: Postgres (event log) + Redis (leader lease) + Kafka (bus), TWO ingest
# processes competing for the Coinbase feed, one engine, one gateway. Kills the leader with SIGKILL and
# checks that the standby takes over with a higher fencing epoch and risk snapshots keep flowing.
# Needs Docker and network access to Coinbase's public WebSocket.
cd "$(dirname "$0")/.."
set -u
LAB="${LAB:-.venv/bin/lab}"
LOG=$(mktemp -d)
P=configs/portfolios/crypto.yaml
make kafka-up >/dev/null 2>&1 || { echo "kafka-up failed" >&2; exit 1; }
scripts/multihost_up.sh >/dev/null 2>&1 || { echo "multihost-up failed" >&2; exit 1; }
export LAB_POSITIONS_DB="postgresql://lab:$(cat deploy/.pg_password)@127.0.0.1:15432/lab"
export LAB_LEASE="redis://127.0.0.1:16379/0"
NAME="ha$(date +%s)"                                    # fresh portfolio so reruns start clean
sed "s/^name: .*/name: $NAME/" $P > "$LOG/pf.yaml"
docker exec risklab-redis redis-cli DEL lease:ingest-coinbase:holder lease:ingest-coinbase:epoch >/dev/null

"$LAB" svc ingest "$LOG/pf.yaml" --source coinbase > "$LOG/ingestA.log" 2>&1 & A=$!
"$LAB" svc ingest "$LOG/pf.yaml" --source coinbase > "$LOG/ingestB.log" 2>&1 & B=$!
"$LAB" svc engine "$LOG/pf.yaml" --source coinbase > "$LOG/engine.log" 2>&1 & E=$!
"$LAB" svc gateway "$LOG/pf.yaml" --source coinbase --port 8773 > "$LOG/gateway.log" 2>&1 & G=$!
trap 'kill $A $B $E $G 2>/dev/null; wait 2>/dev/null' EXIT
snapq() { curl -s -m 3 localhost:8773/api/snapshot | python3 -c "import sys,json,time
try:
  s=json.load(sys.stdin);print('$1: seq',s['seq'],'age_s',round(time.time()-s['computed_at'],1),'stale',list(s['stale']))
except Exception: print('$1: no snapshot')"; }
for i in $(seq 1 60); do o=$(snapq up); echo "$o" | grep -q "seq" && break; sleep 2; done; echo "$o"
sleep 8
echo "--- lease state in Redis:"
docker exec risklab-redis redis-cli GET lease:ingest-coinbase:holder
echo "epoch: $(docker exec risklab-redis redis-cli GET lease:ingest-coinbase:epoch)"
LEADER_LOG=""
for f in ingestA ingestB; do grep -q "lease.acquired" "$LOG/$f.log" && LEADER_LOG=$f; done
[ "$LEADER_LOG" = "ingestA" ] && LEADER=$A && STANDBY=$B || { LEADER=$B; STANDBY=$A; }
echo "leader: $LEADER_LOG (pid $LEADER)   standby pid $STANDBY"
echo "--- trade through the gateway (event goes to Postgres, engine applies it)"
curl -s -X POST localhost:8773/api/trade -H 'content-type: application/json' -d '{"symbol":"ETH-USD","qty":1,"event_id":"ha-1"}'; echo
snapq before-kill
echo "--- kill -9 the LEADER ingest"
kill -9 $LEADER
for i in $(seq 1 30); do
  E2=$(docker exec risklab-redis redis-cli GET lease:ingest-coinbase:epoch)
  [ "$E2" -ge 2 ] 2>/dev/null && break; sleep 1
done
echo "epoch after failover: $E2 (was 1) after ~${i}s; new holder: $(docker exec risklab-redis redis-cli GET lease:ingest-coinbase:holder)"
sleep 6
snapq after-failover
curl -s localhost:8773/api/snapshot | python3 -c "import sys,json;s=json.load(sys.stdin);print('positions',{k:v['qty'] for k,v in s['positions'].items()}, '| stale:', s['stale'] or 'none', '| unreliable:', s['unreliable'])"
echo "--- the standby's log:"; grep -h "lease" "$LOG/ingestA.log" "$LOG/ingestB.log" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-120
