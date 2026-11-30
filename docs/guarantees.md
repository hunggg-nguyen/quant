# RiskLab — operational guarantees

What the system promises under normal operation and under failure.
Numbers reflect the simulated-feed mode on a single machine; real Coinbase latency adds network RTT.

---

## Delivery semantics

| Leg | Guarantee | Mechanism |
|---|---|---|
| Tick producer → Kafka | **At-least-once** | Idempotent producer (`enable.idempotence=true`, `acks=all`) |
| Kafka → normalizer | **At-least-once** | Consumer group, committed after processing |
| Normalizer dedup | Exactly-once per `(source, instrument, trade_id)` | LRU dedup cache (50k entries, C++ LRU list) |
| Sequence check | Out-of-order drops silently | Per-`(source, instrument)` monotone seq gate |
| Position event log | **Exactly-once** | Postgres idempotent upsert on `event_id`; engine replays on restart |

The pipeline is **not** end-to-end exactly-once. Duplicate ticks may appear in the normalised stream if the consumer crashes between processing and committing. The normalizer's dedup cache absorbs re-deliveries within its 50k-entry window.

---

## Partition affinity

Kafka topics are keyed by `instrument` (tick topics) or `portfolio` (risk topics). This means:
- All ticks for `BTC-USD` land on the **same partition** → no reordering across consumers.
- All risk snapshots for `portfolio-A` land on the **same partition** → WebSocket clients on the same gateway see monotonically increasing sequence numbers.
- Multiple engine replicas each own a disjoint partition subset via Kafka consumer groups → horizontal scaling without coordination.

Topic partition counts: `ticks.raw=6`, `ticks.norm=6`, `risk.fast=3`, `risk.slow=3`.

---

## Leader election and failover

The ingest service uses a **Redis-backed leader lease** (key: `lease:ingest-<source>:holder`, TTL 10 s) with a **fencing epoch** token (key: `lease:ingest-<source>:epoch`).

Guarantees:
- At most one ingest process publishes to Kafka at any time, within one lease TTL.
- A new leader always publishes with an epoch **strictly greater** than its predecessor's. The normalizer drops ticks with `epoch < max_epoch_seen[source]`.
- **Failover time**: standby acquires the lease within one TTL (≤10 s) + one reconnect cycle (≤2 s). In practice `make ha-demo` shows takeover in **< 2 s** after `kill -9`.

```
t=0   leader acquires lease (epoch=1), publishes ticks
t=5   leader SIGKILL'd; lease expires in ≤10s
t≤12  standby acquires lease (epoch=2), resumes tick feed
      normalizer fences any zombie ticks from epoch=1
t≤13  engine receives fresh ticks, next snapshot emitted
```

No ticks are published during the gap. The risk worker's most-recent price state is preserved; it emits a snapshot marked `stale` for instruments that exceeded `stale_after` (default 10 s).

---

## Risk worker state under failure

| Scenario | Behaviour |
|---|---|
| Engine process restart | Replays position event log from Postgres; risk state rebuilt from last N returns windows within seconds |
| Tick feed gap < `stale_after` | Worker continues with last known prices; snapshot `stale={}` |
| Tick feed gap ≥ `stale_after` | Snapshot flagged `stale={instrument: age_s}`, `unreliable=True` |
| Kafka broker restart | Consumer reconnects automatically; no message loss if broker had replicated the offsets |
| Gateway restart | WebSocket clients reconnect; they receive the latest snapshot immediately on reconnect |

---

## Performance bounds (single machine, simulated feed)

| Metric | Target | Measured |
|---|---|---|
| Tick-to-snapshot latency p50 | < 5 ms | ~1–2 ms |
| Tick-to-snapshot latency p99 | < 50 ms | ~5–15 ms |
| Normalizer throughput (native) | > 400k ticks/s | ~530k ticks/s |
| Bar aggregator throughput (native) | > 400k ticks/s | ~680k ticks/s |
| `implied_vol` × 1,000 contracts | < 10 ms | ~2.7 ms |
| Fast compute cycle (50 assets) | < 5 ms | ~1.7 ms |
| HA failover time | < 15 s | < 2 s |

Native C++ kernels (`LAB_NATIVE=1`, default) are required for the throughput targets. Set `LAB_NATIVE=0` to run on numpy/scipy only — functionally identical, ~4× lower throughput.

---

## What is NOT guaranteed

- **No financial accuracy**: implied vols use realized vol as a proxy; no smile, no term structure. Options VaR is indicative only.
- **No persistence of tick history**: ticks older than `KAFKA_LOG_RETENTION_HOURS=24` are gone.
- **No cross-portfolio atomicity**: positions across portfolios are independent; there is no global risk view that is consistent at a point in time.
- **No guaranteed Kafka ordering under partition rebalance**: a consumer group rebalance (e.g. engine scale-out) may briefly reprocess old offsets. The dedup cache absorbs this for ticks; risk snapshots have a monotone `seq` per portfolio but may have a brief gap at rebalance.
