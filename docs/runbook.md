# Runbook

**Start (single process):** `lab serve configs/portfolios/crypto.yaml` → http://127.0.0.1:8765. Binds to
localhost only. Positions persist in `data/positions.sqlite` (event log: the source of truth).
**Multi-host:** `make multihost-up` starts Redis (leader lease) + Postgres (event log) on localhost and prints two `export` lines
(`LAB_POSITIONS_DB=postgresql://...`, `LAB_LEASE=redis://...`). Set them on every host and run `lab svc ingest|engine|gateway`
(or several `serve`s) anywhere that can reach those, plus Kafka. Writes from any gateway are serialized per portfolio with a Postgres
advisory lock, so hosts never interleave versions; every engine polls the same log, so a trade placed on host A shows up in host B's
snapshots within ~0.2 s. Run 2+ `lab svc ingest` for HA: exactly one holds the Redis lease (the rest stand by), and when the leader
dies the standby takes over after the lease TTL (~6 s) with a higher fencing epoch, so late messages from the old leader are dropped.
A Redis outage means *nobody* leads (an ingest that can't prove leadership doesn't publish). `make ha-demo` reproduces a kill -9 failover.
Put the services' network behind TLS/VPN for real multi-machine use: the dev containers bind to localhost only.
**Several portfolios:** `lab serve configs/portfolios/sample.yaml configs/portfolios/options.yaml` (names must be unique;
`ALL` is reserved). Each gets its own risk worker, slow path, alerts and event log; `ALL` is a read-only aggregate of positions
and cash across them (so its ES is subadditive: never more than the sum of the parts). Trades/cash are per-portfolio and
the leverage/cash limits apply to the portfolio traded in. Create more at runtime with `NEWPF` or `POST /api/portfolios`.
**Per-portfolio settings** (`LIMIT VAR 4`, `IV <option> 22`) are events in the portfolio's log: audited, replayed on restart, and
applied to alerts/breach lists immediately. `LIMIT <name> CLEAR` / `IV <option> CLEAR` revert to config defaults / realized vol.
**Start (distributed):** `make kafka-up`; run `make svc-ingest svc-engine svc-gateway` in separate terminals.
**Observability:** `make obs-up` → Prometheus :19090, Grafana :13000 (dashboard "RiskLab pipeline").
**Tracing:** `make trace-up` (Jaeger UI :16686), then run any service with `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317`
(or set `telemetry.enabled/endpoint/sample` in `configs/default.yaml`). ~1% of ticks (configurable) are traced end-to-end:
`ingest.receive` -> `normalize` -> `risk.compute` -> `gateway.publish`, with the W3C `traceparent` carried on the message so a
trace crosses processes/Kafka. Snapshots expose their `traceparent`. `make trace-demo` verifies this across 3 processes.
**Record/replay:** `lab serve … --record` writes ticks to `data/lake/ticks`; `lab replay PORTFOLIO` replays twice and
prints a digest (must be identical).

| symptom | likely cause | action |
|---|---|---|
| snapshot `unreliable: true`, `stale` lists symbols | feed down / no ticks | check `feed status` in UI; ingest auto-reconnects with backoff; verify network |
| gateway shows old snapshot, age growing | engine process down | restart `lab svc engine …` — it rebuilds from the event log, no data lost |
| `DuckDB … Conflicting lock` | (fixed) | cache connections are short-lived with retry; if seen, a process holds the file > 30 s |
| `LEVERAGE_LIMIT` on trade | trade would exceed `limits.leverage` | reduce size or raise the limit in `configs/default.yaml` |
| `lab curve`/`filings` fail | missing `FRED_API_KEY` / `SEC_USER_AGENT` | export the env var (see docs/data_sources.md) |
| `/healthz` returns 503 `stale` | no risk snapshots for more than 3x heartbeat + 1 s (engine or broker down) | restart the engine or run `make kafka-up`; the UI greys out; recovery is automatic (about 15 s after a broker returns) |
| `restarts` > 0 in `/healthz` | a supervised task crashed | check logs; the task was restarted from persisted state |
| kafka tests skipped | no broker | `make kafka-up` |

Recovery guarantees: positions are an append-only log (idempotent by `event_id`, strictly versioned);
`kill -9` of the engine loses no positions; ingest runs under a fenced lease (run 2 for HA).

## Verified behaviours (reproduce with `make loadtest`, `make chaos`, `make ui-test`, `pytest tests/test_chaos.py`)
- **Throughput** (single process, generator sharing the event loop): about 28-32k ticks/s sustained, tick-to-snapshot p99 at most 13 ms, 0 drops.
- **Network faults** (TCP proxy): a silent stall or blackhole is detected by the stall watchdog and recovered in under 5 s; a reset storm is survived; no duplicate or out-of-order ticks afterwards.
- **Broker outage** (Kafka container stopped 20 s mid-run): no crash or restart, snapshot age visibly grows, `/healthz` returns 503, recovery about 15 s after the broker returns, positions intact, trades work.
- **Process kill -9**: a restarted engine rebuilds from the event log; with ingest killed, the engine flags all symbols stale.
- **Browser** (headless Chromium): every panel and command, XSS-safe news rendering, no horizontal scroll at 390 px, WebSocket reconnect.
