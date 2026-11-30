PY=.venv/bin/python
LAB=.venv/bin/lab
test:; $(PY) -m pytest
lint:; .venv/bin/ruff check src tests
type:; .venv/bin/mypy src/lab
test-nonative:; LAB_NATIVE=0 $(PY) -m pytest
check: lint type test test-nonative
native:
	cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(CURDIR)/.venv/bin/python
	cmake --build build
	cp build/_core*.so src/lab/
bench:; $(LAB) bench
loadtest:; $(LAB) loadtest --rate 30000 --seconds 15
chaos:; scripts/chaos_kafka_outage.sh
ui-test:; $(PY) -m pytest tests/test_ui_e2e.py
serve:; $(LAB) serve configs/portfolios/crypto.yaml
# one command, no keys or network feeds needed: two portfolios (one with options + a bond ETF) on a simulated feed
demo:; @echo "RiskLab demo -> http://127.0.0.1:8765  (try: PF options-demo | STRESS covid_2020 VOL 20 | IV SPY|2027-06-18|P|640 22 | LIMITS)"; $(LAB) serve configs/portfolios/sample.yaml configs/portfolios/options.yaml --source sim
kafka-up:; docker compose -f deploy/compose.yml up -d --wait kafka && $(LAB) kafka
kafka-down:; docker compose -f deploy/compose.yml down
obs-up:
	test -f deploy/.grafana_admin || (umask 077; head -c 18 /dev/urandom | base64 | tr -d "/+=" > deploy/.grafana_admin)
	GRAFANA_ADMIN_PASSWORD=$$(cat deploy/.grafana_admin) docker compose -f deploy/compose.yml --profile obs up -d
	@echo "Grafana http://127.0.0.1:13000 (admin / password in deploy/.grafana_admin; anonymous viewer enabled)  Prometheus http://127.0.0.1:19090"
multihost-up:; scripts/multihost_up.sh
ha-demo:; scripts/ha_failover_demo.sh   # needs Docker + Coinbase: 2 ingests, kill -9 the leader, watch the standby take over
multihost-down:; docker compose -f deploy/compose.yml --profile multihost down
trace-up:; docker compose -f deploy/compose.yml --profile trace up -d jaeger && echo "Jaeger UI http://127.0.0.1:16686 ; run with OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317"
trace-demo:; scripts/trace_demo.sh   # needs Docker: starts Kafka + Jaeger, runs 3 services, checks one trace spans them
trace-down:; docker compose -f deploy/compose.yml --profile trace down
obs-down:; docker compose -f deploy/compose.yml --profile obs down
# distributed mode: three processes talking only through Kafka (run each in its own terminal)
svc-ingest:; $(LAB) svc ingest configs/portfolios/crypto.yaml --source coinbase
svc-engine:; $(LAB) svc engine configs/portfolios/crypto.yaml --source coinbase
svc-gateway:; $(LAB) svc gateway configs/portfolios/crypto.yaml --source coinbase
# fully containerised 3-node dist mode (2×ingest for HA + engine + gateway, all via Kafka)
dist-up:
	scripts/multihost_up.sh
	docker compose -f deploy/compose.yml --profile dist build
	LAB_POSITIONS_DB=postgresql://lab:$$(cat deploy/.pg_password)@127.0.0.1:15432/lab \
	  LAB_LEASE=redis://127.0.0.1:16379/0 \
	  docker compose -f deploy/compose.yml --profile dist up -d
	@echo "gateway -> http://127.0.0.1:8765  (run make ha-demo for the failover test)"
dist-down:; docker compose -f deploy/compose.yml --profile dist --profile multihost down
