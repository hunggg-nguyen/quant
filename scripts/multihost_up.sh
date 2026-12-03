#!/bin/bash
# Start Redis (leases) + Postgres (event log) on localhost, with a generated Postgres password that is
# stored in deploy/.pg_password (mode 600, git-ignored) and never printed except in the export hint.
cd "$(dirname "$0")/.."
set -u
PWFILE=deploy/.pg_password
if [ ! -f "$PWFILE" ]; then
  (umask 077; python3 -c "import secrets; print(secrets.token_urlsafe(18))" > "$PWFILE")
fi
export POSTGRES_PASSWORD
POSTGRES_PASSWORD="$(cat "$PWFILE")"
docker compose -f deploy/compose.yml --profile multihost up -d --wait redis postgres || exit 1
echo
echo "multi-host infra is up. On every host, point the services at it:"
echo "  export LAB_POSITIONS_DB=postgresql://lab:${POSTGRES_PASSWORD}@127.0.0.1:15432/lab"
echo "  export LAB_LEASE=redis://127.0.0.1:16379/0"
echo "then run 'lab serve ...' or 'lab svc ingest|engine|gateway ...' (see docs/runbook.md)."
