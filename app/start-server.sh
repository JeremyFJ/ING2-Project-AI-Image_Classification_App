#!/usr/bin/env sh
set -eu

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-80}"
APP_MODULE="${APP_MODULE:-main:app}"
LOG_LEVEL="${LOG_LEVEL:-info}"
WORKERS_PER_CORE="${WORKERS_PER_CORE:-1}"

if [ -n "${WEB_CONCURRENCY:-}" ]; then
    WORKER_COUNT="${WEB_CONCURRENCY}"
else
    CPU_CORES="$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 1)"
    WORKER_COUNT="$(
        CPU_CORES="${CPU_CORES}" WORKERS_PER_CORE="${WORKERS_PER_CORE}" MAX_WORKERS="${MAX_WORKERS:-}" python - <<'PY'
import math
import os

cores = float(os.getenv("CPU_CORES", "1") or "1")
workers_per_core = float(os.getenv("WORKERS_PER_CORE", "1") or "1")
default_workers = max(2, math.ceil(cores * workers_per_core))
max_workers = os.getenv("MAX_WORKERS")

if max_workers:
    default_workers = min(default_workers, int(max_workers))

print(default_workers)
PY
    )"
fi

set -- hypercorn "${APP_MODULE}" \
    --bind "${HOST}:${PORT}" \
    --workers "${WORKER_COUNT}" \
    --access-logfile - \
    --error-logfile - \
    --log-level "${LOG_LEVEL}"

if [ -n "${SSL_CERTFILE:-}" ] || [ -n "${SSL_KEYFILE:-}" ]; then
    if [ -z "${SSL_CERTFILE:-}" ] || [ -z "${SSL_KEYFILE:-}" ]; then
        echo "Both SSL_CERTFILE and SSL_KEYFILE must be set to enable TLS and HTTP/2." >&2
        exit 1
    fi

    set -- "$@" --certfile "${SSL_CERTFILE}" --keyfile "${SSL_KEYFILE}"
fi

cd /app
exec "$@"
