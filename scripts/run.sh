#!/usr/bin/env bash
# Run the orchestrator locally (expose it publicly, e.g. with a dev tunnel, so ACS can reach it).
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --ws websockets --timeout-graceful-shutdown 30
