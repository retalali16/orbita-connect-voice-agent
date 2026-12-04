#!/usr/bin/env bash
# Full verification: lint, types, unit + integration (emulators) + e2e + performance, coverage, audit.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate

docker compose up -d redis azurite
ruff check app tests scripts functions
ruff format --check app tests
mypy app
pytest --cov=app --cov-report=term-missing tests/unit tests/integration tests/e2e
PERF_REPORT=performance-report.json pytest -m performance -s tests/performance  # isolated: no coverage tracing, no other tests
pip-audit -r requirements.txt
