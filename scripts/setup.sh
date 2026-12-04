#!/usr/bin/env bash
# Local development setup: virtualenv, dependencies, emulators, database schema.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3.12}"
"$PYTHON" -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt

[ -f .env ] || cp .env.example .env
docker compose up -d redis azurite
alembic upgrade head
python -m scripts.validate_environment
