#!/usr/bin/env bash
# Package the Azure Functions app with the shared `app` package and publish it.
#   FUNCTION_APP=<name> scripts/build_functions.sh
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf functions/app
cp -r app functions/app
find functions/app -name "__pycache__" -type d -prune -exec rm -rf {} +
if [ -n "${FUNCTION_APP:-}" ]; then
  (cd functions && func azure functionapp publish "$FUNCTION_APP" --python)
fi
