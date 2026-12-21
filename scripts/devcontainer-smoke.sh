#!/usr/bin/env bash
# Run inside the Arborea devcontainer to verify the host GPU API is reachable.
set -euo pipefail

API_BASE="${VGI_API_BASE:-http://host.docker.internal:8188}"

echo "Checking $API_BASE/health ..."
curl -fsS "$API_BASE/health" | python3 -m json.tool
echo
echo "Checking $API_BASE/v1/models ..."
curl -fsS "$API_BASE/v1/models" | python3 -m json.tool
echo
echo "GPU API is reachable."
