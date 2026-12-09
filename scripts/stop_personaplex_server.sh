#!/usr/bin/env bash
# Stop PersonaPlex server on PERSONAPLEX_PORT (default 8998).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

PORT="${PERSONAPLEX_PORT:-8998}"
pids=$(ss -tlnp 2>/dev/null | rg ":$PORT " | rg -o 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
if [[ -z "${pids:-}" ]]; then
  echo "PersonaPlex server not running on port $PORT."
else
  for pid in $pids; do
    echo "Stopping PersonaPlex server PID $pid (port $PORT)..."
    kill "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in $pids; do
    kill -9 "$pid" 2>/dev/null || true
  done
fi
pkill -f "moshi.server.*personaplex" 2>/dev/null || true
pkill -f "personaplex.*moshi.server" 2>/dev/null || true
echo "PersonaPlex server stopped."
