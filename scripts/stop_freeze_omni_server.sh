#!/usr/bin/env bash
# Stop Freeze-Omni server listening on FREEZE_OMNI_PORT (default 8081).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

PORT="${FREEZE_OMNI_PORT:-8081}"
pids=$(ss -tlnp 2>/dev/null | rg ":$PORT " | rg -o 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
if [[ -z "${pids:-}" ]]; then
  echo "Freeze-Omni server not running on port $PORT."
  exit 0
fi
for pid in $pids; do
  echo "Stopping Freeze-Omni server PID $pid (port $PORT)..."
  kill "$pid" 2>/dev/null || true
done
sleep 2
for pid in $pids; do
  kill -9 "$pid" 2>/dev/null || true
done
pkill -f "Freeze-Omni/bin/server.py" 2>/dev/null || true
echo "Freeze-Omni server stopped."
