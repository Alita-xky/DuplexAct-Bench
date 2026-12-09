#!/usr/bin/env bash
# Stop VITA-1.5 server listening on VITA_PORT (default 8082).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

PORT="${VITA_PORT:-8082}"
PID_FILE="${LOG_DIR}/vita_server.pid"

if [[ -f "$PID_FILE" ]]; then
  pid=$(cat "$PID_FILE")
  if kill -0 "$pid" 2>/dev/null; then
    echo "Stopping VITA server PID $pid..."
    kill "$pid" 2>/dev/null || true
    sleep 3
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi

pids=$(ss -tlnp 2>/dev/null | rg ":$PORT " | rg -o 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
if [[ -z "${pids:-}" ]]; then
  echo "VITA server not running on port $PORT."
else
  for pid in $pids; do
    echo "Stopping VITA server PID $pid (port $PORT)..."
    kill "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in $pids; do
    kill -9 "$pid" 2>/dev/null || true
  done
fi
pkill -f "web_demo.server" 2>/dev/null || true
echo "VITA server stopped."
