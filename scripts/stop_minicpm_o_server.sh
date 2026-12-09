#!/usr/bin/env bash
# Stop MiniCPM-o backend + worker + gateway.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

PID_FILE="${FD_BENCH_CACHE}/minicpm_o_pids"
for port in "${MINICPM_O_GATEWAY_PORT:-8006}" "${MINICPM_O_WORKER_PORT:-22400}" "${MINICPM_O_BACKEND_PORT:-22500}"; do
  pids=$(ss -tlnp 2>/dev/null | rg ":$port " | rg -o 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
  for pid in ${pids:-}; do
    echo "Stopping PID $pid (port $port)..."
    kill "$pid" 2>/dev/null || true
  done
done

if [[ -f "$PID_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$PID_FILE"
  for pid in ${backend:-} ${worker:-} ${gateway:-}; do
    kill "$pid" 2>/dev/null || true
  done
  rm -f "$PID_FILE"
fi

pkill -f "py_backend.server.*${MINICPM_O_BACKEND_PORT:-22500}" 2>/dev/null || true
pkill -f "worker.py.*${MINICPM_O_WORKER_PORT:-22400}" 2>/dev/null || true
pkill -f "gateway.py.*${MINICPM_O_GATEWAY_PORT:-8006}" 2>/dev/null || true
sleep 2
echo "MiniCPM-o server stopped."
