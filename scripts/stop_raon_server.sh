#!/usr/bin/env bash
# Stop Raon-SpeechChat (Docker stack or native worker/gateway).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

PROJECT="${RAON_COMPOSE_PROJECT:-raon-fd}"
PID_FILE="${LOG_DIR}/raon_native.pids"

if docker info >/dev/null 2>&1; then
  cd "$RAON_ROOT"
  if docker compose -p "$PROJECT" ps -q 2>/dev/null | rg -q .; then
    echo "Stopping Raon-SpeechChat Docker (project=$PROJECT)..."
    docker compose -p "$PROJECT" down
  fi
fi

if [[ -f "$PID_FILE" ]]; then
  echo "Stopping native Raon processes..."
  while read -r pid; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done <"$PID_FILE"
  rm -f "$PID_FILE"
fi

if [[ -d "$RAON_ENV" ]]; then
  "$RAON_ENV/bin/ray" stop --force >/dev/null 2>&1 || true
fi
echo "Raon-SpeechChat stopped."
