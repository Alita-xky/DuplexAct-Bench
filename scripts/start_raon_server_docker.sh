#!/usr/bin/env bash
# Start Raon-SpeechChat-9B via Docker Compose (worker + gateway).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

if [[ -f "$ROOT/configs/personaplex.env.local" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/configs/personaplex.env.local"
fi

PORT="${RAON_HOST_PORT:-8083}"
GPU="${RAON_GPU:-7}"
PROJECT="${RAON_COMPOSE_PROJECT:-raon-fd}"
LOG="${LOG_DIR}/raon_server.log"

if ss -tlnp 2>/dev/null | rg -q ":${PORT} "; then
  echo "Port ${PORT} already in use. Stop the existing service or set RAON_HOST_PORT."
  ss -tlnp 2>/dev/null | rg ":${PORT} " || true
  exit 1
fi

bash "$ROOT/scripts/build_raon_frontend.sh"

mkdir -p "$LOG_DIR"
cd "$RAON_ROOT"

export COMPOSE_PROJECT_NAME="$PROJECT"
export NVIDIA_VISIBLE_DEVICES="$GPU"
export FD_GPU_IDS="$GPU"
export FD_MAX_SESSIONS_PER_GPU="${RAON_MAX_SESSIONS_PER_GPU:-1}"
export HF_MODEL_ID="${RAON_HF_REPO:-KRAFTON/Raon-SpeechChat-9B}"
export RAON_HOST_PORT="$PORT"
export GATEWAY_PROTO="${RAON_GATEWAY_PROTO:-https}"

echo "Starting Raon-SpeechChat (docker gpu=$GPU port=$PORT project=$PROJECT)"
echo "First run downloads ~25GB and converts to SGLang bundle (15-30 min)."
echo "Log: $LOG"

docker compose \
  -f docker-compose.yml \
  -f docker-compose.proact.yml \
  up -d --build 2>&1 | tee "$LOG"

echo ""
echo "Waiting for worker health (may take several minutes on first run)..."
for i in $(seq 1 120); do
  if curl -sk "https://127.0.0.1:${PORT}/health" 2>/dev/null | rg -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
    echo "Raon-SpeechChat ready on https://127.0.0.1:${PORT}/health"
    curl -sk "https://127.0.0.1:${PORT}/health" || true
    exit 0
  fi
  echo "[$i/120] waiting..."
  sleep 15
done

echo "WARNING: health check timed out. Inspect logs:"
echo "  docker compose -p $PROJECT logs -f fd-worker"
echo "  docker compose -p $PROJECT logs -f fd-gateway"
exit 1
