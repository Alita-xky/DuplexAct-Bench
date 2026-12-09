#!/usr/bin/env bash
# Start Raon worker + gateway natively (fallback when Docker daemon is unavailable).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_raon_env.sh"

PORT="${RAON_HOST_PORT:-8083}"
GPU="${RAON_GPU:-7}"
PID_FILE="${LOG_DIR}/raon_native.pids"
WORKER_LOG="${LOG_DIR}/raon_worker.log"
GATEWAY_LOG="${LOG_DIR}/raon_gateway.log"

if ss -tlnp 2>/dev/null | rg -q ":${PORT} "; then
  echo "Port ${PORT} already in use."
  exit 1
fi

bash "$ROOT/scripts/build_raon_frontend.sh"
if [[ ! -f "$RAON_SGLANG_BUNDLE/text_model/config.json" ]]; then
  bash "$ROOT/scripts/prepare_raon_model.sh"
else
  echo "SGLang bundle already present: $RAON_SGLANG_BUNDLE"
  export MODEL_PATH="$RAON_SGLANG_BUNDLE"
fi

if [[ -f "$RAON_MODEL_PATH_FILE" ]]; then
  export MODEL_PATH="$(cat "$RAON_MODEL_PATH_FILE")"
fi

CERT_DIR="${RAON_ROOT}/certs"
mkdir -p "$CERT_DIR"
if [[ ! -f "$CERT_DIR/cert.pem" ]] || [[ ! -f "$CERT_DIR/key.pem" ]]; then
  openssl req -x509 -newkey rsa:2048 \
    -keyout "$CERT_DIR/key.pem" -out "$CERT_DIR/cert.pem" \
    -days 365 -nodes -subj "/CN=localhost" 2>/dev/null
fi

mkdir -p "$LOG_DIR"
ray stop --force >/dev/null 2>&1 || true
sleep 2

cd "$RAON_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export FD_GPU_IDS="$GPU"
export FD_MAX_SESSIONS_PER_GPU="${RAON_MAX_SESSIONS_PER_GPU:-1}"
export FD_ENABLE_COMPILE_AUDIO_MODULES="${FD_ENABLE_COMPILE_AUDIO_MODULES:-1}"
export DEFAULT_SPEAKER_AUDIO_PATH="${RAON_ROOT}/data/raon.wav"
export DEFAULT_SPEAKER_LABEL="raon_f_fixed"
# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments here — it breaks CUDA IPC (pidfd_getfd) on this host.
unset PYTORCH_CUDA_ALLOC_CONF

echo "Starting Raon worker on GPU ${GPU} (log: $WORKER_LOG)"
nohup "$RAON_ENV/bin/python" launch_worker.py \
  --role head \
  --gpu-ids "$GPU" \
  --max-sessions-per-gpu "${RAON_MAX_SESSIONS_PER_GPU:-1}" \
  --ray-port "${RAON_RAY_PORT}" \
  --ray-client-port "${RAON_RAY_CLIENT_PORT}" \
  --model-path "$MODEL_PATH" \
  >"$WORKER_LOG" 2>&1 &
WORKER_PID=$!

echo "Waiting for Ray router + worker (may take several minutes on first load)..."
ready=0
for i in $(seq 1 180); do
  if "$RAON_ENV/bin/python" - <<PY 2>/dev/null
import ray
ray.init(address="ray://127.0.0.1:${RAON_RAY_CLIENT_PORT}", namespace="default", ignore_reinit_error=True)
router = ray.get_actor("fd_router")
status = ray.get(router.status.remote())
healthy = int(status.get("healthy_worker_count", 0))
raise SystemExit(0 if healthy > 0 else 1)
PY
  then
    ready=1
    break
  fi
  if ! kill -0 "$WORKER_PID" 2>/dev/null; then
    echo "ERROR: worker exited. See $WORKER_LOG"
    tail -30 "$WORKER_LOG" || true
    exit 1
  fi
  sleep 10
done

if [[ "$ready" != "1" ]]; then
  echo "ERROR: worker not healthy after timeout. See $WORKER_LOG"
  tail -40 "$WORKER_LOG" || true
  kill "$WORKER_PID" 2>/dev/null || true
  exit 1
fi

echo "Starting Raon gateway on port ${PORT} (log: $GATEWAY_LOG)"
nohup "$RAON_ENV/bin/python" launch_gateway.py \
  --ray-address "ray://127.0.0.1:${RAON_RAY_CLIENT_PORT}" \
  --host "${RAON_HOST:-0.0.0.0}" \
  --port "$PORT" \
  --https \
  --ssl-certfile "$CERT_DIR/cert.pem" \
  --ssl-keyfile "$CERT_DIR/key.pem" \
  >"$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!

printf '%s\n' "$WORKER_PID" "$GATEWAY_PID" >"$PID_FILE"

for i in $(seq 1 30); do
  if curl -sk "https://127.0.0.1:${PORT}/health" 2>/dev/null | rg -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
    echo "Raon-SpeechChat ready (native) on https://127.0.0.1:${PORT}/health"
    curl -sk "https://127.0.0.1:${PORT}/health" || true
    exit 0
  fi
  sleep 2
done

echo "WARNING: gateway health check timed out. Logs:"
echo "  $WORKER_LOG"
echo "  $GATEWAY_LOG"
exit 1
