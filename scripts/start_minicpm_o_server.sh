#!/usr/bin/env bash
# Start MiniCPM-o 4.5 stack: backend (22500) -> worker (22400) -> gateway (8006).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_minicpm_o_env.sh"

MODEL_PATH="${MINICPM_O_MODEL_DIR}"
BACKEND_PORT="${MINICPM_O_BACKEND_PORT:-22500}"
WORKER_PORT="${MINICPM_O_WORKER_PORT:-22400}"
GATEWAY_PORT="${MINICPM_O_GATEWAY_PORT:-8006}"
GPU_ID="${MINICPM_O_GPU:-0}"
REF_AUDIO="${MINICPM_O_REF_AUDIO}"
LOG_DIR="${FD_BENCH_CACHE}/logs"
PID_FILE="${FD_BENCH_CACHE}/minicpm_o_pids"
mkdir -p "$LOG_DIR"

if [[ ! -f "$MINICPM_O_VENV/bin/python" ]]; then
  echo "ERROR: venv not found. Run: cd $MINICPM_O_ROOT && bash install.sh"
  exit 1
fi
if [[ ! -d "$MODEL_PATH" ]] || [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "ERROR: weights missing at $MODEL_PATH"
  echo "  Run: bash scripts/download_minicpm_o_weights.sh"
  exit 1
fi

if [[ ! -f "$MINICPM_O_ROOT/config.json" ]]; then
  cp "$MINICPM_O_ROOT/config.example.json" "$MINICPM_O_ROOT/config.json"
fi
python3 - <<PY
import json
from pathlib import Path
cfg_path = Path("$MINICPM_O_ROOT/config.json")
cfg = json.loads(cfg_path.read_text())
cfg.setdefault("model", {})["model_path"] = "$MODEL_PATH"
cfg.setdefault("audio", {})["ref_audio_path"] = "$REF_AUDIO"
cfg_path.write_text(json.dumps(cfg, indent=4) + "\n")
PY

if ss -tlnp 2>/dev/null | rg -q ":${GATEWAY_PORT} "; then
  echo "MiniCPM-o gateway already listening on port $GATEWAY_PORT"
  exit 0
fi

echo "Starting MiniCPM-o backend (GPU $GPU_ID, model=$MODEL_PATH)..."
CUDA_VISIBLE_DEVICES="$GPU_ID" nohup python -m py_backend.server \
  --host 0.0.0.0 --port "$BACKEND_PORT" \
  --gpu-id 0 \
  --model-path "$MODEL_PATH" \
  --ref-audio-path "$REF_AUDIO" \
  >"$LOG_DIR/minicpm_o_backend.log" 2>&1 &
backend_pid=$!
echo "  backend PID=$backend_pid"

echo "Waiting for backend /health ..."
for i in $(seq 1 180); do
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo "ERROR: backend exited. See $LOG_DIR/minicpm_o_backend.log"
    tail -20 "$LOG_DIR/minicpm_o_backend.log" || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    echo "  backend ready (~$((i * 2))s)"
    break
  fi
  sleep 2
  if [[ "$i" -eq 180 ]]; then
    echo "ERROR: backend not ready after 360s"
    exit 1
  fi
done

echo "Starting MiniCPM-o worker (port $WORKER_PORT)..."
CUDA_VISIBLE_DEVICES="$GPU_ID" nohup python worker.py \
  --host 0.0.0.0 --port "$WORKER_PORT" \
  --gpu-id 0 \
  --backend-server-url "http://127.0.0.1:${BACKEND_PORT}" \
  >"$LOG_DIR/minicpm_o_worker.log" 2>&1 &
worker_pid=$!
echo "  worker PID=$worker_pid"

for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null 2>&1; then
    echo "  worker ready"
    break
  fi
  sleep 1
done

echo "Starting MiniCPM-o gateway (port $GATEWAY_PORT, HTTP)..."
nohup python gateway.py \
  --host 0.0.0.0 --port "$GATEWAY_PORT" \
  --workers "localhost:${WORKER_PORT}" \
  --http \
  >"$LOG_DIR/minicpm_o_gateway.log" 2>&1 &
gateway_pid=$!
echo "  gateway PID=$gateway_pid"

for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${GATEWAY_PORT}/health" >/dev/null 2>&1; then
    echo "MiniCPM-o ready: http://127.0.0.1:${GATEWAY_PORT}  ws://127.0.0.1:${GATEWAY_PORT}/v1/realtime?mode=audio"
    break
  fi
  sleep 1
done

cat >"$PID_FILE" <<EOF
backend=$backend_pid
worker=$worker_pid
gateway=$gateway_pid
EOF
