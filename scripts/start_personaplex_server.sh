#!/usr/bin/env bash
# Start PersonaPlex inference server on GPU (mutually exclusive with Moshi on same port).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_personaplex_env.sh"

# Stop Moshi if still bound to the same port.
if ss -tlnp 2>/dev/null | rg -q ":${MOSHI_PORT:-8998} "; then
  echo "Stopping Moshi server (port ${MOSHI_PORT:-8998} shared with PersonaPlex)..."
  bash "$ROOT/scripts/stop_moshi_server.sh" || true
  sleep 2
fi

HOST="${PERSONAPLEX_HOST:-0.0.0.0}"
PORT="${PERSONAPLEX_PORT:-8998}"
DEVICE="${PERSONAPLEX_DEVICE:-cuda}"
HF_REPO="${PERSONAPLEX_HF_REPO:-nvidia/personaplex-7b-v1}"
CPU_OFFLOAD="${PERSONAPLEX_CPU_OFFLOAD:-0}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "WARNING: HF_TOKEN is empty. Set it in configs/personaplex.env.local"
  echo "  1) Accept license: https://huggingface.co/nvidia/personaplex-7b-v1"
  echo "  2) export HF_TOKEN=hf_... in configs/personaplex.env.local"
fi

ARGS=(
  --host "$HOST"
  --port "$PORT"
  --device "$DEVICE"
  --static none
  --hf-repo "$HF_REPO"
)
if [[ -f "$PERSONAPLEX_MODEL_DIR/model.safetensors" ]]; then
  ARGS+=(
    --moshi-weight "$PERSONAPLEX_MODEL_DIR/model.safetensors"
    --mimi-weight "$PERSONAPLEX_MODEL_DIR/tokenizer-e351c8d8-checkpoint125.safetensors"
    --tokenizer "$PERSONAPLEX_MODEL_DIR/tokenizer_spm_32k_3.model"
    --voice-prompt-dir "$PERSONAPLEX_MODEL_DIR/voices"
  )
fi
if [[ "$CPU_OFFLOAD" == "1" ]]; then
  ARGS+=(--cpu-offload)
fi

echo "Starting PersonaPlex server (repo=$HF_REPO host=$HOST port=$PORT device=$DEVICE)"
exec python -m moshi.server "${ARGS[@]}"
