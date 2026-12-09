#!/usr/bin/env bash
# Start Moshi inference server on GPU (run in screen/tmux).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_env.sh"

HOST="${MOSHI_HOST:-0.0.0.0}"
PORT="${MOSHI_PORT:-8998}"
DEVICE="${MOSHI_DEVICE:-cuda}"
HF_REPO="${MOSHI_HF_REPO:-kyutai/moshiko-pytorch-bf16}"
MODEL_DIR="${MOSHI_MODEL_DIR:-$FD_BENCH_CACHE/models/moshiko-pytorch-bf16}"

# Stop PersonaPlex if still bound to the same port.
if ss -tlnp 2>/dev/null | rg -q ":${PORT} "; then
  echo "Stopping PersonaPlex server (port $PORT shared with Moshi)..."
  bash "$ROOT/scripts/stop_personaplex_server.sh" || true
  sleep 2
fi

# Prefer local snapshot if prefetched (skip q8 cache when using bf16 repo)
MOSHI_ARGS=()
if [[ -d "$MODEL_DIR" ]] && [[ -f "$MODEL_DIR/config.json" ]] && compgen -G "$MODEL_DIR/*.safetensors" >/dev/null; then
  if python3 - "$MODEL_DIR" <<'PY'
import json, sys
cfg = json.loads(open(sys.argv[1] + "/config.json", encoding="utf-8").read())
raise SystemExit(0 if not cfg.get("quantize") else 1)
PY
  then
  export HF_HOME="${HF_HOME:-$FD_BENCH_CACHE/huggingface}"
  export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
  MOSHI_ARGS+=(--config-path "$MODEL_DIR/config.json")
  mapfile -t _weight_names < <(python - <<PY
import json
from pathlib import Path
cfg = json.loads(Path("$MODEL_DIR/config.json").read_text())
for key in ("moshi_name", "mimi_name", "tokenizer_name"):
    print(cfg.get(key, ""))
PY
)
  [[ -n "${_weight_names[0]:-}" ]] && MOSHI_ARGS+=(--moshi-weight "$MODEL_DIR/${_weight_names[0]}")
  [[ -n "${_weight_names[1]:-}" ]] && MOSHI_ARGS+=(--mimi-weight "$MODEL_DIR/${_weight_names[1]}")
  [[ -n "${_weight_names[2]:-}" ]] && MOSHI_ARGS+=(--tokenizer "$MODEL_DIR/${_weight_names[2]}")
  fi
fi

# Official moshi.server reads config.json (incl. q8) via --config-path + local weights.
if python -c "import moshi" 2>/dev/null; then
  MOSHI_SERVER_SCRIPT="$ROOT/scripts/moshi_server_local.py"
  echo "Starting official moshi.server (repo=$HF_REPO dir=${MODEL_DIR:-none})"
  exec python "$MOSHI_SERVER_SCRIPT" \
    --host "$HOST" \
    --port "$PORT" \
    --device "$DEVICE" \
    --static none \
    --hf-repo "$HF_REPO" \
    "${MOSHI_ARGS[@]}" \
    ${MOSHI_WEIGHT:+--moshi-weight "$MOSHI_WEIGHT"} \
    ${MIMI_WEIGHT:+--mimi-weight "$MIMI_WEIGHT"} \
    ${MOSHI_CONFIG:+--config-path "$MOSHI_CONFIG"}
fi

echo "ERROR: moshi is not installed in this environment (pip install moshi)."
exit 1
