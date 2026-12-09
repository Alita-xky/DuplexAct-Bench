#!/usr/bin/env bash
# Download Freeze-Omni checkpoints and Qwen2-7B-Instruct into shared .cache/models/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

mkdir -p "$EVAL_MODELS_DIR/freeze-omni" "$FREEZE_OMNI_LLM_DIR"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "Installing huggingface_hub CLI..."
  pip install -U "huggingface_hub[cli]"
fi

FREEZE_REPO_DIR="$EVAL_MODELS_DIR/freeze-omni"
echo "Downloading VITA-MLLM/Freeze-Omni -> $FREEZE_REPO_DIR"
huggingface-cli download VITA-MLLM/Freeze-Omni \
  --local-dir "$FREEZE_REPO_DIR" \
  --local-dir-use-symlinks False

echo "Downloading Qwen/Qwen2-7B-Instruct -> $FREEZE_OMNI_LLM_DIR"
huggingface-cli download Qwen/Qwen2-7B-Instruct \
  --local-dir "$FREEZE_OMNI_LLM_DIR" \
  --local-dir-use-symlinks False

echo "Done. Verify:"
ls -la "$FREEZE_OMNI_MODEL_DIR/server.json" "$FREEZE_OMNI_LLM_DIR/config.json"
