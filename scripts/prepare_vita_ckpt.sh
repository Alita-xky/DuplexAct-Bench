#!/usr/bin/env bash
# Build demo_VITA_ckpt from downloaded weights (vLLM low-latency config).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

VITA_ROOT="${VITA_ROOT:-$ROOT/third_party/VITA}"
SRC="${VITA_MODEL_DIR:?}"
DEST="${VITA_DEMO_CKPT:?}"

if [[ ! -d "$SRC" ]] || [[ ! -f "$SRC/config.json" ]]; then
  echo "ERROR: VITA-1.5 weights missing at $SRC"
  echo "  Run: bash scripts/download_vita_weights.sh"
  exit 1
fi

rm -rf "$DEST"
mkdir -p "$DEST"
cp -aL "$SRC/." "$DEST/"

# Link InternViT weights if checkpoint references a relative vision tower path.
if [[ -d "$VITA_INTERNVIT_DIR" ]]; then
  ln -sfn "$VITA_INTERNVIT_DIR" "$DEST/InternViT-300M-448px" 2>/dev/null || true
fi

mv "$DEST/config.json" "$DEST/origin_config.json"
cp -a "$VITA_ROOT/web_demo/vllm_tools/qwen2p5_model_weight_file/." "$DEST/"

python3 - <<PY
import json
from pathlib import Path

cfg_path = Path("$DEST/config.json")
data = json.loads(cfg_path.read_text(encoding="utf-8"))
data["max_dynamic_patch"] = 1
cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote", cfg_path, "model_type=", data.get("model_type"), "max_dynamic_patch=1")
PY

echo "demo_VITA_ckpt ready at $DEST"
