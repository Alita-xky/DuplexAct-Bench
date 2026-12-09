#!/usr/bin/env bash
# Pre-download Kyutai STT/TTS weights used by moshi-server workers.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_duplex_cascade_env.sh"

LOG="${LOG_DIR}/download_kyutai_weights.log"
mkdir -p "$HF_HOME" "$LOG_DIR"

python - <<'PY' 2>&1 | tee "$LOG"
import os
from huggingface_hub import snapshot_download

cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
repos = [
    "kyutai/stt-1b-en_fr-candle",
    "kyutai/tts-1.6b-en_fr",
    "kyutai/tts-voices",
]
for repo in repos:
    print(f"Downloading {repo} ...", flush=True)
    path = snapshot_download(repo_id=repo, cache_dir=cache)
    print(f"  -> {path}", flush=True)
print("Kyutai weights ready.")
PY

echo "Kyutai STT/TTS weights cached under $HF_HOME"
