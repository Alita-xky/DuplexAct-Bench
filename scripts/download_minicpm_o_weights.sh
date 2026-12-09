#!/usr/bin/env bash
# Fast parallel download for MiniCPM-o-4_5 (~19GB, 4 shards).
# Downloads all large shards concurrently with aria2 (resume supported).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

REPO="${MINICPM_O_HF_REPO:-openbmb/MiniCPM-o-4_5}"
DEST="${MINICPM_O_MODEL_DIR}"
LOG="${FD_BENCH_CACHE}/logs/download_minicpm_o.log"
HF_BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
ARIA2_X="${ARIA2_X:-16}"
ARIA2_S="${ARIA2_S:-16}"
LARGE_THRESHOLD="${LARGE_THRESHOLD:-10485760}"

mkdir -p "$DEST" "$(dirname "$LOG")"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

aria2_proxy_args=()
if [[ -n "${https_proxy:-}" ]]; then
  aria2_proxy_args=(--all-proxy="$https_proxy")
fi

file_complete() {
  local path="$1" expected="$2"
  [[ -f "$path" ]] || return 1
  [[ "$expected" -eq 0 ]] && return 0
  local size
  size=$(stat -c%s "$path" 2>/dev/null || echo 0)
  [[ "$size" -ge $((expected * 999 / 1000)) ]]
}

download_large_bg() {
  local relpath="$1" expected="$2"
  local out="$DEST/$relpath"
  if file_complete "$out" "$expected"; then
    log "skip (done): $relpath"
    return 0
  fi
  local url="$HF_BASE/$REPO/resolve/main/$relpath"
  log "parallel aria2: $relpath ($expected bytes, have $(stat -c%s "$out" 2>/dev/null || echo 0))"
  aria2c "${aria2_proxy_args[@]}" \
    -x "$ARIA2_X" -s "$ARIA2_S" -k 1M -c --continue=true \
    --max-tries=20 --retry-wait=3 --timeout=120 \
    --summary-interval=60 --console-log-level=notice --file-allocation=none \
    -d "$DEST" -o "$relpath" "$url" >>"$LOG" 2>&1 &
}

download_small() {
  local relpath="$1" expected="$2"
  local out="$DEST/$relpath"
  mkdir -p "$(dirname "$out")"
  if file_complete "$out" "$expected"; then
    log "skip: $relpath"
    return 0
  fi
  local url="$HF_BASE/$REPO/resolve/main/$relpath"
  log "curl: $relpath"
  curl -L -C - --retry 8 --retry-delay 3 --connect-timeout 30 -o "$out" "$url" >>"$LOG" 2>&1
}

log "=== MiniCPM-o parallel download: $REPO -> $DEST (mirror=$HF_BASE, x=$ARIA2_X) ==="

mapfile -t entries < <(
  REPO="$REPO" HF_BASE="$HF_BASE" python3 - <<'PY'
import json, os, urllib.request
repo = os.environ["REPO"]
base = os.environ["HF_BASE"]
url = f"{base}/api/models/{repo}/tree/main"
req = urllib.request.Request(url, headers={"User-Agent": "fd-benchmark"})
with urllib.request.urlopen(req, timeout=60) as r:
    tree = json.load(r)
for item in tree:
    if item.get("type") != "file":
        continue
    print(f"{item['path']}\t{int(item.get('size') or 0)}")
PY
)

large_pids=()
for entry in "${entries[@]}"; do
  relpath="${entry%%$'\t'*}"
  expected="${entry##*$'\t'}"
  if [[ "$relpath" == model-*-of-*.safetensors ]]; then
    download_large_bg "$relpath" "$expected"
    large_pids+=($!)
  else
    download_small "$relpath" "$expected" || true
  fi
done

log "waiting for ${#large_pids[@]} parallel shard downloads..."
fail=0
for pid in "${large_pids[@]}"; do
  if ! wait "$pid"; then
    fail=$((fail + 1))
  fi
done

for entry in "${entries[@]}"; do
  relpath="${entry%%$'\t'*}"
  expected="${entry##*$'\t'}"
  if [[ "$relpath" == model-*-of-*.safetensors ]]; then
    file_complete "$DEST/$relpath" "$expected" || fail=$((fail + 1))
  fi
done

if [[ "$fail" -gt 0 ]]; then
  log "=== $fail shard(s) incomplete — re-run to resume ==="
  exit 1
fi
log "=== all MiniCPM-o weights ready in $DEST ==="
