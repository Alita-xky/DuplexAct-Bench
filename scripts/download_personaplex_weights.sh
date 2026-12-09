#!/usr/bin/env bash
# Download PersonaPlex-7B weights (gated repo: HF_TOKEN + accepted license).
# Large files use aria2 multi-connection on huggingface.co (hf-mirror does not work for gated).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_personaplex_env.sh"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: HF_TOKEN not set. Edit configs/personaplex.env.local"
  exit 1
fi

REPO="${PERSONAPLEX_HF_REPO:-nvidia/personaplex-7b-v1}"
DEST="${PERSONAPLEX_MODEL_DIR}"
LOG="${FD_BENCH_CACHE}/logs/download_personaplex.log"
LARGE_THRESHOLD="${LARGE_THRESHOLD:-10485760}"  # 10MB
ARIA2_X="${ARIA2_X:-16}"
ARIA2_S="${ARIA2_S:-16}"
HF_BASE="https://huggingface.co"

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

resolve_url() {
  printf '%s/%s/resolve/main/%s' "$HF_BASE" "$REPO" "$1"
}

download_with_aria2() {
  local url="$1" out="$2"
  local dir file
  dir=$(dirname "$out")
  file=$(basename "$out")
  mkdir -p "$dir"
  log "  aria2 -x$ARIA2_X -s$ARIA2_S $file"
  aria2c "${aria2_proxy_args[@]}" \
    --header="Authorization: Bearer ${HF_TOKEN}" \
    -x "$ARIA2_X" -s "$ARIA2_S" -k 1M \
    -c --continue=true \
    --max-tries=8 --retry-wait=5 \
    --timeout=120 --connect-timeout=30 \
    --summary-interval=30 \
    --console-log-level=notice \
    --file-allocation=none \
    -d "$dir" -o "$file" "$url" 2>&1 | tee -a "$LOG"
}

download_with_curl() {
  local url="$1" out="$2"
  mkdir -p "$(dirname "$out")"
  log "  curl -C - $out"
  curl -L -C - --retry 8 --retry-delay 5 \
    --connect-timeout 30 \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    -o "$out" "$url" 2>&1 | tee -a "$LOG"
}

download_one() {
  local relpath="$1" expected="$2"
  local out="$DEST/$relpath"
  mkdir -p "$(dirname "$out")"

  if file_complete "$out" "$expected"; then
    log "skip (complete): $relpath ($(stat -c%s "$out") bytes)"
    return 0
  fi

  log "download: $relpath (expected ${expected} bytes, have $(stat -c%s "$out" 2>/dev/null || echo 0))"
  local url
  url=$(resolve_url "$relpath")

  if command -v aria2c >/dev/null && [[ "$expected" -ge "$LARGE_THRESHOLD" ]]; then
    download_with_aria2 "$url" "$out" || true
  else
    download_with_curl "$url" "$out" || true
  fi

  if file_complete "$out" "$expected"; then
    log "done: $relpath"
    return 0
  fi
  log "FAIL: $relpath incomplete ($(stat -c%s "$out" 2>/dev/null || echo 0) / $expected)"
  return 1
}

fetch_file_list() {
  REPO="$REPO" HF_TOKEN="$HF_TOKEN" python3 - <<'PY'
import json, os, sys, urllib.request
repo = os.environ["REPO"]
token = os.environ["HF_TOKEN"]
url = f"https://huggingface.co/api/models/{repo}/tree/main"
req = urllib.request.Request(
    url,
    headers={"User-Agent": "fd-benchmark", "Authorization": f"Bearer {token}"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    tree = json.load(r)
for item in tree:
    if item.get("type") != "file":
        continue
    path = item["path"]
    size = int(item.get("size") or 0)
    print(f"{path}\t{size}")
PY
}

log "=== PersonaPlex weights: $REPO -> $DEST ==="
log "aria2 x=$ARIA2_X s=$ARIA2_S | turbo=${FD_BENCH_NETWORK_TURBO:-0}"

mapfile -t entries < <(fetch_file_list)
if [[ ${#entries[@]} -eq 0 ]]; then
  log "ERROR: cannot fetch file list (check HF_TOKEN + license)"
  exit 1
fi
log "file list: ${#entries[@]} files"

fail=0
for entry in "${entries[@]}"; do
  relpath="${entry%%$'\t'*}"
  expected="${entry##*$'\t'}"
  download_one "$relpath" "$expected" || fail=$((fail + 1))
done

if [[ "$fail" -gt 0 ]]; then
  log "=== $fail file(s) incomplete — re-run to resume ==="
  exit 1
fi

voices_dir="$DEST/voices"
if [[ -f "$DEST/voices.tgz" ]] && [[ ! -d "$voices_dir" ]]; then
  log "Extracting voices.tgz..."
  tar -xzf "$DEST/voices.tgz" -C "$DEST"
fi

log "Done. Verify:"
for p in "$DEST/config.json" "$voices_dir"; do
  log "  $p $( [[ -e "$p" ]] && echo OK || echo MISSING )"
done
log "=== All weights ready in $DEST ==="
