#!/usr/bin/env bash
# Resumable ModelScope download: aria2 (large) / curl (small).
# Usage: download_ms_repo.sh <model_id> <dest_dir>
# dest_dir should match ModelScope cache layout, e.g. $EVAL_MODELS_DIR/iic/SenseVoiceSmall
set -euo pipefail

MODEL="${1:?model_id required}"
DEST="${2:?dest_dir required}"
LOG="${3:-$(cd "$(dirname "$0")/.." && pwd)/.cache/logs/download_ms_${MODEL//\//_}.log}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091

MS_BASE="${MODELSCOPE_DOMAIN:-https://www.modelscope.cn}"
LARGE_THRESHOLD="${LARGE_THRESHOLD:-10485760}"
USE_ARIA2="${USE_ARIA2:-1}"
ARIA2_X="${ARIA2_X:-16}"
ARIA2_S="${ARIA2_S:-16}"

mkdir -p "$DEST" "$(dirname "$LOG")"

log() { echo "[$(date '+%H:%M:%S')] [$MODEL] $*" | tee -a "$LOG"; }

curl_proxy_args=()
aria2_proxy_args=()
if [[ -n "${https_proxy:-}" ]]; then
  curl_proxy_args=(-x "$https_proxy")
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

download_one() {
  local relpath="$1" expected="$2"
  local out="$DEST/$relpath"
  mkdir -p "$(dirname "$out")"
  if file_complete "$out" "$expected"; then
    log "skip $relpath"
    return 0
  fi
  local url="$MS_BASE/models/$MODEL/resolve/master/$relpath"
  local use_aria2=0
  local partial=0
  [[ -f "$out" ]] && partial=$(stat -c%s "$out" 2>/dev/null || echo 0)
  if [[ "$USE_ARIA2" == "1" ]] && command -v aria2c >/dev/null && [[ "$expected" -ge "$LARGE_THRESHOLD" ]]; then
    use_aria2=1
  fi
  log "get $relpath ($expected bytes, partial=$partial) via $([ "$use_aria2" -eq 1 ] && echo aria2 || echo curl)"
  if [[ "$use_aria2" -eq 1 ]]; then
    aria2c "${aria2_proxy_args[@]}" -x "$ARIA2_X" -s "$ARIA2_S" -k 1M -c \
      --max-tries=8 --retry-wait=5 --timeout=120 --summary-interval=30 \
      --console-log-level=notice --file-allocation=none \
      -d "$(dirname "$out")" -o "$(basename "$out")" "$url" >>"$LOG" 2>&1
  else
    curl "${curl_proxy_args[@]}" -L -C - --retry 8 --retry-delay 5 \
      --connect-timeout 30 -o "$out" "$url" >>"$LOG" 2>&1
  fi
  file_complete "$out" "$expected" || { log "FAIL $relpath"; return 1; }
}

log "=== download $MODEL -> $DEST (ms=$MS_BASE) ==="

mapfile -t entries < <(
  MODEL="$MODEL" MS_BASE="$MS_BASE" python3 - <<'PY'
import json, os, urllib.parse, urllib.request

model = os.environ["MODEL"]
base = os.environ["MS_BASE"]

def walk(root=""):
    q = f"?Revision=master"
    if root:
        q += "&Root=" + urllib.parse.quote(root, safe="")
    url = f"{base}/api/v1/models/{model}/repo/files{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "fd-benchmark"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    files = data.get("Data", {}).get("Files", [])
    for item in files:
        typ = item.get("Type")
        path = item.get("Path") or item.get("Name")
        if typ == "tree":
            yield from walk(path)
        elif typ == "blob":
            print(f"{path}\t{int(item.get('Size') or 0)}")

for line in walk():
    print(line)
PY
)

fail=0
for entry in "${entries[@]}"; do
  relpath="${entry%%$'\t'*}"
  expected="${entry##*$'\t'}"
  download_one "$relpath" "$expected" || fail=$((fail + 1))
done

[[ "$fail" -eq 0 ]] || exit 1
log "=== complete ==="
