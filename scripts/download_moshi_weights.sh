#!/usr/bin/env bash
# Resumable Moshi weights: multi-mirror fallback + aria2 multi-connection (or curl).
#
# Env:
#   FD_DOWNLOAD_MIRRORS  space-separated mirror bases (default: hf-mirror huggingface)
#   USE_ARIA2=1          aria2 for files >= 10MB (default 1)
#   ARIA2_X / ARIA2_S    connections per file (default 16)
#   FD_MIRROR_PROBE=1    pick fastest mirror per large file (optional)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

REPO="${MOSHI_HF_REPO:-kyutai/moshiko-pytorch-q8}"
DEST="${MOSHI_MODEL_DIR:-$FD_BENCH_CACHE/models/moshiko-pytorch-q8}"
LOG="${FD_BENCH_CACHE}/logs/download_weights.log"
LARGE_THRESHOLD="${LARGE_THRESHOLD:-10485760}"  # 10MB
USE_ARIA2="${USE_ARIA2:-1}"
ARIA2_X="${ARIA2_X:-16}"
ARIA2_S="${ARIA2_S:-16}"

mkdir -p "$DEST" "$(dirname "$LOG")"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

# Mirror bases (no trailing slash). huggingface needs academic proxy on AutoDL.
if [[ -n "${FD_DOWNLOAD_MIRRORS:-}" ]]; then
  read -r -a MIRRORS <<<"$FD_DOWNLOAD_MIRRORS"
else
  MIRRORS=(
    "https://hf-mirror.com"
    "https://huggingface.co"
  )
fi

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
  # Allow 0.1% slack for CDN size drift
  [[ "$size" -ge $((expected * 999 / 1000)) ]]
}

resolve_url() {
  local mirror="$1" relpath="$2"
  printf '%s/%s/resolve/main/%s' "$mirror" "$REPO" "$relpath"
}

probe_mirror_speed() {
  local mirror="$1" relpath="$2"
  local url probe_bytes speed
  url=$(resolve_url "$mirror" "$relpath")
  probe_bytes=524288
  speed=$(curl "${curl_proxy_args[@]}" -L -r "0-$((probe_bytes - 1))" -o /dev/null -s -m 25 -w '%{speed_download}' "$url" 2>/dev/null || echo 0)
  printf '%.0f' "${speed:-0}" 2>/dev/null || echo 0
}

pick_mirror() {
  local relpath="$1" expected="$2"
  if [[ "${FD_MIRROR_PROBE:-0}" != "1" ]] || [[ "$expected" -lt "$LARGE_THRESHOLD" ]]; then
    echo "${MIRRORS[0]}"
    return 0
  fi
  local best="${MIRRORS[0]}" best_speed=0 speed mirror
  log "probe mirrors for $relpath ..."
  for mirror in "${MIRRORS[@]}"; do
    speed=$(probe_mirror_speed "$mirror" "$relpath")
    log "  $mirror -> ${speed} B/s (sample)"
    if [[ "${speed:-0}" -gt "$best_speed" ]]; then
      best_speed=$speed
      best=$mirror
    fi
  done
  log "  selected: $best (${best_speed} B/s)"
  echo "$best"
}

download_with_aria2() {
  local url="$1" out="$2"
  local dir file
  dir=$(dirname "$out")
  file=$(basename "$out")
  mkdir -p "$dir"
  log "  aria2 -x$ARIA2_X -s$ARIA2_S $url"
  aria2c "${aria2_proxy_args[@]}" \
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
  log "  curl -C - $url"
  curl "${curl_proxy_args[@]}" -L -C - --retry 8 --retry-delay 5 \
    --connect-timeout 30 -o "$out" "$url" 2>&1 | tee -a "$LOG"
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

  local use_aria2=0
  local partial=0
  if [[ -f "$out" ]]; then
    partial=$(stat -c%s "$out" 2>/dev/null || echo 0)
  fi
  # aria2 -c only resumes its own .aria2 control file; curl partial must use curl -C -
  if [[ "$USE_ARIA2" == "1" ]] && command -v aria2c >/dev/null && [[ "$expected" -ge "$LARGE_THRESHOLD" ]]; then
    if [[ "$partial" -eq 0 ]] || [[ -f "${out}.aria2" ]]; then
      use_aria2=1
    else
      log "  partial from curl ($partial bytes) -> continue with curl, not aria2"
    fi
  fi

  local mirror url ok=1
  if [[ "${FD_MIRROR_PROBE:-0}" == "1" ]] && [[ "$expected" -ge "$LARGE_THRESHOLD" ]]; then
    mirror=$(pick_mirror "$relpath" "$expected")
    url=$(resolve_url "$mirror" "$relpath")
    if [[ "$use_aria2" -eq 1 ]]; then
      download_with_aria2 "$url" "$out" || ok=0
    else
      download_with_curl "$url" "$out" || ok=0
    fi
    if file_complete "$out" "$expected"; then
      log "done: $relpath via $mirror"
      return 0
    fi
    ok=0
    log "WARN: $mirror incomplete, trying other mirrors..."
  fi

  for mirror in "${MIRRORS[@]}"; do
    url=$(resolve_url "$mirror" "$relpath")
    log "try mirror: $mirror"
    if [[ "$use_aria2" -eq 1 ]]; then
      download_with_aria2 "$url" "$out" || true
    else
      download_with_curl "$url" "$out" || true
    fi
    if file_complete "$out" "$expected"; then
      log "done: $relpath via $mirror"
      return 0
    fi
    log "WARN: incomplete on $mirror ($(stat -c%s "$out" 2>/dev/null || echo 0) / $expected)"
  done

  log "FAIL: $relpath — re-run to resume: bash scripts/download_moshi_weights.sh"
  return 1
}

fetch_file_list() {
  local mirror="$1"
  REPO="$REPO" MIRROR="$mirror" python3 - <<'PY'
import json, os, sys, urllib.request
repo = os.environ["REPO"]
mirror = os.environ["MIRROR"]
url = f"{mirror}/api/models/{repo}/tree/main"
req = urllib.request.Request(url, headers={"User-Agent": "fd-benchmark"})
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        tree = json.load(r)
except Exception as e:
    sys.exit(1)
for item in tree:
    if item.get("type") != "file":
        continue
    path = item["path"]
    size = int(item.get("size") or 0)
    print(f"{path}\t{size}")
PY
}

log "=== Moshi weights: $REPO -> $DEST ==="
log "mirrors: ${MIRRORS[*]} | aria2=$USE_ARIA2 x=$ARIA2_X s=$ARIA2_S | turbo=${FD_BENCH_NETWORK_TURBO:-0}"

entries=()
for mirror in "${MIRRORS[@]}"; do
  if mapfile -t entries < <(fetch_file_list "$mirror" 2>/dev/null) && [[ ${#entries[@]} -gt 0 ]]; then
    log "file list from API: $mirror (${#entries[@]} files)"
    break
  fi
  log "WARN: API failed on $mirror"
done

if [[ ${#entries[@]} -eq 0 ]]; then
  log "ERROR: cannot fetch file list from any mirror"
  exit 1
fi

fail=0
for entry in "${entries[@]}"; do
  relpath="${entry%%$'\t'*}"
  expected="${entry##*$'\t'}"
  download_one "$relpath" "$expected" || fail=$((fail + 1))
done

if [[ "$fail" -gt 0 ]]; then
  log "=== $fail file(s) incomplete ==="
  exit 1
fi

# Mark prefetch step when called from full prefetch flow
STAMP_DIR="$FD_BENCH_CACHE/stamps"
mkdir -p "$STAMP_DIR"
STAMP="$STAMP_DIR/step4_weights"
date >"$STAMP"
log "=== All weights ready in $DEST ==="
