#!/usr/bin/env bash
# Rerun VITA trials from a list (force re-record).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/.cache/logs"
mkdir -p "$LOGDIR"
LIST="${1:?list file}"
TAG="${2:-vita_silent_rerun}"
DELAY_S="${3:-8}"
PROGRESS="$LOGDIR/batch_${TAG}.progress.json"
LOG="$LOGDIR/batch_${TAG}.log"
OUT="$LOGDIR/batch_${TAG}.out"
CFG="$ROOT/configs/vita.yaml"
# After this many consecutive silent fails, bounce the VITA server (TTS hang).
MAX_CONSEC_SILENT="${VITA_MAX_CONSEC_SILENT:-3}"

wait_vita_ready() {
  local i
  for i in $(seq 1 180); do
    local status
    status=$(curl -sk --max-time 2 "https://127.0.0.1:${VITA_PORT:-8082}/health" 2>/dev/null || true)
    if echo "$status" | grep -q '"workers_ready":true'; then
      echo "VITA ready: $status"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: VITA not ready after waiting"
  return 1
}

restart_vita() {
  echo "INFO: restarting VITA server (gpus=${VITA_GPUS:-2,4})..." | tee -a "$OUT"
  bash "$ROOT/scripts/stop_vita_server.sh" >>"$LOG" 2>&1 || true
  sleep 2
  # orphan workers often keep VRAM after stop
  pkill -9 -f 'web_demo.server' 2>/dev/null || true
  sleep 2
  for p in $(nvidia-smi -i "${VITA_GPUS:-2,4}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
    [[ -z "$p" || "$p" == "pid" ]] && continue
    cmd=$(ps -p "$p" -o args= 2>/dev/null || true)
    if echo "$cmd" | grep -qE 'vita_demo|web_demo'; then
      kill -9 "$p" 2>/dev/null || true
    fi
  done
  sleep 2
  export VITA_GPUS="${VITA_GPUS:-2,4}"
  bash "$ROOT/scripts/start_vita_server.sh" >>"$LOG" 2>&1
  wait_vita_ready || return 1
}

total=$(grep -cve '^\s*$' "$LIST" || true)
done=0; ok=0; fail=0; start=$(date +%s); last=""; consec_silent=0
write_progress() {
  local status="$1"
  python3 - "$PROGRESS" "$done" "$total" "$ok" "$fail" "$last" "$status" "$start" <<'PY'
import json,sys,time
path,done,total,ok,fail,last,status,start=sys.argv[1:9]
json.dump({
  "done": int(done),
  "total": int(total),
  "ok": int(ok),
  "fail": int(fail),
  "last": last,
  "last_status": status,
  "elapsed_s": round(time.time()-float(start), 1),
}, open(path, "w"), indent=2)
PY
}

source "$ROOT/configs/paths.env"

# Treat near-silent agent_output as failure so we retry instead of keeping empty tracks.
agent_has_audio() {
  local trial="$1"
  python3 - "$ROOT" "$trial" <<'PY'
import json, sys, wave, audioop
from pathlib import Path
root = Path(sys.argv[1]).resolve()
trial = Path(sys.argv[2]).resolve()
parts = trial.parts
try:
    di = parts.index("data")
    while di < len(parts) - 3 and parts[di + 3] != "trials":
        di = parts.index("data", di + 1)
    scen, split = parts[di + 1], parts[di + 2]
except Exception:
    raise SystemExit(1)
meta = json.loads(trial.read_text())
tid = str(meta.get("trial_id") or trial.stem)
lang = str(meta.get("language") or "zh").lower().split("-")[0]
name = tid if lang == "zh" or tid.endswith(f"_{lang}") else f"{tid}_{lang}"
candidates = [
    root / "results" / "vita" / scen / split / name / "agent_output.wav",
    root / "results" / "vita" / scen / split / trial.stem / "agent_output.wav",
]
wav = next((p for p in candidates if p.exists()), None)
if wav is None:
    raise SystemExit(1)
with wave.open(str(wav), "rb") as w:
    frames = w.readframes(w.getnframes())
    width = w.getsampwidth()
if not frames:
    raise SystemExit(1)
peak = audioop.max(frames, width)
raise SystemExit(0 if peak >= 50 else 1)
PY
}

run_one() {
  local trial="$1"
  bash "$ROOT/scripts/run_with_vita.sh" "$CFG" "$trial" >>"$LOG" 2>&1 || return 1
  if agent_has_audio "$trial"; then
    return 0
  fi
  # silence is a valid model outcome (e.g. Active Silence) and is kept. A silent
  # trial is re-recorded only when the server is unhealthy (the TTS hang this check was for);
  # before, every silent trial was re-run, which no other system had.
  local h
  h=$(curl -sk --max-time 2 "https://127.0.0.1:${VITA_PORT:-8082}/health" 2>/dev/null || echo '')
  if echo "$h" | grep -q '"workers_ready":true'; then
    echo "NOTE silent agent_output kept for $trial" | tee -a "$OUT"
    return 0
  fi
  echo "WARN silent agent_output with unhealthy server for $trial" | tee -a "$OUT"
  return 1
}

wait_slot_free() {
  local _i
  for _i in $(seq 1 30); do
    local health
    health=$(curl -sk --max-time 2 "https://127.0.0.1:${VITA_PORT:-8082}/health" 2>/dev/null || echo '')
    if echo "$health" | grep -q '"connected_users":0'; then
      return 0
    fi
    sleep 1
  done
}

{
  echo "==== ${TAG} $(date '+%F %T') n=$total delay=${DELAY_S}s ===="
  wait_vita_ready || exit 1
} | tee -a "$OUT"

while IFS= read -r trial; do
  [[ -z "${trial// }" ]] && continue
  # VITA cannot take profile; skip all pre_session trials.
  if [[ "$trial" == *"/pre_session/"* || "$trial" == *"/pre_session_"* || "$trial" == *"_pre_session/"* ]]; then
    echo "SKIP pre_session $trial" | tee -a "$OUT"
    continue
  fi
  done=$((done+1)); last=${trial#"$ROOT/"}
  echo "[$done/$total] attempt1 $last" | tee -a "$OUT"
  write_progress "running attempt1"
  if run_one "$trial"; then
    ok=$((ok+1)); st=ok; consec_silent=0
  else
    echo "[$done/$total] attempt2 $last" | tee -a "$OUT"
    write_progress "running attempt2"
    sleep 3
    if run_one "$trial"; then
      ok=$((ok+1)); st=ok; consec_silent=0
    else
      fail=$((fail+1)); st=fail
      echo "FAIL $last" | tee -a "$OUT"
      # count only silent-style fails (both attempts warned or no audio)
      if ! agent_has_audio "$trial"; then
        consec_silent=$((consec_silent+1))
      else
        consec_silent=0
      fi
    fi
  fi
  write_progress "$st"

  health=$(curl -sk --max-time 2 "https://127.0.0.1:${VITA_PORT:-8082}/health" 2>/dev/null || echo '')
  if ! echo "$health" | grep -q '"workers_ready":true'; then
    echo "WARN: VITA health bad after $last: $health — restarting" | tee -a "$OUT"
    restart_vita || echo "ERROR: VITA restart failed" | tee -a "$OUT"
    consec_silent=0
  elif [[ "$consec_silent" -ge "$MAX_CONSEC_SILENT" ]]; then
    echo "WARN: $consec_silent consecutive silent fails — restarting VITA" | tee -a "$OUT"
    restart_vita || echo "ERROR: VITA restart failed" | tee -a "$OUT"
    consec_silent=0
  fi

  wait_slot_free
  sleep "$DELAY_S"
done < "$LIST"

echo "==== done ok=$ok fail=$fail $(date '+%F %T') ====" | tee -a "$OUT"
write_progress "finished"
