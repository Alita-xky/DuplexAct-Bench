#!/usr/bin/env bash
# Batch-record Nemotron VoiceChat trials from a list file (one trial JSON path per line).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/.cache/logs"
mkdir -p "$LOGDIR"
LIST="${1:?list file}"
TAG="${2:-nemotron_list}"
PROGRESS="$LOGDIR/batch_${TAG}.progress.json"
LOG="$LOGDIR/batch_${TAG}.log"
CFG="$ROOT/configs/nemotron_voicechat.yaml"
total=$(grep -cve '^\s*$' "$LIST" || true)
done=0; ok=0; fail=0; start=$(date +%s); last=""
write_progress() {
  local status="$1"
  python3 - "$PROGRESS" "$done" "$total" "$ok" "$fail" "$last" "$status" "$start" <<'PY'
import json,sys,time
path,done,total,ok,fail,last,status,start=sys.argv[1:9]
json.dump(
    {
        "done": int(done),
        "total": int(total),
        "ok": int(ok),
        "fail": int(fail),
        "last": last,
        "last_status": status,
        "elapsed_s": round(time.time() - float(start), 1),
    },
    open(path, "w"),
    indent=2,
)
PY
}
echo "==== ${TAG} $(date '+%F %T') n=$total ====" | tee -a "$LOG"
while IFS= read -r trial; do
  [[ -z "${trial// }" ]] && continue
  done=$((done+1)); last=${trial#"$ROOT/"}
  echo "[$done/$total] attempt1 $last" | tee -a "$LOG"
  write_progress "running attempt1"
  if bash "$ROOT/scripts/run_with_nemotron_voicechat.sh" "$CFG" "$trial" >>"$LOG" 2>&1; then
    ok=$((ok+1)); st=ok
  else
    echo "[$done/$total] attempt2 $last" | tee -a "$LOG"
    write_progress "running attempt2"
    if bash "$ROOT/scripts/run_with_nemotron_voicechat.sh" "$CFG" "$trial" >>"$LOG" 2>&1; then
      ok=$((ok+1)); st=ok
    else
      fail=$((fail+1)); st=fail; echo "FAIL $last" | tee -a "$LOG"
    fi
  fi
  write_progress "$st"
done < "$LIST"
echo "==== done ok=$ok fail=$fail $(date '+%F %T') ====" | tee -a "$LOG"
