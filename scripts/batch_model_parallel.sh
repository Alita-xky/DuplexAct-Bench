#!/usr/bin/env bash
# Parallel batch: split a trial list across N workers.
# Usage: batch_model_parallel.sh <run_script> <config> <list> <tag> [workers]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/.cache/logs"
mkdir -p "$LOGDIR" "$ROOT/.cache/parallel"
RUN_SH="${1:?run script}"
CFG="${2:?config}"
LIST="${3:?list file}"
TAG="${4:?tag}"
WORKERS="${5:-6}"

mapfile -t ALL < <(grep -ve '^\s*$' "$LIST" || true)
total=${#ALL[@]}
if [[ "$total" -eq 0 ]]; then
  echo "empty list: $LIST"
  exit 1
fi
if [[ "$WORKERS" -gt "$total" ]]; then
  WORKERS=$total
fi

SPLIT_DIR="$ROOT/.cache/parallel/${TAG}"
rm -rf "$SPLIT_DIR"
mkdir -p "$SPLIT_DIR"
echo "==== ${TAG} parallel workers=$WORKERS n=$total $(date '+%F %T') ====" \
  | tee "$LOGDIR/batch_${TAG}.nohup.out"

for ((i=0; i<WORKERS; i++)); do
  : > "$SPLIT_DIR/w${i}.txt"
done
for ((i=0; i<total; i++)); do
  w=$((i % WORKERS))
  echo "${ALL[$i]}" >> "$SPLIT_DIR/w${w}.txt"
done

PIDS=()
for ((i=0; i<WORKERS; i++)); do
  n_w=$(grep -cve '^\s*$' "$SPLIT_DIR/w${i}.txt" || true)
  echo "worker$i n=$n_w" | tee -a "$LOGDIR/batch_${TAG}.nohup.out"
  nohup bash "$ROOT/scripts/batch_model_from_list.sh" \
    "$RUN_SH" "$CFG" "$SPLIT_DIR/w${i}.txt" "${TAG}_w${i}" \
    > "$LOGDIR/batch_${TAG}_w${i}.nohup.out" 2>&1 &
  PIDS+=($!)
done

printf '%s\n' "${PIDS[@]}" > "$SPLIT_DIR/pids.txt"
echo "split_dir=$SPLIT_DIR"
echo "pids=${PIDS[*]}"

nohup "$ROOT/scripts/activate_env.sh" >/dev/null 2>&1 || true
nohup python3 -u - "$SPLIT_DIR" "$LOGDIR" "$TAG" "$WORKERS" "$total" <<'PY' \
  > "$LOGDIR/batch_${TAG}_aggregator.nohup.out" 2>&1 &
import json, time, sys
from pathlib import Path

split_dir, logdir, tag, workers, total = sys.argv[1:6]
workers = int(workers)
total = int(total)
start = time.time()
pids = [int(x) for x in Path(split_dir, "pids.txt").read_text().split() if x.strip()]
progress_path = Path(logdir) / f"batch_{tag}.progress.json"
main_log = Path(logdir) / f"batch_{tag}.nohup.out"

def alive_count():
    n = 0
    for pid in pids:
        try:
            Path(f"/proc/{pid}").stat()
            n += 1
        except FileNotFoundError:
            pass
    return n

while True:
    done = ok = fail = 0
    last = ""
    status = "running"
    for i in range(workers):
        pf = Path(logdir) / f"batch_{tag}_w{i}.progress.json"
        if not pf.is_file():
            continue
        try:
            d = json.loads(pf.read_text())
        except Exception:
            continue
        done += int(d.get("done", 0))
        ok += int(d.get("ok", 0))
        fail += int(d.get("fail", 0))
        last = d.get("last") or last
        status = d.get("last_status") or status
    alive = alive_count()
    progress_path.write_text(
        json.dumps(
            {
                "done": done,
                "total": total,
                "ok": ok,
                "fail": fail,
                "last": last,
                "last_status": status,
                "elapsed_s": round(time.time() - start, 1),
                "workers_alive": alive,
                "workers": workers,
                "parallel": True,
            },
            indent=2,
        )
        + "\n"
    )
    if alive == 0:
        msg = f"==== done ok={ok} fail={fail} done={done}/{total} {time.strftime('%F %T')} ====\n"
        with main_log.open("a") as f:
            f.write(msg)
        print(msg.strip(), flush=True)
        break
    time.sleep(15)
PY
echo "aggregator launched"
