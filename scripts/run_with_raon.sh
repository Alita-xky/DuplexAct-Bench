#!/usr/bin/env bash
# Run record (+ optional score) for one trial via Raon-SpeechChat adapter.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/activate_env.sh"

CONFIG="${1:?config yaml required}"
TRIAL="${2:?trial json required}"
SCORE_ONLY="${3:-}"

ARGS=(--config "$CONFIG" --trial "$TRIAL")
if [[ "$SCORE_ONLY" == "--score-only" ]]; then
  ARGS+=(--score-only)
else
  ARGS+=(--record-only)
fi

"$FD_BENCH_ENV/bin/pip" install -q 'websockets>=12.0' 2>/dev/null || true
"$FD_BENCH_ENV/bin/python" -m fd_benchmark.cli "${ARGS[@]}"
