#!/usr/bin/env bash
# Run record (+ optional score) for one trial via Qwen Omni Realtime (DashScope).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/activate_env.sh"

ENV_LOCAL="$ROOT/configs/qwen_omni_realtime.env.local"
if [[ -f "$ENV_LOCAL" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_LOCAL"
fi

CONFIG="${1:?config yaml required}"
TRIAL="${2:?trial json required}"
SCORE_ONLY="${3:-}"

ARGS=(--config "$CONFIG" --trial "$TRIAL")
if [[ "$SCORE_ONLY" == "--score-only" ]]; then
  ARGS+=(--score-only)
else
  ARGS+=(--record-only)
fi

"$FD_BENCH_ENV/bin/python" -m fd_benchmark.cli "${ARGS[@]}"
