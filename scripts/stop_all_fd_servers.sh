#!/usr/bin/env bash
# Stop Moshi + Freeze-Omni + PersonaPlex + MiniCPM-o inference servers.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
bash "$ROOT/scripts/stop_moshi_server.sh"
bash "$ROOT/scripts/stop_freeze_omni_server.sh"
bash "$ROOT/scripts/stop_personaplex_server.sh"
bash "$ROOT/scripts/stop_minicpm_o_server.sh"
bash "$ROOT/scripts/stop_vita_server.sh"
bash "$ROOT/scripts/stop_raon_server.sh"
bash "$ROOT/scripts/stop_duplex_cascade_server.sh"
echo "All FD inference servers stopped."
