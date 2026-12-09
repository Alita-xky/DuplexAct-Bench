#!/usr/bin/env bash
# Start DuplexCascade: Kyutai STT + TTS + LLM bridge.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_duplex_cascade_env.sh"

bash "$ROOT/scripts/stop_duplex_cascade_server.sh" || true
sleep 1

STT_PORT="${DUPLEX_CASCADE_STT_PORT:-31607}"
TTS_PORT="${DUPLEX_CASCADE_TTS_PORT:-31608}"
LLM_PORT="${DUPLEX_CASCADE_PORT:-8085}"
KYUTAI_GPU="${DUPLEX_CASCADE_KYUTAI_GPU:-0}"
LLM_GPU="${DUPLEX_CASCADE_LLM_GPU:-1}"
STT_CFG="${DUPLEX_CASCADE_CONFIG_DIR}/config-stt-en_fr-hf.toml"
TTS_CFG="${DUPLEX_CASCADE_CONFIG_DIR}/config-tts.toml"
MOSHI_BIN="${MOSHI_SERVER_BIN:-$HOME/.cargo/bin/moshi-server}"
MOSHI_PY_DIR="${FD_BENCH_CACHE}/moshi-server-py"

export HF_HOME="${HF_HOME:-$FD_BENCH_CACHE/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
# moshi-server (Rust) needs libopus — use package-only dir to avoid clobbering libc/libtinfo.
for _opus_dir in \
  "${CONDA_PKGS_DIR:-$HOME/miniconda3/pkgs}/libopus-1.6.1-h280c20c_0/lib" \
  "${CONDA_PKGS_DIR:-$HOME/miniconda3/pkgs}/libopus-1.6.1-h9f10d21_0/lib"
do
  if [[ -f "${_opus_dir}/libopus.so.0" ]]; then
    export LD_LIBRARY_PATH="${_opus_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    break
  fi
done
# moshi-server links system libpython3.12; uv venv pyvenv.cfg points at 3.12.8.
# Mixing them raises "No module named '_contextvars'". Pass Debian stdlib + venv
# site-packages ONLY to Kyutai workers — never export PYTHONHOME for the LLM.
MOSHI_SITE="$MOSHI_PY_DIR/.venv/lib/python3.12/site-packages"
if [[ -d "$MOSHI_PY_DIR/.venv/lib" ]]; then
  # shellcheck disable=SC2012
  pyver=$(ls "$MOSHI_PY_DIR/.venv/lib" | head -1)
  export LD_LIBRARY_PATH="${MOSHI_PY_DIR}/.venv/lib/${pyver}/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
fi

echo "Starting Kyutai STT (gpu=${KYUTAI_GPU} port=${STT_PORT})..."
CUDA_VISIBLE_DEVICES="$KYUTAI_GPU" nohup env -u VIRTUAL_ENV \
  PYTHONHOME=/usr PYTHONPATH="$MOSHI_SITE" \
  "$MOSHI_BIN" worker -p "$STT_PORT" --config "$STT_CFG" \
  >"${LOG_DIR}/duplex_cascade_stt.log" 2>&1 &
echo $! >"${LOG_DIR}/duplex_cascade_stt.pid"

echo "Starting Kyutai TTS (gpu=${KYUTAI_GPU} port=${TTS_PORT})..."
CUDA_VISIBLE_DEVICES="$KYUTAI_GPU" nohup env -u VIRTUAL_ENV \
  PYTHONHOME=/usr PYTHONPATH="$MOSHI_SITE" \
  "$MOSHI_BIN" worker -p "$TTS_PORT" --config "$TTS_CFG" \
  >"${LOG_DIR}/duplex_cascade_tts.log" 2>&1 &
echo $! >"${LOG_DIR}/duplex_cascade_tts.pid"

# wait for STT/TTS
for i in $(seq 1 120); do
  if ss -tlnp 2>/dev/null | rg -q ":${STT_PORT} " && ss -tlnp 2>/dev/null | rg -q ":${TTS_PORT} "; then
    echo "Kyutai STT/TTS ready."
    break
  fi
  sleep 2
  if [[ $i -eq 120 ]]; then
    echo "ERROR: Kyutai worker not ready"; exit 1
  fi
done

echo "Starting DuplexCascade LLM bridge (gpu=${LLM_GPU} port=${LLM_PORT})..."
unset PYTHONHOME
cd "$DUPLEX_CASCADE_ROOT"
# server.py has no --host; binds 0.0.0.0 by default. Prefer local HF snapshot when present.
HF_ARGS=()
if [[ -d "${DUPLEX_CASCADE_MODEL_DIR}" && -f "${DUPLEX_CASCADE_MODEL_DIR}/train_cfg.json" ]]; then
  # server always snapshot_downloads; ensure cache hit via HF_HOME
  :
fi
CUDA_VISIBLE_DEVICES="$LLM_GPU" nohup python server.py \
  --port "$LLM_PORT" \
  >"${LOG_DIR}/duplex_cascade_llm.log" 2>&1 &
echo $! >"${LOG_DIR}/duplex_cascade_llm.pid"

for i in $(seq 1 180); do
  if ss -tlnp 2>/dev/null | rg -q ":${LLM_PORT} "; then
    echo "DuplexCascade ready on ws://127.0.0.1:${LLM_PORT}/"
    exit 0
  fi
  sleep 2
done
echo "ERROR: DuplexCascade LLM not ready"; exit 1
