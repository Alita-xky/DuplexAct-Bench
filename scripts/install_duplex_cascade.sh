#!/usr/bin/env bash
# Install DuplexCascade Python env and Kyutai moshi-server (Rust).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
if [[ ! -f "$CONDA_SH" ]]; then
  echo "ERROR: conda not found at $CONDA_SH"
  exit 1
fi
# shellcheck disable=SC1091
source "$CONDA_SH"

if [[ ! -d "$DUPLEX_CASCADE_ROOT" ]]; then
  echo "ERROR: clone DuplexCascade first: git clone https://github.com/sbintuitions/DuplexCascade.git $DUPLEX_CASCADE_ROOT"
  exit 1
fi
if [[ ! -d "$DUPLEX_CASCADE_DSM_ROOT" ]]; then
  git clone --depth 1 https://github.com/kyutai-labs/delayed-streams-modeling.git "$DUPLEX_CASCADE_DSM_ROOT"
fi

if [[ ! -x "$DUPLEX_CASCADE_ENV/bin/python" ]]; then
  echo "ERROR: DuplexCascade env missing: $DUPLEX_CASCADE_ENV"
  echo "Set DUPLEX_CASCADE_ENV to an env with torch+transformers (e.g. freeze-omni)."
  exit 1
fi
PIP="$DUPLEX_CASCADE_ENV/bin/pip"
PY="$DUPLEX_CASCADE_ENV/bin/python"
"$PIP" install --upgrade pip
# Only install DuplexCascade-specific extras; torch/transformers should already exist.
"$PIP" install msgpack 'websockets<14' peft huggingface_hub safetensors
"$PY" -c "import torch, transformers, msgpack, websockets, peft; print('DuplexCascade env OK', torch.__version__)"

# moshi-server needs Python libs on LD_LIBRARY_PATH for TTS Py module.
MOSHI_PY_DIR="${FD_BENCH_CACHE}/moshi-server-py"
mkdir -p "$MOSHI_PY_DIR"
cd "$MOSHI_PY_DIR"
if [[ ! -f pyproject.toml ]]; then
  wget -q -O pyproject.toml \
    "https://raw.githubusercontent.com/kyutai-labs/moshi/9837ca328d58deef5d7a4fe95a0fb49c902ec0ae/rust/moshi-server/pyproject.toml"
fi
if [[ ! -f uv.lock ]]; then
  wget -q -O uv.lock \
    "https://raw.githubusercontent.com/kyutai-labs/moshi/9837ca328d58deef5d7a4fe95a0fb49c902ec0ae/rust/moshi-server/uv.lock"
fi

if command -v uv >/dev/null 2>&1; then
  uv venv --clear .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv sync --locked 2>/dev/null || uv pip install huggingface_hub numpy torch moshi
else
  python -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -q huggingface_hub numpy torch moshi
fi

export LD_LIBRARY_PATH
LD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
export CXXFLAGS="-include cstdint"

if [[ ! -x "$MOSHI_SERVER_BIN" ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  fi
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
  echo "Building moshi-server (CUDA) — may take 10-20 min..."
  cargo install --features cuda moshi-server@0.6.4
fi

echo "DuplexCascade install complete."
echo "  Python env: $DUPLEX_CASCADE_ENV"
echo "  moshi-server: $MOSHI_SERVER_BIN"
