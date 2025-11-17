#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ ! -x ".venv/bin/python" ]; then
  echo "❌ Virtualenv missing. Run ./bootstrap.sh first."
  exit 1
fi

source ".venv/bin/activate"

REFRESH="${REFRESH:-0}"
FAST_REFRESH="${FAST_REFRESH:-1}"

needs_training=0
if ! ls artifacts/model-*.joblib >/dev/null 2>&1; then
  needs_training=1
fi

if [ "${REFRESH}" = "1" ]; then
  needs_training=1
fi

if [ "${needs_training}" = "1" ]; then
  if [ "${FAST_REFRESH}" = "1" ]; then
    echo "▶ Refreshing model artifacts (fast mode)..."
    FAST=1 python main.py --fast
  else
    echo "▶ Refreshing model artifacts (full mode)..."
    FAST=0 python main.py --full
  fi
else
  echo "▶ Using existing artifacts in artifacts/"
fi

ADDRESS="${STREAMLIT_ADDRESS:-0.0.0.0}"
PORT="${STREAMLIT_PORT:-8501}"
echo "▶ Launching Streamlit on http://${ADDRESS}:${PORT}"
exec streamlit run app.py --server.address "${ADDRESS}" --server.port "${PORT}" "$@"
