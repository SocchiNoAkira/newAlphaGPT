#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${1:-8501}"

if [ -x "$SCRIPT_DIR/.venv/bin/streamlit" ]; then
  STREAMLIT_BIN="$SCRIPT_DIR/.venv/bin/streamlit"
elif [ -x "$HOME/.venvs/newAlphaGPT/bin/streamlit" ]; then
  STREAMLIT_BIN="$HOME/.venvs/newAlphaGPT/bin/streamlit"
else
  echo "[错误] 未找到 Python 虚拟环境，请先安装 requirements.txt。" >&2
  echo "示例：python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

exec "$STREAMLIT_BIN" run core_platform/dashboard/app.py --server.port "$PORT"
