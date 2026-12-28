#!/usr/bin/env bash
# はちみー Pedal 启动脚本：自动建 venv、装依赖、开面板
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "→ 建虚拟环境 .venv"
  PY=python3
  command -v python3 >/dev/null 2>&1 || PY=python
  "$PY" -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt

exec .venv/bin/python -m pedals "$@"
