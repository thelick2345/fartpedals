@echo off
rem はちみー Pedal 启动脚本（Windows）：自动建 venv、装依赖、开面板
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo -^> 建虚拟环境 .venv
  python -m venv .venv 2>nul || py -3 -m venv .venv
)

".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
".venv\Scripts\python.exe" -m pedals %*
