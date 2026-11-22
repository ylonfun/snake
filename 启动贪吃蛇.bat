@echo off
chcp 65001 >nul
cd /d %~dp0
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" launcher.py
if errorlevel 1 (
  echo.
  echo 启动失败：请确认已安装 Python 3.10+，并在本目录执行 pip install -r requirements.txt
  pause
)
