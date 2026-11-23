@echo off
chcp 65001 >nul
cd /d %~dp0
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" demo_pursuit.py %*
if errorlevel 1 pause
