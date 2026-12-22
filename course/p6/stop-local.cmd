@echo off
setlocal
cd /d "%~dp0..\.."
set "PY=..\RAGAssets\runtime\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 course\p6\local.py --stop
