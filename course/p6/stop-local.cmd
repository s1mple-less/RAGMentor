@echo off
rem [P6] 请求默认端口的本地演示退出，由启动脚本负责释放它创建的模型进程。
setlocal
cd /d "%~dp0..\.."
set "PY=..\RAGAssets\runtime\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 course\p6\local.py --stop
