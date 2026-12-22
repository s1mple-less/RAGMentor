@echo off
rem [P6] 从仓库根目录启动问答。优先使用项目虚拟环境运行实时模型，缺少环境时启动预览。
setlocal
cd /d "%~dp0..\.."
set "PY=..\RAGAssets\runtime\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Local environment missing. See course\p6\DEPLOY.md. Starting preview only.
  python -X utf8 course\p6\local.py
) else (
  "%PY%" -X utf8 course\p6\local.py --live
)
if errorlevel 1 pause
