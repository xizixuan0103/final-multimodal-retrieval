@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
where python >nul 2>nul
if errorlevel 1 goto failed
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import fastapi,uvicorn,numpy,PIL,matplotlib,multipart" >nul 2>&1
if errorlevel 1 (
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
"%PY%" launch.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. Check Python, dependencies and openclip.npz.
pause
exit /b 1
