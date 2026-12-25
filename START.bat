@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv || goto error
)
if not exist ".venv\folio-beta-ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
  echo ready>".venv\folio-beta-ready"
)
".venv\Scripts\python.exe" -m backend.launch || goto error
exit /b 0
:error
echo Check Python 3.13 and your internet connection for the first installation.
pause
exit /b 1
