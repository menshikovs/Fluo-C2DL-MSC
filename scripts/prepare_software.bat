@echo off
REM Create .venv (Python 3.12) and install Cell ROI with training, test and figure dependencies.
cd /d "%~dp0.."
if exist .venv\Scripts\python.exe goto check
set "PY=python"
py -3.12 -c "" >nul 2>&1 && set "PY=py -3.12"
%PY% -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" || goto wrong
%PY% -m venv .venv || exit /b 1
:check
.venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" || goto wrong
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt || exit /b 1
.venv\Scripts\python.exe -m pip install --no-deps -e . || exit /b 1
exit /b 0
:wrong
echo ERROR: Python 3.12 is required (install it, or delete a .venv made with another version). 1>&2
exit /b 1
