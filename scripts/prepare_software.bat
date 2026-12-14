@echo off
REM Create .venv (Python 3.12) and install Cell ROI with training, test and figure dependencies.
cd /d "%~dp0.."
if not exist .venv python -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat
pip install -r requirements-dev.txt || exit /b 1
pip install --no-deps -e . || exit /b 1
