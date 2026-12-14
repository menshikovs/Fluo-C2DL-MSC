@echo off
REM Cell ROI: segmentation and tracking of Fluo-C2DL-MSC sequence 02.
REM Prerequisites: Windows x64, Python 3.12 on PATH, packages from requirements.txt, NVIDIA GPU recommended.
cd /d "%~dp0"
python inference.py --input "..\Fluo-C2DL-MSC\02" --output "..\Fluo-C2DL-MSC\02_RES"
exit /b %ERRORLEVEL%
