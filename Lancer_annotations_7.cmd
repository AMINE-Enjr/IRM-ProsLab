@echo off
cd /d "%~dp0"
set "MPLBACKEND=TkAgg"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m src.annotation_sept
) else (
  python -m src.annotation_sept
)
if errorlevel 1 pause
