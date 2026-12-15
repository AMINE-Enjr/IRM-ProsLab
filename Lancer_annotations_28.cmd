@echo off
cd /d "%~dp0"
set "MPLBACKEND=TkAgg"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m src.annotations
) else (
  python -m src.annotations
)
if errorlevel 1 pause
