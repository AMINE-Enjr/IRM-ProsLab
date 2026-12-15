@echo off
cd /d "%~dp0"
set "MPLBACKEND=TkAgg"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m src.germes
) else (
  python -m src.germes
)
if errorlevel 1 pause
