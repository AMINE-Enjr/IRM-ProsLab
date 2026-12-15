@echo off
cd /d "%~dp0"
set "MPLBACKEND=TkAgg"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m src.limites
) else (
  python -m src.limites
)
if errorlevel 1 pause
