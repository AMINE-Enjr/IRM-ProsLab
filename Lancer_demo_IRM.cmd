@echo off
setlocal
cd /d "%~dp0"
set "OMP_NUM_THREADS=2"
python -m streamlit run demo_irm.py --server.address=127.0.0.1 --browser.gatherUsageStats=false --server.fileWatcherType=none
if errorlevel 1 pause
