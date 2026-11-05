@echo off
setlocal
cd /d "%~dp0"
set OMNI_KIT_ACCEPT_EULA=YES
echo ============================================================================
echo Cleaning up any previous background Isaac Sim sessions...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | Where-Object { $_.CommandLine -like '*run_simulation.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
echo Launching HEBI Robotics A-2085-05G (5-DoF) in NVIDIA Isaac Sim 6.2...
echo ============================================================================
".venv\Scripts\python.exe" -u run_simulation.py %*
endlocal
