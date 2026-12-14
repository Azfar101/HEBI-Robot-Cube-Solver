@echo off
setlocal
cd /d "%~dp0"
set OMNI_KIT_ACCEPT_EULA=YES
echo ============================================================================
echo Launching HEBI A-2085-05G in NVIDIA Isaac Sim 6.2 (Remote Ubuntu Bridge)...
echo Make sure the encrypted SSH tunnel (127.0.0.1:8765) is running!
echo ============================================================================
call "%~dp0launch_hebi_isaac.bat" --remote-host 127.0.0.1 --real-camera %*
endlocal
