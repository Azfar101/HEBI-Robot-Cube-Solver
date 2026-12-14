---
name: ubuntu-remote-robot
description: >-
  Deploy, test, troubleshoot, and run the HEBI A-2085-05G + Intel RealSense D435
  remote WebSocket hardware bridge on the Ubuntu 20.04 lab laptop (kbyslab@192.168.50.127)
  over encrypted SSH from this Windows Isaac Sim PC. Use when deploying code to Ubuntu,
  running remote mock/hardware tests, scanning HEBI actuators, calibrating the remote
  RealSense camera, or troubleshooting Ubuntu SSH/Docker connectivity.
---

# Ubuntu Remote Robot Bridge Runbook

## Environment Facts
- **Windows PC (Brain):** Runs NVIDIA Isaac Sim 6.2 (`Python 3.12` in `.venv`, `websockets` installed) + RGB-D perception + Kociemba solver.
- **Ubuntu Lab Laptop (Spinal Cord):** `kbyslab@192.168.50.127` (check `ip -brief -4 addr` if DHCP IP changes after reboot), Ubuntu `20.04.6 LTS` (`x86_64`, host Python `3.8.10`, `glibc 2.31`, Docker group enabled, passwordless SSH key authorized from Windows `id_ed25519`).
- **Physical Camera:** Intel RealSense D435i (`ID 8086:0b3a`, `640×480 @ 30 fps`, factory `fx ≈ 604.9`). Only one process can claim the USB device at a time (never run `realsense-viewer` alongside `robot_agent.py` or it fails with `errno=16 Device or resource busy`).
- **Ubuntu Desktop GUI Session:** Logged-in desktop runs on **`DISPLAY=:1`** (`XAUTHORITY=/run/user/1000/gdm/Xauthority`, `DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus`; `:0` is GDM's login greeter — verify with `w -h`).
- **Why Docker (`ubuntu:22.04`) is required:** `hebi-py >= 2.16` wheels require `manylinux_2_35` (`glibc 2.35`) and modern `pyrealsense2` requires Python `>= 3.9`. Always run inside `hebi-robot-agent:latest` (`deploy/ubuntu/Dockerfile`).
- **Remote directory:** `~/HEBI-Robot-Cube-Solver` (isolated from all other lab files).

## 1. Sync Code & Rebuild Container
1. Edit files locally on Windows (`D:\HEBI Rubick Solver`) as the single source of truth.
2. Sync lightweight agent files to Ubuntu (~3 s):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/deploy_to_ubuntu.ps1
   ```
   *(Pass `-RemoteHost kbyslab@<new-ip>` if the laptop's Wi-Fi IP changed.)*
3. Rebuild the cached Docker image only when Python files or `requirements-agent.txt` changed (`config/` is volume-mounted live):
   ```powershell
   ssh -o BatchMode=yes kbyslab@192.168.50.127 "cd ~/HEBI-Robot-Cube-Solver && docker build -f deploy/ubuntu/Dockerfile -t hebi-robot-agent:latest ."
   ```

## 2. Verify Encrypted Cross-Room Wi-Fi Pipeline (No Hardware Needed)
Run the automated end-to-end verification (starts a `--mock` container bound to `127.0.0.1` on Ubuntu, opens an encrypted SSH tunnel, verifies scan, `SIM_TO_REAL` tracking, Wi-Fi link-timeout Soft E-Stop, `REAL_TO_SIM`, RGB-D streaming, and ArUco calibration, then cleans up):
```powershell
.\.venv\Scripts\python.exe scripts/test_remote_bridge.py --ssh-target kbyslab@192.168.50.127
```

## 3. Live Physical Robot & Camera Bring-Up
1. Verify hardware is visible on Ubuntu before starting the agent:
   ```powershell
   ssh -o BatchMode=yes kbyslab@192.168.50.127 "ip -brief -4 addr; lsusb | grep -i intel"
   ```
   Confirm an Ethernet (`en...`) link is up for the HEBI arm and Intel RealSense D435 appears on USB 3.
2. Start the real hardware agent + encrypted SSH tunnel (keep terminal open; `Ctrl+C` stops safely):
   ```powershell
   ssh -L 8765:127.0.0.1:8765 kbyslab@192.168.50.127 "~/HEBI-Robot-Cube-Solver/deploy/ubuntu/run_agent_docker.sh --host 127.0.0.1 --stream-fps 5"
   ```
3. From a second Windows PowerShell, scan actuators and calibrate RealSense extrinsics (using `assets/aruco_4x4_id0_50mm_300dpi.png` printed at 100% scale):
   ```powershell
   .\.venv\Scripts\python.exe run_simulation.py --scan-only --remote-host 127.0.0.1
   .\.venv\Scripts\python.exe run_simulation.py --calibrate-camera --remote-host 127.0.0.1 --save-calibration
   ```
4. Launch Isaac Sim 6.2 connected through the tunnel (**must be launched by the user** from Windows File Explorer or interactive PowerShell — do **not** launch interactive Isaac Sim GUI from the agent's `run_command` tool, which spawns hidden windows with `MainWindowHandle = 0`):
   ```powershell
   .\launch_hebi_remote.bat
   ```
   *(Wraps `.\launch_hebi_isaac.bat --remote-host 127.0.0.1 --real-camera`.)*
   Test **Connect Real Arm → `REAL_TO_SIM (Teach)`** first (confirm 1:1 joint mirroring and Gas Spring setting), then enable **`SIM_TO_REAL`**.
5. *(Optional)* Show a **simultaneous live RGB + Colorized Depth monitor** on the Ubuntu laptop screen (`DISPLAY=:1`) without USB conflict with Isaac Sim (binds strictly to `127.0.0.1:8766`, subscribes read-only to `ws://127.0.0.1:8765`):
   ```powershell
   ssh -o BatchMode=yes kbyslab@192.168.50.127 "docker rm -f hebi-live-viewer >/dev/null 2>&1 || true; docker run -d --rm --name hebi-live-viewer --net=host -v ~/HEBI-Robot-Cube-Solver/scripts:/app/scripts --entrypoint python3 hebi-robot-agent:latest /app/scripts/live_camera_web_viewer.py --ws-uri ws://127.0.0.1:8765 --http-port 8766 >/dev/null; sleep 1.5; DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus nohup google-chrome --new-window --app=http://127.0.0.1:8766 --window-size=1280,620 >/dev/null 2>&1 </dev/null &"
   ```
   And to open a visible live agent log terminal on Ubuntu (`DISPLAY=:1`):
   ```powershell
   ssh -o BatchMode=yes kbyslab@192.168.50.127 "DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus gnome-terminal -- docker logs -f hebi-live-agent"
   ```

## 4. PowerShell 5.1 SSH Quoting & CRLF Tip
When running multi-line or quoted bash scripts over `ssh` from Windows PowerShell 5.1, pipe via a single-quoted here-string **and strip `\r` on Ubuntu** (Windows PowerShell 5.1 emits CRLF `\r\n`, which otherwise corrupts bash variables and Docker container names):
```powershell
@'
echo "Running on $(hostname)"
'@ | ssh -o BatchMode=yes kbyslab@192.168.50.127 "tr -d '\r' | bash -s"
```
