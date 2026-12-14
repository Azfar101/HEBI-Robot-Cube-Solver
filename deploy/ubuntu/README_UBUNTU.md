# Ubuntu Laptop Deployment Guide (HEBI A-2085-05G + RealSense D435i)

Because Ubuntu 20.04 ships with Python 3.8 and `glibc 2.31` (while `hebi-py >= 2.16` requires
`glibc 2.35` and modern `pyrealsense2` requires Python `>= 3.9`), everything runs inside one
lightweight isolated **Ubuntu 22.04 Docker container (`hebi-robot-agent:latest`, ~580 MB)**
without upgrading or modifying the lab laptop's host OS.

---

## 1. One-Time Laptop Setup

1. Clone this repository into your Home directory (or `git pull` if already cloned):
   ```bash
   git clone https://github.com/Azfar101/HEBI-Robot-Cube-Solver.git ~/HEBI-Robot-Cube-Solver
   cd ~/HEBI-Robot-Cube-Solver
   chmod +x deploy/ubuntu/run_real_solver.sh deploy/ubuntu/run_agent_docker.sh
   ```
2. Configure the HEBI Ethernet port so it never steals Wi-Fi internet:
   - Open Ubuntu **Settings → Network → Wired (Ethernet)** → gear icon → **IPv4**:
     - If connected **directly** to the HEBI arm (no DHCP router on the robot side): select **`Link-Local Only`**.
     - If connected through a small **DHCP router/switch**: keep DHCP and check **"Use this connection only for resources on its own network"**.

---

## Mode A (Recommended): Standalone Real-Robot Solver Directly on Ubuntu

Runs the entire 100 Hz HEBI controller, RealSense D435i 6D pose + 54-sticker vision scanner,
`kociemba` solver, and a local **Chrome Control Center (`http://127.0.0.1:8766`)** directly on
the Ubuntu laptop — **zero Wi-Fi, zero Tailscale, zero Isaac Sim required!**

### Dry-Run Without Hardware (`--mock`)
```bash
./deploy/ubuntu/run_real_solver.sh --build --mock
```

### Live Real Robot + RealSense D435i
1. Plug the **HEBI A-2085-05G Ethernet** cable into the laptop (`24–48 V DC` power ON, green pulsing LEDs).
2. Plug the **Intel RealSense D435i** into a **USB 3** port (`lsusb | grep -i intel`).
3. Launch the solver & Chrome Control Center:
   ```bash
   ./deploy/ubuntu/run_real_solver.sh
   ```
   *(Pass `--build` only once after pulling dependency changes; normal code edits to `src/` or `scripts/` are volume-mounted live!)*
4. **Safe First Bring-Up Inside the Chrome Control Center:**
   - Click **Scan Ethernet** → confirm `J1_base`, `J2_shoulder`, `J3_elbow`, `J4_wrist1`, `J6_wrist3`, and `gripperSpool` appear.
   - Place the printed `50 mm` ArUco sheet (`assets/aruco_4x4_id0_50mm_300dpi.png`) flat at `[0.38 m, 0.00 m]` and click **Calibrate ArUco (ID 0 & Save)**.
   - Click **Connect Arm** → toggle **Shoulder Gas Spring** if installed → click **`REAL_TO_SIM (Teach)`** and gently move the arm by hand to verify joint angles track smoothly.
   - Only then enable **`SIM_TO_REAL`** and test **Hover** / **Park Camera Clear** / **Scan & Solve (Auto)**.
   - Keep a hand near the red **SOFT E-STOP** button and physical power switch.

---

## Mode B (Optional): Remote Isaac Sim 6.2 Digital Twin From Windows PC

If both machines are on the same reachable subnet (or linked via Tailscale) and you want
the 3D NVIDIA Isaac Sim 6.2 Digital Twin on your Windows PC mirroring the real arm:

1. From Windows PowerShell #1 (starts Ubuntu bridge bound strictly to `127.0.0.1:8765` + encrypted SSH tunnel):
   ```powershell
   ssh -L 8765:127.0.0.1:8765 kbyslab@<laptop-ip> "~/HEBI-Robot-Cube-Solver/deploy/ubuntu/run_agent_docker.sh --host 127.0.0.1 --stream-fps 5"
   ```
2. From Windows PowerShell #2 (or double-click `launch_hebi_remote.bat`):
   ```powershell
   .\launch_hebi_remote.bat
   ```
