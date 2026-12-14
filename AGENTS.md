---
summary: Lab safety, remote Ubuntu isolation, and Sim-to-Real invariants for the HEBI A-2085-05G Rubik's Cube Solver.
---

# HEBI Rubik's Solver — Project Guardrails

## Shared Lab Laptop Isolation (`kbyslab@192.168.50.127`)
- Never modify existing lab folders, existing lab Docker images, or host OS/Python packages on the Ubuntu 20.04 lab laptop.
- Keep all remote project files strictly inside `~/HEBI-Robot-Cube-Solver` and run the hardware bridge only inside the isolated `hebi-robot-agent:latest` Docker container (`--rm`).
- Never copy the Windows `.venv/` directory to Ubuntu.
- Keep all Linux shell scripts (`deploy/ubuntu/*.sh`) strictly Unix LF (`\n`), never CRLF.

## Lab Wi-Fi Security
- Do not expose `scripts/robot_agent.py` unencrypted on `0.0.0.0:8765` over shared lab Wi-Fi during live runs. Bind `--host 127.0.0.1` on Ubuntu and tunnel port `8765` via encrypted SSH (`ssh -L 8765:127.0.0.1:8765 kbyslab@192.168.50.127`), pointing Windows clients to `--remote-host 127.0.0.1`.

## Sim-to-Real Safety & Calibration Invariants
- Always verify physical joint mirroring in `REAL_TO_SIM` (gravity-compensated Teach mode) before enabling `SIM_TO_REAL` on physical actuators.
- When using `cv2.SOLVEPNP_IPPE_SQUARE` for tabletop ArUco extrinsics calibration, always pass canonical marker-centered `Z=0` corners (`[-h,+h,0]`, `[+h,+h,0]`, `[+h,-h,0]`, `[-h,-h,0]`) with `cv2.aruco.CORNER_REFINE_SUBPIX`, then transform via `T_world_marker @ np.linalg.inv(T_cam_marker)` — never pass offset world-frame coordinates directly into `IPPE_SQUARE`.
