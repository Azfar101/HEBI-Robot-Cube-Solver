#!/usr/bin/env python3
"""
End-to-End Verification Suite for the Option 1 Remote Hardware & RealSense Bridge
(`scripts/robot_agent.py` <-> `src/hebi_isaac/remote_bridge.py` + `remote_protocol.py`).

Tests:
1. Binary RGB-D compression/decompression (channel integrity, < 1 mm depth fidelity, compression ratio).
2. Live WebSocket round-trip against `scripts/robot_agent.py --mock` subprocess:
   - Discovery (`scan_network`), connect, RTT ping, gas-spring sync.
   - `SIM_TO_REAL` non-blocking target streaming + joint convergence.
   - `REAL_TO_SIM` teach-mode joint feedback mirroring.
   - Manual `Soft E-Stop` latch/clear AND automatic Wi-Fi link-drop Soft E-Stop watchdog!
   - Non-blocking RGB-D streaming, fresh on-demand snapshot, and remote ArUco extrinsics calibration.
3. CLI smoke checks for `run_simulation.py --scan-only --remote-host` and `--calibrate-camera --remote-host`.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))

from hebi_isaac.kinematics import HebiKinematics
from hebi_isaac.real_hardware import ControlBridgeMode
from hebi_isaac.realsense_camera import DEFAULT_CAM_POS, DEFAULT_LOOK_AT, compute_lookat_frames
from hebi_isaac.remote_bridge import (
    RemoteHardwareClient,
    RemoteHebiRobotBridge,
    RemoteRealSenseCamera,
)
from hebi_isaac.remote_protocol import decode_rgbd_frame, encode_rgbd_frame, summarize_payload_bytes


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_rgbd_codec() -> None:
    h, w = 480, 640
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:240, :320] = (230, 30, 30)     # Pure Red quadrant
    rgb[:240, 320:] = (30, 220, 40)     # Pure Green quadrant
    rgb[240:, :320] = (30, 50, 235)     # Pure Blue quadrant
    rgb[240:, 320:] = (240, 230, 30)    # Yellow quadrant

    yy, xx = np.mgrid[0:h, 0:w]
    depth_m = (0.35 + 0.0005 * xx + 0.0004 * yy).astype(np.float32)
    depth_m[0:20, 0:20] = 0.0  # invalid depth holes

    payload = encode_rgbd_frame(rgb, depth_m, frame_id=42, timestamp=1234.5, jpeg_quality=88)
    tot_b, rgb_b, depth_b = summarize_payload_bytes(payload)
    raw_b = h * w * (3 + 2)
    ratio = raw_b / float(tot_b)

    decoded = decode_rgbd_frame(payload)
    assert decoded.frame_id == 42
    assert decoded.width == w and decoded.height == h
    # Verify RGB channels were NOT swapped to BGR
    red_px = decoded.rgb[120, 160]
    blue_px = decoded.rgb[360, 160]
    assert red_px[0] > 200 and red_px[2] < 60, f"Red channel corrupted: {red_px}"
    assert blue_px[2] > 200 and blue_px[0] < 60, f"Blue channel corrupted: {blue_px}"

    max_depth_err_mm = float(np.max(np.abs(decoded.depth_m - depth_m)) * 1000.0)
    assert max_depth_err_mm <= 0.6, f"Depth error too large: {max_depth_err_mm:.3f} mm"
    assert ratio > 6.0, f"Expected >6x compression, got {ratio:.1f}x"
    print(
        f"[TEST 1] RGB-D Codec -> PASS "
        f"(total={tot_b/1024:.1f} KB [RGB={rgb_b/1024:.1f} KB, Depth={depth_b/1024:.1f} KB], "
        f"{ratio:.1f}x compression, max depth err={max_depth_err_mm:.3f} mm)"
    )


def test_live_mock_agent_pipeline(ssh_target: str | None = None) -> None:
    port = _find_free_port()
    remote_container_name = f"hebi-mock-test-{port}"
    tunnel_proc = None
    proc = None

    if ssh_target:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh_target, f"docker rm -f {remote_container_name} >/dev/null 2>&1 || true"],
            check=False,
        )
        start_cmd = (
            f"docker run -d --rm --name {remote_container_name} --net=host "
            f"-v ~/HEBI-Robot-Cube-Solver/config:/app/config "
            f"hebi-robot-agent:latest --host 127.0.0.1 --port {port} --mock "
            f"--stream-fps 5 --link-timeout 0.5 --link-estop 1.2"
        )
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh_target, start_cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[SSH] Started Ubuntu Docker agent on {ssh_target} (127.0.0.1:{port}, id={res.stdout.strip()[:12]})")
        tunnel_proc = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-N",
                "-L",
                f"{port}:127.0.0.1:{port}",
                ssh_target,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        link_estop_wait_s = 1.55
    else:
        agent_cmd = [
            sys.executable,
            str(WORKSPACE_ROOT / "scripts" / "robot_agent.py"),
            "--mock",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--stream-fps",
            "8",
            "--link-timeout",
            "0.35",
            "--link-estop",
            "0.85",
        ]
        proc = subprocess.Popen(
            agent_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        link_estop_wait_s = 1.15

    client = RemoteHardwareClient(host="127.0.0.1", port=port, reconnect_delay_s=0.2)
    try:
        # Wait for agent server to come up
        connected = False
        for _ in range(35):
            if client.start(wait_connect_s=0.3):
                connected = True
                break
        assert connected, f"Failed to connect to mock robot_agent on port {port}: {client.last_error}"

        kin = HebiKinematics()
        bridge = RemoteHebiRobotBridge(client)
        cam = RemoteRealSenseCamera(client)

        # Wait briefly for RTT ping & initial telemetry
        time.sleep(0.25)
        assert client.rtt_ms is not None and client.rtt_ms < 250.0, f"Unexpected RTT: {client.rtt_ms}"

        # 2a. Remote Ethernet scan
        mods = bridge.scan_network(wait_time_s=0.2)
        assert len(mods) == 6, f"Expected 6 mock HEBI modules, got {len(mods)}"
        print(f"[TEST 2a] Remote Scan & Ping -> PASS (6 modules discovered, RTT={client.rtt_ms:.1f} ms)")

        # 2b. Connect + Gas Spring toggle + SIM_TO_REAL streaming
        ok = bridge.connect(kinematics=kin, align_to_pose=np.array([0.0, 1.10, 1.35, 0.0, 0.0]))
        assert ok and bridge.is_connected, f"Remote connect failed: {bridge.last_status_message}"
        bridge.set_gas_spring_enabled(True)
        time.sleep(0.1)
        assert client.get_telemetry().get("gas_spring") is True, "Gas spring flag did not sync to agent"
        bridge.set_gas_spring_enabled(False)

        bridge.mode = ControlBridgeMode.SIM_TO_REAL
        q_target = np.array([0.45, 1.25, 1.55, 0.25, -0.50], dtype=np.float64)
        for _ in range(45):
            bridge.step_bridge(
                sim_target_joints=q_target,
                sim_gripper_open_rad=0.53,
                kinematics=kin,
                sim_target_velocities=np.zeros(5),
                dt_s=1.0 / 60.0,
            )
            time.sleep(0.015)

        q_real = bridge.get_real_joint_positions()
        assert q_real is not None
        err = float(np.max(np.abs(q_real - q_target)))
        assert err < 0.03, f"Mock robot did not converge to target: err={err:.4f} rad, q_real={q_real}"
        assert abs(float(client.get_telemetry().get("gripper_effort", 0.0)) - (-5.0)) < 0.1
        print(f"[TEST 2b] Remote SIM_TO_REAL Tracking -> PASS (max joint err={err:.4f} rad, clamp=-5.0 Nm)")

        # 2c. Wi-Fi Link-Drop Safety Watchdog (stop sending targets -> must auto-trip Soft E-Stop!)
        time.sleep(link_estop_wait_s)
        assert bridge.estop_tripped, "Expected Ubuntu agent to auto-trip Soft E-Stop after Wi-Fi command timeout!"
        print(f"[TEST 2c] Weak-Wi-Fi Link-Timeout Soft E-Stop -> PASS ({bridge.last_status_message})")

        # 2d. Clear E-Stop + REAL_TO_SIM teach mode
        bridge.clear_estop()
        time.sleep(0.1)
        assert not bridge.estop_tripped, "Clear E-Stop did not reset remote latch"
        bridge.mode = ControlBridgeMode.REAL_TO_SIM
        time.sleep(0.1)
        mirrored = bridge.step_bridge(
            sim_target_joints=np.zeros(5),
            sim_gripper_open_rad=0.02,
            kinematics=kin,
        )
        assert mirrored is not None and float(np.max(np.abs(mirrored - q_target))) < 0.05
        print("[TEST 2d] Clear E-Stop & REAL_TO_SIM Mirror -> PASS")

        # 2e. Remote RealSense RGB-D stream, fresh snapshot, and ArUco calibration accuracy
        assert cam.initialize_sensor(), "RemoteRealSenseCamera.initialize_sensor() failed"
        rgb, depth = cam.capture_fresh_rgbd(timeout_s=1.0)
        assert rgb is not None and depth is not None
        assert rgb.shape == (480, 640, 3) and depth.shape == (480, 640)
        assert float(np.median(depth[depth > 0.0])) > 0.15

        T_cal = cam.calibrate_extrinsics_from_aruco(
            marker_size_m=0.050,
            marker_world_center=(0.38, 0.0, 0.0),
            marker_id=0,
        )
        assert T_cal is not None, "Remote ArUco calibration failed to detect synthetic marker!"
        pos_err_mm = float(np.linalg.norm(T_cal[:3, 3] - DEFAULT_CAM_POS) * 1000.0)
        _, gt_rot_cv, _ = compute_lookat_frames(DEFAULT_CAM_POS, DEFAULT_LOOK_AT)
        rot_trace = float(np.clip((np.trace(T_cal[:3, :3].T @ gt_rot_cv) - 1.0) * 0.5, -1.0, 1.0))
        rot_err_deg = float(np.degrees(np.arccos(rot_trace)))
        assert pos_err_mm < 5.0, f"Calibrated camera pos error too high: {pos_err_mm:.2f} mm"
        assert rot_err_deg < 1.5, f"Calibrated camera rot error too high: {rot_err_deg:.2f} deg"
        print(
            f"[TEST 2e] Remote RGB-D & ArUco Calibration -> PASS "
            f"(pos_err={pos_err_mm:.2f} mm, rot_err={rot_err_deg:.2f} deg)"
        )

        # 2f. CLI entry points against live mock agent
        res_scan = subprocess.run(
            [sys.executable, str(WORKSPACE_ROOT / "run_simulation.py"), "--scan-only", "--remote-host", "127.0.0.1", "--remote-port", str(port)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res_scan.returncode == 0 and "Discovered 6 HEBI module(s)" in res_scan.stdout, (
            f"CLI --scan-only failed:\n{res_scan.stdout}\n{res_scan.stderr}"
        )

        res_cal = subprocess.run(
            [sys.executable, str(WORKSPACE_ROOT / "run_simulation.py"), "--calibrate-camera", "--remote-host", "127.0.0.1", "--remote-port", str(port)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res_cal.returncode == 0 and "Calibrated RealSense D435" in res_cal.stdout, (
            f"CLI --calibrate-camera failed:\n{res_cal.stdout}\n{res_cal.stderr}"
        )
        print("[TEST 2f] run_simulation.py --scan-only & --calibrate-camera CLI -> PASS")

        bridge.disconnect()
    finally:
        client.stop()
        if tunnel_proc is not None:
            tunnel_proc.terminate()
            try:
                tunnel_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                tunnel_proc.kill()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if ssh_target:
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", ssh_target, f"docker stop {remote_container_name} >/dev/null 2>&1 || true"],
                check=False,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Option 1 Remote Bridge locally or over SSH to Ubuntu")
    parser.add_argument(
        "--ssh-target",
        type=str,
        default=None,
        help="Optional SSH target (e.g. kbyslab@192.168.50.127) to test live encrypted cross-room Wi-Fi Docker agent",
    )
    args = parser.parse_args()

    print("=" * 72)
    target_label = f"Encrypted SSH -> {args.ssh_target}" if args.ssh_target else "Localhost Mock"
    print(f"  HEBI A-2085-05G Option 1 Remote Bridge Verification [{target_label}]")
    print("=" * 72)
    test_rgbd_codec()
    test_live_mock_agent_pipeline(ssh_target=args.ssh_target)
    print("=" * 72)
    print("[PASS] ALL REMOTE BRIDGE, SAFETY WATCHDOG & CAMERA TESTS PASSED!")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
