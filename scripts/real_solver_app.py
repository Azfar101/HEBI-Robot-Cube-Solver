#!/usr/bin/env python3
"""
Standalone Real-Robot Rubik's Cube Solver & Local Control Center (`scripts/real_solver_app.py`).

Runs 100% locally on the Ubuntu laptop (inside the isolated `hebi-robot-agent:latest` Docker
container) with ZERO NVIDIA Isaac Sim or Wi-Fi dependency during live robot operation:
  - 100 Hz deterministic Ethernet control loop (`HebiRealRobotBridge` + `HebiKinematics`)
  - 30 fps USB 3 RGB-D capture (`RealSenseHardwareCamera` + `RubiksCubePoseEstimator`)
  - Autonomous 54-sticker multi-view scanning (`CubeStateAggregator`), `kociemba` optimal solver,
    and decoupled pure-physics manipulation (`RubiksManipulator`)
  - Localhost-only Chrome Control Center (`http://127.0.0.1:8766`) showing live annotated RGB,
    colorized Depth, 54-sticker net, joint/health telemetry, ArUco calibration, and Soft E-Stop.

Usage:
  # 1. Real physical HEBI A-2085-05G arm + RealSense D435i (inside Ubuntu Docker):
  python3 scripts/real_solver_app.py --port 8766

  # 2. Dry-run without physical hardware (tests full UI, E-Stop, calibration, and solver loop):
  python3 scripts/real_solver_app.py --mock --port 8766
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))
if str(WORKSPACE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))

from hebi_isaac.cube_pose_estimator import (
    CANONICAL_FACE_ORDER,
    CubePoseEstimate,
    CubeStateAggregator,
    RubiksCubePoseEstimator,
)
from hebi_isaac.kinematics import (
    ARM_JOINT_NAMES,
    DEFAULT_HOME_POS,
    DEFAULT_SIM2REAL_YAML,
    JOINT_MAX,
    JOINT_MIN,
    HebiKinematics,
    load_sim2real_config,
)
from hebi_isaac.manipulator import ManipulationAction, RubiksManipulator
from hebi_isaac.real_hardware import ControlBridgeMode

SOLVED_KOCIEMBA_STRING = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HEBI A-2085-05G Real-Robot Control Center</title>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --border: #2b323c; --fg: #e6edf3; --muted: #8b949e;
    --blue: #388bfd; --green: #2ea043; --amber: #d29922; --red: #da3633; --red-hi: #f85149;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 12px; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, sans-serif; font-size: 13px; }
  .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 8px; margin-bottom: 12px; }
  .brand { font-size: 16px; font-weight: 700; color: #58a6ff; }
  .status-line { font-family: monospace; color: #7ee787; font-size: 12px; }
  .estop-group { display: flex; gap: 8px; align-items: center; }
  .btn { border: 1px solid var(--border); background: #21262d; color: var(--fg); padding: 6px 11px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; transition: background 0.12s; }
  .btn:hover { background: #30363d; }
  .btn-primary { background: #1f6feb; border-color: #388bfd; }
  .btn-primary:hover { background: #388bfd; }
  .btn-green { background: #238636; border-color: #2ea043; }
  .btn-green:hover { background: #2ea043; }
  .btn-amber { background: #9e6a03; border-color: #d29922; }
  .btn-amber:hover { background: #bb8009; }
  .btn-estop { background: var(--red); border-color: var(--red-hi); color: #fff; font-size: 14px; padding: 8px 18px; letter-spacing: 0.4px; }
  .btn-estop:hover { background: var(--red-hi); }
  .layout { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(320px, 1fr); gap: 12px; align-items: start; }
  @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; }
  .card h3 { margin: 0 0 8px 0; font-size: 13px; color: #f0b429; text-transform: uppercase; letter-spacing: 0.5px; }
  .cams { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 720px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { background: #000; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
  .cam-box .cap { padding: 5px 9px; background: #1c2128; font-size: 12px; color: var(--muted); border-bottom: 1px solid var(--border); }
  .cam-box img { width: 100%; height: auto; display: block; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 7px; align-items: center; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: pre-wrap; color: #c9d1d9; background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 8px; }
  .move-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 5px; margin-bottom: 6px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; font-family: monospace; }
  .pill-ok { background: rgba(46,160,67,0.2); color: #7ee787; border: 1px solid #2ea043; }
  .pill-warn { background: rgba(210,153,34,0.2); color: #f0b429; border: 1px solid #d29922; }
  .pill-err { background: rgba(218,54,51,0.25); color: #ff7b72; border: 1px solid #f85149; }
  .toast { font-family: monospace; font-size: 12px; color: #58a6ff; min-height: 18px; margin-top: 4px; }
  label.chk { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; cursor: pointer; }
  .slider-row { display: grid; grid-template-columns: 92px 1fr 56px; gap: 8px; align-items: center; margin-bottom: 4px; }
  input[type=range] { width: 100%; }
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <div class="brand">HEBI A-2085-05G Standalone Real-Robot Solver (Ubuntu Local)</div>
      <div id="hw_line" class="status-line">Connecting to local solver...</div>
    </div>
    <div class="estop-group">
      <span id="mode_pill" class="pill pill-warn">SIM_ONLY</span>
      <button class="btn btn-estop" onclick="api('trigger_estop', {reason:'Web UI Soft E-Stop'})">SOFT E-STOP</button>
      <button class="btn" onclick="api('clear_estop')">Clear E-Stop</button>
    </div>
  </div>

  <div class="layout">
    <div>
      <div class="card">
        <h3>Live Intel RealSense D435i RGB-D Perception</h3>
        <div class="cams">
          <div class="cam-box">
            <div class="cap">Annotated RGB (640 &times; 480)</div>
            <img src="/rgb.mjpg" alt="Live RGB" />
          </div>
          <div class="cam-box">
            <div class="cap">Aligned Depth (0.15 m &ndash; 1.50 m)</div>
            <img src="/depth.mjpg" alt="Live Depth" />
          </div>
        </div>
        <div id="vision_box" class="mono" style="margin-top:8px;">Waiting for camera frames...</div>
      </div>

      <div class="card">
        <h3>54-Sticker Unwrapped Cube Net &amp; Telemetry</h3>
        <div id="scan_box" class="mono">Scan: 0/54 stickers</div>
        <div id="telem_box" class="mono" style="margin-top:8px;">Joints: --</div>
      </div>
    </div>

    <div>
      <div class="card">
        <h3>1. HEBI Ethernet Hardware &amp; Safety Mode</h3>
        <div class="row">
          <button class="btn" onclick="api('scan_network')">Scan Ethernet</button>
          <button class="btn btn-primary" onclick="api('connect')">Connect Arm</button>
          <button class="btn" onclick="api('disconnect')">Disconnect</button>
        </div>
        <div class="row">
          <button class="btn" onclick="api('set_mode', {mode:'SIM_ONLY'})">SIM_ONLY</button>
          <button class="btn btn-amber" onclick="api('set_mode', {mode:'REAL_TO_SIM'})">REAL_TO_SIM (Teach)</button>
          <button class="btn btn-green" onclick="api('set_mode', {mode:'SIM_TO_REAL'})">SIM_TO_REAL</button>
        </div>
        <div class="row">
          <label class="chk"><input id="gas_spring_cb" type="checkbox" onchange="api('set_gas_spring', {enabled:this.checked})" /> Shoulder Gas Spring (-7 Nm)</label>
          <button class="btn" onclick="api('calibrate_aruco')">Calibrate ArUco (ID 0 &amp; Save)</button>
        </div>
        <div id="toast" class="toast"></div>
      </div>

      <div class="card">
        <h3>2. Autonomous Cube Scan &amp; Physical Solve</h3>
        <div class="row">
          <button class="btn btn-primary" onclick="api('scan_full_cube')">Scan Full Cube (54/54)</button>
          <button class="btn btn-green" onclick="api('solve_scanned')">Solve Scanned</button>
          <button class="btn btn-green" onclick="api('scan_and_solve')">Scan &amp; Solve (Auto)</button>
        </div>
        <div class="row">
          <button class="btn" onclick="api('reset_scan')">Reset Scan</button>
          <button class="btn" onclick="api('action', {action:'OBSERVE_CLEAR'})">Park Camera Clear</button>
          <button class="btn" onclick="api('reset_home')">Home Pose</button>
          <button class="btn btn-amber" onclick="api('cancel_action')">Stop Action</button>
        </div>
      </div>

      <div class="card">
        <h3>3. Manipulation Primitives &amp; Single Face Twists</h3>
        <div class="row">
          <button class="btn" onclick="api('action', {action:'HOVER'})">Hover</button>
          <button class="btn" onclick="api('action', {action:'ALIGN_CUBE'})">Align Cube</button>
          <button class="btn" onclick="api('action', {action:'PICK_AND_PLACE'})">Pick &amp; Place</button>
          <button class="btn" onclick="api('set_gripper', {rad:0.02})">Gripper Open</button>
          <button class="btn" onclick="api('set_gripper', {rad:0.53})">Clamp Cube</button>
        </div>
        <div class="move-grid">
          <button class="btn" onclick="api('robot_move', {move:'U'})">U</button>
          <button class="btn" onclick="api('robot_move', {move:&quot;U'&quot;})">U'</button>
          <button class="btn" onclick="api('robot_move', {move:'D'})">D</button>
          <button class="btn" onclick="api('robot_move', {move:&quot;D'&quot;})">D'</button>
          <button class="btn" onclick="api('robot_move', {move:'R'})">R</button>
          <button class="btn" onclick="api('robot_move', {move:&quot;R'&quot;})">R'</button>
          <button class="btn" onclick="api('robot_move', {move:'L'})">L</button>
          <button class="btn" onclick="api('robot_move', {move:&quot;L'&quot;})">L'</button>
          <button class="btn" onclick="api('robot_move', {move:'F'})">F</button>
          <button class="btn" onclick="api('robot_move', {move:&quot;F'&quot;})">F'</button>
          <button class="btn" onclick="api('robot_move', {move:'B'})">B</button>
          <button class="btn" onclick="api('robot_move', {move:&quot;B'&quot;})">B'</button>
        </div>
      </div>

      <div class="card">
        <h3>4. Manual Joint Jog [rad] (Active in SIM_TO_REAL when Idle)</h3>
        <div id="sliders"></div>
      </div>
    </div>
  </div>

<script>
const JOINT_NAMES = ["J1_base", "J2_shoulder", "J3_elbow", "J4_wrist1", "J6_wrist3"];
const J_MIN = [-3.0, -0.35, 0.25, -2.5, -3.14159];
const J_MAX = [3.0, 2.55, 2.85, 2.5, 3.14159];
let draggingSlider = false;
let currentCmdQ = [0, 1.1, 1.35, 0, 0];

function buildSliders() {
  const el = document.getElementById("sliders");
  JOINT_NAMES.forEach((name, idx) => {
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `<span>${name}</span><input id="sl_${idx}" type="range" min="${J_MIN[idx]}" max="${J_MAX[idx]}" step="0.02" value="${currentCmdQ[idx]}" /><span id="sv_${idx}" style="font-family:monospace;text-align:right;">${currentCmdQ[idx].toFixed(2)}</span>`;
    el.appendChild(row);
    const inp = row.querySelector("input");
    inp.addEventListener("pointerdown", () => { draggingSlider = true; });
    inp.addEventListener("pointerup", () => { draggingSlider = false; });
    inp.addEventListener("input", () => {
      const v = parseFloat(inp.value);
      document.getElementById(`sv_${idx}`).textContent = v.toFixed(2);
      currentCmdQ[idx] = v;
      api("set_manual_joints", {q: currentCmdQ}, true);
    });
  });
}

async function api(action, params = {}, silent = false) {
  try {
    const res = await fetch("/api/" + action, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(params || {})
    });
    const data = await res.json();
    if (!silent) {
      const msg = data.message || data.error || (data.ok ? "OK" : "Failed");
      const toast = document.getElementById("toast");
      toast.textContent = (data.ok ? "[OK] " : "[ERR] ") + msg;
      toast.style.color = data.ok ? "#7ee787" : "#ff7b72";
    }
    return data;
  } catch (e) {
    if (!silent) {
      document.getElementById("toast").textContent = "[ERR] " + e;
    }
    return {ok: false, error: String(e)};
  }
}

async function refreshStatus() {
  try {
    const r = await fetch("/status.json");
    const s = await r.json();
    const badges = [];
    if (s.mock_mode) badges.push("MOCK");
    if (s.bus_voltage_v != null) badges.push(s.bus_voltage_v.toFixed(1) + "V");
    if (s.max_temp_c != null) badges.push(s.max_temp_c.toFixed(1) + "C");
    if (s.loop_hz > 0) badges.push(s.loop_hz.toFixed(0) + "Hz");
    document.getElementById("hw_line").textContent =
      `${s.status_message}` + (badges.length ? `  [${badges.join(" | ")}]` : "");

    const pill = document.getElementById("mode_pill");
    if (s.estop_tripped) {
      pill.textContent = "SOFT E-STOP";
      pill.className = "pill pill-err";
    } else if (s.mode === "SIM_TO_REAL") {
      pill.textContent = "SIM_TO_REAL";
      pill.className = "pill pill-ok";
    } else {
      pill.textContent = s.mode;
      pill.className = "pill pill-warn";
    }

    document.getElementById("gas_spring_cb").checked = !!s.gas_spring;
    document.getElementById("vision_box").textContent = s.vision_summary;
    document.getElementById("scan_box").textContent = s.scan_summary;
    document.getElementById("telem_box").textContent = s.telemetry_summary;

    if (!draggingSlider && s.commanded_q && s.commanded_q.length === 5) {
      currentCmdQ = s.commanded_q.slice();
      for (let i = 0; i < 5; i++) {
        const sl = document.getElementById(`sl_${i}`);
        const sv = document.getElementById(`sv_${i}`);
        if (sl && sv) {
          sl.value = currentCmdQ[i];
          sv.textContent = currentCmdQ[i].toFixed(2);
        }
      }
    }
  } catch (e) {}
}

buildSliders();
setInterval(refreshStatus, 250);
refreshStatus();
</script>
</body>
</html>
"""


class StandaloneRealSolver:
    """
    Full standalone physical Rubik's Cube solver controller combining:
      - 100 Hz local Ethernet control loop (`RealRobotBackend` or `MockRobotBackend`)
      - Local USB 3 RGB-D vision loop (`RealSenseHardwareCamera` or `MockCameraBackend`)
      - `RubiksCubePoseEstimator` + `CubeStateAggregator` + `RubiksManipulator` + `kociemba`
    """

    def __init__(self, mock: bool = False, enable_camera: bool = True):
        from robot_agent import MockCameraBackend, MockRobotBackend, RealRobotBackend

        self.cfg = load_sim2real_config()
        rcfg = self.cfg.get("robot", {})
        wcfg = self.cfg.get("workspace", {})
        cam_cfg = self.cfg.get("camera", {})

        self.mock = bool(mock)
        self.enable_camera = bool(enable_camera)
        self.control_hz = float(rcfg.get("feedback_frequency_hz", 100.0))

        self.robot: Any = MockRobotBackend(self.cfg) if self.mock else RealRobotBackend(self.cfg)
        if not self.mock:
            self.kinematics = self.robot.kinematics
        else:
            base_off = rcfg.get("base_offset_xyz", [0.0, 0.0, 0.02])
            self.kinematics = HebiKinematics(
                base_offset=tuple(base_off),
                enable_gas_spring_comp=bool(rcfg.get("enable_gas_spring_comp", False)),
                gas_spring_offset_nm=rcfg.get("gas_spring_offset_nm", [0.0, -7.0, 0.0, 0.0, 0.0]),
            )

        self.manipulator = RubiksManipulator(self.kinematics, config=self.cfg)

        self.camera: Any = None
        self.camera_ready: bool = False
        self.pose_estimator: Optional[RubiksCubePoseEstimator] = None
        self.state_aggregator: Optional[CubeStateAggregator] = None
        self._init_camera_and_vision(cam_cfg, wcfg, MockCameraBackend)

        # Shared state locks
        self._hw_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._cam_lock = threading.Lock()
        self._stop_event = threading.Event()

        self.commanded_q: np.ndarray = DEFAULT_HOME_POS.copy()
        self.commanded_qd: np.ndarray = np.zeros(5, dtype=np.float64)
        self.measured_q: np.ndarray = DEFAULT_HOME_POS.copy()
        self.gripper_rad: float = 0.02
        self._health: Dict[str, Optional[float]] = {"bus_voltage_v": None, "max_temp_c": None}
        self._loop_hz: float = 0.0

        self.last_pose_estimate: Optional[CubePoseEstimate] = None
        self._vision_summary: str = "Waiting for camera frames..."
        self._rgb_jpg: Optional[bytes] = None
        self._depth_jpg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._auto_solve_after_scan: bool = False

        self._control_thread: Optional[threading.Thread] = None
        self._vision_thread: Optional[threading.Thread] = None

    def _init_camera_and_vision(self, cam_cfg: Dict[str, Any], wcfg: Dict[str, Any], mock_cam_cls: Any) -> None:
        if not self.enable_camera:
            return
        ext = cam_cfg.get("real_extrinsics_T_world_cam")
        ext_mat = np.asarray(ext, dtype=np.float64) if ext is not None else None
        width = int(cam_cfg.get("width", 640))
        height = int(cam_cfg.get("height", 480))
        fps = int(cam_cfg.get("fps", 30))

        if self.mock:
            self.camera = mock_cam_cls(width=width, height=height, fps=fps, extrinsics_T_world_cam=ext_mat)
            self.camera_ready = self.camera.initialize_sensor()
        else:
            try:
                from hebi_isaac.realsense_camera import RealSenseHardwareCamera

                cam = RealSenseHardwareCamera(
                    width=width,
                    height=height,
                    fps=fps,
                    extrinsics_T_world_cam=ext_mat,
                )
                if cam.initialize_sensor():
                    self.camera = cam
                    self.camera_ready = True
                    print(f"[RealSolver] RealSense D435 initialized ({width}x{height} @ {fps} fps).", flush=True)
            except Exception as exc:
                print(f"[RealSolver] WARNING: RealSense unavailable ({exc}); running without camera.", flush=True)
                self.camera = None
                self.camera_ready = False

        if self.camera_ready and self.camera is not None:
            self.pose_estimator = RubiksCubePoseEstimator(
                self.camera,
                table_z_m=float(wcfg.get("table_surface_z_m", 0.0)),
            )
            self.state_aggregator = CubeStateAggregator(
                self.pose_estimator,
                allow_topological_d_inference=True,
            )

    @staticmethod
    def _solve_kociemba_string(k_str: str) -> Optional[str]:
        if k_str == SOLVED_KOCIEMBA_STRING:
            return ""
        import kociemba

        return kociemba.solve(k_str)

    def _vision_refresh_for_manipulator(self) -> Optional[CubePoseEstimate]:
        if self.pose_estimator is None or self.camera is None:
            return self.last_pose_estimate
        self.pose_estimator.reset_temporal_filter()
        rgb, depth = self.camera.capture_rgbd()
        if rgb is None or depth is None:
            return self.last_pose_estimate
        est = self.pose_estimator.estimate_pose(
            rgb, depth, generate_annotated_overlay=True, bypass_temporal_filter=True
        )
        if est is not None:
            self.last_pose_estimate = est
            if self.manipulator._scan_mode_active and self.state_aggregator is not None:
                self.state_aggregator.add_observation(rgb, depth, estimate=est)
        return est

    def _control_worker(self) -> None:
        dt_nom = 1.0 / max(self.control_hz, 20.0)
        last_t = time.perf_counter()
        hz_ema = self.control_hz
        scan_sample_counter = 0

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            dt = float(np.clip(t0 - last_t, 1e-3, 0.05))
            last_t = t0
            hz_ema = 0.92 * hz_ema + 0.08 * (1.0 / max(dt, 1e-4))

            with self._hw_lock:
                # 1. Advance active autonomous manipulation trajectory
                if self.manipulator.is_busy:
                    q_cmd, qd_cmd, g_cmd = self.manipulator.step(
                        dt_s=dt,
                        current_joints=self.commanded_q,
                        current_grip_rad=self.gripper_rad,
                        latest_estimate=self.last_pose_estimate,
                        aggregator=self.state_aggregator,
                        vision_refresh_cb=self._vision_refresh_for_manipulator,
                        solve_planner_fn=self._solve_kociemba_string,
                    )
                    self.commanded_q = q_cmd.copy()
                    self.commanded_qd = qd_cmd.copy()
                    self.gripper_rad = float(g_cmd)

                    if (
                        self.manipulator.is_paused_for_camera
                        and self.manipulator._scan_mode_active
                        and self.manipulator._seg_elapsed_s >= 0.16
                    ):
                        scan_sample_counter += 1
                        if scan_sample_counter % 8 == 0:
                            self._vision_refresh_for_manipulator()

                # 2. Step physical (or mock) HEBI hardware bridge at 100 Hz
                if self.robot.is_connected:
                    override_q = self.robot.step_control(
                        q_des=self.commanded_q,
                        qd_des=self.commanded_qd,
                        gripper_rad=self.gripper_rad,
                        dt_s=dt,
                    )
                    q_now = self.robot.get_real_joint_positions()
                    if override_q is not None:
                        self.commanded_q = override_q.copy()
                        self.commanded_qd[:] = 0.0
                        self.measured_q = override_q.copy()
                    elif q_now is not None:
                        self.measured_q = q_now.copy()
                    self._health = self.robot.get_health_telemetry()
                    self._loop_hz = hz_ema
                else:
                    self.measured_q = self.commanded_q.copy()
                    self._loop_hz = 0.0

                # 3. Auto-launch solve after full scan if user clicked "Scan & Solve (Auto)"
                if self._auto_solve_after_scan and not self.manipulator.is_busy:
                    self._auto_solve_after_scan = False
                    if self.state_aggregator is not None and self.state_aggregator.is_complete():
                        k_str = self.state_aggregator.get_kociemba_string()
                        if k_str and k_str != SOLVED_KOCIEMBA_STRING:
                            sol = self._solve_kociemba_string(k_str)
                            if sol:
                                self.manipulator.start_autonomous_solve(
                                    sol, latest_estimate=self.last_pose_estimate, optimize_order=True
                                )

            rem = dt_nom - (time.perf_counter() - t0)
            if rem > 0.0005:
                time.sleep(rem)

    def _vision_worker(self) -> None:
        if not self.camera_ready or self.camera is None or self.pose_estimator is None:
            return
        target_period = 1.0 / 15.0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                rgb, depth = self.camera.capture_rgbd()
                if rgb is None or depth is None:
                    time.sleep(0.05)
                    continue

                t_est = time.perf_counter()
                est = None
                if not self.manipulator.is_busy:
                    est = self.pose_estimator.estimate_pose(
                        rgb, depth, generate_annotated_overlay=True, bypass_temporal_filter=False
                    )
                    if est is not None:
                        self.last_pose_estimate = est
                        self.manipulator.update_vision_estimate(est)
                est_ms = (time.perf_counter() - t_est) * 1000.0

                h, w = depth.shape[:2]
                center_d = float(depth[h // 2, w // 2])
                if est is not None and est.annotated_rgb is not None:
                    vis_bgr = cv2.cvtColor(est.annotated_rgb, cv2.COLOR_RGB2BGR)
                    faces_str = ", ".join(f"{f}:{v.color_grid[1][1]}" for f, v in est.visible_faces.items()) or "none"
                    v_summary = (
                        f"Cube Center: [{est.position[0]:.4f}, {est.position[1]:.4f}, {est.position[2]:.4f}] m\n"
                        f"Yaw={est.yaw_deg:+.1f} deg | Pitch={est.pitch_deg:+.1f} deg | Roll={est.roll_deg:+.1f} deg | {est_ms:.1f} ms\n"
                        f"Visible Faces ({len(est.visible_faces)}): {faces_str}"
                    )
                else:
                    vis_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    cv2.drawMarker(vis_bgr, (w // 2, h // 2), (80, 255, 120), cv2.MARKER_CROSS, 18, 2)
                    cv2.putText(
                        vis_bgr,
                        f"Center Depth: {center_d:.3f} m",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (80, 255, 120),
                        2,
                        cv2.LINE_AA,
                    )
                    valid = depth[depth > 0.0]
                    med_d = float(np.median(valid)) if valid.size > 0 else 0.0
                    v_summary = (
                        f"Live RGB-D streaming (no cube locked yet)\n"
                        f"Center Depth: {center_d:.3f} m | Median: {med_d:.3f} m"
                    )

                ok1, rgb_buf = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                d_norm = np.clip((depth - 0.15) / (1.50 - 0.15), 0.0, 1.0)
                d_col = cv2.applyColorMap((d_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
                d_col[depth <= 0.0] = (15, 15, 20)
                ok2, dep_buf = cv2.imencode(".jpg", d_col, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

                with self._cam_lock:
                    self._vision_summary = v_summary
                    self._frame_seq += 1
                    if ok1:
                        self._rgb_jpg = rgb_buf.tobytes()
                    if ok2:
                        self._depth_jpg = dep_buf.tobytes()
            except Exception as exc:
                with self._cam_lock:
                    self._vision_summary = f"Vision frame warning: {exc}"
                time.sleep(0.1)

            rem = target_period - (time.perf_counter() - t0)
            if rem > 0.002:
                time.sleep(rem)

    def start(self) -> None:
        self._stop_event.clear()
        self._control_thread = threading.Thread(target=self._control_worker, name="hebi-real-100hz", daemon=True)
        self._control_thread.start()
        if self.camera_ready:
            self._vision_thread = threading.Thread(target=self._vision_worker, name="realsense-vision", daemon=True)
            self._vision_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._control_thread is not None and self._control_thread.is_alive():
            self._control_thread.join(timeout=1.5)
        if self._vision_thread is not None and self._vision_thread.is_alive():
            self._vision_thread.join(timeout=1.5)
        with self._hw_lock:
            try:
                if self.robot.is_connected:
                    self.robot.disconnect()
            except Exception:
                pass
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass

    def _format_scan_summary(self) -> str:
        if self.state_aggregator is None:
            return "Camera disabled — vision scanner unavailable."
        tot = self.state_aggregator.total_scanned_stickers
        faces = sorted(self.state_aggregator.scanned_faces)
        lines = [
            f"Scanned: {tot}/54 stickers ({self.state_aggregator.completion_percentage:.0f}%) | Faces: {','.join(faces) or 'None'} | Complete: {self.state_aggregator.is_complete()}",
            f"Manipulator: {self.manipulator.active_action.value} | {self.manipulator.status_text} | Queue: {len(self.manipulator.solve_queue)}",
        ]
        net = self.state_aggregator.get_face_grid_dict() if hasattr(self.state_aggregator, "get_face_grid_dict") else None
        if net:
            parts = []
            for f in CANONICAL_FACE_ORDER:
                grid = net.get(f)
                if grid is not None:
                    rows = "|".join("".join(r) for r in grid)
                    parts.append(f"{f}:[{rows}]")
            if parts:
                lines.append("  ".join(parts[:3]))
                lines.append("  ".join(parts[3:]))
        return "\n".join(lines)

    def get_status_dict(self) -> Dict[str, Any]:
        with self._hw_lock:
            q_meas = self.measured_q.copy()
            q_cmd = self.commanded_q.copy()
            health = dict(self._health)
            loop_hz = float(self._loop_hz)
            connected = bool(self.robot.is_connected)
            mode = self.robot.mode.value
            estop = bool(self.robot.estop_tripped)
            gas = bool(self.robot.gas_spring_enabled)
            status_msg = str(self.robot.last_status_message)

        ee_pos, _, _ = self.kinematics.forward_kinematics(q_meas)
        q_deg_str = ", ".join(f"{math.degrees(x):+6.1f}" for x in q_meas)
        telem_summary = (
            f"Measured Joints [deg]: [{q_deg_str}]\n"
            f"TCP XYZ [m]:           [{ee_pos[0]:+.4f}, {ee_pos[1]:+.4f}, {ee_pos[2]:+.4f}]  | Gripper: {self.gripper_rad:.2f} rad"
        )
        with self._cam_lock:
            v_sum = self._vision_summary
            fid = self._frame_seq

        return {
            "connected": connected,
            "mode": mode,
            "estop_tripped": estop,
            "gas_spring": gas,
            "status_message": status_msg,
            "bus_voltage_v": health.get("bus_voltage_v"),
            "max_temp_c": health.get("max_temp_c"),
            "loop_hz": round(loop_hz, 1),
            "mock_mode": self.mock,
            "camera_ready": self.camera_ready,
            "frame_id": fid,
            "commanded_q": [round(float(x), 4) for x in q_cmd],
            "measured_q": [round(float(x), 4) for x in q_meas],
            "vision_summary": v_sum,
            "scan_summary": self._format_scan_summary(),
            "telemetry_summary": telem_summary,
        }

    def handle_api(self, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if action == "scan_network":
            with self._hw_lock:
                mods = self.robot.scan_network(wait_time_s=float(params.get("wait_time_s", 2.0)))
                msg = self.robot.last_status_message
            return {
                "ok": True,
                "message": msg,
                "modules": [{"family": m.family, "name": m.name, "serial": m.serial_number} for m in mods],
            }

        if action == "connect":
            with self._hw_lock:
                ok = self.robot.connect(align_to_pose=None)
                q_now = self.robot.get_real_joint_positions()
                if ok and q_now is not None:
                    self.commanded_q = q_now.copy()
                    self.measured_q = q_now.copy()
                    self.commanded_qd[:] = 0.0
                msg = self.robot.last_status_message
            return {"ok": bool(ok), "message": msg}

        if action == "disconnect":
            with self._hw_lock:
                self.manipulator.cancel_all()
                self.robot.disconnect()
                msg = self.robot.last_status_message
            return {"ok": True, "message": msg}

        if action == "set_mode":
            mode = ControlBridgeMode(str(params.get("mode", "SIM_ONLY")))
            with self._hw_lock:
                if mode != ControlBridgeMode.SIM_ONLY and not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Arm first before enabling REAL_TO_SIM or SIM_TO_REAL."}
                if mode == ControlBridgeMode.SIM_TO_REAL:
                    q_now = self.robot.get_real_joint_positions()
                    if q_now is not None:
                        self.commanded_q = q_now.copy()
                        self.commanded_qd[:] = 0.0
                self.robot.mode = mode
                self.robot.last_status_message = f"Active Mode: {mode.value}"
            return {"ok": True, "message": f"Mode set to {mode.value}"}

        if action == "trigger_estop":
            reason = str(params.get("reason", "Manual Soft E-Stop"))
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.cancel_all()
                self.robot.trigger_estop(reason)
                msg = self.robot.last_status_message
            return {"ok": True, "message": msg}

        if action == "clear_estop":
            with self._hw_lock:
                self.robot.clear_estop()
                q_now = self.robot.get_real_joint_positions()
                if q_now is not None:
                    self.commanded_q = q_now.copy()
                    self.commanded_qd[:] = 0.0
                msg = self.robot.last_status_message
            return {"ok": True, "message": msg}

        if action == "set_gas_spring":
            enabled = bool(params.get("enabled", False))
            with self._hw_lock:
                self.robot.gas_spring_enabled = enabled
                self.kinematics.enable_gas_spring_comp = enabled
            return {"ok": True, "message": f"Gas Spring comp = {enabled}"}

        if action == "calibrate_aruco":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            cam_cfg = self.cfg.get("camera", {})
            marker_xy = cam_cfg.get("aruco_table_xy_m", [0.38, 0.0])
            marker_len = float(cam_cfg.get("aruco_marker_size_m", 0.050))
            save_path = DEFAULT_SIM2REAL_YAML if bool(params.get("save", True)) else None
            T = self.camera.calibrate_extrinsics_from_aruco(
                marker_size_m=marker_len,
                marker_world_center=(float(marker_xy[0]), float(marker_xy[1]), 0.0),
                marker_id=int(params.get("marker_id", 0)),
                save_to_yaml=save_path,
            )
            if T is None:
                return {"ok": False, "error": "ArUco marker ID=0 not detected in camera view."}
            pos = T[:3, 3]
            return {
                "ok": True,
                "message": f"Calibrated & saved! Cam pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] m",
                "T_world_cam": T.tolist(),
            }

        if action == "set_manual_joints":
            q = params.get("q")
            if q is None or len(q) != 5:
                return {"ok": False, "error": "Expected 5 joint angles"}
            with self._hw_lock:
                if self.manipulator.is_busy:
                    return {"ok": False, "error": "Stop active manipulation action before manual jogging."}
                self.commanded_q = np.clip(np.asarray(q, dtype=np.float64), JOINT_MIN, JOINT_MAX)
                self.commanded_qd[:] = 0.0
            return {"ok": True, "message": "Updated joint target"}

        if action == "set_gripper":
            rad = float(np.clip(float(params.get("rad", 0.02)), 0.0, 1.05))
            with self._hw_lock:
                self.gripper_rad = rad
            return {"ok": True, "message": f"Gripper set to {rad:.2f} rad"}

        if action == "reset_home":
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.cancel_all()
                self.commanded_q = DEFAULT_HOME_POS.copy()
                self.commanded_qd[:] = 0.0
                self.gripper_rad = 0.02
            return {"ok": True, "message": "Moving to Home pose"}

        if action == "cancel_action":
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.cancel_all()
            return {"ok": True, "message": "Cancelled active action"}

        if action == "action":
            act = ManipulationAction(str(params.get("action", "OBSERVE_CLEAR")))
            with self._hw_lock:
                self.manipulator.start_action(act, latest_estimate=self.last_pose_estimate)
            return {"ok": True, "message": f"Started {act.value}"}

        if action == "robot_move":
            mv = str(params.get("move", "")).strip()
            if not mv:
                return {"ok": False, "error": "Missing move token"}
            with self._hw_lock:
                self.manipulator.start_robotic_move(mv, latest_estimate=self.last_pose_estimate)
            return {"ok": True, "message": f"Executing physical move: {mv}"}

        if action == "reset_scan":
            if self.state_aggregator is not None:
                self.state_aggregator.reset()
            return {"ok": True, "message": "Scan state reset (0/54)"}

        if action == "scan_full_cube":
            if self.state_aggregator is not None:
                self.state_aggregator.reset()
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.start_full_cube_scan(latest_estimate=self.last_pose_estimate)
            return {"ok": True, "message": "Started autonomous 54-sticker 6-face scan"}

        if action == "scan_and_solve":
            if self.state_aggregator is not None:
                self.state_aggregator.reset()
            with self._hw_lock:
                self._auto_solve_after_scan = True
                self.manipulator.start_full_cube_scan(latest_estimate=self.last_pose_estimate)
            return {"ok": True, "message": "Started Full Auto Scan & Solve"}

        if action == "solve_scanned":
            if self.state_aggregator is None or not self.state_aggregator.is_complete():
                return {"ok": False, "error": "Complete a 54/54 cube scan before solving."}
            k_str = self.state_aggregator.get_kociemba_string()
            if k_str == SOLVED_KOCIEMBA_STRING:
                return {"ok": True, "message": "Cube is already solved!"}
            sol = self._solve_kociemba_string(k_str)
            if not sol:
                return {"ok": False, "error": f"Kociemba failed on scanned string: {k_str}"}
            with self._hw_lock:
                self.manipulator.start_autonomous_solve(
                    sol, latest_estimate=self.last_pose_estimate, optimize_order=True
                )
            return {"ok": True, "message": f"Solving ({len(sol.split())} moves): {sol}"}

        return {"ok": False, "error": f"Unknown API action: {action}"}


def build_http_server(app: StandaloneRealSolver, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream_mjpeg(self, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last_fid = -1
            try:
                while not app._stop_event.is_set():
                    with app._cam_lock:
                        fid = app._frame_seq
                        jpg = app._rgb_jpg if kind == "rgb" else app._depth_jpg
                    if jpg is not None and fid != last_fid:
                        last_fid = fid
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    else:
                        time.sleep(0.03)
            except Exception:
                return

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/index"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/rgb.mjpg"):
                self._stream_mjpeg("rgb")
            elif self.path.startswith("/depth.mjpg"):
                self._stream_mjpeg("depth")
            elif self.path.startswith("/status.json"):
                self._send_json(200, app.get_status_dict())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if not self.path.startswith("/api/"):
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            action = self.path[len("/api/") :].split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                params = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                params = {}
            try:
                resp = app.handle_api(action, params)
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, int(port)), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="HEBI A-2085-05G Standalone Ubuntu Real-Robot Solver")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="Local Control Center HTTP port (default: 8766)")
    parser.add_argument("--mock", action="store_true", help="Run in virtual mock hardware mode (no physical robot/camera required)")
    parser.add_argument("--no-camera", action="store_true", help="Run without Intel RealSense camera")
    args = parser.parse_args()

    app = StandaloneRealSolver(mock=args.mock, enable_camera=not args.no_camera)
    app.start()
    server = build_http_server(app, args.host, args.port)

    mode_str = "MOCK HARDWARE" if args.mock else "PHYSICAL HARDWARE"
    print("=" * 72, flush=True)
    print(f"  HEBI A-2085-05G Standalone Real-Robot Solver [{mode_str}]", flush=True)
    print(f"  Control Center : http://{args.host}:{args.port}", flush=True)
    print(f"  Control Loop   : {app.control_hz:.0f} Hz | Camera Ready: {app.camera_ready}", flush=True)
    print("  Press Ctrl+C to stop and safely release actuators.", flush=True)
    print("=" * 72, flush=True)

    def _sig_handler(_signum, _frame):
        print("\n[RealSolver] Shutting down safely...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
