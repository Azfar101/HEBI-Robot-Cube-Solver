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
from collections import deque
import json
import math
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Prevent OpenBLAS / OpenMP from spawning 16 busy-spinning worker threads that starve the 100 Hz HEBI loop!
for _env_k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import cv2
import numpy as np

cv2.setNumThreads(2)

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
from hebi_isaac.hand_eye_calibration import (
    EyeToHandSession,
    calibrate_table_from_hand_eye,
    save_calibration_to_yaml,
    solve_eye_to_hand,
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
          <button class="btn" onclick="api('calibrate_aruco')">Single-Shot Table ArUco</button>
        </div>
        <div id="toast" class="toast"></div>
      </div>

      <div class="card">
        <h3>1B. Eye-to-Hand + Front Table Calibration (Recommended)</h3>
        <div class="row">
          <a class="btn" href="/calibration_sheet.pdf" target="_blank" style="text-decoration:none;">Print 2-in-1 ArUco PDF</a>
          <button class="btn btn-amber" onclick="api('hand_eye_hold_cube', {hold:true})">Grip Cube (Hold)</button>
          <button class="btn" onclick="api('hand_eye_hold_cube', {hold:false})">Release Cube</button>
        </div>
        <div class="row" style="font-size:12px;color:var(--muted);">
          Cube ID <input id="he_cid" type="number" value="1" min="0" max="49" style="width:46px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" />
          mm <input id="he_cmm" type="number" value="35" min="15" max="100" step="0.5" style="width:52px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" />
          Table ID <input id="he_tid" type="number" value="0" min="0" max="49" style="width:46px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" />
          mm <input id="he_tmm" type="number" value="50" min="15" max="150" step="0.5" style="width:52px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" />
        </div>
        <div class="row">
          <button class="btn btn-primary" onclick="startHandEye()">Start Eye-to-Hand (Teach + Auto)</button>
          <button class="btn" onclick="api('hand_eye_capture')">Capture Pose</button>
          <button class="btn" onclick="api('hand_eye_undo')">Undo</button>
          <button class="btn" onclick="resetHandEye()">Reset</button>
          <button class="btn" onclick="api('hand_eye_stop')">Exit Cal</button>
        </div>
        <div class="row">
          <button class="btn btn-green" onclick="api('hand_eye_solve')">Solve Camera Pose</button>
          <button class="btn btn-green" onclick="calibrateTable()">Calibrate Table (ID 0) &amp; Save</button>
        </div>
        <div id="he_box" class="mono">Eye-to-Hand: Idle (0/12 poses)</div>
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
        <div class="row" style="font-size:12px;color:var(--muted);">
          <button class="btn btn-amber" onclick="api('auto_calibrate_gripper', {open_travel_rad: parseFloat(document.getElementById('grip_open_rad').value || '0.72')})">Auto-Home Gripper (Torque Close + Open)</button>
          Open Travel <input id="grip_open_rad" type="number" value="0.72" min="0.25" max="1.15" step="0.05" style="width:56px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" /> rad
        </div>
        <div class="row" style="font-size:12px;color:var(--muted);">
          Layer Z <input id="tw_lz_mm" type="number" value="38.0" min="25" max="62" step="1.0" style="width:48px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" /> mm
          Tilt <input id="tw_tilt_deg" type="number" value="50" min="35" max="65" step="1" style="width:44px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" />&deg;
          Press <input id="tw_fz_n" type="number" value="3.5" min="1.5" max="10.0" step="0.5" style="width:44px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" /> N
          Grip <input id="tw_grip_n" type="number" value="32.5" min="8" max="45" step="1.0" style="width:48px;background:#0d1117;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:2px 4px;" /> N
          <button class="btn" onclick="api('set_twist_params', {layer_grasp_z_mm: parseFloat(document.getElementById('tw_lz_mm').value), twist_tilt_deg: parseFloat(document.getElementById('tw_tilt_deg').value), twist_downforce_n: parseFloat(document.getElementById('tw_fz_n').value), grip_force_n: parseFloat(document.getElementById('tw_grip_n').value)})">Apply &amp; Save</button>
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
let twistInputsInit = false;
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

function getCalParams() {
  return {
    cube_marker_id: parseInt(document.getElementById("he_cid").value || "1", 10),
    cube_marker_mm: parseFloat(document.getElementById("he_cmm").value || "35"),
    table_marker_id: parseInt(document.getElementById("he_tid").value || "0", 10),
    table_marker_mm: parseFloat(document.getElementById("he_tmm").value || "50"),
  };
}
function startHandEye() {
  api("hand_eye_start", Object.assign(getCalParams(), {hold_cube: true, teach_mode: true}));
}
function resetHandEye() {
  api("hand_eye_reset", getCalParams());
}
function calibrateTable() {
  api("hand_eye_calibrate_table", getCalParams());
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
    if (!twistInputsInit && s.twist_params) {
      twistInputsInit = true;
      document.getElementById("tw_lz_mm").value = s.twist_params.layer_grasp_z_mm;
      document.getElementById("tw_tilt_deg").value = s.twist_params.twist_tilt_deg;
      document.getElementById("tw_fz_n").value = s.twist_params.twist_downforce_n;
      if (s.twist_params.grip_force_n != null) document.getElementById("tw_grip_n").value = s.twist_params.grip_force_n;
    }
    document.getElementById("vision_box").textContent = s.vision_summary;
    document.getElementById("scan_box").textContent = s.scan_summary;
    document.getElementById("telem_box").textContent = s.telemetry_summary;

    if (s.hand_eye) {
      const h = s.hand_eye;
      const lines = [
        `Mode: ${h.active ? "ACTIVE (Auto-Capture)" : "Idle"} | Poses: ${h.num_samples}/${h.target_samples} | Spread R/P/Y: [${h.spread_deg.join(", ")}] deg`,
        `Markers: Cube ID${h.cube_marker_id} (${h.cube_visible ? "VISIBLE" : "not seen"}) | Table ID${h.table_marker_id} (${h.table_visible ? "VISIBLE" : "not seen"})`,
        `Hint: ${h.hint}`
      ];
      if (h.hand_eye) {
        const r = h.hand_eye;
        lines.push(`Camera Solve [${r.quality}]: ${r.reproj_rmse_px} px | ${r.trans_rmse_mm} mm | ${r.rot_rmse_deg} deg (${r.num_inliers}/${r.num_total} inliers) | Cam XYZ=${JSON.stringify(r.cam_in_base_xyz)}`);
        if (r.warnings && r.warnings.length) lines.push("WARN: " + r.warnings.join(" | "));
      }
      if (h.table) {
        const t = h.table;
        lines.push(`Table [${t.method}]: Base above table = ${t.base_offset_z_mm} mm | Tilt = ${t.table_tilt_deg} deg` + (t.aruco_vs_depth_mm != null ? ` | Depth check = ${t.aruco_vs_depth_mm} mm` : ""));
        if (t.warnings && t.warnings.length) lines.push("WARN: " + t.warnings.join(" | "));
      }
      document.getElementById("he_box").textContent = lines.join("\n");
    }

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
        self._recent_frames: deque = deque(maxlen=12)
        self._auto_solve_after_scan: bool = False
        self.hand_eye = EyeToHandSession(
            cube_marker_id=int(cam_cfg.get("cube_aruco_id", 1)),
            cube_marker_size_m=float(cam_cfg.get("cube_aruco_size_m", 0.035)),
            table_marker_id=int(cam_cfg.get("table_aruco_id", 0)),
            table_marker_size_m=float(cam_cfg.get("aruco_marker_size_m", 0.050)),
            target_samples=12,
        )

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
        with self._cam_lock:
            frame = self._recent_frames[-1] if self._recent_frames else None
        if frame is not None:
            rgb, depth = frame
        else:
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
        next_tick = last_t + dt_nom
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
                        grasp_check_cb=self.robot.check_cube_grasped,
                        effort_cb=self.robot.get_cached_joint_efforts,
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
                    downforce_n = float(self.manipulator.active_downforce_n) if self.manipulator.is_busy else 0.0
                    in_floor = bool(self.manipulator.is_in_floor_press) if self.manipulator.is_busy else False
                    override_q = self.robot.step_control(
                        q_des=self.commanded_q,
                        qd_des=self.commanded_qd,
                        gripper_rad=self.gripper_rad,
                        dt_s=dt,
                        extra_downforce_n=downforce_n,
                        allow_floor_contact=in_floor,
                    )
                    # Non-blocking cached feedback avoids double-waiting on get_next_feedback() (keeps 100 Hz!)
                    q_now = (
                        self.robot.get_cached_joint_positions()
                        if self.robot.mode != ControlBridgeMode.SIM_ONLY
                        else self.robot.get_real_joint_positions()
                    )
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

            now = time.perf_counter()
            if next_tick < now - 0.05:
                next_tick = now + dt_nom
            else:
                next_tick += dt_nom
            rem = next_tick - now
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

                with self._cam_lock:
                    self._recent_frames.append((rgb.copy(), depth.copy()))

                if self.hand_eye.active:
                    with self._hw_lock:
                        q_meas_cal = self.measured_q.copy()
                        rob_conn = bool(self.robot.is_connected)
                    K_mat = self.camera.get_intrinsics_matrix()
                    dist_c = getattr(self.camera, "_dist_coeffs", np.zeros(5, dtype=np.float64))
                    self.hand_eye.process_frame(
                        rgb=rgb,
                        depth_m=depth,
                        K=K_mat,
                        dist=dist_c,
                        q_measured=q_meas_cal,
                        kinematics=self.kinematics,
                        robot_connected=rob_conn,
                    )
                    vis_bgr = self.hand_eye.draw_overlay(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), K_mat, dist_c)
                    v_summary = f"[Eye-to-Hand Calibration Active]\n{self.hand_eye._status_hint}"
                else:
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

                if not self.hand_eye.active:
                    with self._hw_lock:
                        q_meas_ov = self.measured_q.copy()
                        rob_conn_ov = bool(self.robot.is_connected)
                    if rob_conn_ov:
                        try:
                            tcp_w, _, _ = self.kinematics.forward_kinematics(q_meas_ov)
                            T_cw = self.camera.get_extrinsics_world_to_cam()
                            K_ov = self.camera.get_intrinsics_matrix()
                            p_c = (T_cw @ np.array([tcp_w[0], tcp_w[1], tcp_w[2], 1.0], dtype=np.float64))[:3]
                            if float(p_c[2]) > 0.08:
                                u_tcp = int(round(float(K_ov[0, 0] * p_c[0] / p_c[2] + K_ov[0, 2])))
                                v_tcp = int(round(float(K_ov[1, 1] * p_c[1] / p_c[2] + K_ov[1, 2])))
                                if 0 <= u_tcp < vis_bgr.shape[1] and 0 <= v_tcp < vis_bgr.shape[0]:
                                    cv2.circle(vis_bgr, (u_tcp, v_tcp), 9, (255, 0, 255), 2, cv2.LINE_AA)
                                    cv2.drawMarker(vis_bgr, (u_tcp, v_tcp), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
                                    cv2.putText(
                                        vis_bgr,
                                        f"FK TCP Z={tcp_w[2]*1000:.0f}mm",
                                        (min(u_tcp + 12, vis_bgr.shape[1] - 150), max(20, v_tcp - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.52,
                                        (255, 0, 255),
                                        2,
                                        cv2.LINE_AA,
                                    )
                        except Exception:
                            pass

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
            f"Adaptive: {self.manipulator.last_adaptive_event}",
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
            real_grip_pos = self.robot.get_real_gripper_position(blocking=(connected and mode == "SIM_ONLY")) if connected else None

        ee_pos, _, _ = self.kinematics.forward_kinematics(q_meas)
        cam_clr_m, cam_part = self.kinematics.compute_camera_clearance(q_meas)
        cam_clr_str = (
            f" | Cam Clear: {cam_clr_m * 1000.0:+.0f} mm ({cam_part})"
            if cam_clr_m < 50.0
            else ""
        )
        grip_real_str = f" (spool: {real_grip_pos:+.3f} rad)" if real_grip_pos is not None else ""
        held_flag, held_diag = self.robot.check_cube_grasped() if connected else (None, "")
        grip_state_str = f" [{held_diag}]" if held_flag is not None else ""
        q_deg_str = ", ".join(f"{math.degrees(x):+6.1f}" for x in q_meas)
        telem_summary = (
            f"Measured Joints [deg]: [{q_deg_str}]\n"
            f"TCP XYZ [m]:           [{ee_pos[0]:+.4f}, {ee_pos[1]:+.4f}, {ee_pos[2]:+.4f}]  | Gripper: {self.gripper_rad:.2f} rad{grip_real_str}{grip_state_str}{cam_clr_str}"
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
            "hand_eye": self.hand_eye.status_dict(),
            "twist_params": {
                "layer_grasp_z_mm": round((self.manipulator.z_layer_grasp - self.manipulator.table_z) * 1000.0, 1),
                "twist_tilt_deg": round(float(self.manipulator.twist_tilt_deg), 1),
                "twist_downforce_n": round(float(self.manipulator.twist_target_downforce_n), 1),
                "grip_force_n": round(float(self.robot.grip_force_n), 1),
            },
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
            self.kinematics.set_camera_extrinsics(T)
            if self.pose_estimator is not None:
                self.pose_estimator._refresh_camera_calibration()
                self.pose_estimator.reset_temporal_filter()
            return {
                "ok": True,
                "message": f"Calibrated & saved! Cam pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] m",
                "T_world_cam": T.tolist(),
            }

        if action == "hand_eye_start":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            cid = int(params.get("cube_marker_id", self.hand_eye.cube_marker_id))
            cmm = float(params.get("cube_marker_mm", self.hand_eye.cube_marker_size_m * 1000.0))
            tid = int(params.get("table_marker_id", self.hand_eye.table_marker_id))
            tmm = float(params.get("table_marker_mm", self.hand_eye.table_marker_size_m * 1000.0))
            hold_cube = bool(params.get("hold_cube", True))
            teach_mode = bool(params.get("teach_mode", True))

            self.hand_eye.cube_marker_id = cid
            self.hand_eye.cube_marker_size_m = cmm / 1000.0
            self.hand_eye.table_marker_id = tid
            self.hand_eye.table_marker_size_m = tmm / 1000.0

            with self._hw_lock:
                self.manipulator.cancel_all()
                if not self.robot.is_connected:
                    ok = self.robot.connect(align_to_pose=None)
                    if not ok:
                        return {"ok": False, "error": f"Could not connect arm: {self.robot.last_status_message}"}
                    q_now = self.robot.get_real_joint_positions()
                    if q_now is not None:
                        self.commanded_q = q_now.copy()
                        self.measured_q = q_now.copy()
                        self.commanded_qd[:] = 0.0
                if teach_mode:
                    self.robot.mode = ControlBridgeMode.REAL_TO_SIM
                    self.robot.last_status_message = "Active Mode: REAL_TO_SIM (Eye-to-Hand Teach)"
                if hold_cube:
                    self.gripper_rad = 0.53
                    self.robot.hold_gripper_in_teach = True
            self.hand_eye.active = True
            self.hand_eye.auto_capture = True
            return {
                "ok": True,
                "message": f"Eye-to-Hand active (Cube ID {cid}, {cmm:.0f} mm). Move arm in Teach mode & pause at ~12 angles.",
            }

        if action == "hand_eye_hold_cube":
            hold = bool(params.get("hold", True))
            with self._hw_lock:
                if not self.robot.is_connected:
                    ok = self.robot.connect(align_to_pose=None)
                    if not ok:
                        return {"ok": False, "error": f"Connect arm first: {self.robot.last_status_message}"}
                if self.robot.mode == ControlBridgeMode.SIM_ONLY:
                    self.robot.mode = ControlBridgeMode.REAL_TO_SIM
                self.gripper_rad = 0.53 if hold else 0.02
                self.robot.hold_gripper_in_teach = True
            return {"ok": True, "message": "Gripper clamping cube (-5 Nm) in Teach mode." if hold else "Gripper opened (+1 Nm)."}

        if action == "hand_eye_capture":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            with self._cam_lock:
                if not self._recent_frames:
                    return {"ok": False, "error": "No camera frame available yet."}
                rgb, depth = self._recent_frames[-1]
            with self._hw_lock:
                if not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Arm first before capturing."}
                q_meas = self.measured_q.copy()
            K_mat = self.camera.get_intrinsics_matrix()
            dist_c = getattr(self.camera, "_dist_coeffs", np.zeros(5, dtype=np.float64))
            try:
                sample = self.hand_eye.capture_manual(rgb, depth, K_mat, dist_c, q_meas, self.kinematics)
                return {
                    "ok": True,
                    "message": f"Captured pose #{len(self.hand_eye.samples)} (reproj={sample.reproj_rmse_px:.2f} px)",
                }
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        if action == "hand_eye_undo":
            if not self.hand_eye.samples:
                return {"ok": False, "error": "No captured poses to undo."}
            self.hand_eye.samples.pop()
            self.hand_eye.hand_eye_result = None
            return {"ok": True, "message": f"Removed last pose ({len(self.hand_eye.samples)} remaining)."}

        if action == "hand_eye_reset":
            self.hand_eye.reset(
                cube_marker_id=params.get("cube_marker_id"),
                cube_marker_size_m=(float(params["cube_marker_mm"]) / 1000.0) if "cube_marker_mm" in params else None,
                table_marker_id=params.get("table_marker_id"),
                table_marker_size_m=(float(params["table_marker_mm"]) / 1000.0) if "table_marker_mm" in params else None,
            )
            return {"ok": True, "message": "Cleared all Eye-to-Hand calibration poses."}

        if action == "hand_eye_stop":
            self.hand_eye.active = False
            with self._hw_lock:
                self.robot.hold_gripper_in_teach = False
            return {"ok": True, "message": "Exited Eye-to-Hand calibration mode."}

        if action == "hand_eye_solve":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            K_mat = self.camera.get_intrinsics_matrix()
            dist_c = getattr(self.camera, "_dist_coeffs", np.zeros(5, dtype=np.float64))
            try:
                res = solve_eye_to_hand(
                    samples=self.hand_eye.samples,
                    K=K_mat,
                    dist_coeffs=dist_c,
                    marker_size_m=self.hand_eye.cube_marker_size_m,
                    min_samples=6,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            self.hand_eye.hand_eye_result = res
            # Preview updated camera pose using current base_offset_z until Step 4 calibrates table
            T_world_preview = res.T_base_cam.copy()
            T_world_preview[2, 3] += float(self.kinematics.base_offset[2])
            self.camera.set_extrinsics_cam_to_world(T_world_preview)
            self.kinematics.set_camera_extrinsics(T_world_preview)
            if self.pose_estimator is not None:
                self.pose_estimator._refresh_camera_calibration()
                self.pose_estimator.reset_temporal_filter()
            return {
                "ok": True,
                "message": (
                    f"Solved [{res.quality}]! Reproj={res.reproj_rmse_px:.2f} px | "
                    f"Consistency={res.trans_rmse_mm:.1f} mm, {res.rot_rmse_deg:.2f} deg "
                    f"({res.num_inliers}/{res.num_total} inliers). Now lay Table ID {self.hand_eye.table_marker_id} flat and click Calibrate Table."
                ),
                "result": self.hand_eye.status_dict().get("hand_eye"),
            }

        if action == "hand_eye_calibrate_table":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            if self.hand_eye.hand_eye_result is None:
                return {"ok": False, "error": "Run 'Solve Camera Pose' first before calibrating the table."}
            tid = int(params.get("table_marker_id", self.hand_eye.table_marker_id))
            tmm = float(params.get("table_marker_mm", self.hand_eye.table_marker_size_m * 1000.0))
            self.hand_eye.table_marker_id = tid
            self.hand_eye.table_marker_size_m = tmm / 1000.0

            with self._cam_lock:
                frames = list(self._recent_frames)
            if not frames:
                return {"ok": False, "error": "No camera frames buffered yet."}
            K_mat = self.camera.get_intrinsics_matrix()
            dist_c = getattr(self.camera, "_dist_coeffs", np.zeros(5, dtype=np.float64))
            try:
                tbl = calibrate_table_from_hand_eye(
                    T_base_cam=self.hand_eye.hand_eye_result.T_base_cam,
                    frames=frames,
                    K=K_mat,
                    dist_coeffs=dist_c,
                    table_marker_id=tid,
                    table_marker_size_m=tmm / 1000.0,
                    allow_depth_fallback=True,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

            self.hand_eye.table_result = tbl
            self.hand_eye.active = False
            with self._hw_lock:
                self.robot.hold_gripper_in_teach = False
                self.kinematics.base_offset[2] = float(tbl.base_offset_z_m)
            self.camera.set_extrinsics_cam_to_world(tbl.T_world_cam)
            self.kinematics.set_camera_extrinsics(tbl.T_world_cam)
            if self.pose_estimator is not None:
                self.pose_estimator.table_z_m = 0.0
                self.pose_estimator._refresh_camera_calibration()
                self.pose_estimator.reset_temporal_filter()

            save_calibration_to_yaml(
                yaml_path=DEFAULT_SIM2REAL_YAML,
                T_world_cam=tbl.T_world_cam,
                base_offset_z_m=tbl.base_offset_z_m,
            )
            cam_w = tbl.T_world_cam[:3, 3]
            return {
                "ok": True,
                "message": (
                    f"Table calibrated ({tbl.method}) & saved! Base height above table = {tbl.base_offset_z_m * 1000.0:+.1f} mm | "
                    f"Tilt = {tbl.table_tilt_deg:.2f} deg | Cam World XYZ = [{cam_w[0]:.3f}, {cam_w[1]:.3f}, {cam_w[2]:.3f}] m"
                ),
                "table": self.hand_eye.status_dict().get("table"),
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

        if action == "set_twist_params":
            lz_mm = float(np.clip(float(params.get("layer_grasp_z_mm", 38.0)), 25.0, 62.0))
            tilt_deg = float(np.clip(float(params.get("twist_tilt_deg", 50.0)), 35.0, 65.0))
            fz_n = float(np.clip(float(params.get("twist_downforce_n", 3.5)), 1.5, 10.0))
            grip_n = float(np.clip(float(params.get("grip_force_n", self.robot.grip_force_n)), 8.0, 45.0))
            with self._hw_lock:
                self.manipulator.z_layer_grasp = self.manipulator.table_z + (lz_mm / 1000.0)
                self.manipulator.twist_tilt_deg = tilt_deg
                self.manipulator.twist_target_downforce_n = fz_n
                grip_n, tau_cap = self.robot.set_grip_force_n(grip_n)
            import yaml
            data = {}
            if DEFAULT_SIM2REAL_YAML.exists():
                with DEFAULT_SIM2REAL_YAML.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            ws = data.setdefault("workspace", {})
            ws["layer_grasp_z_m"] = round(lz_mm / 1000.0, 4)
            ws["twist_tilt_deg"] = round(tilt_deg, 1)
            ws["twist_target_downforce_n"] = round(fz_n, 2)
            data.setdefault("gripper", {})["grip_force_n"] = round(grip_n, 1)
            with DEFAULT_SIM2REAL_YAML.open("w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            self.cfg = data
            return {
                "ok": True,
                "message": f"Updated live: Layer Z={lz_mm:.1f} mm, Tilt=-{tilt_deg:.0f} deg, Press={fz_n:.1f} N, Grip={grip_n:.1f} N ({tau_cap:.1f} Nm cap)",
            }

        if action == "auto_calibrate_gripper":
            with self._hw_lock:
                if not self.robot.is_connected:
                    ok = self.robot.connect(align_to_pose=None)
                    if not ok:
                        return {"ok": False, "error": f"Could not connect arm/gripper: {self.robot.last_status_message}"}
                    q_now = self.robot.get_real_joint_positions()
                    if q_now is not None:
                        self.commanded_q = q_now.copy()
                        self.measured_q = q_now.copy()
                        self.commanded_qd[:] = 0.0
                self.manipulator.cancel_all()
                open_travel = float(params.get("open_travel_rad", 0.72))
                try:
                    res = self.robot.auto_calibrate_gripper_torque(open_travel_rad=open_travel)
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}
                self.gripper_rad = 0.02

            import yaml
            data = {}
            if DEFAULT_SIM2REAL_YAML.exists():
                with DEFAULT_SIM2REAL_YAML.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            gcfg = data.setdefault("gripper", {})
            gcfg["real_closed_pos_rad"] = res["real_closed_pos_rad"]
            gcfg["real_open_pos_rad"] = res["real_open_pos_rad"]
            with DEFAULT_SIM2REAL_YAML.open("w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            self.cfg = data
            return {
                "ok": True,
                "message": (
                    f"Gripper auto-calibrated! Closed={res['real_closed_pos_rad']:+.3f} rad, "
                    f"Open={res['real_open_pos_rad']:+.3f} rad (travel={res['travel_rad']:.3f} rad, "
                    f"rest={res['resting_effort_nm']:+.2f} Nm, lim={res['pos_limit_state']} [2=Green])"
                ),
                "result": res,
            }

        if action in ("calibrate_gripper_open", "calibrate_gripper_closed"):
            is_open = action == "calibrate_gripper_open"
            with self._hw_lock:
                if not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Arm first (leave in SIM_ONLY so gripper is free to move by hand)."}
                g_pos = self.robot.get_real_gripper_position(blocking=True)
                if g_pos is None:
                    return {"ok": False, "error": "gripperSpool module not connected."}
                if is_open:
                    self.robot.set_gripper_calibration(open_pos_rad=g_pos)
                else:
                    self.robot.set_gripper_calibration(closed_pos_rad=g_pos)
            import yaml
            data = {}
            if DEFAULT_SIM2REAL_YAML.exists():
                with DEFAULT_SIM2REAL_YAML.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            key = "real_open_pos_rad" if is_open else "real_closed_pos_rad"
            data.setdefault("gripper", {})[key] = round(float(g_pos), 4)
            with DEFAULT_SIM2REAL_YAML.open("w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            self.cfg = data
            label = "OPEN" if is_open else "CLOSED"
            return {
                "ok": True,
                "message": f"Saved gripper {label} position = {g_pos:+.4f} rad (no hard-stop stall / no red LED!)",
            }

        if action == "reset_home":
            with self._hw_lock:
                self._auto_solve_after_scan = False
                if self.robot.is_connected:
                    self.commanded_q = self.measured_q.copy()
                    self.commanded_qd[:] = 0.0
                home_cfg = self.cfg.get("workspace", {}).get("home_joints_rad")
                if home_cfg is not None and len(home_cfg) == 5:
                    q_home = np.asarray(home_cfg, dtype=np.float64).copy()
                else:
                    q_home = self.kinematics.solve_5dof_pose(
                        np.array([0.38, 0.0, 0.16], dtype=np.float64), pitch_beta_deg=0.0, roll_gamma_deg=0.0
                    )
                self.manipulator.start_joint_move(q_home, gripper_rad=0.02, label="Home Pose", min_duration_s=1.8)
            return {"ok": True, "message": "Gliding smoothly to safe Home pose (TCP Z=+132 mm)"}

        if action == "cancel_action":
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.cancel_all()
            return {"ok": True, "message": "Cancelled active action"}

        if action == "action":
            act = ManipulationAction(str(params.get("action", "OBSERVE_CLEAR")))
            with self._hw_lock:
                if self.robot.is_connected and not self.manipulator.is_busy:
                    self.commanded_q = self.measured_q.copy()
                    self.commanded_qd[:] = 0.0
                self.manipulator.start_action(act, latest_estimate=self.last_pose_estimate)
            return {"ok": True, "message": f"Started {act.value}"}

        if action == "robot_move":
            mv = str(params.get("move", "")).strip()
            if not mv:
                return {"ok": False, "error": "Missing move token"}
            with self._hw_lock:
                if self.robot.is_connected and not self.manipulator.is_busy:
                    self.commanded_q = self.measured_q.copy()
                    self.commanded_qd[:] = 0.0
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
            elif self.path.startswith("/calibration_sheet.pdf"):
                pdf_path = WORKSPACE_ROOT / "assets" / "aruco_hand_eye_calibration_sheet.pdf"
                if pdf_path.exists():
                    body = pdf_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/pdf")
                    self.send_header("Content-Disposition", 'inline; filename="aruco_hand_eye_calibration_sheet.pdf"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()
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
