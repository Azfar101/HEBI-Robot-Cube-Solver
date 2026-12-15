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
from scipy.spatial.transform import Rotation as R

cv2.setNumThreads(2)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))
if str(WORKSPACE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))

from hebi_isaac.cube_pose_estimator import (
    CANONICAL_COLOR_ORDER,
    CANONICAL_FACE_COLORS,
    CANONICAL_FACE_ORDER,
    CANONICAL_NORMALS,
    FACE_GRIDS,
    ColorCalibrationProfile,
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
    AutoEyeToHandController,
    EyeToHandSession,
    calibrate_table_from_hand_eye,
    parse_marker_ids,
    save_calibration_to_yaml,
    solve_eye_to_hand,
)
from hebi_isaac.manipulator import ManipulationAction, RubiksManipulator
from hebi_isaac.real_hardware import ControlBridgeMode
from hebi_isaac.session_recorder import (
    DEFAULT_RECORDINGS_DIR,
    SessionRecorder,
    TelemetryRingBuffer,
    delete_recording,
    list_recordings,
    load_recording_as_telemetry_samples,
    make_telemetry_sample,
    render_transition_video,
    transcode_mp4_to_webm,
)

SOLVED_KOCIEMBA_STRING = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"


def _build_wca_cw_perms() -> Dict[str, List[int]]:
    """Precompute exact 54-sticker quarter-turn CW permutations from FACE_GRIDS."""
    slot_lookup: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    slots: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for f_i, f in enumerate(CANONICAL_FACE_ORDER):
        n = tuple(int(round(v)) for v in CANONICAL_NORMALS[f])
        for idx, coord in enumerate(FACE_GRIDS[f]):
            slot_lookup[(coord, n)] = f_i * 9 + idx
            slots.append((coord, n))

    perms: Dict[str, List[int]] = {}
    for f in CANONICAL_FACE_ORDER:
        axis = CANONICAL_NORMALS[f]
        # Physical WCA CW when looking at face `f` from outside = right-hand -90 deg around outward normal
        rot = R.from_rotvec(-axis * (math.pi * 0.5)).as_matrix()
        perm = list(range(54))
        for dst_idx, (coord, norm) in enumerate(slots):
            if int(round(float(np.dot(np.asarray(coord, dtype=np.float64), axis)))) == 1:
                src_coord = tuple(int(round(v)) for v in (rot.T @ np.asarray(coord, dtype=np.float64)))
                src_norm = tuple(int(round(v)) for v in (rot.T @ np.asarray(norm, dtype=np.float64)))
                perm[dst_idx] = slot_lookup[(src_coord, src_norm)]
        perms[f] = perm
    return perms


_WCA_CW_PERMS: Dict[str, List[int]] = _build_wca_cw_perms()


def apply_wca_move_to_aggregator(aggregator: CubeStateAggregator, move_token: str) -> bool:
    """Apply a single WCA face move (`U`, `U'`, `U2`, ...) to `aggregator` if it holds stickers."""
    clean = move_token.strip().upper()
    if not clean or clean[0] not in _WCA_CW_PERMS:
        return False
    if aggregator.total_scanned_stickers == 0:
        return False
    face = clean[0]
    suffix = clean[1:]
    turns = 2 if suffix == "2" else (3 if suffix == "'" else 1)
    perm = _WCA_CW_PERMS[face]

    flat_chars: List[Optional[str]] = []
    flat_colors: List[Optional[str]] = []
    for f in CANONICAL_FACE_ORDER:
        flat_chars.extend(aggregator.facelet_chars[f])
        flat_colors.extend(aggregator.facelet_colors[f])

    for _ in range(turns):
        flat_chars = [flat_chars[p] for p in perm]
        flat_colors = [flat_colors[p] for p in perm]

    for f_i, f in enumerate(CANONICAL_FACE_ORDER):
        aggregator.facelet_chars[f] = flat_chars[f_i * 9 : (f_i + 1) * 9]
        aggregator.facelet_colors[f] = flat_colors[f_i * 9 : (f_i + 1) * 9]
        if all(c is not None for c in aggregator.facelet_chars[f]):
            aggregator.scanned_faces.add(f)
        else:
            aggregator.scanned_faces.discard(f)
    return True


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
  .status-line { font-family: monospace; color: #7ee787; font-size: 12px; margin-top: 2px; }
  .toast { font-family: monospace; font-size: 12px; color: #58a6ff; min-height: 16px; margin-top: 2px; }
  .estop-group { display: flex; gap: 8px; align-items: center; }
  .btn { border: 1px solid var(--border); background: #21262d; color: var(--fg); padding: 6px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; transition: background 0.12s, border-color 0.12s; }
  .btn:hover { background: #30363d; }
  .btn-sm { padding: 4px 8px; font-size: 11px; }
  .btn-primary { background: #1f6feb; border-color: #388bfd; }
  .btn-primary:hover { background: #388bfd; }
  .btn-green { background: #238636; border-color: #2ea043; }
  .btn-green:hover { background: #2ea043; }
  .btn-amber { background: #9e6a03; border-color: #d29922; }
  .btn-amber:hover { background: #bb8009; }
  .btn-active { box-shadow: 0 0 0 1px #fff inset; }
  .btn-estop { background: var(--red); border-color: var(--red-hi); color: #fff; font-size: 14px; padding: 8px 16px; letter-spacing: 0.4px; }
  .btn-estop:hover { background: var(--red-hi); }
  .layout { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(320px, 1fr); gap: 12px; align-items: start; }
  @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; }
  .card-hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
  .card h3 { margin: 0; font-size: 13px; color: #f0b429; text-transform: uppercase; letter-spacing: 0.5px; }
  .cams { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 720px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { background: #000; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
  .cam-box .cap { padding: 4px 9px; background: #1c2128; font-size: 11px; color: var(--muted); border-bottom: 1px solid var(--border); }
  .cam-box img { width: 100%; height: auto; display: block; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 7px; align-items: center; }
  .row:last-child { margin-bottom: 0; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: pre-wrap; color: #c9d1d9; background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 7px 8px; }
  .move-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 5px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; font-family: monospace; }
  .pill-ok { background: rgba(46,160,67,0.2); color: #7ee787; border: 1px solid #2ea043; }
  .pill-warn { background: rgba(210,153,34,0.2); color: #f0b429; border: 1px solid #d29922; }
  .pill-err { background: rgba(218,54,51,0.25); color: #ff7b72; border: 1px solid #f85149; }
  label.chk { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; cursor: pointer; }
  .slider-row { display: grid; grid-template-columns: 88px 1fr 50px; gap: 8px; align-items: center; margin-bottom: 4px; }
  input[type=range] { width: 100%; }
  .num-inp { background: #0d1117; color: var(--fg); border: 1px solid var(--border); border-radius: 4px; padding: 2px 5px; font-size: 12px; }
  details.subsec { border-top: 1px solid var(--border); margin-top: 8px; padding-top: 7px; }
  details.subsec summary, details.card-collapse summary { cursor: pointer; font-weight: 600; color: #c9d1d9; font-size: 12px; list-style: none; display: flex; align-items: center; justify-content: space-between; }
  details.card-collapse summary { color: #f0b429; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; }
  details.subsec summary::after, details.card-collapse summary::after { content: "+"; font-family: monospace; font-size: 14px; color: var(--muted); }
  details[open] > summary::after { content: "-"; }
  details.subsec > .subbody, details.card-collapse > .subbody { margin-top: 8px; }

  /* Lightweight CSS 3D Cube & Manual Painter */
  .cube-panel { display: grid; grid-template-columns: 224px minmax(0, 1fr); gap: 12px; align-items: start; }
  @media (max-width: 720px) { .cube-panel { grid-template-columns: 1fr; } }
  .cube-stage {
    width: 220px; height: 210px; perspective: 640px;
    display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at center, #1b222c 0%, #0d1117 75%);
    border: 1px solid var(--border); border-radius: 8px;
    user-select: none; touch-action: none; cursor: grab;
  }
  .cube-stage:active { cursor: grabbing; }
  .cube-3d {
    width: 126px; height: 126px; position: relative;
    transform-style: preserve-3d;
    transform: rotateX(-26deg) rotateY(-38deg);
  }
  .cube-face {
    position: absolute; inset: 0;
    background: #10141a; border: 1px solid #2d3540; border-radius: 5px;
    padding: 4px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px;
    backface-visibility: hidden;
  }
  .f-F { transform: translateZ(63px); }
  .f-B { transform: rotateY(180deg) translateZ(63px); }
  .f-R { transform: rotateY(90deg) translateZ(63px); }
  .f-L { transform: rotateY(-90deg) translateZ(63px); }
  .f-U { transform: rotateX(90deg) translateZ(63px); }
  .f-D { transform: rotateX(-90deg) translateZ(63px); }
  .stk {
    border-radius: 4px; border: 1px solid rgba(0,0,0,0.55);
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 11px; cursor: pointer;
    transition: outline 0.08s;
  }
  .stk:not(.stk-center):hover { outline: 2px solid #fff; outline-offset: -1px; }
  .stk-center { cursor: default; font-size: 11px; box-shadow: inset 0 0 0 2px rgba(0,0,0,0.28); }
  .c-U { background: #f3f4f6; color: #111827; }
  .c-R { background: #2563eb; color: #ffffff; }
  .c-F { background: #dc2626; color: #ffffff; }
  .c-D { background: #facc15; color: #111827; }
  .c-L { background: #16a34a; color: #ffffff; }
  .c-B { background: #f97316; color: #111827; }
  .c-unk { background: #262c36; color: #8b949e; border: 1px dashed #4b5563; }

  .palette { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; margin-bottom: 8px; }
  .swatch {
    display: flex; align-items: center; justify-content: space-between; gap: 4px;
    padding: 4px 6px; border-radius: 6px; border: 1px solid var(--border);
    background: #21262d; color: var(--fg); cursor: pointer; font-size: 11px; font-weight: 600;
  }
  .swatch.active { border-color: #fff; box-shadow: 0 0 0 1px #fff; background: #2c333d; }
  .swatch-dot { width: 13px; height: 13px; border-radius: 3px; border: 1px solid rgba(0,0,0,0.5); flex-shrink: 0; }
  .swatch-cnt { font-family: monospace; font-size: 11px; color: var(--muted); }
  .swatch-cnt.ok { color: #7ee787; }
  .swatch-cnt.bad { color: #ff7b72; }
  .hint-xs { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .cal-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; margin-bottom: 8px; }
  .cal-row {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 5px 7px; border-radius: 6px; border: 1px solid var(--border); background: #0d1117;
  }
  .cal-lbl { display: flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 600; min-width: 0; }
  .cal-dot { width: 16px; height: 16px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.28); flex-shrink: 0; }
  .cal-meta { font-family: monospace; font-size: 10px; color: var(--muted); }

  /* Collapsible Robot Sensor & State Graphs + Session Recorder */
  .graphs-card { margin-top: 2px; }
  .graphs-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
  .tab-group { display: flex; flex-wrap: wrap; gap: 4px; }
  .btn-tab { padding: 4px 9px; font-size: 11px; background: #161b22; border: 1px solid var(--border); color: var(--muted); border-radius: 6px; cursor: pointer; font-weight: 600; }
  .btn-tab.active { background: #1f6feb; border-color: #388bfd; color: #fff; }
  .rec-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 8px 10px; background: #0d1117; border: 1px solid var(--border); border-radius: 6px; margin-bottom: 10px; }
  .rec-dot { width: 9px; height: 9px; border-radius: 50%; background: #484f58; display: inline-block; }
  .rec-dot.live { background: #f85149; box-shadow: 0 0 8px #f85149; animation: recPulse 1s infinite; }
  @keyframes recPulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
  .charts-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  @media (max-width: 980px) { .charts-grid { grid-template-columns: 1fr; } }
  .chart-box { background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; position: relative; }
  .chart-hdr { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #58a6ff; font-weight: 700; margin-bottom: 4px; }
  .chart-sub { font-family: monospace; font-size: 10px; color: var(--muted); font-weight: 400; }
  canvas.graph-cv { width: 100%; height: 215px; display: block; cursor: crosshair; }
  .rec-select { background: #161b22; color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 11px; max-width: 240px; }
  .txt-inp { background: #161b22; color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; width: 145px; }
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <div class="brand">HEBI A-2085-05G Real-Robot Solver</div>
      <div id="hw_line" class="status-line">Connecting to local solver...</div>
      <div id="toast" class="toast"></div>
    </div>
    <div class="estop-group">
      <button id="btn_toggle_graphs" class="btn btn-primary" onclick="toggleGraphsSection()">Hide Sensor Graphs</button>
      <span id="mode_pill" class="pill pill-warn">SIM_ONLY</span>
      <button class="btn btn-estop" onclick="api('trigger_estop', {reason:'Web UI Soft E-Stop'})">SOFT E-STOP</button>
      <button class="btn" onclick="api('clear_estop')">Clear E-Stop</button>
    </div>
  </div>

  <div class="layout">
    <div>
      <div class="card">
        <div class="card-hdr">
          <h3>Live Intel RealSense D435i RGB-D</h3>
          <div style="display:flex;gap:6px;align-items:center;">
            <button id="btn_cam_lock" class="btn btn-sm" onclick="toggleCamLock()">Lock AE/WB</button>
            <span id="cam_badge" class="pill pill-warn">Camera</span>
          </div>
        </div>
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
        <div class="card-hdr">
          <h3>Cube State, Manual Color &amp; Solve</h3>
          <span id="cube_valid_pill" class="pill pill-warn">0/54</span>
        </div>
        <div class="cube-panel">
          <div>
            <div id="cube_stage" class="cube-stage" title="Drag to rotate 3D cube. Click sticker to paint.">
              <div id="cube_3d" class="cube-3d"></div>
            </div>
            <div class="row" style="margin-top:6px;justify-content:space-between;">
              <button class="btn btn-sm" onclick="setCubeView(-26, -38)">Top-Front</button>
              <button class="btn btn-sm" onclick="setCubeView(28, 142)">Bot-Back</button>
              <button class="btn btn-sm" onclick="snapToRealView()">Sync View</button>
            </div>
            <div id="real_orient_line" class="hint-xs" style="font-family:monospace;">Real Pose: waiting...</div>
          </div>

          <div>
            <div id="palette" class="palette"></div>
            <div class="hint-xs" style="margin-bottom:8px;">Click any sticker on 3D cube to paint (Right-click to clear, Drag to orbit, Keys 1-6). Centers U/R/F/D/L/B are fixed.</div>
            <div class="row">
              <button class="btn btn-primary" onclick="api('scan_full_cube')">Scan Cube</button>
              <button class="btn btn-primary" onclick="api('scan_missing')">Scan Missing</button>
              <button class="btn btn-green" onclick="api('solve_scanned')">Solve</button>
              <button class="btn btn-green" onclick="api('scan_and_solve')">Scan &amp; Solve</button>
            </div>
            <div class="row">
              <button class="btn btn-sm" onclick="api('repair_cube_state')">Auto-Fix Colors</button>
              <button class="btn btn-sm" onclick="api('set_cube_preset', {preset:'solved'})">Set Solved</button>
              <button class="btn btn-sm" onclick="api('reset_scan')">Clear</button>
            </div>
            <div id="scan_box" class="mono" style="margin-top:6px;">Manipulator: Idle</div>
          </div>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <div class="card-hdr">
          <h3>1. Arm Hardware, Mode &amp; Telemetry</h3>
          <span id="conn_pill" class="pill pill-warn">DISCONNECTED</span>
        </div>
        <div class="row">
          <button class="btn" onclick="api('scan_network')">Scan</button>
          <button id="btn_connect" class="btn btn-primary" onclick="api('connect')">Connect Arm</button>
          <button class="btn" onclick="api('disconnect')">Disconnect</button>
          <label class="chk" style="margin-left:auto;"><input id="gas_spring_cb" type="checkbox" onchange="api('set_gas_spring', {enabled:this.checked})" /> Gas Spring (-7 Nm)</label>
        </div>
        <div class="row">
          <button id="mode_SIM_ONLY" class="btn" onclick="api('set_mode', {mode:'SIM_ONLY'})">SIM_ONLY</button>
          <button id="mode_REAL_TO_SIM" class="btn btn-amber" onclick="api('set_mode', {mode:'REAL_TO_SIM'})">REAL_TO_SIM (Teach)</button>
          <button id="mode_SIM_TO_REAL" class="btn btn-green" onclick="api('set_mode', {mode:'SIM_TO_REAL'})">SIM_TO_REAL</button>
        </div>
        <div id="telem_box" class="mono">Joints: --</div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <h3>2. Arm Manipulation &amp; Face Twists</h3>
          <button class="btn btn-sm btn-amber" onclick="api('cancel_action')">Stop Action</button>
        </div>
        <div class="row">
          <button class="btn" onclick="api('reset_home')">Home</button>
          <button class="btn" onclick="api('action', {action:'OBSERVE_CLEAR'})">Park Clear</button>
          <button class="btn" onclick="api('action', {action:'HOVER'})">Hover</button>
          <button class="btn" onclick="api('action', {action:'ALIGN_CUBE'})">Align Cube</button>
          <button class="btn" onclick="api('action', {action:'PICK_AND_PLACE'})">Pick &amp; Place</button>
          <button class="btn btn-green" onclick="api('action', {action:'CELEBRATE'})">Celebrate</button>
        </div>
        <div class="row">
          <span style="font-size:12px;color:var(--muted);">Gripper:</span>
          <button class="btn btn-sm" onclick="api('set_gripper', {rad:0.02})">Open</button>
          <button class="btn btn-sm" onclick="api('set_gripper', {rad:0.53})">Clamp</button>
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

        <details class="subsec">
          <summary>Twist &amp; Gripper Tuning</summary>
          <div class="subbody">
            <div class="row" style="font-size:12px;color:var(--muted);">
              <button class="btn btn-sm btn-amber" onclick="api('auto_calibrate_gripper', {open_travel_rad: parseFloat(document.getElementById('grip_open_rad').value || '0.72')})">Auto-Home Gripper</button>
              Open Travel <input id="grip_open_rad" class="num-inp" type="number" value="0.72" min="0.25" max="1.15" step="0.05" style="width:54px;" /> rad
            </div>
            <div class="row" style="font-size:12px;color:var(--muted);">
              Z <input id="tw_lz_mm" class="num-inp" type="number" value="38.0" min="25" max="62" step="1.0" style="width:46px;" />mm
              Tilt <input id="tw_tilt_deg" class="num-inp" type="number" value="50" min="35" max="65" step="1" style="width:42px;" />&deg;
              Press <input id="tw_fz_n" class="num-inp" type="number" value="3.5" min="1.5" max="10.0" step="0.5" style="width:42px;" />N
              Grip <input id="tw_grip_n" class="num-inp" type="number" value="32.5" min="8" max="45" step="1.0" style="width:46px;" />N
              <button class="btn btn-sm" onclick="api('set_twist_params', {layer_grasp_z_mm: parseFloat(document.getElementById('tw_lz_mm').value), twist_tilt_deg: parseFloat(document.getElementById('tw_tilt_deg').value), twist_downforce_n: parseFloat(document.getElementById('tw_fz_n').value), grip_force_n: parseFloat(document.getElementById('tw_grip_n').value)})">Apply &amp; Save</button>
            </div>
          </div>
        </details>

        <details class="subsec">
          <summary>Manual Joint Jog [rad] (SIM_TO_REAL)</summary>
          <div id="sliders" class="subbody"></div>
        </details>
      </div>

      <details id="cal_card" class="card card-collapse">
        <summary>3. Camera &amp; Table Calibration</summary>
        <div class="subbody">
          <div class="row">
            <button class="btn btn-sm btn-primary" onclick="autoHandEyeHandover()">1. Handover (45&deg;, Open)</button>
            <button class="btn btn-sm btn-green" onclick="autoHandEyeStart()">2. Clamp &amp; Auto-Calibrate</button>
            <button class="btn btn-sm btn-amber" onclick="api('hand_eye_auto_stop')">Stop Auto</button>
            <button class="btn btn-sm" onclick="api('hand_eye_hold_cube', {hold:false})">Release Cube</button>
          </div>
          <div class="row" style="font-size:12px;color:var(--muted);">
            Cube IDs <input id="he_cids" class="num-inp" type="text" value="1,2" style="width:52px;" title="Comma-separated cube ArUco IDs (e.g. 1,2 for Front+Top)" />
            <input id="he_cmm" class="num-inp" type="number" value="35" min="15" max="100" step="0.5" style="width:46px;" />mm
            Table ID <input id="he_tid" class="num-inp" type="number" value="0" min="0" max="49" style="width:40px;" />
            <input id="he_tmm" class="num-inp" type="number" value="50" min="15" max="150" step="0.5" style="width:46px;" />mm
          </div>
          <details class="subsec" style="margin-top:4px;padding-top:5px;">
            <summary>Manual Teach Calibration &amp; ArUco Tools</summary>
            <div class="subbody">
              <div class="row">
                <a class="btn btn-sm" href="/calibration_sheet.pdf" target="_blank" style="text-decoration:none;">Print ArUco PDF</a>
                <button class="btn btn-sm" onclick="api('calibrate_aruco')">Quick Table ArUco</button>
                <button class="btn btn-sm btn-amber" onclick="api('hand_eye_hold_cube', {hold:true})">Hold Cube (Teach)</button>
              </div>
              <div class="row">
                <button class="btn btn-sm btn-primary" onclick="startHandEye()">Start Teach Cal</button>
                <button class="btn btn-sm" onclick="api('hand_eye_capture')">Capture</button>
                <button class="btn btn-sm" onclick="api('hand_eye_undo')">Undo</button>
                <button class="btn btn-sm" onclick="resetHandEye()">Reset</button>
                <button class="btn btn-sm" onclick="api('hand_eye_stop')">Exit</button>
              </div>
              <div class="row">
                <button class="btn btn-sm btn-green" onclick="api('hand_eye_solve')">Solve Cam Pose</button>
                <button class="btn btn-sm btn-green" onclick="calibrateTable()">Calibrate Table &amp; Save</button>
              </div>
            </div>
          </details>
          <div id="he_box" class="mono" style="margin-top:6px;">Eye-to-Hand: Idle (Cube IDs 1,2 | Table ID 0)</div>
        </div>
      </details>

      <details id="color_cal_card" class="card card-collapse">
        <summary>4. Color Calibration (CIE Lab) <span id="color_cal_pill" class="pill pill-warn" style="margin-left:auto;margin-right:8px;">0/6</span></summary>
        <div class="subbody">
          <div class="row">
            <button class="btn btn-sm btn-primary" onclick="api('color_cal_auto_solved')">Auto-Calibrate (Solved Cube)</button>
            <button class="btn btn-sm btn-green" onclick="api('color_cal_save')">Save</button>
            <button class="btn btn-sm" onclick="api('color_cal_reset')">Reset</button>
            <label class="chk" style="margin-left:auto;"><input id="cal_center_only" type="checkbox" /> Center Only (Scrambled)</label>
          </div>
          <div id="color_cal_grid" class="cal-grid"></div>
          <div id="color_cal_box" class="mono">Color Calibration: Uncalibrated (using Hue fallback)</div>
        </div>
      </details>
    </div>
  </div>

  <details id="graphs_card" class="card card-collapse graphs-card" open>
    <summary>
      <span>5. Robot Sensor &amp; State Graphs + Run Recorder (Isaac Sim Replay &amp; Video Export)</span>
      <span style="display:inline-flex;align-items:center;gap:8px;margin-left:auto;margin-right:8px;">
        <span id="rec_badge" class="pill pill-warn">IDLE</span>
      </span>
    </summary>
    <div class="subbody">
      <div class="rec-bar">
        <span id="rec_dot" class="rec-dot"></span>
        <input id="rec_label_inp" class="txt-inp" type="text" placeholder="Run label (e.g. solve_01)" />
        <button id="btn_rec_start" class="btn btn-sm btn-green" onclick="startRecording()">Start Recording</button>
        <button id="btn_rec_stop" class="btn btn-sm btn-estop" style="font-size:11px;padding:4px 10px;" onclick="stopRecording()">Stop &amp; Save</button>
        <span id="rec_stats_txt" style="font-family:monospace;font-size:11px;color:var(--muted);">0.0s | 0 samples | 0 frames</span>

        <span style="margin-left:auto;display:inline-flex;flex-wrap:wrap;gap:5px;align-items:center;">
          <select id="rec_select" class="rec-select" title="Saved Recordings"></select>
          <button class="btn btn-sm" onclick="refreshRecordingsList()">Refresh</button>
          <button class="btn btn-sm btn-primary" onclick="loadSelectedRecording()">Plot Saved</button>
          <button id="btn_live_mode" class="btn btn-sm btn-amber" onclick="switchToLiveGraphs()" style="display:none;">Back to Live</button>
          <a id="lnk_dl_csv" class="btn btn-sm" href="#" target="_blank" style="text-decoration:none;display:none;">CSV</a>
          <a id="lnk_dl_png" class="btn btn-sm" href="#" target="_blank" style="text-decoration:none;display:none;">Chart PNG</a>
          <a id="lnk_dl_real" class="btn btn-sm" href="#" target="_blank" style="text-decoration:none;display:none;">Real POV</a>
          <a id="lnk_dl_trans" class="btn btn-sm btn-green" href="#" target="_blank" style="text-decoration:none;display:none;">Transition MP4</a>
          <button class="btn btn-sm" onclick="renderSelectedTransitionVideo()">Render Video</button>
        </span>
      </div>

      <div id="replay_hint_line" class="hint-xs" style="font-family:monospace;margin-bottom:8px;">
        Tip: Record a run here, then reconstruct it in Isaac Sim via: python3 run_simulation.py --replay recordings/&lt;session_id&gt; --headless-replay
      </div>

      <div class="graphs-toolbar">
        <div class="tab-group">
          <button class="btn-tab active" data-gtab="overview" onclick="setGraphTab('overview')">Overview (All)</button>
          <button class="btn-tab" data-gtab="joints" onclick="setGraphTab('joints')">Joints (Pos &amp; Err)</button>
          <button class="btn-tab" data-gtab="dynamics" onclick="setGraphTab('dynamics')">Velocities &amp; Torques</button>
          <button class="btn-tab" data-gtab="cartesian" onclick="setGraphTab('cartesian')">TCP &amp; Gripper</button>
          <button class="btn-tab" data-gtab="vision" onclick="setGraphTab('vision')">Vision 6D &amp; Cube</button>
          <button class="btn-tab" data-gtab="health" onclick="setGraphTab('health')">Power &amp; Thermal</button>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:5px;align-items:center;">
          <span style="font-size:11px;color:var(--muted);">Window:</span>
          <button class="btn-tab" data-gwin="10" onclick="setGraphWindow(10)">10s</button>
          <button class="btn-tab active" data-gwin="30" onclick="setGraphWindow(30)">30s</button>
          <button class="btn-tab" data-gwin="60" onclick="setGraphWindow(60)">60s</button>
          <button class="btn-tab" data-gwin="0" onclick="setGraphWindow(0)">All</button>
          <button id="btn_graph_deg" class="btn btn-sm" onclick="toggleGraphUnits()">Units: deg</button>
          <button id="btn_graph_pause" class="btn btn-sm" onclick="toggleGraphPause()">Pause</button>
          <button class="btn btn-sm" onclick="clearLiveGraphs()">Clear</button>
          <button class="btn btn-sm btn-primary" onclick="exportChartsPng()">Export Plot PNG</button>
        </div>
      </div>

      <div id="charts_grid" class="charts-grid"></div>
    </div>
  </details>

<script>
const JOINT_NAMES = ["J1_base", "J2_shoulder", "J3_elbow", "J4_wrist1", "J6_wrist3"];
const J_MIN = [-3.0, -0.35, 0.25, -2.5, -3.14159];
const J_MAX = [3.0, 2.55, 2.85, 2.5, 3.14159];
const FACES = ["U", "R", "F", "D", "L", "B"];
const BRUSHES = [
  { char: "U", name: "White",  hex: "#f3f4f6" },
  { char: "R", name: "Blue",   hex: "#2563eb" },
  { char: "F", name: "Red",    hex: "#dc2626" },
  { char: "D", name: "Yellow", hex: "#facc15" },
  { char: "L", name: "Green",  hex: "#16a34a" },
  { char: "B", name: "Orange", hex: "#f97316" },
  { char: null, name: "Erase", hex: "#262c36" }
];

let draggingSlider = false;
let twistInputsInit = false;
let currentCmdQ = [0, 1.1, 1.35, 0, 0];
let activeBrush = "U";
let lastCubeVersion = -1;
let lastCubeState = null;
let lastCamLocked = false;
let rotX = -26, rotY = -38;
const stickerEls = {};
const CAL_COLORS = [
  { name: "White",  ch: "U", hex: "#f3f4f6" },
  { name: "Yellow", ch: "D", hex: "#facc15" },
  { name: "Blue",   ch: "R", hex: "#2563eb" },
  { name: "Green",  ch: "L", hex: "#16a34a" },
  { name: "Red",    ch: "F", hex: "#dc2626" },
  { name: "Orange", ch: "B", hex: "#f97316" }
];

function buildCube3D() {
  const cubeEl = document.getElementById("cube_3d");
  cubeEl.innerHTML = "";
  FACES.forEach((f) => {
    const faceEl = document.createElement("div");
    faceEl.className = `cube-face f-${f}`;
    stickerEls[f] = [];
    for (let idx = 0; idx < 9; idx++) {
      const stk = document.createElement("div");
      stk.className = idx === 4 ? `stk stk-center c-${f}` : "stk c-unk";
      stk.dataset.face = f;
      stk.dataset.idx = String(idx);
      stk.textContent = idx === 4 ? f : "";
      if (idx !== 4) {
        stk.addEventListener("contextmenu", (e) => {
          e.preventDefault();
          paintSticker(f, idx, null);
        });
      }
      faceEl.appendChild(stk);
      stickerEls[f].push(stk);
    }
    cubeEl.appendChild(faceEl);
  });

  // Lightweight drag-to-orbit + click-to-paint (zero rAF loop)
  const stage = document.getElementById("cube_stage");
  let dragging = false, moved = false, sx = 0, sy = 0, clickTarget = null;
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    dragging = true;
    moved = false;
    sx = e.clientX;
    sy = e.clientY;
    clickTarget = e.target.closest(".stk");
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - sx;
    const dy = e.clientY - sy;
    if (!moved && Math.hypot(dx, dy) > 5) moved = true;
    if (moved) {
      sx = e.clientX;
      sy = e.clientY;
      const sign = Math.cos(rotX * Math.PI / 180) >= 0 ? 1 : -1;
      rotY += dx * 0.55 * sign;
      rotX = Math.max(-179, Math.min(179, rotX - dy * 0.55));
      cubeEl.style.transform = `rotateX(${rotX.toFixed(1)}deg) rotateY(${rotY.toFixed(1)}deg)`;
    }
  });
  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    if (!moved && clickTarget && clickTarget.dataset.face) {
      const f = clickTarget.dataset.face;
      const idx = parseInt(clickTarget.dataset.idx, 10);
      if (idx !== 4) paintSticker(f, idx, activeBrush);
    }
    clickTarget = null;
  };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);
}

function setCubeView(rx, ry) {
  rotX = rx;
  rotY = ry;
  document.getElementById("cube_3d").style.transform = `rotateX(${rotX.toFixed(1)}deg) rotateY(${rotY.toFixed(1)}deg)`;
}

function snapToRealView() {
  if (lastCubeState && lastCubeState.real_view_rx_ry) {
    setCubeView(lastCubeState.real_view_rx_ry[0], lastCubeState.real_view_rx_ry[1]);
  }
}

function buildPalette() {
  const pal = document.getElementById("palette");
  pal.innerHTML = "";
  BRUSHES.forEach((b, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "swatch" + (b.char === activeBrush ? " active" : "");
    btn.dataset.char = b.char === null ? "ERASE" : b.char;
    const keyHint = idx < 6 ? `${idx + 1}.` : "";
    const label = b.char ? `${keyHint}${b.char}` : "Clear";
    const cntHtml = b.char ? `<span id="cnt_${b.char}" class="swatch-cnt">0/9</span>` : "";
    btn.innerHTML = `<span style="display:inline-flex;align-items:center;gap:4px;"><span class="swatch-dot" style="background:${b.hex};"></span>${label}</span>${cntHtml}`;
    btn.onclick = () => selectBrush(b.char);
    pal.appendChild(btn);
  });
}

function selectBrush(ch) {
  activeBrush = ch;
  document.querySelectorAll(".swatch").forEach((el) => {
    const match = (ch === null && el.dataset.char === "ERASE") || (el.dataset.char === ch);
    el.classList.toggle("active", match);
  });
}

function paintSticker(face, idx, ch) {
  // Optimistic instant visual update + sync to backend
  const el = stickerEls[face] && stickerEls[face][idx];
  if (el) {
    el.className = ch ? `stk c-${ch}` : "stk c-unk";
    el.textContent = ch || "?";
  }
  api("set_sticker", { face, index: idx, char: ch }, false);
}

function renderCubeState(cs) {
  if (!cs) return;
  lastCubeState = cs;
  const orient = document.getElementById("real_orient_line");
  if (orient) {
    const lockTxt = cs.real_pose_locked ? "LOCKED" : "est";
    orient.textContent = `Real (${lockTxt}): Top=${cs.real_top_face} | Front=${cs.real_front_face} | Floor=${cs.real_bottom_face}`;
  }

  if (cs.version === lastCubeVersion) return;
  lastCubeVersion = cs.version;

  FACES.forEach((f) => {
    const arr = (cs.faces && cs.faces[f]) || [];
    for (let i = 0; i < 9; i++) {
      const ch = arr[i];
      const el = stickerEls[f][i];
      if (!el) continue;
      if (i === 4) {
        el.className = `stk stk-center c-${f}`;
        el.textContent = f;
      } else if (ch && ch !== "?") {
        el.className = `stk c-${ch}`;
        el.textContent = ch;
      } else {
        el.className = "stk c-unk";
        el.textContent = "";
      }
    }
  });

  if (cs.color_counts) {
    FACES.forEach((f) => {
      const cntEl = document.getElementById(`cnt_${f}`);
      if (!cntEl) return;
      const n = cs.color_counts[f] || 0;
      cntEl.textContent = `${n}/9`;
      cntEl.className = "swatch-cnt" + (n === 9 ? " ok" : (n > 9 ? " bad" : ""));
    });
  }

  const vp = document.getElementById("cube_valid_pill");
  if (cs.kociemba_valid) {
    vp.textContent = cs.kociemba_moves === 0 ? "54/54 SOLVED" : `54/54 OK (${cs.kociemba_moves} moves)`;
    vp.className = "pill pill-ok";
  } else {
    vp.textContent = `${cs.scanned_count}/54` + (cs.kociemba_error ? ` | ${cs.kociemba_error}` : "");
    vp.className = cs.scanned_count === 54 ? "pill pill-err" : "pill pill-warn";
  }
}

document.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  const idx = parseInt(e.key, 10) - 1;
  if (idx >= 0 && idx < 6) selectBrush(BRUSHES[idx].char);
  else if (e.key === "0" || e.key === "Backspace") selectBrush(null);
});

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
  const rawIds = (document.getElementById("he_cids").value || "1,2").trim();
  const firstId = parseInt(rawIds.split(",")[0] || "1", 10);
  return {
    cube_marker_id: isNaN(firstId) ? 1 : firstId,
    cube_marker_ids: rawIds,
    cube_marker_mm: parseFloat(document.getElementById("he_cmm").value || "35"),
    table_marker_id: parseInt(document.getElementById("he_tid").value || "0", 10),
    table_marker_mm: parseFloat(document.getElementById("he_tmm").value || "50"),
  };
}
function autoHandEyeHandover() {
  api("hand_eye_auto_handover", getCalParams());
}
function autoHandEyeStart() {
  api("hand_eye_auto_start", getCalParams());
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

function toggleCamLock() {
  api("camera_lock_ae_wb", { lock: !lastCamLocked });
}

function buildColorCalGrid() {
  const g = document.getElementById("color_cal_grid");
  if (!g) return;
  g.innerHTML = "";
  CAL_COLORS.forEach((c) => {
    const row = document.createElement("div");
    row.className = "cal-row";
    row.innerHTML =
      `<div class="cal-lbl">` +
      `<span id="cal_dot_${c.name}" class="cal-dot" style="background:${c.hex};"></span>` +
      `<div><div>${c.name} (${c.ch})</div><div id="cal_meta_${c.name}" class="cal-meta">uncal</div></div>` +
      `</div>` +
      `<div style="display:flex;gap:4px;">` +
      `<button class="btn btn-sm" title="Capture current TOP face as ${c.name}" onclick="captureColorFace('${c.name}','top')">Top</button>` +
      `<button class="btn btn-sm" title="Capture current FRONT face as ${c.name}" onclick="captureColorFace('${c.name}','front')">Front</button>` +
      `</div>`;
    g.appendChild(row);
  });
}

function captureColorFace(colorName, surface) {
  const centerOnly = !!document.getElementById("cal_center_only").checked;
  api("color_cal_capture", { color: colorName, surface: surface, center_only: centerOnly });
}

function renderColorCalibration(cc, camSet) {
  if (!cc) return;
  const pill = document.getElementById("color_cal_pill");
  if (pill) {
    pill.textContent = cc.complete ? `6/6 ${cc.quality}` : `${cc.num_calibrated}/6`;
    pill.className = "pill " + (cc.complete ? (cc.quality === "TIGHT" ? "pill-warn" : "pill-ok") : "pill-warn");
  }
  CAL_COLORS.forEach((c) => {
    const info = cc.colors && cc.colors[c.name];
    const dot = document.getElementById(`cal_dot_${c.name}`);
    const meta = document.getElementById(`cal_meta_${c.name}`);
    if (!info || !dot || !meta) return;
    if (info.calibrated && info.rgb) {
      dot.style.background = `rgb(${info.rgb[0]},${info.rgb[1]},${info.rgb[2]})`;
      const t = info.counts ? info.counts.top : 0;
      const s = info.counts ? info.counts.side : 0;
      meta.textContent = `T:${t} S:${s}`;
      meta.style.color = "#7ee787";
    } else {
      dot.style.background = c.hex;
      meta.textContent = "uncal";
      meta.style.color = "#8b949e";
    }
  });
  const box = document.getElementById("color_cal_box");
  if (box) {
    const camStr = camSet && camSet.supported
      ? `Cam AE/WB: ${camSet.locked ? "LOCKED" : "AUTO"} (exp=${camSet.exposure ?? "--"}, gain=${camSet.gain ?? "--"}, wb=${camSet.white_balance ?? "--"}K)`
      : "Cam AE/WB: N/A";
    const sepStr = cc.num_calibrated >= 2
      ? `Min Lab Sep: ${cc.min_separation_de} dE (${cc.closest_pair})`
      : "Capture all 6 colors (Top & Front recommended) or click Auto-Calibrate on a solved cube.";
    box.textContent = `Status: ${cc.quality} | ${sepStr}\n${camStr}`;
  }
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
    if (!silent) refreshStatus();
    return data;
  } catch (e) {
    if (!silent) {
      document.getElementById("toast").textContent = "[ERR] " + e;
      document.getElementById("toast").style.color = "#ff7b72";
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

    const cp = document.getElementById("conn_pill");
    cp.textContent = s.connected ? "CONNECTED" : "DISCONNECTED";
    cp.className = "pill " + (s.connected ? "pill-ok" : "pill-warn");

    const camb = document.getElementById("cam_badge");
    camb.textContent = s.camera_ready ? `LIVE #${s.frame_id}` : "NO CAMERA";
    camb.className = "pill " + (s.camera_ready ? "pill-ok" : "pill-warn");

    if (s.camera_settings) {
      lastCamLocked = !!s.camera_settings.locked;
      const lockBtn = document.getElementById("btn_cam_lock");
      if (lockBtn) {
        lockBtn.textContent = lastCamLocked ? "AE/WB Locked" : "Lock AE/WB";
        lockBtn.classList.toggle("btn-amber", lastCamLocked);
      }
    }
    renderColorCalibration(s.color_calibration, s.camera_settings);

    ["SIM_ONLY", "REAL_TO_SIM", "SIM_TO_REAL"].forEach((m) => {
      const btn = document.getElementById("mode_" + m);
      if (btn) btn.classList.toggle("btn-active", s.mode === m);
    });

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

    renderCubeState(s.cube_state);

    if (s.hand_eye) {
      const h = s.hand_eye;
      if (h.active) document.getElementById("cal_card").open = true;
      const cids = h.cube_marker_ids || [h.cube_marker_id];
      const visIds = h.visible_cube_ids || [];
      const perMap = h.per_marker_samples || {};
      const perTxt = cids.map((id) => `ID${id}:${perMap[id] || 0}`).join(" ");
      const visTxt = cids.map((id) => `ID${id}:${visIds.includes(id) ? "OK" : "--"}`).join(" ");
      const a = s.auto_hand_eye;
      const modeStr = (a && a.state && a.state !== "IDLE")
        ? `AUTO (${a.state}${a.waypoint_total ? ` ${Math.min(a.waypoint_idx + 1, a.waypoint_total)}/${a.waypoint_total}` : ""})`
        : (h.active ? "ACTIVE (Teach)" : "Idle");
      const lines = [
        `Mode: ${modeStr} | Obs: ${h.num_samples} (${perTxt}) | Spread R/P/Y: [${h.spread_deg.join(", ")}] deg`,
        `Live Markers: Cube [${visTxt}] | Table ID${h.table_marker_id}: ${h.table_visible ? "OK" : "--"}`,
        `Status: ${(a && a.state && a.state !== "IDLE") ? a.message : h.hint}`
      ];
      if (h.hand_eye) {
        const r = h.hand_eye;
        const angTxt = r.inter_marker_angle_deg != null ? ` | Face1<->Face2=${r.inter_marker_angle_deg}deg` : "";
        lines.push(`Camera Solve [${r.quality}]: ${r.reproj_rmse_px} px | ${r.trans_rmse_mm} mm | ${r.rot_rmse_deg} deg${angTxt} (${r.num_inliers}/${r.num_total} inliers)`);
        if (r.warnings && r.warnings.length) lines.push("WARN: " + r.warnings.join(" | "));
      }
      if (h.table) {
        const t = h.table;
        lines.push(`Table [${t.method}]: BaseZ = ${t.base_offset_z_mm} mm | Tilt = ${t.table_tilt_deg} deg` + (t.aruco_vs_depth_mm != null ? ` | Depth check = ${t.aruco_vs_depth_mm} mm` : ""));
        if (t.warnings && t.warnings.length) lines.push("WARN: " + t.warnings.join(" | "));
      }
      document.getElementById("he_box").textContent = lines.join("\n");
    }

    if (s.recorder) {
      renderRecorderStatus(s.recorder);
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

// -------------------------------------------------------------------------
// Collapsible Robot Sensor & State Graphs + Session Recorder
// -------------------------------------------------------------------------
const J_COLORS = ["#58a6ff", "#7ee787", "#f0b429", "#ff7b72", "#d2a8ff"];
const J_SHORT = ["J1", "J2", "J3", "J4", "J6"];
let graphTab = "overview";
let graphWindowS = 30;
let graphUseDeg = true;
let graphPaused = false;
let graphViewingSaved = null;
let graphSamples = [];
let graphLastSeq = -1;
let savedRecList = [];
let graphsHidden = false;
let chartHoverX = null;

function initGraphsVisibility() {
  try {
    graphsHidden = localStorage.getItem("hebi_graphs_hidden") === "1";
  } catch (e) { graphsHidden = false; }
  applyGraphsVisibility();
  const card = document.getElementById("graphs_card");
  if (card) {
    card.addEventListener("toggle", () => {
      if (card.open && !graphsHidden) {
        buildChartBoxes();
        redrawAllCharts();
      }
    });
  }
}

function applyGraphsVisibility() {
  const card = document.getElementById("graphs_card");
  const btn = document.getElementById("btn_toggle_graphs");
  if (card) card.style.display = graphsHidden ? "none" : "block";
  if (btn) {
    btn.textContent = graphsHidden ? "Show Sensor Graphs" : "Hide Sensor Graphs";
    btn.classList.toggle("btn-primary", graphsHidden);
  }
}

function toggleGraphsSection() {
  graphsHidden = !graphsHidden;
  try { localStorage.setItem("hebi_graphs_hidden", graphsHidden ? "1" : "0"); } catch (e) {}
  applyGraphsVisibility();
  if (!graphsHidden) {
    const card = document.getElementById("graphs_card");
    if (card) card.open = true;
    buildChartBoxes();
    redrawAllCharts();
  }
}

function isGraphsVisible() {
  const card = document.getElementById("graphs_card");
  return !graphsHidden && card && card.open;
}

function setGraphTab(tab) {
  graphTab = tab;
  document.querySelectorAll(".btn-tab[data-gtab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.gtab === tab);
  });
  buildChartBoxes();
  redrawAllCharts();
}

function setGraphWindow(winS) {
  graphWindowS = winS;
  document.querySelectorAll(".btn-tab[data-gwin]").forEach((b) => {
    b.classList.toggle("active", parseInt(b.dataset.gwin, 10) === winS);
  });
  redrawAllCharts();
}

function toggleGraphUnits() {
  graphUseDeg = !graphUseDeg;
  document.getElementById("btn_graph_deg").textContent = "Units: " + (graphUseDeg ? "deg" : "rad");
  redrawAllCharts();
}

function toggleGraphPause() {
  graphPaused = !graphPaused;
  const b = document.getElementById("btn_graph_pause");
  b.textContent = graphPaused ? "Resume" : "Pause";
  b.classList.toggle("btn-amber", graphPaused);
}

function clearLiveGraphs() {
  graphSamples = [];
  graphLastSeq = -1;
  redrawAllCharts();
}

function getChartSpecs() {
  const angUnit = graphUseDeg ? "deg" : "rad";
  const angScale = graphUseDeg ? (180 / Math.PI) : 1.0;

  const mkPos = () => ({
    id: "cv_pos",
    title: `Arm Joint Positions (Solid=Meas, Dashed=Cmd) [${angUnit}]`,
    unit: angUnit,
    series: J_SHORT.flatMap((nm, i) => [
      { label: nm, color: J_COLORS[i], dashed: false, fn: (s) => s.q_meas ? s.q_meas[i] * angScale : null },
      { label: `${nm}_cmd`, color: J_COLORS[i], dashed: true, hideLegend: true, fn: (s) => s.q_cmd ? s.q_cmd[i] * angScale : null },
    ]),
  });

  const mkErr = () => ({
    id: "cv_err",
    title: "Joint Tracking Error |Cmd - Meas| [deg]",
    unit: "deg",
    series: J_SHORT.map((nm, i) => ({
      label: nm, color: J_COLORS[i], dashed: false, fn: (s) => s.q_err_deg ? s.q_err_deg[i] : null,
    })),
  });

  const mkVel = () => ({
    id: "cv_vel",
    title: "Arm Joint Velocities (Solid=Meas, Dashed=Cmd) [rad/s]",
    unit: "rad/s",
    series: J_SHORT.flatMap((nm, i) => [
      { label: nm, color: J_COLORS[i], dashed: false, fn: (s) => s.qd_meas ? s.qd_meas[i] : null },
      { label: `${nm}_cmd`, color: J_COLORS[i], dashed: true, hideLegend: true, fn: (s) => s.qd_cmd ? s.qd_cmd[i] : null },
    ]),
  });

  const mkEff = () => ({
    id: "cv_eff",
    title: "Joint Torques / Efforts (Solid=Meas, Dashed=GravComp) [Nm]",
    unit: "Nm",
    series: J_SHORT.flatMap((nm, i) => [
      { label: nm, color: J_COLORS[i], dashed: false, fn: (s) => s.effort_meas ? s.effort_meas[i] : null },
      { label: `${nm}_g`, color: J_COLORS[i], dashed: true, hideLegend: true, fn: (s) => s.effort_grav ? s.effort_grav[i] : null },
    ]),
  });

  const mkTcp = () => ({
    id: "cv_tcp",
    title: "End-Effector TCP Cartesian Position [mm]",
    unit: "mm",
    series: [
      { label: "TCP_X", color: "#ff7b72", fn: (s) => s.tcp_pos ? s.tcp_pos[0] * 1000 : null },
      { label: "TCP_Y", color: "#7ee787", fn: (s) => s.tcp_pos ? s.tcp_pos[1] * 1000 : null },
      { label: "TCP_Z", color: "#58a6ff", fn: (s) => s.tcp_pos ? s.tcp_pos[2] * 1000 : null },
    ],
  });

  const mkGrip = () => ({
    id: "cv_grip",
    title: "X5Parallel Gripper (Cmd/Spool [rad], Effort [Nm], Downforce [N])",
    unit: "val",
    series: [
      { label: "CmdRad", color: "#58a6ff", fn: (s) => s.gripper_cmd_rad },
      { label: "SpoolRad", color: "#7ee787", fn: (s) => s.gripper_real_pos_rad },
      { label: "EffortNm", color: "#f0b429", fn: (s) => s.gripper_effort_nm },
      { label: "PressN", color: "#ff7b72", fn: (s) => s.downforce_n },
    ],
  });

  const mkCubePos = () => ({
    id: "cv_cpos",
    title: "RealSense 6D Cube Position [mm] & Confidence (x100)",
    unit: "mm",
    series: [
      { label: "CubeX", color: "#ff7b72", fn: (s) => s.cube_pos ? s.cube_pos[0] * 1000 : null },
      { label: "CubeY", color: "#7ee787", fn: (s) => s.cube_pos ? s.cube_pos[1] * 1000 : null },
      { label: "CubeZ", color: "#58a6ff", fn: (s) => s.cube_pos ? s.cube_pos[2] * 1000 : null },
      { label: "Conf%", color: "#f0b429", dashed: true, fn: (s) => s.cube_confidence != null ? s.cube_confidence * 100 : null },
    ],
  });

  const mkCubeRot = () => ({
    id: "cv_crot",
    title: "Cube Orientation RPY [deg] & Scanned Stickers (/54)",
    unit: "deg",
    series: [
      { label: "Yaw", color: "#58a6ff", fn: (s) => s.cube_rpy_deg ? s.cube_rpy_deg[0] : null },
      { label: "Pitch", color: "#7ee787", fn: (s) => s.cube_rpy_deg ? s.cube_rpy_deg[1] : null },
      { label: "Roll", color: "#ff7b72", fn: (s) => s.cube_rpy_deg ? s.cube_rpy_deg[2] : null },
      { label: "Stickers", color: "#d2a8ff", dashed: true, fn: (s) => s.scanned_stickers },
    ],
  });

  const mkHealth = () => ({
    id: "cv_health",
    title: "Hardware Health: Bus Voltage [V], Peak Temp [C], Loop [Hz]",
    unit: "val",
    series: [
      { label: "Volt[V]", color: "#7ee787", fn: (s) => s.bus_voltage_v },
      { label: "Temp[C]", color: "#ff7b72", fn: (s) => s.max_temp_c },
      { label: "Loop[Hz]", color: "#58a6ff", fn: (s) => s.loop_hz },
    ],
  });

  if (graphTab === "joints") return [mkPos(), mkErr()];
  if (graphTab === "dynamics") return [mkVel(), mkEff()];
  if (graphTab === "cartesian") return [mkTcp(), mkGrip()];
  if (graphTab === "vision") return [mkCubePos(), mkCubeRot()];
  if (graphTab === "health") return [mkHealth(), mkErr()];
  return [mkPos(), mkEff(), mkTcp(), mkCubePos()];
}

function buildChartBoxes() {
  const grid = document.getElementById("charts_grid");
  if (!grid) return;
  const specs = getChartSpecs();
  grid.innerHTML = "";
  specs.forEach((sp) => {
    const box = document.createElement("div");
    box.className = "chart-box";
    box.innerHTML = `<div class="chart-hdr"><span>${sp.title}</span><span id="sub_${sp.id}" class="chart-sub">--</span></div><canvas id="${sp.id}" class="graph-cv"></canvas>`;
    grid.appendChild(box);
    const cv = box.querySelector("canvas");
    cv.addEventListener("mousemove", (e) => {
      const rect = cv.getBoundingClientRect();
      chartHoverX = (e.clientX - rect.left) / Math.max(rect.width, 1);
      redrawAllCharts();
    });
    cv.addEventListener("mouseleave", () => {
      chartHoverX = null;
      redrawAllCharts();
    });
  });
}

function getWindowedSamples() {
  if (!graphSamples.length) return [];
  if (graphWindowS <= 0) return graphSamples;
  const tMax = graphSamples[graphSamples.length - 1].t_s || 0;
  const tMin = tMax - graphWindowS;
  let lo = 0, hi = graphSamples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((graphSamples[mid].t_s || 0) < tMin) lo = mid + 1;
    else hi = mid;
  }
  return graphSamples.slice(lo);
}

function redrawAllCharts() {
  if (!isGraphsVisible()) return;
  const specs = getChartSpecs();
  const data = getWindowedSamples();
  specs.forEach((sp) => drawSingleChart(sp, data));
}

function drawSingleChart(spec, data) {
  const cv = document.getElementById(spec.id);
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const wCss = cv.clientWidth || 500;
  const hCss = cv.clientHeight || 215;
  if (cv.width !== Math.round(wCss * dpr) || cv.height !== Math.round(hCss * dpr)) {
    cv.width = Math.round(wCss * dpr);
    cv.height = Math.round(hCss * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, wCss, hCss);

  const padL = 46, padR = 12, padT = 18, padB = 22;
  const gw = Math.max(40, wCss - padL - padR);
  const gh = Math.max(40, hCss - padT - padB);

  // Compute bounds
  let vMin = Infinity, vMax = -Infinity;
  const computed = spec.series.map((ser) => {
    const vals = new Array(data.length);
    for (let i = 0; i < data.length; i++) {
      const v = ser.fn(data[i]);
      const ok = (v !== null && v !== undefined && Number.isFinite(v));
      vals[i] = ok ? v : null;
      if (ok) {
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
    }
    return vals;
  });

  if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
    vMin = -1; vMax = 1;
  } else if (Math.abs(vMax - vMin) < 1e-4) {
    vMin -= 1; vMax += 1;
  } else {
    const pad = 0.08 * (vMax - vMin);
    vMin -= pad; vMax += pad;
  }

  const t0 = data.length ? (data[0].t_s || 0) : 0;
  const t1 = data.length > 1 ? Math.max(t0 + 0.1, data[data.length - 1].t_s || 0) : t0 + 10;

  // Grid & Y labels
  ctx.font = "10px ui-monospace, monospace";
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const yy = padT + (k * gh) / 4;
    ctx.strokeStyle = "#21262d";
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + gw, yy); ctx.stroke();
    const yVal = vMax - (k * (vMax - vMin)) / 4;
    ctx.fillStyle = "#8b949e";
    ctx.textAlign = "right";
    ctx.fillText(Math.abs(yVal) >= 100 ? yVal.toFixed(0) : yVal.toFixed(1), padL - 5, yy + 3);
  }
  for (let k = 0; k <= 4; k++) {
    const xx = padL + (k * gw) / 4;
    ctx.strokeStyle = "#1b2028";
    ctx.beginPath(); ctx.moveTo(xx, padT); ctx.lineTo(xx, padT + gh); ctx.stroke();
    const tVal = t0 + (k * (t1 - t0)) / 4;
    ctx.fillStyle = "#8b949e";
    ctx.textAlign = "center";
    ctx.fillText(tVal.toFixed(1) + "s", xx, padT + gh + 14);
  }

  // Zero line if inside range
  if (vMin < 0 && vMax > 0) {
    const yZero = padT + gh - ((0 - vMin) / (vMax - vMin)) * gh;
    ctx.strokeStyle = "#30363d";
    ctx.beginPath(); ctx.moveTo(padL, yZero); ctx.lineTo(padL + gw, yZero); ctx.stroke();
  }

  // Plot traces
  spec.series.forEach((ser, sIdx) => {
    const vals = computed[sIdx];
    ctx.strokeStyle = ser.color;
    ctx.lineWidth = ser.dashed ? 1.2 : 1.7;
    ctx.setLineDash(ser.dashed ? [4, 3] : []);
    ctx.beginPath();
    let drawing = false;
    for (let i = 0; i < data.length; i++) {
      const v = vals[i];
      if (v === null) {
        drawing = false;
        continue;
      }
      const x = padL + (((data[i].t_s || 0) - t0) / (t1 - t0)) * gw;
      const y = padT + gh - ((v - vMin) / (vMax - vMin)) * gh;
      if (!drawing) { ctx.moveTo(x, y); drawing = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);

  // Legend at top
  let lx = padL + 4;
  ctx.textAlign = "left";
  let hoverIdx = data.length - 1;
  if (chartHoverX !== null && data.length > 0) {
    const px = chartHoverX * wCss;
    if (px >= padL && px <= padL + gw) {
      const tHover = t0 + ((px - padL) / gw) * (t1 - t0);
      let bestDist = Infinity;
      for (let i = 0; i < data.length; i++) {
        const d = Math.abs((data[i].t_s || 0) - tHover);
        if (d < bestDist) { bestDist = d; hoverIdx = i; }
      }
      const hx = padL + (((data[hoverIdx].t_s || 0) - t0) / (t1 - t0)) * gw;
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + gh); ctx.stroke();
    }
  }

  const subEl = document.getElementById("sub_" + spec.id);
  const legParts = [];
  spec.series.forEach((ser, sIdx) => {
    if (ser.hideLegend) return;
    const val = (hoverIdx >= 0 && computed[sIdx][hoverIdx] !== null) ? computed[sIdx][hoverIdx] : null;
    const vTxt = val !== null ? (Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(1)) : "--";
    legParts.push(`${ser.label}:${vTxt}`);
    ctx.fillStyle = ser.color;
    ctx.fillRect(lx, 5, 10, 3);
    ctx.fillStyle = "#c9d1d9";
    const lbl = `${ser.label}=${vTxt}`;
    ctx.fillText(lbl, lx + 13, 10);
    lx += ctx.measureText(lbl).width + 22;
  });
  if (subEl && data.length > 0 && hoverIdx >= 0) {
    const tag = graphViewingSaved ? `[SAVED: ${graphViewingSaved}] ` : "";
    subEl.textContent = `${tag}t=${(data[hoverIdx].t_s || 0).toFixed(2)}s | ${data[hoverIdx].action_state || "IDLE"}`;
  }
}

function exportChartsPng() {
  const cvs = Array.from(document.querySelectorAll("#charts_grid canvas.graph-cv"));
  if (!cvs.length) return;
  const cols = cvs.length > 1 ? 2 : 1;
  const rows = Math.ceil(cvs.length / cols);
  const cw = cvs[0].width;
  const ch = cvs[0].height;
  const out = document.createElement("canvas");
  out.width = cols * cw + (cols + 1) * 20;
  out.height = rows * (ch + 36) + 56;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#0d1117";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.fillStyle = "#58a6ff";
  ctx.font = "bold 20px system-ui, sans-serif";
  const srcTag = graphViewingSaved ? `Saved Run: ${graphViewingSaved}` : "Live Telemetry";
  ctx.fillText(`HEBI A-2085-05G Sensor & State Graphs (${srcTag})`, 20, 34);
  cvs.forEach((cv, idx) => {
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    const x = 20 + c * (cw + 20);
    const y = 52 + r * (ch + 36);
    const hdr = cv.parentElement.querySelector(".chart-hdr span");
    ctx.fillStyle = "#c9d1d9";
    ctx.font = "bold 14px system-ui, sans-serif";
    ctx.fillText(hdr ? hdr.textContent : "", x, y + 18);
    ctx.drawImage(cv, x, y + 26);
  });
  const a = document.createElement("a");
  a.download = `hebi_graphs_${graphViewingSaved || "live"}.png`;
  a.href = out.toDataURL("image/png");
  a.click();
}

async function pollTelemetryLoop() {
  if (!isGraphsVisible() || graphPaused || graphViewingSaved) return;
  try {
    const url = `/telemetry.json?since_seq=${graphLastSeq}&max_points=800`;
    const r = await fetch(url);
    const d = await r.json();
    if (d && Array.isArray(d.samples) && d.samples.length > 0) {
      if (graphLastSeq >= 0 && d.samples[0].seq <= graphLastSeq) {
        graphSamples = d.samples;
      } else {
        graphSamples = graphSamples.concat(d.samples);
        if (graphSamples.length > 3600) {
          graphSamples = graphSamples.slice(graphSamples.length - 3600);
        }
      }
      graphLastSeq = d.latest_seq;
      redrawAllCharts();
    }
  } catch (e) {}
}

function renderRecorderStatus(rec) {
  const dot = document.getElementById("rec_dot");
  const badge = document.getElementById("rec_badge");
  const stats = document.getElementById("rec_stats_txt");
  const btnStart = document.getElementById("btn_rec_start");
  const btnStop = document.getElementById("btn_rec_stop");
  if (!dot || !badge || !stats) return;
  if (rec.recording) {
    dot.classList.add("live");
    badge.textContent = `REC ${rec.elapsed_s.toFixed(1)}s`;
    badge.className = "pill pill-err";
    stats.textContent = `${rec.session_id} | ${rec.elapsed_s.toFixed(1)}s | ${rec.num_samples} samples | ${rec.num_frames} frames`;
    if (btnStart) btnStart.disabled = true;
    if (btnStop) btnStop.disabled = false;
  } else {
    dot.classList.remove("live");
    badge.textContent = "REC IDLE";
    badge.className = "pill pill-warn";
    if (btnStart) btnStart.disabled = false;
    if (btnStop) btnStop.disabled = true;
  }
}

async function startRecording() {
  const label = (document.getElementById("rec_label_inp").value || "").trim();
  await api("rec_start", { label });
}

async function stopRecording() {
  const res = await api("rec_stop", {});
  await refreshRecordingsList();
  if (res && res.result && res.result.session_id) {
    const sel = document.getElementById("rec_select");
    if (sel) sel.value = res.result.session_id;
    updateSelectedRecordingLinks();
  }
}

async function refreshRecordingsList() {
  const res = await api("rec_list", {}, true);
  if (!res || !res.ok) return;
  savedRecList = res.recordings || [];
  const sel = document.getElementById("rec_select");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML = "";
  if (!savedRecList.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(No saved recordings yet)";
    sel.appendChild(opt);
  } else {
    savedRecList.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.session_id;
      const tags = [
        `${Number(r.duration_s || 0).toFixed(1)}s`,
        `${r.num_frames || 0}f`,
        r.has_sim_pov ? "SIM" : "",
        r.has_transition_video ? "VID" : "",
      ].filter(Boolean).join(" ");
      opt.textContent = `${r.session_id} [${tags}]`;
      sel.appendChild(opt);
    });
    if (prev && savedRecList.some((r) => r.session_id === prev)) sel.value = prev;
  }
  updateSelectedRecordingLinks();
}

function updateSelectedRecordingLinks() {
  const sel = document.getElementById("rec_select");
  const sid = sel ? sel.value : "";
  const rec = savedRecList.find((r) => r.session_id === sid);
  const showLink = (id, show, href) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.style.display = show ? "inline-block" : "none";
    if (show) el.href = href;
  };
  showLink("lnk_dl_csv", !!sid, `/recordings/${encodeURIComponent(sid)}/telemetry.csv`);
  showLink("lnk_dl_png", !!(rec && rec.has_summary_chart), `/recordings/${encodeURIComponent(sid)}/telemetry_summary.png`);
  showLink("lnk_dl_real", !!(rec && (rec.has_real_pov_webm || rec.has_real_pov_mp4)), `/recordings/${encodeURIComponent(sid)}/real_pov.webm`);
  showLink("lnk_dl_trans", !!(rec && (rec.has_transition_webm || rec.has_transition_video)), `/recordings/${encodeURIComponent(sid)}/sim_to_real_transition.webm`);
  const hint = document.getElementById("replay_hint_line");
  if (hint && sid) {
    hint.textContent = `Reconstruct in Isaac Sim: python3 run_simulation.py --replay recordings/${sid} --headless-replay`;
  }
}

async function loadSelectedRecording() {
  const sid = document.getElementById("rec_select").value;
  if (!sid) return;
  const res = await api("rec_load", { session_id: sid });
  if (res && res.ok && Array.isArray(res.samples)) {
    graphViewingSaved = sid;
    graphSamples = res.samples;
    graphWindowS = 0;
    document.querySelectorAll(".btn-tab[data-gwin]").forEach((b) => {
      b.classList.toggle("active", parseInt(b.dataset.gwin, 10) === 0);
    });
    document.getElementById("btn_live_mode").style.display = "inline-block";
    redrawAllCharts();
  }
}

function switchToLiveGraphs() {
  graphViewingSaved = null;
  graphSamples = [];
  graphLastSeq = -1;
  graphWindowS = 30;
  document.querySelectorAll(".btn-tab[data-gwin]").forEach((b) => {
    b.classList.toggle("active", parseInt(b.dataset.gwin, 10) === 30);
  });
  document.getElementById("btn_live_mode").style.display = "none";
  redrawAllCharts();
}

async function renderSelectedTransitionVideo() {
  const sid = document.getElementById("rec_select").value;
  if (!sid) return;
  await api("rec_render_video", { session_id: sid, style: "showcase", show_hud: true });
  await refreshRecordingsList();
}

document.addEventListener("change", (e) => {
  if (e.target && e.target.id === "rec_select") updateSelectedRecordingLinks();
});

buildCube3D();
buildPalette();
buildSliders();
buildColorCalGrid();
initGraphsVisibility();
buildChartBoxes();
refreshRecordingsList();
setInterval(refreshStatus, 250);
setInterval(pollTelemetryLoop, 250);
window.addEventListener("resize", redrawAllCharts);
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
        self.color_calibration: ColorCalibrationProfile = ColorCalibrationProfile.load_from_yaml(
            DEFAULT_SIM2REAL_YAML
        )
        self.pose_estimator: Optional[RubiksCubePoseEstimator] = None
        self.state_aggregator: CubeStateAggregator = CubeStateAggregator(
            None, allow_topological_d_inference=False
        )
        self._init_camera_and_vision(cam_cfg, wcfg, MockCameraBackend)

        # Shared state locks
        self._hw_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._cam_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cube_version: int = 0
        self._validation_cache: Tuple[int, Dict[str, Any]] = (-1, {})

        self.commanded_q: np.ndarray = DEFAULT_HOME_POS.copy()
        self.commanded_qd: np.ndarray = np.zeros(5, dtype=np.float64)
        self.measured_q: np.ndarray = DEFAULT_HOME_POS.copy()
        self.gripper_rad: float = 0.02
        self._health: Dict[str, Optional[float]] = {"bus_voltage_v": None, "max_temp_c": None}
        self._loop_hz: float = 0.0

        self.last_pose_estimate: Optional[CubePoseEstimate] = None
        self._last_pose_wall_t: float = 0.0
        self._vision_summary: str = "Waiting for camera frames..."
        self._rgb_jpg: Optional[bytes] = None
        self._depth_jpg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._recent_frames: deque = deque(maxlen=12)
        self._auto_solve_after_scan: bool = False
        self._cal_auto_saved: bool = False
        self.hand_eye = EyeToHandSession(
            cube_marker_ids=parse_marker_ids(
                cam_cfg.get("cube_aruco_ids", [int(cam_cfg.get("cube_aruco_id", 1)), 2]),
                default=(1, 2),
            ),
            cube_marker_size_m=float(cam_cfg.get("cube_aruco_size_m", 0.035)),
            table_marker_id=int(cam_cfg.get("table_aruco_id", 0)),
            table_marker_size_m=float(cam_cfg.get("aruco_marker_size_m", 0.050)),
            target_samples=12,
        )
        self.auto_hand_eye = AutoEyeToHandController(
            session=self.hand_eye,
            kinematics=self.kinematics,
            observe_clear_joints=self.manipulator.observe_clear_joints,
            nominal_xy=self.manipulator.nominal_xy,
            table_z=self.manipulator.table_z,
            safe_vel_limits=self.manipulator.safe_vel_limits,
            safe_acc_limits=self.manipulator.safe_acc_limits,
            grip_open_rad=self.manipulator.grip_open_rad,
            grip_clamp_rad=self.manipulator.grip_full_rad,
        )

        self._control_thread: Optional[threading.Thread] = None
        self._vision_thread: Optional[threading.Thread] = None

        # Live telemetry graph ring buffer & session recorder
        self.telem_ring = TelemetryRingBuffer(maxlen=6000)
        self.recorder = SessionRecorder(DEFAULT_RECORDINGS_DIR)
        self._last_ring_sample_t: float = 0.0
        self._last_recorded_frame_idx: int = -1
        self._cached_scanned_stickers: int = 0
        self._rec_initial_kociemba: Optional[str] = None
        self._rec_scanned_kociemba: Optional[str] = None
        self._rec_initial_cube_pose: Optional[Dict[str, Any]] = None
        self._rec_completed_moves: List[str] = []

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
                cube_size_m=float(wcfg.get("cube_size_m", 0.057)),
                color_calibration=self.color_calibration,
            )
            self.state_aggregator.estimator = self.pose_estimator
            if self.color_calibration.is_complete():
                print(
                    f"[RealSolver] Loaded CIE Lab color calibration ({self.color_calibration.status_dict()['quality']}).",
                    flush=True,
                )

    @staticmethod
    def _solve_kociemba_string(k_str: str) -> Optional[str]:
        if k_str == SOLVED_KOCIEMBA_STRING:
            return ""
        import kociemba

        return kociemba.solve(k_str)

    def _vision_refresh_for_manipulator(self) -> Optional[CubePoseEstimate]:
        """Non-blocking pose lookup for the 100 Hz control loop (uses fresh `_vision_worker` estimate)."""
        if self.last_pose_estimate is not None and (time.perf_counter() - self._last_pose_wall_t) < 0.45:
            return self.last_pose_estimate
        if self.pose_estimator is None or self.camera is None:
            return self.last_pose_estimate
        with self._cam_lock:
            frame = self._recent_frames[-1] if self._recent_frames else None
        if frame is None:
            return self.last_pose_estimate
        rgb, depth = frame
        est = self.pose_estimator.estimate_pose(
            rgb, depth, generate_annotated_overlay=False, bypass_temporal_filter=True
        )
        if est is not None:
            self.last_pose_estimate = est
            self._last_pose_wall_t = time.perf_counter()
        return est

    def _get_camera_settings_safe(self) -> Dict[str, Any]:
        if self.camera is not None and hasattr(self.camera, "get_color_sensor_settings"):
            try:
                return self.camera.get_color_sensor_settings()
            except Exception:
                pass
        return {"supported": False, "locked": False}

    def _auto_lock_camera_for_scan(self) -> None:
        if self.camera is not None and hasattr(self.camera, "lock_exposure_and_wb"):
            try:
                cur = self.camera.get_color_sensor_settings()
                if cur.get("supported") and not cur.get("locked"):
                    self.camera.lock_exposure_and_wb()
            except Exception:
                pass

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
                # 1. Advance active autonomous calibration OR manipulation trajectory
                if self.auto_hand_eye.is_driving_arm:
                    q_cmd, qd_cmd, g_cmd = self.auto_hand_eye.step_control(
                        dt_s=dt,
                        current_q=self.commanded_q,
                        current_grip=self.gripper_rad,
                        grasp_check_cb=self.robot.check_cube_grasped if self.robot.is_connected else None,
                    )
                    self.commanded_q = q_cmd.copy()
                    self.commanded_qd = qd_cmd.copy()
                    self.gripper_rad = float(g_cmd)
                elif self.manipulator.is_busy:
                    was_scanning = bool(self.manipulator._scan_mode_active)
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
                        measured_joints=self.measured_q if self.robot.is_connected else None,
                    )
                    self.commanded_q = q_cmd.copy()
                    self.commanded_qd = qd_cmd.copy()
                    self.gripper_rad = float(g_cmd)
                    if was_scanning and not self.manipulator._scan_mode_active:
                        with self._state_lock:
                            self._cube_version += 1
                            self._cached_scanned_stickers = self.state_aggregator.total_scanned_stickers
                            if self.state_aggregator.is_complete():
                                k_done = self.state_aggregator.get_kociemba_string()
                                if self._rec_scanned_kociemba is None and k_done:
                                    self._rec_scanned_kociemba = k_done
                                self.recorder.record_event("scan_complete", k_done or "")

                    while self.manipulator.completed_moves:
                        mv_done = self.manipulator.completed_moves.pop(0)
                        self._rec_completed_moves.append(mv_done)
                        self.recorder.record_event("move_done", mv_done)
                        with self._state_lock:
                            if apply_wca_move_to_aggregator(self.state_aggregator, mv_done):
                                self._cube_version += 1
                                self._cached_scanned_stickers = self.state_aggregator.total_scanned_stickers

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
                    with self._state_lock:
                        complete = self.state_aggregator.is_complete()
                        k_str = self.state_aggregator.get_kociemba_string() if complete else None
                        if complete:
                            self._cube_version += 1
                    if k_str and k_str != SOLVED_KOCIEMBA_STRING:
                        sol = self._solve_kociemba_string(k_str)
                        if sol:
                            self.manipulator.start_autonomous_solve(
                                sol, latest_estimate=self.last_pose_estimate, optimize_order=True
                            )

                # 4. Emit normalized sensor + state sample to live graphs (20 Hz) & recorder (50 Hz)
                need_ring = (t0 - self._last_ring_sample_t) >= 0.048
                is_rec = self.recorder.is_recording
                if need_ring or is_rec:
                    sensor_snap = self.robot.get_sensor_telemetry_dict() if self.robot.is_connected else {}
                    grav_tau = self.kinematics.get_gravity_compensation_efforts(self.measured_q)
                    tcp_pos, _, _ = self.kinematics.forward_kinematics(self.measured_q)
                    est = self.last_pose_estimate
                    if est is not None and (t0 - self._last_pose_wall_t) < 1.5:
                        c_pos = est.position
                        c_quat = est.quat_wxyz
                        c_rpy = [est.yaw_deg, est.pitch_deg, est.roll_deg]
                        c_conf = est.confidence
                    else:
                        c_pos = None
                        c_quat = None
                        c_rpy = None
                        c_conf = 0.0
                    downforce_cur = float(self.manipulator.active_downforce_n) if self.manipulator.is_busy else 0.0
                    if self.auto_hand_eye.is_driving_arm:
                        act_label = f"AUTO_HAND_EYE:{self.auto_hand_eye.state.value}"
                    elif self.manipulator.is_busy:
                        act_label = f"{self.manipulator.active_action.value}:{self.manipulator.status_text}"
                    else:
                        act_label = "IDLE"
                    sample = make_telemetry_sample(
                        q_meas=self.measured_q,
                        q_cmd=self.commanded_q,
                        qd_meas=sensor_snap.get("qd"),
                        qd_cmd=self.commanded_qd,
                        effort_meas=sensor_snap.get("effort"),
                        effort_grav=grav_tau,
                        tcp_pos=tcp_pos,
                        gripper_cmd_rad=self.gripper_rad,
                        gripper_real_pos_rad=sensor_snap.get("gripper_pos_rad"),
                        gripper_effort_nm=sensor_snap.get("gripper_effort_nm"),
                        downforce_n=downforce_cur,
                        bus_voltage_v=sensor_snap.get("bus_voltage_v") if sensor_snap else self._health.get("bus_voltage_v"),
                        max_temp_c=sensor_snap.get("max_temp_c") if sensor_snap else self._health.get("max_temp_c"),
                        loop_hz=self._loop_hz,
                        cube_pos=c_pos,
                        cube_quat_wxyz=c_quat,
                        cube_rpy_deg=c_rpy,
                        cube_confidence=c_conf,
                        scanned_stickers=self._cached_scanned_stickers,
                        frame_idx=self._last_recorded_frame_idx if is_rec else self._frame_seq,
                        mode=self.robot.mode.value,
                        action_state=act_label,
                    )
                    if need_ring:
                        self._last_ring_sample_t = t0
                        self.telem_ring.append(sample, wall_time=t0)
                    if is_rec:
                        self.recorder.record_telemetry(sample, wall_time=t0)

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

                if self.recorder.is_recording:
                    with self._hw_lock:
                        q_rec = self.measured_q.copy()
                        qc_rec = self.commanded_q.copy()
                        g_rec = float(self.gripper_rad)
                        act_rec = self.manipulator.active_action.value if self.manipulator.is_busy else "IDLE"
                    est_rec = self.last_pose_estimate
                    f_meta = {
                        "q_meas": [round(float(v), 5) for v in q_rec],
                        "q_cmd": [round(float(v), 5) for v in qc_rec],
                        "gripper_cmd_rad": round(g_rec, 4),
                        "action_state": act_rec,
                        "cube_pos": [round(float(v), 5) for v in est_rec.position] if est_rec is not None else None,
                        "cube_quat_wxyz": [round(float(v), 5) for v in est_rec.quat_wxyz] if est_rec is not None else None,
                        "cube_confidence": round(float(est_rec.confidence), 3) if est_rec is not None else 0.0,
                    }
                    fidx = self.recorder.record_frame(rgb, state_meta=f_meta, wall_time=t0)
                    if fidx is not None:
                        self._last_recorded_frame_idx = fidx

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
                    self.auto_hand_eye.on_vision_frame(
                        cube_dets=self.hand_eye._last_cube_dets,
                        table_det=self.hand_eye._last_table_det,
                        depth_m=depth,
                        K=K_mat,
                        dist=dist_c,
                        q_measured=q_meas_cal,
                    )
                    banner_ov = (
                        self.auto_hand_eye.message
                        if self.auto_hand_eye.state.value != "IDLE"
                        else None
                    )
                    vis_bgr = self.hand_eye.draw_overlay(
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), K_mat, dist_c, banner_override=banner_ov
                    )
                    v_summary = f"[Eye-to-Hand Calibration Active]\n{banner_ov or self.hand_eye._status_hint}"
                else:
                    t_est = time.perf_counter()
                    est = None
                    in_cam_pause = bool(self.manipulator.is_paused_for_camera)
                    pause_settled = in_cam_pause and float(self.manipulator._seg_elapsed_s) >= 0.14
                    if (not self.manipulator.is_busy) or in_cam_pause:
                        est = self.pose_estimator.estimate_pose(
                            rgb,
                            depth,
                            generate_annotated_overlay=True,
                            bypass_temporal_filter=in_cam_pause,
                        )
                        if est is not None:
                            self.last_pose_estimate = est
                            self._last_pose_wall_t = time.perf_counter()
                            if not self.manipulator.is_busy or pause_settled:
                                self.manipulator.update_vision_estimate(est)
                            # Async multi-frame scan / auto-calibration accumulation during settled camera pauses
                            if pause_settled and self.manipulator._scan_mode_active:
                                with self._state_lock:
                                    res = self.state_aggregator.add_observation(rgb, depth, estimate=est)
                                    if res.get("success"):
                                        self._cube_version += 1
                                        self._cached_scanned_stickers = self.state_aggregator.total_scanned_stickers
                            elif pause_settled and self.manipulator._calibration_scan_active and est.confidence >= 0.9:
                                with self._state_lock:
                                    for fname, vface in est.visible_faces.items():
                                        if vface.viewing_cos < 0.42:
                                            continue
                                        rgbs_f = [
                                            stk.rgb for stk in vface.stickers if not stk.occluded
                                        ]
                                        if len(rgbs_f) >= 6:
                                            cname = CANONICAL_FACE_COLORS[fname]
                                            self.color_calibration.add_samples(
                                                cname, rgbs_f, surface=vface.surface, replace_surface=False
                                            )
                                            self.manipulator._calibration_visited_faces.add(fname)
                                    if (
                                        len(self.manipulator._calibration_visited_faces) >= 6
                                        and self.color_calibration.is_complete()
                                        and not self._cal_auto_saved
                                    ):
                                        self._cal_auto_saved = True
                                        self.color_calibration.camera_settings = self._get_camera_settings_safe()
                                        self.color_calibration.save_to_yaml(DEFAULT_SIM2REAL_YAML)
                    est_ms = (time.perf_counter() - t_est) * 1000.0

                    h, w = depth.shape[:2]
                    center_d = float(depth[h // 2, w // 2])
                    if est is not None and est.annotated_rgb is not None:
                        vis_bgr = cv2.cvtColor(est.annotated_rgb, cv2.COLOR_RGB2BGR)
                        faces_str = ", ".join(f"{f}:{v.color_grid[1][1]}" for f, v in est.visible_faces.items()) or "none"
                        flat_tag = "FLAT" if getattr(est, "is_flat_on_table", False) else "6DoF"
                        cal_tag = "CAL" if self.color_calibration.is_complete() else "HUE"
                        v_summary = (
                            f"Cube Center: [{est.position[0]:.4f}, {est.position[1]:.4f}, {est.position[2]:.4f}] m [{flat_tag} | {cal_tag}]\n"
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
        if self.recorder.is_recording:
            try:
                self.recorder.stop(final_metadata=self._collect_recording_final_metadata())
            except Exception:
                pass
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

    def _collect_recording_start_metadata(self) -> Dict[str, Any]:
        with self._state_lock:
            self._cached_scanned_stickers = self.state_aggregator.total_scanned_stickers
            init_k = self.state_aggregator.get_kociemba_string() if self.state_aggregator.is_complete() else None
        self._rec_initial_kociemba = init_k
        self._rec_scanned_kociemba = init_k
        self._rec_completed_moves = []
        est = self.last_pose_estimate
        if est is not None:
            self._rec_initial_cube_pose = {
                "pos": [float(x) for x in est.position],
                "quat_wxyz": [float(x) for x in est.quat_wxyz],
            }
        else:
            self._rec_initial_cube_pose = None

        cam_meta: Dict[str, Any] = {}
        if self.camera is not None:
            cam_meta = {
                "width": int(getattr(self.camera, "width", 640)),
                "height": int(getattr(self.camera, "height", 480)),
                "fps": int(getattr(self.camera, "fps", 30)),
                "intrinsics_K": self.camera.get_intrinsics_matrix().tolist(),
                "dist_coeffs": np.asarray(getattr(self.camera, "_dist_coeffs", np.zeros(5)), dtype=np.float64).tolist(),
                "extrinsics_T_world_cam": self.camera.get_extrinsics_cam_to_world().tolist(),
            }
        else:
            cam_cfg = self.cfg.get("camera", {})
            cam_meta = {
                "width": int(cam_cfg.get("width", 640)),
                "height": int(cam_cfg.get("height", 480)),
                "fps": int(cam_cfg.get("fps", 30)),
                "extrinsics_T_world_cam": cam_cfg.get("real_extrinsics_T_world_cam"),
            }

        return {
            "mock_mode": self.mock,
            "control_hz": self.control_hz,
            "robot_config": {
                "base_offset_xyz": self.kinematics.base_offset.tolist(),
                "gas_spring_enabled": bool(self.kinematics.enable_gas_spring_comp),
                "joint_names": list(ARM_JOINT_NAMES),
            },
            "camera_intrinsics_K": cam_meta.get("intrinsics_K"),
            "camera_dist_coeffs": cam_meta.get("dist_coeffs"),
            "camera_extrinsics_T_world_cam": cam_meta.get("extrinsics_T_world_cam"),
            "camera_width": cam_meta.get("width", 640),
            "camera_height": cam_meta.get("height", 480),
            "camera_fps": cam_meta.get("fps", 30),
            "initial_kociemba": init_k,
            "initial_cube_pose": self._rec_initial_cube_pose,
        }

    def _collect_recording_final_metadata(self) -> Dict[str, Any]:
        with self._state_lock:
            self._cached_scanned_stickers = self.state_aggregator.total_scanned_stickers
            final_k = self.state_aggregator.get_kociemba_string() if self.state_aggregator.is_complete() else None
        est = self.last_pose_estimate
        if self._rec_initial_cube_pose is None and est is not None:
            self._rec_initial_cube_pose = {
                "pos": [float(x) for x in est.position],
                "quat_wxyz": [float(x) for x in est.quat_wxyz],
            }
        return {
            "initial_kociemba": self._rec_initial_kociemba or self._rec_scanned_kociemba,
            "scanned_kociemba": self._rec_scanned_kociemba,
            "final_kociemba": final_k,
            "completed_moves": list(self._rec_completed_moves),
            "initial_cube_pose": self._rec_initial_cube_pose,
        }

    def _format_scan_summary(self) -> str:
        with self._state_lock:
            tot = self.state_aggregator.total_scanned_stickers
            pct = self.state_aggregator.completion_percentage
        lines = [
            f"Cube: {tot}/54 stickers ({pct:.0f}%) | Action: {self.manipulator.active_action.value} ({self.manipulator.status_text})",
            f"Queue: {len(self.manipulator.solve_queue)} | {self.manipulator.last_adaptive_event}",
        ]
        return "\n".join(lines)

    def _get_cube_state_dict(self) -> Dict[str, Any]:
        with self._state_lock:
            ver = self._cube_version
            faces = {
                f: [c if c is not None else "?" for c in self.state_aggregator.facelet_chars[f]]
                for f in CANONICAL_FACE_ORDER
            }
            assigned = self.state_aggregator.total_scanned_stickers
            self._cached_scanned_stickers = assigned
            counts = {c: 0 for c in CANONICAL_FACE_ORDER}
            for f in CANONICAL_FACE_ORDER:
                for c in self.state_aggregator.facelet_chars[f]:
                    if c in counts:
                        counts[c] += 1
            k_str = self.state_aggregator.get_kociemba_string()

        if self._validation_cache[0] == ver:
            val_info = self._validation_cache[1]
        else:
            k_valid = False
            k_moves: Optional[int] = None
            k_err: Optional[str] = None
            if assigned < 54 or k_str is None:
                k_err = f"{54 - assigned} left"
            elif any(v != 9 for v in counts.values()):
                k_err = "Need 9 per color"
            elif k_str == SOLVED_KOCIEMBA_STRING:
                k_valid = True
                k_moves = 0
            else:
                try:
                    sol = self._solve_kociemba_string(k_str)
                    if sol is not None:
                        k_valid = True
                        k_moves = len(sol.split())
                    else:
                        k_err = "Unsolvable"
                except Exception:
                    k_err = "Invalid parity/twist"
            val_info = {
                "kociemba_valid": k_valid,
                "kociemba_moves": k_moves,
                "kociemba_error": k_err,
            }
            self._validation_cache = (ver, val_info)

        # Real cube pose summary & CSS camera-relative view angles
        R_cube = self.manipulator.tracked_cube_rot
        p_cube = self.manipulator.tracked_cube_pos
        T_wc = self.camera.get_extrinsics_cam_to_world() if self.camera is not None else None
        cam_pos = T_wc[:3, 3] if T_wc is not None else np.array([0.59, -0.21, 0.3255], dtype=np.float64)
        cam_dir = cam_pos - p_cube
        cam_norm = float(np.linalg.norm(cam_dir))
        if cam_norm > 1e-4:
            cam_dir = cam_dir / cam_norm
        else:
            cam_dir = np.array([0.7, -0.7, 0.5], dtype=np.float64)
            cam_dir /= float(np.linalg.norm(cam_dir))

        cam_horiz = np.array([cam_dir[0], cam_dir[1], 0.0], dtype=np.float64)
        hn = float(np.linalg.norm(cam_horiz))
        cam_horiz = cam_horiz / hn if hn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

        top_f = max(CANONICAL_FACE_ORDER, key=lambda f: float((R_cube @ CANONICAL_NORMALS[f])[2]))
        bot_f = min(CANONICAL_FACE_ORDER, key=lambda f: float((R_cube @ CANONICAL_NORMALS[f])[2]))
        front_f = max(CANONICAL_FACE_ORDER, key=lambda f: float(np.dot(R_cube @ CANONICAL_NORMALS[f], cam_horiz)))

        d_cube = R_cube.T @ cam_dir
        # Right-handed cube local (+X=R, +Z=U, -Y=F) -> CSS 3D (+X=R, -Y=U, +Z=F)
        cx, cy, cz = float(d_cube[0]), -float(d_cube[2]), -float(d_cube[1])
        ry_deg = -math.degrees(math.atan2(cx, cz))
        rx_deg = math.degrees(math.atan2(cy, math.hypot(cx, cz)))

        return {
            "version": ver,
            "faces": faces,
            "scanned_count": assigned,
            "color_counts": counts,
            "kociemba_valid": val_info["kociemba_valid"],
            "kociemba_moves": val_info["kociemba_moves"],
            "kociemba_error": val_info["kociemba_error"],
            "real_top_face": top_f,
            "real_bottom_face": bot_f,
            "real_front_face": front_f,
            "real_pose_locked": bool(self.last_pose_estimate is not None and self.last_pose_estimate.confidence >= 0.9),
            "real_view_rx_ry": [round(rx_deg, 1), round(ry_deg, 1)],
        }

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
            "cube_state": self._get_cube_state_dict(),
            "hand_eye": self.hand_eye.status_dict(),
            "auto_hand_eye": self.auto_hand_eye.status_dict(),
            "color_calibration": self.color_calibration.status_dict(),
            "camera_settings": self._get_camera_settings_safe(),
            "recorder": self.recorder.status_dict(),
            "twist_params": {
                "layer_grasp_z_mm": round((self.manipulator.z_layer_grasp - self.manipulator.table_z) * 1000.0, 1),
                "twist_tilt_deg": round(float(self.manipulator.twist_tilt_deg), 1),
                "twist_downforce_n": round(float(self.manipulator.twist_target_downforce_n), 1),
                "grip_force_n": round(float(self.robot.grip_force_n), 1),
            },
        }

    def _solve_hand_eye_internal(self):
        """Solve 1- or 2-marker Eye-to-Hand camera pose and apply live extrinsics preview."""
        if not self.camera_ready or self.camera is None:
            raise RuntimeError("RealSense camera is not ready.")
        K_mat = self.camera.get_intrinsics_matrix()
        dist_c = getattr(self.camera, "_dist_coeffs", np.zeros(5, dtype=np.float64))
        res = solve_eye_to_hand(
            samples=list(self.hand_eye.samples),
            K=K_mat,
            dist_coeffs=dist_c,
            marker_size_m=self.hand_eye.cube_marker_size_m,
            min_samples=6,
        )
        self.hand_eye.hand_eye_result = res
        T_world_preview = res.T_base_cam.copy()
        T_world_preview[2, 3] += float(self.kinematics.base_offset[2])
        self.camera.set_extrinsics_cam_to_world(T_world_preview)
        self.kinematics.set_camera_extrinsics(T_world_preview)
        if self.pose_estimator is not None:
            self.pose_estimator._refresh_camera_calibration()
            self.pose_estimator.reset_temporal_filter()
        return res

    def _calibrate_table_internal(self, close_overlay: bool = True):
        """Calibrate front table height from Table ArUco ID 0 (or depth fallback), apply live, & save YAML."""
        if not self.camera_ready or self.camera is None:
            raise RuntimeError("RealSense camera is not ready.")
        if self.hand_eye.hand_eye_result is None:
            raise RuntimeError("Run 'Solve Camera Pose' first before calibrating the table.")
        with self._cam_lock:
            frames = list(self._recent_frames)
        if not frames:
            raise RuntimeError("No camera frames buffered yet.")
        K_mat = self.camera.get_intrinsics_matrix()
        dist_c = getattr(self.camera, "_dist_coeffs", np.zeros(5, dtype=np.float64))
        tbl = calibrate_table_from_hand_eye(
            T_base_cam=self.hand_eye.hand_eye_result.T_base_cam,
            frames=frames,
            K=K_mat,
            dist_coeffs=dist_c,
            table_marker_id=self.hand_eye.table_marker_id,
            table_marker_size_m=self.hand_eye.table_marker_size_m,
            allow_depth_fallback=True,
        )
        self.hand_eye.table_result = tbl
        if close_overlay:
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
        return tbl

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
                self.auto_hand_eye.stop("Disconnected")
                self.manipulator.cancel_all()
                self.robot.disconnect()
                msg = self.robot.last_status_message
            return {"ok": True, "message": msg}

        if action == "set_mode":
            mode = ControlBridgeMode(str(params.get("mode", "SIM_ONLY")))
            with self._hw_lock:
                if mode != ControlBridgeMode.SIM_ONLY and not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Arm first before enabling REAL_TO_SIM or SIM_TO_REAL."}
                if mode != ControlBridgeMode.SIM_TO_REAL and self.auto_hand_eye.is_active:
                    self.auto_hand_eye.stop(f"Stopped auto-cal on mode change to {mode.value}")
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
                self.auto_hand_eye.stop(f"E-STOP: {reason}")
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

        if action == "hand_eye_auto_handover":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            cids = parse_marker_ids(
                params.get("cube_marker_ids", params.get("cube_marker_id", self.hand_eye.cube_marker_ids)),
                default=(1, 2),
            )
            cmm = float(params.get("cube_marker_mm", self.hand_eye.cube_marker_size_m * 1000.0))
            tid = int(params.get("table_marker_id", self.hand_eye.table_marker_id))
            tmm = float(params.get("table_marker_mm", self.hand_eye.table_marker_size_m * 1000.0))
            self.hand_eye.cube_marker_ids = cids
            self.hand_eye.cube_marker_size_m = cmm / 1000.0
            self.hand_eye.table_marker_id = tid
            self.hand_eye.table_marker_size_m = tmm / 1000.0

            with self._hw_lock:
                if not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Arm first before moving to Handover Pose."}
                if self.robot.mode != ControlBridgeMode.SIM_TO_REAL:
                    return {"ok": False, "error": "Switch to SIM_TO_REAL mode first so the arm can move safely to the 45-deg Handover Pose."}
                self.manipulator.cancel_all()
                q_now = self.robot.get_real_joint_positions()
                if q_now is not None:
                    self.commanded_q = q_now.copy()
                    self.measured_q = q_now.copy()
                    self.commanded_qd[:] = 0.0
                self.auto_hand_eye.start_handover(self.commanded_q, self.gripper_rad)
            return {
                "ok": True,
                "message": f"Moving to 45-deg Handover Pose (jaws open). Place 2-sticker cube (IDs {cids}) & click '2. Clamp & Auto-Calibrate'.",
            }

        if action == "hand_eye_auto_start":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            cids = parse_marker_ids(
                params.get("cube_marker_ids", params.get("cube_marker_id", self.hand_eye.cube_marker_ids)),
                default=(1, 2),
            )
            cmm = float(params.get("cube_marker_mm", self.hand_eye.cube_marker_size_m * 1000.0))
            tid = int(params.get("table_marker_id", self.hand_eye.table_marker_id))
            tmm = float(params.get("table_marker_mm", self.hand_eye.table_marker_size_m * 1000.0))
            self.hand_eye.cube_marker_ids = cids
            self.hand_eye.cube_marker_size_m = cmm / 1000.0
            self.hand_eye.table_marker_id = tid
            self.hand_eye.table_marker_size_m = tmm / 1000.0

            with self._hw_lock:
                if not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Arm first before starting Auto Eye-to-Hand calibration."}
                if self.robot.mode != ControlBridgeMode.SIM_TO_REAL:
                    # Smoothly promote from REAL_TO_SIM (if user positioned arm manually) to SIM_TO_REAL at current pose
                    if self.robot.mode == ControlBridgeMode.REAL_TO_SIM:
                        q_now = self.robot.get_real_joint_positions()
                        if q_now is not None:
                            self.commanded_q = q_now.copy()
                            self.measured_q = q_now.copy()
                            self.commanded_qd[:] = 0.0
                        self.robot.mode = ControlBridgeMode.SIM_TO_REAL
                        self.robot.hold_gripper_in_teach = False
                        self.robot.last_status_message = "Active Mode: SIM_TO_REAL (Auto Eye-to-Hand)"
                    else:
                        return {"ok": False, "error": "Switch to SIM_TO_REAL (or REAL_TO_SIM) mode first."}
                else:
                    q_now = self.robot.get_real_joint_positions()
                    if q_now is not None:
                        self.commanded_q = q_now.copy()
                        self.measured_q = q_now.copy()
                        self.commanded_qd[:] = 0.0
                self.manipulator.cancel_all()
                self.auto_hand_eye.start_auto_sweep(
                    current_q=self.commanded_q,
                    current_grip=self.gripper_rad,
                    on_solve_camera=self._solve_hand_eye_internal,
                    on_calibrate_table=lambda: self._calibrate_table_internal(close_overlay=False),
                )
            return {
                "ok": True,
                "message": f"Started Autonomous 2-Marker Eye-to-Hand Calibration (Cube IDs {cids}, Table ID {tid})!",
            }

        if action == "hand_eye_auto_stop":
            with self._hw_lock:
                self.auto_hand_eye.stop("Auto Eye-to-Hand stopped (holding cube safely — click Release when ready).")
            return {"ok": True, "message": "Stopped Autonomous Eye-to-Hand calibration (cube still held safely)."}

        if action == "hand_eye_start":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            cids = parse_marker_ids(
                params.get("cube_marker_ids", params.get("cube_marker_id", self.hand_eye.cube_marker_ids)),
                default=(1, 2),
            )
            cmm = float(params.get("cube_marker_mm", self.hand_eye.cube_marker_size_m * 1000.0))
            tid = int(params.get("table_marker_id", self.hand_eye.table_marker_id))
            tmm = float(params.get("table_marker_mm", self.hand_eye.table_marker_size_m * 1000.0))
            hold_cube = bool(params.get("hold_cube", True))
            teach_mode = bool(params.get("teach_mode", True))

            self.hand_eye.cube_marker_ids = cids
            self.hand_eye.cube_marker_size_m = cmm / 1000.0
            self.hand_eye.table_marker_id = tid
            self.hand_eye.table_marker_size_m = tmm / 1000.0

            with self._hw_lock:
                self.auto_hand_eye.stop("Switched to Manual Teach Calibration")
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
                "message": f"Eye-to-Hand Teach active (Cube IDs {cids}, {cmm:.0f} mm). Move arm in Teach mode & pause at ~12 angles.",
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
                if not hold and self.auto_hand_eye.state.value in ("DONE_HOLDING_CUBE", "ERROR", "WAITING_FOR_CUBE"):
                    self.auto_hand_eye.stop("Cube released — calibration complete.")
                    self.hand_eye.active = False
                self.gripper_rad = 0.53 if hold else 0.02
                self.robot.hold_gripper_in_teach = True if self.robot.mode == ControlBridgeMode.REAL_TO_SIM else False
            return {"ok": True, "message": "Gripper clamping cube (-5 Nm)." if hold else "Gripper opened (+1 Nm)."}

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
            self.auto_hand_eye.stop("Reset calibration poses")
            cids = (
                parse_marker_ids(params["cube_marker_ids"], default=(1, 2))
                if "cube_marker_ids" in params
                else None
            )
            self.hand_eye.reset(
                cube_marker_id=params.get("cube_marker_id") if cids is None else None,
                cube_marker_ids=cids,
                cube_marker_size_m=(float(params["cube_marker_mm"]) / 1000.0) if "cube_marker_mm" in params else None,
                table_marker_id=params.get("table_marker_id"),
                table_marker_size_m=(float(params["table_marker_mm"]) / 1000.0) if "table_marker_mm" in params else None,
            )
            return {"ok": True, "message": "Cleared all Eye-to-Hand calibration poses."}

        if action == "hand_eye_stop":
            self.auto_hand_eye.stop("Exited calibration mode")
            self.hand_eye.active = False
            with self._hw_lock:
                self.robot.hold_gripper_in_teach = False
            return {"ok": True, "message": "Exited Eye-to-Hand calibration mode."}

        if action == "hand_eye_solve":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            try:
                res = self._solve_hand_eye_internal()
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            ang_note = (
                f", Face1<->Face2={res.inter_marker_normal_angle_deg:.1f} deg"
                if res.inter_marker_normal_angle_deg is not None
                else ""
            )
            return {
                "ok": True,
                "message": (
                    f"Solved [{res.quality}]! Reproj={res.reproj_rmse_px:.2f} px | "
                    f"Consistency={res.trans_rmse_mm:.1f} mm, {res.rot_rmse_deg:.2f} deg{ang_note} "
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
            try:
                tbl = self._calibrate_table_internal(close_overlay=True)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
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
                self.auto_hand_eye.stop("Cancelled by user")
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
            with self._state_lock:
                self.state_aggregator.reset()
                self._cube_version += 1
                self._cached_scanned_stickers = 0
            return {"ok": True, "message": "Cube state cleared (0/54)"}

        if action == "repair_cube_state":
            with self._state_lock:
                ok_rep = self.state_aggregator.try_repair_solvability()
                self._cube_version += 1
                k_str = self.state_aggregator.get_kociemba_string()
            if ok_rep and k_str:
                sol = self._solve_kociemba_string(k_str)
                n_mv = len(sol.split()) if sol else 0
                return {"ok": True, "message": f"Piece-level Lab MAP solved valid cube ({n_mv} moves)!"}
            return {"ok": False, "error": "Need all 54 stickers scanned before auto-fixing parity/colors."}

        if action == "set_cube_preset":
            preset = str(params.get("preset", "solved")).strip().lower()
            with self._state_lock:
                if preset == "solved":
                    for f in CANONICAL_FACE_ORDER:
                        self.state_aggregator.facelet_chars[f] = [f for _ in range(9)]
                        self.state_aggregator.facelet_colors[f] = [CANONICAL_FACE_COLORS[f] for _ in range(9)]
                        self.state_aggregator.scanned_faces.add(f)
                    self._cube_version += 1
                    self._cached_scanned_stickers = 54
                    return {"ok": True, "message": "Cube set to Solved (54/54)"}
                self.state_aggregator.reset()
                self._cube_version += 1
                self._cached_scanned_stickers = 0
                return {"ok": True, "message": "Cube state cleared (0/54)"}

        if action == "set_sticker":
            face = str(params.get("face", "")).strip().upper()
            try:
                idx = int(params.get("index", -1))
            except (TypeError, ValueError):
                return {"ok": False, "error": "Invalid sticker index"}
            ch = params.get("char")
            ch_norm = str(ch).strip().upper() if ch is not None and str(ch).strip() != "" else None
            if face not in CANONICAL_FACE_ORDER or not (0 <= idx < 9):
                return {"ok": False, "error": "Invalid face or sticker index"}
            if idx == 4:
                return {"ok": False, "error": "Center stickers are fixed to define face orientation."}
            if ch_norm is not None and ch_norm not in CANONICAL_FACE_ORDER:
                return {"ok": False, "error": f"Invalid color char: {ch_norm}"}

            with self._state_lock:
                # Ensure all 6 invariant centers are populated once user starts manual painting
                for cf in CANONICAL_FACE_ORDER:
                    if self.state_aggregator.facelet_chars[cf][4] is None:
                        self.state_aggregator.facelet_chars[cf][4] = cf
                        self.state_aggregator.facelet_colors[cf][4] = CANONICAL_FACE_COLORS[cf]
                self.state_aggregator.facelet_chars[face][idx] = ch_norm
                self.state_aggregator.facelet_colors[face][idx] = (
                    CANONICAL_FACE_COLORS[ch_norm] if ch_norm is not None else None
                )
                if all(c is not None for c in self.state_aggregator.facelet_chars[face]):
                    self.state_aggregator.scanned_faces.add(face)
                else:
                    self.state_aggregator.scanned_faces.discard(face)
                self._cube_version += 1
                tot = self.state_aggregator.total_scanned_stickers
                self._cached_scanned_stickers = tot
            return {"ok": True, "message": f"Set {face}[{idx}] = {ch_norm or 'empty'} ({tot}/54)"}

        if action == "camera_lock_ae_wb":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            lock = bool(params.get("lock", True))
            if lock and hasattr(self.camera, "lock_exposure_and_wb"):
                settings = self.camera.lock_exposure_and_wb(
                    exposure=params.get("exposure"),
                    gain=params.get("gain"),
                    white_balance=params.get("white_balance"),
                )
                return {
                    "ok": True,
                    "message": f"Camera AE/AWB locked (exp={settings.get('exposure')}, gain={settings.get('gain')}, wb={settings.get('white_balance')}K)",
                    "camera_settings": settings,
                }
            if not lock and hasattr(self.camera, "unlock_auto_exposure_and_wb"):
                settings = self.camera.unlock_auto_exposure_and_wb()
                return {"ok": True, "message": "Camera AE/AWB restored to AUTO", "camera_settings": settings}
            return {"ok": False, "error": "Camera backend does not support AE/AWB lock."}

        if action == "color_cal_capture":
            if not self.camera_ready or self.camera is None or self.pose_estimator is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            color_name = str(params.get("color", "")).strip().capitalize()
            surface_req = str(params.get("surface", "top")).strip().lower()
            center_only = bool(params.get("center_only", False))
            if color_name not in CANONICAL_COLOR_ORDER:
                return {"ok": False, "error": f"Invalid color: {color_name}"}
            if surface_req not in ("top", "front"):
                return {"ok": False, "error": "Surface must be 'top' or 'front'."}

            with self._cam_lock:
                frames = list(self._recent_frames)[-4:]
            if not frames:
                return {"ok": False, "error": "No camera frames buffered yet."}

            collected: List[np.ndarray] = []
            for rgb_f, dep_f in frames:
                faces_geo = self.pose_estimator.extract_geometric_faces(rgb_f, dep_f)
                entry = faces_geo.get(surface_req)
                if entry is None:
                    continue
                if center_only:
                    collected.append(entry["center_rgb"])
                else:
                    collected.extend(entry["rgbs"])
            if not collected:
                return {
                    "ok": False,
                    "error": f"Could not detect cube '{surface_req}' face in camera view — make sure cube is on the table and unoccluded.",
                }

            surf_store = "top" if surface_req == "top" else "side"
            with self._state_lock:
                added = self.color_calibration.add_samples(
                    color_name, collected, surface=surf_store, replace_surface=True
                )
                self.color_calibration.camera_settings = self._get_camera_settings_safe()
                auto_saved = False
                if self.color_calibration.is_complete():
                    self.color_calibration.save_to_yaml(DEFAULT_SIM2REAL_YAML)
                    auto_saved = True
                status = self.color_calibration.status_dict()
            self.pose_estimator.reset_temporal_filter()
            save_note = " (auto-saved!)" if auto_saved else ""
            return {
                "ok": True,
                "message": f"Captured {added} {surface_req} sample(s) for {color_name} [{status['quality']}]{save_note}",
                "color_calibration": status,
            }

        if action == "color_cal_auto_solved":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "RealSense camera is not ready."}
            self._auto_lock_camera_for_scan()
            with self._state_lock:
                self.color_calibration.reset()
                self._cal_auto_saved = False
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.start_color_calibration_scan(latest_estimate=self.last_pose_estimate)
            return {
                "ok": True,
                "message": "Started Auto Color Calibration over SOLVED cube (4 frontal views, AE/WB locked)...",
            }

        if action == "color_cal_save":
            with self._state_lock:
                self.color_calibration.camera_settings = self._get_camera_settings_safe()
                self.color_calibration.save_to_yaml(DEFAULT_SIM2REAL_YAML)
                status = self.color_calibration.status_dict()
            return {"ok": True, "message": f"Saved color calibration ({status['quality']}) to solver_sim2real.yaml"}

        if action == "color_cal_reset":
            with self._state_lock:
                self.color_calibration.reset()
                self.color_calibration.save_to_yaml(DEFAULT_SIM2REAL_YAML)
            if self.pose_estimator is not None:
                self.pose_estimator.reset_temporal_filter()
            return {"ok": True, "message": "Reset color calibration (reverted to Hue-first fallback)."}

        if action == "scan_full_cube":
            self._auto_lock_camera_for_scan()
            with self._state_lock:
                self.state_aggregator.reset()
                self._cube_version += 1
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.start_full_cube_scan(latest_estimate=self.last_pose_estimate, allow_45_views=True)
            return {"ok": True, "message": "Started optimal BFS 6-face scan (AE/WB locked)"}

        if action == "scan_missing":
            self._auto_lock_camera_for_scan()
            with self._state_lock:
                missing = self.state_aggregator.get_missing_faces()
            if not missing:
                return {"ok": True, "message": "All 6 faces (54/54) are already populated!"}
            with self._hw_lock:
                self._auto_solve_after_scan = False
                self.manipulator.start_full_cube_scan(latest_estimate=self.last_pose_estimate, allow_45_views=True)
            return {
                "ok": True,
                "message": f"Started optimal BFS scan for missing face(s): {', '.join(missing)}",
            }

        if action == "scan_and_solve":
            self._auto_lock_camera_for_scan()
            with self._state_lock:
                self.state_aggregator.reset()
                self._cube_version += 1
            with self._hw_lock:
                self._auto_solve_after_scan = True
                self.manipulator.start_full_cube_scan(latest_estimate=self.last_pose_estimate, allow_45_views=True)
            return {"ok": True, "message": "Started Optimal BFS Scan & Solve (AE/WB locked)"}

        if action == "solve_scanned":
            with self._state_lock:
                tot = self.state_aggregator.total_scanned_stickers
                counts_ok = self.state_aggregator.validate_color_counts()
                k_str = self.state_aggregator.get_kociemba_string()
            if tot < 54 or not k_str:
                return {"ok": False, "error": f"Assign or scan all 54 stickers before solving ({tot}/54)."}
            if not counts_ok:
                return {"ok": False, "error": "Invalid color counts: each of the 6 colors must appear exactly 9 times."}
            if k_str == SOLVED_KOCIEMBA_STRING:
                return {"ok": True, "message": "Cube is already solved!"}
            try:
                sol = self._solve_kociemba_string(k_str)
            except Exception as exc:
                return {"ok": False, "error": f"Invalid cube state (unsolvable): {exc}"}
            if not sol:
                return {"ok": False, "error": f"Kociemba failed on cube string: {k_str}"}
            with self._hw_lock:
                self.manipulator.start_autonomous_solve(
                    sol, latest_estimate=self.last_pose_estimate, optimize_order=True
                )
            return {"ok": True, "message": f"Solving ({len(sol.split())} moves): {sol}"}

        if action == "rec_start":
            if self.recorder.is_recording:
                return {"ok": True, "message": f"Already recording ({self.recorder.status_dict()['session_id']})", "recorder": self.recorder.status_dict()}
            label = str(params.get("label", ""))
            meta = self._collect_recording_start_metadata()
            self._last_recorded_frame_idx = -1
            sid = self.recorder.start(label=label, metadata=meta, hz=float(params.get("hz", 50.0)))
            self.recorder.record_event("recording_started", f"mode={self.robot.mode.value}")
            return {"ok": True, "message": f"Recording started: {sid}", "recorder": self.recorder.status_dict()}

        if action == "rec_stop":
            if not self.recorder.is_recording:
                return {"ok": False, "error": "No active recording."}
            self.recorder.record_event("recording_stopped", "")
            res = self.recorder.stop(final_metadata=self._collect_recording_final_metadata())
            return {
                "ok": True,
                "message": f"Saved recording {res['session_id']} ({res['duration_s']}s, {res['num_samples']} samples, {res['num_frames']} frames)",
                "result": res,
                "recorder": self.recorder.status_dict(),
            }

        if action == "rec_list":
            return {"ok": True, "recordings": list_recordings(DEFAULT_RECORDINGS_DIR)}

        if action == "rec_load":
            sid = str(params.get("session_id", "")).strip()
            if not sid:
                return {"ok": False, "error": "Missing session_id"}
            try:
                data = load_recording_as_telemetry_samples(
                    DEFAULT_RECORDINGS_DIR / sid,
                    max_points=int(params.get("max_points", 1500)),
                )
                return {"ok": True, "message": f"Loaded {len(data['samples'])} samples from {sid}", **data}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        if action == "rec_render_video":
            sid = str(params.get("session_id", "")).strip()
            if not sid:
                return {"ok": False, "error": "Missing session_id"}
            try:
                out_p = render_transition_video(
                    session_dir=DEFAULT_RECORDINGS_DIR / sid,
                    style=str(params.get("style", "showcase")),
                    show_hud=bool(params.get("show_hud", True)),
                )
                return {"ok": True, "message": f"Rendered transition video: {out_p.name}", "video_path": str(out_p)}
            except Exception as exc:
                return {
                    "ok": False,
                    "error": f"{exc} | Reconstruct in Isaac Sim first: python3 run_simulation.py --replay recordings/{sid} --headless-replay",
                }

        if action == "rec_delete":
            sid = str(params.get("session_id", "")).strip()
            if not sid:
                return {"ok": False, "error": "Missing session_id"}
            ok = delete_recording(DEFAULT_RECORDINGS_DIR / sid)
            return {"ok": ok, "message": f"Deleted {sid}" if ok else f"Could not delete {sid}"}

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
            elif self.path.startswith("/telemetry.json"):
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(self.path).query)
                since_seq = int(qs.get("since_seq", ["-1"])[0])
                win_raw = qs.get("window_s", [None])[0]
                window_s = float(win_raw) if win_raw is not None else None
                max_pts = int(qs.get("max_points", ["800"])[0])
                self._send_json(200, app.telem_ring.query(since_seq=since_seq, window_s=window_s, max_points=max_pts))
            elif self.path.startswith("/recordings/"):
                from urllib.parse import unquote, urlparse

                rel = unquote(urlparse(self.path).path[len("/recordings/") :]).strip("/")
                parts = [p for p in rel.split("/") if p and p not in (".", "..")]
                if len(parts) < 2:
                    self.send_response(404)
                    self.end_headers()
                    return
                target = (DEFAULT_RECORDINGS_DIR / "/".join(parts)).resolve()
                base_rec = DEFAULT_RECORDINGS_DIR.resolve()
                if not str(target).startswith(str(base_rec) + os.sep):
                    self.send_response(404)
                    self.end_headers()
                    return
                if not target.is_file() and target.suffix.lower() == ".webm":
                    mp4_src = target.with_suffix(".mp4")
                    if mp4_src.is_file():
                        transcode_mp4_to_webm(mp4_src, target)
                if not target.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                ext = target.suffix.lower()
                ctype = {
                    ".csv": "text/csv; charset=utf-8",
                    ".json": "application/json",
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".mp4": "video/mp4",
                    ".webm": "video/webm",
                }.get(ext, "application/octet-stream")
                file_size = target.stat().st_size
                range_hdr = self.headers.get("Range")
                start_byte, end_byte = 0, max(0, file_size - 1)
                is_partial = False
                if range_hdr and range_hdr.startswith("bytes=") and file_size > 0:
                    spec = range_hdr[len("bytes=") :].split(",")[0].strip()
                    if "-" in spec:
                        s_str, e_str = spec.split("-", 1)
                        if s_str:
                            start_byte = max(0, int(s_str))
                            end_byte = min(file_size - 1, int(e_str)) if e_str else file_size - 1
                        elif e_str:
                            tail = int(e_str)
                            start_byte = max(0, file_size - tail)
                            end_byte = file_size - 1
                        is_partial = start_byte <= end_byte < file_size
                length = (end_byte - start_byte + 1) if file_size > 0 else 0
                try:
                    self.send_response(206 if is_partial else 200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    if is_partial:
                        self.send_header("Content-Range", f"bytes {start_byte}-{end_byte}/{file_size}")
                    if ext == ".csv":
                        self.send_header("Content-Disposition", f'attachment; filename="{parts[0]}_{target.name}"')
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with target.open("rb") as f:
                        f.seek(start_byte)
                        rem = length
                        while rem > 0:
                            chunk = f.read(min(262144, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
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
