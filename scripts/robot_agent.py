#!/usr/bin/env python3
"""
Lightweight Ubuntu Robot & RealSense Hardware Agent (`scripts/robot_agent.py`).

Runs on the Ubuntu laptop physically wired to:
  1. HEBI Robotics A-2085-05G arm + X5Parallel gripper (via Ethernet, 100 Hz local loop).
  2. Intel RealSense D435 RGB-D camera (via USB 3, `pyrealsense2`).

Exposes a single weak-Wi-Fi-hardened WebSocket server (default `ws://0.0.0.0:8765`) for the
powerful Windows PC running NVIDIA Isaac Sim 6.2 (`run_simulation.py --remote-host <laptop-ip>`).

Safety & Resilience Features:
- Local 100 Hz Ethernet control loop with hardware slew limiting, tabletop collision guard,
  gravity compensation, and following-error Soft E-Stop directly on the wired laptop.
- Link-drop watchdog: if Wi-Fi stalls > `link_timeout_s` (default 0.75 s), smoothly holds
  current posture at zero velocity; if link drops > `link_estop_s` (default 2.0 s), trips
  compliant gravity-compensated Soft E-Stop so the arm never drops or runs away.
- Compressed binary RGB-D streaming (JPEG RGB + lossless 1 mm zlib depth) at configurable
  preview FPS (default 5 fps) plus instant on-demand snapshots for cube scanning.
- Built-in `--mock` mode (no HEBI/RealSense hardware required) to test the full Windows <->
  Ubuntu Wi-Fi pipeline and Isaac Sim Digital Twin before connecting physical actuators.

Usage:
  # 1. Dry-run over Wi-Fi without physical hardware:
  python3 scripts/robot_agent.py --mock

  # 2. Live physical HEBI arm + RealSense D435:
  python3 scripts/robot_agent.py --port 8765 --stream-fps 5

  # 3. Live physical HEBI arm without RealSense camera:
  python3 scripts/robot_agent.py --no-camera
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))

from hebi_isaac.real_hardware import ControlBridgeMode, DiscoveredModule
from hebi_isaac.realsense_camera import (
    DEFAULT_CAM_POS,
    DEFAULT_LOOK_AT,
    REALSENSE_FOCAL_LENGTH_MM,
    REALSENSE_H_APERTURE_MM,
    REALSENSE_HEIGHT,
    REALSENSE_WIDTH,
    compute_lookat_frames,
)
from hebi_isaac.remote_protocol import DEFAULT_BRIDGE_PORT, encode_rgbd_frame

try:
    from websockets.asyncio.server import serve as ws_serve
except ImportError:  # pragma: no cover - legacy websockets < 13 fallback
    from websockets import serve as ws_serve


DEFAULT_MOCK_HOME = np.array([0.0, 1.10, 1.35, 0.0, 0.0], dtype=np.float64)
DEFAULT_MOCK_VEL_LIMITS = np.array([1.80, 1.40, 1.80, 2.80, 3.20], dtype=np.float64)
DEFAULT_MOCK_JOINT_MIN = np.array([-3.0, -0.35, 0.25, -2.5, -3.14159], dtype=np.float64)
DEFAULT_MOCK_JOINT_MAX = np.array([3.0, 2.55, 2.85, 2.5, 3.14159], dtype=np.float64)


def _load_yaml_config() -> Dict[str, Any]:
    cfg_path = WORKSPACE_ROOT / "config" / "solver_sim2real.yaml"
    if not cfg_path.exists():
        return {}
    import yaml

    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class MockRobotBackend:
    """
    Zero-hardware 5-DoF HEBI A-2085-05G simulator for testing the remote Wi-Fi bridge,
    E-Stop, SIM_TO_REAL, and REAL_TO_SIM modes before plugging in real actuators.
    """

    def __init__(self, config: Dict[str, Any]):
        rcfg = config.get("robot", {})
        gcfg = config.get("gripper", {})
        scfg = config.get("safety", {})
        self.family: str = str(rcfg.get("family", "Arm"))
        self.joint_names: List[str] = list(
            rcfg.get("joint_names", ["J1_base", "J2_shoulder", "J3_elbow", "J4_wrist1", "J6_wrist3"])
        )
        self.gripper_name: str = str(rcfg.get("gripper_name", "gripperSpool"))
        self.real_open_effort_nm: float = float(gcfg.get("real_open_effort_nm", 1.0))
        self.real_close_effort_nm: float = float(gcfg.get("real_close_effort_nm", -5.0))
        self.max_joint_vel = np.asarray(
            scfg.get("max_joint_vel_rad_s", DEFAULT_MOCK_VEL_LIMITS.tolist()),
            dtype=np.float64,
        )

        self.is_connected: bool = False
        self.mode: ControlBridgeMode = ControlBridgeMode.SIM_ONLY
        self.estop_tripped: bool = False
        self.hold_gripper_in_teach: bool = False
        self.gas_spring_enabled: bool = bool(rcfg.get("enable_gas_spring_comp", False))
        self.last_status_message: str = "Mock Disconnected (SIM_ONLY)"

        self._q: np.ndarray = DEFAULT_MOCK_HOME.copy()
        self._qd: np.ndarray = np.zeros(5, dtype=np.float64)
        self._gripper_pos_rad: float = -0.49
        self._gripper_effort: float = self.real_open_effort_nm

    def sim_gripper_rad_to_real_effort(self, sim_gripper_rad: float) -> float:
        g = float(np.clip(sim_gripper_rad, 0.0, 1.15))
        if g <= 0.22:
            return self.real_open_effort_nm
        if g >= 0.48:
            return self.real_close_effort_nm
        alpha = (g - 0.22) / (0.48 - 0.22)
        return (1.0 - alpha) * self.real_open_effort_nm + alpha * self.real_close_effort_nm

    def scan_network(self, wait_time_s: float = 0.5) -> List[DiscoveredModule]:
        time.sleep(min(float(wait_time_s), 0.35))
        mods = [
            DiscoveredModule(
                family=self.family,
                name=jname,
                mac_address=f"D8:80:39:00:00:{i+1:02X}",
                ip_address=f"10.42.0.{10 + i}",
                serial_number=f"MOCK-X8-{100 + i}",
            )
            for i, jname in enumerate(self.joint_names)
        ]
        mods.append(
            DiscoveredModule(
                family=self.family,
                name=self.gripper_name,
                mac_address="D8:80:39:00:00:06",
                ip_address="10.42.0.16",
                serial_number="MOCK-X5-106",
            )
        )
        self.last_status_message = f"Found {len(mods)} mock module(s) on virtual Ethernet"
        return mods

    def connect(self, align_to_pose: Optional[np.ndarray] = None) -> bool:
        self.is_connected = True
        self.estop_tripped = False
        if align_to_pose is not None:
            self.smooth_move_to(np.asarray(align_to_pose, dtype=np.float64), duration_s=0.4)
        self.last_status_message = f"Connected to {self.family} (5-DoF + Gripper, MOCK)"
        return True

    def disconnect(self) -> None:
        self.is_connected = False
        self.estop_tripped = False
        self.mode = ControlBridgeMode.SIM_ONLY
        self._qd[:] = 0.0
        self.last_status_message = "Mock Disconnected (SIM_ONLY)"

    def trigger_estop(self, reason: str = "Manual E-Stop") -> None:
        self.estop_tripped = True
        self._qd[:] = 0.0
        self.last_status_message = f"SOFT E-STOP: {reason}"

    def clear_estop(self) -> None:
        self.estop_tripped = False
        self.last_status_message = f"E-Stop cleared ({self.mode.value})"

    def get_real_joint_positions(self) -> Optional[np.ndarray]:
        if not self.is_connected:
            return None
        return self._q.copy()

    def get_cached_joint_positions(self) -> Optional[np.ndarray]:
        if not self.is_connected:
            return None
        return self._q.copy()

    def get_cached_joint_velocities(self) -> Optional[np.ndarray]:
        if not self.is_connected:
            return None
        return self._qd.copy()

    def get_cached_joint_efforts(self) -> Optional[np.ndarray]:
        if not self.is_connected:
            return None
        # Smooth physics-plausible gravity + damping mock torque [Nm]
        return np.array(
            [
                0.25 * self._qd[0],
                8.5 * math.sin(float(self._q[1])) + 2.2 * math.sin(float(self._q[1] - self._q[2])),
                -3.1 * math.sin(float(self._q[1] - self._q[2])) + 0.4 * self._qd[2],
                0.65 * math.cos(float(self._q[3])),
                0.08 * self._qd[4],
            ],
            dtype=np.float64,
        )

    def get_cached_gripper_effort(self) -> Optional[float]:
        if not self.is_connected:
            return None
        return float(self._gripper_effort)

    def get_real_gripper_position(self, blocking: bool = False) -> Optional[float]:
        return float(self._gripper_pos_rad) if self.is_connected else None

    def check_cube_grasped(self) -> Tuple[Optional[bool], str]:
        return None, "mock"

    def set_gripper_calibration(self, open_pos_rad: Optional[float] = None, closed_pos_rad: Optional[float] = None) -> None:
        return None

    @property
    def grip_force_n(self) -> float:
        return float(getattr(self, "_grip_force_n", 32.5))

    def set_grip_force_n(self, force_n: float) -> Tuple[float, float]:
        f_n = float(np.clip(float(force_n), 8.0, 45.0))
        self._grip_force_n = f_n
        return f_n, round(f_n / 5.0, 2)

    def auto_calibrate_gripper_torque(self, open_travel_rad: float = 0.72) -> Dict[str, float]:
        return {
            "closed_stop_rad": -0.82,
            "open_stop_rad": round(-0.82 + open_travel_rad, 4),
            "real_closed_pos_rad": -0.80,
            "real_open_pos_rad": round(-0.82 + open_travel_rad, 4),
            "travel_rad": round(open_travel_rad, 4),
            "close_peak_nm": 0.8,
            "open_peak_nm": 0.1,
            "resting_effort_nm": 0.0,
            "pos_limit_state": 2,
        }

    def get_real_joint_velocities(self) -> Optional[np.ndarray]:
        if not self.is_connected:
            return None
        return self._qd.copy()

    def get_health_telemetry(self) -> Dict[str, Optional[float]]:
        if not self.is_connected:
            return {"bus_voltage_v": None, "max_temp_c": None}
        return {"bus_voltage_v": 48.0, "max_temp_c": 34.5}

    def get_sensor_telemetry_dict(self) -> Dict[str, Any]:
        if not self.is_connected:
            return {
                "qd": None,
                "effort": None,
                "voltage": None,
                "temp_c": None,
                "gripper_pos_rad": None,
                "gripper_effort_nm": None,
                "bus_voltage_v": None,
                "max_temp_c": None,
            }
        eff = self.get_cached_joint_efforts()
        return {
            "qd": self._qd.tolist(),
            "effort": eff.tolist() if eff is not None else None,
            "voltage": [48.0, 48.0, 48.0, 47.9, 48.0],
            "temp_c": [33.0, 34.5, 33.8, 32.1, 31.8],
            "gripper_pos_rad": float(self._gripper_pos_rad),
            "gripper_effort_nm": float(self._gripper_effort),
            "bus_voltage_v": 48.0,
            "max_temp_c": 34.5,
        }

    def smooth_move_to(self, target_joints: np.ndarray, duration_s: float = 1.5) -> bool:
        if not self.is_connected:
            return False
        q_start = self._q.copy()
        q_goal = np.clip(
            np.asarray(target_joints[:5], dtype=np.float64),
            DEFAULT_MOCK_JOINT_MIN,
            DEFAULT_MOCK_JOINT_MAX,
        )
        dur = max(0.15, min(float(duration_s), 2.0))
        steps = max(10, int(dur * 100))
        for i in range(1, steps + 1):
            if self.estop_tripped or not self.is_connected:
                self._qd[:] = 0.0
                return False
            s = i / float(steps)
            tau = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            prev = self._q.copy()
            self._q = q_start + tau * (q_goal - q_start)
            self._qd = (self._q - prev) * 100.0
            time.sleep(dur / steps)
        self._qd[:] = 0.0
        return True

    def step_control(
        self,
        q_des: np.ndarray,
        qd_des: Optional[np.ndarray],
        gripper_rad: float,
        dt_s: float,
        extra_downforce_n: float = 0.0,
        allow_floor_contact: bool = False,
    ) -> Optional[np.ndarray]:
        if not self.is_connected:
            return None
        if self.estop_tripped or self.mode == ControlBridgeMode.REAL_TO_SIM:
            self._qd[:] = 0.0
            return self._q.copy()
        if self.mode == ControlBridgeMode.SIM_TO_REAL:
            q_clamped = np.clip(
                np.asarray(q_des[:5], dtype=np.float64),
                DEFAULT_MOCK_JOINT_MIN,
                DEFAULT_MOCK_JOINT_MAX,
            )
            max_step = self.max_joint_vel[:5] * max(dt_s, 1e-3)
            dq = np.clip(q_clamped - self._q, -max_step, max_step)
            self._q = self._q + dq
            self._qd = dq / max(dt_s, 1e-3)
            self._gripper_effort = self.sim_gripper_rad_to_real_effort(gripper_rad)
            alpha = float(np.clip((gripper_rad - 0.02) / (0.53 - 0.02), 0.0, 1.0))
            self._gripper_pos_rad = -0.4897 + alpha * (-0.8222 - (-0.4897))
            return None
        return None


class RealRobotBackend:
    """
    Production backend wrapping `HebiRealRobotBridge` + `HebiKinematics` locally on Ubuntu.
    """

    def __init__(self, config: Dict[str, Any]):
        from hebi_isaac.kinematics import HebiKinematics
        from hebi_isaac.real_hardware import HebiRealRobotBridge

        rcfg = config.get("robot", {})
        base_off = rcfg.get("base_offset_xyz", [0.0, 0.0, 0.02])
        self.kinematics = HebiKinematics(
            base_offset=tuple(base_off),
            enable_gas_spring_comp=bool(rcfg.get("enable_gas_spring_comp", False)),
            gas_spring_offset_nm=rcfg.get("gas_spring_offset_nm", [0.0, -7.0, 0.0, 0.0, 0.0]),
        )
        self.bridge = HebiRealRobotBridge(config=config)
        self._gripper_effort: float = self.bridge.real_open_effort_nm

    @property
    def is_connected(self) -> bool:
        return self.bridge.is_connected

    @property
    def mode(self) -> ControlBridgeMode:
        return self.bridge.mode

    @mode.setter
    def mode(self, val: ControlBridgeMode) -> None:
        self.bridge.mode = ControlBridgeMode(val)

    @property
    def estop_tripped(self) -> bool:
        return self.bridge.estop_tripped

    @property
    def hold_gripper_in_teach(self) -> bool:
        return bool(self.bridge.hold_gripper_in_teach)

    @hold_gripper_in_teach.setter
    def hold_gripper_in_teach(self, val: bool) -> None:
        self.bridge.hold_gripper_in_teach = bool(val)

    @property
    def gas_spring_enabled(self) -> bool:
        return bool(self.kinematics.enable_gas_spring_comp)

    @gas_spring_enabled.setter
    def gas_spring_enabled(self, val: bool) -> None:
        self.kinematics.enable_gas_spring_comp = bool(val)

    @property
    def last_status_message(self) -> str:
        return self.bridge.last_status_message

    @last_status_message.setter
    def last_status_message(self, msg: str) -> None:
        self.bridge.last_status_message = str(msg)

    def scan_network(self, wait_time_s: float = 2.0) -> List[DiscoveredModule]:
        return self.bridge.scan_network(wait_time_s=wait_time_s)

    def connect(self, align_to_pose: Optional[np.ndarray] = None) -> bool:
        return self.bridge.connect(kinematics=self.kinematics, align_to_pose=align_to_pose)

    def disconnect(self) -> None:
        self.bridge.disconnect()

    def trigger_estop(self, reason: str = "Manual E-Stop") -> None:
        self.bridge.trigger_estop(reason)

    def clear_estop(self) -> None:
        self.bridge.clear_estop()

    def get_real_joint_positions(self) -> Optional[np.ndarray]:
        return self.bridge.get_real_joint_positions()

    def get_cached_joint_positions(self) -> Optional[np.ndarray]:
        return self.bridge.get_cached_joint_positions()

    def get_cached_joint_velocities(self) -> Optional[np.ndarray]:
        return self.bridge.get_cached_joint_velocities()

    def get_cached_joint_efforts(self) -> Optional[np.ndarray]:
        return self.bridge.get_cached_joint_efforts()

    def get_cached_gripper_effort(self) -> Optional[float]:
        return self.bridge.get_cached_gripper_effort()

    def get_health_telemetry(self) -> Dict[str, Optional[float]]:
        return self.bridge.get_health_telemetry()

    def get_sensor_telemetry_dict(self) -> Dict[str, Any]:
        return self.bridge.get_sensor_telemetry_dict()

    def get_real_gripper_position(self, blocking: bool = False) -> Optional[float]:
        return self.bridge.get_real_gripper_position(blocking=blocking)

    def check_cube_grasped(self) -> Tuple[Optional[bool], str]:
        return self.bridge.check_cube_grasped()

    def set_gripper_calibration(self, open_pos_rad: Optional[float] = None, closed_pos_rad: Optional[float] = None) -> None:
        if open_pos_rad is not None:
            self.bridge.real_open_pos_rad = float(open_pos_rad)
        if closed_pos_rad is not None:
            self.bridge.real_closed_pos_rad = float(closed_pos_rad)

    @property
    def grip_force_n(self) -> float:
        return float(self.bridge.grip_force_n)

    def set_grip_force_n(self, force_n: float) -> Tuple[float, float]:
        return self.bridge.set_grip_force_n(force_n)

    def auto_calibrate_gripper_torque(self, open_travel_rad: float = 0.72) -> Dict[str, float]:
        return self.bridge.auto_calibrate_gripper_torque(open_travel_rad=open_travel_rad)

    def get_real_joint_velocities(self) -> Optional[np.ndarray]:
        cached = self.bridge.get_cached_joint_velocities()
        if cached is not None:
            return cached
        fbk = self.bridge.arm_feedback
        if fbk is None or not self.bridge.is_connected:
            return None
        try:
            return np.asarray(fbk.velocity, dtype=np.float64).copy()
        except Exception:
            return None

    def smooth_move_to(self, target_joints: np.ndarray, duration_s: float = 3.0) -> bool:
        return self.bridge.smooth_move_to(
            target_joints=target_joints,
            duration_s=duration_s,
            kinematics=self.kinematics,
        )

    def step_control(
        self,
        q_des: np.ndarray,
        qd_des: Optional[np.ndarray],
        gripper_rad: float,
        dt_s: float,
        extra_downforce_n: float = 0.0,
        allow_floor_contact: bool = False,
    ) -> Optional[np.ndarray]:
        self._gripper_effort = self.bridge.sim_gripper_rad_to_real_effort(gripper_rad)
        return self.bridge.step_bridge(
            sim_target_joints=q_des,
            sim_gripper_open_rad=gripper_rad,
            kinematics=self.kinematics,
            sim_target_velocities=qd_des,
            dt_s=dt_s,
            extra_downforce_n=extra_downforce_n,
            allow_floor_contact=allow_floor_contact,
        )


class MockCameraBackend:
    """
    Synthetic Intel RealSense D435 RGB-D generator with a geometrically projected tabletop
    `DICT_4X4_50` ArUco marker (ID 0 at `[0.38, 0.0, 0.0]`) so `--calibrate-camera` and
    compressed RGB-D streaming can be end-to-end verified without physical USB3 hardware.
    """

    def __init__(
        self,
        width: int = REALSENSE_WIDTH,
        height: int = REALSENSE_HEIGHT,
        fps: int = 30,
        extrinsics_T_world_cam: Optional[np.ndarray] = None,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)

        if extrinsics_T_world_cam is not None:
            T = np.asarray(extrinsics_T_world_cam, dtype=np.float64)
            self.camera_pos = T[:3, 3].copy()
            self.rot_world_opencv = T[:3, :3].copy()
        else:
            self.camera_pos = DEFAULT_CAM_POS.copy()
            _, self.rot_world_opencv, _ = compute_lookat_frames(self.camera_pos, DEFAULT_LOOK_AT)

        fx = (REALSENSE_FOCAL_LENGTH_MM / REALSENSE_H_APERTURE_MM) * float(self.width)
        self._intrinsics_K = np.array(
            [[fx, 0.0, self.width * 0.5], [0.0, fx, self.height * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._dist_coeffs = np.zeros(5, dtype=np.float64)
        self._base_rgb, self._base_depth = self._render_synthetic_tabletop()
        self._frame_counter = 0

    def _render_synthetic_tabletop(self) -> Tuple[np.ndarray, np.ndarray]:
        h, w = self.height, self.width
        rgb = np.full((h, w, 3), (48, 52, 58), dtype=np.uint8)

        # Ray-plane intersection with Z=0 tabletop for realistic depth image [m]
        K = self._intrinsics_K
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        x_n = (uu - K[0, 2]) / K[0, 0]
        y_n = (vv - K[1, 2]) / K[1, 1]
        dirs_cam = np.stack([x_n, y_n, np.ones_like(x_n)], axis=-1)
        dirs_world = dirs_cam @ self.rot_world_opencv.T
        dz = dirs_world[..., 2]
        valid = dz < -1e-4
        t_hit = np.zeros((h, w), dtype=np.float64)
        t_hit[valid] = -self.camera_pos[2] / dz[valid]
        depth_m = np.where(valid & (t_hit > 0.05) & (t_hit < 3.0), t_hit, 0.0).astype(np.float32)

        # Render a crisp 50 mm ArUco DICT_4X4_50 ID=0 marker on a white square at [0.38, 0.0, 0.0]
        try:
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            marker_px = 240
            if hasattr(cv2.aruco, "generateImageMarker"):
                marker_gray = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_px)
            else:
                marker_gray = cv2.aruco.drawMarker(aruco_dict, 0, marker_px)

            border = 36
            pad_size = marker_px + 2 * border
            padded = np.full((pad_size, pad_size), 245, dtype=np.uint8)
            padded[border : border + marker_px, border : border + marker_px] = marker_gray
            padded_rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)

            # Map exact black-square corners [border .. border+marker_px] to 50 mm world corners
            half_m = 0.025
            cx_w, cy_w, cz_w = 0.38, 0.0, 0.0
            marker_world = np.array(
                [
                    [cx_w + half_m, cy_w + half_m, cz_w],
                    [cx_w + half_m, cy_w - half_m, cz_w],
                    [cx_w - half_m, cy_w - half_m, cz_w],
                    [cx_w - half_m, cy_w + half_m, cz_w],
                ],
                dtype=np.float64,
            )
            R_cw = self.rot_world_opencv.T
            t_cw = -(R_cw @ self.camera_pos)
            rvec, _ = cv2.Rodrigues(R_cw)
            img_pts, _ = cv2.projectPoints(marker_world, rvec, t_cw, K, self._dist_coeffs)
            dst_quad = img_pts.reshape(4, 2).astype(np.float32)
            src_quad = np.array(
                [
                    [border, border],
                    [border + marker_px, border],
                    [border + marker_px, border + marker_px],
                    [border, border + marker_px],
                ],
                dtype=np.float32,
            )
            H_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
            warped = cv2.warpPerspective(padded_rgb, H_mat, (w, h), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full((pad_size, pad_size), 255, dtype=np.uint8), H_mat, (w, h))
            rgb[mask > 127] = warped[mask > 127]
        except Exception:
            pass

        return rgb, depth_m

    def initialize_sensor(self) -> bool:
        return True

    def stop(self) -> None:
        pass

    def get_intrinsics_matrix(self) -> np.ndarray:
        return self._intrinsics_K.copy()

    def get_extrinsics_cam_to_world(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rot_world_opencv
        T[:3, 3] = self.camera_pos
        return T

    def set_extrinsics_cam_to_world(self, T_world_cam_opencv: np.ndarray) -> None:
        T = np.asarray(T_world_cam_opencv, dtype=np.float64)
        self.camera_pos = T[:3, 3].copy()
        self.rot_world_opencv = T[:3, :3].copy()

    def capture_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        self._frame_counter += 1
        rgb = self._base_rgb.copy()
        cv2.putText(
            rgb,
            f"MOCK REALSENSE D435 #{self._frame_counter}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (90, 235, 160),
            2,
            cv2.LINE_AA,
        )
        return rgb, self._base_depth.copy()

    def calibrate_extrinsics_from_aruco(
        self,
        marker_size_m: float = 0.050,
        marker_world_center: Tuple[float, float, float] = (0.38, 0.0, 0.0),
        marker_id: int = 0,
        save_to_yaml: Optional[Path] = None,
    ) -> Optional[np.ndarray]:
        # Reuse the exact OpenCV ArUco + solvePnP algorithm on our synthetic frame
        rgb, _ = self.capture_rgbd()
        if rgb is None:
            return None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "ArucoDetector"):
            det_params = cv2.aruco.DetectorParameters()
            det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            detector = cv2.aruco.ArucoDetector(aruco_dict, det_params)
            corners, ids, _ = detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict)
        if ids is None:
            return None
        target_corners = None
        for c, i in zip(corners, ids.flatten()):
            if int(i) == int(marker_id):
                target_corners = c.reshape(4, 2).astype(np.float64)
                break
        if target_corners is None:
            return None
        h = float(marker_size_m) * 0.5
        cx_w, cy_w, cz_w = marker_world_center
        obj_pts_marker = np.array(
            [
                [-h, +h, 0.0],
                [+h, +h, 0.0],
                [+h, -h, 0.0],
                [-h, -h, 0.0],
            ],
            dtype=np.float64,
        )
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts_marker,
            target_corners,
            self._intrinsics_K,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok:
            return None
        R_cam_marker, _ = cv2.Rodrigues(rvec)
        T_cam_marker = np.eye(4, dtype=np.float64)
        T_cam_marker[:3, :3] = R_cam_marker
        T_cam_marker[:3, 3] = tvec.reshape(3)

        T_world_marker = np.eye(4, dtype=np.float64)
        T_world_marker[:3, :3] = np.array(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        T_world_marker[:3, 3] = np.array([cx_w, cy_w, cz_w], dtype=np.float64)
        T_world_cam = T_world_marker @ np.linalg.inv(T_cam_marker)
        self.set_extrinsics_cam_to_world(T_world_cam)
        return T_world_cam


class RobotAgentServer:
    """
    Coordinates the local 100 Hz robot control thread, local RealSense capture thread,
    and async WebSocket server for the remote Windows PC.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_BRIDGE_PORT,
        mock: bool = False,
        enable_camera: bool = True,
        camera_stream_fps: float = 5.0,
        jpeg_quality: int = 85,
        link_timeout_s: float = 0.75,
        link_estop_s: float = 2.0,
    ):
        self.cfg = _load_yaml_config()
        remote_cfg = self.cfg.get("remote", {})
        rcfg = self.cfg.get("robot", {})

        self.host = str(host)
        self.port = int(port)
        self.mock = bool(mock)
        self.enable_camera = bool(enable_camera)
        self.camera_stream_fps = float(camera_stream_fps or remote_cfg.get("camera_stream_fps", 5.0))
        self.jpeg_quality = int(jpeg_quality or remote_cfg.get("jpeg_quality", 85))
        self.link_timeout_s = float(link_timeout_s or remote_cfg.get("link_timeout_s", 0.75))
        self.link_estop_s = float(link_estop_s or remote_cfg.get("link_estop_s", 2.0))
        self.control_hz = float(rcfg.get("feedback_frequency_hz", 100.0))

        self.robot: Any = MockRobotBackend(self.cfg) if self.mock else RealRobotBackend(self.cfg)
        self.camera: Any = None
        self.camera_ready: bool = False
        self._init_camera()

        # Thread synchronization for 100 Hz hardware access
        self._hw_lock = threading.RLock()
        self._stop_event = threading.Event()

        # Latest command targets from Windows PC
        self._cmd_lock = threading.Lock()
        self._target_q: Optional[np.ndarray] = None
        self._target_qd: Optional[np.ndarray] = None
        self._target_gripper_rad: float = 0.02
        self._last_target_rx_t: float = 0.0
        self._link_hold_active: bool = False

        # Latest cached telemetry (updated by 100 Hz control thread)
        self._tel_lock = threading.Lock()
        self._real_q: Optional[np.ndarray] = None
        self._real_qd: Optional[np.ndarray] = None
        self._health: Dict[str, Optional[float]] = {"bus_voltage_v": None, "max_temp_c": None}
        self._measured_loop_hz: float = 0.0

        # Camera latest frame cache
        self._cam_lock = threading.Lock()
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_depth: Optional[np.ndarray] = None
        self._latest_frame_t: float = 0.0
        self._frame_seq: int = 0

        # Connected WebSocket clients & asyncio loop handle
        self._clients: Set[Any] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._control_thread: Optional[threading.Thread] = None
        self._camera_thread: Optional[threading.Thread] = None

    def _init_camera(self) -> None:
        if not self.enable_camera:
            self.camera = None
            self.camera_ready = False
            return

        cam_cfg = self.cfg.get("camera", {})
        ext = cam_cfg.get("real_extrinsics_T_world_cam")
        ext_mat = np.asarray(ext, dtype=np.float64) if ext is not None else None
        width = int(cam_cfg.get("width", REALSENSE_WIDTH))
        height = int(cam_cfg.get("height", REALSENSE_HEIGHT))
        fps = int(cam_cfg.get("fps", 30))

        if self.mock:
            self.camera = MockCameraBackend(width=width, height=height, fps=fps, extrinsics_T_world_cam=ext_mat)
            self.camera_ready = self.camera.initialize_sensor()
            return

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
                print(f"[Agent] RealSense D435 initialized ({width}x{height} @ {fps} fps).", flush=True)
            else:
                print("[Agent] WARNING: RealSense D435 did not initialize; running without camera.", flush=True)
        except Exception as exc:
            print(f"[Agent] WARNING: RealSense D435 unavailable ({exc}); running without camera.", flush=True)
            self.camera = None
            self.camera_ready = False

    def _control_loop_worker(self) -> None:
        dt_nom = 1.0 / max(self.control_hz, 20.0)
        last_t = time.perf_counter()
        hz_ema = self.control_hz
        sim_only_poll_counter = 0

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            dt = float(np.clip(t0 - last_t, 1e-3, 0.05))
            last_t = t0
            hz_ema = 0.92 * hz_ema + 0.08 * (1.0 / max(dt, 1e-4))

            with self._hw_lock:
                if self.robot.is_connected:
                    with self._cmd_lock:
                        q_des = self._target_q.copy() if self._target_q is not None else None
                        qd_des = self._target_qd.copy() if self._target_qd is not None else None
                        grip_rad = self._target_gripper_rad
                        last_rx_t = self._last_target_rx_t

                    mode = self.robot.mode
                    if mode == ControlBridgeMode.SIM_TO_REAL and not self.robot.estop_tripped:
                        rx_age = (t0 - last_rx_t) if last_rx_t > 0.0 else 0.0
                        if last_rx_t > 0.0 and rx_age > self.link_estop_s:
                            self.robot.trigger_estop(
                                f"Wi-Fi link timeout ({rx_age:.1f}s > {self.link_estop_s:.1f}s)"
                            )
                            self._link_hold_active = False
                        elif q_des is None or (last_rx_t > 0.0 and rx_age > self.link_timeout_s):
                            # Soft hold at current/last safe pose with zero velocity while Wi-Fi recovers
                            hold_q = q_des if q_des is not None else self.robot.get_real_joint_positions()
                            if hold_q is not None:
                                self.robot.step_control(
                                    q_des=hold_q,
                                    qd_des=np.zeros(5, dtype=np.float64),
                                    gripper_rad=grip_rad,
                                    dt_s=dt,
                                )
                                self._link_hold_active = True
                        else:
                            self._link_hold_active = False
                            self.robot.step_control(
                                q_des=q_des,
                                qd_des=qd_des,
                                gripper_rad=grip_rad,
                                dt_s=dt,
                            )
                    elif mode == ControlBridgeMode.REAL_TO_SIM or self.robot.estop_tripped:
                        self._link_hold_active = False
                        fallback_q = q_des if q_des is not None else DEFAULT_MOCK_HOME
                        self.robot.step_control(
                            q_des=fallback_q,
                            qd_des=np.zeros(5, dtype=np.float64),
                            gripper_rad=grip_rad,
                            dt_s=dt,
                        )
                    else:
                        # SIM_ONLY while connected: read encoder feedback at ~25 Hz without commanding torque
                        self._link_hold_active = False
                        sim_only_poll_counter += 1

                    # Sample latest encoder positions & actuator health
                    if mode != ControlBridgeMode.SIM_ONLY or (sim_only_poll_counter % 4 == 0):
                        q_now = self.robot.get_real_joint_positions()
                        qd_now = self.robot.get_real_joint_velocities()
                        health = self.robot.get_health_telemetry()
                        with self._tel_lock:
                            if q_now is not None:
                                self._real_q = q_now
                            if qd_now is not None:
                                self._real_qd = qd_now
                            self._health = health
                            self._measured_loop_hz = hz_ema
                else:
                    self._link_hold_active = False
                    with self._tel_lock:
                        self._measured_loop_hz = 0.0

            elapsed = time.perf_counter() - t0
            sleep_s = dt_nom - elapsed
            if sleep_s > 0.0005:
                time.sleep(sleep_s)

    def _camera_loop_worker(self) -> None:
        if self.camera is None or not self.camera_ready:
            return
        target_period = 1.0 / 30.0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                rgb, depth = self.camera.capture_rgbd()
                if rgb is not None and depth is not None:
                    with self._cam_lock:
                        self._latest_rgb = rgb
                        self._latest_depth = depth
                        self._latest_frame_t = time.time()
            except Exception:
                time.sleep(0.1)
            rem = target_period - (time.perf_counter() - t0)
            if rem > 0.001:
                time.sleep(rem)

    def _build_telemetry_packet(self) -> Dict[str, Any]:
        with self._tel_lock:
            real_q = self._real_q.tolist() if self._real_q is not None else None
            real_qd = self._real_qd.tolist() if self._real_qd is not None else None
            health = dict(self._health)
            loop_hz = float(self._measured_loop_hz)

        with self._cmd_lock:
            rx_age = (time.perf_counter() - self._last_target_rx_t) if self._last_target_rx_t > 0.0 else None

        status_msg = self.robot.last_status_message
        if self._link_hold_active and not self.robot.estop_tripped:
            status_msg = f"Wi-Fi hold ({rx_age:.2f}s) | {status_msg}"

        return {
            "type": "telemetry",
            "connected": bool(self.robot.is_connected),
            "mode": self.robot.mode.value,
            "estop_tripped": bool(self.robot.estop_tripped),
            "gas_spring": bool(self.robot.gas_spring_enabled),
            "status_message": status_msg,
            "real_q": real_q,
            "real_qd": real_qd,
            "gripper_effort": float(getattr(self.robot, "_gripper_effort", 0.0)),
            "bus_voltage_v": health.get("bus_voltage_v"),
            "max_temp_c": health.get("max_temp_c"),
            "loop_hz": round(loop_hz, 1),
            "camera_ready": bool(self.camera_ready),
            "mock_mode": bool(self.mock),
            "link_rx_age_s": round(rx_age, 3) if rx_age is not None else None,
        }

    def _encode_latest_rgbd(self) -> Optional[bytes]:
        if not self.camera_ready:
            return None
        with self._cam_lock:
            if self._latest_rgb is None or self._latest_depth is None:
                return None
            rgb = self._latest_rgb.copy()
            depth = self._latest_depth.copy()
            ts = self._latest_frame_t
            self._frame_seq += 1
            fid = self._frame_seq
        return encode_rgbd_frame(
            rgb=rgb,
            depth_m=depth,
            frame_id=fid,
            timestamp=ts,
            jpeg_quality=self.jpeg_quality,
        )

    def _execute_rpc_sync(self, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if action == "scan_network":
            wait_s = float(params.get("wait_time_s", 2.0))
            with self._hw_lock:
                mods = self.robot.scan_network(wait_time_s=wait_s)
                msg = self.robot.last_status_message
            return {
                "ok": True,
                "status_message": msg,
                "modules": [
                    {
                        "family": m.family,
                        "name": m.name,
                        "mac_address": m.mac_address,
                        "ip_address": m.ip_address,
                        "serial_number": m.serial_number,
                    }
                    for m in mods
                ],
            }

        if action == "connect":
            align = params.get("align_to_pose")
            align_arr = np.asarray(align, dtype=np.float64) if align is not None else None
            if "gas_spring" in params:
                self.robot.gas_spring_enabled = bool(params["gas_spring"])
            with self._hw_lock:
                ok = self.robot.connect(align_to_pose=align_arr)
                q_now = self.robot.get_real_joint_positions()
                msg = self.robot.last_status_message
            if ok and q_now is not None:
                with self._cmd_lock:
                    self._target_q = q_now.copy()
                    self._target_qd = np.zeros(5, dtype=np.float64)
                    self._last_target_rx_t = 0.0
                with self._tel_lock:
                    self._real_q = q_now.copy()
            return {"ok": bool(ok), "status_message": msg}

        if action == "disconnect":
            with self._hw_lock:
                self.robot.disconnect()
                msg = self.robot.last_status_message
            with self._cmd_lock:
                self._target_q = None
                self._target_qd = None
                self._last_target_rx_t = 0.0
            return {"ok": True, "status_message": msg}

        if action == "set_mode":
            new_mode = ControlBridgeMode(str(params.get("mode", ControlBridgeMode.SIM_ONLY.value)))
            with self._hw_lock:
                if new_mode != ControlBridgeMode.SIM_ONLY and not self.robot.is_connected:
                    return {"ok": False, "error": "Connect Real Arm first before changing bridge mode."}
                self.robot.mode = new_mode
                q_now = self.robot.get_real_joint_positions()
                self.robot.last_status_message = f"Active Bridge Mode: {new_mode.value}"
            with self._cmd_lock:
                if q_now is not None:
                    self._target_q = q_now.copy()
                    self._target_qd = np.zeros(5, dtype=np.float64)
                self._last_target_rx_t = time.perf_counter() if new_mode == ControlBridgeMode.SIM_TO_REAL else 0.0
            return {"ok": True, "mode": new_mode.value, "status_message": self.robot.last_status_message}

        if action == "smooth_move_to":
            target = params.get("target_joints")
            if target is None:
                return {"ok": False, "error": "Missing target_joints"}
            dur = float(params.get("duration_s", 3.0))
            if "gas_spring" in params:
                self.robot.gas_spring_enabled = bool(params["gas_spring"])
            q_goal = np.asarray(target, dtype=np.float64)
            with self._hw_lock:
                ok = self.robot.smooth_move_to(q_goal, duration_s=dur)
                q_now = self.robot.get_real_joint_positions()
            if ok and q_now is not None:
                with self._cmd_lock:
                    self._target_q = q_now.copy()
                    self._target_qd = np.zeros(5, dtype=np.float64)
                    self._last_target_rx_t = time.perf_counter()
            return {"ok": bool(ok), "status_message": self.robot.last_status_message}

        if action == "trigger_estop":
            reason = str(params.get("reason", "Remote Soft E-Stop"))
            with self._hw_lock:
                self.robot.trigger_estop(reason)
                msg = self.robot.last_status_message
            return {"ok": True, "status_message": msg}

        if action == "clear_estop":
            with self._hw_lock:
                self.robot.clear_estop()
                q_now = self.robot.get_real_joint_positions()
                msg = self.robot.last_status_message
            with self._cmd_lock:
                if q_now is not None:
                    self._target_q = q_now.copy()
                    self._target_qd = np.zeros(5, dtype=np.float64)
                self._last_target_rx_t = time.perf_counter()
            return {"ok": True, "status_message": msg}

        if action == "set_gas_spring":
            enabled = bool(params.get("enabled", False))
            with self._hw_lock:
                self.robot.gas_spring_enabled = enabled
            return {"ok": True, "gas_spring": enabled}

        if action == "get_camera_info":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "Remote camera is not available on Ubuntu agent."}
            return {
                "ok": True,
                "width": int(self.camera.width),
                "height": int(self.camera.height),
                "fps": int(self.camera.fps),
                "intrinsics_K": self.camera.get_intrinsics_matrix().tolist(),
                "dist_coeffs": np.asarray(getattr(self.camera, "_dist_coeffs", np.zeros(5)), dtype=np.float64).tolist(),
                "extrinsics_T_world_cam": self.camera.get_extrinsics_cam_to_world().tolist(),
                "mock_mode": bool(self.mock),
            }

        if action == "calibrate_aruco":
            if not self.camera_ready or self.camera is None:
                return {"ok": False, "error": "Remote camera is not available for ArUco calibration."}
            marker_size = float(params.get("marker_size_m", 0.050))
            center = tuple(float(x) for x in params.get("marker_world_center", [0.38, 0.0, 0.0]))
            marker_id = int(params.get("marker_id", 0))
            T = self.camera.calibrate_extrinsics_from_aruco(
                marker_size_m=marker_size,
                marker_world_center=center,
                marker_id=marker_id,
            )
            if T is None:
                return {"ok": False, "error": f"ArUco marker ID={marker_id} not detected in camera view."}
            return {"ok": True, "T_world_cam": T.tolist()}

        return {"ok": False, "error": f"Unknown RPC action: {action}"}

    async def _handle_client(self, ws: Any) -> None:
        peer = getattr(ws, "remote_address", ("unknown", 0))
        print(f"[Agent] Client connected from {peer}", flush=True)
        self._clients.add(ws)
        try:
            # Push an initial telemetry snapshot + camera frame immediately on connect
            await ws.send(json.dumps(self._build_telemetry_packet()))
            init_frame = await asyncio.to_thread(self._encode_latest_rgbd)
            if init_frame is not None:
                await ws.send(init_frame)

            async for message in ws:
                if not isinstance(message, str):
                    continue
                try:
                    data = json.loads(message)
                except Exception:
                    continue

                mtype = data.get("type")
                if mtype == "ping":
                    await ws.send(json.dumps({"type": "pong", "client_t": data.get("client_t")}))
                elif mtype == "set_target":
                    q = data.get("q")
                    if q is not None and len(q) >= 5:
                        qd = data.get("qd")
                        with self._cmd_lock:
                            self._target_q = np.asarray(q[:5], dtype=np.float64)
                            self._target_qd = (
                                np.asarray(qd[:5], dtype=np.float64) if qd is not None and len(qd) >= 5 else None
                            )
                            self._target_gripper_rad = float(data.get("gripper_rad", self._target_gripper_rad))
                            self._last_target_rx_t = time.perf_counter()
                        if "gas_spring" in data:
                            self.robot.gas_spring_enabled = bool(data["gas_spring"])
                elif mtype == "rpc":
                    req_id = data.get("req_id")
                    action = str(data.get("action", ""))
                    params = data.get("params") or {}
                    if action == "capture_snapshot":
                        payload = await asyncio.to_thread(self._encode_latest_rgbd)
                        if payload is not None:
                            await ws.send(payload)
                            resp = {"ok": True}
                        else:
                            resp = {"ok": False, "error": "No camera frame available yet."}
                    else:
                        try:
                            resp = await asyncio.to_thread(self._execute_rpc_sync, action, params)
                        except Exception as exc:
                            resp = {"ok": False, "error": str(exc)}
                    resp["type"] = "rpc_response"
                    resp["req_id"] = req_id
                    await ws.send(json.dumps(resp))
        except Exception as exc:
            print(f"[Agent] Client {peer} disconnected ({exc})", flush=True)
        finally:
            self._clients.discard(ws)
            print(f"[Agent] Client {peer} removed (active clients: {len(self._clients)})", flush=True)

    async def _telemetry_broadcast_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._clients:
                payload = json.dumps(self._build_telemetry_packet(), separators=(",", ":"))
                dead = []
                for ws in list(self._clients):
                    try:
                        await ws.send(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    self._clients.discard(ws)
            await asyncio.sleep(0.04)  # 25 Hz telemetry

    async def _camera_broadcast_loop(self) -> None:
        if not self.camera_ready or self.camera_stream_fps <= 0.0:
            return
        period = 1.0 / max(self.camera_stream_fps, 0.5)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            if self._clients:
                payload = await asyncio.to_thread(self._encode_latest_rgbd)
                if payload is not None:
                    dead = []
                    for ws in list(self._clients):
                        try:
                            await ws.send(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        self._clients.discard(ws)
            rem = period - (time.perf_counter() - t0)
            await asyncio.sleep(max(0.01, rem))

    async def run_async(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event.clear()

        self._control_thread = threading.Thread(
            target=self._control_loop_worker,
            name="hebi-100hz-control",
            daemon=True,
        )
        self._control_thread.start()

        if self.camera_ready:
            self._camera_thread = threading.Thread(
                target=self._camera_loop_worker,
                name="realsense-capture",
                daemon=True,
            )
            self._camera_thread.start()

        mode_label = "MOCK (no hardware)" if self.mock else "PHYSICAL HARDWARE"
        cam_label = f"READY (streaming @ {self.camera_stream_fps:.1f} fps, Q={self.jpeg_quality})" if self.camera_ready else "DISABLED"
        print("=" * 72, flush=True)
        print(f"  HEBI A-2085-05G Ubuntu Robot Agent [{mode_label}]", flush=True)
        print(f"  WebSocket Server : ws://{self.host}:{self.port}", flush=True)
        print(f"  Local Control    : {self.control_hz:.0f} Hz (Wi-Fi hold={self.link_timeout_s:.2f}s, E-Stop={self.link_estop_s:.2f}s)", flush=True)
        print(f"  RealSense Camera : {cam_label}", flush=True)
        print("=" * 72, flush=True)

        async with ws_serve(
            self._handle_client,
            self.host,
            self.port,
            ping_interval=5.0,
            ping_timeout=10.0,
            max_size=16 * 1024 * 1024,
        ):
            tel_task = asyncio.create_task(self._telemetry_broadcast_loop())
            cam_task = asyncio.create_task(self._camera_broadcast_loop())
            try:
                while not self._stop_event.is_set():
                    await asyncio.sleep(0.1)
            finally:
                tel_task.cancel()
                cam_task.cancel()
                await asyncio.gather(tel_task, cam_task, return_exceptions=True)

        self.shutdown()

    def request_stop(self) -> None:
        self._stop_event.set()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._control_thread is not None and self._control_thread.is_alive():
            self._control_thread.join(timeout=1.5)
        if self._camera_thread is not None and self._camera_thread.is_alive():
            self._camera_thread.join(timeout=1.5)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="HEBI A-2085-05G Ubuntu Remote Hardware Agent")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_BRIDGE_PORT, help=f"WebSocket port (default: {DEFAULT_BRIDGE_PORT})")
    parser.add_argument("--mock", action="store_true", help="Run in virtual mock hardware mode (no physical robot/camera required)")
    parser.add_argument("--no-camera", action="store_true", help="Disable RealSense D435 camera capture")
    parser.add_argument("--stream-fps", type=float, default=5.0, help="Preview RGB-D stream FPS over Wi-Fi (default: 5.0)")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="RGB JPEG compression quality 30..98 (default: 85)")
    parser.add_argument("--link-timeout", type=float, default=0.75, help="Wi-Fi hold timeout [s] (default: 0.75)")
    parser.add_argument("--link-estop", type=float, default=2.0, help="Wi-Fi Soft E-Stop timeout [s] (default: 2.0)")
    args = parser.parse_args()

    server = RobotAgentServer(
        host=args.host,
        port=args.port,
        mock=args.mock,
        enable_camera=not args.no_camera,
        camera_stream_fps=args.stream_fps,
        jpeg_quality=args.jpeg_quality,
        link_timeout_s=args.link_timeout,
        link_estop_s=args.link_estop,
    )

    def _sig_handler(_signum, _frame):
        print("\n[Agent] Shutdown requested — safely releasing actuators...", flush=True)
        server.request_stop()

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    try:
        asyncio.run(server.run_async())
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
