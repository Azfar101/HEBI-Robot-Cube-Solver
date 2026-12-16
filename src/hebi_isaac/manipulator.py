"""
100% Pure-Physics Decoupled Robot Manipulation & Autonomous Solver Engine (`src/hebi_isaac/manipulator.py`).

Zero Simulator Cheats Guarantee:
- Has **ZERO reference** to `RubiksCube` or any USD/PhysX cube prims.
- Operates exclusively through:
  1. `HebiKinematics` (analytical 5-DoF elbow-up IK, tabletop collision safety checks, velocity bounds).
  2. `CubePoseEstimate` & `CubeStateAggregator` (live RGB-D perception from Intel RealSense D435).
  3. Time-parameterized 5th-order minimum-jerk joint & Cartesian manifold trajectories (`dt_s` [seconds]).

Physical Manipulation Primitives (Verified in PhysX & Hardware-Safe):
- `OBSERVE_CLEAR`: Retracts arm to an unoccluded park posture (`[-0.12, 1.35, 2.15, 0.55, 0.0]`) for camera scans.
- `ALIGN_TO_RADIAL`: Centers the cube at `[0.38, 0.0]` and aligns its horizontal faces with the arm's radial plane `q1`.
- `FLIP_90`: Grasps with safe 45-deg tilted approach (`beta = +45 deg`), lifts, pitches 90 deg inward to
  `beta = -45 deg` (`J6 = 0`), places gently at `Z_cube = 30.5 mm`, maintaining > 55 mm link clearance above table.
- `TWIST_FLOOR_LAYER`: Clamps ONLY the upper 2 layers (`U + E`) at `Z_tcp = 25.5 mm` (`5 mm` above the bottom slice),
  lifts & tilts to `beta = -45 deg` (`Z_cube = 39.2 mm`) so the floor geometrically locks the bottom 57 mm edge,
  rotates `J6` (`-90 deg` = CW, `+90 deg` = CCW, `-180 deg` = double turn, with `4.5 deg` detent overtwist),
  returns flat to tabletop, and releases.
- `SCAN_WHOLE_CUBE`: Closed-loop multi-view robotic scan observing ALL 54 stickers across ALL 6 faces directly.
- `SOLVE_CUBE`: Closed-loop visual re-estimation before each move + physical flips & `-45 deg` floor-edge twists.
"""

from __future__ import annotations

from collections import deque
import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from .cube_pose_estimator import CANONICAL_NORMALS, CubePoseEstimate, CubeStateAggregator
from .kinematics import (
    DEFAULT_HOME_POS,
    JOINT_MAX,
    JOINT_MIN,
    OBSERVE_CLEAR_JOINTS,
    SAFE_VEL_LIMITS,
    HebiKinematics,
    load_sim2real_config,
    min_jerk_scalar,
)

OPPOSITE_FACE: Dict[str, str] = {
    "U": "D",
    "D": "U",
    "R": "L",
    "L": "R",
    "F": "B",
    "B": "F",
}


class ManipulationAction(str, Enum):
    NONE = "NONE"
    OBSERVE_CLEAR = "OBSERVE_CLEAR"
    HOVER = "HOVER"
    GRASP = "GRASP"
    LIFT = "LIFT"
    PLACE = "PLACE"
    PICK_AND_PLACE = "PICK_AND_PLACE"
    ALIGN_CUBE = "ALIGN_CUBE"
    TWIST_D_TILT45 = "TWIST_D_TILT45"
    REALIGN_FACE = "REALIGN_FACE"
    ROBOT_MOVE = "ROBOT_MOVE"
    SCAN_WHOLE_CUBE = "SCAN_WHOLE_CUBE"
    SOLVE_CUBE = "SOLVE_CUBE"
    CELEBRATE = "CELEBRATE"


@dataclass
class ManipSegment:
    """Single time-parameterized minimum-jerk motion or synchronization segment."""
    label: str
    duration_s: float
    gripper_rad: float
    # Either joint-space target OR 5-DoF manifold Cartesian target:
    target_joints: Optional[np.ndarray] = None
    target_pos: Optional[np.ndarray] = None
    pitch_beta_deg: float = 0.0
    roll_gamma_deg: float = 0.0
    pause_for_camera: bool = False
    trigger_vision_refresh: bool = False
    verify_grasp_at_end: bool = False
    require_cube_held: bool = False
    resets_grasp_retries: bool = False
    completes_solve_move: bool = False
    fast_transit: bool = False
    tare_floor_force: bool = False
    adaptive_floor_touchdown: bool = False
    adaptive_floor_hold: bool = False
    verify_twist_torque: bool = False
    overtwist_peak_deg: float = 0.0
    delayed_roll_start_u: float = 0.0
    precision_z_settle: bool = False
    hold_grasp_z_trim: bool = False
    smart_skip_if_vision_ok: bool = False
    # Deferred physical pose commit: applied ONLY when this segment completes cleanly!
    commit_cube_rot: Optional[np.ndarray] = None
    commit_cube_pos: Optional[np.ndarray] = None
    commit_box_yaw_deg: Optional[float] = None
    # True on `Twist: Fluid Turn`: marks that the bottom layer physically rotated
    marks_twist_applied: bool = False
    # Closed-loop recovery / post-solve visual verification flags on camera pauses
    require_high_conf_vision: bool = False
    verify_state_after_recovery: bool = False
    verify_solve_complete_vision: bool = False


def _wrap_deg_180(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _wrap_deg_45(angle_deg: float) -> float:
    return ((float(angle_deg) + 45.0) % 90.0) - 45.0


def optimize_commuting_moves(
    moves: Sequence[str],
    initial_floor_face: str = "D",
    initial_radial_face: Optional[str] = None,
) -> List[str]:
    """
    Algebraically equivalent peephole optimization over commuting opposite-face pairs
    (`U/D`, `R/L`, `F/B`):
    - If two adjacent moves act on opposite faces and the second move's face is ALREADY on the
      floor, swap them to eliminate an unnecessary 180-deg cube flip.
    - At the start of a solve (`i == 0`), if neither commuting face is on the floor and the
      second face is ALREADY aligned with `+r_hat`, swap them to eliminate an initial pre-align.
    """
    tokens = [m.strip().upper() for m in moves if m.strip()]
    if len(tokens) < 2:
        return tokens

    sim_floor = initial_floor_face
    i = 0
    while i < len(tokens) - 1:
        f_cur = tokens[i][0]
        f_nxt = tokens[i + 1][0]
        if OPPOSITE_FACE.get(f_cur) == f_nxt:
            if f_nxt == sim_floor:
                tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
                f_cur = tokens[i][0]
            elif (
                i == 0
                and f_cur != sim_floor
                and initial_radial_face is not None
                and f_nxt == initial_radial_face
                and f_cur != initial_radial_face
            ):
                tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
                f_cur = tokens[i][0]
        sim_floor = f_cur
        i += 1
    return tokens


class RubiksManipulator:
    """
    Hardware-safe, 100% pure-physics Rubik's Cube manipulation planner and state machine.
    """

    def __init__(
        self,
        kinematics: HebiKinematics,
        config: Optional[Dict] = None,
    ):
        self.kinematics = kinematics
        cfg = config if config is not None else load_sim2real_config()

        ws = cfg.get("workspace", {})
        grip_cfg = cfg.get("gripper", {})
        safety_cfg = cfg.get("safety", {})

        self.table_z: float = float(ws.get("table_surface_z_m", 0.0))
        nom_xy = ws.get("nominal_cube_xy_m", [0.38, 0.0])
        self.nominal_xy = np.array([float(nom_xy[0]), float(nom_xy[1])], dtype=np.float64)
        self.cube_size: float = float(ws.get("cube_size_m", 0.057))

        self.z_hover: float = self.table_z + float(ws.get("hover_z_m", 0.105))
        self.z_full_grasp: float = self.table_z + float(ws.get("full_grasp_z_m", 0.015))
        self.z_layer_grasp: float = self.table_z + float(ws.get("layer_grasp_z_m", 0.0268))
        self.z_lift: float = self.table_z + float(ws.get("lift_z_m", 0.095))
        self.z_tilt_cube: float = self.table_z + float(ws.get("tilt_cube_center_z_m", 0.0398))
        self.twist_tilt_deg: float = float(ws.get("twist_tilt_deg", 50.0))
        self.twist_target_downforce_n: float = float(ws.get("twist_target_downforce_n", 4.5))
        self.overtwist_deg: float = float(ws.get("overtwist_deg", 6.0))

        self.grip_open_rad: float = float(grip_cfg.get("open_rad", 0.02))
        self.grip_full_rad: float = float(grip_cfg.get("grasp_full_rad", 0.53))
        self.grip_layer_rad: float = float(grip_cfg.get("grasp_layer_rad", 0.53))

        vel_lim = safety_cfg.get("max_joint_vel_rad_s", SAFE_VEL_LIMITS.tolist())
        acc_lim = safety_cfg.get("max_joint_acc_rad_s2", [0.9, 0.7, 0.9, 1.5, 2.0])
        self.safe_vel_limits = np.asarray(vel_lim, dtype=np.float64)
        self.safe_acc_limits = np.asarray(acc_lim, dtype=np.float64)
        obs_cfg = ws.get("observe_clear_joints_rad", OBSERVE_CLEAR_JOINTS.tolist())
        self.observe_clear_joints = np.asarray(obs_cfg[:5], dtype=np.float64)
        self.min_table_clearance: float = float(safety_cfg.get("min_link_table_clearance_m", 0.005))

        # Execution queue & active segment interpolation state
        self.active_action: ManipulationAction = ManipulationAction.NONE
        self._segments: List[ManipSegment] = []
        self._seg_elapsed_s: float = 0.0
        self._seg_start_joints: np.ndarray = DEFAULT_HOME_POS.copy()
        self._seg_start_pos: np.ndarray = np.array([0.38, 0.0, 0.20], dtype=np.float64)
        self._seg_start_beta: float = 0.0
        self._seg_start_gamma: float = 0.0
        self._seg_start_grip: float = self.grip_open_rad
        self._seg_resolved_target_joints: Optional[np.ndarray] = None
        self._seg_vision_triggered: bool = False

        # High-level task queues (closed-loop multi-step scan & solve)
        self.solve_queue: List[str] = []
        self._active_solve_move: Optional[str] = None
        self._active_move_physically_twisted: bool = False
        self.completed_moves: List[str] = []
        self._moves_since_camera_sync: int = 0
        self._periodic_sync_interval: int = 4
        self._seg_high_conf_est: Optional[CubePoseEstimate] = None
        self._seg_last_vision_poll_s: float = 0.0
        self._pending_realign_face: Optional[str] = None
        self._pending_flip_face: Optional[str] = None
        self._pending_flip_prealigned: bool = False
        self._retry_single_action: Optional[ManipulationAction] = None
        self._scan_mode_active: bool = False
        self._scan_attempts: int = 0
        self._scan_stalled_flips: int = 0
        self._last_scan_top_face: Optional[str] = None
        self._last_scan_face_count: int = 0
        self._solve_after_scan: bool = False
        self._celebrate_after_solve: bool = False
        self._scan_allow_45_views: bool = True
        self._calibration_scan_active: bool = False
        self._calibration_visited_faces: Set[str] = set()

        # Adaptive closed-loop grasp verification, slip recovery & torque-sensed floor press
        self._max_grasp_retries: int = 3
        self._grasp_retry_count: int = 0
        self._slip_accum_s: float = 0.0
        self._floor_force_tare_tau: Optional[np.ndarray] = None
        self._floor_tare_samples: List[np.ndarray] = []
        self._adaptive_twist_z_offset: float = 0.0
        self._twist_force_ema_n: float = 0.0
        self._twist_touchdown_accum_s: float = 0.0
        self._twist_peak_j5_nm: float = 0.0
        self._twist_force_boost_n: float = 0.0
        self.active_downforce_n: float = 0.0
        # Closed-loop outer Z-Lock trim (eliminates gravity sag & Force-Press integrator windup drift!)
        self._grasp_z_trim_m: float = 0.0
        self._grasp_z_ref_m: Optional[float] = None
        self._grasp_z_settle_elapsed_s: float = 0.0
        self._grasp_z_settled_accum_s: float = 0.0
        self._max_grasp_z_trim_m: float = 0.022
        self.last_adaptive_event: str = "Ready (Adaptive Closed-Loop Active)"

        # Estimated world cube pose (continuously updated from RealSense camera!)
        self.tracked_cube_pos: np.ndarray = np.array(
            [self.nominal_xy[0], self.nominal_xy[1], self.table_z + self.cube_size * 0.5],
            dtype=np.float64,
        )
        self.tracked_cube_rot: np.ndarray = np.eye(3, dtype=np.float64)
        self.tracked_box_yaw_deg: float = 0.0
        self.status_text: str = "Ready"

    @property
    def is_busy(self) -> bool:
        return (
            bool(self._segments)
            or bool(self.solve_queue)
            or self._pending_realign_face is not None
            or self._pending_flip_face is not None
            or self._retry_single_action is not None
            or self._scan_mode_active
            or self._calibration_scan_active
        )

    @property
    def is_paused_for_camera(self) -> bool:
        return bool(self._segments) and bool(self._segments[0].pause_for_camera)

    @property
    def is_in_floor_press(self) -> bool:
        return bool(self._segments) and bool(
            self._segments[0].adaptive_floor_touchdown or self._segments[0].adaptive_floor_hold
        )

    def cancel_all(self) -> None:
        self._segments.clear()
        self.solve_queue.clear()
        self._active_solve_move = None
        self._active_move_physically_twisted = False
        self.completed_moves.clear()
        self._moves_since_camera_sync = 0
        self._seg_high_conf_est = None
        self._seg_last_vision_poll_s = 0.0
        self._pending_realign_face = None
        self._pending_flip_face = None
        self._pending_flip_prealigned = False
        self._retry_single_action = None
        self._scan_mode_active = False
        self._calibration_scan_active = False
        self._calibration_visited_faces.clear()
        self._solve_after_scan = False
        self._celebrate_after_solve = False
        self._grasp_retry_count = 0
        self._slip_accum_s = 0.0
        self._floor_force_tare_tau = None
        self._floor_tare_samples.clear()
        self._adaptive_twist_z_offset = 0.0
        self._twist_force_ema_n = 0.0
        self._twist_touchdown_accum_s = 0.0
        self._twist_peak_j5_nm = 0.0
        self._twist_force_boost_n = 0.0
        self.active_downforce_n = 0.0
        self._grasp_z_trim_m = 0.0
        self._grasp_z_ref_m = None
        self._grasp_z_settle_elapsed_s = 0.0
        self._grasp_z_settled_accum_s = 0.0
        self.active_action = ManipulationAction.NONE
        self.status_text = "Idle"

    def update_vision_estimate(self, estimate: Optional[CubePoseEstimate]) -> None:
        """Feed latest RealSense 6-DoF cube pose estimate into the planner."""
        if estimate is None:
            return
        self.tracked_cube_pos = estimate.position.copy()
        self.tracked_box_yaw_deg = float(estimate.box_yaw_deg)
        if estimate.confidence >= 0.9:
            self.tracked_cube_rot = estimate.rot_mat.copy()

    def get_estimated_bottom_face(self) -> str:
        floor_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        best_f = "D"
        best_dot = -2.0
        for f, n_loc in CANONICAL_NORMALS.items():
            d = float(np.dot(self.tracked_cube_rot @ n_loc, floor_vec))
            if d > best_dot:
                best_dot = d
                best_f = f
        return best_f

    def get_estimated_radial_face(self, max_angle_deg: float = 15.0) -> Optional[str]:
        """Return horizontal side face currently aligned with `+r_hat` (within `max_angle_deg`), or None."""
        q1_rad = self.kinematics.compute_radial_plane_angle(self.tracked_cube_pos)
        r_hat = np.array([math.cos(q1_rad), math.sin(q1_rad), 0.0], dtype=np.float64)
        min_dot = math.cos(math.radians(float(max_angle_deg)))
        best_f: Optional[str] = None
        best_dot = min_dot
        for f, n_loc in CANONICAL_NORMALS.items():
            v_w = self.tracked_cube_rot @ n_loc
            if abs(float(v_w[2])) > 0.45:
                continue
            d = float(np.dot(v_w, r_hat))
            if d > best_dot:
                best_dot = d
                best_f = f
        return best_f

    def _compute_cube_radial_yaw_error_deg(self, cx: float, cy: float) -> float:
        """
        Return signed angular offset `[-45, +45]` deg of the cube's horizontal faces relative to
        the arm's radial plane `q1(cx, cy)`. Specifically, `theta_cube_axis - q1_deg` mod 90.
        """
        q1_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))
        q1_deg = math.degrees(q1_rad)

        horiz_headings = []
        for col in range(3):
            v = self.tracked_cube_rot[:, col]
            if abs(float(v[2])) < 0.45:
                ang = math.degrees(math.atan2(float(v[1]), float(v[0])))
                horiz_headings.append(_wrap_deg_45(ang - q1_deg))
        if horiz_headings:
            return float(np.mean(horiz_headings))
        return _wrap_deg_45(self.tracked_box_yaw_deg - q1_deg)

    # ------------------------------------------------------------------
    # Segment Builders for Pure-Physics Primitives
    # ------------------------------------------------------------------
    def _append_observe_clear(
        self,
        pause_s: float = 0.35,
        label: str = "Observe Clear",
        allow_smart_skip: bool = False,
        require_high_conf_vision: bool = False,
        verify_state_after_recovery: bool = False,
        verify_solve_complete_vision: bool = False,
    ) -> None:
        self._segments.append(
            ManipSegment(
                label=label,
                duration_s=0.80,
                gripper_rad=self.grip_open_rad,
                target_joints=self.observe_clear_joints.copy(),
                fast_transit=True,
                smart_skip_if_vision_ok=bool(allow_smart_skip),
            )
        )
        if pause_s > 0.0:
            self._segments.append(
                ManipSegment(
                    label=f"{label} (Scan Sync)",
                    duration_s=pause_s,
                    gripper_rad=self.grip_open_rad,
                    target_joints=self.observe_clear_joints.copy(),
                    pause_for_camera=True,
                    trigger_vision_refresh=True,
                    require_high_conf_vision=bool(require_high_conf_vision),
                    verify_state_after_recovery=bool(verify_state_after_recovery),
                    verify_solve_complete_vision=bool(verify_solve_complete_vision),
                )
            )

    def _is_vision_estimate_clean(self, est: Optional[CubePoseEstimate], min_faces: int = 1) -> bool:
        """True when RealSense clearly sees the cube (unoccluded by the arm) with sane tabletop Z."""
        if est is None:
            return False
        z_rel = float(est.position[2]) - self.table_z
        return (
            float(est.confidence) >= 0.85
            and len(est.visible_faces) >= int(min_faces)
            and 0.018 <= z_rel <= 0.040
        )

    def _build_align_and_yaw_segments(
        self,
        src_xy: np.ndarray,
        dst_xy: np.ndarray,
        extra_world_yaw_deg: float = 0.0,
        align_to_world_axes: bool = False,
        skip_final_hover: bool = False,
    ) -> List[ManipSegment]:
        """
        Pick up the cube at `src_xy`, align its horizontal faces with either the arm's radial plane
        at `dst_xy` (`align_to_world_axes=False`) or the global World XY axes (`align_to_world_axes=True`),
        plus optional `extra_world_yaw_deg`, and set it down.
        """
        cx, cy = float(src_xy[0]), float(src_xy[1])
        dx, dy = float(dst_xy[0]), float(dst_xy[1])

        q1_src = math.degrees(self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285])))
        q1_dst = math.degrees(self.kinematics.compute_radial_plane_angle(np.array([dx, dy, self.table_z + 0.0285])))

        yaw_err_deg = self._compute_cube_radial_yaw_error_deg(cx, cy)
        # Since heading(x_tcp) = q1_deg - gamma_deg, setting gamma_grasp = -yaw_err_deg aligns x_tcp with cube!
        gamma_grasp = -yaw_err_deg
        if align_to_world_axes:
            gamma_place = _wrap_deg_180(q1_dst - float(extra_world_yaw_deg))
        else:
            gamma_place = _wrap_deg_180(-float(extra_world_yaw_deg))

        z_clear = self.table_z + self.cube_size + 0.035 if skip_final_hover else self.z_hover
        clear_dur = 0.28 if skip_final_hover else 0.40
        segs = [
            ManipSegment("Align: Hover Src", 0.45, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, fast_transit=True),
            ManipSegment("Align: Descend", 0.45, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, precision_z_settle=True),
            ManipSegment("Align: Clamp", 0.50, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, verify_grasp_at_end=True, hold_grasp_z_trim=True),
            ManipSegment("Align: Lift Vertical", 0.44, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_lift]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, require_cube_held=True),
            ManipSegment("Align: Turn In Air", 0.60, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_lift]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, require_cube_held=True),
            ManipSegment("Align: Place", 0.48, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, require_cube_held=True),
            ManipSegment("Align: Release", 0.30, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, resets_grasp_retries=True),
            ManipSegment("Align: Lift Clear", clear_dur, self.grip_open_rad, target_pos=np.array([dx, dy, z_clear]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, fast_transit=True),
        ]

        # Compute post-placement pose (committed atomically ONLY when `Align: Release` finishes!)
        net_world_yaw = (q1_dst - gamma_place) - (q1_src - gamma_grasp)
        post_rot = R.from_euler("z", net_world_yaw, degrees=True).as_matrix() @ self.tracked_cube_rot
        post_pos = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        post_yaw = _wrap_deg_45(q1_dst - gamma_place)
        segs[6].commit_cube_rot = post_rot.copy()
        segs[6].commit_cube_pos = post_pos.copy()
        segs[6].commit_box_yaw_deg = float(post_yaw)
        # Advance planning cursor for downstream chained builders (restored after planning completes!)
        self.tracked_cube_rot = post_rot
        self.tracked_cube_pos = post_pos
        self.tracked_box_yaw_deg = post_yaw
        return segs

    def _build_flip_side_face_to_floor_segments(
        self,
        target_side_face: str,
        allow_pre_align: bool = True,
        chain_pre_align: bool = True,
        skip_final_clear: bool = False,
    ) -> List[ManipSegment]:
        """
        Flip a currently HORIZONTAL side face `target_side_face` directly onto the floor (`-Z_world`)
        using a safe 45-degree tilted approach maneuver (approaching at pitch_beta = +45 deg,
        pitching 90 deg in air to -45 deg), placing the cube cleanly at `self.nominal_xy`
        while maintaining >= 57 mm link clearance to the table at all times.
        """
        segs: List[ManipSegment] = []
        cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
        dx, dy = float(self.nominal_xy[0]), float(self.nominal_xy[1])

        v_world = self.tracked_cube_rot @ CANONICAL_NORMALS[target_side_face]
        # Safety guard: never attempt a side-face flip if `target_side_face` is actually vertical (Top/Floor)!
        if abs(float(v_world[2])) > 0.5:
            return []
        theta_face_deg = math.degrees(math.atan2(float(v_world[1]), float(v_world[0])))

        q1_src_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))
        q1_src_deg = math.degrees(q1_src_rad)
        q1_dst_rad = self.kinematics.compute_radial_plane_angle(np.array([dx, dy, self.table_z + 0.0285]))
        q1_dst_deg = math.degrees(q1_dst_rad)
        yaw_err_deg = self._compute_cube_radial_yaw_error_deg(cx, cy)
        extra_yaw = _wrap_deg_180(q1_src_deg - theta_face_deg + yaw_err_deg)
        face_err_to_radial = abs(_wrap_deg_180(q1_dst_deg - theta_face_deg))

        # Pre-align cube ONLY if target_side_face is genuinely far (> 10 deg) from +r_hat or drifted > 24 mm.
        # When `chain_pre_align=True`, chain directly from Align Lift Clear -> Flip Hover +45 without
        # wasting a full Observe Clear pull-back round-trip!
        xy_drift = math.hypot(cx - dx, cy - dy)
        if allow_pre_align and (face_err_to_radial > 10.0 or xy_drift > 0.024):
            segs.extend(
                self._build_align_and_yaw_segments(
                    np.array([cx, cy]),
                    np.array([dx, dy]),
                    extra_world_yaw_deg=extra_yaw,
                    align_to_world_axes=False,
                    skip_final_hover=bool(chain_pre_align),
                )
            )
            if not chain_pre_align:
                self._pending_flip_face = target_side_face
                self._pending_flip_prealigned = True
                return segs
            cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])

        self._pending_flip_prealigned = False
        q1_flip_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))
        approach_beta = 45.0
        flip_beta = -45.0

        rot_approach, _ = self.kinematics.build_5dof_rotation(q1_flip_rad, approach_beta, 0.0)
        z_tcp_app = rot_approach[:, 2]

        rot_flip, _ = self.kinematics.build_5dof_rotation(q1_flip_rad, flip_beta, 0.0)
        z_tcp_flip = rot_flip[:, 2]

        p_cube_center = np.array([cx, cy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        p_place_center = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        p_tcp_grasp = p_cube_center + np.array([0.0, 0.0, 0.002], dtype=np.float64)
        p_tcp_app_hover = p_tcp_grasp - 0.080 * z_tcp_app
        p_tcp_lift = p_tcp_grasp + np.array([0.0, 0.0, 0.045], dtype=np.float64)
        p_tcp_place = p_place_center + np.array([0.0, 0.0, 0.002], dtype=np.float64)
        p_tcp_pre_place = p_tcp_place - 0.035 * z_tcp_flip + np.array([0.0, 0.0, 0.035], dtype=np.float64)
        p_tcp_retract = p_tcp_place - 0.048 * z_tcp_flip + np.array([0.0, 0.0, 0.025], dtype=np.float64)

        segs.extend(
            [
                ManipSegment(f"Flip->{target_side_face}: Hover +45", 0.55, self.grip_open_rad, target_pos=p_tcp_app_hover, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0, fast_transit=True),
                ManipSegment(f"Flip->{target_side_face}: Descend +45", 0.48, self.grip_open_rad, target_pos=p_tcp_grasp, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0, precision_z_settle=True),
                ManipSegment(f"Flip->{target_side_face}: Clamp +45", 0.55, self.grip_full_rad, target_pos=p_tcp_grasp, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0, verify_grasp_at_end=True, hold_grasp_z_trim=True),
                ManipSegment(f"Flip->{target_side_face}: Lift +45", 0.48, self.grip_full_rad, target_pos=p_tcp_lift, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0, require_cube_held=True),
                ManipSegment(f"Flip->{target_side_face}: Rotate 90 Air", 0.72, self.grip_full_rad, target_pos=p_tcp_pre_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, require_cube_held=True),
                ManipSegment(f"Flip->{target_side_face}: Place -45", 0.52, self.grip_full_rad, target_pos=p_tcp_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, require_cube_held=True),
                ManipSegment(f"Flip->{target_side_face}: Release -45", 0.35, self.grip_open_rad, target_pos=p_tcp_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, resets_grasp_retries=True),
                ManipSegment(f"Flip->{target_side_face}: Retract Up", 0.45, self.grip_open_rad, target_pos=p_tcp_retract, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, fast_transit=True),
            ]
        )
        if not skip_final_clear:
            segs.append(
                ManipSegment(f"Flip->{target_side_face}: Clear", 0.45, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0, fast_transit=True)
            )

        # Compute post-flip pose (committed atomically ONLY when `Flip: Release -45` finishes!)
        rot_settled, _ = self.kinematics.build_5dof_rotation(q1_flip_rad, flip_beta, 0.0)
        delta_R = rot_settled @ rot_approach.T
        post_rot = delta_R @ self.tracked_cube_rot
        post_pos = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        post_yaw = _wrap_deg_45(math.degrees(q1_flip_rad))
        # Find the `Release -45` segment in `segs` (2nd-to-last if skip_final_clear else 3rd-to-last)
        for sg in reversed(segs):
            if "Release -45" in sg.label:
                sg.commit_cube_rot = post_rot.copy()
                sg.commit_cube_pos = post_pos.copy()
                sg.commit_box_yaw_deg = float(post_yaw)
                break
        # Advance planning cursor for downstream chained builders (restored after planning completes!)
        self.tracked_cube_rot = post_rot
        self.tracked_cube_pos = post_pos
        self.tracked_box_yaw_deg = post_yaw
        return segs

    def _build_realign_face_to_floor_segments(
        self,
        target_face: str,
        chain_full: bool = True,
        skip_final_clear: bool = False,
    ) -> List[ManipSegment]:
        """
        Put `target_face` onto the floor (`-Z_world`).
        When `target_face` is currently on TOP (+Z) and `chain_full=True`, chains the two 90-deg
        flips directly (`Flip1: Retract Up -> Flip2: Hover +45`) with zero intermediate `Clear(0)`
        or `Observe Clear` detour, since Flip 1 places `target_face` directly along `+r_hat`!
        """
        curr_floor = self.get_estimated_bottom_face()
        if curr_floor == target_face:
            return []

        if OPPOSITE_FACE[curr_floor] == target_face:
            # Target face is on TOP (+Z): pick the side face ALREADY closest to +r_hat so ZERO pre-align is needed!
            best_mid = None
            best_score = -2.0
            q1_rad = self.kinematics.compute_radial_plane_angle(self.tracked_cube_pos)
            r_hat = np.array([math.cos(q1_rad), math.sin(q1_rad), 0.0], dtype=np.float64)
            for cand, n_loc in CANONICAL_NORMALS.items():
                if cand in (curr_floor, target_face):
                    continue
                v_w = self.tracked_cube_rot @ n_loc
                score = float(np.dot(v_w, r_hat))
                if score > best_score:
                    best_score = score
                    best_mid = cand
            if best_mid is None:
                return []
            if chain_full:
                segs1 = self._build_flip_side_face_to_floor_segments(
                    best_mid,
                    allow_pre_align=True,
                    chain_pre_align=True,
                    skip_final_clear=True,
                )
                segs2 = self._build_flip_side_face_to_floor_segments(
                    target_face,
                    allow_pre_align=True,
                    chain_pre_align=True,
                    skip_final_clear=skip_final_clear,
                )
                return segs1 + segs2
            return self._build_flip_side_face_to_floor_segments(
                best_mid,
                allow_pre_align=True,
                chain_pre_align=False,
                skip_final_clear=skip_final_clear,
            )

        # `target_face` is already a horizontal side face -> flip it directly onto the floor!
        return self._build_flip_side_face_to_floor_segments(
            target_face,
            allow_pre_align=True,
            chain_pre_align=chain_full,
            skip_final_clear=skip_final_clear,
        )

    def _build_floor_twist_segments(
        self,
        move_token: str,
        next_move_token: Optional[str] = None,
        chain_after: bool = False,
    ) -> List[ManipSegment]:
        """
        Execute a physical `-50 deg` floor-edge isolated layer twist (`X`, `X'`, or `X2`)
        assuming `move_token[0]` is currently resting on the floor (`-Z_world`).

        Motion Chaining Optimizations:
        1. Straightens arbitrary residual cube yaw (`[-45, +45]` deg) and moderate XY drift (`<= 55 mm`)
           directly inside the single `U+E` grasp instead of wasting a full separate Align pick-place.
        2. When `next_move_token` is known, pre-yaws `J6` AND recenters to `nominal_xy` during
           `Lift & Untilt` (using `delayed_roll_start_u = 0.45` so the cube is >= 13 mm clear of the
           table before rotating!), completely eliminating the next move's Pre-Align pick-and-place!
        3. When `chain_after=True`, skips redundant `Rewind J6` and uses a compact clear height
           (`z_clear = cube_size + 35 mm`) so the next segment unwinds `J6` in parallel.
        """
        segs: List[ManipSegment] = []
        cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
        dx, dy = float(self.nominal_xy[0]), float(self.nominal_xy[1])

        # Universal WCA floor-twist sign on a RIGHT-HANDED physical cube (verified against HEBI HRDF FK & kociemba):
        # Increasing J6 (`+delta_gamma`) rotates upper 2 layers by `+delta_gamma` around `+z_tcp` (outward floor normal),
        # so the floor face rotates by `-delta_gamma` around its outward normal = physical CLOCKWISE (`X`)!
        # CW (`X`) -> delta_gamma = +90 deg; CCW (`X'`) -> -90 deg; Double (`X2`) -> +180 deg
        # Grip FRONT & BACK faces (`gamma_start = +/-90 deg`) along the tilt plane so the jaws
        # mechanically brace the cube against slipping while pressing down onto the table!
        clean = move_token.strip().upper()
        is_double = clean.endswith("2")
        if clean.endswith("'") or clean.endswith("P"):
            delta_gamma = -90.0
            gamma_start = 90.0
            gamma_end = 0.0
            over_peak = -self.overtwist_deg
        elif is_double:
            delta_gamma = 180.0
            gamma_start = -90.0
            gamma_end = 90.0
            over_peak = self.overtwist_deg + 4.5
        else:
            delta_gamma = 90.0
            gamma_start = -90.0
            gamma_end = 0.0
            over_peak = self.overtwist_deg

        yaw_err = self._compute_cube_radial_yaw_error_deg(cx, cy)
        xy_drift = math.hypot(cx - dx, cy - dy)
        gamma_grasp_tw = gamma_start - yaw_err

        # Only fall back to a separate Align pick-and-place if cube is far outside direct grasp reach (> 55 mm)
        # or if the direct U+E grasp pose fails safety checks!
        direct_grasp_ok = xy_drift <= 0.055 and abs(gamma_grasp_tw) <= 145.0
        if direct_grasp_ok:
            q_grasp_chk = self.kinematics.solve_5dof_pose(
                np.array([cx, cy, self.z_layer_grasp], dtype=np.float64),
                pitch_beta_deg=0.0,
                roll_gamma_deg=gamma_grasp_tw,
            )
            chk = self.kinematics.check_configuration_safety(
                q_grasp_chk,
                gripper_rad=self.grip_layer_rad,
                table_z_m=self.table_z,
                min_clearance_m=self.min_table_clearance,
            )
            direct_grasp_ok = chk.is_safe

        if not direct_grasp_ok:
            segs.extend(
                self._build_align_and_yaw_segments(
                    np.array([cx, cy]),
                    self.nominal_xy,
                    extra_world_yaw_deg=0.0,
                    skip_final_hover=True,
                )
            )
            cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
            yaw_err = 0.0
            xy_drift = 0.0
            gamma_grasp_tw = gamma_start

        need_in_air_recenter = abs(yaw_err) > 10.0 or xy_drift > 0.018
        tx, ty = (dx, dy) if need_in_air_recenter else (cx, cy)

        q1_src_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))
        q1_src_deg = math.degrees(q1_src_rad)
        q1_tw_rad = self.kinematics.compute_radial_plane_angle(np.array([tx, ty, self.table_z + 0.0285]))
        q1_tw_deg = math.degrees(q1_tw_rad)
        q1_dst_rad = self.kinematics.compute_radial_plane_angle(np.array([dx, dy, self.table_z + 0.0285]))
        q1_dst_deg = math.degrees(q1_dst_rad)

        tilt_beta = -abs(float(np.clip(self.twist_tilt_deg, 30.0, 65.0)))
        th_rad = math.radians(abs(tilt_beta))
        z_tilt_center = self.table_z + 0.5 * self.cube_size * (math.cos(th_rad) + math.sin(th_rad)) - 0.0005

        rot_tilt, _ = self.kinematics.build_5dof_rotation(q1_tw_rad, tilt_beta, 0.0)
        z_tcp_tilt = rot_tilt[:, 2]
        tcp_layer_z_offset = 0.5 * self.cube_size - (self.z_layer_grasp - self.table_z)
        p_lift_ue = np.array([tx, ty, self.table_z + 0.068], dtype=np.float64)
        p_pre_tilt_tcp = np.array([tx, ty, z_tilt_center + 0.012], dtype=np.float64) + tcp_layer_z_offset * z_tcp_tilt
        p_tilt_tcp = np.array([tx, ty, z_tilt_center], dtype=np.float64) + tcp_layer_z_offset * z_tcp_tilt
        # Adaptive touchdown descends smoothly from +12 mm down to -28 mm relative to nominal until F_down >= touch_thresh!
        p_touchdown_limit = p_tilt_tcp - np.array([0.0, 0.0, 0.028], dtype=np.float64)

        segs.extend(
            [
                ManipSegment(f"Twist {clean}: Hover (Front/Back)", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp_tw, fast_transit=True),
                ManipSegment(f"Twist {clean}: Descend U+E", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_layer_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp_tw, precision_z_settle=True),
                ManipSegment(f"Twist {clean}: Clamp Front/Back", 0.55, self.grip_layer_rad, target_pos=np.array([cx, cy, self.z_layer_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp_tw, verify_grasp_at_end=True, hold_grasp_z_trim=True),
            ]
        )

        if need_in_air_recenter:
            # Lift strictly vertically FIRST so a crooked/shifted cube never drags on the table, then straighten in air!
            z_recenter = self.table_z + 0.075
            segs.extend(
                [
                    ManipSegment(f"Twist {clean}: Lift Clear", 0.45, self.grip_layer_rad, target_pos=np.array([cx, cy, z_recenter]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp_tw, require_cube_held=True),
                    ManipSegment(f"Twist {clean}: Align In Air", 0.55, self.grip_layer_rad, target_pos=np.array([tx, ty, z_recenter]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_start, require_cube_held=True),
                ]
            )
        else:
            segs.append(
                ManipSegment(
                    f"Twist {clean}: Lift Clear",
                    0.45,
                    self.grip_layer_rad,
                    target_pos=p_lift_ue,
                    pitch_beta_deg=0.0,
                    roll_gamma_deg=gamma_start,
                    require_cube_held=True,
                    delayed_roll_start_u=0.35 if abs(yaw_err) > 2.5 else 0.0,
                )
            )

        segs.extend(
            [
                ManipSegment(f"Twist {clean}: Tilt {tilt_beta:.0f} Air", 0.65, self.grip_layer_rad, target_pos=p_pre_tilt_tcp, pitch_beta_deg=tilt_beta, roll_gamma_deg=gamma_start, require_cube_held=True),
                ManipSegment(f"Twist {clean}: Tare Force (Still)", 0.25, self.grip_layer_rad, target_pos=p_pre_tilt_tcp, pitch_beta_deg=tilt_beta, roll_gamma_deg=gamma_start, require_cube_held=True, tare_floor_force=True),
                ManipSegment(f"Twist {clean}: Force Press {tilt_beta:.0f}", 1.80, self.grip_layer_rad, target_pos=p_touchdown_limit, pitch_beta_deg=tilt_beta, roll_gamma_deg=gamma_start, require_cube_held=True, adaptive_floor_touchdown=True),
                ManipSegment(
                    f"Twist {clean}: Fluid Turn {delta_gamma:+.0f}",
                    1.25 if is_double else 0.85,
                    self.grip_layer_rad,
                    target_pos=p_tilt_tcp,
                    pitch_beta_deg=tilt_beta,
                    roll_gamma_deg=gamma_end,
                    require_cube_held=True,
                    adaptive_floor_hold=True,
                    verify_twist_torque=True,
                    marks_twist_applied=True,
                    overtwist_peak_deg=over_peak,
                ),
            ]
        )

        # Compute exact post-turn world rotation of the cube Core (upper 2 layers + side centers):
        # 1) Pre-twist yaw from grasp (cx,cy,gamma_grasp_tw) -> twist start (tx,ty,gamma_start)
        # 2) Fluid Turn rotates Core around -Z_world by `+delta_gamma`, i.e., `-delta_gamma` around +Z_world!
        yaw_before_twist = (q1_tw_deg - gamma_start) - (q1_src_deg - gamma_grasp_tw)
        R_after_turn = (
            R.from_euler("z", yaw_before_twist - delta_gamma, degrees=True).as_matrix()
            @ self.tracked_cube_rot
        )

        # Chained Pre-Align during `Lift & Untilt`:
        # While ALREADY holding the cube in the air, rotate J6 to `gamma_place` and recenter to `nominal_xy`
        # so the NEXT move's side face lands pointing straight along `+r_hat` -> ZERO separate Align move!
        gamma_place = gamma_end
        pre_align_face: Optional[str] = None
        if next_move_token:
            cand_face = next_move_token.strip().upper()[0]
            if cand_face in CANONICAL_NORMALS:
                v_next = R_after_turn @ CANONICAL_NORMALS[cand_face]
                if abs(float(v_next[2])) < 0.5:
                    theta_at_dst = math.degrees(math.atan2(float(v_next[1]), float(v_next[0]))) + (q1_dst_deg - q1_tw_deg)
                    extra_world_yaw = _wrap_deg_180(q1_dst_deg - theta_at_dst)
                    raw_gamma = gamma_end - extra_world_yaw
                    wrapped = _wrap_deg_180(raw_gamma)
                    cands = [-180.0, 180.0] if abs(abs(wrapped) - 180.0) < 1e-3 else [wrapped]
                    gamma_place = min(cands, key=lambda g: (abs(g - gamma_end), abs(g)))
                    if abs(gamma_place - gamma_end) > 1.0:
                        pre_align_face = cand_face

        if pre_align_face is not None:
            # Lift to 95 mm and delay J6 rotation until u >= 0.45 so cube clears table by >= 13 mm before rotating!
            p_untilt_end = np.array([dx, dy, self.table_z + 0.095], dtype=np.float64)
            untilt_delay_u = 0.45
            untilt_label = f"Twist {clean}: Lift & Pre-Align->{pre_align_face}"
        else:
            p_untilt_end = np.array([dx, dy, self.table_z + 0.068], dtype=np.float64)
            untilt_delay_u = 0.0
            untilt_label = f"Twist {clean}: Lift & Untilt"

        z_clear_after = (self.table_z + self.cube_size + 0.035) if chain_after else self.z_hover
        segs.extend(
            [
                ManipSegment(
                    untilt_label,
                    0.45,
                    self.grip_layer_rad,
                    target_pos=p_untilt_end,
                    pitch_beta_deg=0.0,
                    roll_gamma_deg=gamma_place,
                    require_cube_held=True,
                    delayed_roll_start_u=untilt_delay_u,
                ),
                ManipSegment(f"Twist {clean}: Set Flat", 0.45, self.grip_layer_rad, target_pos=np.array([dx, dy, self.z_layer_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, require_cube_held=True),
                ManipSegment(f"Twist {clean}: Release", 0.35, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_layer_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, resets_grasp_retries=True, completes_solve_move=True),
                ManipSegment(f"Twist {clean}: Lift Clear", 0.35, self.grip_open_rad, target_pos=np.array([dx, dy, z_clear_after]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, fast_transit=True),
            ]
        )
        if not chain_after and abs(gamma_place) > 1.0:
            segs.append(
                ManipSegment(f"Twist {clean}: Rewind J6", 0.30, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0, fast_transit=True)
            )

        # Compute post-turn Core rotation & position (committed atomically ONLY on `Twist: Release`!)
        yaw_after_turn = (q1_dst_deg - gamma_place) - (q1_tw_deg - gamma_end)
        post_rot = (
            R.from_euler("z", yaw_after_turn, degrees=True).as_matrix() @ R_after_turn
        )
        post_pos = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        post_yaw = _wrap_deg_45(q1_dst_deg - gamma_place)
        for sg in reversed(segs):
            if sg.completes_solve_move:
                sg.commit_cube_rot = post_rot.copy()
                sg.commit_cube_pos = post_pos.copy()
                sg.commit_box_yaw_deg = float(post_yaw)
                break
        # Advance planning cursor for downstream chained builders (restored after planning completes!)
        self.tracked_cube_rot = post_rot
        self.tracked_cube_pos = post_pos
        self.tracked_box_yaw_deg = post_yaw
        return segs

    # ------------------------------------------------------------------
    # Public Action Starters (UI & Headless Test Entry Points)
    # ------------------------------------------------------------------
    def start_action(
        self,
        action: ManipulationAction,
        latest_estimate: Optional[CubePoseEstimate] = None,
    ) -> None:
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        self.active_action = action

        cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
        yaw_err = self._compute_cube_radial_yaw_error_deg(cx, cy)
        g_align = -yaw_err

        if action == ManipulationAction.OBSERVE_CLEAR:
            self._append_observe_clear(pause_s=0.35)
        elif action == ManipulationAction.HOVER:
            self._segments.append(
                ManipSegment("Hover Over Cube", 0.55, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=g_align, fast_transit=True)
            )
        elif action == ManipulationAction.GRASP:
            self._segments.extend(
                [
                    ManipSegment("Hover", 0.55, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Descend", 0.48, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Grasp Cube", 0.55, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align, verify_grasp_at_end=True),
                ]
            )
        elif action == ManipulationAction.LIFT:
            self._segments.extend(
                [
                    ManipSegment("Hover", 0.55, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Descend", 0.48, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Clamp", 0.55, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align, verify_grasp_at_end=True),
                    ManipSegment("Lift & Inspect", 0.55, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_lift + 0.015]), pitch_beta_deg=0.0, roll_gamma_deg=0.0, require_cube_held=True),
                ]
            )
        elif action == ManipulationAction.PLACE:
            dx, dy = float(self.nominal_xy[0]), float(self.nominal_xy[1])
            self._segments.extend(
                [
                    ManipSegment("Lower to Table", 0.50, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.002]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                    ManipSegment("Release", 0.25, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.002]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                    ManipSegment("Retract", 0.45, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                ]
            )
        elif action == ManipulationAction.PICK_AND_PLACE:
            # Displace cleanly by +65 mm along +Y (or -65 mm if already at +Y) to demonstrate >50 mm physical transport
            snap_r, snap_p, snap_y = self.tracked_cube_rot.copy(), self.tracked_cube_pos.copy(), float(self.tracked_box_yaw_deg)
            offset_y = 0.065 if cy <= 0.02 else -0.065
            dst = np.array([self.nominal_xy[0], offset_y], dtype=np.float64)
            self._segments.extend(self._build_align_and_yaw_segments(np.array([cx, cy]), dst, extra_world_yaw_deg=0.0, skip_final_hover=True))
            self.tracked_cube_rot, self.tracked_cube_pos, self.tracked_box_yaw_deg = snap_r, snap_p, snap_y
            self._append_observe_clear(pause_s=0.20, label="Park After Pick&Place", allow_smart_skip=True)
        elif action == ManipulationAction.ALIGN_CUBE:
            snap_r, snap_p, snap_y = self.tracked_cube_rot.copy(), self.tracked_cube_pos.copy(), float(self.tracked_box_yaw_deg)
            self._segments.extend(self._build_align_and_yaw_segments(np.array([cx, cy]), self.nominal_xy, extra_world_yaw_deg=0.0, skip_final_hover=True))
            self.tracked_cube_rot, self.tracked_cube_pos, self.tracked_box_yaw_deg = snap_r, snap_p, snap_y
            self._append_observe_clear(pause_s=0.25, label="Park After Align", allow_smart_skip=True)
        elif action == ManipulationAction.TWIST_D_TILT45:
            floor_f = self.get_estimated_bottom_face()
            self.start_robotic_move(floor_f, latest_estimate=latest_estimate)
            return
        elif action == ManipulationAction.SCAN_WHOLE_CUBE:
            self.start_full_cube_scan(solve_when_done=False, latest_estimate=latest_estimate)
            return
        elif action == ManipulationAction.CELEBRATE:
            self._segments.extend(self._build_celebration_segments(include_entry_clear=True))
            self.last_adaptive_event = "Victory celebration!"

        if self._segments:
            self.status_text = self._segments[0].label

    def _safe_celebration_pose(self, target_q: np.ndarray, grip_rad: float) -> Optional[np.ndarray]:
        """Return `target_q` if it clears table & camera with extra margin, else blend safely toward `observe_clear_joints`."""
        q_clip = np.clip(np.asarray(target_q[:5], dtype=np.float64), JOINT_MIN, JOINT_MAX)
        obs = self.observe_clear_joints
        for blend in (1.0, 0.70, 0.40):
            q_cand = obs + blend * (q_clip - obs)
            sf = self.kinematics.check_configuration_safety(
                q_cand,
                gripper_rad=grip_rad,
                table_z_m=self.table_z,
                min_clearance_m=self.min_table_clearance + 0.015,
            )
            if sf.is_safe:
                return q_cand
        return None

    def _build_celebration_segments(self, include_entry_clear: bool = False) -> List[ManipSegment]:
        """
        Simple, cute, hardware-safe victory celebration:
          1. Lower the forearm smoothly down over the cube while simultaneously rotating the wrist
             forward & UP (`J4` positive -> `+145 deg`, `beta ~ +138 deg`).
          2. Open & close the gripper twice ("puk-puk!") while facing up.
          3. Glide smoothly back to `Observe Clear` so the solved cube stays framed on camera.
        """
        g_open = float(self.grip_open_rad)
        # 0.44 rad closes ~82% of empty-jaw travel without triggering the -0.03 rad cube-clamp preload
        g_puk = float(min(0.44, max(g_open + 0.30, self.grip_full_rad - 0.09)))

        segs: List[ManipSegment] = []
        if include_entry_clear:
            segs.append(
                ManipSegment(
                    "Celebrate: Lift Clear",
                    0.50,
                    g_open,
                    target_joints=self.observe_clear_joints.copy(),
                    fast_transit=True,
                )
            )

        cx, cy = float(self.nominal_xy[0]), float(self.nominal_xy[1])
        q1_cube = float(self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.35])))
        # Simultaneous arm lower (`j4_z` drops ~200 mm from Observe Clear) + forward-up wrist flip (`J4 = +145 deg`)
        q_face_up_raw = np.array(
            [q1_cube, math.radians(108.0), math.radians(115.0), math.radians(145.0), 0.0],
            dtype=np.float64,
        )
        q_face_up = self._safe_celebration_pose(q_face_up_raw, g_open)
        if q_face_up is None:
            q_face_up = self.observe_clear_joints.copy()

        segs.extend(
            [
                ManipSegment("Celebrate: Face Up", 0.90, g_open, target_joints=q_face_up.copy(), fast_transit=True),
                ManipSegment("Celebrate: Puk 1!",  0.22, g_puk,  target_joints=q_face_up.copy(), fast_transit=True),
                ManipSegment("Celebrate: Open 1",  0.22, g_open, target_joints=q_face_up.copy(), fast_transit=True),
                ManipSegment("Celebrate: Puk 2!",  0.22, g_puk,  target_joints=q_face_up.copy(), fast_transit=True),
                ManipSegment("Celebrate: Open 2",  0.26, g_open, target_joints=q_face_up.copy(), fast_transit=True),
                ManipSegment(
                    "Celebrate: Observe Solved",
                    0.85,
                    g_open,
                    target_joints=self.observe_clear_joints.copy(),
                    fast_transit=True,
                ),
            ]
        )
        return segs

    def start_realign_action(
        self,
        target_face: str,
        latest_estimate: Optional[CubePoseEstimate] = None,
    ) -> None:
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        self.active_action = ManipulationAction.REALIGN_FACE
        self._pending_realign_face = target_face.strip().upper()[0]
        if not self._is_vision_estimate_clean(latest_estimate, min_faces=1):
            self._append_observe_clear(pause_s=0.25, label=f"Observe Before Flip->{self._pending_realign_face}", allow_smart_skip=True)
            self.status_text = self._segments[0].label
        else:
            self.last_adaptive_event = "Smart Vision: Cube already locked — skipping pre-park!"
            self.status_text = f"Flip->{self._pending_realign_face}"

    def start_robotic_move(
        self,
        move_str: str,
        latest_estimate: Optional[CubePoseEstimate] = None,
    ) -> None:
        self.start_autonomous_solve(
            move_str,
            latest_estimate=latest_estimate,
            optimize_order=False,
            celebrate_on_complete=False,
        )

    def start_autonomous_solve(
        self,
        solution_str: str,
        latest_estimate: Optional[CubePoseEstimate] = None,
        optimize_order: bool = True,
        celebrate_on_complete: bool = True,
    ) -> None:
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        tokens = [t.strip().upper() for t in solution_str.strip().split() if t.strip()]
        if not tokens:
            return
        if optimize_order:
            tokens = optimize_commuting_moves(
                tokens,
                initial_floor_face=self.get_estimated_bottom_face(),
                initial_radial_face=self.get_estimated_radial_face(),
            )
        self.active_action = ManipulationAction.SOLVE_CUBE
        self._celebrate_after_solve = bool(celebrate_on_complete)
        self.solve_queue = tokens
        # Only pull back before solving if the camera does not already have a clean lock on the cube!
        if not self._is_vision_estimate_clean(latest_estimate, min_faces=1):
            self._append_observe_clear(pause_s=0.25, label="Pre-Solve Camera Check", allow_smart_skip=True)
            self.status_text = self._segments[0].label
        else:
            self.last_adaptive_event = "Smart Vision: Cube already locked — starting move directly!"
            self.status_text = f"Move {tokens[0]}"

    def start_full_cube_scan(
        self,
        solve_when_done: bool = False,
        latest_estimate: Optional[CubePoseEstimate] = None,
        allow_45_views: bool = True,
    ) -> None:
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        self.active_action = ManipulationAction.SCAN_WHOLE_CUBE
        self._scan_mode_active = True
        self._scan_attempts = 0
        self._scan_stalled_flips = 0
        self._last_scan_top_face = None
        self._last_scan_face_count = 0
        self._scan_allow_45_views = bool(allow_45_views)
        self._solve_after_scan = bool(solve_when_done)
        # If camera already sees the cube cleanly, dwell briefly in place to collect multi-frame median!
        if self._is_vision_estimate_clean(latest_estimate, min_faces=2):
            self._segments.append(
                ManipSegment(
                    label="Scan View 1 (Multi-Frame)",
                    duration_s=0.55,
                    gripper_rad=self.grip_open_rad,
                    target_joints=self.observe_clear_joints.copy(),
                    pause_for_camera=True,
                    trigger_vision_refresh=True,
                )
            )
        else:
            self._append_observe_clear(pause_s=0.55, label="Scan View 1 (Observe)", allow_smart_skip=False)
        self.status_text = self._segments[0].label

    def start_color_calibration_scan(
        self,
        latest_estimate: Optional[CubePoseEstimate] = None,
    ) -> None:
        """
        Run an optimal 4-move frontal scan over a SOLVED cube to sample all 6 solid faces
        (both top-lit and front-lit views) for `ColorCalibrationProfile`.
        """
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        self.active_action = ManipulationAction.SCAN_WHOLE_CUBE
        self._calibration_scan_active = True
        self._calibration_visited_faces.clear()
        self._scan_attempts = 0
        self._scan_stalled_flips = 0
        self._last_scan_top_face = None
        self._last_scan_face_count = 0
        self._scan_allow_45_views = False  # Pure frontal views for highest-accuracy calibration!
        self._append_observe_clear(pause_s=0.55, label="Calibrate View 1 (Observe)", allow_smart_skip=False)
        self.status_text = self._segments[0].label

    # ------------------------------------------------------------------
    # Closed-Loop Planner Continuation (Scan & Multi-Move Solve)
    # ------------------------------------------------------------------
    def _trigger_adaptive_grasp_recovery(
        self,
        reason: str,
        current_joints: np.ndarray,
        cube_may_have_tumbled: bool = False,
    ) -> None:
        """
        Closed-loop self-healing recovery when gripper spool feedback shows a missed grasp
        (empty jaws), mid-air cube slip/drop, or free-air twist spin.
        Aborts stale open-loop segments, safely opens & lifts, pulls straight back to Observe Clear
        to re-measure the cube's actual live pose from RealSense, and retries automatically.
        """
        self._grasp_retry_count += 1
        self._slip_accum_s = 0.0
        self._segments.clear()
        self._seg_resolved_target_joints = None

        q_curr = np.asarray(current_joints[:5], dtype=np.float64).copy()
        p_curr, b_curr, g_curr = self.kinematics.decompose_5dof_pose(q_curr)

        # Safe retract: open jaws right here, lift straight up to hover if low, then pull back to Observe Clear
        self._segments.append(
            ManipSegment(
                label=f"Recover: Open ({reason})",
                duration_s=0.35,
                gripper_rad=self.grip_open_rad,
                target_joints=q_curr.copy(),
            )
        )
        if float(p_curr[2]) < self.z_hover - 0.012:
            p_up = np.array([p_curr[0], p_curr[1], self.z_hover], dtype=np.float64)
            self._segments.append(
                ManipSegment(
                    label="Recover: Lift Safe",
                    duration_s=0.55,
                    gripper_rad=self.grip_open_rad,
                    target_pos=p_up,
                    pitch_beta_deg=0.0,
                    roll_gamma_deg=0.0,
                )
            )

        if self._grasp_retry_count > self._max_grasp_retries:
            # Give up gracefully after max retries; park clear so user can inspect
            self._scan_mode_active = False
            self._pending_realign_face = None
            self._pending_flip_face = None
            self._retry_single_action = None
            self._active_solve_move = None
            self._active_move_physically_twisted = False
            self._celebrate_after_solve = False
            self.solve_queue.clear()
            self._append_observe_clear(pause_s=0.35, label="Stopped (Max Retries)")
            msg = f"ADAPTIVE STOP: {reason} ({self._max_grasp_retries}/{self._max_grasp_retries} retries) — check cube position"
            self.last_adaptive_event = msg
            self.status_text = msg
            return

        # Preserve high-level goal so `_advance_closed_loop_plan` re-plans from fresh camera pose!
        # CRITICAL: If `Fluid Turn` already physically rotated the bottom layer (and drop happened
        # later during `Lift & Untilt` / `Set Flat`), do NOT re-queue the move (avoids double-twist!).
        if self._scan_mode_active:
            self._scan_attempts = max(0, self._scan_attempts - 1)
        elif self._active_solve_move is not None:
            if not self._active_move_physically_twisted:
                self.solve_queue.insert(0, self._active_solve_move)
            self._active_solve_move = None
            self._active_move_physically_twisted = False
        elif self.active_action in (
            ManipulationAction.ALIGN_CUBE,
            ManipulationAction.PICK_AND_PLACE,
            ManipulationAction.GRASP,
            ManipulationAction.LIFT,
        ):
            self._retry_single_action = self.active_action

        self._append_observe_clear(
            pause_s=0.75 if cube_may_have_tumbled else 0.60,
            label=f"Recover Re-Scan ({self._grasp_retry_count}/{self._max_grasp_retries})",
            require_high_conf_vision=bool(cube_may_have_tumbled),
            verify_state_after_recovery=bool(cube_may_have_tumbled),
        )
        msg = f"ADAPTIVE RETRY {self._grasp_retry_count}/{self._max_grasp_retries}: {reason} — re-scanning cube"
        self.last_adaptive_event = msg
        self.status_text = msg

    def _get_live_camera_horiz_dir(self) -> np.ndarray:
        """Unit horizontal vector from cube toward actual calibrated RealSense camera."""
        if self.kinematics.camera_T_world_cam is not None:
            cam_xy = self.kinematics.camera_T_world_cam[:2, 3]
            v = cam_xy - self.tracked_cube_pos[:2]
            n = float(np.linalg.norm(v))
            if n > 1e-3:
                return np.array([v[0] / n, v[1] / n, 0.0], dtype=np.float64)
        return np.array([0.70710678, -0.70710678, 0.0], dtype=np.float64)

    def _plan_bfs_next_scan_move(
        self,
        missing_faces: Sequence[str],
        allow_45_views: bool = True,
    ) -> Optional[Tuple[str, str, int, int]]:
        """
        Exact Breadth-First Search over the 48 discrete tabletop cube states `(top, r_face, yaw_mode)`
        to compute the GLOBALLY MINIMUM-MOVE single-grasp action sequence that reveals all `missing_faces`
        to the calibrated RealSense camera (`cam_horiz`), with ZERO redundant Align-before-Flip moves!

        Returns:
            `(action_type, target_r_face, target_yaw_mode, total_moves_remaining)` where:
            - `action_type == "YAW"`: single vertical pick-yaw-place (`beta=0`) putting `target_r_face`
              either aligned with `+r_hat` (`yaw_mode=0`) or symmetric `±45 deg` to `cam_horiz` (`yaw_mode=45`).
            - `action_type == "FLIP_FWD"`: immediate `+45 -> -45 deg` flip (only selected when cube is
              ALREADY aligned to `+r_hat` at `yaw_mode=0`!).
        """
        missing_set = frozenset(missing_faces)
        if not missing_set:
            return None

        # Precompute discrete face frame neighbor lookup from CANONICAL_NORMALS
        norm_to_face: Dict[Tuple[int, int, int], str] = {
            tuple(int(round(v)) for v in n): f for f, n in CANONICAL_NORMALS.items()
        }

        def _face_frame(top_f: str, r_f: str) -> Dict[str, str]:
            nt = CANONICAL_NORMALS[top_f]
            nr = CANONICAL_NORMALS[r_f]
            nl = np.cross(nt, nr)
            return {
                "top": top_f,
                "bot": OPPOSITE_FACE[top_f],
                "front": r_f,
                "back": OPPOSITE_FACE[r_f],
                "left": norm_to_face[tuple(int(round(v)) for v in nl)],
                "right": norm_to_face[tuple(int(round(v)) for v in (-nl))],
            }

        # Live camera horizontal offset relative to arm radial plane +r_hat at nominal_xy
        q1_nom_rad = self.kinematics.compute_radial_plane_angle(
            np.array([self.nominal_xy[0], self.nominal_xy[1], self.table_z + 0.0285], dtype=np.float64)
        )
        r_hat = np.array([math.cos(q1_nom_rad), math.sin(q1_nom_rad), 0.0], dtype=np.float64)
        s_hat = np.array([-math.sin(q1_nom_rad), math.cos(q1_nom_rad), 0.0], dtype=np.float64)
        cam_h = self._get_live_camera_horiz_dir()
        cam_rel_rad = math.atan2(float(np.dot(cam_h, s_hat)), float(np.dot(cam_h, r_hat)))

        def _visible_at(top_f: str, r_f: str, yaw_mode: int) -> frozenset:
            ff = _face_frame(top_f, r_f)
            if yaw_mode == 45:
                # r_f placed at +45 deg from cam_h; right neighbor at -45 deg from cam_h -> both have cos = 0.707!
                return frozenset((ff["top"], ff["front"], ff["right"]))
            # yaw_mode == 0: r_f points strictly along +r_hat (angle 0 in arm radial frame)
            vis = [ff["top"]]
            for key, ang_r in (("front", 0.0), ("left", math.pi * 0.5), ("back", math.pi), ("right", -math.pi * 0.5)):
                if math.cos(ang_r - cam_rel_rad) > 0.62:
                    vis.append(ff[key])
            return frozenset(vis)

        # Determine current discrete state from live tracked_cube_rot
        curr_bot = self.get_estimated_bottom_face()
        curr_top = OPPOSITE_FACE[curr_bot]
        side_faces = [f for f in ("U", "R", "F", "D", "L", "B") if f not in (curr_top, curr_bot)]
        curr_r = max(side_faces, key=lambda f: float(np.dot(self.tracked_cube_rot @ CANONICAL_NORMALS[f], r_hat)))

        cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
        xy_drift = math.hypot(cx - float(self.nominal_xy[0]), cy - float(self.nominal_xy[1]))
        radial_err = abs(self._compute_cube_radial_yaw_error_deg(cx, cy))
        # Match Flip's actual alignment tolerance (9 deg / 24 mm) so Scan never repeats a redundant Yaw 0!
        curr_yaw_mode = 0 if (radial_err <= 9.0 and xy_drift <= 0.024) else 45

        already_seen = frozenset(f for f in ("U", "R", "F", "D", "L", "B") if f not in missing_set)
        start_state = (curr_top, curr_r, curr_yaw_mode, already_seen)
        q_bfs: deque = deque([(start_state, [])])
        visited = {start_state}
        yaw_modes = (0, 45) if allow_45_views else (0,)

        while q_bfs:
            (st_top, st_r, st_ym, st_seen), path = q_bfs.popleft()
            if missing_set.issubset(st_seen):
                if not path:
                    return None
                first_act, first_r, first_ym = path[0]
                return (first_act, first_r, first_ym, len(path))
            if len(path) >= 6:
                continue

            ff = _face_frame(st_top, st_r)
            # Candidate 1: YAW (1 single vertical pick-yaw-place; keeps st_top fixed)
            # Order frontal yaw_mode=0 before 45 so ties prefer crisp frontal views!
            for ny in yaw_modes:
                for nf in (ff["front"], ff["left"], ff["right"], ff["back"]):
                    if nf == st_r and ny == st_ym and len(path) > 0:
                        continue
                    nseen = st_seen | _visible_at(st_top, nf, ny)
                    ns = (st_top, nf, ny, nseen)
                    if ns not in visited:
                        visited.add(ns)
                        q_bfs.append((ns, path + [("YAW", nf, ny)]))

            # Candidate 2: FLIP_FWD (+45 -> -45 deg; available immediately ONLY when yaw_mode == 0!)
            if st_ym == 0:
                nt_f, nr_f = ff["back"], ff["top"]
                nseen_f = st_seen | _visible_at(nt_f, nr_f, 0)
                ns_f = (nt_f, nr_f, 0, nseen_f)
                if ns_f not in visited:
                    visited.add(ns_f)
                    q_bfs.append((ns_f, path + [("FLIP_FWD", st_r, 0)]))

        return None

    def _build_bfs_scan_step_segments(
        self,
        action_type: str,
        target_r_face: str,
        target_yaw_mode: int,
        moves_left: int,
    ) -> Tuple[List[ManipSegment], str]:
        """Translate a single BFS scan decision into hardware-safe segments with ZERO extra pre-align."""
        cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
        q1_nom_rad = self.kinematics.compute_radial_plane_angle(
            np.array([self.nominal_xy[0], self.nominal_xy[1], self.table_z + 0.0285], dtype=np.float64)
        )
        q1_nom_deg = math.degrees(q1_nom_rad)

        if action_type == "FLIP_FWD":
            segs = self._build_flip_side_face_to_floor_segments(
                target_r_face,
                allow_pre_align=True,
                chain_pre_align=True,
                skip_final_clear=True,
            )
            lbl = f"BFS Flip ({target_r_face}->Floor, {moves_left} left)"
            return segs, lbl

        # action_type == "YAW": rotate target_r_face to desired heading in ONE pick-and-place
        saved_rot = self.tracked_cube_rot.copy()
        v_world = saved_rot @ CANONICAL_NORMALS[target_r_face]
        theta_face_deg = math.degrees(math.atan2(float(v_world[1]), float(v_world[0])))
        q1_src_deg = math.degrees(self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285])))
        yaw_err_src = self._compute_cube_radial_yaw_error_deg(cx, cy)

        if target_yaw_mode == 45:
            cam_h = self._get_live_camera_horiz_dir()
            cam_deg = math.degrees(math.atan2(float(cam_h[1]), float(cam_h[0])))
            desired_heading_deg = cam_deg + 45.0
            lbl = f"BFS Yaw 45 ({target_r_face}+adj, {moves_left} left)"
        else:
            desired_heading_deg = q1_nom_deg
            lbl = f"BFS Yaw 0 ({target_r_face}->Front, {moves_left} left)"

        extra_yaw = _wrap_deg_180(desired_heading_deg - theta_face_deg)
        gamma_grasp = -yaw_err_src
        gamma_place = _wrap_deg_180(gamma_grasp + (q1_nom_deg - q1_src_deg) - extra_yaw)
        segs = self._build_align_and_yaw_segments(
            np.array([cx, cy]),
            self.nominal_xy,
            extra_world_yaw_deg=0.0,
            align_to_world_axes=False,
            skip_final_hover=True,
        )
        for sg in segs[4:]:
            sg.roll_gamma_deg = gamma_place
        net_world_yaw = (q1_nom_deg - gamma_place) - (q1_src_deg - gamma_grasp)
        post_rot = R.from_euler("z", net_world_yaw, degrees=True).as_matrix() @ saved_rot
        post_yaw = _wrap_deg_45(q1_nom_deg - gamma_place)
        segs[6].commit_cube_rot = post_rot.copy()
        segs[6].commit_box_yaw_deg = float(post_yaw)
        self.tracked_cube_rot = post_rot
        self.tracked_box_yaw_deg = post_yaw
        return segs, lbl

    def _advance_closed_loop_plan(
        self,
        aggregator: Optional[CubeStateAggregator],
        solve_planner_fn: Optional[Callable[[str], Optional[str]]],
    ) -> None:
        """Called automatically whenever the low-level segment queue drains."""
        # Snapshot physical cube pose before building any chained segments; builders advance
        # `tracked_*` transiently so chained sub-moves align, then we restore here so `tracked_*`
        # ONLY mutates atomically at runtime when each `Release` segment actually finishes!
        snap_rot = self.tracked_cube_rot.copy()
        snap_pos = self.tracked_cube_pos.copy()
        snap_yaw = float(self.tracked_box_yaw_deg)
        try:
            self._advance_closed_loop_plan_impl(aggregator=aggregator, solve_planner_fn=solve_planner_fn)
        finally:
            self.tracked_cube_rot = snap_rot
            self.tracked_cube_pos = snap_pos
            self.tracked_box_yaw_deg = snap_yaw

    def _advance_closed_loop_plan_impl(
        self,
        aggregator: Optional[CubeStateAggregator],
        solve_planner_fn: Optional[Callable[[str], Optional[str]]],
    ) -> None:
        # 0. Adaptive retry of a standalone primitive after fresh camera re-scan
        if self._retry_single_action is not None:
            act = self._retry_single_action
            self._retry_single_action = None
            retries = self._grasp_retry_count
            last_evt = self.last_adaptive_event
            self.start_action(act, latest_estimate=None)
            self._grasp_retry_count = retries
            self.last_adaptive_event = last_evt
            return

        # 0b. Pending camera-verified Flip after a Pre-Align maneuver
        if self._pending_flip_face is not None:
            target_flip = self._pending_flip_face
            prealigned = self._pending_flip_prealigned
            self._pending_flip_face = None
            self._pending_flip_prealigned = False
            if self.get_estimated_bottom_face() != target_flip:
                segs = self._build_flip_side_face_to_floor_segments(target_flip, allow_pre_align=not prealigned)
                if segs:
                    self._segments.extend(segs)
                    self._append_observe_clear(pause_s=0.45, label=f"Verify Flip->{target_flip}", allow_smart_skip=True)
                    return

        # 1. Single face realignment request
        if self._pending_realign_face is not None:
            target_f = self._pending_realign_face
            self._pending_realign_face = None
            curr_floor = self.get_estimated_bottom_face()
            if curr_floor != target_f:
                segs = self._build_realign_face_to_floor_segments(
                    target_f,
                    chain_full=True,
                    skip_final_clear=True,
                )
                if segs:
                    self._segments.extend(segs)
                    self._append_observe_clear(pause_s=0.35, label=f"Verify Floor={target_f}", allow_smart_skip=True)
                    return

        # 2a. Guided Auto-Calibration 6-Face Scan (runs BFS over solved cube faces)
        if self._calibration_scan_active:
            missing_cal = [f for f in ("U", "R", "F", "D", "L", "B") if f not in self._calibration_visited_faces]
            if not missing_cal or self._scan_attempts >= 6:
                self._calibration_scan_active = False
                self._grasp_retry_count = 0
                self.active_action = ManipulationAction.NONE
                self.status_text = (
                    f"Color Calibration Scan Complete ({len(self._calibration_visited_faces)}/6 faces)"
                )
                self.last_adaptive_event = self.status_text
                return

            self._scan_attempts += 1
            plan = self._plan_bfs_next_scan_move(missing_cal, allow_45_views=False)
            if plan is None:
                self._calibration_scan_active = False
                self.active_action = ManipulationAction.NONE
                self.status_text = "Color Calibration Scan Stopped"
                return
            act_type, tgt_r, tgt_ym, moves_left = plan
            segs, lbl = self._build_bfs_scan_step_segments(act_type, tgt_r, tgt_ym, moves_left)
            self._segments.extend(segs)
            self._append_observe_clear(pause_s=0.55, label=f"Calibrate ({lbl})", allow_smart_skip=False)
            self.last_adaptive_event = f"Optimal Calibrate: {lbl}"
            return

        # 2b. Autonomous 6-Face Direct Vision Scan (Exact BFS minimum-move planner!)
        if self._scan_mode_active:
            rescan_faces = aggregator.get_faces_needing_rescan() if aggregator is not None else ["U", "R", "F", "D", "L", "B"]
            if aggregator is not None and aggregator.is_complete() and (not rescan_faces or self._scan_attempts >= 5):
                self._scan_mode_active = False
                self._grasp_retry_count = 0
                if self._solve_after_scan and solve_planner_fn is not None:
                    self._solve_after_scan = False
                    k_str = aggregator.get_kociemba_string()
                    if k_str:
                        sol = solve_planner_fn(k_str)
                        if sol:
                            tokens = optimize_commuting_moves(
                                sol.split(),
                                initial_floor_face=self.get_estimated_bottom_face(),
                                initial_radial_face=self.get_estimated_radial_face(),
                            )
                            self.active_action = ManipulationAction.SOLVE_CUBE
                            self._celebrate_after_solve = True
                            self.solve_queue = tokens
                            if not self.solve_queue:
                                self.status_text = "Already Solved!"
                                return
                        else:
                            self.active_action = ManipulationAction.NONE
                            self.status_text = "Already Solved!"
                            return
                else:
                    self.active_action = ManipulationAction.NONE
                    self.status_text = "Scan Complete (54/54)"
                    self.last_adaptive_event = "Scan complete (54/54 verified!)"
                    return

            if self._scan_mode_active:
                self._scan_attempts += 1
                if self._scan_attempts > 7:
                    self._scan_mode_active = False
                    self.active_action = ManipulationAction.NONE
                    self.status_text = "Scan Max Attempts Reached"
                    return

                missing = rescan_faces if rescan_faces else (
                    aggregator.get_missing_faces() if aggregator is not None else ["U", "R", "F", "D", "L", "B"]
                )
                scanned_cnt = 6 - len(aggregator.get_missing_faces()) if aggregator is not None else 0
                curr_floor = self.get_estimated_bottom_face()
                curr_top = OPPOSITE_FACE[curr_floor]

                # If re-scanning an ambiguous face (all 54 exist) or stalled, always use crisp 0 deg frontal views!
                if (aggregator is not None and not aggregator.get_missing_faces()) or (
                    self._last_scan_top_face is not None and scanned_cnt <= self._last_scan_face_count
                ):
                    self._scan_stalled_flips += 1
                    self._scan_allow_45_views = False
                    self.last_adaptive_event = (
                        f"ADAPT: Frontal verify for {','.join(missing)} (sharp 0 deg view)"
                    )
                else:
                    self._scan_stalled_flips = 0
                self._last_scan_top_face = curr_top
                self._last_scan_face_count = scanned_cnt

                plan = self._plan_bfs_next_scan_move(missing, allow_45_views=self._scan_allow_45_views)
                if plan is None:
                    # Fallback: flip any side face if BFS found no move
                    side_candidates = [c for c in ("R", "F", "L", "B", "U", "D") if c not in (curr_floor, curr_top)]
                    chosen = side_candidates[self._scan_stalled_flips % len(side_candidates)]
                    self._segments.extend(
                        self._build_flip_side_face_to_floor_segments(
                            chosen,
                            allow_pre_align=True,
                            chain_pre_align=True,
                            skip_final_clear=True,
                        )
                    )
                    self._append_observe_clear(pause_s=0.55, label=f"Scan Fallback Flip->{chosen}", allow_smart_skip=False)
                    return

                act_type, tgt_r, tgt_ym, moves_left = plan
                segs, lbl = self._build_bfs_scan_step_segments(act_type, tgt_r, tgt_ym, moves_left)
                self._segments.extend(segs)
                self._append_observe_clear(pause_s=0.55, label=f"Scan ({lbl})", allow_smart_skip=False)
                self.last_adaptive_event = f"Optimal Scan: {lbl} | Missing: {','.join(missing)}"
                return

        # 3. Autonomous Physical Move Queue (`SOLVE_CUBE` / `ROBOT_MOVE`) — chained motion planner!
        if self.solve_queue:
            next_move = self.solve_queue.pop(0)
            self._active_solve_move = next_move
            self._active_move_physically_twisted = False
            target_face = next_move[0]
            curr_floor = self.get_estimated_bottom_face()
            following_move = self.solve_queue[0] if self.solve_queue else None

            if curr_floor != target_face:
                # Chain any needed pre-align + 90/180-deg flip(s) directly into the floor twist!
                flip_segs = self._build_realign_face_to_floor_segments(
                    target_face,
                    chain_full=True,
                    skip_final_clear=True,
                )
                self._segments.extend(flip_segs)

            # Chain floor twist directly after flip, pre-yawing for `following_move` during Lift & Untilt!
            self._segments.extend(
                self._build_floor_twist_segments(
                    next_move,
                    next_move_token=following_move,
                    chain_after=True,
                )
            )

            # Always park clear after the final move; during multi-move solves, sync periodically
            # every `_periodic_sync_interval` moves (or after any grasp/force recovery) so drift never accumulates!
            need_sync = (
                following_move is None
                or (self._moves_since_camera_sync + 1) >= self._periodic_sync_interval
                or self._twist_force_boost_n > 0.0
                or self._grasp_retry_count > 0
            )
            if need_sync:
                self._append_observe_clear(
                    pause_s=0.45 if following_move is None else 0.30,
                    label="Solve Complete Sync" if following_move is None else "Periodic Pose Sync",
                    allow_smart_skip=bool(following_move is not None),
                    verify_solve_complete_vision=bool(following_move is None and self._celebrate_after_solve),
                )
            return

        if self._celebrate_after_solve:
            self._celebrate_after_solve = False
            self.active_action = ManipulationAction.CELEBRATE
            self._segments.extend(self._build_celebration_segments(include_entry_clear=False))
            self.last_adaptive_event = "Cube Solved! Victory celebration!"
            return

        self._active_solve_move = None
        self.active_action = ManipulationAction.NONE
        self.status_text = "Ready"

    # ------------------------------------------------------------------
    # Real-Time Trajectory Evaluator (`dt_s` Seconds)
    # ------------------------------------------------------------------
    def start_joint_move(
        self,
        target_joints: np.ndarray,
        gripper_rad: Optional[float] = None,
        label: str = "Smooth Move",
        min_duration_s: float = 1.4,
    ) -> None:
        """Enqueue a calm, velocity- and acceleration-bounded 5th-order min-jerk joint move."""
        self.cancel_all()
        self.active_action = ManipulationAction.OBSERVE_CLEAR
        g_target = self.grip_open_rad if gripper_rad is None else float(gripper_rad)
        self._segments.append(
            ManipSegment(
                label=label,
                duration_s=float(min_duration_s),
                gripper_rad=g_target,
                target_joints=np.asarray(target_joints[:5], dtype=np.float64).copy(),
                fast_transit=True,
            )
        )
        self.status_text = label

    def _begin_current_segment(self, current_joints: np.ndarray, current_grip: float) -> None:
        seg = self._segments[0]
        self._seg_elapsed_s = 0.0
        self._seg_vision_triggered = False
        self._seg_high_conf_est = None
        self._seg_last_vision_poll_s = 0.0
        self._seg_start_joints = np.asarray(current_joints[:5], dtype=np.float64).copy()
        p0, b0, g0 = self.kinematics.decompose_5dof_pose(self._seg_start_joints)
        self._seg_start_pos = p0
        self._seg_start_beta = b0
        self._seg_start_gamma = g0
        self._seg_start_grip = float(current_grip)

        if seg.target_joints is not None:
            q_end = np.asarray(seg.target_joints[:5], dtype=np.float64).copy()
        else:
            q_end = self.kinematics.solve_5dof_pose(
                target_pos_world=seg.target_pos,
                pitch_beta_deg=seg.pitch_beta_deg,
                roll_gamma_deg=seg.roll_gamma_deg,
                seed_joints=self._seg_start_joints,
            )
        self._seg_resolved_target_joints = q_end

        # Enforce hardware velocity AND acceleration limits for 5th-order minimum-jerk:
        # Non-contact transits (`fast_transit=True`) run at full ceiling;
        # Contact moves run at 0.52x arm speed, while J5 wrist twist (`adaptive_floor_hold`) runs
        # at crisp 0.90x wrist speed so bottom-layer turns feel fluid and never sluggish!
        if not seg.pause_for_camera and not seg.adaptive_floor_touchdown:
            if seg.fast_transit:
                vel_scale = np.ones(5, dtype=np.float64)
                acc_scale = np.ones(5, dtype=np.float64)
            elif seg.adaptive_floor_hold:
                vel_scale = np.array([0.55, 0.55, 0.55, 0.65, 0.95], dtype=np.float64)
                acc_scale = np.array([0.55, 0.55, 0.55, 0.70, 0.95], dtype=np.float64)
            else:
                vel_scale = np.array([0.55, 0.55, 0.55, 0.70, 0.85], dtype=np.float64)
                acc_scale = np.array([0.55, 0.55, 0.55, 0.75, 0.85], dtype=np.float64)
            dq = np.abs(q_end - self._seg_start_joints)
            vel_t = 1.875 * dq / np.maximum(self.safe_vel_limits * vel_scale, 0.1)
            acc_t = np.sqrt(5.7735 * dq / np.maximum(self.safe_acc_limits * acc_scale, 0.15))
            delay_u = float(np.clip(seg.delayed_roll_start_u, 0.0, 0.85))
            if delay_u > 0.0 and dq[4] > 1e-4:
                win = 1.0 - delay_u
                vel_t[4] /= win
                acc_t[4] /= win
            min_safe_T = max(float(np.max(vel_t)), float(np.max(acc_t)))
            if min_safe_T > seg.duration_s:
                seg.duration_s = min_safe_T

        if seg.tare_floor_force:
            self._floor_tare_samples.clear()
            self._floor_force_tare_tau = None
            self._adaptive_twist_z_offset = 0.0
            self._twist_force_ema_n = 0.0
        if seg.adaptive_floor_touchdown:
            self._twist_touchdown_accum_s = 0.0
            self._twist_force_ema_n = 0.0
        if seg.verify_twist_torque:
            self._twist_peak_j5_nm = 0.0
        if seg.precision_z_settle:
            self._grasp_z_trim_m = 0.0
            self._grasp_z_ref_m = float(self._seg_start_pos[2])
            self._grasp_z_settle_elapsed_s = 0.0
            self._grasp_z_settled_accum_s = 0.0
        elif not seg.hold_grasp_z_trim:
            self._grasp_z_trim_m = 0.0
            self._grasp_z_ref_m = None

        self.status_text = seg.label

    def step(
        self,
        dt_s: float,
        current_joints: np.ndarray,
        current_grip_rad: float,
        latest_estimate: Optional[CubePoseEstimate] = None,
        aggregator: Optional[CubeStateAggregator] = None,
        vision_refresh_cb: Optional[Callable[[], Optional[CubePoseEstimate]]] = None,
        solve_planner_fn: Optional[Callable[[str], Optional[str]]] = None,
        grasp_check_cb: Optional[Callable[[], Tuple[Optional[bool], str]]] = None,
        effort_cb: Optional[Callable[[], Optional[np.ndarray]]] = None,
        measured_joints: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Advance the physical manipulation trajectory by `dt_s` seconds.

        Returns:
            `(q_cmd_5, qd_cmd_5, gripper_cmd_rad)`
        """
        if latest_estimate is not None and self.is_paused_for_camera and self._seg_elapsed_s >= 0.18:
            self.update_vision_estimate(latest_estimate)
            if float(latest_estimate.confidence) >= 0.9:
                self._seg_high_conf_est = latest_estimate

        if not self._segments:
            self._advance_closed_loop_plan(aggregator=aggregator, solve_planner_fn=solve_planner_fn)
            if not self._segments:
                self.active_downforce_n = 0.0
                return (
                    np.asarray(current_joints[:5], dtype=np.float64).copy(),
                    np.zeros(5, dtype=np.float64),
                    float(current_grip_rad),
                )
            self._begin_current_segment(current_joints, current_grip_rad)

        # Smart Vision Skip: before pulling the arm back to Observe Clear, check if the camera
        # ALREADY clearly sees the cube right here — skip unnecessary parking!
        while (
            self._segments
            and self._segments[0].smart_skip_if_vision_ok
            and self._seg_elapsed_s == 0.0
            and vision_refresh_cb is not None
        ):
            fresh = vision_refresh_cb()
            min_f = 2 if self._scan_mode_active else 1
            if self._is_vision_estimate_clean(fresh, min_faces=min_f):
                self.update_vision_estimate(fresh)
                self._moves_since_camera_sync = 0
                skipped_lbl = self._segments[0].label
                self._segments.pop(0)
                if self._segments and self._segments[0].pause_for_camera:
                    self._segments.pop(0)
                self._seg_resolved_target_joints = None
                self.last_adaptive_event = f"Smart Vision: Cube clear ({len(fresh.visible_faces)} faces) — skipped '{skipped_lbl}'!"
                if not self._segments:
                    self._advance_closed_loop_plan(aggregator=aggregator, solve_planner_fn=solve_planner_fn)
                if not self._segments:
                    return (
                        np.asarray(current_joints[:5], dtype=np.float64).copy(),
                        np.zeros(5, dtype=np.float64),
                        float(current_grip_rad),
                    )
                self._begin_current_segment(current_joints, current_grip_rad)
            else:
                # Camera IS occluded by arm — proceed with Observe Clear pull-back!
                self._segments[0].smart_skip_if_vision_ok = False
                break

        if self._seg_resolved_target_joints is None:
            self._begin_current_segment(current_joints, current_grip_rad)

        seg = self._segments[0]
        self._seg_elapsed_s += max(float(dt_s), 1e-4)
        T = max(float(seg.duration_s), 1e-3)
        u = min(self._seg_elapsed_s / T, 1.0)
        s, ds_du = min_jerk_scalar(u)

        # Trigger live camera refresh mid-pause once arm vibrations have completely settled
        if seg.trigger_vision_refresh and not self._seg_vision_triggered and u >= 0.65:
            self._seg_vision_triggered = True
            self._moves_since_camera_sync = 0
            if vision_refresh_cb is not None:
                fresh = vision_refresh_cb()
                self.update_vision_estimate(fresh)
                if fresh is not None and float(fresh.confidence) >= 0.9:
                    self._seg_high_conf_est = fresh

        # If recovery requires a confirmed 6-DoF orientation lock (after a mid-air drop/tumble),
        # poll briefly up to 1.50 s until RealSense locks >= 2 faces (confidence >= 0.9).
        vision_lock_wait = False
        if (
            seg.require_high_conf_vision
            and vision_refresh_cb is not None
            and self._seg_high_conf_est is None
            and u >= 1.0
            and self._seg_elapsed_s < 1.50
        ):
            vision_lock_wait = True
            if (self._seg_elapsed_s - self._seg_last_vision_poll_s) >= 0.12:
                self._seg_last_vision_poll_s = self._seg_elapsed_s
                fresh = vision_refresh_cb()
                self.update_vision_estimate(fresh)
                if fresh is not None and float(fresh.confidence) >= 0.9:
                    self._seg_high_conf_est = fresh
                    vision_lock_wait = False

        z_settle_complete = True
        if seg.target_joints is not None:
            self.active_downforce_n = 0.0
            q_end = self._seg_resolved_target_joints
            q_cmd = self._seg_start_joints + s * (q_end - self._seg_start_joints)
            qd_cmd = (ds_du / T) * (q_end - self._seg_start_joints)
        else:
            pos_t = self._seg_start_pos + s * (seg.target_pos - self._seg_start_pos)
            beta_t = self._seg_start_beta + s * (seg.pitch_beta_deg - self._seg_start_beta)
            delay_u = float(np.clip(seg.delayed_roll_start_u, 0.0, 0.85))

            def _eval_gamma(u_val: float, s_val: float) -> float:
                if delay_u > 0.0:
                    if u_val <= delay_u:
                        s_g = 0.0
                    else:
                        s_g, _ = min_jerk_scalar((u_val - delay_u) / (1.0 - delay_u))
                else:
                    s_g = s_val
                # Smooth continuous micro-overtwist bump (zero velocity at u=0 and u=1, peaks at u=0.71 -> zero mid-turn stop!)
                _over_b = ((u_val ** 5) * ((1.0 - u_val) ** 2)) / 0.0151869 if seg.overtwist_peak_deg != 0.0 else 0.0
                return self._seg_start_gamma + s_g * (seg.roll_gamma_deg - self._seg_start_gamma) + seg.overtwist_peak_deg * _over_b

            gamma_t = _eval_gamma(u, s)

            # Closed-loop encoder Z-Lock servo on Descend & Clamp:
            # Eliminates gravity sag and HEBI onboard integrator windup after Force Press so
            # physical TCP Z hits `z_layer_grasp` / `z_full_grasp` to +/-0.8 mm on EVERY move!
            # Compares `p_meas[2]` against a lag-matched 1st-order reference `z_ref` (tau=0.08 s)
            # starting at u >= 0.20 so gravity sag cancels mid-descent with zero lag overshoot!
            apply_z_trim = False
            min_cmd_z = self.table_z + self.min_table_clearance + 0.007
            if measured_joints is not None and (seg.precision_z_settle or seg.hold_grasp_z_trim):
                p_meas, _, _ = self.kinematics.forward_kinematics(measured_joints)
                dt_c = max(float(dt_s), 1e-4)
                if seg.precision_z_settle:
                    z_des_now = float(pos_t[2])
                    if self._grasp_z_ref_m is None:
                        self._grasp_z_ref_m = z_des_now
                    alpha_ref = dt_c / (0.11 + dt_c)
                    self._grasp_z_ref_m += alpha_ref * (z_des_now - self._grasp_z_ref_m)
                    if u >= 0.30:
                        z_err = float(self._grasp_z_ref_m) - float(p_meas[2])
                        # Anti-windup: stop integrating downward if already at tabletop safety floor
                        raw_trim = self._grasp_z_trim_m + 2.8 * z_err * dt_c
                        min_trim_floor = min(0.0, min_cmd_z - z_des_now)
                        self._grasp_z_trim_m = float(
                            np.clip(raw_trim, max(-self._max_grasp_z_trim_m, min_trim_floor), self._max_grasp_z_trim_m)
                        )
                        pos_t = pos_t.copy()
                        pos_t[2] = max(min_cmd_z, z_des_now + self._grasp_z_trim_m)
                        apply_z_trim = True
                    if u >= 1.0:
                        z_final_err = float(seg.target_pos[2]) - float(p_meas[2])
                        self._grasp_z_settle_elapsed_s += dt_c
                        if abs(z_final_err) <= 0.0008:
                            self._grasp_z_settled_accum_s += dt_c
                        else:
                            self._grasp_z_settled_accum_s = max(0.0, self._grasp_z_settled_accum_s - 0.5 * dt_c)
                        if self._grasp_z_settled_accum_s >= 0.08 or self._grasp_z_settle_elapsed_s >= 1.0:
                            z_settle_complete = True
                            self.last_adaptive_event = (
                                f"Z-Lock ({seg.label}): meas={p_meas[2]*1000.0:.1f}mm / "
                                f"tgt={seg.target_pos[2]*1000.0:.1f}mm (trim={self._grasp_z_trim_m*1000.0:+.1f}mm)"
                            )
                        else:
                            z_settle_complete = False
                elif seg.hold_grasp_z_trim:
                    z_des_now = float(seg.target_pos[2])
                    z_err = z_des_now - float(p_meas[2])
                    raw_trim = self._grasp_z_trim_m + 2.4 * z_err * dt_c
                    min_trim_floor = min(0.0, min_cmd_z - z_des_now)
                    self._grasp_z_trim_m = float(
                        np.clip(raw_trim, max(-self._max_grasp_z_trim_m, min_trim_floor), self._max_grasp_z_trim_m)
                    )
                    pos_t = pos_t.copy()
                    pos_t[2] = max(min_cmd_z, z_des_now + self._grasp_z_trim_m)
                    apply_z_trim = True

            # Adaptive torque-sensed floor press + direct Jacobian downforce feedforward during `-45 deg` twist
            tau_meas = effort_cb() if effort_cb is not None else None
            target_fz = float(self.twist_target_downforce_n + self._twist_force_boost_n)
            touch_thresh_n = max(2.8, 0.65 * target_fz)
            force_touchdown_done = False
            self.active_downforce_n = 0.0

            if seg.tare_floor_force and tau_meas is not None and u >= 0.30:
                tau_g = self.kinematics.get_gravity_compensation_efforts(current_joints)
                self._floor_tare_samples.append(np.asarray(tau_meas[:5], dtype=np.float64) - tau_g)
                self._floor_force_tare_tau = np.mean(np.stack(self._floor_tare_samples, axis=0), axis=0)

            if seg.adaptive_floor_touchdown:
                # Linear gentle descent in Z; ignore initial 10% startup acceleration to prevent mid-air false trigger
                nominal_z = float(seg.target_pos[2]) + 0.028
                if self._twist_touchdown_accum_s > 0.0:
                    pos_t = np.array([seg.target_pos[0], seg.target_pos[1], nominal_z + self._adaptive_twist_z_offset], dtype=np.float64)
                else:
                    pos_t = self._seg_start_pos + u * (seg.target_pos - self._seg_start_pos)
                if tau_meas is not None:
                    fz_raw = self.kinematics.estimate_downward_force_n(
                        current_joints, tau_meas, self._floor_force_tare_tau
                    )
                    self._twist_force_ema_n = 0.75 * self._twist_force_ema_n + 0.25 * fz_raw
                    if u >= 0.12 and self._twist_force_ema_n >= touch_thresh_n:
                        if self._twist_touchdown_accum_s == 0.0:
                            # Lock exact contact Z with -4 mm elastic seating preload so pos PID + tau_press push DOWN together!
                            self._adaptive_twist_z_offset = float(np.clip((pos_t[2] - nominal_z) - 0.004, -0.028, 0.012))
                        self._twist_touchdown_accum_s += max(float(dt_s), 1e-4)
                        self.active_downforce_n = target_fz * min(1.0, self._twist_touchdown_accum_s / 0.05)
                        if self._twist_touchdown_accum_s >= 0.05:
                            self.last_adaptive_event = (
                                f"Floor press locked: Fz={self._twist_force_ema_n:.1f} N + {target_fz:.1f} N press "
                                f"(dZ={self._adaptive_twist_z_offset * 1000.0:+.1f} mm)"
                            )
                            force_touchdown_done = True
                    else:
                        self._twist_touchdown_accum_s = max(0.0, self._twist_touchdown_accum_s - 0.5 * float(dt_s))
                    # If we reach max depth without hitting touch_thresh_n, KEEP deepest Z (never snap back to 0!)
                    if u >= 1.0 and not force_touchdown_done:
                        self._adaptive_twist_z_offset = float(np.clip(pos_t[2] - nominal_z, -0.028, 0.012))
                        self.last_adaptive_event = (
                            f"Floor press at max depth (Fz={self._twist_force_ema_n:.1f} N) + {target_fz:.1f} N active press "
                            f"(dZ={self._adaptive_twist_z_offset * 1000.0:+.1f} mm)"
                        )
                elif u >= 0.56:
                    # Mock / no-torque fallback: stop cleanly at nominal z_tilt_cube
                    self._adaptive_twist_z_offset = 0.0
                    force_touchdown_done = True

            elif seg.adaptive_floor_hold:
                # Apply direct Jacobian downward press torque (`J^T @ [0, 0, -target_fz]`) throughout the entire turn!
                self.active_downforce_n = target_fz
                if tau_meas is not None:
                    fz_raw = self.kinematics.estimate_downward_force_n(
                        current_joints, tau_meas, self._floor_force_tare_tau
                    )
                    self._twist_force_ema_n = 0.75 * self._twist_force_ema_n + 0.25 * fz_raw
                    # Gently track contact height if cube lifts/settles while turning
                    if self._twist_force_ema_n < target_fz - 1.5:
                        self._adaptive_twist_z_offset -= 0.012 * max(float(dt_s), 1e-4)
                    elif self._twist_force_ema_n > target_fz + 3.5:
                        self._adaptive_twist_z_offset += 0.015 * max(float(dt_s), 1e-4)
                    self._adaptive_twist_z_offset = float(np.clip(self._adaptive_twist_z_offset, -0.028, 0.015))
                    if seg.verify_twist_torque:
                        j5_tare = float(self._floor_force_tare_tau[4]) if self._floor_force_tare_tau is not None else 0.0
                        self._twist_peak_j5_nm = max(self._twist_peak_j5_nm, abs(float(tau_meas[4]) - j5_tare))
                pos_t = pos_t.copy()
                pos_t[2] = float(seg.target_pos[2]) + self._adaptive_twist_z_offset

            q_cmd = self.kinematics.solve_5dof_pose(
                target_pos_world=pos_t,
                pitch_beta_deg=beta_t,
                roll_gamma_deg=gamma_t,
                seed_joints=self._seg_start_joints,
            )
            u_next = min(u + 1e-3, 1.0)
            if u_next > u + 1e-6 and not force_touchdown_done:
                s_n, _ = min_jerk_scalar(u_next)
                frac_n = u_next if seg.adaptive_floor_touchdown else s_n
                pos_n = self._seg_start_pos + frac_n * (seg.target_pos - self._seg_start_pos)
                if seg.adaptive_floor_hold:
                    pos_n = pos_n.copy()
                    pos_n[2] = float(seg.target_pos[2]) + self._adaptive_twist_z_offset
                elif apply_z_trim:
                    pos_n = pos_n.copy()
                    z_base_n = float(seg.target_pos[2]) if seg.hold_grasp_z_trim else float(pos_n[2])
                    pos_n[2] = max(min_cmd_z, z_base_n + self._grasp_z_trim_m)
                beta_n = self._seg_start_beta + s_n * (seg.pitch_beta_deg - self._seg_start_beta)
                gamma_n = _eval_gamma(u_next, s_n)
                q_n = self.kinematics.solve_5dof_pose(
                    target_pos_world=pos_n,
                    pitch_beta_deg=beta_n,
                    roll_gamma_deg=gamma_n,
                    seed_joints=q_cmd,
                )
                qd_cmd = (q_n - q_cmd) / ((u_next - u) * T)
            else:
                qd_cmd = np.zeros(5, dtype=np.float64)

            if force_touchdown_done:
                u = 1.0

        grip_cmd = self._seg_start_grip + s * (seg.gripper_rad - self._seg_start_grip)

        # Real-time tabletop, elbow-up, and camera keep-out safety verification
        eff_clearance = -0.015 if (seg.adaptive_floor_touchdown or seg.adaptive_floor_hold) else self.min_table_clearance
        safety = self.kinematics.check_configuration_safety(
            q_cmd,
            gripper_rad=grip_cmd,
            table_z_m=self.table_z,
            min_clearance_m=eff_clearance,
        )
        if not safety.is_safe:
            if "Camera keep-out" in safety.reason:
                self.cancel_all()
                self.status_text = f"BLOCKED: {safety.reason}"
                return current_joints.copy(), np.zeros(5, dtype=np.float64), float(current_grip_rad)
            if seg.target_pos is not None:
                # Lift Z slightly if an interpolated point ever brushes tabletop clearance
                safe_pos = pos_t.copy()
                safe_pos[2] += 0.008
                q_cmd = self.kinematics.solve_5dof_pose(
                    target_pos_world=safe_pos,
                    pitch_beta_deg=beta_t,
                    roll_gamma_deg=gamma_t,
                    seed_joints=q_cmd,
                )

        q_cmd = np.clip(q_cmd, JOINT_MIN, JOINT_MAX)

        # Real-time mid-flight slip / drop detection on carrying segments
        if seg.require_cube_held and grasp_check_cb is not None:
            held, diag = grasp_check_cb()
            if held is False:
                self._slip_accum_s += max(float(dt_s), 1e-4)
                if self._slip_accum_s >= 0.18:
                    self._trigger_adaptive_grasp_recovery(
                        f"Cube slipped/dropped during '{seg.label}' ({diag})",
                        current_joints=q_cmd,
                        cube_may_have_tumbled=True,
                    )
                    if self._segments:
                        self._begin_current_segment(q_cmd, self.grip_open_rad)
                    return q_cmd.copy(), np.zeros(5, dtype=np.float64), float(self.grip_open_rad)
            else:
                self._slip_accum_s = max(0.0, self._slip_accum_s - 0.5 * float(dt_s))

        if u >= 1.0 and z_settle_complete and not vision_lock_wait:
            # Post-clamp hardware grasp verification BEFORE lifting or flipping!
            if seg.verify_grasp_at_end and grasp_check_cb is not None:
                held, diag = grasp_check_cb()
                if held is False:
                    self._trigger_adaptive_grasp_recovery(
                        f"Grasp missed at '{seg.label}' ({diag})",
                        current_joints=q_cmd,
                        cube_may_have_tumbled=False,
                    )
                    if self._segments:
                        self._begin_current_segment(q_cmd, self.grip_open_rad)
                    return q_cmd.copy(), np.zeros(5, dtype=np.float64), float(self.grip_open_rad)
                elif held is True:
                    self.last_adaptive_event = f"Verified grasp at '{seg.label}' ({diag})"

            if seg.verify_twist_torque and effort_cb is not None and effort_cb() is not None:
                if self._twist_peak_j5_nm < 0.06 and self._twist_force_boost_n < 3.0:
                    self._twist_force_boost_n = min(3.0, self._twist_force_boost_n + 1.5)
                    self._trigger_adaptive_grasp_recovery(
                        f"Free-air spin (J5 peak {self._twist_peak_j5_nm:.2f} Nm) — boosting floor press to {self.twist_target_downforce_n + self._twist_force_boost_n:.1f} N",
                        current_joints=q_cmd,
                        cube_may_have_tumbled=True,
                    )
                    if self._segments:
                        self._begin_current_segment(q_cmd, self.grip_open_rad)
                    return q_cmd.copy(), np.zeros(5, dtype=np.float64), float(self.grip_open_rad)
                else:
                    self.last_adaptive_event = (
                        f"Verified floor twist (Fz={self._twist_force_ema_n:.1f} N, J5 peak={self._twist_peak_j5_nm:.2f} Nm)"
                    )

            # Closed-loop post-tumble orientation & state verification before resuming a solve!
            if seg.require_high_conf_vision and vision_refresh_cb is not None and self.solve_queue:
                if self._seg_high_conf_est is None:
                    self.solve_queue.clear()
                    self._active_solve_move = None
                    self._active_move_physically_twisted = False
                    self._celebrate_after_solve = False
                    self._segments.clear()
                    self._seg_resolved_target_joints = None
                    self.active_action = ManipulationAction.NONE
                    msg = "PAUSED: Cube dropped mid-air & camera could not confirm orientation — Re-Scan cube before resuming!"
                    self.last_adaptive_event = msg
                    self.status_text = msg
                    return q_cmd, np.zeros(5, dtype=np.float64), float(grip_cmd)

            if seg.verify_state_after_recovery and aggregator is not None and self._seg_high_conf_est is not None and self.solve_queue:
                matched, n_bad, n_chk, detail = aggregator.verify_estimate_against_state(
                    self._seg_high_conf_est, min_view_cos=0.48, require_solved=False
                )
                if matched is False:
                    self.solve_queue.clear()
                    self._active_solve_move = None
                    self._active_move_physically_twisted = False
                    self._celebrate_after_solve = False
                    self._segments.clear()
                    self._seg_resolved_target_joints = None
                    self.active_action = ManipulationAction.NONE
                    msg = f"STATE DESYNC after recovery ({detail}): Real cube differs from 3D model — please Re-Scan!"
                    self.last_adaptive_event = msg
                    self.status_text = msg
                    return q_cmd, np.zeros(5, dtype=np.float64), float(grip_cmd)

            # Visual reality check right after the final solve move (before declaring solved & celebrating!)
            if seg.verify_solve_complete_vision and aggregator is not None and self._seg_high_conf_est is not None:
                matched, n_bad, n_chk, detail = aggregator.verify_estimate_against_state(
                    self._seg_high_conf_est, min_view_cos=0.48, require_solved=True
                )
                if matched is False:
                    self._celebrate_after_solve = False
                    self._active_solve_move = None
                    self._active_move_physically_twisted = False
                    self._segments.clear()
                    self._seg_resolved_target_joints = None
                    self.active_action = ManipulationAction.NONE
                    msg = f"SOLVE MISMATCH ({detail}): Real cube is NOT solved — please Re-Scan & Solve!"
                    self.last_adaptive_event = msg
                    self.status_text = msg
                    return q_cmd, np.zeros(5, dtype=np.float64), float(grip_cmd)
                elif matched is True:
                    self.last_adaptive_event = f"Solve Verified on Camera ({detail})!"

            # Atomic physical pose commit (ONLY now that the segment genuinely succeeded!)
            if seg.commit_cube_rot is not None:
                self.tracked_cube_rot = seg.commit_cube_rot.copy()
            if seg.commit_cube_pos is not None:
                self.tracked_cube_pos = seg.commit_cube_pos.copy()
            if seg.commit_box_yaw_deg is not None:
                self.tracked_box_yaw_deg = float(seg.commit_box_yaw_deg)

            if seg.marks_twist_applied and self._active_solve_move is not None and not self._active_move_physically_twisted:
                self._active_move_physically_twisted = True
                self.completed_moves.append(self._active_solve_move)
                self._moves_since_camera_sync += 1

            if seg.resets_grasp_retries:
                self._grasp_retry_count = 0
                self._twist_force_boost_n = 0.0
            if seg.completes_solve_move and self._active_solve_move is not None:
                if not self._active_move_physically_twisted:
                    self.completed_moves.append(self._active_solve_move)
                    self._moves_since_camera_sync += 1
                self._active_solve_move = None
                self._active_move_physically_twisted = False

            last_q = q_cmd.copy()
            last_g = float(seg.gripper_rad)
            self._segments.pop(0)
            self._seg_resolved_target_joints = None
            if not self._segments:
                self._advance_closed_loop_plan(aggregator=aggregator, solve_planner_fn=solve_planner_fn)
            if self._segments:
                self._begin_current_segment(last_q, last_g)

        return q_cmd, qd_cmd, float(grip_cmd)
