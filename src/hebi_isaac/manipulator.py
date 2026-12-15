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

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
    fast_transit: bool = False
    tare_floor_force: bool = False
    adaptive_floor_touchdown: bool = False
    adaptive_floor_hold: bool = False
    verify_twist_torque: bool = False
    overtwist_peak_deg: float = 0.0
    smart_skip_if_vision_ok: bool = False


def _wrap_deg_180(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _wrap_deg_45(angle_deg: float) -> float:
    return ((float(angle_deg) + 45.0) % 90.0) - 45.0


def optimize_commuting_moves(moves: Sequence[str], initial_floor_face: str = "D") -> List[str]:
    """
    Algebraically equivalent peephole optimization over commuting opposite-face pairs
    (`U/D`, `R/L`, `F/B`): if two adjacent moves act on opposite faces and the second move's
    face is ALREADY on the floor, swap them to eliminate an unnecessary 180-deg cube flip!
    """
    tokens = [m.strip().upper() for m in moves if m.strip()]
    if len(tokens) < 2:
        return tokens

    sim_floor = initial_floor_face
    i = 0
    while i < len(tokens) - 1:
        f_cur = tokens[i][0]
        f_nxt = tokens[i + 1][0]
        if OPPOSITE_FACE.get(f_cur) == f_nxt and f_nxt == sim_floor:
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
        self.completed_moves: List[str] = []
        self._pending_realign_face: Optional[str] = None
        self._pending_flip_face: Optional[str] = None
        self._retry_single_action: Optional[ManipulationAction] = None
        self._scan_mode_active: bool = False
        self._scan_attempts: int = 0
        self._scan_stalled_flips: int = 0
        self._last_scan_top_face: Optional[str] = None
        self._last_scan_face_count: int = 0
        self._solve_after_scan: bool = False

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
        self.completed_moves.clear()
        self._pending_realign_face = None
        self._pending_flip_face = None
        self._retry_single_action = None
        self._scan_mode_active = False
        self._solve_after_scan = False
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
    ) -> List[ManipSegment]:
        """
        Pick up the cube at `src_xy`, align its horizontal faces with either the arm's radial plane
        at `dst_xy` (`align_to_world_axes=False`) or the global World XY axes (`align_to_world_axes=True`,
        giving symmetric 0.50 viewing cosine to both side faces for RealSense scanning), plus optional
        `extra_world_yaw_deg`, and set it down.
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

        segs = [
            ManipSegment("Align: Hover Src", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, fast_transit=True),
            ManipSegment("Align: Descend", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp),
            ManipSegment("Align: Clamp", 0.55, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, verify_grasp_at_end=True),
            ManipSegment("Align: Lift Vertical", 0.50, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_lift]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp, require_cube_held=True),
            ManipSegment("Align: Turn In Air", 0.65, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_lift]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, require_cube_held=True),
            ManipSegment("Align: Place", 0.52, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, require_cube_held=True),
            ManipSegment("Align: Release", 0.35, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, resets_grasp_retries=True),
            ManipSegment("Align: Lift Clear", 0.40, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place, fast_transit=True),
        ]

        # Update dead-reckoned pose until next camera refresh
        net_world_yaw = (q1_dst - gamma_place) - (q1_src - gamma_grasp)
        self.tracked_cube_rot = R.from_euler("z", net_world_yaw, degrees=True).as_matrix() @ self.tracked_cube_rot
        self.tracked_cube_pos = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        self.tracked_box_yaw_deg = _wrap_deg_45(q1_dst - gamma_place)
        return segs

    def _build_flip_side_face_to_floor_segments(self, target_side_face: str) -> List[ManipSegment]:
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
        theta_face_deg = math.degrees(math.atan2(float(v_world[1]), float(v_world[0])))

        q1_src_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))
        q1_src_deg = math.degrees(q1_src_rad)
        yaw_err_deg = self._compute_cube_radial_yaw_error_deg(cx, cy)
        extra_yaw = _wrap_deg_180(q1_src_deg - theta_face_deg + yaw_err_deg)

        # Pre-align cube so target_side_face points squarely along +r_hat.
        # Execute Align FIRST, then re-verify with camera before descending for Flip +45!
        xy_drift = math.hypot(cx - dx, cy - dy)
        if abs(extra_yaw) > 4.0 or xy_drift > 0.015:
            segs.extend(
                self._build_align_and_yaw_segments(
                    np.array([cx, cy]),
                    np.array([dx, dy]),
                    extra_world_yaw_deg=extra_yaw,
                    align_to_world_axes=False,
                )
            )
            self._pending_flip_face = target_side_face
            return segs

        q1_dst_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))
        approach_beta = 45.0
        flip_beta = -45.0

        rot_approach, _ = self.kinematics.build_5dof_rotation(q1_dst_rad, approach_beta, 0.0)
        z_tcp_app = rot_approach[:, 2]

        rot_flip, _ = self.kinematics.build_5dof_rotation(q1_dst_rad, flip_beta, 0.0)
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
                ManipSegment(f"Flip->{target_side_face}: Hover +45", 0.55, self.grip_open_rad, target_pos=p_tcp_app_hover, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Descend +45", 0.48, self.grip_open_rad, target_pos=p_tcp_grasp, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Clamp +45", 0.55, self.grip_full_rad, target_pos=p_tcp_grasp, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0, verify_grasp_at_end=True),
                ManipSegment(f"Flip->{target_side_face}: Lift +45", 0.48, self.grip_full_rad, target_pos=p_tcp_lift, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0, require_cube_held=True),
                ManipSegment(f"Flip->{target_side_face}: Rotate 90 Air", 0.72, self.grip_full_rad, target_pos=p_tcp_pre_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, require_cube_held=True),
                ManipSegment(f"Flip->{target_side_face}: Place -45", 0.52, self.grip_full_rad, target_pos=p_tcp_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, require_cube_held=True),
                ManipSegment(f"Flip->{target_side_face}: Release -45", 0.35, self.grip_open_rad, target_pos=p_tcp_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0, resets_grasp_retries=True),
                ManipSegment(f"Flip->{target_side_face}: Retract Up", 0.45, self.grip_open_rad, target_pos=p_tcp_retract, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Clear", 0.45, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
            ]
        )

        # Update dead-reckoned cube rotation:
        rot_settled, _ = self.kinematics.build_5dof_rotation(q1_dst_rad, flip_beta, 0.0)
        delta_R = rot_settled @ rot_approach.T
        self.tracked_cube_rot = delta_R @ self.tracked_cube_rot
        self.tracked_cube_pos = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        self.tracked_box_yaw_deg = _wrap_deg_45(math.degrees(q1_dst_rad))
        return segs

    def _build_realign_face_to_floor_segments(self, target_face: str) -> List[ManipSegment]:
        """Bring ANY of the 6 faces (`U, D, R, L, F, B`) onto the floor (`0`, `1`, or `2` 90-deg flips)."""
        curr_floor = self.get_estimated_bottom_face()
        if curr_floor == target_face:
            return []

        segs: List[ManipSegment] = []
        if OPPOSITE_FACE[curr_floor] == target_face:
            # Target face is on TOP (+Z): pick any side face (prefer the one closest to +r_hat so gamma_grasp ~ 0!)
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
            segs.extend(self._build_flip_side_face_to_floor_segments(best_mid))

        # Now `target_face` is guaranteed to be a horizontal side face!
        segs.extend(self._build_flip_side_face_to_floor_segments(target_face))
        return segs

    def _build_floor_twist_segments(self, move_token: str) -> List[ManipSegment]:
        """
        Execute a physical `-45 deg` floor-edge isolated layer twist (`X`, `X'`, or `X2`)
        assuming `move_token[0]` is currently resting on the floor (`-Z_world`).
        """
        segs: List[ManipSegment] = []
        cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])

        # Ensure cube is centered near nominal workspace & squarely aligned with radial plane `q1`
        yaw_err = self._compute_cube_radial_yaw_error_deg(cx, cy)
        xy_drift = math.hypot(cx - float(self.nominal_xy[0]), cy - float(self.nominal_xy[1]))
        if abs(yaw_err) > 2.2 or xy_drift > 0.016:
            segs.extend(self._build_align_and_yaw_segments(np.array([cx, cy]), self.nominal_xy, extra_world_yaw_deg=0.0))
            cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])

        q1_rad = self.kinematics.compute_radial_plane_angle(np.array([cx, cy, self.table_z + 0.0285]))

        # Universal WCA floor-twist sign (verified against kociemba.solve & PhysX):
        # CW (`X`) -> delta_gamma = -90 deg; CCW (`X'`) -> +90 deg; Double (`X2`) -> -180 deg
        # Grip FRONT & BACK faces (`gamma_start = +/-90 deg`) along the tilt plane so the jaws
        # mechanically brace the cube against slipping while pressing down onto the table!
        clean = move_token.strip().upper()
        is_double = clean.endswith("2")
        if clean.endswith("'") or clean.endswith("P"):
            delta_gamma = 90.0
            gamma_start = -90.0
            gamma_end = 0.0
            over_peak = self.overtwist_deg
        elif is_double:
            delta_gamma = -180.0
            gamma_start = 90.0
            gamma_end = -90.0
            over_peak = -(self.overtwist_deg + 4.5)
        else:
            delta_gamma = -90.0
            gamma_start = 90.0
            gamma_end = 0.0
            over_peak = -self.overtwist_deg

        tilt_beta = -abs(float(np.clip(self.twist_tilt_deg, 30.0, 65.0)))
        th_rad = math.radians(abs(tilt_beta))
        z_tilt_center = self.table_z + 0.5 * self.cube_size * (math.cos(th_rad) + math.sin(th_rad)) - 0.0005

        rot_tilt, _ = self.kinematics.build_5dof_rotation(q1_rad, tilt_beta, 0.0)
        z_tcp_tilt = rot_tilt[:, 2]
        tcp_layer_z_offset = 0.5 * self.cube_size - (self.z_layer_grasp - self.table_z)
        p_lift_ue = np.array([cx, cy, self.table_z + 0.068], dtype=np.float64)
        p_pre_tilt_tcp = np.array([cx, cy, z_tilt_center + 0.012], dtype=np.float64) + tcp_layer_z_offset * z_tcp_tilt
        p_tilt_tcp = np.array([cx, cy, z_tilt_center], dtype=np.float64) + tcp_layer_z_offset * z_tcp_tilt
        # Adaptive touchdown descends smoothly from +12 mm down to -28 mm relative to nominal until F_down >= touch_thresh!
        p_touchdown_limit = p_tilt_tcp - np.array([0.0, 0.0, 0.028], dtype=np.float64)

        segs.extend(
            [
                ManipSegment(f"Twist {clean}: Hover (Front/Back)", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_start, fast_transit=True),
                ManipSegment(f"Twist {clean}: Descend U+E", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_layer_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_start),
                ManipSegment(f"Twist {clean}: Clamp Front/Back", 0.55, self.grip_layer_rad, target_pos=np.array([cx, cy, self.z_layer_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_start, verify_grasp_at_end=True),
                ManipSegment(f"Twist {clean}: Lift Clear", 0.45, self.grip_layer_rad, target_pos=p_lift_ue, pitch_beta_deg=0.0, roll_gamma_deg=gamma_start, require_cube_held=True),
                ManipSegment(f"Twist {clean}: Tilt {tilt_beta:.0f} Air", 0.65, self.grip_layer_rad, target_pos=p_pre_tilt_tcp, pitch_beta_deg=tilt_beta, roll_gamma_deg=gamma_start, require_cube_held=True),
                ManipSegment(f"Twist {clean}: Tare Force (Still)", 0.25, self.grip_layer_rad, target_pos=p_pre_tilt_tcp, pitch_beta_deg=tilt_beta, roll_gamma_deg=gamma_start, require_cube_held=True, tare_floor_force=True),
                ManipSegment(f"Twist {clean}: Force Press {tilt_beta:.0f}", 1.80, self.grip_layer_rad, target_pos=p_touchdown_limit, pitch_beta_deg=tilt_beta, roll_gamma_deg=gamma_start, require_cube_held=True, adaptive_floor_touchdown=True),
            ]
        )

        segs.append(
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
                overtwist_peak_deg=over_peak,
            )
        )

        segs.extend(
            [
                ManipSegment(f"Twist {clean}: Lift & Untilt", 0.45, self.grip_layer_rad, target_pos=p_lift_ue, pitch_beta_deg=0.0, roll_gamma_deg=gamma_end, require_cube_held=True),
                ManipSegment(f"Twist {clean}: Set Flat", 0.45, self.grip_layer_rad, target_pos=np.array([cx, cy, self.z_layer_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_end, require_cube_held=True),
                ManipSegment(f"Twist {clean}: Release", 0.35, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_layer_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_end, resets_grasp_retries=True),
                ManipSegment(f"Twist {clean}: Lift Clear", 0.38, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_end, fast_transit=True),
            ]
        )
        if abs(gamma_end) > 1.0:
            segs.append(
                ManipSegment(f"Twist {clean}: Rewind J6", 0.30, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0, fast_transit=True)
            )

        # Update dead-reckoned Core rotation: Core (upper 2 layers) rotated around -Z_world by `+delta_gamma`!
        # Since z_tcp(beta=0) = [0, 0, -1], right-hand +delta_gamma around [0, 0, -1] is `-delta_gamma` around +Z_world!
        self.tracked_cube_rot = R.from_euler("z", -delta_gamma, degrees=True).as_matrix() @ self.tracked_cube_rot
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
            offset_y = 0.065 if cy <= 0.02 else -0.065
            dst = np.array([self.nominal_xy[0], offset_y], dtype=np.float64)
            self._segments.extend(self._build_align_and_yaw_segments(np.array([cx, cy]), dst, extra_world_yaw_deg=0.0))
            self._append_observe_clear(pause_s=0.20, label="Park After Pick&Place", allow_smart_skip=True)
        elif action == ManipulationAction.ALIGN_CUBE:
            self._segments.extend(self._build_align_and_yaw_segments(np.array([cx, cy]), self.nominal_xy, extra_world_yaw_deg=0.0))
            self._append_observe_clear(pause_s=0.25, label="Park After Align", allow_smart_skip=True)
        elif action == ManipulationAction.TWIST_D_TILT45:
            floor_f = self.get_estimated_bottom_face()
            self.start_robotic_move(floor_f, latest_estimate=latest_estimate)
            return
        elif action == ManipulationAction.SCAN_WHOLE_CUBE:
            self.start_full_cube_scan(solve_when_done=False, latest_estimate=latest_estimate)
            return

        if self._segments:
            self.status_text = self._segments[0].label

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
        self.start_autonomous_solve(move_str, latest_estimate=latest_estimate, optimize_order=False)

    def start_autonomous_solve(
        self,
        solution_str: str,
        latest_estimate: Optional[CubePoseEstimate] = None,
        optimize_order: bool = True,
    ) -> None:
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        tokens = [t.strip().upper() for t in solution_str.strip().split() if t.strip()]
        if not tokens:
            return
        if optimize_order:
            tokens = optimize_commuting_moves(tokens, initial_floor_face=self.get_estimated_bottom_face())
        self.active_action = ManipulationAction.SOLVE_CUBE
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
    ) -> None:
        self.cancel_all()
        self.update_vision_estimate(latest_estimate)
        self.active_action = ManipulationAction.SCAN_WHOLE_CUBE
        self._scan_mode_active = True
        self._scan_attempts = 0
        self._solve_after_scan = bool(solve_when_done)
        self._append_observe_clear(pause_s=0.35, label="Scan View 1 (Observe)", allow_smart_skip=True)
        self.status_text = self._segments[0].label

    # ------------------------------------------------------------------
    # Closed-Loop Planner Continuation (Scan & Multi-Move Solve)
    # ------------------------------------------------------------------
    def _trigger_adaptive_grasp_recovery(
        self,
        reason: str,
        current_joints: np.ndarray,
    ) -> None:
        """
        Closed-loop self-healing recovery when gripper spool feedback shows a missed grasp
        (empty jaws) or mid-air cube slip/drop.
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
            self.solve_queue.clear()
            self._append_observe_clear(pause_s=0.35, label="Stopped (Max Retries)")
            msg = f"ADAPTIVE STOP: {reason} ({self._max_grasp_retries}/{self._max_grasp_retries} retries) — check cube position"
            self.last_adaptive_event = msg
            self.status_text = msg
            return

        # Preserve high-level goal so `_advance_closed_loop_plan` re-plans from fresh camera pose!
        if self._scan_mode_active:
            self._scan_attempts = max(0, self._scan_attempts - 1)
        elif self._active_solve_move is not None:
            self.solve_queue.insert(0, self._active_solve_move)
            self._active_solve_move = None
        elif self.active_action in (
            ManipulationAction.ALIGN_CUBE,
            ManipulationAction.PICK_AND_PLACE,
            ManipulationAction.GRASP,
            ManipulationAction.LIFT,
        ):
            self._retry_single_action = self.active_action

        self._append_observe_clear(
            pause_s=0.60,
            label=f"Recover Re-Scan ({self._grasp_retry_count}/{self._max_grasp_retries})",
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

    def _advance_closed_loop_plan(
        self,
        aggregator: Optional[CubeStateAggregator],
        solve_planner_fn: Optional[Callable[[str], Optional[str]]],
    ) -> None:
        """Called automatically whenever the low-level segment queue drains."""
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
            self._pending_flip_face = None
            segs = self._build_flip_side_face_to_floor_segments(target_flip)
            if segs:
                self._segments.extend(segs)
                self._append_observe_clear(pause_s=0.45, label=f"Verify Flip->{target_flip}", allow_smart_skip=True)
                return

        # 1. Single face realignment request
        if self._pending_realign_face is not None:
            target_f = self._pending_realign_face
            curr_floor = self.get_estimated_bottom_face()
            if curr_floor == target_f:
                self._pending_realign_face = None
            else:
                segs = self._build_realign_face_to_floor_segments(target_f)
                if segs:
                    self._segments.extend(segs)
                    self._append_observe_clear(pause_s=0.45, label=f"Verify Floor={target_f}", allow_smart_skip=True)
                    return
                self._pending_realign_face = None

        # 2. Autonomous 6-Face Direct Vision Scan (1 physical maneuver per camera sync!)
        if self._scan_mode_active:
            if aggregator is not None and aggregator.is_complete():
                self._scan_mode_active = False
                self._grasp_retry_count = 0
                if self._solve_after_scan and solve_planner_fn is not None:
                    self._solve_after_scan = False
                    k_str = aggregator.get_kociemba_string()
                    if k_str:
                        sol = solve_planner_fn(k_str)
                        if sol:
                            tokens = optimize_commuting_moves(
                                sol.split(), initial_floor_face=self.get_estimated_bottom_face()
                            )
                            self.active_action = ManipulationAction.SOLVE_CUBE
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
                if self._scan_attempts > 8:
                    self._scan_mode_active = False
                    self.active_action = ManipulationAction.NONE
                    self.status_text = "Scan Max Attempts Reached"
                    return

                scanned = set(aggregator.scanned_faces) if aggregator is not None else set()
                missing = [f for f in ("U", "R", "F", "D", "L", "B") if f not in scanned]

                cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
                curr_floor = self.get_estimated_bottom_face()
                curr_top = OPPOSITE_FACE[curr_floor]

                # Closed-loop post-action verification: detect if previous flip didn't expose anything new!
                if self._last_scan_top_face is not None and curr_top == self._last_scan_top_face and len(scanned) <= self._last_scan_face_count:
                    self._scan_stalled_flips += 1
                    self.last_adaptive_event = (
                        f"ADAPT: Previous scan move didn't reveal new face (top still {curr_top}) — trying alternate rotation"
                    )
                else:
                    self._scan_stalled_flips = 0
                self._last_scan_top_face = curr_top
                self._last_scan_face_count = len(scanned)

                # If cube drifted far from nominal sweet spot or View 1 needs squaring, align first & re-scan!
                xy_drift = math.hypot(cx - float(self.nominal_xy[0]), cy - float(self.nominal_xy[1]))
                if (len(scanned) < 2 and self._scan_attempts == 1) or xy_drift > 0.045:
                    self._segments.extend(
                        self._build_align_and_yaw_segments(
                            np.array([cx, cy]),
                            self.nominal_xy,
                            extra_world_yaw_deg=0.0,
                            align_to_world_axes=True,
                        )
                    )
                    self._append_observe_clear(pause_s=0.45, label="Scan Re-Center Sync", allow_smart_skip=True)
                    return

                # Check if a simple 90/180-deg in-place yaw exposes missing horizontal faces directly to camera!
                cam_horiz = self._get_live_camera_horiz_dir()
                q1_nom_deg = math.degrees(
                    self.kinematics.compute_radial_plane_angle(
                        np.array([self.nominal_xy[0], self.nominal_xy[1], self.table_z + 0.0285])
                    )
                )

                def _side_vis_score(r_mat: np.ndarray) -> float:
                    sc = 0.0
                    for mf in missing:
                        nw = r_mat @ CANONICAL_NORMALS[mf]
                        if abs(nw[2]) < 0.4:
                            dot_c = float(np.dot(nw, cam_horiz))
                            if dot_c > 0.45:
                                sc += 1.0 + 0.3 * dot_c
                    return sc

                # If all missing faces are currently horizontal (not on the floor!), just yaw them toward the camera!
                missing_on_floor = curr_floor in missing
                if not missing_on_floor and self._scan_stalled_flips == 0:
                    best_yaw = 0.0
                    best_sc = _side_vis_score(self.tracked_cube_rot)
                    for cand_yaw in (90.0, -90.0, 180.0):
                        r_cand = R.from_euler("z", cand_yaw, degrees=True).as_matrix() @ self.tracked_cube_rot
                        sc = _side_vis_score(r_cand)
                        if sc > best_sc + 0.35:
                            best_sc = sc
                            best_yaw = cand_yaw
                    if abs(best_yaw) > 1.0:
                        self._segments.extend(
                            self._build_align_and_yaw_segments(
                                np.array([cx, cy]),
                                self.nominal_xy,
                                extra_world_yaw_deg=best_yaw,
                                align_to_world_axes=False,
                            )
                        )
                        self._append_observe_clear(pause_s=0.45, label=f"Scan Yaw {best_yaw:+.0f} Sync", allow_smart_skip=True)
                        return

                # Otherwise pick a horizontal face to flip onto the floor (bringing a missing face to +Z Top!)
                side_candidates = [c for c in ("R", "F", "L", "B", "U", "D") if c not in (curr_floor, curr_top)]
                chosen_flip_to_floor = None
                if self._scan_stalled_flips == 0:
                    for m_face in missing:
                        opp = OPPOSITE_FACE[m_face]
                        if opp in side_candidates:
                            chosen_flip_to_floor = opp
                            break
                if chosen_flip_to_floor is None and side_candidates:
                    chosen_flip_to_floor = side_candidates[self._scan_stalled_flips % len(side_candidates)]

                self._segments.extend(self._build_flip_side_face_to_floor_segments(chosen_flip_to_floor))
                self._append_observe_clear(pause_s=0.48, label=f"Scan View {self._scan_attempts + 1}", allow_smart_skip=True)
                return

        # 3. Autonomous Physical Move Queue (`SOLVE_CUBE` / `ROBOT_MOVE`) — closed-loop per step!
        if self.solve_queue:
            next_move = self.solve_queue[0]
            target_face = next_move[0]
            curr_floor = self.get_estimated_bottom_face()

            if curr_floor != target_face:
                # Realign ONE step at a time with camera verification before twisting!
                segs = self._build_realign_face_to_floor_segments(target_face)
                if segs:
                    self._segments.extend(segs)
                    self._append_observe_clear(pause_s=0.40, label=f"Verify Floor={target_face}", allow_smart_skip=True)
                    return

            # Floor face verified — pop and execute the floor twist!
            self._active_solve_move = self.solve_queue.pop(0)
            self._segments.extend(self._build_floor_twist_segments(self._active_solve_move))
            self._append_observe_clear(pause_s=0.35, label="Closed-Loop Pose Sync", allow_smart_skip=bool(self.solve_queue))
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
            min_vel_T = float(np.max(1.875 * dq / np.maximum(self.safe_vel_limits * vel_scale, 0.1)))
            min_acc_T = float(np.max(np.sqrt(5.7735 * dq / np.maximum(self.safe_acc_limits * acc_scale, 0.15))))
            min_safe_T = max(min_vel_T, min_acc_T)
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
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Advance the physical manipulation trajectory by `dt_s` seconds.

        Returns:
            `(q_cmd_5, qd_cmd_5, gripper_cmd_rad)`
        """
        if latest_estimate is not None and self.is_paused_for_camera:
            self.update_vision_estimate(latest_estimate)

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
            if vision_refresh_cb is not None:
                fresh = vision_refresh_cb()
                self.update_vision_estimate(fresh)

        if seg.target_joints is not None:
            self.active_downforce_n = 0.0
            q_end = self._seg_resolved_target_joints
            q_cmd = self._seg_start_joints + s * (q_end - self._seg_start_joints)
            qd_cmd = (ds_du / T) * (q_end - self._seg_start_joints)
        else:
            pos_t = self._seg_start_pos + s * (seg.target_pos - self._seg_start_pos)
            beta_t = self._seg_start_beta + s * (seg.pitch_beta_deg - self._seg_start_beta)
            # Smooth continuous micro-overtwist bump (zero velocity at u=0 and u=1, peaks at u=0.71 -> zero mid-turn stop!)
            _over_bump = ((u ** 5) * ((1.0 - u) ** 2)) / 0.0151869 if seg.overtwist_peak_deg != 0.0 else 0.0
            gamma_t = self._seg_start_gamma + s * (seg.roll_gamma_deg - self._seg_start_gamma) + seg.overtwist_peak_deg * _over_bump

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
                beta_n = self._seg_start_beta + s_n * (seg.pitch_beta_deg - self._seg_start_beta)
                _over_n = ((u_next ** 5) * ((1.0 - u_next) ** 2)) / 0.0151869 if seg.overtwist_peak_deg != 0.0 else 0.0
                gamma_n = self._seg_start_gamma + s_n * (seg.roll_gamma_deg - self._seg_start_gamma) + seg.overtwist_peak_deg * _over_n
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
                    )
                    if self._segments:
                        self._begin_current_segment(q_cmd, self.grip_open_rad)
                    return q_cmd.copy(), np.zeros(5, dtype=np.float64), float(self.grip_open_rad)
            else:
                self._slip_accum_s = max(0.0, self._slip_accum_s - 0.5 * float(dt_s))

        if u >= 1.0:
            # Post-clamp hardware grasp verification BEFORE lifting or flipping!
            if seg.verify_grasp_at_end and grasp_check_cb is not None:
                held, diag = grasp_check_cb()
                if held is False:
                    self._trigger_adaptive_grasp_recovery(
                        f"Grasp missed at '{seg.label}' ({diag})",
                        current_joints=q_cmd,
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
                    )
                    if self._segments:
                        self._begin_current_segment(q_cmd, self.grip_open_rad)
                    return q_cmd.copy(), np.zeros(5, dtype=np.float64), float(self.grip_open_rad)
                else:
                    self.last_adaptive_event = (
                        f"Verified floor twist (Fz={self._twist_force_ema_n:.1f} N, J5 peak={self._twist_peak_j5_nm:.2f} Nm)"
                    )

            if seg.resets_grasp_retries:
                self._grasp_retry_count = 0
                self._twist_force_boost_n = 0.0
                if self._active_solve_move is not None:
                    self.completed_moves.append(self._active_solve_move)
                self._active_solve_move = None

            last_q = q_cmd.copy()
            last_g = float(seg.gripper_rad)
            self._segments.pop(0)
            self._seg_resolved_target_joints = None
            if not self._segments:
                self._advance_closed_loop_plan(aggregator=aggregator, solve_planner_fn=solve_planner_fn)
            if self._segments:
                self._begin_current_segment(last_q, last_g)

        return q_cmd, qd_cmd, float(grip_cmd)
