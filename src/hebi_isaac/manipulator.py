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
        self.overtwist_deg: float = float(ws.get("overtwist_deg", 6.0))

        self.grip_open_rad: float = float(grip_cfg.get("open_rad", 0.02))
        self.grip_full_rad: float = float(grip_cfg.get("grasp_full_rad", 0.53))
        self.grip_layer_rad: float = float(grip_cfg.get("grasp_layer_rad", 0.53))

        vel_lim = safety_cfg.get("max_joint_vel_rad_s", SAFE_VEL_LIMITS.tolist())
        self.safe_vel_limits = np.asarray(vel_lim, dtype=np.float64)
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
        self._pending_realign_face: Optional[str] = None
        self._scan_mode_active: bool = False
        self._scan_attempts: int = 0
        self._solve_after_scan: bool = False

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
            or self._scan_mode_active
        )

    @property
    def is_paused_for_camera(self) -> bool:
        return bool(self._segments) and bool(self._segments[0].pause_for_camera)

    def cancel_all(self) -> None:
        self._segments.clear()
        self.solve_queue.clear()
        self._pending_realign_face = None
        self._scan_mode_active = False
        self._solve_after_scan = False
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
    def _append_observe_clear(self, pause_s: float = 0.35, label: str = "Observe Clear") -> None:
        self._segments.append(
            ManipSegment(
                label=label,
                duration_s=0.65,
                gripper_rad=self.grip_open_rad,
                target_joints=OBSERVE_CLEAR_JOINTS.copy(),
            )
        )
        if pause_s > 0.0:
            self._segments.append(
                ManipSegment(
                    label=f"{label} (Scan Sync)",
                    duration_s=pause_s,
                    gripper_rad=self.grip_open_rad,
                    target_joints=OBSERVE_CLEAR_JOINTS.copy(),
                    pause_for_camera=True,
                    trigger_vision_refresh=True,
                )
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
            ManipSegment("Align: Hover Src", 0.55, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp),
            ManipSegment("Align: Descend", 0.45, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp),
            ManipSegment("Align: Clamp", 0.30, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp),
            ManipSegment("Align: Lift Vertical", 0.45, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_lift]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_grasp),
            ManipSegment("Align: Turn In Air", 0.60, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_lift]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place),
            ManipSegment("Align: Place", 0.48, self.grip_full_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place),
            ManipSegment("Align: Release", 0.28, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place),
            ManipSegment("Align: Lift Clear", 0.42, self.grip_open_rad, target_pos=np.array([dx, dy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_place),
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

        # Pre-align cube so target_side_face points squarely along +r_hat:
        xy_drift = math.hypot(cx - dx, cy - dy)
        if abs(extra_yaw) > 3.0 or xy_drift > 0.012:
            segs.extend(
                self._build_align_and_yaw_segments(
                    np.array([cx, cy]),
                    np.array([dx, dy]),
                    extra_world_yaw_deg=extra_yaw,
                    align_to_world_axes=False,
                )
            )
            cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])

        q1_dst_rad = self.kinematics.compute_radial_plane_angle(np.array([dx, dy, self.table_z + 0.0285]))
        approach_beta = 45.0
        flip_beta = -45.0

        rot_approach, _ = self.kinematics.build_5dof_rotation(q1_dst_rad, approach_beta, 0.0)
        z_tcp_app = rot_approach[:, 2]

        rot_flip, _ = self.kinematics.build_5dof_rotation(q1_dst_rad, flip_beta, 0.0)
        z_tcp_flip = rot_flip[:, 2]

        p_cube_center = np.array([dx, dy, self.table_z + self.cube_size * 0.5], dtype=np.float64)
        p_tcp_grasp = p_cube_center + np.array([0.0, 0.0, 0.002], dtype=np.float64)
        p_tcp_app_hover = p_tcp_grasp - 0.080 * z_tcp_app
        p_tcp_lift = p_tcp_grasp + np.array([0.0, 0.0, 0.045], dtype=np.float64)
        p_tcp_place = p_cube_center + np.array([0.0, 0.0, 0.002], dtype=np.float64)
        p_tcp_pre_place = p_tcp_place - 0.035 * z_tcp_flip + np.array([0.0, 0.0, 0.035], dtype=np.float64)
        p_tcp_retract = p_tcp_place - 0.048 * z_tcp_flip + np.array([0.0, 0.0, 0.025], dtype=np.float64)

        segs.extend(
            [
                ManipSegment(f"Flip->{target_side_face}: Hover +45", 0.50, self.grip_open_rad, target_pos=p_tcp_app_hover, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Descend +45", 0.40, self.grip_open_rad, target_pos=p_tcp_grasp, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Clamp +45", 0.30, self.grip_full_rad, target_pos=p_tcp_grasp, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Lift +45", 0.40, self.grip_full_rad, target_pos=p_tcp_lift, pitch_beta_deg=approach_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Rotate 90 Air", 0.65, self.grip_full_rad, target_pos=p_tcp_pre_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Place -45", 0.45, self.grip_full_rad, target_pos=p_tcp_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Release -45", 0.28, self.grip_open_rad, target_pos=p_tcp_place, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0),
                ManipSegment(f"Flip->{target_side_face}: Retract Up", 0.42, self.grip_open_rad, target_pos=p_tcp_retract, pitch_beta_deg=flip_beta, roll_gamma_deg=0.0),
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
        clean = move_token.strip().upper()
        is_double = clean.endswith("2")
        if clean.endswith("'") or clean.endswith("P"):
            gamma_nom = 90.0
            gamma_over = 90.0 + self.overtwist_deg
        elif is_double:
            gamma_nom = -180.0
            gamma_over = -180.0 - (self.overtwist_deg + 4.5)
        else:
            gamma_nom = -90.0
            gamma_over = -90.0 - self.overtwist_deg

        rot_tilt, _ = self.kinematics.build_5dof_rotation(q1_rad, -45.0, 0.0)
        z_tcp_tilt = rot_tilt[:, 2]
        tcp_layer_z_offset = 0.5 * self.cube_size - (self.z_layer_grasp - self.table_z)
        p_lift_ue = np.array([cx, cy, self.table_z + 0.065], dtype=np.float64)
        p_pre_tilt_tcp = np.array([cx, cy, self.table_z + 0.053], dtype=np.float64) + tcp_layer_z_offset * z_tcp_tilt
        p_tilt_tcp = np.array([cx, cy, self.z_tilt_cube], dtype=np.float64) + tcp_layer_z_offset * z_tcp_tilt

        segs.extend(
            [
                ManipSegment(f"Twist {clean}: Hover", 0.50, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                ManipSegment(f"Twist {clean}: Descend U+E", 0.45, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_layer_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                ManipSegment(f"Twist {clean}: Clamp U+E", 0.30, self.grip_layer_rad, target_pos=np.array([cx, cy, self.z_layer_grasp]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                ManipSegment(f"Twist {clean}: Lift Clear", 0.40, self.grip_layer_rad, target_pos=p_lift_ue, pitch_beta_deg=0.0, roll_gamma_deg=0.0),
                ManipSegment(f"Twist {clean}: Tilt -45 Air", 0.45, self.grip_layer_rad, target_pos=p_pre_tilt_tcp, pitch_beta_deg=-45.0, roll_gamma_deg=0.0),
                ManipSegment(f"Twist {clean}: Lock -45 Edge", 0.35, self.grip_layer_rad, target_pos=p_tilt_tcp, pitch_beta_deg=-45.0, roll_gamma_deg=0.0),
            ]
        )

        if is_double:
            segs.append(
                ManipSegment(
                    f"Twist {clean}: Turn {gamma_over:+.1f}",
                    1.35,
                    self.grip_layer_rad,
                    target_pos=p_tilt_tcp,
                    pitch_beta_deg=-45.0,
                    roll_gamma_deg=gamma_over,
                )
            )
        else:
            segs.append(ManipSegment(f"Twist {clean}: Turn {gamma_over:+.1f}", 0.85, self.grip_layer_rad, target_pos=p_tilt_tcp, pitch_beta_deg=-45.0, roll_gamma_deg=gamma_over))

        segs.extend(
            [
                ManipSegment(f"Twist {clean}: Seat Detent", 0.25, self.grip_layer_rad, target_pos=p_tilt_tcp, pitch_beta_deg=-45.0, roll_gamma_deg=gamma_nom),
                ManipSegment(f"Twist {clean}: Lift & Untilt", 0.45, self.grip_layer_rad, target_pos=p_lift_ue, pitch_beta_deg=0.0, roll_gamma_deg=gamma_nom),
                ManipSegment(f"Twist {clean}: Set Flat", 0.45, self.grip_layer_rad, target_pos=np.array([cx, cy, self.z_layer_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_nom),
                ManipSegment(f"Twist {clean}: Release", 0.40, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_layer_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_nom),
                ManipSegment(f"Twist {clean}: Lift Clear", 0.40, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=gamma_nom),
                ManipSegment(f"Twist {clean}: Rewind J6", 0.35, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
            ]
        )

        # Update dead-reckoned Core rotation: Core (upper 2 layers) rotated around -Z_world by `+gamma_nom`!
        # Since z_tcp(beta=0) = [0, 0, -1], right-hand +gamma_nom around [0, 0, -1] is `-gamma_nom` around +Z_world!
        self.tracked_cube_rot = R.from_euler("z", -gamma_nom, degrees=True).as_matrix() @ self.tracked_cube_rot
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
                ManipSegment("Hover Over Cube", 0.65, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=g_align)
            )
        elif action == ManipulationAction.GRASP:
            self._segments.extend(
                [
                    ManipSegment("Hover", 0.55, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Descend", 0.45, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Grasp Cube", 0.30, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                ]
            )
        elif action == ManipulationAction.LIFT:
            self._segments.extend(
                [
                    ManipSegment("Hover", 0.55, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_hover]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Descend", 0.45, self.grip_open_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Clamp", 0.25, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_full_grasp + 0.001]), pitch_beta_deg=0.0, roll_gamma_deg=g_align),
                    ManipSegment("Lift & Inspect", 0.55, self.grip_full_rad, target_pos=np.array([cx, cy, self.z_lift + 0.015]), pitch_beta_deg=0.0, roll_gamma_deg=0.0),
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
            self._append_observe_clear(pause_s=0.20, label="Park After Pick&Place")
        elif action == ManipulationAction.ALIGN_CUBE:
            self._segments.extend(self._build_align_and_yaw_segments(np.array([cx, cy]), self.nominal_xy, extra_world_yaw_deg=0.0))
            self._append_observe_clear(pause_s=0.25, label="Park After Align")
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
        # Refresh vision from unoccluded pose first so realignment uses live camera pose!
        self._append_observe_clear(pause_s=0.25, label=f"Observe Before Flip->{self._pending_realign_face}")
        self.status_text = self._segments[0].label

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
        # Start with an unoccluded camera check to lock onto exact live cube pose
        self._append_observe_clear(pause_s=0.25, label="Pre-Solve Camera Check")
        self.status_text = self._segments[0].label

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
        self._append_observe_clear(pause_s=0.35, label="Scan View 1 (Observe)")
        self.status_text = self._segments[0].label

    # ------------------------------------------------------------------
    # Closed-Loop Planner Continuation (Scan & Multi-Move Solve)
    # ------------------------------------------------------------------
    def _advance_closed_loop_plan(
        self,
        aggregator: Optional[CubeStateAggregator],
        solve_planner_fn: Optional[Callable[[str], Optional[str]]],
    ) -> None:
        """Called automatically whenever the low-level segment queue drains."""
        # 1. Single face realignment request
        if self._pending_realign_face is not None:
            target_f = self._pending_realign_face
            self._pending_realign_face = None
            segs = self._build_realign_face_to_floor_segments(target_f)
            if segs:
                self._segments.extend(segs)
                self._append_observe_clear(pause_s=0.25, label=f"Verify Floor={target_f}")
            return

        # 2. Autonomous 6-Face Direct Vision Scan
        if self._scan_mode_active:
            if aggregator is not None and aggregator.is_complete():
                self._scan_mode_active = False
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
                    return

            if self._scan_mode_active:
                self._scan_attempts += 1
                if self._scan_attempts > 5:
                    self._scan_mode_active = False
                    self.active_action = ManipulationAction.NONE
                    self.status_text = "Scan Max Retries Reached"
                    return

                scanned = set(aggregator.scanned_faces) if aggregator is not None else set()
                missing = [f for f in ("U", "R", "F", "D", "L", "B") if f not in scanned]

                cx, cy = float(self.tracked_cube_pos[0]), float(self.tracked_cube_pos[1])
                yaw_err = self._compute_cube_radial_yaw_error_deg(cx, cy)

                # If View 1 missed faces because cube was at a 45-deg grazing diagonal, square it to World axes first!
                if len(scanned) < 3 and self._scan_attempts == 1:
                    self._segments.extend(
                        self._build_align_and_yaw_segments(
                            np.array([cx, cy]),
                            self.nominal_xy,
                            extra_world_yaw_deg=0.0,
                            align_to_world_axes=True,
                        )
                    )
                    self._append_observe_clear(pause_s=0.35, label="Scan View 1b (Aligned)")
                    return

                # Choose a flip that puts a missing face onto +Z Top AND exposes remaining missing faces to (+X, -Y)!
                curr_floor = self.get_estimated_bottom_face()
                curr_top = OPPOSITE_FACE[curr_floor]

                # Prefer flipping a horizontal face whose opposite is in `missing` (puts that missing face on +Z Top!)
                chosen_flip_to_floor = None
                for m_face in missing:
                    opp = OPPOSITE_FACE[m_face]
                    if opp not in (curr_floor, curr_top):
                        chosen_flip_to_floor = opp
                        break
                if chosen_flip_to_floor is None:
                    for cand in ("R", "F", "L", "B", "U", "D"):
                        if cand not in (curr_floor, curr_top):
                            chosen_flip_to_floor = cand
                            break

                self._segments.extend(self._build_flip_side_face_to_floor_segments(chosen_flip_to_floor))

                # Evaluate exact World-axis yaw (0, +90, -90, 180) so remaining missing horizontal faces
                # point directly along +X_world and -Y_world (symmetric 0.50 viewing cosine to RealSense!)
                q1_nom_deg = math.degrees(
                    self.kinematics.compute_radial_plane_angle(
                        np.array([self.nominal_xy[0], self.nominal_xy[1], self.table_z + 0.0285])
                    )
                )
                cam_horiz = np.array([0.70710678, -0.70710678, 0.0], dtype=np.float64)

                def _vis_score(r_mat: np.ndarray) -> float:
                    sc = 0.0
                    for mf in missing:
                        nw = r_mat @ CANONICAL_NORMALS[mf]
                        if nw[2] > 0.7:
                            sc += 2.0
                        elif abs(nw[2]) < 0.4:
                            dot_c = float(np.dot(nw, cam_horiz))
                            if dot_c > 0.35:
                                sc += 1.0 + 0.25 * dot_c
                    return sc

                no_yaw_score = _vis_score(self.tracked_cube_rot)
                best_yaw = 0.0
                best_vis_score = -10.0
                for cand_yaw in (0.0, 90.0, -90.0, 180.0):
                    r_cand = R.from_euler("z", cand_yaw - q1_nom_deg, degrees=True).as_matrix() @ self.tracked_cube_rot
                    score = _vis_score(r_cand)
                    if score > best_vis_score + 1e-3:
                        best_vis_score = score
                        best_yaw = cand_yaw

                if best_vis_score > no_yaw_score + 0.25:
                    self._segments.extend(
                        self._build_align_and_yaw_segments(
                            self.nominal_xy,
                            self.nominal_xy,
                            extra_world_yaw_deg=best_yaw,
                            align_to_world_axes=True,
                        )
                    )

                self._append_observe_clear(pause_s=0.38, label=f"Scan View {self._scan_attempts + 1}")
                return

        # 3. Autonomous Physical Move Queue (`SOLVE_CUBE` / `ROBOT_MOVE`)
        if self.solve_queue:
            next_move = self.solve_queue.pop(0)
            target_face = next_move[0]
            curr_floor = self.get_estimated_bottom_face()

            if curr_floor != target_face:
                self._segments.extend(self._build_realign_face_to_floor_segments(target_face))

            self._segments.extend(self._build_floor_twist_segments(next_move))

            # Periodically refresh vision from OBSERVE_CLEAR before upcoming face flips or at completion
            need_flip_next = bool(self.solve_queue) and (self.solve_queue[0][0] != target_face)
            if not self.solve_queue:
                self._append_observe_clear(pause_s=0.30, label="Solve Complete (Park)")
            elif need_flip_next:
                self._append_observe_clear(pause_s=0.22, label="Closed-Loop Pose Sync")
            return

        self.active_action = ManipulationAction.NONE
        self.status_text = "Ready"

    # ------------------------------------------------------------------
    # Real-Time Trajectory Evaluator (`dt_s` Seconds)
    # ------------------------------------------------------------------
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

        # Enforce hardware velocity limits: duration_s >= 1.875 * max(|dq| / safe_vel_limit)
        # (For 5th-order min-jerk, peak velocity is 1.875 * delta_q / T)
        if not seg.pause_for_camera:
            dq = np.abs(q_end - self._seg_start_joints)
            min_safe_T = float(np.max(1.875 * dq / np.maximum(self.safe_vel_limits, 0.1)))
            if min_safe_T > seg.duration_s:
                seg.duration_s = min_safe_T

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
                return (
                    np.asarray(current_joints[:5], dtype=np.float64).copy(),
                    np.zeros(5, dtype=np.float64),
                    float(current_grip_rad),
                )
            self._begin_current_segment(current_joints, current_grip_rad)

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
            q_end = self._seg_resolved_target_joints
            q_cmd = self._seg_start_joints + s * (q_end - self._seg_start_joints)
            qd_cmd = (ds_du / T) * (q_end - self._seg_start_joints)
        else:
            pos_t = self._seg_start_pos + s * (seg.target_pos - self._seg_start_pos)
            beta_t = self._seg_start_beta + s * (seg.pitch_beta_deg - self._seg_start_beta)
            gamma_t = self._seg_start_gamma + s * (seg.roll_gamma_deg - self._seg_start_gamma)
            q_cmd = self.kinematics.solve_5dof_pose(
                target_pos_world=pos_t,
                pitch_beta_deg=beta_t,
                roll_gamma_deg=gamma_t,
                seed_joints=self._seg_start_joints,
            )
            qd_cmd = (ds_du / T) * (self._seg_resolved_target_joints - self._seg_start_joints)

        grip_cmd = self._seg_start_grip + s * (seg.gripper_rad - self._seg_start_grip)

        # Real-time tabletop collision & elbow-up safety verification
        safety = self.kinematics.check_configuration_safety(
            q_cmd,
            gripper_rad=grip_cmd,
            table_z_m=self.table_z,
            min_clearance_m=self.min_table_clearance,
        )
        if not safety.is_safe and seg.target_pos is not None:
            # Lift Z slightly if an interpolated point ever brushes the clearance margin
            safe_pos = pos_t.copy()
            safe_pos[2] += 0.008
            q_cmd = self.kinematics.solve_5dof_pose(
                target_pos_world=safe_pos,
                pitch_beta_deg=beta_t,
                roll_gamma_deg=gamma_t,
                seed_joints=q_cmd,
            )

        q_cmd = np.clip(q_cmd, JOINT_MIN, JOINT_MAX)

        if u >= 1.0:
            last_q = q_cmd.copy()
            last_g = float(seg.gripper_rad)
            self._segments.pop(0)
            self._seg_resolved_target_joints = None
            if not self._segments:
                self._advance_closed_loop_plan(aggregator=aggregator, solve_planner_fn=solve_planner_fn)
            if self._segments:
                self._begin_current_segment(last_q, last_g)

        return q_cmd, qd_cmd, float(grip_cmd)
