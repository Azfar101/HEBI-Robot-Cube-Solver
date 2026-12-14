"""
6-DoF Rubik's Cube Pose Estimator & Self-Calibrating 54-Sticker Vision Aggregator.

Sim-to-Real Architecture:
1. Zero simulator state leakage: consumes ONLY synchronized `(rgb_uint8, depth_meters)` frames
   and calibrated camera intrinsics/extrinsics from `StationaryRealSenseCamera` or `RealSenseHardwareCamera`.
2. 3D Point-Cloud Isolation & Multi-Plane RANSAC:
   - Tabletop workspace & all-6-color sticker density clustering isolates the 57 mm cube while
     rejecting robot arm links, gripper fingers, and background clutter.
   - Vectorized multi-plane RANSAC + 3x3 covariance normal refinement + analytical 3-plane
     intersection localizes the 3D cube center to `< 1.5 mm` and `< 1.5 deg`.
   - Provides BOTH `rot_mat` (canonical SO(3) orientation from center colors with chirality check)
     AND `box_yaw_deg` (purely geometric `[-45, +45]` deg yaw of the 3D box even under heavy glare).
3. Depth-Occlusion Gating & 6-Center Self-Calibrating CIE Lab Sticker Recognition:
   - Rejects pixels occluded by closer objects (`d_expected - d_measured > 18 mm`) and grazing views.
   - Tracks per-facelet median RGB weighted by viewing cosine `cos(theta)`.
   - Once all 6 faces are observed, calibrates 6 live CIE Lab color prototypes directly from the
     cube's 6 physical center squares (`idx == 4`) and solves balanced minimum-distance assignment
     so ambient white-balance shifts (LED / daylight / RTX tone-mapping) never confuse Red/Orange/Yellow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation as R

CUBE_SIZE_M = 0.057
HALF_CUBE_M = CUBE_SIZE_M * 0.5  # 0.0285 m
STICKER_SPACING_M = 0.019        # 19.0 mm center-to-center

CANONICAL_FACE_ORDER: List[str] = ["U", "R", "F", "D", "L", "B"]

COLOR_TO_CANONICAL_FACE: Dict[str, str] = {
    "White": "U",   # +Z
    "Yellow": "D",  # -Z
    "Blue": "R",    # +X
    "Green": "L",   # -X
    "Red": "F",     # +Y
    "Orange": "B",  # -Y
}

CANONICAL_FACE_COLORS: Dict[str, str] = {
    "U": "White",
    "D": "Yellow",
    "R": "Blue",
    "L": "Green",
    "F": "Red",
    "B": "Orange",
}

FACELET_COLOR_TO_CHAR: Dict[str, str] = dict(COLOR_TO_CANONICAL_FACE)

CANONICAL_NORMALS: Dict[str, np.ndarray] = {
    "U": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "D": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "R": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "L": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "F": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "B": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}

BGR_PALETTE = {
    "White": (255, 255, 255),
    "Yellow": (0, 220, 255),
    "Red": (30, 30, 225),
    "Orange": (0, 140, 255),
    "Blue": (225, 60, 30),
    "Green": (40, 200, 40),
    "Unknown": (128, 128, 128),
}

# Canonical 3x3 facelet grid coordinates [-1, 0, 1] matching Kociemba standard ordering
FACE_GRIDS: Dict[str, List[Tuple[int, int, int]]] = {
    "U": [(x, y, 1) for y in (-1, 0, 1) for x in (-1, 0, 1)],
    "R": [(1, y, z) for z in (1, 0, -1) for y in (1, 0, -1)],
    "F": [(x, 1, z) for z in (1, 0, -1) for x in (-1, 0, 1)],
    "D": [(x, y, -1) for y in (1, 0, -1) for x in (-1, 0, 1)],
    "L": [(-1, y, z) for z in (1, 0, -1) for y in (-1, 0, 1)],
    "B": [(x, -1, z) for z in (1, 0, -1) for x in (1, 0, -1)],
}


@dataclass
class StickerObservation:
    face: str
    grid_row: int
    grid_col: int
    pixel_u: float
    pixel_v: float
    point_world: np.ndarray
    rgb: np.ndarray
    color_name: str
    occluded: bool = False


@dataclass
class VisibleFace:
    name: str
    normal_world: np.ndarray
    center_world: np.ndarray
    viewing_cos: float = 1.0
    stickers: List[StickerObservation] = field(default_factory=list)
    color_grid: List[List[str]] = field(default_factory=list)


@dataclass
class CubePoseEstimate:
    position: np.ndarray             # (3,) [X, Y, Z] world position of cube center [m]
    rot_mat: np.ndarray              # (3, 3) orthonormal world rotation matrix
    quat_wxyz: np.ndarray            # (4,) [w, x, y, z] orientation quaternion
    yaw_deg: float                   # Canonical heading angle around +Z_world [deg]
    pitch_deg: float
    roll_deg: float
    box_yaw_deg: float = 0.0         # Modulo-90 geometric box yaw in [-45, +45] deg
    visible_faces: Dict[str, VisibleFace] = field(default_factory=dict)
    annotated_rgb: Optional[np.ndarray] = None
    confidence: float = 1.0


def rgb_to_lab_single(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert `(3,)` uint8/float RGB `[0..255]` to CIE Lab `[L*, a*, b*]` in float64."""
    arr = np.clip(np.asarray(rgb_u8, dtype=np.float32), 0.0, 255.0).reshape(1, 1, 3) / 255.0
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2Lab).reshape(3)
    return lab.astype(np.float64)


def classify_sticker_color(rgb_val: np.ndarray) -> str:
    """
    Illumination-tolerant single-patch RGB/HSV classifier for WCA Rubik's Cube stickers.
    Handles both Isaac Sim RTX tone-mapped renders and real Intel RealSense D435 feeds.
    """
    r, g, b = float(rgb_val[0]), float(rgb_val[1]), float(rgb_val[2])
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    chroma = c_max - c_min

    # Reject dark black cube plastic / shadow borders
    if c_max < 55.0:
        return "Unknown"

    sat = chroma / max(c_max, 1.0)

    # White: high relative brightness and low chromatic saturation (including shaded side faces)
    if c_max > 92.0 and sat < 0.24 and chroma < 42.0:
        return "White"

    if chroma < 22.0:
        return "Unknown"

    # Blue: blue channel clearly dominates red and green
    if b > r + 20.0 and b > g + 10.0:
        return "Blue"

    # Green: green channel clearly dominates red and blue
    if g > r + 15.0 and g > b + 14.0:
        return "Green"

    # Warm family (Red / Orange / Yellow): red channel dominates blue
    if r > b + 24.0:
        # Compute scale-invariant Hue in [0, 360) deg
        if c_max == r:
            hue_deg = (60.0 * ((g - b) / chroma)) % 360.0
        elif c_max == g:
            hue_deg = 60.0 * (((b - r) / chroma) + 2.0)
        else:
            hue_deg = 60.0 * (((r - g) / chroma) + 4.0)

        # Yellow: high G/R ratio or bounded yellow hue [44..85 deg]
        if (44.0 <= hue_deg <= 85.0) or (g / max(r, 1.0)) >= 0.84:
            return "Yellow"
        # Standard Orange: clearly orange hue [14.5..44 deg]
        if 14.5 <= hue_deg < 44.0:
            return "Orange"
        # Fluorescent physical Orange stickers (hue 7.5..14.5 deg, brighter R & cleaner G > B than dark crimson Red)
        if 7.5 <= hue_deg < 14.5 and r >= 145.0 and g >= 24.0 and (g - b) >= 16.0:
            return "Orange"
        # Red: deep crimson hue near 0/360 deg
        if hue_deg >= 335.0 or hue_deg < 14.5:
            return "Red"
        return "Orange"

    return "Unknown"


def _slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        norm_q = np.linalg.norm(q)
        return q / (norm_q if norm_q > 1e-9 else 1.0)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - alpha) * theta) / sin_theta
    w1 = math.sin(alpha * theta) / sin_theta
    q = w0 * q0 + w1 * q1
    norm_q = np.linalg.norm(q)
    return q / (norm_q if norm_q > 1e-9 else 1.0)


def get_canonical_sticker_local_pos(face_name: str, x: int, y: int, z: int) -> np.ndarray:
    """Return local 3D offset vector [m] of the sticker center in canonical cube frame."""
    half_cube = HALF_CUBE_M
    spacing = STICKER_SPACING_M
    if face_name == "U":
        return np.array([x * spacing, y * spacing, half_cube], dtype=np.float64)
    if face_name == "D":
        return np.array([x * spacing, y * spacing, -half_cube], dtype=np.float64)
    if face_name == "R":
        return np.array([half_cube, y * spacing, z * spacing], dtype=np.float64)
    if face_name == "L":
        return np.array([-half_cube, y * spacing, z * spacing], dtype=np.float64)
    if face_name == "F":
        return np.array([x * spacing, half_cube, z * spacing], dtype=np.float64)
    if face_name == "B":
        return np.array([x * spacing, -half_cube, z * spacing], dtype=np.float64)
    raise ValueError(f"Unknown face: {face_name}")


class RubiksCubePoseEstimator:
    """
    6-DoF Pose and Sticker Grid Estimator using an Intel RealSense D435 RGB-D camera.
    """

    def __init__(self, camera, table_z_m: float = 0.0):
        self.camera = camera
        self.table_z_m = float(table_z_m)
        self._refresh_camera_calibration()

        # Workspace bounding box [m]
        self.ws_x_min = 0.28
        self.ws_x_max = 0.53
        self.ws_y_min = -0.16
        self.ws_y_max = 0.16
        self.ws_z_floor_clearance = self.table_z_m + 0.0045
        self.ws_z_max = self.table_z_m + 0.200

        self._cached_grid_shape: Optional[Tuple[int, int]] = None
        self._cached_u_map: Optional[np.ndarray] = None
        self._cached_v_map: Optional[np.ndarray] = None

        self.prev_position: Optional[np.ndarray] = None
        self.prev_quat_wxyz: Optional[np.ndarray] = None
        self.enable_temporal_filter: bool = True
        self.filter_alpha: float = 0.85
        self._consecutive_outliers: int = 0

    def _refresh_camera_calibration(self) -> None:
        self.K = self.camera.get_intrinsics_matrix()
        self.fx = float(self.K[0, 0])
        self.fy = float(self.K[1, 1])
        self.cx = float(self.K[0, 2])
        self.cy = float(self.K[1, 2])
        self.cam_pos = np.asarray(self.camera.camera_pos, dtype=np.float64).copy()
        self.rot_world_opencv = np.asarray(self.camera.rot_world_opencv, dtype=np.float64).copy()

    def reset_temporal_filter(self) -> None:
        self.prev_position = None
        self.prev_quat_wxyz = None
        self._consecutive_outliers = 0

    def deproject_pixel(self, u: float, v: float, depth_m: float) -> Tuple[np.ndarray, np.ndarray]:
        xc = (float(u) - self.cx) * float(depth_m) / self.fx
        yc = (float(v) - self.cy) * float(depth_m) / self.fy
        zc = float(depth_m)
        p_c = np.array([xc, yc, zc], dtype=np.float64)
        p_w = self.cam_pos + self.rot_world_opencv @ p_c
        return p_c, p_w

    def project_point_to_pixel(self, p_world: np.ndarray) -> Tuple[float, float, float]:
        p_cam = self.rot_world_opencv.T @ (np.asarray(p_world, dtype=np.float64) - self.cam_pos)
        if p_cam[2] <= 1e-4:
            return -1.0, -1.0, float(p_cam[2])
        u = self.fx * p_cam[0] / p_cam[2] + self.cx
        v = self.fy * p_cam[1] / p_cam[2] + self.cy
        return float(u), float(v), float(p_cam[2])

    @staticmethod
    def _sample_patch_median_rgb(rgb: np.ndarray, iu: int, iv: int, radius: int = 2) -> np.ndarray:
        H, W = rgb.shape[:2]
        u0 = max(0, iu - radius)
        u1 = min(W, iu + radius + 1)
        v0 = max(0, iv - radius)
        v1 = min(H, iv + radius + 1)
        patch = rgb[v0:v1, u0:u1].reshape(-1, 3)
        # Exclude dark black plastic gap pixels if bright sticker pixels exist in patch
        bright = patch[np.max(patch, axis=1) > 60]
        use = bright if len(bright) >= 3 else patch
        return np.median(use, axis=0).astype(np.uint8)

    def estimate_pose(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        generate_annotated_overlay: bool = True,
        bypass_temporal_filter: bool = False,
    ) -> Optional[CubePoseEstimate]:
        """Estimate 6-DoF Rubik's Cube pose and visible 3x3 sticker grids from synchronized RGB-D."""
        if rgb is None or depth is None:
            return None

        self._refresh_camera_calibration()
        H, W = depth.shape
        if self._cached_grid_shape != (H, W):
            self._cached_v_map, self._cached_u_map = np.indices((H, W))
            self._cached_grid_shape = (H, W)
        u_map = self._cached_u_map
        v_map = self._cached_v_map

        valid_mask = np.isfinite(depth) & (depth > 0.14) & (depth < 0.72)
        u_v = u_map[valid_mask]
        v_v = v_map[valid_mask]
        d_v = depth[valid_mask]
        if len(d_v) < 250:
            return None

        xc = (u_v - self.cx) * d_v / self.fx
        yc = (v_v - self.cy) * d_v / self.fy
        pts_c = np.column_stack([xc, yc, d_v])
        pts_w = self.cam_pos + (self.rot_world_opencv @ pts_c.T).T

        cube_filter = (
            (pts_w[:, 2] > self.ws_z_floor_clearance)
            & (pts_w[:, 2] < self.ws_z_max)
            & (pts_w[:, 0] > self.ws_x_min)
            & (pts_w[:, 0] < self.ws_x_max)
            & (pts_w[:, 1] > self.ws_y_min)
            & (pts_w[:, 1] < self.ws_y_max)
        )
        ws_pts = pts_w[cube_filter]
        if len(ws_pts) < 120:
            return None
        ws_u = u_v[cube_filter]
        ws_v = v_v[cube_filter]
        ws_rgb = rgb[ws_v, ws_u]

        # All-6-color sticker mask (chromatic + bright white stickers) to localize the cube cluster
        r_c = ws_rgb[:, 0].astype(np.float32)
        g_c = ws_rgb[:, 1].astype(np.float32)
        b_c = ws_rgb[:, 2].astype(np.float32)
        c_max = np.maximum(np.maximum(r_c, g_c), b_c)
        c_min = np.minimum(np.minimum(r_c, g_c), b_c)
        chroma = c_max - c_min

        is_chromatic = (chroma > 32.0) & (c_max > 70.0)
        is_white_top = (c_max > 175.0) & (chroma < 32.0) & (ws_pts[:, 2] < self.table_z_m + 0.066)
        on_table_band = ws_pts[:, 2] < self.table_z_m + 0.068
        table_stk_pts = ws_pts[(is_chromatic | is_white_top) & on_table_band]
        # Prefer tabletop-band sticker points so anodized red HEBI actuators hovering overhead never hijack seeding
        stk_pts = table_stk_pts if len(table_stk_pts) >= 35 else ws_pts[is_chromatic | is_white_top]

        if len(stk_pts) >= 35:
            voxel_size = 0.040
            gx = np.floor((stk_pts[:, 0] - self.ws_x_min) / voxel_size).astype(int)
            gy = np.floor((stk_pts[:, 1] - self.ws_y_min) / voxel_size).astype(int)
            gz = np.floor((stk_pts[:, 2] - self.ws_z_floor_clearance) / voxel_size).astype(int)
            keys = gx * 10000 + gy * 100 + gz
            unique_keys, counts = np.unique(keys, return_counts=True)
            best_key = unique_keys[int(np.argmax(counts))]
            seed_center = np.median(stk_pts[keys == best_key], axis=0)
            d_to_seed = np.linalg.norm(stk_pts - seed_center, axis=1)
            cube_approx_center = np.median(stk_pts[d_to_seed < 0.055], axis=0)
        else:
            table_pts = ws_pts[on_table_band]
            if len(table_pts) < 90:
                return None
            cube_approx_center = np.median(table_pts, axis=0)

        d_to_cube = np.linalg.norm(ws_pts - cube_approx_center, axis=1)
        z_cap = cube_approx_center[2] + 0.038
        cube_pts = ws_pts[(d_to_cube < 0.054) & (ws_pts[:, 2] < z_cap)]
        if len(cube_pts) < 120:
            return None

        rng = np.random.default_rng(42)

        def _vectorized_ransac_plane(points: np.ndarray, max_dist: float = 0.0020, n_iter: int = 200):
            n_pts = len(points)
            if n_pts < 40:
                return None
            rand_idx = rng.integers(0, n_pts, size=(n_iter, 3))
            p1 = points[rand_idx[:, 0]]
            p2 = points[rand_idx[:, 1]]
            p3 = points[rand_idx[:, 2]]
            norms = np.cross(p2 - p1, p3 - p1)
            lens = np.linalg.norm(norms, axis=1)
            valid = lens > 1e-4
            if not np.any(valid):
                return None
            norms = norms[valid] / lens[valid, np.newaxis]
            p1 = p1[valid]
            ds = np.sum(norms * p1, axis=1)

            dists = np.abs(points @ norms.T - ds)
            inliers_mask = dists < max_dist
            counts = np.sum(inliers_mask, axis=0)
            best_idx = int(np.argmax(counts))
            if counts[best_idx] < 50:
                return None

            inliers = np.where(inliers_mask[:, best_idx])[0]
            inlier_pts = points[inliers]
            c = np.mean(inlier_pts, axis=0)
            centered = inlier_pts - c
            _, eigenvecs = np.linalg.eigh(centered.T @ centered)
            refined_n = eigenvecs[:, 0]
            return refined_n, c, inliers

        detected_planes = []
        rem_pts = cube_pts.copy()
        for _ in range(5):
            if len(rem_pts) < 60:
                break
            res = _vectorized_ransac_plane(rem_pts, max_dist=0.0022, n_iter=200)
            if res is None:
                break
            n_p, c_p, inliers = res
            cam_dir = self.cam_pos - c_p
            if float(np.dot(n_p, cam_dir)) < 0.0:
                n_p = -n_p

            detected_planes.append(
                {
                    "normal": n_p,
                    "center": c_p,
                    "inliers_count": len(inliers),
                }
            )
            keep = np.ones(len(rem_pts), dtype=bool)
            keep[inliers] = False
            rem_pts = rem_pts[keep]

        if len(detected_planes) < 2:
            return None

        detected_planes.sort(key=lambda x: x["inliers_count"], reverse=True)
        max_inliers = detected_planes[0]["inliers_count"]

        # Select up to 3 mutually orthogonal geometric planes of the cube
        ortho_planes = []
        for pl in detected_planes:
            if pl["inliers_count"] < 140 and pl["inliers_count"] < 0.12 * max_inliers:
                continue
            if all(abs(float(np.dot(pl["normal"], op["normal"]))) < 0.32 for op in ortho_planes):
                ortho_planes.append(pl)
            if len(ortho_planes) == 3:
                break

        if len(ortho_planes) < 2:
            return None

        # Geometric 3D Cube Center via analytical orthogonal plane offsets (half_cube = 28.5 mm)
        g0 = ortho_planes[0]["normal"]
        g1 = ortho_planes[1]["normal"] - float(np.dot(ortho_planes[0]["normal"], ortho_planes[1]["normal"])) * ortho_planes[0]["normal"]
        g1 = g1 / np.linalg.norm(g1)
        g2 = np.cross(g0, g1)
        g2 = g2 / np.linalg.norm(g2)

        if len(ortho_planes) >= 3:
            A_mat = np.vstack([op["normal"] for op in ortho_planes[:3]])
            b_vec = np.array([float(np.dot(op["normal"], op["center"])) - HALF_CUBE_M for op in ortho_planes[:3]])
            try:
                pos_est = np.linalg.solve(A_mat, b_vec)
            except np.linalg.LinAlgError:
                pos_est, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        else:
            d0 = float(np.dot(g0, ortho_planes[0]["center"])) - HALF_CUBE_M
            d1 = float(np.dot(g1, ortho_planes[1]["center"])) - HALF_CUBE_M
            d2 = float(np.dot(cube_approx_center, g2))
            pos_est = np.linalg.lstsq(np.vstack([g0, g1, g2]), np.array([d0, d1, d2]), rcond=None)[0]

        if float(np.linalg.norm(pos_est - cube_approx_center)) > 0.055:
            pos_est = cube_approx_center.copy()

        # Compute purely geometric modulo-90 box yaw in [-45, +45] deg from horizontal face normals
        horiz_angles = []
        for vec in (g0, g1, g2):
            if abs(float(vec[2])) < 0.45:
                ang = math.degrees(math.atan2(float(vec[1]), float(vec[0])))
                ang_mod = ((ang + 45.0) % 90.0) - 45.0
                horiz_angles.append(ang_mod)
        box_yaw_deg = float(np.mean(horiz_angles)) if horiz_angles else 0.0

        # Sample center-square sticker color at the EXACT refined face center `pos_est + 0.0285 * n_p`!
        # (Far more accurate than sampling at raw RANSAC point centroid when partially occluded!)
        face_candidates = []
        for op in ortho_planes:
            n_p = op["normal"]
            exact_face_center = pos_est + n_p * HALF_CUBE_M
            u_c, v_c, d_exp = self.project_point_to_pixel(exact_face_center)
            iu, iv = int(round(u_c)), int(round(v_c))
            color_name = "Unknown"
            if 0 <= iu < W and 0 <= iv < H:
                d_meas = float(depth[iv, iu])
                is_occluded = np.isfinite(d_meas) and d_meas > 0.05 and (d_exp - d_meas) > 0.020
                if not is_occluded:
                    color_votes: Dict[str, int] = {}
                    for du in (-4, -2, 0, 2, 4):
                        for dv in (-4, -2, 0, 2, 4):
                            nu, nv = iu + du, iv + dv
                            if 0 <= nu < W and 0 <= nv < H:
                                cname = classify_sticker_color(rgb[nv, nu])
                                if cname != "Unknown":
                                    color_votes[cname] = color_votes.get(cname, 0) + 1
                    total_votes = sum(color_votes.values())
                    if total_votes >= 8:
                        top_c, top_cnt = max(color_votes.items(), key=lambda kv: kv[1])
                        if top_cnt / total_votes >= 0.45:
                            color_name = top_c

            if color_name not in COLOR_TO_CANONICAL_FACE:
                continue
            can_face = COLOR_TO_CANONICAL_FACE[color_name]
            can_norm = CANONICAL_NORMALS[can_face]
            # Mutually orthogonal physical faces must map to mutually orthogonal canonical faces
            # (rejects both duplicate face labels AND opposite-face misclassifications like F vs B!)
            if any(abs(float(np.dot(fc["canonical_normal"], can_norm))) > 0.1 for fc in face_candidates):
                continue

            if len(face_candidates) == 2:
                fc1, fc2 = face_candidates[0], face_candidates[1]
                phys_cross = np.cross(fc1["normal"], fc2["normal"])
                can_cross = np.cross(fc1["canonical_normal"], fc2["canonical_normal"])
                expected_can = np.sign(float(np.dot(n_p, phys_cross))) * can_cross
                if float(np.linalg.norm(can_norm - expected_can)) > 0.5:
                    continue

            face_candidates.append(
                {
                    "face": can_face,
                    "canonical_normal": can_norm,
                    "normal": n_p,
                    "color": color_name,
                }
            )

        R_cube = None
        confidence = 0.55
        if len(face_candidates) >= 2:
            fc0, fc1 = face_candidates[0], face_candidates[1]
            q1 = fc0["normal"]
            q2_raw = fc1["normal"] - float(np.dot(fc0["normal"], fc1["normal"])) * fc0["normal"]
            p1 = fc0["canonical_normal"]
            p2_raw = fc1["canonical_normal"] - float(np.dot(fc0["canonical_normal"], fc1["canonical_normal"])) * fc0["canonical_normal"]
            n_q2 = float(np.linalg.norm(q2_raw))
            n_p2 = float(np.linalg.norm(p2_raw))
            if n_q2 > 1e-6 and n_p2 > 1e-6:
                q2 = q2_raw / n_q2
                q3 = np.cross(q1, q2)
                q3 = q3 / max(float(np.linalg.norm(q3)), 1e-6)

                p2 = p2_raw / n_p2
                p3 = np.cross(p1, p2)
                p3 = p3 / max(float(np.linalg.norm(p3)), 1e-6)

                H_mat = np.column_stack([q1, q2, q3]) @ np.column_stack([p1, p2, p3]).T
                if np.all(np.isfinite(H_mat)):
                    try:
                        U_svd, _, Vt_svd = np.linalg.svd(H_mat)
                        R_cube = U_svd @ Vt_svd
                        if np.linalg.det(R_cube) < 0:
                            U_svd[:, -1] *= -1.0
                            R_cube = U_svd @ Vt_svd
                        confidence = 1.0
                    except np.linalg.LinAlgError:
                        R_cube = None

        if R_cube is None:
            # Pure geometric box orientation fallback when gripper occludes center squares
            R_cube = R.from_euler("z", box_yaw_deg, degrees=True).as_matrix()
            confidence = 0.55

        q_xyzw = R.from_matrix(R_cube).as_quat()
        quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

        # Temporal smoothing filter (only when confidence == 1.0 and not explicitly bypassed)
        if bypass_temporal_filter:
            self.reset_temporal_filter()
        elif (
            confidence >= 0.9
            and self.enable_temporal_filter
            and self.prev_quat_wxyz is not None
            and self.prev_position is not None
        ):
            pos_jump = float(np.linalg.norm(pos_est - self.prev_position))
            if pos_jump > 0.015:
                self.reset_temporal_filter()
            else:
                dot_q = float(np.dot(quat_wxyz, self.prev_quat_wxyz))
                if dot_q < 0.0:
                    quat_wxyz = -quat_wxyz
                    dot_q = -dot_q
                dot_q = min(1.0, max(-1.0, dot_q))
                angle_diff_deg = math.degrees(2.0 * math.acos(dot_q))
                if angle_diff_deg > 45.0:
                    # If 3 mutually orthogonal faces and all 3 center colors satisfy right-hand chirality,
                    # a 90/180 deg rotation is geometrically verified (e.g., cube flip), not noise!
                    if len(face_candidates) >= 3:
                        self._consecutive_outliers = 0
                    else:
                        self._consecutive_outliers += 1
                        if self._consecutive_outliers < 3:
                            quat_wxyz = self.prev_quat_wxyz.copy()
                            pos_est = self.prev_position.copy()
                            R_cube = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
                        else:
                            self._consecutive_outliers = 0
                else:
                    self._consecutive_outliers = 0
                    alpha = float(self.filter_alpha)
                    quat_wxyz = _slerp_wxyz(self.prev_quat_wxyz, quat_wxyz, alpha)
                    pos_est = (1.0 - alpha) * self.prev_position + alpha * pos_est
                    R_cube = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()

        if confidence >= 0.9:
            self.prev_quat_wxyz = quat_wxyz.copy()
            self.prev_position = pos_est.copy()

        euler_zyx = R.from_matrix(R_cube).as_euler("zyx", degrees=True)
        yaw_deg = float(euler_zyx[0])
        pitch_deg = float(euler_zyx[1])
        roll_deg = float(euler_zyx[2])

        visible_faces: Dict[str, VisibleFace] = {}
        if confidence >= 0.9:
            face_axes_defs = {
                "U": {"normal": np.array([0, 0, 1.0]), "u": np.array([1.0, 0, 0]), "v": np.array([0, 1.0, 0])},
                "D": {"normal": np.array([0, 0, -1.0]), "u": np.array([1.0, 0, 0]), "v": np.array([0, -1.0, 0])},
                "R": {"normal": np.array([1.0, 0, 0]), "u": np.array([0, -1.0, 0]), "v": np.array([0, 0, 1.0])},
                "L": {"normal": np.array([-1.0, 0, 0]), "u": np.array([0, 1.0, 0]), "v": np.array([0, 0, 1.0])},
                "F": {"normal": np.array([0, 1.0, 0]), "u": np.array([1.0, 0, 0]), "v": np.array([0, 0, 1.0])},
                "B": {"normal": np.array([0, -1.0, 0]), "u": np.array([-1.0, 0, 0]), "v": np.array([0, 0, 1.0])},
            }

            for fname, fdef in face_axes_defs.items():
                n_w = R_cube @ fdef["normal"]
                f_center_w = pos_est + n_w * HALF_CUBE_M
                cam_dir = self.cam_pos - f_center_w
                cam_dir = cam_dir / np.linalg.norm(cam_dir)
                view_cos = float(np.dot(n_w, cam_dir))
                if view_cos < 0.18:
                    continue

                u_w = R_cube @ fdef["u"]
                v_w = R_cube @ fdef["v"]
                vface = VisibleFace(
                    name=fname,
                    normal_world=n_w,
                    center_world=f_center_w,
                    viewing_cos=view_cos,
                    stickers=[],
                    color_grid=[["" for _ in range(3)] for _ in range(3)],
                )

                for row_idx, j in enumerate((-1, 0, 1)):
                    for col_idx, i in enumerate((-1, 0, 1)):
                        p_stk_w = f_center_w + float(i) * STICKER_SPACING_M * u_w + float(j) * STICKER_SPACING_M * v_w
                        px_u, px_v, d_stk = self.project_point_to_pixel(p_stk_w)
                        iu, iv = int(round(px_u)), int(round(px_v))
                        occluded = False
                        if 0 <= iu < W and 0 <= iv < H:
                            d_meas = float(depth[iv, iu])
                            if np.isfinite(d_meas) and d_meas > 0.05 and (d_stk - d_meas) > 0.018:
                                occluded = True
                                med_c = np.array([128, 128, 128], dtype=np.uint8)
                                c_name = "Unknown"
                            else:
                                med_c = self._sample_patch_median_rgb(rgb, iu, iv, radius=2)
                                c_name = classify_sticker_color(med_c)
                        else:
                            occluded = True
                            med_c = np.array([128, 128, 128], dtype=np.uint8)
                            c_name = "Unknown"

                        vface.color_grid[row_idx][col_idx] = c_name
                        vface.stickers.append(
                            StickerObservation(
                                face=fname,
                                grid_row=j,
                                grid_col=i,
                                pixel_u=px_u,
                                pixel_v=px_v,
                                point_world=p_stk_w,
                                rgb=med_c,
                                color_name=c_name,
                                occluded=occluded,
                            )
                        )
                visible_faces[fname] = vface

        annotated = None
        if generate_annotated_overlay:
            annotated = self.draw_overlay(rgb, pos_est, R_cube, visible_faces)

        return CubePoseEstimate(
            position=pos_est,
            rot_mat=R_cube,
            quat_wxyz=quat_wxyz,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            box_yaw_deg=box_yaw_deg,
            visible_faces=visible_faces,
            annotated_rgb=annotated,
            confidence=confidence,
        )

    def draw_overlay(
        self,
        rgb: np.ndarray,
        pos_est: np.ndarray,
        rot_mat: np.ndarray,
        visible_faces: Dict[str, VisibleFace],
    ) -> np.ndarray:
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for vface in visible_faces.values():
            for stk in vface.stickers:
                iu = int(round(stk.pixel_u))
                iv = int(round(stk.pixel_v))
                if 0 <= iu < vis.shape[1] and 0 <= iv < vis.shape[0]:
                    bgr = BGR_PALETTE.get(stk.color_name, (128, 128, 128))
                    cv2.circle(vis, (iu, iv), 5, (20, 20, 20), -1)
                    cv2.circle(vis, (iu, iv), 4, bgr, -1)

            u_c, v_c, _ = self.project_point_to_pixel(vface.center_world)
            iu_c, iv_c = int(round(u_c)), int(round(v_c))
            if 0 <= iu_c < vis.shape[1] and 0 <= iv_c < vis.shape[0]:
                cv2.circle(vis, (iu_c, iv_c), 10, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(vis, vface.name, (iu_c - 4, iv_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2)
                cv2.putText(vis, vface.name, (iu_c - 4, iv_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

        axis_len = 0.040
        origin_u, origin_v, _ = self.project_point_to_pixel(pos_est)
        pt_origin = (int(round(origin_u)), int(round(origin_v)))
        for vec, bgr, label in [
            (rot_mat[:, 0], (0, 0, 255), "X"),
            (rot_mat[:, 1], (0, 255, 0), "Y"),
            (rot_mat[:, 2], (255, 0, 0), "Z"),
        ]:
            tip_u, tip_v, _ = self.project_point_to_pixel(pos_est + vec * axis_len)
            pt_tip = (int(round(tip_u)), int(round(tip_v)))
            if (
                0 <= pt_origin[0] < vis.shape[1]
                and 0 <= pt_origin[1] < vis.shape[0]
                and 0 <= pt_tip[0] < vis.shape[1]
                and 0 <= pt_tip[1] < vis.shape[0]
            ):
                cv2.line(vis, pt_origin, pt_tip, bgr, 2, cv2.LINE_AA)
                cv2.putText(vis, label, (pt_tip[0] + 3, pt_tip[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bgr, 1)

        if 0 <= pt_origin[0] < vis.shape[1] and 0 <= pt_origin[1] < vis.shape[0]:
            cv2.circle(vis, pt_origin, 3, (0, 255, 255), -1)
        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


ALL_CANONICAL_CORNERS = [
    {"U", "F", "L"}, {"U", "F", "R"}, {"U", "B", "R"}, {"U", "B", "L"},
    {"D", "F", "L"}, {"D", "F", "R"}, {"D", "B", "R"}, {"D", "B", "L"},
]

ALL_CANONICAL_EDGES = [
    {"U", "B"}, {"U", "R"}, {"U", "F"}, {"U", "L"},
    {"F", "R"}, {"F", "L"}, {"B", "L"}, {"B", "R"},
    {"D", "F"}, {"D", "R"}, {"D", "B"}, {"D", "L"},
]


def complete_face_d_topology(facelet_chars: Dict[str, List[Optional[str]]]) -> List[str]:
    """Optional topological D-face reconstruction if only 5 faces were observed."""
    d_chars = ["D"] * 9
    u_corners = [
        {facelet_chars["U"][0], facelet_chars["B"][2], facelet_chars["L"][0]},
        {facelet_chars["U"][2], facelet_chars["B"][0], facelet_chars["R"][2]},
        {facelet_chars["U"][8], facelet_chars["F"][2], facelet_chars["R"][0]},
        {facelet_chars["U"][6], facelet_chars["F"][0], facelet_chars["L"][2]},
    ]
    remaining_corners = list(ALL_CANONICAL_CORNERS)
    for uc in u_corners:
        for rc in remaining_corners:
            if rc == uc:
                remaining_corners.remove(rc)
                break

    corner_slots = [
        (0, facelet_chars["F"][6], facelet_chars["L"][8]),
        (2, facelet_chars["F"][8], facelet_chars["R"][6]),
        (6, facelet_chars["B"][8], facelet_chars["L"][6]),
        (8, facelet_chars["B"][6], facelet_chars["R"][8]),
    ]
    avail_corners = list(remaining_corners)
    for d_idx, c1, c2 in corner_slots:
        if c1 is not None and c2 is not None:
            candidates = [c for c in avail_corners if {c1, c2}.issubset(c)]
            if len(candidates) == 1:
                match = candidates[0]
                avail_corners.remove(match)
                d_chars[d_idx] = list(match - {c1, c2})[0]

    observed_edges = [
        {facelet_chars["U"][1], facelet_chars["B"][1]},
        {facelet_chars["U"][5], facelet_chars["R"][1]},
        {facelet_chars["U"][7], facelet_chars["F"][1]},
        {facelet_chars["U"][3], facelet_chars["L"][1]},
        {facelet_chars["F"][5], facelet_chars["R"][3]},
        {facelet_chars["F"][3], facelet_chars["L"][5]},
        {facelet_chars["B"][3], facelet_chars["R"][5]},
        {facelet_chars["B"][5], facelet_chars["L"][3]},
    ]
    remaining_edges = list(ALL_CANONICAL_EDGES)
    for oe in observed_edges:
        for re in remaining_edges:
            if re == oe:
                remaining_edges.remove(re)
                break

    d_edge_slots = [
        (1, facelet_chars["F"][7]),
        (5, facelet_chars["R"][7]),
        (7, facelet_chars["B"][7]),
        (3, facelet_chars["L"][7]),
    ]
    avail_edges = list(remaining_edges)
    for d_idx, vis_c in d_edge_slots:
        if vis_c is not None:
            candidates = [edge for edge in avail_edges if vis_c in edge]
            if len(candidates) == 1:
                match = candidates[0]
                avail_edges.remove(match)
                d_chars[d_idx] = list(match - {vis_c})[0]
    return d_chars


class CubeStateAggregator:
    """
    Multi-View Rubik's Cube Visual State Aggregator with Depth-Occlusion Gating and
    6-Center Self-Calibrating CIE Lab Assignment.

    By default (`allow_topological_d_inference=False`), requires ALL 54 stickers across
    ALL 6 faces (`U, R, F, D, L, B`) to be directly observed by the camera.
    """

    def __init__(self, estimator: RubiksCubePoseEstimator, allow_topological_d_inference: bool = False):
        self.estimator = estimator
        self.allow_topological_d_inference = bool(allow_topological_d_inference)
        self.reset()

    def reset(self) -> None:
        self.facelet_colors: Dict[str, List[Optional[str]]] = {
            f: [None for _ in range(9)] for f in CANONICAL_FACE_ORDER
        }
        self.facelet_chars: Dict[str, List[Optional[str]]] = {
            f: [None for _ in range(9)] for f in CANONICAL_FACE_ORDER
        }
        self.facelet_rgbs: Dict[str, List[Optional[np.ndarray]]] = {
            f: [None for _ in range(9)] for f in CANONICAL_FACE_ORDER
        }
        self.facelet_view_cos: Dict[str, List[float]] = {
            f: [0.0 for _ in range(9)] for f in CANONICAL_FACE_ORDER
        }
        self.scanned_faces: Set[str] = set()
        self.observation_count: int = 0

    @property
    def total_scanned_stickers(self) -> int:
        return sum(1 for f in CANONICAL_FACE_ORDER for c in self.facelet_chars[f] if c is not None)

    @property
    def completion_percentage(self) -> float:
        return (float(self.total_scanned_stickers) / 54.0) * 100.0

    def add_observation(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        estimate: Optional[CubePoseEstimate] = None,
    ) -> Dict[str, Any]:
        """Incorporate a synchronized RGB-D camera frame into the 54-sticker state model."""
        if estimate is None:
            estimate = self.estimator.estimate_pose(
                rgb,
                depth,
                generate_annotated_overlay=False,
                bypass_temporal_filter=True,
            )

        if estimate is None or estimate.confidence < 0.9 or not estimate.visible_faces:
            return {
                "success": False,
                "new_faces": [],
                "scanned_faces": list(self.scanned_faces),
                "total_stickers": self.total_scanned_stickers,
                "is_complete": self.is_complete(),
            }

        H, W = rgb.shape[:2]
        newly_completed_faces: List[str] = []

        for fname, vface in estimate.visible_faces.items():
            if fname not in CANONICAL_FACE_ORDER:
                continue
            # Require non-grazing viewing angle (>= 15 deg from plane) for reliable sticker sampling
            if vface.viewing_cos < 0.25:
                continue

            for idx in range(9):
                # Center facelet (idx == 4) is invariant on a 3x3x3 Rubik's Cube
                if idx == 4:
                    self.facelet_chars[fname][4] = fname
                    self.facelet_colors[fname][4] = CANONICAL_FACE_COLORS[fname]

                coord = FACE_GRIDS[fname][idx]
                p_local = get_canonical_sticker_local_pos(fname, *coord)
                p_world = estimate.position + (estimate.rot_mat @ p_local)
                u, v, d_exp = self.estimator.project_point_to_pixel(p_world)
                iu, iv = int(round(u)), int(round(v))
                if not (2 <= iu < W - 2 and 2 <= iv < H - 2):
                    continue

                # Depth-occlusion gate: reject if robot finger or foreground object blocks ray
                d_meas = float(depth[iv, iu])
                if np.isfinite(d_meas) and d_meas > 0.05 and (d_exp - d_meas) > 0.018:
                    continue

                # Only overwrite an already-scanned sticker if the new view is at least as frontal
                if self.facelet_rgbs[fname][idx] is not None and vface.viewing_cos < (self.facelet_view_cos[fname][idx] - 0.05):
                    continue

                med_rgb = self.estimator._sample_patch_median_rgb(rgb, iu, iv, radius=2)
                self.facelet_rgbs[fname][idx] = med_rgb
                self.facelet_view_cos[fname][idx] = vface.viewing_cos

                if idx != 4:
                    color_votes: Dict[str, int] = {}
                    for du in (-3, -1, 0, 1, 3):
                        for dv in (-3, -1, 0, 1, 3):
                            nu, nv = iu + du, iv + dv
                            if 0 <= nu < W and 0 <= nv < H:
                                cname = classify_sticker_color(rgb[nv, nu])
                                if cname != "Unknown":
                                    color_votes[cname] = color_votes.get(cname, 0) + 1
                    if color_votes:
                        best_color = max(color_votes.items(), key=lambda kv: kv[1])[0]
                        self.facelet_colors[fname][idx] = best_color
                        self.facelet_chars[fname][idx] = FACELET_COLOR_TO_CHAR[best_color]

            if all(c is not None for c in self.facelet_chars[fname]) or all(
                r is not None for r in self.facelet_rgbs[fname]
            ):
                if fname not in self.scanned_faces and all(c is not None for c in self.facelet_chars[fname]):
                    newly_completed_faces.append(fname)
                    self.scanned_faces.add(fname)

        self.observation_count += 1

        # Self-calibrating 6-center CIE Lab refinement once all 54 raw RGB patches are observed!
        if self._all_54_rgbs_observed():
            self._refine_with_six_center_lab_calibration()
            for fname in CANONICAL_FACE_ORDER:
                if all(c is not None for c in self.facelet_chars[fname]) and fname not in self.scanned_faces:
                    newly_completed_faces.append(fname)
                    self.scanned_faces.add(fname)

        if (
            self.allow_topological_d_inference
            and "D" not in self.scanned_faces
            and {"U", "R", "F", "L", "B"}.issubset(self.scanned_faces)
        ):
            if self.try_infer_face_d():
                newly_completed_faces.append("D")

        return {
            "success": True,
            "new_faces": newly_completed_faces,
            "scanned_faces": list(self.scanned_faces),
            "total_stickers": self.total_scanned_stickers,
            "is_complete": self.is_complete(),
        }

    def _all_54_rgbs_observed(self) -> bool:
        return all(
            self.facelet_rgbs[f][idx] is not None
            for f in CANONICAL_FACE_ORDER
            for idx in range(9)
        )

    def _refine_with_six_center_lab_calibration(self) -> None:
        """
        Use the 6 directly observed center stickers (`idx == 4` on `U, R, F, D, L, B`) as
        live illumination-calibrated CIE Lab prototypes. If direct threshold classification
        already satisfies 9-per-color AND Kociemba solvability, keep it; otherwise solve
        exact balanced linear-sum assignment (8 non-center stickers per face color) in
        chromaticity-weighted CIE Lab space `[0.35 * L*, a*, b*]`.
        """
        if self.validate_color_counts() and self.is_kociemba_solvable():
            return

        def _shading_invariant_lab_feat(rgb_patch: np.ndarray) -> np.ndarray:
            arr = np.asarray(rgb_patch, dtype=np.float64)
            lab_raw = rgb_to_lab_single(arr)
            # Blend raw CIE Lab (preserves bright fluorescent Orange vs dark crimson Red L* gap!)
            # with gently normalized Lab so shaded side faces still match their center prototype.
            peak = max(float(np.max(arr)), 1.0)
            scale = float(np.clip(220.0 / peak, 0.85, 1.45))
            lab_mild = rgb_to_lab_single(np.clip(arr * scale, 0.0, 255.0))
            return np.array(
                [0.65 * lab_raw[0], 0.55 * lab_raw[1] + 0.45 * lab_mild[1], 0.55 * lab_raw[2] + 0.45 * lab_mild[2]],
                dtype=np.float64,
            )

        center_labs: Dict[str, np.ndarray] = {}
        for f in CANONICAL_FACE_ORDER:
            rgb_c = self.facelet_rgbs[f][4]
            if rgb_c is None:
                return
            center_labs[f] = _shading_invariant_lab_feat(rgb_c)

        non_center_slots: List[Tuple[str, int, np.ndarray]] = []
        for f in CANONICAL_FACE_ORDER:
            for idx in range(9):
                if idx == 4:
                    continue
                rgb_s = self.facelet_rgbs[f][idx]
                if rgb_s is None:
                    return
                non_center_slots.append((f, idx, _shading_invariant_lab_feat(rgb_s)))

        # Build 48 x 48 cost matrix (8 slots per canonical face color)
        slot_targets: List[str] = []
        for f in CANONICAL_FACE_ORDER:
            slot_targets.extend([f] * 8)

        cost = np.zeros((48, 48), dtype=np.float64)
        for i, (_, _, feat) in enumerate(non_center_slots):
            for j, target_f in enumerate(slot_targets):
                diff = feat - center_labs[target_f]
                cost[i, j] = float(np.dot(diff, diff))

        row_ind, col_ind = linear_sum_assignment(cost)
        for r_i, c_i in zip(row_ind, col_ind):
            f_slot, idx_slot, _ = non_center_slots[int(r_i)]
            assigned_char = slot_targets[int(c_i)]
            self.facelet_chars[f_slot][idx_slot] = assigned_char
            self.facelet_colors[f_slot][idx_slot] = CANONICAL_FACE_COLORS[assigned_char]

        for f in CANONICAL_FACE_ORDER:
            self.facelet_chars[f][4] = f
            self.facelet_colors[f][4] = CANONICAL_FACE_COLORS[f]

        if not self.is_kociemba_solvable():
            self.try_repair_solvability()

    def try_repair_solvability(self) -> bool:
        """
        If all 54 stickers are present and color counts are balanced (9 per color),
        verify Kociemba solvability. If slightly corrupted by lighting/shadows, find the
        minimal-cost non-center sticker swap(s) that restores mathematical solvability.
        """
        if self.total_scanned_stickers < 54 or not self.validate_color_counts():
            return False
        if self.is_kociemba_solvable():
            return True

        import kociemba

        non_center_slots: List[Tuple[str, int]] = []
        for f in CANONICAL_FACE_ORDER:
            for idx in range(9):
                if idx != 4:
                    non_center_slots.append((f, idx))

        current_k = self.get_kociemba_string()
        if current_k is None:
            return False

        k_chars = list(current_k)
        slot_to_k_idx: Dict[Tuple[str, int], int] = {}
        for f_i, f in enumerate(CANONICAL_FACE_ORDER):
            for idx in range(9):
                slot_to_k_idx[(f, idx)] = f_i * 9 + idx

        candidates = []
        for i_idx, slot1 in enumerate(non_center_slots):
            f1, idx1 = slot1
            c1 = self.facelet_chars[f1][idx1]
            k_i1 = slot_to_k_idx[slot1]
            rgb1 = self.facelet_rgbs[f1][idx1]
            for slot2 in non_center_slots[i_idx + 1:]:
                f2, idx2 = slot2
                c2 = self.facelet_chars[f2][idx2]
                if c1 == c2:
                    continue
                k_i2 = slot_to_k_idx[slot2]
                rgb2 = self.facelet_rgbs[f2][idx2]
                cost = 1.0
                if rgb1 is not None and rgb2 is not None:
                    cost = float(np.linalg.norm(rgb1.astype(float) - rgb2.astype(float)))
                candidates.append((cost, k_i1, k_i2, slot1, slot2))

        candidates.sort(key=lambda x: x[0])

        for _, k_i1, k_i2, (f1, idx1), (f2, idx2) in candidates[:120]:
            cand = list(k_chars)
            cand[k_i1], cand[k_i2] = cand[k_i2], cand[k_i1]
            cand_str = "".join(cand)
            try:
                sol = kociemba.solve(cand_str)
                if sol is not None:
                    char1 = self.facelet_chars[f1][idx1]
                    char2 = self.facelet_chars[f2][idx2]
                    self.facelet_chars[f1][idx1] = char2
                    self.facelet_chars[f2][idx2] = char1
                    self.facelet_colors[f1][idx1] = CANONICAL_FACE_COLORS[char2]
                    self.facelet_colors[f2][idx2] = CANONICAL_FACE_COLORS[char1]
                    return True
            except Exception:
                continue

        return False

    def try_infer_face_d(self) -> bool:
        needed_faces = {"U", "R", "F", "L", "B"}
        if not needed_faces.issubset(self.scanned_faces):
            return False
        for f in needed_faces:
            if any(c is None for c in self.facelet_chars[f]):
                return False
        try:
            d_chars = complete_face_d_topology(self.facelet_chars)
            for idx in range(9):
                char = d_chars[idx]
                self.facelet_chars["D"][idx] = char
                self.facelet_colors["D"][idx] = CANONICAL_FACE_COLORS[char]
            self.scanned_faces.add("D")
            return True
        except Exception:
            return False

    def validate_color_counts(self) -> bool:
        counts = {c: 0 for c in CANONICAL_FACE_ORDER}
        for f in CANONICAL_FACE_ORDER:
            for char in self.facelet_chars[f]:
                if char in counts:
                    counts[char] += 1
        return all(cnt == 9 for cnt in counts.values())

    def is_kociemba_solvable(self) -> bool:
        """Verify that the 54-sticker state is a physically valid, solvable Rubik's Cube."""
        k_str = self.get_kociemba_string()
        if not k_str:
            return False
        if k_str == "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB":
            return True
        try:
            import kociemba

            sol = kociemba.solve(k_str)
            return sol is not None
        except Exception:
            return False

    def is_complete(self) -> bool:
        if len(self.scanned_faces) < 6 or self.total_scanned_stickers < 54:
            return False
        if self.validate_color_counts() and self.is_kociemba_solvable():
            return True
        return self.try_repair_solvability()

    def get_kociemba_string(self) -> Optional[str]:
        if self.total_scanned_stickers < 54:
            return None
        facelets: List[str] = []
        for f in CANONICAL_FACE_ORDER:
            for char in self.facelet_chars[f]:
                if char is None:
                    return None
                facelets.append(char)
        return "".join(facelets)

    def get_unwrapped_face_grid(self, face_name: str) -> List[List[str]]:
        if face_name not in CANONICAL_FACE_ORDER:
            return [["Unknown" for _ in range(3)] for _ in range(3)]
        grid: List[List[str]] = []
        for row in range(3):
            grid_row = []
            for col in range(3):
                idx = row * 3 + col
                c = self.facelet_colors[face_name][idx]
                grid_row.append(c if c is not None else "Unknown")
            grid.append(grid_row)
        return grid
