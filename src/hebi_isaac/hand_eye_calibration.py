"""
Robust Eye-to-Hand (Stationary RealSense Camera <-> HEBI Arm <-> Front Table) Calibration.

Workflow (zero tape-measure guesswork):
  1. Attach a printed `DICT_4X4_50` ArUco marker (default ID 1, 35 mm with white border)
     flat onto one face of the held Rubik's cube (or rigidly onto the gripper).
  2. Move the arm through ~10-15 diverse poses (varying pitch, roll, yaw, and XYZ) in
     gravity-compensated `REAL_TO_SIM` (Teach) mode while the gripper holds the cube rigidly,
     auto-capturing multi-frame-averaged samples whenever the arm pauses still.
  3. Solve `T_base_cam` (stationary camera pose in robot base frame) by evaluating OpenCV's
     `cv2.calibrateHandEye` across multiple solvers (`PARK`, `HORAUD`, `TSAI`, `DANIILIDIS`),
     rejecting outlier poses, and refining `(T_base_cam, T_ee_marker)` via nonlinear
     Levenberg-Marquardt (`scipy.optimize.least_squares` with `soft_l1`) directly against
     subpixel 2D marker corner reprojections.
  4. Place a tabletop ArUco marker (default ID 0, 50 mm) flat ANYWHERE on the front table
     inside the camera view (or use RealSense depth plane RANSAC fallback) to measure the
     exact table height `Z_table_in_base`, automatically computing:
       - `robot.base_offset_xyz = [0.0, 0.0, -Z_table_in_base]` (keeping `table_surface_z_m = 0.0`)
       - `camera.real_extrinsics_T_world_cam = T_world_base @ T_base_cam`

All `SOLVEPNP_IPPE_SQUARE` calls strictly pass canonical marker-centered `Z=0` corners
`([-h,+h,0], [+h,+h,0], [+h,-h,0], [-h,-h,0])` with `cv2.aruco.CORNER_REFINE_SUBPIX`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


# ---------------------------------------------------------------------------
# SE(3) & SO(3) Helpers
# ---------------------------------------------------------------------------
def invert_se3(T: np.ndarray) -> np.ndarray:
    """Fast exact inverse of a 4x4 rigid transform."""
    T = np.asarray(T, dtype=np.float64)
    R_inv = T[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R_inv
    out[:3, 3] = -(R_inv @ T[:3, 3])
    return out


def make_se3(rot_mat: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rot_mat, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angular distance [deg] between two 3x3 rotation matrices."""
    dR = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    cos_val = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def mean_rotation_svd(rot_mats: Sequence[np.ndarray]) -> np.ndarray:
    """Chordal L2 mean on SO(3) via SVD projection."""
    M = np.zeros((3, 3), dtype=np.float64)
    for Rm in rot_mats:
        M += np.asarray(Rm, dtype=np.float64)
    U, _, Vt = np.linalg.svd(M)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0.0:
        U[:, -1] *= -1.0
        R_mean = U @ Vt
    return R_mean


def canonical_square_corners(marker_size_m: float) -> np.ndarray:
    """Canonical marker-centered Z=0 square corners required by SOLVEPNP_IPPE_SQUARE."""
    h = float(marker_size_m) * 0.5
    return np.array(
        [
            [-h, +h, 0.0],
            [+h, +h, 0.0],
            [+h, -h, 0.0],
            [-h, -h, 0.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Robust ArUco Pose Detection (IPPE_SQUARE + RealSense Depth Cross-Check)
# ---------------------------------------------------------------------------
@dataclass
class ArucoDetection:
    marker_id: int
    marker_size_m: float
    corners_2d: np.ndarray          # (4, 2) float64 subpixel image corners
    T_cam_marker: np.ndarray        # (4, 4) float64 camera <- marker
    reproj_rmse_px: float
    ambiguity_ratio: float          # reproj_err_2 / reproj_err_1 (higher = cleaner)
    is_ambiguous: bool
    rs_depth_m: Optional[float] = None
    depth_diff_mm: Optional[float] = None  # (rs_depth - pnp_z) * 1000
    viewing_angle_deg: float = 0.0  # angle between marker normal and camera -Z ray


def _sample_marker_depth_cloud(
    depth_m: Optional[np.ndarray],
    corners_2d: np.ndarray,
    K: np.ndarray,
) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """
    Sample valid RealSense depth inside the shrunken marker quad (15% inset)
    and return `(median_z_m, points_cam_Nx3)`.
    """
    if depth_m is None or depth_m.ndim != 2:
        return None, None
    h_img, w_img = depth_m.shape[:2]
    center = np.mean(corners_2d, axis=0)
    inset = center + 0.80 * (corners_2d - center)
    poly = np.round(inset).astype(np.int32)

    x_min = max(0, int(np.min(poly[:, 0])))
    x_max = min(w_img - 1, int(np.max(poly[:, 0])))
    y_min = max(0, int(np.min(poly[:, 1])))
    y_max = min(h_img - 1, int(np.max(poly[:, 1])))
    if x_max - x_min < 6 or y_max - y_min < 6:
        return None, None

    roi_mask = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=np.uint8)
    shifted = poly - np.array([[x_min, y_min]], dtype=np.int32)
    cv2.fillConvexPoly(roi_mask, shifted, 255)

    roi_d = depth_m[y_min : y_max + 1, x_min : x_max + 1]
    ys, xs = np.where((roi_mask > 0) & np.isfinite(roi_d) & (roi_d > 0.12) & (roi_d < 2.2))
    if ys.size < 25:
        return None, None

    zs = roi_d[ys, xs].astype(np.float64)
    med_z = float(np.median(zs))
    inlier = np.abs(zs - med_z) < 0.025
    if int(np.sum(inlier)) < 20:
        return med_z, None

    us = (xs[inlier] + x_min).astype(np.float64)
    vs = (ys[inlier] + y_min).astype(np.float64)
    zs = zs[inlier]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts_cam = np.column_stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs])
    return med_z, pts_cam


def _fit_plane_normal(pts: np.ndarray) -> Optional[np.ndarray]:
    if pts is None or pts.shape[0] < 20:
        return None
    mu = np.mean(pts, axis=0)
    _, _, Vt = np.linalg.svd(pts - mu, full_matrices=False)
    n = Vt[-1].astype(np.float64)
    # Orient toward camera (-Z_cam)
    if float(n[2]) > 0.0:
        n = -n
    norm = float(np.linalg.norm(n))
    return (n / norm) if norm > 1e-9 else None


def parse_marker_ids(value: Any, default: Sequence[int] = (1, 2)) -> List[int]:
    """Parse flexible cube marker ID specs (`'1,2'`, `[1, 2]`, `1`) into unique sorted ints."""
    if value is None:
        return list(default)
    raw_items: List[Any]
    if isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    elif isinstance(value, str):
        raw_items = [tok.strip() for tok in value.replace(";", ",").replace(" ", ",").split(",") if tok.strip()]
    else:
        raw_items = [value]
    out: List[int] = []
    for item in raw_items:
        try:
            mid = int(item)
            if 0 <= mid <= 49 and mid not in out:
                out.append(mid)
        except (TypeError, ValueError):
            continue
    return out if out else list(default)


def detect_aruco_markers_batch(
    rgb: np.ndarray,
    depth_m: Optional[np.ndarray],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    marker_specs: Dict[int, float],
    max_reproj_px: float = 2.0,
) -> Dict[int, ArucoDetection]:
    """
    Detect multiple `DICT_4X4_50` ArUco markers in a SINGLE OpenCV pass with subpixel corners
    and `SOLVEPNP_IPPE_SQUARE`. `marker_specs` maps `{marker_id: marker_size_m}`.
    """
    if rgb is None or not marker_specs:
        return {}
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det_params.cornerRefinementWinSize = 5
    det_params.cornerRefinementMaxIterations = 50
    det_params.cornerRefinementMinAccuracy = 0.01
    detector = cv2.aruco.ArucoDetector(aruco_dict, det_params)

    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}

    found: Dict[int, ArucoDetection] = {}
    for c, raw_id in zip(corners, ids.flatten()):
        mid = int(raw_id)
        if mid not in marker_specs or mid in found:
            continue
        det = solve_marker_pose_from_corners(
            corners_2d=c.reshape(4, 2).astype(np.float64),
            depth_m=depth_m,
            K=K,
            dist_coeffs=dist_coeffs,
            marker_id=mid,
            marker_size_m=float(marker_specs[mid]),
            max_reproj_px=max_reproj_px,
        )
        if det is not None:
            found[mid] = det
    return found


def detect_aruco_marker(
    rgb: np.ndarray,
    depth_m: Optional[np.ndarray],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    marker_id: int,
    marker_size_m: float,
    max_reproj_px: float = 2.0,
) -> Optional[ArucoDetection]:
    """
    Detect a single `DICT_4X4_50` ArUco marker with subpixel corners, `SOLVEPNP_IPPE_SQUARE`,
    planar-flip ambiguity check, and optional RealSense depth cross-check/disambiguation.
    """
    dets = detect_aruco_markers_batch(
        rgb=rgb,
        depth_m=depth_m,
        K=K,
        dist_coeffs=dist_coeffs,
        marker_specs={int(marker_id): float(marker_size_m)},
        max_reproj_px=max_reproj_px,
    )
    return dets.get(int(marker_id))


def solve_marker_pose_from_corners(
    corners_2d: np.ndarray,
    depth_m: Optional[np.ndarray],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    marker_id: int,
    marker_size_m: float,
    max_reproj_px: float = 2.0,
) -> Optional[ArucoDetection]:
    """Solve `T_cam_marker` from 4 canonical subpixel corners using `SOLVEPNP_IPPE_SQUARE`."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).ravel()
    obj_pts = canonical_square_corners(marker_size_m)
    corners_2d = np.asarray(corners_2d, dtype=np.float64).reshape(4, 2)

    n_sol, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
        obj_pts,
        corners_2d,
        K,
        dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if n_sol < 1 or not rvecs:
        return None

    # Compute exact pixel RMSE for each candidate solution
    candidates: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for rv, tv in zip(rvecs, tvecs):
        rv_f = np.asarray(rv, dtype=np.float64).reshape(3, 1)
        tv_f = np.asarray(tv, dtype=np.float64).reshape(3, 1)
        if not np.all(np.isfinite(rv_f)) or not np.all(np.isfinite(tv_f)):
            continue
        if float(tv_f[2, 0]) <= 0.10 or float(tv_f[2, 0]) >= 2.50:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rv_f, tv_f, K, dist)
        err_px = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - corners_2d) ** 2, axis=1))))
        candidates.append((err_px, rv_f, tv_f))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])

    best_err, best_rv, best_tv = candidates[0]
    if best_err > max_reproj_px:
        return None

    rs_depth_m, pts_cam = _sample_marker_depth_cloud(depth_m, corners_2d, K)
    rs_normal = _fit_plane_normal(pts_cam) if pts_cam is not None else None

    ambiguity_ratio = 99.0
    is_ambiguous = False
    if len(candidates) >= 2:
        err2, rv2, tv2 = candidates[1]
        ambiguity_ratio = float(err2 / max(best_err, 1e-6))
        R1, _ = cv2.Rodrigues(best_rv)
        R2, _ = cv2.Rodrigues(rv2)
        n1 = R1[:, 2]
        n2 = R2[:, 2]
        normal_sep_deg = math.degrees(math.acos(float(np.clip(np.dot(n1, n2), -1.0, 1.0))))
        if ambiguity_ratio < 1.8 and normal_sep_deg > 12.0:
            # Try disambiguating planar flip using RealSense depth plane normal
            if rs_normal is not None:
                d1 = abs(float(np.dot(n1, rs_normal)))
                d2 = abs(float(np.dot(n2, rs_normal)))
                if d2 > d1 + 0.08 and err2 <= max_reproj_px:
                    best_err, best_rv, best_tv = err2, rv2, tv2
                elif abs(d1 - d2) < 0.06:
                    is_ambiguous = True
            else:
                is_ambiguous = True

    R_cm, _ = cv2.Rodrigues(best_rv)
    t_cm = best_tv.reshape(3)
    T_cm = make_se3(R_cm, t_cm)

    # Viewing angle between marker +Z normal and ray from marker to camera
    ray_to_cam = -t_cm / max(float(np.linalg.norm(t_cm)), 1e-9)
    viewing_angle_deg = math.degrees(
        math.acos(float(np.clip(abs(float(np.dot(R_cm[:, 2], ray_to_cam))), -1.0, 1.0)))
    )

    depth_diff_mm = None
    if rs_depth_m is not None:
        depth_diff_mm = (float(rs_depth_m) - float(t_cm[2])) * 1000.0

    return ArucoDetection(
        marker_id=int(marker_id),
        marker_size_m=float(marker_size_m),
        corners_2d=corners_2d.copy(),
        T_cam_marker=T_cm,
        reproj_rmse_px=float(best_err),
        ambiguity_ratio=float(ambiguity_ratio),
        is_ambiguous=bool(is_ambiguous),
        rs_depth_m=rs_depth_m,
        depth_diff_mm=depth_diff_mm,
        viewing_angle_deg=float(viewing_angle_deg),
    )


# ---------------------------------------------------------------------------
# Hand-Eye Sample & Solver
# ---------------------------------------------------------------------------
@dataclass
class HandEyeSample:
    q_rad: np.ndarray               # (5,) joint positions
    T_base_ee: np.ndarray           # (4, 4) robot base <- end-effector
    T_cam_marker: np.ndarray        # (4, 4) camera <- marker
    corners_2d: np.ndarray          # (4, 2) subpixel averaged marker corners
    reproj_rmse_px: float
    depth_diff_mm: Optional[float] = None
    timestamp: float = field(default_factory=time.time)
    marker_id: int = 1              # ArUco ID on cube (e.g., 1=Front, 2=Top; each gets free 6-DoF T_ee_marker!)


@dataclass
class HandEyeResult:
    T_base_cam: np.ndarray          # (4, 4) robot base <- camera (OpenCV optical frame)
    T_ee_marker: np.ndarray         # (4, 4) primary end-effector <- marker (constant rigid grip)
    reproj_rmse_px: float
    reproj_max_px: float
    trans_rmse_mm: float
    trans_max_mm: float
    rot_rmse_deg: float
    rot_max_deg: float
    median_depth_diff_mm: Optional[float]
    num_total: int
    num_inliers: int
    inlier_indices: List[int]
    best_init_method: str
    quality: str                    # "EXCELLENT", "GOOD", or "WARNING"
    warnings: List[str] = field(default_factory=list)
    T_ee_markers: Dict[int, np.ndarray] = field(default_factory=dict)
    per_marker_counts: Dict[int, int] = field(default_factory=dict)
    inter_marker_normal_angle_deg: Optional[float] = None


@dataclass
class TableCalibrationResult:
    z_table_in_base_m: float        # Table plane Z coordinate in robot base frame
    base_offset_z_m: float          # robot.base_offset_xyz[2] = -z_table_in_base_m
    T_world_cam: np.ndarray         # (4, 4) World (Z=0 at table) <- camera
    table_tilt_deg: float           # Angle between table normal and robot +Z
    method: str                     # "aruco_id0" or "depth_ransac"
    aruco_vs_depth_mm: Optional[float] = None
    marker_world_xy_m: Optional[Tuple[float, float]] = None
    warnings: List[str] = field(default_factory=list)


def _evaluate_multi_marker_candidate(
    T_base_cam: np.ndarray,
    T_base_ee_list: Sequence[np.ndarray],
    T_cam_marker_list: Sequence[np.ndarray],
    corners_list: Sequence[np.ndarray],
    marker_ids: Sequence[int],
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_m: float,
) -> Tuple[Dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Given candidate `T_base_cam`, compute an independent consensus `T_ee_marker[mid]` for EACH
    marker ID (fully invariant to arbitrary sticker rotation/position on the cube!), and return
    per-sample `(trans_err_m, rot_err_deg, reproj_err_px)`.
    """
    n = len(T_base_ee_list)
    T_cam_base = invert_se3(T_base_cam)
    obj_pts = canonical_square_corners(marker_size_m)

    groups: Dict[int, List[int]] = {}
    for i, mid in enumerate(marker_ids):
        groups.setdefault(int(mid), []).append(i)

    T_em_means: Dict[int, np.ndarray] = {}
    trans_errs = np.zeros(n, dtype=np.float64)
    rot_errs = np.zeros(n, dtype=np.float64)
    reproj_errs = np.zeros(n, dtype=np.float64)

    for mid, idxs in groups.items():
        T_em_list = [
            invert_se3(T_base_ee_list[i]) @ T_base_cam @ T_cam_marker_list[i]
            for i in idxs
        ]
        R_mean = mean_rotation_svd([T[:3, :3] for T in T_em_list])
        t_mean = np.median(np.array([T[:3, 3] for T in T_em_list]), axis=0)
        T_em_mean = make_se3(R_mean, t_mean)
        T_em_means[mid] = T_em_mean

        for i, T_em_i in zip(idxs, T_em_list):
            trans_errs[i] = float(np.linalg.norm(T_em_i[:3, 3] - t_mean))
            rot_errs[i] = rotation_angle_deg(T_em_i[:3, :3], R_mean)

            T_cm_pred = T_cam_base @ T_base_ee_list[i] @ T_em_mean
            rv_pred, _ = cv2.Rodrigues(T_cm_pred[:3, :3])
            tv_pred = T_cm_pred[:3, 3].reshape(3, 1)
            proj, _ = cv2.projectPoints(obj_pts, rv_pred, tv_pred, K, dist)
            reproj_errs[i] = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - corners_list[i]) ** 2, axis=1))))

    return T_em_means, trans_errs, rot_errs, reproj_errs


def solve_eye_to_hand(
    samples: Sequence[HandEyeSample],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    marker_size_m: float,
    min_samples: int = 6,
) -> HandEyeResult:
    """
    Solve stationary Eye-to-Hand calibration `T_base_cam` + per-marker `{T_ee_marker[mid]}`
    supporting 1 OR multiple rigid ArUco stickers on the held cube (e.g., ID 1 Front + ID 2 Top).
    Each sticker's 6-DoF pose `T_ee_marker[mid]` is calibrated completely freely so arbitrary
    sticker rotation or off-center pasting introduces ZERO bias!

      1. Multi-method OpenCV `cv2.calibrateHandEye` (`PARK`, `HORAUD`, `TSAI`, `DANIILIDIS`)
         evaluated across every marker group (`>= 4` samples) and scored jointly over all markers.
      2. Automatic gross outlier trimming (preserving at least `min_samples` inliers).
      3. Joint nonlinear bundle adjustment (`scipy.optimize.least_squares` with `soft_l1`) over
         `(T_base_cam, T_ee_marker[m_1], T_ee_marker[m_2], ...)` directly minimizing subpixel
         2D corner reprojection errors across all observed stickers.
    """
    n = len(samples)
    if n < min_samples:
        raise ValueError(f"Need at least {min_samples} calibration observations (currently have {n}).")

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).ravel()

    T_be_all = [s.T_base_ee for s in samples]
    T_cm_all = [s.T_cam_marker for s in samples]
    corners_all = [s.corners_2d for s in samples]
    mids_all = [int(getattr(s, "marker_id", 1)) for s in samples]

    methods = [
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
    ]

    def _run_init(
        indices: List[int],
    ) -> Tuple[str, np.ndarray, Dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        sub_be = [T_be_all[idx] for idx in indices]
        sub_cm = [T_cm_all[idx] for idx in indices]
        sub_c = [corners_all[idx] for idx in indices]
        sub_m = [mids_all[idx] for idx in indices]

        by_mid: Dict[int, List[int]] = {}
        for local_i, mid in enumerate(sub_m):
            by_mid.setdefault(mid, []).append(local_i)

        # Every marker group with >= 4 observations can seed candidate T_base_cam hypotheses
        seed_groups = [(mid, idxs) for mid, idxs in sorted(by_mid.items()) if len(idxs) >= 4]
        if not seed_groups:
            raise RuntimeError(
                "Need at least 4 observations of one cube marker ID to initialize Hand-Eye calibration."
            )

        best = None
        best_score = float("inf")

        for seed_mid, g_idxs in seed_groups:
            R_eb_list = []
            t_eb_list = []
            R_cm_list = []
            t_cm_list = []
            for li in g_idxs:
                T_eb = invert_se3(sub_be[li])
                R_eb_list.append(T_eb[:3, :3])
                t_eb_list.append(T_eb[:3, 3].reshape(3, 1))
                R_cm_list.append(sub_cm[li][:3, :3])
                t_cm_list.append(sub_cm[li][:3, 3].reshape(3, 1))

            for mname, mflag in methods:
                try:
                    R_bc, t_bc = cv2.calibrateHandEye(
                        R_eb_list, t_eb_list, R_cm_list, t_cm_list, method=mflag
                    )
                    if not np.all(np.isfinite(R_bc)) or not np.all(np.isfinite(t_bc)):
                        continue
                    if float(np.linalg.norm(t_bc)) > 5.0:
                        continue
                    T_bc = make_se3(R_bc, t_bc)
                    T_em_map, te, re, pe = _evaluate_multi_marker_candidate(
                        T_bc, sub_be, sub_cm, sub_c, sub_m, K, dist, marker_size_m
                    )
                    # Joint multi-marker robust score: median pixel error + mm + deg
                    score = float(np.median(pe)) + 1000.0 * float(np.median(te)) * 0.5 + float(np.median(re))
                    if score < best_score:
                        best_score = score
                        label = f"{mname}(ID{seed_mid})" if len(by_mid) > 1 else mname
                        best = (label, T_bc, T_em_map, te, re, pe)
                except Exception:
                    continue

        if best is None:
            raise RuntimeError(
                "Hand-Eye initialization failed. Ensure poses include diverse 3D rotations (pitch, roll, yaw)."
            )
        return best

    all_idx = list(range(n))
    best_name, T_bc_init, T_em_init_map, te, re, pe = _run_init(all_idx)

    # Stage 2: Outlier rejection if enough samples exist
    inliers = list(all_idx)
    if n >= max(min_samples + 2, 8):
        med_pe = float(np.median(pe))
        med_te = float(np.median(te))
        pe_thresh = max(8.0, 3.5 * med_pe)
        te_thresh = max(0.025, 3.5 * med_te)
        kept = [i for i in range(n) if pe[i] <= pe_thresh and te[i] <= te_thresh]
        # Ensure at least one marker still has >= 4 inliers and total >= min_samples
        kept_counts: Dict[int, int] = {}
        for i in kept:
            kept_counts[mids_all[i]] = kept_counts.get(mids_all[i], 0) + 1
        if len(kept) >= min_samples and len(kept) < n and any(c >= 4 for c in kept_counts.values()):
            inliers = kept
            best_name, T_bc_init, T_em_init_map, te, re, pe = _run_init(inliers)

    # Drop any singleton marker (1 sample has 6 free DoFs and zero constraint on T_base_cam)
    inlier_counts: Dict[int, int] = {}
    for i in inliers:
        inlier_counts[mids_all[i]] = inlier_counts.get(mids_all[i], 0) + 1
    valid_mids = sorted([mid for mid, cnt in inlier_counts.items() if cnt >= 2])
    inliers = [i for i in inliers if mids_all[i] in valid_mids]
    if len(inliers) < min_samples:
        raise ValueError(f"Not enough multi-pose inliers after filtering ({len(inliers)} < {min_samples}).")

    # Stage 3: Joint Multi-Marker Nonlinear 2D Corner Reprojection Bundle Adjustment
    obj_pts = canonical_square_corners(marker_size_m)
    sub_be = [T_be_all[i] for i in inliers]
    sub_cm = [T_cm_all[i] for i in inliers]
    sub_c = [corners_all[i] for i in inliers]
    sub_m = [mids_all[i] for i in inliers]

    mid_to_slot = {mid: k for k, mid in enumerate(valid_mids)}
    rv_bc0, _ = cv2.Rodrigues(T_bc_init[:3, :3])
    tv_bc0 = T_bc_init[:3, 3]
    x0_parts = [rv_bc0.ravel(), tv_bc0.ravel()]
    for mid in valid_mids:
        T_em0 = T_em_init_map[mid]
        rv_em0, _ = cv2.Rodrigues(T_em0[:3, :3])
        tv_em0 = T_em0[:3, 3]
        x0_parts.extend([rv_em0.ravel(), tv_em0.ravel()])
    x0 = np.concatenate(x0_parts)

    def _residuals(x: np.ndarray) -> np.ndarray:
        R_bc, _ = cv2.Rodrigues(x[0:3])
        T_bc = make_se3(R_bc, x[3:6])
        T_cb = invert_se3(T_bc)

        T_em_slots: List[np.ndarray] = []
        for k in range(len(valid_mids)):
            off = 6 + 6 * k
            R_em, _ = cv2.Rodrigues(x[off : off + 3])
            T_em_slots.append(make_se3(R_em, x[off + 3 : off + 6]))

        res_parts = []
        for T_be, corners, mid in zip(sub_be, sub_c, sub_m):
            T_cm_pred = T_cb @ T_be @ T_em_slots[mid_to_slot[mid]]
            rv_p, _ = cv2.Rodrigues(T_cm_pred[:3, :3])
            tv_p = T_cm_pred[:3, 3].reshape(3, 1)
            proj, _ = cv2.projectPoints(obj_pts, rv_p, tv_p, K, dist)
            res_parts.append((proj.reshape(4, 2) - corners).ravel())
        return np.concatenate(res_parts)

    opt = least_squares(_residuals, x0, method="trf", loss="soft_l1", f_scale=1.5, max_nfev=500)
    xf = opt.x
    R_bc_f, _ = cv2.Rodrigues(xf[0:3])
    T_base_cam = make_se3(R_bc_f, xf[3:6])
    T_ee_markers: Dict[int, np.ndarray] = {}
    for k, mid in enumerate(valid_mids):
        off = 6 + 6 * k
        R_em_f, _ = cv2.Rodrigues(xf[off : off + 3])
        T_ee_markers[mid] = make_se3(R_em_f, xf[off + 3 : off + 6])

    primary_mid = max(valid_mids, key=lambda m: inlier_counts.get(m, 0))
    T_ee_marker = T_ee_markers[primary_mid]

    # Final diagnostics across inliers
    _, te_f, re_f, _ = _evaluate_multi_marker_candidate(
        T_base_cam, sub_be, sub_cm, sub_c, sub_m, K, dist, marker_size_m
    )
    T_cb_f = invert_se3(T_base_cam)
    pe_refined = []
    for T_be, corners, mid in zip(sub_be, sub_c, sub_m):
        T_cm_pred = T_cb_f @ T_be @ T_ee_markers[mid]
        rv_p, _ = cv2.Rodrigues(T_cm_pred[:3, :3])
        tv_p = T_cm_pred[:3, 3].reshape(3, 1)
        proj, _ = cv2.projectPoints(obj_pts, rv_p, tv_p, K, dist)
        pe_refined.append(float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - corners) ** 2, axis=1)))))
    pe_arr = np.asarray(pe_refined, dtype=np.float64)

    reproj_rmse_px = float(np.sqrt(np.mean(pe_arr ** 2)))
    reproj_max_px = float(np.max(pe_arr))
    trans_rmse_mm = float(np.sqrt(np.mean((te_f * 1000.0) ** 2)))
    trans_max_mm = float(np.max(te_f * 1000.0))
    rot_rmse_deg = float(np.sqrt(np.mean(re_f ** 2)))
    rot_max_deg = float(np.max(re_f))

    # Diagnostic inter-face normal angle when 2+ stickers are solved (e.g., ~90 deg for Front + Top)
    inter_angle_deg: Optional[float] = None
    if len(valid_mids) >= 2:
        n1 = T_ee_markers[valid_mids[0]][:3, 2]
        n2 = T_ee_markers[valid_mids[1]][:3, 2]
        inter_angle_deg = math.degrees(math.acos(float(np.clip(np.dot(n1, n2), -1.0, 1.0))))

    per_marker_counts = {mid: int(sum(1 for m in sub_m if m == mid)) for mid in valid_mids}
    depth_diffs = [samples[i].depth_diff_mm for i in inliers if samples[i].depth_diff_mm is not None]
    med_depth_diff_mm = float(np.median(depth_diffs)) if depth_diffs else None

    warnings: List[str] = []
    if len(inliers) < n:
        warnings.append(f"Trimmed {n - len(inliers)} outlier observation(s); kept {len(inliers)}/{n} inliers.")
    if med_depth_diff_mm is not None and abs(med_depth_diff_mm) > 25.0:
        warnings.append(
            f"RealSense depth vs PnP differs by {med_depth_diff_mm:+.1f} mm — check that printed marker black square measures {marker_size_m * 1000.0:.1f} mm!"
        )
    if trans_rmse_mm > 12.0 or rot_rmse_deg > 3.0 or reproj_rmse_px > 4.0:
        quality = "WARNING"
        warnings.append(
            "High residual error: check that the cube did not slip in the gripper, marker size is exact, and poses span 3D rotations."
        )
    elif reproj_rmse_px <= 1.8 and trans_rmse_mm <= 6.0 and rot_rmse_deg <= 1.8:
        quality = "EXCELLENT"
    else:
        quality = "GOOD"

    return HandEyeResult(
        T_base_cam=T_base_cam,
        T_ee_marker=T_ee_marker,
        reproj_rmse_px=reproj_rmse_px,
        reproj_max_px=reproj_max_px,
        trans_rmse_mm=trans_rmse_mm,
        trans_max_mm=trans_max_mm,
        rot_rmse_deg=rot_rmse_deg,
        rot_max_deg=rot_max_deg,
        median_depth_diff_mm=med_depth_diff_mm,
        num_total=n,
        num_inliers=len(inliers),
        inlier_indices=inliers,
        best_init_method=best_name,
        quality=quality,
        warnings=warnings,
        T_ee_markers=T_ee_markers,
        per_marker_counts=per_marker_counts,
        inter_marker_normal_angle_deg=inter_angle_deg,
    )


# ---------------------------------------------------------------------------
# Tabletop Calibration Given Solved `T_base_cam`
# ---------------------------------------------------------------------------
def _fit_table_depth_plane_in_base(
    depth_m: np.ndarray,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    roi_bounds: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[float, float]]:
    """
    Fit dominant near-horizontal tabletop plane in robot base frame using RealSense depth RANSAC.
    Returns `(z_table_in_base_m, tilt_deg)` or `None`.
    """
    if depth_m is None or depth_m.ndim != 2:
        return None
    h, w = depth_m.shape[:2]
    if roi_bounds is not None:
        x0, y0, x1, y1 = roi_bounds
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
    else:
        x0, x1 = int(w * 0.12), int(w * 0.88)
        y0, y1 = int(h * 0.15), int(h * 0.90)

    step = 4
    ys = np.arange(y0, y1, step)
    xs = np.arange(x0, x1, step)
    gx, gy = np.meshgrid(xs, ys)
    zs = depth_m[gy, gx].astype(np.float64)
    valid = np.isfinite(zs) & (zs > 0.18) & (zs < 1.80)
    if int(np.sum(valid)) < 80:
        return None

    u = gx[valid].astype(np.float64)
    v = gy[valid].astype(np.float64)
    z = zs[valid]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts_cam = np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z])
    pts_base = (pts_cam @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]

    # Vectorized RANSAC for largest near-horizontal plane
    rng = np.random.default_rng(42)
    m = pts_base.shape[0]
    best_inliers = None
    best_count = 0
    for _ in range(180):
        idx = rng.choice(m, size=3, replace=False)
        p0, p1, p2 = pts_base[idx[0]], pts_base[idx[1]], pts_base[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-6:
            continue
        n /= nn
        if n[2] < 0.0:
            n = -n
        if n[2] < 0.93:
            continue
        dists = np.abs((pts_base - p0) @ n)
        mask = dists < 0.006
        cnt = int(np.sum(mask))
        if cnt > best_count:
            best_count = cnt
            best_inliers = mask

    if best_inliers is None or best_count < 60:
        return None

    in_pts = pts_base[best_inliers]
    mu = np.mean(in_pts, axis=0)
    _, _, Vt = np.linalg.svd(in_pts - mu, full_matrices=False)
    n_ref = Vt[-1]
    if n_ref[2] < 0.0:
        n_ref = -n_ref
    tilt_deg = math.degrees(math.acos(float(np.clip(n_ref[2], -1.0, 1.0))))
    z_table = float(np.median(in_pts[:, 2]))
    return z_table, tilt_deg


def calibrate_table_from_hand_eye(
    T_base_cam: np.ndarray,
    frames: Sequence[Tuple[np.ndarray, Optional[np.ndarray]]],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    table_marker_id: int = 0,
    table_marker_size_m: float = 0.050,
    allow_depth_fallback: bool = True,
) -> TableCalibrationResult:
    """
    Calibrate the front table height relative to robot base using solved `T_base_cam`:
      - Primary: Detects tabletop ArUco `table_marker_id` (default ID 0) placed flat ANYWHERE
        on the front table, averaging corners across `frames`. No tape measure or X/Y alignment needed!
      - Cross-check / fallback: Fits the horizontal table plane from RealSense depth points.
    """
    T_base_cam = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)

    det_corners = []
    last_depth = None
    for rgb, depth in frames:
        if depth is not None:
            last_depth = depth
        det = detect_aruco_marker(
            rgb, depth, K, dist_coeffs, marker_id=table_marker_id, marker_size_m=table_marker_size_m, max_reproj_px=2.5
        )
        if det is not None and not det.is_ambiguous:
            det_corners.append(det.corners_2d)

    warnings: List[str] = []
    depth_plane = _fit_table_depth_plane_in_base(last_depth, K, T_base_cam) if last_depth is not None else None

    if det_corners:
        avg_corners = np.mean(np.stack(det_corners, axis=0), axis=0)
        det_avg = solve_marker_pose_from_corners(
            avg_corners, last_depth, K, dist_coeffs, marker_id=table_marker_id, marker_size_m=table_marker_size_m, max_reproj_px=2.5
        )
        if det_avg is None:
            raise RuntimeError("Table ArUco marker detected, but pose solve failed.")

        T_base_marker = T_base_cam @ det_avg.T_cam_marker
        p_base = T_base_marker[:3, 3]
        n_base = T_base_marker[:3, 2]
        if n_base[2] < 0.0:
            n_base = -n_base
        tilt_deg = math.degrees(math.acos(float(np.clip(n_base[2], -1.0, 1.0))))
        z_table_in_base = float(p_base[2])
        method = f"aruco_id{table_marker_id}"
        marker_xy = (float(p_base[0]), float(p_base[1]))

        aruco_vs_depth_mm = None
        if depth_plane is not None:
            aruco_vs_depth_mm = (z_table_in_base - depth_plane[0]) * 1000.0
            if abs(aruco_vs_depth_mm) > 15.0:
                warnings.append(
                    f"Table ArUco Z vs Depth plane differs by {aruco_vs_depth_mm:+.1f} mm — check marker flatness & {table_marker_size_m * 1000.0:.0f} mm size."
                )
        if det_avg.depth_diff_mm is not None and abs(det_avg.depth_diff_mm) > 25.0:
            warnings.append(
                f"Table marker depth vs PnP differs by {det_avg.depth_diff_mm:+.1f} mm (verify printed 100% scale)."
            )
    elif allow_depth_fallback and depth_plane is not None:
        z_table_in_base, tilt_deg = depth_plane
        method = "depth_ransac"
        marker_xy = None
        aruco_vs_depth_mm = 0.0
        warnings.append(
            f"Table ArUco ID {table_marker_id} not seen; calibrated table height from RealSense depth RANSAC."
        )
    else:
        raise RuntimeError(
            f"Could not detect Table ArUco ID {table_marker_id} or fit a horizontal depth plane."
        )

    if tilt_deg > 4.0:
        warnings.append(f"Table normal is tilted {tilt_deg:.1f} deg from robot +Z (check robot base / table leveling).")

    base_offset_z = -z_table_in_base
    if base_offset_z < -0.50 or base_offset_z > 0.60:
        warnings.append(f"Unusual robot-above-table height ({base_offset_z * 1000.0:+.1f} mm) — verify calibration before SIM_TO_REAL.")

    # World frame sets Z=0 on the table surface, keeping robot base at [0, 0, base_offset_z]
    T_world_cam = T_base_cam.copy()
    T_world_cam[2, 3] += base_offset_z

    return TableCalibrationResult(
        z_table_in_base_m=z_table_in_base,
        base_offset_z_m=base_offset_z,
        T_world_cam=T_world_cam,
        table_tilt_deg=tilt_deg,
        method=method,
        aruco_vs_depth_mm=aruco_vs_depth_mm,
        marker_world_xy_m=marker_xy,
        warnings=warnings,
    )


def save_calibration_to_yaml(
    yaml_path: Path,
    T_world_cam: np.ndarray,
    base_offset_z_m: Optional[float] = None,
) -> None:
    """Persist calibrated `real_extrinsics_T_world_cam` and optional `base_offset_xyz[2]` to YAML."""
    import yaml

    p = Path(yaml_path)
    data = {}
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    data.setdefault("camera", {})["real_extrinsics_T_world_cam"] = [
        [round(float(v), 7) for v in row] for row in np.asarray(T_world_cam, dtype=np.float64)
    ]
    if base_offset_z_m is not None:
        rcfg = data.setdefault("robot", {})
        old_off = list(rcfg.get("base_offset_xyz", [0.0, 0.0, 0.02]))
        old_off[2] = round(float(base_offset_z_m), 5)
        rcfg["base_offset_xyz"] = old_off
        data.setdefault("workspace", {})["table_surface_z_m"] = 0.0

    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


# ---------------------------------------------------------------------------
# Live Session Manager (Multi-Marker Auto-Capture + Diversity Meter + Overlay)
# ---------------------------------------------------------------------------
class EyeToHandSession:
    """
    Stateful live Eye-to-Hand + Table calibration session used by the Control Center UI.
    Supports 1 OR multiple rigid ArUco stickers on the held cube (e.g., ID 1 Front + ID 2 Top,
    with arbitrary sticker rotation/centering), multi-frame corner averaging, pose novelty gating,
    rotation spread metrics, and RGB overlay drawing.
    """

    def __init__(
        self,
        cube_marker_id: int = 1,
        cube_marker_ids: Optional[Sequence[int]] = None,
        cube_marker_size_m: float = 0.035,
        table_marker_id: int = 0,
        table_marker_size_m: float = 0.050,
        target_samples: int = 12,
    ):
        if cube_marker_ids is not None:
            self.cube_marker_ids: List[int] = parse_marker_ids(cube_marker_ids, default=(1, 2))
        else:
            self.cube_marker_ids = [int(cube_marker_id)]
        self.cube_marker_size_m = float(cube_marker_size_m)
        self.table_marker_id = int(table_marker_id)
        self.table_marker_size_m = float(table_marker_size_m)
        self.target_samples = int(target_samples)

        self.active: bool = False
        self.auto_capture: bool = True
        self.samples: List[HandEyeSample] = []
        self.hand_eye_result: Optional[HandEyeResult] = None
        self.table_result: Optional[TableCalibrationResult] = None

        # Rolling stillness & per-marker multi-frame averaging buffers
        self._last_q: Optional[np.ndarray] = None
        self._still_since: Optional[float] = None
        self._avg_q: List[np.ndarray] = []
        self._avg_corners_by_id: Dict[int, List[np.ndarray]] = {}
        self._avg_depth_diffs_by_id: Dict[int, List[float]] = {}
        self._last_cube_dets: Dict[int, ArucoDetection] = {}
        self._last_det: Optional[ArucoDetection] = None
        self._last_table_det: Optional[ArucoDetection] = None
        self._status_hint: str = "Idle — click 'Handover (45 deg)' for Auto-Calibrate or 'Start Teach'."
        self._last_capture_time: float = 0.0

    @property
    def cube_marker_id(self) -> int:
        return int(self.cube_marker_ids[0]) if self.cube_marker_ids else 1

    @cube_marker_id.setter
    def cube_marker_id(self, value: int) -> None:
        mid = int(value)
        if not self.cube_marker_ids:
            self.cube_marker_ids = [mid]
        else:
            self.cube_marker_ids[0] = mid

    def reset(
        self,
        cube_marker_id: Optional[int] = None,
        cube_marker_ids: Optional[Sequence[int]] = None,
        cube_marker_size_m: Optional[float] = None,
        table_marker_id: Optional[int] = None,
        table_marker_size_m: Optional[float] = None,
    ) -> None:
        if cube_marker_ids is not None:
            self.cube_marker_ids = parse_marker_ids(cube_marker_ids, default=(1, 2))
        elif cube_marker_id is not None:
            self.cube_marker_ids = [int(cube_marker_id)]
        if cube_marker_size_m is not None:
            self.cube_marker_size_m = float(cube_marker_size_m)
        if table_marker_id is not None:
            self.table_marker_id = int(table_marker_id)
        if table_marker_size_m is not None:
            self.table_marker_size_m = float(table_marker_size_m)
        self.samples.clear()
        self.hand_eye_result = None
        self.table_result = None
        self._clear_avg_buffer()
        ids_txt = ",".join(str(m) for m in self.cube_marker_ids)
        self._status_hint = f"Ready (Cube IDs {ids_txt}) — hold cube in front of camera or start Auto-Calibrate."

    def _clear_avg_buffer(self) -> None:
        self._still_since = None
        self._avg_q.clear()
        self._avg_corners_by_id.clear()
        self._avg_depth_diffs_by_id.clear()

    def _is_pose_novel(self, T_base_ee: np.ndarray, marker_id: Optional[int] = None) -> Tuple[bool, float, float]:
        pool = [s for s in self.samples if marker_id is None or s.marker_id == marker_id]
        if not pool:
            return True, 999.0, 999.0
        min_rot = min(rotation_angle_deg(T_base_ee[:3, :3], s.T_base_ee[:3, :3]) for s in pool)
        min_trans_mm = min(float(np.linalg.norm(T_base_ee[:3, 3] - s.T_base_ee[:3, 3])) * 1000.0 for s in pool)
        is_new = (min_rot >= 10.0) or (min_trans_mm >= 45.0)
        return is_new, float(min_rot), float(min_trans_mm)

    def rotation_spread_deg(self) -> Tuple[float, float, float]:
        """Return `(roll_span, pitch_span, yaw_span)` in degrees relative to mean EE rotation."""
        if len(self.samples) < 2:
            return 0.0, 0.0, 0.0
        R_mean = mean_rotation_svd([s.T_base_ee[:3, :3] for s in self.samples])
        eulers = []
        for s in self.samples:
            dR = R_mean.T @ s.T_base_ee[:3, :3]
            eulers.append(R.from_matrix(dR).as_euler("xyz", degrees=True))
        arr = np.asarray(eulers, dtype=np.float64)
        spans = np.max(arr, axis=0) - np.min(arr, axis=0)
        return float(spans[0]), float(spans[1]), float(spans[2])

    def _compute_T_base_ee(self, kinematics: Any, q: np.ndarray) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        kinematics.model.get_end_effector(np.asarray(q[: kinematics.dof_count], dtype=np.float64), output=T)
        return T

    def detect_frame(
        self,
        rgb: np.ndarray,
        depth_m: Optional[np.ndarray],
        K: np.ndarray,
        dist: Optional[np.ndarray],
    ) -> Tuple[Dict[int, ArucoDetection], Optional[ArucoDetection]]:
        """Detect all configured cube markers + table marker in a single ArUco pass."""
        specs: Dict[int, float] = {int(mid): float(self.cube_marker_size_m) for mid in self.cube_marker_ids}
        specs[int(self.table_marker_id)] = float(self.table_marker_size_m)
        all_dets = detect_aruco_markers_batch(rgb, depth_m, K, dist, specs)
        det_table = all_dets.get(int(self.table_marker_id))
        cube_dets = {mid: all_dets[mid] for mid in self.cube_marker_ids if mid in all_dets}
        self._last_cube_dets = cube_dets
        self._last_det = next(iter(cube_dets.values()), None)
        self._last_table_det = det_table
        return cube_dets, det_table

    def process_frame(
        self,
        rgb: np.ndarray,
        depth_m: Optional[np.ndarray],
        K: np.ndarray,
        dist: Optional[np.ndarray],
        q_measured: np.ndarray,
        kinematics: Any,
        robot_connected: bool,
    ) -> Tuple[Optional[ArucoDetection], Optional[ArucoDetection], bool]:
        """
        Called from the vision loop when calibration mode is active.
        Returns `(primary_cube_det, table_det, captured_new_sample)`.
        """
        cube_dets, det_table = self.detect_frame(rgb, depth_m, K, dist)
        det_cube = self._last_det

        captured = False
        now = time.perf_counter()

        if not self.active or not self.auto_capture:
            return det_cube, det_table, False

        if not robot_connected:
            self._status_hint = "Connect Arm first (in REAL_TO_SIM Teach mode) to capture robot poses."
            self._clear_avg_buffer()
            return det_cube, det_table, False

        q_now = np.asarray(q_measured, dtype=np.float64).copy()
        if self._last_q is None:
            self._last_q = q_now
            self._still_since = now
            return det_cube, det_table, False

        dq_max = float(np.max(np.abs(q_now - self._last_q)))
        self._last_q = q_now
        if dq_max > 0.012:
            self._clear_avg_buffer()
            self._still_since = now
            self._status_hint = "Moving arm... hold still for 0.4 s when marker is green."
            return det_cube, det_table, False

        clean_dets = {mid: d for mid, d in cube_dets.items() if not d.is_ambiguous}
        if not cube_dets:
            self._clear_avg_buffer()
            ids_txt = ",".join(str(m) for m in self.cube_marker_ids)
            self._status_hint = f"Searching for Cube ArUco ID(s) {ids_txt} ({self.cube_marker_size_m*1000:.0f} mm)..."
            return det_cube, det_table, False

        if not clean_dets:
            self._clear_avg_buffer()
            self._status_hint = "Marker is too flat/ambiguous — tilt the cube slightly (~15-40 deg)."
            return det_cube, det_table, False

        if self._still_since is None:
            self._still_since = now

        if (now - self._still_since) < 0.25:
            self._status_hint = "Hold steady..."
            return det_cube, det_table, False

        # Accumulate multi-frame average while steady (independently per visible marker ID)
        self._avg_q.append(q_now)
        for mid, d in clean_dets.items():
            self._avg_corners_by_id.setdefault(mid, []).append(d.corners_2d)
            if d.depth_diff_mm is not None:
                self._avg_depth_diffs_by_id.setdefault(mid, []).append(d.depth_diff_mm)

        ready_mids = [mid for mid, clist in self._avg_corners_by_id.items() if len(clist) >= 5]
        if ready_mids and len(self._avg_q) >= 5 and (now - self._last_capture_time) >= 0.7:
            q_avg = np.mean(np.stack(self._avg_q, axis=0), axis=0)
            T_be = self._compute_T_base_ee(kinematics, q_avg)
            novel_mids = [mid for mid in ready_mids if self._is_pose_novel(T_be, marker_id=mid)[0]]
            if not novel_mids:
                _, min_rot, min_trans = self._is_pose_novel(T_be, marker_id=None)
                self._status_hint = (
                    f"Pose too similar ({min_rot:.0f} deg / {min_trans:.0f} mm from existing). "
                    f"Move & twist wrist to a new angle! ({len(self.samples)} obs)"
                )
                self._avg_q = self._avg_q[-3:]
                for mid in list(self._avg_corners_by_id.keys()):
                    self._avg_corners_by_id[mid] = self._avg_corners_by_id[mid][-3:]
                return det_cube, det_table, False

            added_mids: List[int] = []
            for mid in novel_mids:
                corners_avg = np.mean(np.stack(self._avg_corners_by_id[mid], axis=0), axis=0)
                det_avg = solve_marker_pose_from_corners(
                    corners_avg, depth_m, K, dist, marker_id=mid, marker_size_m=self.cube_marker_size_m
                )
                if det_avg is not None and not det_avg.is_ambiguous:
                    dd_list = self._avg_depth_diffs_by_id.get(mid, [])
                    med_dd = float(np.median(dd_list)) if dd_list else det_avg.depth_diff_mm
                    self.samples.append(
                        HandEyeSample(
                            q_rad=q_avg,
                            T_base_ee=T_be,
                            T_cam_marker=det_avg.T_cam_marker,
                            corners_2d=det_avg.corners_2d,
                            reproj_rmse_px=det_avg.reproj_rmse_px,
                            depth_diff_mm=med_dd,
                            marker_id=mid,
                        )
                    )
                    added_mids.append(mid)

            if added_mids:
                self._last_capture_time = now
                self._clear_avg_buffer()
                captured = True
                r_sp, p_sp, y_sp = self.rotation_spread_deg()
                m_str = "+".join(f"ID{m}" for m in added_mids)
                if len(self.samples) >= self.target_samples:
                    self._status_hint = (
                        f"Captured {m_str} ({len(self.samples)} obs)! Spread R/P/Y=({r_sp:.0f}/{p_sp:.0f}/{y_sp:.0f} deg). "
                        "Click 'Solve Camera Pose'!"
                    )
                else:
                    self._status_hint = (
                        f"Captured {m_str} ({len(self.samples)}/{self.target_samples} obs)! Move & tilt to a new angle."
                    )
        else:
            best_cnt = max((len(v) for v in self._avg_corners_by_id.values()), default=0)
            self._status_hint = f"Steady ({best_cnt}/5 frames) — holding..."

        return det_cube, det_table, captured

    def capture_manual(
        self,
        rgb: np.ndarray,
        depth_m: Optional[np.ndarray],
        K: np.ndarray,
        dist: Optional[np.ndarray],
        q_measured: np.ndarray,
        kinematics: Any,
    ) -> HandEyeSample:
        cube_dets, _ = self.detect_frame(rgb, depth_m, K, dist)
        clean_dets = {mid: d for mid, d in cube_dets.items() if not d.is_ambiguous}
        if not cube_dets:
            ids_txt = ",".join(str(m) for m in self.cube_marker_ids)
            raise RuntimeError(f"Cube ArUco marker ID(s) {ids_txt} not visible in frame.")
        if not clean_dets:
            raise RuntimeError("Marker angle is too flat/ambiguous — tilt the cube ~15-40 deg and try again.")
        q_now = np.asarray(q_measured, dtype=np.float64).copy()
        T_be = self._compute_T_base_ee(kinematics, q_now)
        added: List[HandEyeSample] = []
        for mid, det in clean_dets.items():
            sample = HandEyeSample(
                q_rad=q_now,
                T_base_ee=T_be,
                T_cam_marker=det.T_cam_marker,
                corners_2d=det.corners_2d,
                reproj_rmse_px=det.reproj_rmse_px,
                depth_diff_mm=det.depth_diff_mm,
                marker_id=mid,
            )
            self.samples.append(sample)
            added.append(sample)
        self._last_capture_time = time.perf_counter()
        self._clear_avg_buffer()
        m_str = "+".join(f"ID{s.marker_id}" for s in added)
        self._status_hint = f"Manually captured {m_str} ({len(self.samples)} obs)!"
        return added[0]

    def draw_overlay(
        self,
        vis_bgr: np.ndarray,
        K: np.ndarray,
        dist: Optional[np.ndarray],
        banner_override: Optional[str] = None,
    ) -> np.ndarray:
        """Draw crisp ArUco bounding boxes, axes, and calibration status banner on BGR frame."""
        out = vis_bgr.copy()
        K_f = np.asarray(K, dtype=np.float64).reshape(3, 3)
        dist_f = np.zeros(5, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64).ravel()

        def _draw_det(det: Optional[ArucoDetection], color_ok: Tuple[int, int, int], label_prefix: str) -> None:
            if det is None:
                return
            pts = np.round(det.corners_2d).astype(np.int32).reshape((-1, 1, 2))
            col = (0, 165, 255) if det.is_ambiguous else color_ok
            cv2.polylines(out, [pts], True, col, 2, cv2.LINE_AA)
            rv, _ = cv2.Rodrigues(det.T_cam_marker[:3, :3])
            tv = det.T_cam_marker[:3, 3].reshape(3, 1)
            cv2.drawFrameAxes(out, K_f, dist_f, rv, tv, det.marker_size_m * 0.75, 2)
            c_xy = np.mean(det.corners_2d, axis=0)
            dd = f" dZ={det.depth_diff_mm:+.0f}mm" if det.depth_diff_mm is not None else ""
            txt = f"{label_prefix} ID{det.marker_id} ({det.reproj_rmse_px:.2f}px{dd})"
            cv2.putText(
                out, txt, (max(8, int(c_xy[0]) - 70), max(22, int(c_xy[1]) - 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 2, cv2.LINE_AA
            )

        cube_colors = [(60, 235, 90), (255, 215, 70), (240, 130, 255)]
        for idx, mid in enumerate(self.cube_marker_ids):
            det = self._last_cube_dets.get(mid)
            if det is not None:
                _draw_det(det, cube_colors[idx % len(cube_colors)], "CUBE")
        _draw_det(self._last_table_det, (60, 220, 250), "TABLE")

        # Top HUD bar
        cv2.rectangle(out, (0, 0), (out.shape[1], 46), (18, 22, 28), -1)
        r_sp, p_sp, y_sp = self.rotation_spread_deg()
        counts_per_id = {}
        for s in self.samples:
            counts_per_id[s.marker_id] = counts_per_id.get(s.marker_id, 0) + 1
        cnt_str = " ".join(f"ID{m}:{counts_per_id.get(m, 0)}" for m in self.cube_marker_ids)
        hdr = f"EYE-TO-HAND CAL | Obs: {len(self.samples)} ({cnt_str}) | R/P/Y: {r_sp:.0f}/{p_sp:.0f}/{y_sp:.0f} deg"
        cv2.putText(out, hdr[:84], (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 210, 255), 1, cv2.LINE_AA)
        hint_line = banner_override if banner_override else self._status_hint
        cv2.putText(out, hint_line[:86], (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 235, 215), 1, cv2.LINE_AA)
        return out

    def status_dict(self) -> Dict[str, Any]:
        r_sp, p_sp, y_sp = self.rotation_spread_deg()
        res_summary = None
        if self.hand_eye_result is not None:
            r = self.hand_eye_result
            cam_p = r.T_base_cam[:3, 3]
            res_summary = {
                "quality": r.quality,
                "reproj_rmse_px": round(r.reproj_rmse_px, 3),
                "trans_rmse_mm": round(r.trans_rmse_mm, 2),
                "rot_rmse_deg": round(r.rot_rmse_deg, 2),
                "num_inliers": r.num_inliers,
                "num_total": r.num_total,
                "cam_in_base_xyz": [round(float(v), 4) for v in cam_p],
                "per_marker_counts": dict(r.per_marker_counts),
                "inter_marker_angle_deg": (
                    round(r.inter_marker_normal_angle_deg, 2)
                    if r.inter_marker_normal_angle_deg is not None
                    else None
                ),
                "warnings": r.warnings,
            }
        tbl_summary = None
        if self.table_result is not None:
            t = self.table_result
            tbl_summary = {
                "method": t.method,
                "base_offset_z_mm": round(t.base_offset_z_m * 1000.0, 1),
                "table_tilt_deg": round(t.table_tilt_deg, 2),
                "aruco_vs_depth_mm": round(t.aruco_vs_depth_mm, 1) if t.aruco_vs_depth_mm is not None else None,
                "warnings": t.warnings,
            }
        per_id_samples: Dict[int, int] = {mid: 0 for mid in self.cube_marker_ids}
        for s in self.samples:
            per_id_samples[s.marker_id] = per_id_samples.get(s.marker_id, 0) + 1
        return {
            "active": self.active,
            "auto_capture": self.auto_capture,
            "num_samples": len(self.samples),
            "target_samples": self.target_samples,
            "cube_marker_id": self.cube_marker_id,
            "cube_marker_ids": list(self.cube_marker_ids),
            "per_marker_samples": per_id_samples,
            "cube_marker_mm": round(self.cube_marker_size_m * 1000.0, 1),
            "table_marker_id": self.table_marker_id,
            "table_marker_mm": round(self.table_marker_size_m * 1000.0, 1),
            "cube_visible": bool(self._last_cube_dets),
            "visible_cube_ids": sorted(self._last_cube_dets.keys()),
            "table_visible": self._last_table_det is not None,
            "spread_deg": [round(r_sp, 1), round(p_sp, 1), round(y_sp, 1)],
            "hint": self._status_hint,
            "hand_eye": res_summary,
            "table": tbl_summary,
        }


# ---------------------------------------------------------------------------
# Autonomous 2-Sticker Eye-to-Hand + Table Calibration State Machine
# ---------------------------------------------------------------------------
class AutoHandEyeState(str, Enum):
    IDLE = "IDLE"
    MOVING_TO_HANDOVER = "MOVING_TO_HANDOVER"
    WAITING_FOR_CUBE = "WAITING_FOR_CUBE"
    CLAMPING = "CLAMPING"
    PRECHECK = "PRECHECK"
    SWEEP_MOVING = "SWEEP_MOVING"
    SWEEP_CAPTURE = "SWEEP_CAPTURE"
    SOLVING_CAMERA = "SOLVING_CAMERA"
    PARK_FOR_TABLE = "PARK_FOR_TABLE"
    CAPTURE_TABLE = "CAPTURE_TABLE"
    RETURN_HANDOVER = "RETURN_HANDOVER"
    DONE_HOLDING_CUBE = "DONE_HOLDING_CUBE"
    ERROR = "ERROR"


# Relative 16-pose calibration sweep offsets `(label, dx_m, dy_m, dz_m, d_beta_deg, d_gamma_deg)`
# centered around the 45-deg handover pose. Spans ~30/42/80 deg R/P/Y while keeping BOTH
# Front (ID 1) and Top (ID 2) stickers cleanly in the 640x480 camera frame with >260 mm camera clearance!
DEFAULT_AUTO_SWEEP_REL: Tuple[Tuple[str, float, float, float, float, float], ...] = (
    ("01_center_45",     0.00,  0.00,  0.000,   0.0,   0.0),
    ("02_pitch_down",    0.01,  0.00, -0.005, -24.0,   0.0),
    ("03_pitch_up",     -0.01,  0.00,  0.008,  18.0,   0.0),
    ("04_roll_pos",      0.00,  0.00,  0.005,   0.0,  32.0),
    ("05_roll_neg",      0.00,  0.00,  0.005,  -4.0, -28.0),
    ("06_left_mid",      0.00,  0.07,  0.005,  -2.0,  22.0),
    ("07_left_down",     0.02,  0.07, -0.015, -22.0, -20.0),
    ("08_left_up",      -0.03,  0.06,  0.025,  14.0,  28.0),
    ("09_right_mid",     0.00, -0.07,  0.005,  -2.0, -20.0),
    ("10_right_down",    0.02, -0.07, -0.015, -22.0,  22.0),
    ("11_right_up",     -0.03, -0.06,  0.025,  14.0, -24.0),
    ("12_far_low",       0.05,  0.02, -0.020, -14.0,  15.0),
    ("13_near_high",    -0.05, -0.02,  0.030,  12.0,  20.0),
    ("14_far_roll_p",    0.04, -0.04, -0.005,   6.0,  36.0),
    ("15_near_roll_n",  -0.04,  0.04,  0.015, -10.0, -32.0),
    ("16_center_twist",  0.01,  0.01, -0.010,  10.0, -26.0),
)


class AutoEyeToHandController:
    """
    Hands-free Autonomous Eye-to-Hand + Tabletop Calibration controller.

    Safety Architecture (works even before camera/table extrinsics are calibrated!):
      1. Calm 5th-order minimum-jerk joint trajectories capped at 0.42x safe velocity & acceleration.
      2. Camera-frame tabletop clearance guard: uses Table ArUco ID 0 + Cube ArUco in the initial
         frame to compute exact physical height above the table and clamp downward sweep offsets.
      3. Camera-frame proximity guard: aborts immediately if any cube ArUco comes within `20 cm`
         of the camera lens (measured directly by PnP + RealSense depth without prior extrinsics).
      4. Live gripper spool slip detection: aborts safely (keeping jaws closed) if cube slips.
      5. Never drops the cube: keeps jaws clamped while parking clear for Table ID 0 and returns
         to the 45-deg Handover Pose holding the cube until the user clicks Release.
    """

    def __init__(
        self,
        session: EyeToHandSession,
        kinematics: Any,
        observe_clear_joints: Sequence[float],
        nominal_xy: Sequence[float] = (0.38, 0.0),
        table_z: float = 0.0,
        safe_vel_limits: Sequence[float] = (0.9, 0.7, 0.9, 1.8, 3.2),
        safe_acc_limits: Sequence[float] = (1.8, 1.4, 1.8, 4.0, 7.0),
        grip_open_rad: float = 0.02,
        grip_clamp_rad: float = 0.53,
    ):
        import threading

        self.session = session
        self.kinematics = kinematics
        self.observe_clear_joints = np.asarray(observe_clear_joints[:5], dtype=np.float64).copy()
        self.nominal_xy = np.asarray(nominal_xy[:2], dtype=np.float64).copy()
        self.table_z = float(table_z)
        self.safe_vel_limits = np.asarray(safe_vel_limits[:5], dtype=np.float64).copy()
        self.safe_acc_limits = np.asarray(safe_acc_limits[:5], dtype=np.float64).copy()
        self.grip_open_rad = float(grip_open_rad)
        self.grip_clamp_rad = float(grip_clamp_rad)

        self._lock = threading.Lock()
        self.state: AutoHandEyeState = AutoHandEyeState.IDLE
        self.message: str = "Idle"
        self.min_camera_dist_m: float = 0.20

        # Active joint-space min-jerk segment
        self._q_start: np.ndarray = np.zeros(5, dtype=np.float64)
        self._q_goal: np.ndarray = np.zeros(5, dtype=np.float64)
        self._g_start: float = self.grip_open_rad
        self._g_goal: float = self.grip_open_rad
        self._seg_elapsed_s: float = 0.0
        self._seg_duration_s: float = 1.5
        self._state_elapsed_s: float = 0.0
        self._slip_accum_s: float = 0.0

        # Sweep state
        self._q_handover_ref: np.ndarray = self.compute_default_handover_joints()
        self._waypoints: List[Tuple[str, np.ndarray]] = []
        self._wp_idx: int = 0
        self._captured_waypoints: int = 0
        self._skipped_waypoints: int = 0
        self._initial_table_height_m: Optional[float] = None

        # Per-waypoint vision averaging buffers (filled by vision thread!)
        self._cap_q_samples: List[np.ndarray] = []
        self._cap_corners_by_id: Dict[int, List[np.ndarray]] = {}
        self._cap_depth_diffs_by_id: Dict[int, List[float]] = {}
        self._cap_last_K: Optional[np.ndarray] = None
        self._cap_last_dist: Optional[np.ndarray] = None
        self._cap_last_depth: Optional[np.ndarray] = None
        self._cap_done_flag: bool = False
        self._precheck_cube_seen: bool = False
        self._precheck_min_z_cam: float = 999.0
        self._live_min_z_cam: float = 999.0

        # Async solver / table-calibration hooks & flags (avoid blocking 100 Hz control loop!)
        self._solve_thread_started: bool = False
        self._solve_done: bool = False
        self._solve_error: Optional[str] = None
        self._table_thread_started: bool = False
        self._table_done: bool = False
        self._table_error: Optional[str] = None
        self._on_solve_camera_cb: Optional[Callable[[], None]] = None
        self._on_calibrate_table_cb: Optional[Callable[[], None]] = None

    @property
    def is_active(self) -> bool:
        return self.state not in (
            AutoHandEyeState.IDLE,
            AutoHandEyeState.WAITING_FOR_CUBE,
            AutoHandEyeState.DONE_HOLDING_CUBE,
            AutoHandEyeState.ERROR,
        )

    @property
    def is_driving_arm(self) -> bool:
        return self.state in (
            AutoHandEyeState.MOVING_TO_HANDOVER,
            AutoHandEyeState.CLAMPING,
            AutoHandEyeState.PRECHECK,
            AutoHandEyeState.SWEEP_MOVING,
            AutoHandEyeState.SWEEP_CAPTURE,
            AutoHandEyeState.SOLVING_CAMERA,
            AutoHandEyeState.PARK_FOR_TABLE,
            AutoHandEyeState.CAPTURE_TABLE,
            AutoHandEyeState.RETURN_HANDOVER,
        )

    def compute_default_handover_joints(self) -> np.ndarray:
        """Compute comfortable 45-deg Handover Pose where both Front (ID 1) and Top (ID 2) face camera."""
        p_hand = np.array([float(self.nominal_xy[0]), float(self.nominal_xy[1]), self.table_z + 0.082], dtype=np.float64)
        return self.kinematics.solve_5dof_pose(p_hand, pitch_beta_deg=45.0, roll_gamma_deg=0.0)

    def _begin_move(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        g_from: float,
        g_to: float,
        min_duration_s: float = 1.35,
        speed_scale: float = 0.42,
    ) -> None:
        self._q_start = np.asarray(q_from[:5], dtype=np.float64).copy()
        self._q_goal = np.asarray(q_to[:5], dtype=np.float64).copy()
        self._g_start = float(g_from)
        self._g_goal = float(g_to)
        self._seg_elapsed_s = 0.0
        dq = np.abs(self._q_goal - self._q_start)
        tv = float(np.max(1.875 * dq / np.maximum(self.safe_vel_limits * speed_scale, 0.08)))
        ta = float(np.max(np.sqrt(5.7735 * dq / np.maximum(self.safe_acc_limits * speed_scale, 0.12))))
        self._seg_duration_s = max(float(min_duration_s), tv, ta)

    def _clear_capture_buffers(self) -> None:
        self._cap_q_samples.clear()
        self._cap_corners_by_id.clear()
        self._cap_depth_diffs_by_id.clear()
        self._cap_done_flag = False

    def start_handover(self, current_q: np.ndarray, current_grip: float) -> None:
        """Move arm smoothly to the 45-deg Handover Pose with open jaws so user can load the cube."""
        with self._lock:
            self.session.active = True
            self.session.auto_capture = False
            self._q_handover_ref = self.compute_default_handover_joints()
            self._begin_move(current_q, self._q_handover_ref, current_grip, self.grip_open_rad, min_duration_s=1.8, speed_scale=0.50)
            self.state = AutoHandEyeState.MOVING_TO_HANDOVER
            self._state_elapsed_s = 0.0
            self.message = "Moving to 45-deg Handover Pose (jaws opening)..."
            self.session._status_hint = self.message

    def start_auto_sweep(
        self,
        current_q: np.ndarray,
        current_grip: float,
        on_solve_camera: Callable[[], None],
        on_calibrate_table: Callable[[], None],
    ) -> None:
        """
        Clamp the calibration cube at the arm's CURRENT pose (usually the 45-deg Handover Pose),
        verify initial ArUco visibility & table clearance, sweep 16 diverse poses, solve camera
        extrinsics (2-marker free-placement BA), park clear to calibrate table & save, and return!
        """
        with self._lock:
            self.session.reset(
                cube_marker_ids=self.session.cube_marker_ids,
                cube_marker_size_m=self.session.cube_marker_size_m,
                table_marker_id=self.session.table_marker_id,
                table_marker_size_m=self.session.table_marker_size_m,
            )
            self.session.active = True
            self.session.auto_capture = False
            self._on_solve_camera_cb = on_solve_camera
            self._on_calibrate_table_cb = on_calibrate_table

            self._q_handover_ref = np.asarray(current_q[:5], dtype=np.float64).copy()
            self._waypoints.clear()
            self._wp_idx = 0
            self._captured_waypoints = 0
            self._skipped_waypoints = 0
            self._initial_table_height_m = None
            self._precheck_cube_seen = False
            self._precheck_min_z_cam = 999.0
            self._live_min_z_cam = 999.0
            self._slip_accum_s = 0.0
            self._solve_thread_started = False
            self._solve_done = False
            self._solve_error = None
            self._table_thread_started = False
            self._table_done = False
            self._table_error = None
            self._clear_capture_buffers()

            self._begin_move(
                self._q_handover_ref,
                self._q_handover_ref,
                current_grip,
                self.grip_clamp_rad,
                min_duration_s=0.90,
                speed_scale=0.45,
            )
            self.state = AutoHandEyeState.CLAMPING
            self._state_elapsed_s = 0.0
            self.message = "Clamping 2-sticker calibration cube firmly..."
            self.session._status_hint = self.message

    def stop(self, reason: str = "Stopped by user") -> None:
        with self._lock:
            self.state = AutoHandEyeState.IDLE
            self.message = reason
            self.session._status_hint = reason

    def _build_safe_sweep_waypoints(self) -> List[Tuple[str, np.ndarray]]:
        """
        Build diverse 5-DoF sweep waypoints relative to the arm's actual initial Handover Pose,
        clamping downward Z strictly using live camera-frame table height (when Table ID 0 is seen)
        and filtering every candidate against kinematics/elbow-up/safety limits.
        """
        p0, b0, g0 = self.kinematics.decompose_5dof_pose(self._q_handover_ref)

        # Camera-frame table clearance bound (works with ZERO prior extrinsics!)
        min_allowed_dz = -0.025
        if self._initial_table_height_m is not None:
            # Leave at least 55 mm between cube center and table plane (~26 mm under bottom cube corner)
            safe_drop = max(0.0, float(self._initial_table_height_m) - 0.055)
            min_allowed_dz = -min(0.025, safe_drop)

        wps: List[Tuple[str, np.ndarray]] = []
        for lbl, ddx, ddy, ddz, db, dg in DEFAULT_AUTO_SWEEP_REL:
            dz_c = max(float(ddz), min_allowed_dz)
            p_t = np.array(
                [
                    float(np.clip(p0[0] + ddx, 0.27, 0.45)),
                    float(np.clip(p0[1] + ddy, -0.10, 0.10)),
                    float(p0[2] + dz_c),
                ],
                dtype=np.float64,
            )
            beta_t = float(np.clip(b0 + db, 10.0, 68.0))
            gamma_t = float(np.clip(g0 + dg, -48.0, 48.0))
            q_wp = self.kinematics.solve_5dof_pose(p_t, pitch_beta_deg=beta_t, roll_gamma_deg=gamma_t)

            # Strict elbow-up & hardware safety check (allow sweep even if stale camera_keepout is off;
            # live Z_cam >= 20 cm guard handles physical lens proximity directly in camera frame!)
            if float(q_wp[2]) < 0.25:
                continue
            chk = self.kinematics.check_configuration_safety(
                q_wp,
                gripper_rad=self.grip_clamp_rad,
                table_z_m=self.table_z,
                min_clearance_m=0.012,
            )
            if not chk.is_safe:
                continue
            wps.append((lbl, q_wp))

        if not wps:
            wps.append(("01_initial", self._q_handover_ref.copy()))
        return wps

    def on_vision_frame(
        self,
        cube_dets: Dict[int, ArucoDetection],
        table_det: Optional[ArucoDetection],
        depth_m: Optional[np.ndarray],
        K: np.ndarray,
        dist: Optional[np.ndarray],
        q_measured: np.ndarray,
    ) -> None:
        """Called from the 15 Hz vision thread with freshly detected ArUco markers."""
        with self._lock:
            # Update live camera-frame proximity reading across all visible cube markers
            z_vals: List[float] = []
            for d in cube_dets.values():
                z_vals.append(float(d.T_cam_marker[2, 3]))
                if d.rs_depth_m is not None:
                    z_vals.append(float(d.rs_depth_m))
            if z_vals:
                self._live_min_z_cam = min(z_vals)
            else:
                self._live_min_z_cam = 999.0

            if self.state == AutoHandEyeState.PRECHECK:
                clean = {mid: d for mid, d in cube_dets.items() if not d.is_ambiguous}
                if clean:
                    self._precheck_cube_seen = True
                    self._precheck_min_z_cam = min(self._precheck_min_z_cam, self._live_min_z_cam)
                    if table_det is not None and not table_det.is_ambiguous:
                        p_tbl = table_det.T_cam_marker[:3, 3]
                        n_tbl = table_det.T_cam_marker[:3, 2]
                        n_norm = float(np.linalg.norm(n_tbl))
                        if n_norm > 1e-6:
                            n_tbl = n_tbl / n_norm
                            heights = [abs(float(np.dot(d.T_cam_marker[:3, 3] - p_tbl, n_tbl))) for d in clean.values()]
                            if heights:
                                self._initial_table_height_m = float(np.min(heights))
                return

            if self.state == AutoHandEyeState.SWEEP_CAPTURE and not self._cap_done_flag:
                # Wait 0.30s after stopping so arm vibrations settle completely before averaging
                if self._state_elapsed_s < 0.30:
                    return
                clean = {mid: d for mid, d in cube_dets.items() if not d.is_ambiguous}
                if not clean:
                    return
                self._cap_q_samples.append(np.asarray(q_measured[:5], dtype=np.float64).copy())
                self._cap_last_K = np.asarray(K, dtype=np.float64).copy()
                self._cap_last_dist = None if dist is None else np.asarray(dist, dtype=np.float64).copy()
                self._cap_last_depth = depth_m
                for mid, d in clean.items():
                    self._cap_corners_by_id.setdefault(mid, []).append(d.corners_2d.copy())
                    if d.depth_diff_mm is not None:
                        self._cap_depth_diffs_by_id.setdefault(mid, []).append(float(d.depth_diff_mm))

                # Finalize once we have >= 6 frames for at least one visible marker (and >= 0.45s settled)
                best_cnt = max((len(v) for v in self._cap_corners_by_id.values()), default=0)
                if best_cnt >= 6:
                    self._finalize_waypoint_capture_locked()

    def _finalize_waypoint_capture_locked(self) -> int:
        """Average buffered subpixel corners for every visible marker at this waypoint and append samples."""
        self._cap_done_flag = True
        if not self._cap_q_samples or self._cap_last_K is None:
            return 0
        q_avg = np.mean(np.stack(self._cap_q_samples, axis=0), axis=0)
        T_be = self.session._compute_T_base_ee(self.kinematics, q_avg)
        added = 0
        for mid, clist in sorted(self._cap_corners_by_id.items()):
            if len(clist) < 3:
                continue
            corners_avg = np.mean(np.stack(clist, axis=0), axis=0)
            det_avg = solve_marker_pose_from_corners(
                corners_avg,
                self._cap_last_depth,
                self._cap_last_K,
                self._cap_last_dist,
                marker_id=mid,
                marker_size_m=self.session.cube_marker_size_m,
            )
            if det_avg is not None and not det_avg.is_ambiguous:
                dd_list = self._cap_depth_diffs_by_id.get(mid, [])
                med_dd = float(np.median(dd_list)) if dd_list else det_avg.depth_diff_mm
                self.session.samples.append(
                    HandEyeSample(
                        q_rad=q_avg,
                        T_base_ee=T_be,
                        T_cam_marker=det_avg.T_cam_marker,
                        corners_2d=det_avg.corners_2d,
                        reproj_rmse_px=det_avg.reproj_rmse_px,
                        depth_diff_mm=med_dd,
                        marker_id=mid,
                    )
                )
                added += 1
        return added

    def _launch_async(self, fn: Callable[[], None], is_table: bool) -> None:
        import threading

        def _worker() -> None:
            try:
                fn()
                with self._lock:
                    if is_table:
                        self._table_done = True
                    else:
                        self._solve_done = True
            except Exception as exc:
                with self._lock:
                    if is_table:
                        self._table_error = str(exc)
                        self._table_done = True
                    else:
                        self._solve_error = str(exc)
                        self._solve_done = True

        t = threading.Thread(target=_worker, name="auto-hand-eye-worker", daemon=True)
        t.start()

    def step_control(
        self,
        dt_s: float,
        current_q: np.ndarray,
        current_grip: float,
        grasp_check_cb: Optional[Callable[[], Tuple[Optional[bool], str]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Advance the autonomous Eye-to-Hand calibration at 100 Hz.
        Returns `(q_cmd, qd_cmd, grip_cmd)`.
        """
        from .kinematics import min_jerk_scalar

        dt = max(float(dt_s), 1e-4)
        with self._lock:
            q_hold = np.asarray(current_q[:5], dtype=np.float64).copy()
            if not self.is_driving_arm:
                return q_hold, np.zeros(5, dtype=np.float64), float(current_grip)

            self._state_elapsed_s += dt

            # Real-time safety guard during active sweep: check camera lens proximity & cube grip
            if self.state in (AutoHandEyeState.SWEEP_MOVING, AutoHandEyeState.SWEEP_CAPTURE):
                if self._live_min_z_cam < self.min_camera_dist_m:
                    self.state = AutoHandEyeState.ERROR
                    self.message = (
                        f"SAFETY ABORT: Cube came within {self._live_min_z_cam * 100.0:.1f} cm of camera lens "
                        f"(< {self.min_camera_dist_m * 100.0:.0f} cm) — holding safely!"
                    )
                    self.session._status_hint = self.message
                    return q_hold, np.zeros(5, dtype=np.float64), self.grip_clamp_rad
                if grasp_check_cb is not None:
                    held, diag = grasp_check_cb()
                    if held is False:
                        self._slip_accum_s += dt
                        if self._slip_accum_s >= 0.25:
                            self.state = AutoHandEyeState.ERROR
                            self.message = f"SAFETY ABORT: Calibration cube slipped ({diag}) — stopped safely!"
                            self.session._status_hint = self.message
                            return q_hold, np.zeros(5, dtype=np.float64), self.grip_clamp_rad
                    else:
                        self._slip_accum_s = max(0.0, self._slip_accum_s - 0.5 * dt)

            # Evaluate active 5th-order min-jerk segment
            if self.state in (
                AutoHandEyeState.MOVING_TO_HANDOVER,
                AutoHandEyeState.CLAMPING,
                AutoHandEyeState.SWEEP_MOVING,
                AutoHandEyeState.PARK_FOR_TABLE,
                AutoHandEyeState.RETURN_HANDOVER,
            ):
                self._seg_elapsed_s += dt
                T = max(self._seg_duration_s, 1e-3)
                u = min(self._seg_elapsed_s / T, 1.0)
                s, ds_du = min_jerk_scalar(u)
                q_cmd = self._q_start + s * (self._q_goal - self._q_start)
                qd_cmd = (ds_du / T) * (self._q_goal - self._q_start)
                grip_cmd = self._g_start + s * (self._g_goal - self._g_start)

                if u >= 1.0:
                    if self.state == AutoHandEyeState.MOVING_TO_HANDOVER:
                        self.state = AutoHandEyeState.WAITING_FOR_CUBE
                        self._state_elapsed_s = 0.0
                        self.message = "At 45-deg Handover Pose! Place 2-sticker cube in jaws (ID1 Front, ID2 Top), then click '2. Clamp & Auto-Calibrate'."
                        self.session._status_hint = self.message
                    elif self.state == AutoHandEyeState.CLAMPING:
                        if grasp_check_cb is not None:
                            held, diag = grasp_check_cb()
                            if held is False:
                                self.state = AutoHandEyeState.ERROR
                                self.message = f"No cube detected in jaws ({diag}) — place cube in gripper and retry!"
                                self.session._status_hint = self.message
                                return q_cmd, np.zeros(5, dtype=np.float64), self.grip_open_rad
                        self.state = AutoHandEyeState.PRECHECK
                        self._state_elapsed_s = 0.0
                        self.message = "Verifying initial cube stickers (ID 1/2) & table ArUco (ID 0)..."
                        self.session._status_hint = self.message
                    elif self.state == AutoHandEyeState.SWEEP_MOVING:
                        self.state = AutoHandEyeState.SWEEP_CAPTURE
                        self._state_elapsed_s = 0.0
                        self._clear_capture_buffers()
                        wp_lbl = self._waypoints[self._wp_idx][0]
                        self.message = f"Auto-Cal Pose {self._wp_idx + 1}/{len(self._waypoints)} ({wp_lbl}): settling & capturing..."
                        self.session._status_hint = self.message
                    elif self.state == AutoHandEyeState.PARK_FOR_TABLE:
                        self.state = AutoHandEyeState.CAPTURE_TABLE
                        self._state_elapsed_s = 0.0
                        self.message = "Arm clear of table — reading Table ArUco ID 0 & calibrating table height..."
                        self.session._status_hint = self.message
                    elif self.state == AutoHandEyeState.RETURN_HANDOVER:
                        self.state = AutoHandEyeState.DONE_HOLDING_CUBE
                        self._state_elapsed_s = 0.0
                        res = self.session.hand_eye_result
                        tbl = self.session.table_result
                        ang_txt = (
                            f" | Face1<->Face2={res.inter_marker_normal_angle_deg:.1f}deg"
                            if (res is not None and res.inter_marker_normal_angle_deg is not None)
                            else ""
                        )
                        tbl_txt = f" | BaseZ={tbl.base_offset_z_m*1000:+.1f}mm" if tbl is not None else ""
                        q_txt = (
                            f"{res.quality} ({res.reproj_rmse_px:.2f}px, {res.trans_rmse_mm:.1f}mm{ang_txt}{tbl_txt})"
                            if res is not None
                            else "Done"
                        )
                        self.message = f"AUTO-CALIBRATION SAVED! {q_txt} — Hold cube & click Release."
                        self.session._status_hint = self.message
                return q_cmd, qd_cmd, float(grip_cmd)

            # Stationary states (hold current pose at 100 Hz while checking vision / background solve)
            if self.state == AutoHandEyeState.PRECHECK:
                if self._state_elapsed_s >= 0.65:
                    if not self._precheck_cube_seen:
                        if self._state_elapsed_s >= 2.2:
                            ids_txt = ",".join(str(m) for m in self.session.cube_marker_ids)
                            self.state = AutoHandEyeState.ERROR
                            self.message = (
                                f"Could not see Cube ArUco ID(s) {ids_txt} at start pose — "
                                "check stickers face camera & retry! (Holding cube safely.)"
                            )
                            self.session._status_hint = self.message
                        return self._q_goal.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad

                    self._waypoints = self._build_safe_sweep_waypoints()
                    self._wp_idx = 0
                    tbl_note = (
                        f" (table h={self._initial_table_height_m*1000:.0f}mm)"
                        if self._initial_table_height_m is not None
                        else ""
                    )
                    wp_lbl, wp_q = self._waypoints[0]
                    self._begin_move(self._q_goal, wp_q, self.grip_clamp_rad, self.grip_clamp_rad, min_duration_s=1.0, speed_scale=0.42)
                    self.state = AutoHandEyeState.SWEEP_MOVING
                    self._state_elapsed_s = 0.0
                    self.message = f"Starting {len(self._waypoints)}-pose sweep{tbl_note} -> Pose 1/{len(self._waypoints)} ({wp_lbl})..."
                    self.session._status_hint = self.message
                    return self._q_start.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad
                return self._q_goal.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad

            if self.state == AutoHandEyeState.SWEEP_CAPTURE:
                timed_out = self._state_elapsed_s >= 1.85
                if self._cap_done_flag or timed_out:
                    if not self._cap_done_flag:
                        added = self._finalize_waypoint_capture_locked()
                    else:
                        added = 1
                    if added > 0:
                        self._captured_waypoints += 1
                    else:
                        self._skipped_waypoints += 1

                    self._wp_idx += 1
                    if self._wp_idx < len(self._waypoints):
                        wp_lbl, wp_q = self._waypoints[self._wp_idx]
                        self._begin_move(self._q_goal, wp_q, self.grip_clamp_rad, self.grip_clamp_rad, min_duration_s=1.35, speed_scale=0.42)
                        self.state = AutoHandEyeState.SWEEP_MOVING
                        self._state_elapsed_s = 0.0
                        self.message = (
                            f"Moving to Pose {self._wp_idx + 1}/{len(self._waypoints)} ({wp_lbl}) | "
                            f"Obs: {len(self.session.samples)}"
                        )
                        self.session._status_hint = self.message
                        return self._q_start.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad
                    else:
                        self.state = AutoHandEyeState.SOLVING_CAMERA
                        self._state_elapsed_s = 0.0
                        self.message = f"Sweep done ({len(self.session.samples)} obs)! Solving 2-marker Eye-to-Hand..."
                        self.session._status_hint = self.message
                return self._q_goal.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad

            if self.state == AutoHandEyeState.SOLVING_CAMERA:
                if not self._solve_thread_started and self._on_solve_camera_cb is not None:
                    self._solve_thread_started = True
                    self._launch_async(self._on_solve_camera_cb, is_table=False)
                if self._solve_done:
                    if self._solve_error is not None:
                        self.state = AutoHandEyeState.ERROR
                        self.message = f"Camera solve failed: {self._solve_error} (Holding cube safely.)"
                        self.session._status_hint = self.message
                    else:
                        self._begin_move(
                            self._q_goal,
                            self.observe_clear_joints,
                            self.grip_clamp_rad,
                            self.grip_clamp_rad,
                            min_duration_s=1.8,
                            speed_scale=0.45,
                        )
                        self.state = AutoHandEyeState.PARK_FOR_TABLE
                        self._state_elapsed_s = 0.0
                        self.message = "Camera solved! Pulling clear (still holding cube) to calibrate Table ID 0..."
                        self.session._status_hint = self.message
                        return self._q_start.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad
                return self._q_goal.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad

            if self.state == AutoHandEyeState.CAPTURE_TABLE:
                if self._state_elapsed_s >= 0.90 and not self._table_thread_started and self._on_calibrate_table_cb is not None:
                    self._table_thread_started = True
                    self._launch_async(self._on_calibrate_table_cb, is_table=True)
                if self._table_done:
                    if self._table_error is not None:
                        self.state = AutoHandEyeState.ERROR
                        self.message = f"Table calibration warning: {self._table_error} (Camera pose solved; click Release when ready.)"
                        self.session._status_hint = self.message
                    else:
                        self._begin_move(
                            self._q_goal,
                            self._q_handover_ref,
                            self.grip_clamp_rad,
                            self.grip_clamp_rad,
                            min_duration_s=1.8,
                            speed_scale=0.45,
                        )
                        self.state = AutoHandEyeState.RETURN_HANDOVER
                        self._state_elapsed_s = 0.0
                        self.message = "Table calibrated & saved! Returning to Handover Pose (still holding cube)..."
                        self.session._status_hint = self.message
                        return self._q_start.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad
                return self._q_goal.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad

            return self._q_goal.copy(), np.zeros(5, dtype=np.float64), self.grip_clamp_rad

    def status_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.state.value,
                "active": self.is_active,
                "driving": self.is_driving_arm,
                "waypoint_idx": int(self._wp_idx),
                "waypoint_total": int(len(self._waypoints)),
                "captured_waypoints": int(self._captured_waypoints),
                "skipped_waypoints": int(self._skipped_waypoints),
                "initial_table_height_mm": (
                    round(self._initial_table_height_m * 1000.0, 1)
                    if self._initial_table_height_m is not None
                    else None
                ),
                "message": self.message,
            }
