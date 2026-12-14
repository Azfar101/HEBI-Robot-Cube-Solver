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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    if rgb is None:
        return None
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
        return None

    target_corners = None
    for c, i in zip(corners, ids.flatten()):
        if int(i) == int(marker_id):
            target_corners = c.reshape(4, 2).astype(np.float64)
            break
    if target_corners is None:
        return None

    return solve_marker_pose_from_corners(
        corners_2d=target_corners,
        depth_m=depth_m,
        K=K,
        dist_coeffs=dist_coeffs,
        marker_id=marker_id,
        marker_size_m=marker_size_m,
        max_reproj_px=max_reproj_px,
    )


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


@dataclass
class HandEyeResult:
    T_base_cam: np.ndarray          # (4, 4) robot base <- camera (OpenCV optical frame)
    T_ee_marker: np.ndarray         # (4, 4) end-effector <- marker (constant rigid grip)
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


def _evaluate_hand_eye_candidate(
    T_base_cam: np.ndarray,
    T_base_ee_list: Sequence[np.ndarray],
    T_cam_marker_list: Sequence[np.ndarray],
    corners_list: Sequence[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given candidate `T_base_cam`, compute the implied `T_ee_marker` at every sample,
    its robust consensus `T_ee_marker_mean`, and per-sample `(trans_err_m, rot_err_deg, reproj_err_px)`.
    """
    T_em_list = [
        invert_se3(T_be) @ T_base_cam @ T_cm
        for T_be, T_cm in zip(T_base_ee_list, T_cam_marker_list)
    ]
    R_mean = mean_rotation_svd([T[:3, :3] for T in T_em_list])
    t_mean = np.median(np.array([T[:3, 3] for T in T_em_list]), axis=0)
    T_em_mean = make_se3(R_mean, t_mean)

    T_cam_base = invert_se3(T_base_cam)
    obj_pts = canonical_square_corners(marker_size_m)

    trans_errs = np.zeros(len(T_em_list), dtype=np.float64)
    rot_errs = np.zeros(len(T_em_list), dtype=np.float64)
    reproj_errs = np.zeros(len(T_em_list), dtype=np.float64)

    for i, (T_be, T_em_i, corners) in enumerate(zip(T_base_ee_list, T_em_list, corners_list)):
        trans_errs[i] = float(np.linalg.norm(T_em_i[:3, 3] - t_mean))
        rot_errs[i] = rotation_angle_deg(T_em_i[:3, :3], R_mean)

        T_cm_pred = T_cam_base @ T_be @ T_em_mean
        rv_pred, _ = cv2.Rodrigues(T_cm_pred[:3, :3])
        tv_pred = T_cm_pred[:3, 3].reshape(3, 1)
        proj, _ = cv2.projectPoints(obj_pts, rv_pred, tv_pred, K, dist)
        reproj_errs[i] = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - corners) ** 2, axis=1))))

    return T_em_mean, trans_errs, rot_errs, reproj_errs


def solve_eye_to_hand(
    samples: Sequence[HandEyeSample],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    marker_size_m: float,
    min_samples: int = 6,
) -> HandEyeResult:
    """
    Solve stationary Eye-to-Hand calibration `T_base_cam` + `T_ee_marker`:
      1. Multi-method OpenCV `cv2.calibrateHandEye` (`PARK`, `HORAUD`, `TSAI`, `DANIILIDIS`).
      2. Automatic gross outlier trimming (preserving at least `min_samples` inliers).
      3. Nonlinear bundle adjustment (`scipy.optimize.least_squares` with `soft_l1`) minimizing
         direct 2D pixel reprojection error across all observed subpixel marker corners.
    """
    n = len(samples)
    if n < min_samples:
        raise ValueError(f"Need at least {min_samples} calibration poses (currently have {n}).")

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).ravel()

    T_be_all = [s.T_base_ee for s in samples]
    T_cm_all = [s.T_cam_marker for s in samples]
    corners_all = [s.corners_2d for s in samples]

    methods = [
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
    ]

    def _run_init(indices: List[int]) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        R_eb_list = []
        t_eb_list = []
        R_cm_list = []
        t_cm_list = []
        for idx in indices:
            T_eb = invert_se3(T_be_all[idx])
            R_eb_list.append(T_eb[:3, :3])
            t_eb_list.append(T_eb[:3, 3].reshape(3, 1))
            R_cm_list.append(T_cm_all[idx][:3, :3])
            t_cm_list.append(T_cm_all[idx][:3, 3].reshape(3, 1))

        best = None
        best_score = float("inf")
        sub_be = [T_be_all[idx] for idx in indices]
        sub_cm = [T_cm_all[idx] for idx in indices]
        sub_c = [corners_all[idx] for idx in indices]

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
                T_em, te, re, pe = _evaluate_hand_eye_candidate(
                    T_bc, sub_be, sub_cm, sub_c, K, dist, marker_size_m
                )
                # Combined robust score: median pixel error + mm + deg
                score = float(np.median(pe)) + 1000.0 * float(np.median(te)) * 0.5 + float(np.median(re))
                if score < best_score:
                    best_score = score
                    best = (mname, T_bc, T_em, te, re, pe)
            except Exception:
                continue

        if best is None:
            raise RuntimeError(
                "Hand-Eye initialization failed. Ensure poses include diverse 3D rotations (pitch, roll, yaw)."
            )
        return best

    all_idx = list(range(n))
    best_name, T_bc_init, T_em_init, te, re, pe = _run_init(all_idx)

    # Stage 2: Outlier rejection if enough samples exist
    inliers = list(all_idx)
    if n >= max(min_samples + 2, 8):
        med_pe = float(np.median(pe))
        med_te = float(np.median(te))
        pe_thresh = max(8.0, 3.5 * med_pe)
        te_thresh = max(0.025, 3.5 * med_te)
        kept = [i for i in range(n) if pe[i] <= pe_thresh and te[i] <= te_thresh]
        if len(kept) >= min_samples and len(kept) < n:
            inliers = kept
            best_name, T_bc_init, T_em_init, te, re, pe = _run_init(inliers)

    # Stage 3: Joint nonlinear 2D corner reprojection refinement
    obj_pts = canonical_square_corners(marker_size_m)
    sub_be = [T_be_all[i] for i in inliers]
    sub_cm = [T_cm_all[i] for i in inliers]
    sub_c = [corners_all[i] for i in inliers]

    rv_bc0, _ = cv2.Rodrigues(T_bc_init[:3, :3])
    tv_bc0 = T_bc_init[:3, 3]
    rv_em0, _ = cv2.Rodrigues(T_em_init[:3, :3])
    tv_em0 = T_em_init[:3, 3]
    x0 = np.concatenate([rv_bc0.ravel(), tv_bc0.ravel(), rv_em0.ravel(), tv_em0.ravel()])

    def _residuals(x: np.ndarray) -> np.ndarray:
        R_bc, _ = cv2.Rodrigues(x[0:3])
        T_bc = make_se3(R_bc, x[3:6])
        T_cb = invert_se3(T_bc)
        R_em, _ = cv2.Rodrigues(x[6:9])
        T_em = make_se3(R_em, x[9:12])

        res_parts = []
        for T_be, corners in zip(sub_be, sub_c):
            T_cm_pred = T_cb @ T_be @ T_em
            rv_p, _ = cv2.Rodrigues(T_cm_pred[:3, :3])
            tv_p = T_cm_pred[:3, 3].reshape(3, 1)
            proj, _ = cv2.projectPoints(obj_pts, rv_p, tv_p, K, dist)
            res_parts.append((proj.reshape(4, 2) - corners).ravel())
        return np.concatenate(res_parts)

    opt = least_squares(_residuals, x0, method="trf", loss="soft_l1", f_scale=1.5, max_nfev=400)
    xf = opt.x
    R_bc_f, _ = cv2.Rodrigues(xf[0:3])
    T_base_cam = make_se3(R_bc_f, xf[3:6])
    R_em_f, _ = cv2.Rodrigues(xf[6:9])
    T_ee_marker = make_se3(R_em_f, xf[9:12])

    # Final diagnostics across inliers
    _, te_f, re_f, pe_f = _evaluate_hand_eye_candidate(
        T_base_cam, sub_be, sub_cm, sub_c, K, dist, marker_size_m
    )
    # Recompute exact corner residuals using refined T_ee_marker directly
    T_cb_f = invert_se3(T_base_cam)
    pe_refined = []
    for T_be, corners in zip(sub_be, sub_c):
        T_cm_pred = T_cb_f @ T_be @ T_ee_marker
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

    depth_diffs = [samples[i].depth_diff_mm for i in inliers if samples[i].depth_diff_mm is not None]
    med_depth_diff_mm = float(np.median(depth_diffs)) if depth_diffs else None

    warnings: List[str] = []
    if len(inliers) < n:
        warnings.append(f"Trimmed {n - len(inliers)} outlier pose(s); kept {len(inliers)}/{n} inliers.")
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
# Live Session Manager (Auto-Capture + Diversity Meter + Overlay)
# ---------------------------------------------------------------------------
class EyeToHandSession:
    """
    Stateful live Eye-to-Hand + Table calibration session used by the Control Center UI.
    Handles stillness detection, 5-frame averaging, pose novelty gating, rotation spread metrics,
    and RGB overlay drawing.
    """

    def __init__(
        self,
        cube_marker_id: int = 1,
        cube_marker_size_m: float = 0.035,
        table_marker_id: int = 0,
        table_marker_size_m: float = 0.050,
        target_samples: int = 12,
    ):
        self.cube_marker_id = int(cube_marker_id)
        self.cube_marker_size_m = float(cube_marker_size_m)
        self.table_marker_id = int(table_marker_id)
        self.table_marker_size_m = float(table_marker_size_m)
        self.target_samples = int(target_samples)

        self.active: bool = False
        self.auto_capture: bool = True
        self.samples: List[HandEyeSample] = []
        self.hand_eye_result: Optional[HandEyeResult] = None
        self.table_result: Optional[TableCalibrationResult] = None

        # Rolling stillness & multi-frame averaging buffers
        self._last_q: Optional[np.ndarray] = None
        self._still_since: Optional[float] = None
        self._avg_q: List[np.ndarray] = []
        self._avg_corners: List[np.ndarray] = []
        self._avg_depth_diffs: List[float] = []
        self._last_det: Optional[ArucoDetection] = None
        self._last_table_det: Optional[ArucoDetection] = None
        self._status_hint: str = "Idle — click 'Start Calibration' to begin."
        self._last_capture_time: float = 0.0

    def reset(
        self,
        cube_marker_id: Optional[int] = None,
        cube_marker_size_m: Optional[float] = None,
        table_marker_id: Optional[int] = None,
        table_marker_size_m: Optional[float] = None,
    ) -> None:
        if cube_marker_id is not None:
            self.cube_marker_id = int(cube_marker_id)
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
        self._status_hint = "Ready — hold cube in front of camera and pause at ~12 varied angles."

    def _clear_avg_buffer(self) -> None:
        self._still_since = None
        self._avg_q.clear()
        self._avg_corners.clear()
        self._avg_depth_diffs.clear()

    def _is_pose_novel(self, T_base_ee: np.ndarray) -> Tuple[bool, float, float]:
        if not self.samples:
            return True, 999.0, 999.0
        min_rot = min(rotation_angle_deg(T_base_ee[:3, :3], s.T_base_ee[:3, :3]) for s in self.samples)
        min_trans_mm = min(float(np.linalg.norm(T_base_ee[:3, 3] - s.T_base_ee[:3, 3])) * 1000.0 for s in self.samples)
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
        Returns `(cube_det, table_det, captured_new_sample)`.
        """
        det_cube = detect_aruco_marker(
            rgb, depth_m, K, dist, marker_id=self.cube_marker_id, marker_size_m=self.cube_marker_size_m
        )
        det_table = detect_aruco_marker(
            rgb, depth_m, K, dist, marker_id=self.table_marker_id, marker_size_m=self.table_marker_size_m
        )
        self._last_det = det_cube
        self._last_table_det = det_table

        captured = False
        now = time.perf_counter()

        if not self.active:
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

        if det_cube is None:
            self._clear_avg_buffer()
            self._status_hint = f"Searching for Cube ArUco ID {self.cube_marker_id} ({self.cube_marker_size_m*1000:.0f} mm)..."
            return det_cube, det_table, False

        if det_cube.is_ambiguous:
            self._clear_avg_buffer()
            self._status_hint = "Marker is too flat/ambiguous — tilt the cube slightly (~15-40 deg)."
            return det_cube, det_table, False

        if self._still_since is None:
            self._still_since = now

        if (now - self._still_since) < 0.25:
            self._status_hint = "Hold steady..."
            return det_cube, det_table, False

        # Accumulate multi-frame average while steady
        self._avg_q.append(q_now)
        self._avg_corners.append(det_cube.corners_2d)
        if det_cube.depth_diff_mm is not None:
            self._avg_depth_diffs.append(det_cube.depth_diff_mm)

        if self.auto_capture and len(self._avg_q) >= 5 and (now - self._last_capture_time) >= 0.7:
            q_avg = np.mean(np.stack(self._avg_q, axis=0), axis=0)
            T_be = self._compute_T_base_ee(kinematics, q_avg)
            is_new, min_rot, min_trans = self._is_pose_novel(T_be)
            if not is_new:
                self._status_hint = (
                    f"Pose too similar ({min_rot:.0f} deg / {min_trans:.0f} mm from existing). "
                    f"Move & twist wrist to a new angle! ({len(self.samples)}/{self.target_samples})"
                )
                self._avg_q = self._avg_q[-3:]
                self._avg_corners = self._avg_corners[-3:]
                return det_cube, det_table, False

            corners_avg = np.mean(np.stack(self._avg_corners, axis=0), axis=0)
            det_avg = solve_marker_pose_from_corners(
                corners_avg, depth_m, K, dist, marker_id=self.cube_marker_id, marker_size_m=self.cube_marker_size_m
            )
            if det_avg is not None and not det_avg.is_ambiguous:
                med_dd = float(np.median(self._avg_depth_diffs)) if self._avg_depth_diffs else det_avg.depth_diff_mm
                self.samples.append(
                    HandEyeSample(
                        q_rad=q_avg,
                        T_base_ee=T_be,
                        T_cam_marker=det_avg.T_cam_marker,
                        corners_2d=det_avg.corners_2d,
                        reproj_rmse_px=det_avg.reproj_rmse_px,
                        depth_diff_mm=med_dd,
                    )
                )
                self._last_capture_time = now
                self._clear_avg_buffer()
                captured = True
                r_sp, p_sp, y_sp = self.rotation_spread_deg()
                if len(self.samples) >= self.target_samples:
                    self._status_hint = (
                        f"Captured {len(self.samples)} poses! Spread R/P/Y=({r_sp:.0f}/{p_sp:.0f}/{y_sp:.0f} deg). "
                        "Click 'Solve Camera Pose'!"
                    )
                else:
                    self._status_hint = (
                        f"Captured #{len(self.samples)}/{self.target_samples}! Move & tilt to a new angle."
                    )
        else:
            self._status_hint = f"Steady ({len(self._avg_q)}/5 frames) — holding..."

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
        det = detect_aruco_marker(
            rgb, depth_m, K, dist, marker_id=self.cube_marker_id, marker_size_m=self.cube_marker_size_m
        )
        if det is None:
            raise RuntimeError(f"Cube ArUco marker ID {self.cube_marker_id} not visible in frame.")
        if det.is_ambiguous:
            raise RuntimeError("Marker angle is too flat/ambiguous — tilt the cube ~15-40 deg and try again.")
        q_now = np.asarray(q_measured, dtype=np.float64).copy()
        T_be = self._compute_T_base_ee(kinematics, q_now)
        sample = HandEyeSample(
            q_rad=q_now,
            T_base_ee=T_be,
            T_cam_marker=det.T_cam_marker,
            corners_2d=det.corners_2d,
            reproj_rmse_px=det.reproj_rmse_px,
            depth_diff_mm=det.depth_diff_mm,
        )
        self.samples.append(sample)
        self._last_capture_time = time.perf_counter()
        self._clear_avg_buffer()
        self._status_hint = f"Manually captured pose #{len(self.samples)}!"
        return sample

    def draw_overlay(
        self,
        vis_bgr: np.ndarray,
        K: np.ndarray,
        dist: Optional[np.ndarray],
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
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA
            )

        _draw_det(self._last_det, (60, 235, 90), "CUBE")
        _draw_det(self._last_table_det, (240, 220, 60), "TABLE")

        # Top HUD bar
        cv2.rectangle(out, (0, 0), (out.shape[1], 46), (18, 22, 28), -1)
        r_sp, p_sp, y_sp = self.rotation_spread_deg()
        hdr = f"EYE-TO-HAND CAL | Poses: {len(self.samples)}/{self.target_samples} | R/P/Y span: {r_sp:.0f}/{p_sp:.0f}/{y_sp:.0f} deg"
        cv2.putText(out, hdr, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(out, self._status_hint[:84], (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 235, 215), 1, cv2.LINE_AA)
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
        return {
            "active": self.active,
            "auto_capture": self.auto_capture,
            "num_samples": len(self.samples),
            "target_samples": self.target_samples,
            "cube_marker_id": self.cube_marker_id,
            "cube_marker_mm": round(self.cube_marker_size_m * 1000.0, 1),
            "table_marker_id": self.table_marker_id,
            "table_marker_mm": round(self.table_marker_size_m * 1000.0, 1),
            "cube_visible": self._last_det is not None,
            "table_visible": self._last_table_det is not None,
            "spread_deg": [round(r_sp, 1), round(p_sp, 1), round(y_sp, 1)],
            "hint": self._status_hint,
            "hand_eye": res_summary,
            "table": tbl_summary,
        }
