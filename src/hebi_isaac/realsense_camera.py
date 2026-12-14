"""
Unified Intel RealSense D435 RGB-D Camera Interface for NVIDIA Isaac Sim 6.2 & Physical Hardware.

Provides two drop-in interchangeable camera backends sharing the exact same API:
1. `StationaryRealSenseCamera`: Isaac Sim 6.2 RTX GPU RGB-D sensor (`640x480` `uint8` RGB + aligned
   `float32` `distance_to_image_plane` [m]) mounted at `[0.59, -0.21, 0.3255]` looking at `[0.38, 0.0, 0.0285]`
   (`45.0 deg` downward pitch).
2. `RealSenseHardwareCamera`: Physical Intel RealSense D435 driver (`pyrealsense2`) with hardware
   RGB-to-depth alignment, edge-preserving spatial/temporal depth filtering, live factory intrinsics,
   YAML extrinsics loading (`config/solver_sim2real.yaml`), and single-shot tabletop ArUco extrinsics calibration.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

DEFAULT_LOOK_AT = np.array([0.38, 0.00, 0.0285], dtype=np.float64)
DEFAULT_CAM_POS = np.array([0.59, -0.21, 0.3255], dtype=np.float64)

REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FOCAL_LENGTH_MM = 1.93
REALSENSE_H_APERTURE_MM = 2.688
REALSENSE_V_APERTURE_MM = 2.016
REALSENSE_CLIP_NEAR_M = 0.05
REALSENSE_CLIP_FAR_M = 5.00


def compute_lookat_frames(
    camera_pos: np.ndarray,
    look_at: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute orthonormal `(rot_world_usd, rot_world_opencv, pitch_down_deg)` for a camera at
    `camera_pos` looking at `look_at` with horizontal right axis (`world_up = +Z`).
    """
    forward = np.asarray(look_at, dtype=np.float64) - np.asarray(camera_pos, dtype=np.float64)
    dist = float(np.linalg.norm(forward))
    if dist < 1e-6:
        forward = np.array([-0.5, 0.5, -math.sqrt(0.5)], dtype=np.float64)
    else:
        forward = forward / dist

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / right_norm
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)

    rot_world_usd = np.column_stack([right, up, -forward])
    rot_world_opencv = np.column_stack([right, -up, forward])
    horiz_dist = math.hypot(float(forward[0]), float(forward[1]))
    pitch_down_deg = math.degrees(math.atan2(-float(forward[2]), horiz_dist))
    return rot_world_usd, rot_world_opencv, pitch_down_deg


class StationaryRealSenseCamera:
    """
    Stationary Intel RealSense D435 RGB-D Camera in NVIDIA Isaac Sim 6.2 (`45 deg` downward view).
    """

    RIG_PRIM_PATH = "/World/RealSense_D435"
    CAMERA_PRIM_PATH = "/World/RealSense_D435/RGBDCamera"
    STAND_PRIM_PATH = "/World/RealSense_D435_Mount"

    def __init__(
        self,
        stage,
        camera_pos: np.ndarray = DEFAULT_CAM_POS,
        look_at: np.ndarray = DEFAULT_LOOK_AT,
        width: int = REALSENSE_WIDTH,
        height: int = REALSENSE_HEIGHT,
    ):
        self.stage = stage
        self.camera_pos = np.asarray(camera_pos, dtype=np.float64).copy()
        self.look_at = np.asarray(look_at, dtype=np.float64).copy()
        self.width = int(width)
        self.height = int(height)

        (
            self.rot_world_usd,
            self.rot_world_opencv,
            self.pitch_down_deg,
        ) = compute_lookat_frames(self.camera_pos, self.look_at)

        self.sensor = None
        self._last_rgb: Optional[np.ndarray] = None
        self._last_depth: Optional[np.ndarray] = None

        self._build_camera_and_mount()

    def _build_camera_and_mount(self) -> None:
        """Author the USD Camera prim, visual Intel RealSense D435 housing, and desk stand."""
        from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade

        def _make_mat(path: str, rgb: Tuple[float, float, float], roughness: float = 0.35, metallic: float = 0.0):
            mat = UsdShade.Material.Define(self.stage, Sdf.Path(path))
            sh = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{path}/Shader"))
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            return mat

        silver_mat = _make_mat(f"{self.RIG_PRIM_PATH}/Looks/AluminumSilver", (0.76, 0.78, 0.80), roughness=0.25, metallic=0.85)
        glass_mat = _make_mat(f"{self.RIG_PRIM_PATH}/Looks/FrontGlass", (0.04, 0.05, 0.07), roughness=0.08, metallic=0.10)
        lens_mat = _make_mat(f"{self.RIG_PRIM_PATH}/Looks/LensOptic", (0.08, 0.16, 0.28), roughness=0.05, metallic=0.20)
        stand_mat = _make_mat(f"{self.RIG_PRIM_PATH}/Looks/StandBlack", (0.12, 0.13, 0.15), roughness=0.55, metallic=0.30)

        rig_xf = UsdGeom.Xform.Define(self.stage, Sdf.Path(self.RIG_PRIM_PATH))
        Usd.ModelAPI(rig_xf.GetPrim()).SetKind(Kind.Tokens.component)
        rig_xf.ClearXformOpOrder()

        q_xyzw = R.from_matrix(self.rot_world_usd).as_quat()
        rig_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(float(self.camera_pos[0]), float(self.camera_pos[1]), float(self.camera_pos[2]))
        )
        rig_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Quatd(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
        )

        cam = UsdGeom.Camera.Define(self.stage, Sdf.Path(self.CAMERA_PRIM_PATH))
        cam.ClearXformOpOrder()
        cam.CreateFocalLengthAttr(REALSENSE_FOCAL_LENGTH_MM)
        cam.CreateHorizontalApertureAttr(REALSENSE_H_APERTURE_MM)
        cam.CreateVerticalApertureAttr(REALSENSE_V_APERTURE_MM)
        cam.CreateClippingRangeAttr(Gf.Vec2f(REALSENSE_CLIP_NEAR_M, REALSENSE_CLIP_FAR_M))

        body = UsdGeom.Cube.Define(self.stage, Sdf.Path(f"{self.RIG_PRIM_PATH}/HousingBody"))
        body.CreateSizeAttr(1.0)
        body.ClearXformOpOrder()
        body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.015))
        body.AddScaleOp().Set(Gf.Vec3f(0.090, 0.025, 0.025))
        UsdShade.MaterialBindingAPI(body).Bind(silver_mat)

        faceplate = UsdGeom.Cube.Define(self.stage, Sdf.Path(f"{self.RIG_PRIM_PATH}/FrontGlassPlate"))
        faceplate.CreateSizeAttr(1.0)
        faceplate.ClearXformOpOrder()
        faceplate.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0022))
        faceplate.AddScaleOp().Set(Gf.Vec3f(0.086, 0.021, 0.0015))
        UsdShade.MaterialBindingAPI(faceplate).Bind(glass_mat)

        for lens_name, lx, rad in [
            ("Lens_RGB", -0.032, 0.0042),
            ("Lens_IR_Left", -0.015, 0.0038),
            ("Projector_IR", 0.005, 0.0032),
            ("Lens_IR_Right", 0.035, 0.0038),
        ]:
            cyl = UsdGeom.Cylinder.Define(self.stage, Sdf.Path(f"{self.RIG_PRIM_PATH}/{lens_name}"))
            cyl.CreateAxisAttr("Z")
            cyl.CreateRadiusAttr(rad)
            cyl.CreateHeightAttr(0.002)
            cyl.ClearXformOpOrder()
            cyl.AddTranslateOp().Set(Gf.Vec3d(lx, 0.0, 0.0018))
            UsdShade.MaterialBindingAPI(cyl).Bind(lens_mat)

        UsdGeom.Xform.Define(self.stage, Sdf.Path(self.STAND_PRIM_PATH))
        back_mount_world = self.camera_pos + self.rot_world_usd @ np.array([0.0, 0.0, 0.028], dtype=np.float64)

        post_h = max(float(back_mount_world[2]), 0.05)
        post = UsdGeom.Cylinder.Define(self.stage, Sdf.Path(f"{self.STAND_PRIM_PATH}/VerticalMast"))
        post.CreateAxisAttr("Z")
        post.CreateRadiusAttr(0.008)
        post.CreateHeightAttr(post_h)
        post.ClearXformOpOrder()
        post.AddTranslateOp().Set(Gf.Vec3d(float(back_mount_world[0]), float(back_mount_world[1]), post_h * 0.5))
        UsdShade.MaterialBindingAPI(post).Bind(stand_mat)

        foot = UsdGeom.Cylinder.Define(self.stage, Sdf.Path(f"{self.STAND_PRIM_PATH}/BaseFoot"))
        foot.CreateAxisAttr("Z")
        foot.CreateRadiusAttr(0.045)
        foot.CreateHeightAttr(0.006)
        foot.ClearXformOpOrder()
        foot.AddTranslateOp().Set(Gf.Vec3d(float(back_mount_world[0]), float(back_mount_world[1]), 0.003))
        UsdShade.MaterialBindingAPI(foot).Bind(stand_mat)

    def initialize_sensor(self) -> None:
        if self.sensor is not None:
            return
        from isaacsim.sensors.experimental.rtx import CameraSensor

        self.sensor = CameraSensor(
            self.CAMERA_PRIM_PATH,
            resolution=(self.height, self.width),
            annotators=["rgb", "distance_to_image_plane"],
        )

    def get_intrinsics_matrix(self) -> np.ndarray:
        fx = (REALSENSE_FOCAL_LENGTH_MM / REALSENSE_H_APERTURE_MM) * float(self.width)
        fy = fx
        cx = float(self.width) * 0.5
        cy = float(self.height) * 0.5
        return np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def get_extrinsics_cam_to_world(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rot_world_opencv
        T[:3, 3] = self.camera_pos
        return T

    def get_extrinsics_world_to_cam(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        R_cw = self.rot_world_opencv.T
        T[:3, :3] = R_cw
        T[:3, 3] = -(R_cw @ self.camera_pos)
        return T

    def capture_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.sensor is None:
            return None, None
        try:
            rgb_wp, _ = self.sensor.get_data("rgb")
            depth_wp, _ = self.sensor.get_data("distance_to_image_plane")
            rgb = rgb_wp.numpy().copy() if rgb_wp is not None else None
            depth = depth_wp.numpy().squeeze(-1).copy() if depth_wp is not None else None
            if rgb is not None and rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            if rgb is not None:
                self._last_rgb = rgb
            if depth is not None:
                self._last_depth = depth
            return rgb, depth
        except Exception:
            return self._last_rgb, self._last_depth

    def deproject_pixel_to_world(self, u: float, v: float, depth_m: float) -> np.ndarray:
        K = self.get_intrinsics_matrix()
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        p_cam = np.array(
            [
                (float(u) - cx) * float(depth_m) / fx,
                (float(v) - cy) * float(depth_m) / fy,
                float(depth_m),
            ],
            dtype=np.float64,
        )
        return self.camera_pos + (self.rot_world_opencv @ p_cam)


class RealSenseHardwareCamera:
    """
    Physical Intel RealSense D435 RGB-D Camera Driver (`pyrealsense2`) for Sim-to-Real Deployment.

    Drop-in replacement for `StationaryRealSenseCamera` so `RubiksCubePoseEstimator` and
    `CubeStateAggregator` run unmodified on the physical setup.
    """

    def __init__(
        self,
        width: int = REALSENSE_WIDTH,
        height: int = REALSENSE_HEIGHT,
        fps: int = 30,
        camera_pos: np.ndarray = DEFAULT_CAM_POS,
        look_at: np.ndarray = DEFAULT_LOOK_AT,
        extrinsics_T_world_cam: Optional[np.ndarray] = None,
        serial_number: Optional[str] = None,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial_number = serial_number

        if extrinsics_T_world_cam is not None:
            T = np.asarray(extrinsics_T_world_cam, dtype=np.float64)
            self.camera_pos = T[:3, 3].copy()
            self.rot_world_opencv = T[:3, :3].copy()
            fwd = self.rot_world_opencv[:, 2]
            self.pitch_down_deg = math.degrees(math.atan2(-float(fwd[2]), math.hypot(float(fwd[0]), float(fwd[1]))))
        else:
            self.camera_pos = np.asarray(camera_pos, dtype=np.float64).copy()
            _, self.rot_world_opencv, self.pitch_down_deg = compute_lookat_frames(self.camera_pos, look_at)

        # Default D435 intrinsics until hardware stream starts
        fx = (REALSENSE_FOCAL_LENGTH_MM / REALSENSE_H_APERTURE_MM) * float(self.width)
        self._intrinsics_K = np.array(
            [[fx, 0.0, self.width * 0.5], [0.0, fx, self.height * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._dist_coeffs = np.zeros(5, dtype=np.float64)

        self._rs = None
        self._pipeline = None
        self._align = None
        self._spatial_filter = None
        self._temporal_filter = None
        self._hole_filter = None
        self._depth_scale: float = 0.001
        self._last_rgb: Optional[np.ndarray] = None
        self._last_depth: Optional[np.ndarray] = None

    def initialize_sensor(self) -> bool:
        """Start physical RealSense D435 RGB + aligned Depth streaming with post-processing filters."""
        if self._pipeline is not None:
            return True
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 is required for RealSenseHardwareCamera. Install via `pip install pyrealsense2`."
            ) from exc

        self._rs = rs
        self._pipeline = rs.pipeline()
        cfg = rs.config()
        if self.serial_number:
            cfg.enable_device(str(self.serial_number))
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

        profile = self._pipeline.start(cfg)
        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self._intrinsics_K = np.array(
            [
                [float(intr.fx), 0.0, float(intr.ppx)],
                [0.0, float(intr.fy), float(intr.ppy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._dist_coeffs = np.asarray(intr.coeffs[:5], dtype=np.float64)

        self._align = rs.align(rs.stream.color)
        self._spatial_filter = rs.spatial_filter()
        self._spatial_filter.set_option(rs.option.filter_magnitude, 2)
        self._spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
        self._spatial_filter.set_option(rs.option.filter_smooth_delta, 20)
        self._temporal_filter = rs.temporal_filter()
        self._hole_filter = rs.hole_filling_filter(1)

        # Warm up auto-exposure & temporal depth filter
        for _ in range(15):
            self.capture_rgbd()
        return True

    def stop(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None

    def get_intrinsics_matrix(self) -> np.ndarray:
        return self._intrinsics_K.copy()

    def get_extrinsics_cam_to_world(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rot_world_opencv
        T[:3, 3] = self.camera_pos
        return T

    def get_extrinsics_world_to_cam(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        R_cw = self.rot_world_opencv.T
        T[:3, :3] = R_cw
        T[:3, 3] = -(R_cw @ self.camera_pos)
        return T

    def set_extrinsics_cam_to_world(self, T_world_cam_opencv: np.ndarray) -> None:
        T = np.asarray(T_world_cam_opencv, dtype=np.float64)
        self.camera_pos = T[:3, 3].copy()
        self.rot_world_opencv = T[:3, :3].copy()
        fwd = self.rot_world_opencv[:, 2]
        self.pitch_down_deg = math.degrees(math.atan2(-float(fwd[2]), math.hypot(float(fwd[0]), float(fwd[1]))))

    def capture_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self._pipeline is None:
            return self._last_rgb, self._last_depth
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=200)
            aligned = self._align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                return self._last_rgb, self._last_depth

            if self._spatial_filter is not None:
                depth_frame = self._spatial_filter.process(depth_frame)
            if self._temporal_filter is not None:
                depth_frame = self._temporal_filter.process(depth_frame)
            if self._hole_filter is not None:
                depth_frame = self._hole_filter.process(depth_frame)

            rgb = np.asanyarray(color_frame.get_data(), dtype=np.uint8).copy()
            depth_m = np.asanyarray(depth_frame.get_data(), dtype=np.float32) * float(self._depth_scale)
            self._last_rgb = rgb
            self._last_depth = depth_m
            return rgb, depth_m
        except Exception:
            return self._last_rgb, self._last_depth

    def deproject_pixel_to_world(self, u: float, v: float, depth_m: float) -> np.ndarray:
        K = self.get_intrinsics_matrix()
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        p_cam = np.array(
            [
                (float(u) - cx) * float(depth_m) / fx,
                (float(v) - cy) * float(depth_m) / fy,
                float(depth_m),
            ],
            dtype=np.float64,
        )
        return self.camera_pos + (self.rot_world_opencv @ p_cam)

    def calibrate_extrinsics_from_aruco(
        self,
        marker_size_m: float = 0.080,
        marker_world_center: Tuple[float, float, float] = (0.38, 0.0, 0.0),
        marker_id: int = 0,
        save_to_yaml: Optional[Path] = None,
    ) -> Optional[np.ndarray]:
        """
        One-shot camera-to-robot tabletop extrinsics calibration using a printed ArUco marker
        (`DICT_4X4_50`, `id=marker_id`) placed flat at `marker_world_center` (`+X` forward, `+Y` left, `+Z` up).
        """
        rgb, _ = self.capture_rgbd()
        if rgb is None:
            return None

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        det_params = cv2.aruco.DetectorParameters()
        det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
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

        h = float(marker_size_m) * 0.5
        cx_w, cy_w, cz_w = marker_world_center
        # OpenCV SOLVEPNP_IPPE_SQUARE requires canonical marker-centered Z=0 corners:
        # top-left (-h,+h,0), top-right (+h,+h,0), bottom-right (+h,-h,0), bottom-left (-h,-h,0)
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

        # Marker frame (+Y_m = forward +X_w, +X_m = right -Y_w, +Z_m = up +Z_w) -> World frame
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

        if save_to_yaml is not None and Path(save_to_yaml).exists():
            import yaml

            with Path(save_to_yaml).open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            data.setdefault("camera", {})["real_extrinsics_T_world_cam"] = T_world_cam.tolist()
            with Path(save_to_yaml).open("w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)

        return T_world_cam
