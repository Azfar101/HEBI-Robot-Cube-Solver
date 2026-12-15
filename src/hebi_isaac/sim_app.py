"""
Interactive NVIDIA Isaac Sim 6.2 & Sim-to-Real Environment for the HEBI Robotics A-2085-05G Arm
(5-DoF X-Series Arm with X5Parallel Gripper, J5 omitted).

Key Guarantees:
1. 100% Pure-Physics Manipulation: `RubiksManipulator` has zero access to `RubiksCube` and drives
   all flips, alignments, scans, and `-45 deg` floor-edge twists strictly through robot arm joint
   targets and PhysX contact.
2. Closed-Loop Intel RealSense D435 Perception: supports both `StationaryRealSenseCamera` (Isaac Sim RTX)
   and `RealSenseHardwareCamera` (`pyrealsense2` physical D435) via identical RGB-D interfaces.
3. Full Sim-to-Real Safety Suite (`HebiRealRobotBridge`): calibrated gripper effort polarity
   (`+1.0 Nm` open, `-5.0 Nm` clamp), velocity feed-forward, measured-angle gravity compensation,
   slew-rate limiting, tabletop collision guard, and Soft E-Stop with UI reset.
"""

from __future__ import annotations

import math
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cube_pose_estimator import (
    CANONICAL_FACE_ORDER,
    CubePoseEstimate,
    CubeStateAggregator,
    RubiksCubePoseEstimator,
)
from .kinematics import (
    ARM_JOINT_NAMES,
    DEFAULT_HOME_POS,
    JOINT_MAX,
    JOINT_MIN,
    OBSERVE_CLEAR_JOINTS,
    HebiKinematics,
    load_sim2real_config,
)
from .manipulator import ManipulationAction, RubiksManipulator
from .real_hardware import ControlBridgeMode, HebiRealRobotBridge
from .realsense_camera import RealSenseHardwareCamera, StationaryRealSenseCamera
from .remote_bridge import RemoteHardwareClient, RemoteHebiRobotBridge, RemoteRealSenseCamera
from .remote_protocol import DEFAULT_BRIDGE_PORT
from .rubiks_cube import RubiksCube, SOLVED_KOCIEMBA_STRING
from .session_recorder import DEFAULT_RECORDINGS_DIR, list_recordings, render_transition_video
from .sim_replay import IsaacSimReplayController

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
URDF_PATH = WORKSPACE_ROOT / "assets" / "urdf" / "A-2085-05G.urdf"
USD_OUT_DIR = WORKSPACE_ROOT / "assets" / "usd"
USD_ASSET_PATH = USD_OUT_DIR / "A-2085-05G" / "A-2085-05G.usda"

# Isaac Sim default render frame delta (60 Hz render -> 4 x 240 Hz PhysX TGS substeps per frame)
SIM_FRAME_DT_S = 1.0 / 60.0


class SimControlMode(str, Enum):
    TARGET_IK = "TARGET_IK"
    MANUAL_JOINTS = "MANUAL_JOINTS"
    AUTO_TRAJECTORY = "AUTO_TRAJECTORY"


def create_ik_target_gizmo(
    stage,
    prim_path: str,
    initial_pos: np.ndarray,
    initial_quat_wxyz: np.ndarray,
    visible: bool = True,
) -> None:
    """Create a visual-only 3D Target Point gizmo (`/World/IK_Target`) with RGB XYZ axes."""
    from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade

    xform = UsdGeom.Xform.Define(stage, Sdf.Path(prim_path))
    prim = xform.GetPrim()
    Usd.ModelAPI(prim).SetKind(Kind.Tokens.component)

    xform.ClearXformOpOrder()
    t_op = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    r_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    t_op.Set(Gf.Vec3d(float(initial_pos[0]), float(initial_pos[1]), float(initial_pos[2])))
    r_op.Set(
        Gf.Quatd(
            float(initial_quat_wxyz[0]),
            float(initial_quat_wxyz[1]),
            float(initial_quat_wxyz[2]),
            float(initial_quat_wxyz[3]),
        )
    )

    def _make_color_material(mat_path: str, rgb: Tuple[float, float, float], opacity: float = 1.0):
        mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
        shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{mat_path}/Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(rgb[0] * 0.4, rgb[1] * 0.4, rgb[2] * 0.4)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.2)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    core_sphere = UsdGeom.Sphere.Define(stage, Sdf.Path(f"{prim_path}/CoreSphere"))
    core_sphere.CreateRadiusAttr(0.022)
    cyan_mat = _make_color_material(f"{prim_path}/Looks/CyanMat", (0.0, 0.9, 1.0))
    UsdShade.MaterialBindingAPI(core_sphere).Bind(cyan_mat)

    axis_specs = [
        ("AxisX", (1.0, 0.15, 0.15), (0.04, 0.0, 0.0), (0.0, 90.0, 0.0)),
        ("AxisY", (0.15, 1.0, 0.15), (0.0, 0.04, 0.0), (-90.0, 0.0, 0.0)),
        ("AxisZ", (0.2, 0.4, 1.0), (0.0, 0.0, 0.04), (0.0, 0.0, 0.0)),
    ]
    for axis_name, rgb, offset, rpy_deg in axis_specs:
        cyl = UsdGeom.Cylinder.Define(stage, Sdf.Path(f"{prim_path}/{axis_name}"))
        cyl.CreateRadiusAttr(0.004)
        cyl.CreateHeightAttr(0.08)
        cyl.ClearXformOpOrder()
        cyl.AddTranslateOp().Set(Gf.Vec3d(*offset))
        cyl.AddRotateXYZOp().Set(Gf.Vec3f(*rpy_deg))
        mat = _make_color_material(f"{prim_path}/Looks/{axis_name}Mat", rgb)
        UsdShade.MaterialBindingAPI(cyl).Bind(mat)

    if not visible:
        UsdGeom.Imageable(prim).MakeInvisible()


class CubePoseVisualizer:
    """Renders real-time 3D wireframe bounding box & axes using `debug_draw` (invisible to RTX sensor)."""

    def __init__(self):
        self._dd = None
        try:
            from isaacsim.util.debug_draw import _debug_draw

            self._dd = _debug_draw.acquire_debug_draw_interface()
        except Exception:
            pass

    def draw_cube_pose(self, pos: np.ndarray, rot_mat: np.ndarray, size_m: float = 0.057) -> None:
        if self._dd is None:
            return
        self._dd.clear_lines()

        starts, ends, colors, widths = [], [], [], []
        h = size_m * 0.5
        local_corners = np.array(
            [
                [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
                [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
            ],
            dtype=np.float64,
        )
        world_corners = pos + (rot_mat @ local_corners.T).T
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        cyan = (0.0, 0.9, 1.0, 1.0)
        for i, j in edges:
            starts.append(world_corners[i].tolist())
            ends.append(world_corners[j].tolist())
            colors.append(cyan)
            widths.append(2.5)

        axis_len = 0.065
        for dir_vec, col in [
            (rot_mat[:, 0], (1.0, 0.15, 0.15, 1.0)),
            (rot_mat[:, 1], (0.15, 1.0, 0.15, 1.0)),
            (rot_mat[:, 2], (0.20, 0.45, 1.0, 1.0)),
        ]:
            starts.append(pos.tolist())
            ends.append((pos + dir_vec * axis_len).tolist())
            colors.append(col)
            widths.append(4.0)

        self._dd.draw_lines(starts, ends, colors, widths)

    def clear(self) -> None:
        if self._dd is not None:
            self._dd.clear_lines()


def create_vision_estimated_cube_visualizer(
    stage,
    prim_path: str = "/World/Vision_Estimated_Cube",
    initial_pos: Tuple[float, float, float] = (0.38, 0.0, 0.0285),
    initial_quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    from pxr import Gf, Kind, Sdf, Usd, UsdGeom

    xform = UsdGeom.Xform.Define(stage, Sdf.Path(prim_path))
    Usd.ModelAPI(xform.GetPrim()).SetKind(Kind.Tokens.component)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(initial_pos[0]), float(initial_pos[1]), float(initial_pos[2]))
    )
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(
            float(initial_quat_wxyz[0]),
            float(initial_quat_wxyz[1]),
            float(initial_quat_wxyz[2]),
            float(initial_quat_wxyz[3]),
        )
    )


def read_xform_world_pose(stage, prim_path: str) -> Tuple[np.ndarray, np.ndarray]:
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return np.zeros(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    world_mtx = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    translation = world_mtx.ExtractTranslation()
    quat = world_mtx.RemoveScaleShear().ExtractRotationQuat()
    imag = quat.GetImaginary()
    pos = np.array([translation[0], translation[1], translation[2]], dtype=np.float64)
    quat_wxyz = np.array([quat.GetReal(), imag[0], imag[1], imag[2]], dtype=np.float64)
    return pos, quat_wxyz


def set_xform_world_pose(stage, prim_path: str, pos: np.ndarray, quat_wxyz: Optional[np.ndarray] = None) -> None:
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    xform = UsdGeom.Xformable(prim)
    for op in xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
        elif quat_wxyz is not None and op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            op.Set(
                Gf.Quatd(
                    float(quat_wxyz[0]),
                    float(quat_wxyz[1]),
                    float(quat_wxyz[2]),
                    float(quat_wxyz[3]),
                )
            )


class HebiIsaacSimulation:
    """
    Complete interactive simulation & Sim-to-Real controller for the HEBI A-2085-05G Rubik's Solver.
    """

    ROBOT_PRIM_PATH = "/World/HEBI_A2085_05G"
    TARGET_PRIM_PATH = "/World/IK_Target"
    VISION_ESTIMATE_PRIM_PATH = "/World/Vision_Estimated_Cube"
    ROBOT_BASE_OFFSET = np.array([0.0, 0.0, 0.02], dtype=np.float64)

    def __init__(
        self,
        simulation_app,
        headless: bool = False,
        show_target_gizmo: bool = True,
        use_real_camera: bool = False,
        remote_host: Optional[str] = None,
        remote_port: Optional[int] = None,
    ):
        self.simulation_app = simulation_app
        self.headless = bool(headless)
        self.show_target_gizmo: bool = bool(show_target_gizmo)
        self.use_real_camera: bool = bool(use_real_camera)

        self.sim2real_cfg = load_sim2real_config()
        rcfg = self.sim2real_cfg.get("robot", {})
        remote_cfg = self.sim2real_cfg.get("remote", {})
        base_off = rcfg.get("base_offset_xyz", [0.0, 0.0, 0.02])
        self.ROBOT_BASE_OFFSET = np.asarray(base_off, dtype=np.float64)

        self.kinematics = HebiKinematics(
            base_offset=tuple(self.ROBOT_BASE_OFFSET),
            enable_gas_spring_comp=bool(rcfg.get("enable_gas_spring_comp", False)),
            gas_spring_offset_nm=rcfg.get("gas_spring_offset_nm", [0.0, -7.0, 0.0, 0.0, 0.0]),
        )

        resolved_host = remote_host if remote_host is not None else remote_cfg.get("host")
        resolved_port = int(remote_port if remote_port is not None else remote_cfg.get("port", DEFAULT_BRIDGE_PORT))
        self.remote_host: Optional[str] = str(resolved_host).strip() if resolved_host else None
        self.remote_port: int = resolved_port
        self.remote_client: Optional[RemoteHardwareClient] = None

        if self.remote_host:
            self.remote_client = RemoteHardwareClient(host=self.remote_host, port=self.remote_port)
            self.remote_client.start(wait_connect_s=2.0)
            self.hardware_bridge: Any = RemoteHebiRobotBridge(self.remote_client, config=self.sim2real_cfg)
        else:
            self.hardware_bridge = HebiRealRobotBridge(config=self.sim2real_cfg)

        self.control_mode: SimControlMode = SimControlMode.TARGET_IK
        self.track_orientation: bool = True

        self.commanded_arm_joints: np.ndarray = DEFAULT_HOME_POS.copy()
        self.commanded_arm_vels: np.ndarray = np.zeros(5, dtype=np.float64)
        self.measured_arm_joints: np.ndarray = DEFAULT_HOME_POS.copy()
        self.gripper_open_rad: float = 0.02

        home_pos, _, home_quat = self.kinematics.forward_kinematics(self.commanded_arm_joints)
        self.target_pos: np.ndarray = home_pos.copy()
        self.target_quat_wxyz: np.ndarray = home_quat.copy()

        self.stage = None
        self.articulation = None
        self._dof_names: List[str] = []
        self._arm_dof_indices: List[int] = []
        self._gripper_dof_map: Dict[str, Tuple[int, float]] = {}
        self._l_finger_dof_idx: Optional[int] = None
        self._r_finger_dof_idx: Optional[int] = None
        self._measured_l_finger_rad: float = 0.02
        self._measured_r_finger_rad: float = 0.02
        self._gripper_pad_phys_mat = None

        self._traj_start_time: float = time.perf_counter()
        self._traj_center: np.ndarray = home_pos.copy()
        self._step_counter: int = 0

        self.rubiks_cube: Optional[RubiksCube] = None
        self.rubiks_manipulator: Optional[RubiksManipulator] = None
        self.realsense_camera: Any = None
        self.cube_pose_estimator: Optional[RubiksCubePoseEstimator] = None
        self.state_aggregator: Optional[CubeStateAggregator] = None
        self.pose_visualizer: CubePoseVisualizer = CubePoseVisualizer()
        self.last_pose_estimate: Optional[CubePoseEstimate] = None
        self.continuous_vision_tracking: bool = True
        self.replay_controller: IsaacSimReplayController = IsaacSimReplayController(self)

        # UI widget handles
        self._ui_window = None
        self._joint_slider_models = []
        self._target_xyz_models = []
        self._gizmo_cb_model = None
        self._gripper_slider_model = None
        self._status_label = None
        self._telemetry_label = None
        self._hw_status_label = None
        self._rubiks_status_label = None
        self._camera_status_label = None
        self._vision_status_label = None
        self._vision_stickers_label = None
        self._full_scan_status_label = None
        self._unwrapped_net_label = None
        self._camera_image_provider = None
        self._replay_session_field = None
        self._replay_status_label = None
        self._replay_sync_cube_cb = None
        self._suppress_ui_callbacks = False

    def setup_scene(self) -> None:
        import sys
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.usd
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

        if str(WORKSPACE_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))
        from import_to_usd import import_urdf_to_usd

        resolved_usd = import_urdf_to_usd(URDF_PATH, USD_OUT_DIR) if not USD_ASSET_PATH.exists() else USD_ASSET_PATH

        self.stage = omni.usd.get_context().get_stage()
        if self.stage is None:
            omni.usd.get_context().new_stage()
            self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)

        world_xform = UsdGeom.Xform.Define(self.stage, Sdf.Path("/World"))
        self.stage.SetDefaultPrim(world_xform.GetPrim())

        # Physics Scene (240 Hz, 4 TGS substeps per 60 Hz frame for rock-solid 27-body rigidity)
        phys_scene = UsdPhysics.Scene.Define(self.stage, Sdf.Path("/World/PhysicsScene"))
        phys_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        phys_scene.CreateGravityMagnitudeAttr().Set(9.81)
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(phys_scene.GetPrim())
        physx_scene.CreateTimeStepsPerSecondAttr().Set(240)
        physx_scene.CreateSolverTypeAttr().Set("TGS")

        self._create_ground_and_pedestal()

        dome = UsdLux.DomeLight.Define(self.stage, Sdf.Path("/World/DomeLight"))
        dome.CreateIntensityAttr(750.0)
        distant = UsdLux.DistantLight.Define(self.stage, Sdf.Path("/World/DistantLight"))
        distant.CreateIntensityAttr(1050.0)
        distant.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 30.0, 0.0))

        stage_utils.add_reference_to_stage(
            str(resolved_usd),
            path=self.ROBOT_PRIM_PATH,
            variants=[("Physics", "physx")],
        )
        robot_xform = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.ROBOT_PRIM_PATH))
        robot_xform.ClearXformOpOrder()
        robot_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(
                float(self.ROBOT_BASE_OFFSET[0]),
                float(self.ROBOT_BASE_OFFSET[1]),
                float(self.ROBOT_BASE_OFFSET[2]),
            )
        )

        # Boost articulation solver iterations & configure hardware-faithful drives + silicone jaw pads
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.ROBOT_PRIM_PATH)):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                pa = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                pa.CreateSolverPositionIterationCountAttr(32)
                pa.CreateSolverVelocityIterationCountAttr(4)
                pa.CreateEnabledSelfCollisionsAttr(False)
                break
        self._configure_robot_drives_and_gripper_pads()

        create_ik_target_gizmo(
            self.stage,
            self.TARGET_PRIM_PATH,
            self.target_pos,
            self.target_quat_wxyz,
            visible=self.show_target_gizmo,
        )

        # Pure passive 27-body Rubik's Cube + Decoupled Physical Manipulator (zero cube reference!)
        self.rubiks_cube = RubiksCube(self.stage)
        self.rubiks_manipulator = RubiksManipulator(self.kinematics, config=self.sim2real_cfg)

        cam_cfg = self.sim2real_cfg.get("camera", {})
        if self.use_real_camera:
            ext = cam_cfg.get("real_extrinsics_T_world_cam")
            ext_arr = np.asarray(ext, dtype=np.float64) if ext is not None else None
            if self.remote_client is not None:
                self.realsense_camera = RemoteRealSenseCamera(
                    self.remote_client,
                    width=int(cam_cfg.get("width", 640)),
                    height=int(cam_cfg.get("height", 480)),
                    fps=int(cam_cfg.get("fps", 30)),
                    extrinsics_T_world_cam=ext_arr,
                )
            else:
                self.realsense_camera = RealSenseHardwareCamera(
                    width=int(cam_cfg.get("width", 640)),
                    height=int(cam_cfg.get("height", 480)),
                    fps=int(cam_cfg.get("fps", 30)),
                    extrinsics_T_world_cam=ext_arr,
                )
            # Also render the visual mount in Isaac Sim so viewport looks complete
            StationaryRealSenseCamera(self.stage)
        else:
            self.realsense_camera = StationaryRealSenseCamera(self.stage)

        ws_cfg = self.sim2real_cfg.get("workspace", {})
        self.cube_pose_estimator = RubiksCubePoseEstimator(
            self.realsense_camera,
            table_z_m=float(ws_cfg.get("table_surface_z_m", 0.0)),
        )
        self.state_aggregator = CubeStateAggregator(
            self.cube_pose_estimator,
            allow_topological_d_inference=True,
        )

        create_vision_estimated_cube_visualizer(
            self.stage,
            self.VISION_ESTIMATE_PRIM_PATH,
            initial_pos=(0.38, 0.0, 0.0285),
        )

        if not self.headless:
            try:
                from isaacsim.core.utils.viewports import set_camera_view

                set_camera_view(
                    eye=np.array([0.65, -0.35, 0.30]),
                    target=np.array([0.38, 0.0, 0.04]),
                    camera_prim_path="/OmniverseKit_Persp",
                )
            except Exception:
                pass

    def _create_ground_and_pedestal(self) -> None:
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

        ground_path = "/World/GroundPlane"
        UsdGeom.Xform.Define(self.stage, Sdf.Path(ground_path))
        plane_mesh = UsdGeom.Plane.Define(self.stage, Sdf.Path(f"{ground_path}/CollisionPlane"))
        plane_mesh.CreateAxisAttr("Z")
        plane_mesh.CreateWidthAttr(6.0)
        plane_mesh.CreateLengthAttr(6.0)
        UsdPhysics.CollisionAPI.Apply(plane_mesh.GetPrim())

        ground_phys_mat = UsdShade.Material.Define(self.stage, Sdf.Path(f"{ground_path}/GroundPhysMat"))
        gp_api = UsdPhysics.MaterialAPI.Apply(ground_phys_mat.GetPrim())
        gp_api.CreateStaticFrictionAttr(0.95)
        gp_api.CreateDynamicFrictionAttr(0.80)
        gp_api.CreateRestitutionAttr(0.02)
        UsdShade.MaterialBindingAPI(plane_mesh).Bind(ground_phys_mat, materialPurpose="physics")

        floor_mat = UsdShade.Material.Define(self.stage, Sdf.Path(f"{ground_path}/FloorMat"))
        shader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{ground_path}/FloorMat/Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.16, 0.18, 0.20))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        floor_mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(plane_mesh).Bind(floor_mat)

        pedestal = UsdGeom.Cylinder.Define(self.stage, Sdf.Path("/World/BasePedestal"))
        pedestal.CreateRadiusAttr(0.065)
        pedestal.CreateHeightAttr(0.02)
        pedestal.ClearXformOpOrder()
        pedestal.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.01))
        UsdShade.MaterialBindingAPI(pedestal).Bind(floor_mat)

    def _configure_robot_drives_and_gripper_pads(self) -> None:
        """
        Configure hardware-faithful HEBI X-Series actuator drives (`Nm/deg`, `Nm`) and replace
        the raw thin/instanced finger mesh & wire-hook colliders with smooth 6 mm analytical
        silicone jaw pads (`SiliconePadCollider`) so the gripper never crushes or clips the cube.
        """
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        pad_mat_path = f"{self.ROBOT_PRIM_PATH}/GripperPadPhysMat"
        pad_mat = UsdShade.Material.Define(self.stage, Sdf.Path(pad_mat_path))
        pm_api = UsdPhysics.MaterialAPI.Apply(pad_mat.GetPrim())
        pm_api.CreateStaticFrictionAttr(1.90)
        pm_api.CreateDynamicFrictionAttr(1.70)
        pm_api.CreateRestitutionAttr(0.01)
        self._gripper_pad_phys_mat = pad_mat

        # USD angular drive units: stiffness [Nm/deg], damping [Nm*s/deg], maxForce [Nm]
        joint_drive_specs = {
            # 5-DoF HEBI X-Series Arm (X8-9, X8-16, X8-9, X5-1, X5-1; matches A-2085-05.xml + peak X5-1 margin)
            "J1_base": (30.0, 1.40, 25.0),
            "J2_shoulder": (42.0, 2.00, 44.0),
            "J3_elbow": (30.0, 1.40, 25.0),
            "J4_wrist1": (12.0, 0.45, 6.5),
            "J6_wrist3": (16.0, 0.45, 6.5),
            # X5Parallel compliant mimic-coupled drives (~30 N gentle torque-capped clamp vs 50,000 N crush!)
            "end_effector_1_input_l_finger": (0.80, 0.06, 0.65),
            "end_effector_1_input_r_finger": (0.80, 0.06, 0.65),
            "end_effector_1_l_outer_linkage_l_gripper": (0.80, 0.06, 0.65),
            "end_effector_1_r_outer_linkage_r_gripper": (0.80, 0.06, 0.65),
            "end_effector_1_center_hub_l_inner_linkage": (0.80, 0.06, 0.65),
            "end_effector_1_center_hub_r_inner_linkage": (0.80, 0.06, 0.65),
        }

        robot_root = self.stage.GetPrimAtPath(self.ROBOT_PRIM_PATH)
        for prim in Usd.PrimRange(robot_root):
            p_name = prim.GetName()

            if p_name in joint_drive_specs:
                stiff, damp, max_f = joint_drive_specs[p_name]
                drv = UsdPhysics.DriveAPI.Get(prim, "angular")
                if not drv:
                    drv = UsdPhysics.DriveAPI.Apply(prim, "angular")
                drv.CreateStiffnessAttr().Set(float(stiff))
                drv.CreateDampingAttr().Set(float(damp))
                drv.CreateMaxForceAttr().Set(float(max_f))

            # Disable 2 mm wire-hook cylinder colliders (`gripper_bend`) & internal 4-bar linkage colliders
            elif p_name in (
                "end_effector_1_l_gripper_bend",
                "end_effector_1_r_gripper_bend",
                "end_effector_1_l_inner_linkage",
                "end_effector_1_r_inner_linkage",
                "end_effector_1_l_outer_linkage",
                "end_effector_1_r_outer_linkage",
                "end_effector_1_center_pinion",
            ):
                for child in list(prim.GetChildren()):
                    has_col = any(
                        d.HasAPI(UsdPhysics.CollisionAPI)
                        for d in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
                    )
                    if has_col:
                        if child.IsInstance():
                            child.SetInstanceable(False)
                        for d in Usd.PrimRange(child):
                            if d.HasAPI(UsdPhysics.CollisionAPI):
                                UsdPhysics.CollisionAPI(d).CreateCollisionEnabledAttr().Set(False)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)

            # Replace instanced convex-hull finger mesh collider with exact 6 mm analytical silicone pad box
            elif p_name in ("end_effector_1_l_gripper", "end_effector_1_r_gripper"):
                for child in list(prim.GetChildren()):
                    if child.GetName() in (
                        "SiliconePadCollider",
                        "end_effector_1_l_gripper_bend",
                        "end_effector_1_r_gripper_bend",
                    ):
                        continue
                    has_col = any(
                        d.HasAPI(UsdPhysics.CollisionAPI)
                        for d in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
                    )
                    if has_col:
                        if child.IsInstance():
                            child.SetInstanceable(False)
                        for d in Usd.PrimRange(child):
                            if d.HasAPI(UsdPhysics.CollisionAPI):
                                UsdPhysics.CollisionAPI(d).CreateCollisionEnabledAttr().Set(False)

                # Analytical SiliconePadCollider aligned to exact PM-2360-02.stl inner face (y=-11.5 mm, tip z=+50.4 mm)
                pad_path = f"{prim.GetPath()}/SiliconePadCollider"
                pad = UsdGeom.Cube.Define(self.stage, Sdf.Path(pad_path))
                pad.CreateSizeAttr(1.0)
                pad.ClearXformOpOrder()
                pad.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, -0.0085, 0.0354))
                pad.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(0.014, 0.006, 0.030))
                UsdGeom.Imageable(pad.GetPrim()).MakeInvisible()

                col_api = UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
                col_api.CreateCollisionEnabledAttr(True)
                px_col = PhysxSchema.PhysxCollisionAPI.Apply(pad.GetPrim())
                px_col.CreateContactOffsetAttr(0.0025)
                px_col.CreateRestOffsetAttr(0.0)
                px_col.CreateTorsionalPatchRadiusAttr(0.008)
                px_col.CreateMinTorsionalPatchRadiusAttr(0.004)
                UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(
                    self._gripper_pad_phys_mat,
                    UsdShade.Tokens.strongerThanDescendants,
                    "physics",
                )

    def initialize_articulation(self) -> None:
        import isaacsim.core.experimental.utils.app as app_utils
        from isaacsim.core.experimental.prims import Articulation
        from pxr import Usd, UsdPhysics

        if self.realsense_camera is not None:
            self.realsense_camera.initialize_sensor()

        art_root_path = self.ROBOT_PRIM_PATH
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.ROBOT_PRIM_PATH)):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                art_root_path = str(prim.GetPath())
                break

        self.articulation = Articulation(art_root_path)
        app_utils.play(commit=True)

        self._dof_names = list(self.articulation.dof_names)
        print(f"[HEBI Sim] Bound Articulation at '{art_root_path}' with {len(self._dof_names)} DOFs:")
        print(f"           DOF names: {self._dof_names}")

        self._arm_dof_indices = [self._dof_names.index(j) for j in ARM_JOINT_NAMES if j in self._dof_names]
        self._l_finger_dof_idx = (
            self._dof_names.index("end_effector_1_input_l_finger")
            if "end_effector_1_input_l_finger" in self._dof_names
            else None
        )
        self._r_finger_dof_idx = (
            self._dof_names.index("end_effector_1_input_r_finger")
            if "end_effector_1_input_r_finger" in self._dof_names
            else None
        )

        gripper_multipliers = {
            "end_effector_1_input_l_finger": 1.0,
            "end_effector_1_input_r_finger": 1.0,
            "end_effector_1_l_outer_linkage_l_gripper": -1.0,
            "end_effector_1_r_outer_linkage_r_gripper": -1.0,
            "end_effector_1_center_hub_l_inner_linkage": 1.0,
            "end_effector_1_center_hub_r_inner_linkage": 1.0,
        }
        self._gripper_dof_map.clear()
        for g_name, mult in gripper_multipliers.items():
            if g_name in self._dof_names:
                self._gripper_dof_map[g_name] = (self._dof_names.index(g_name), mult)

        self._measured_l_finger_rad = float(self.gripper_open_rad)
        self._measured_r_finger_rad = float(self.gripper_open_rad)
        full_init_q = self._build_full_dof_vector(
            self.commanded_arm_joints,
            self.gripper_open_rad,
            sync_parallel_to_measured=False,
        )
        try:
            self.articulation.set_dof_positions([full_init_q])
            self.articulation.set_dof_position_targets([full_init_q])
        except Exception:
            pass

        if self.rubiks_cube is not None:
            self.rubiks_cube.reset_pose()

        for _ in range(15):
            self.simulation_app.update()

        if self.rubiks_cube is not None:
            self.rubiks_cube.reset_pose()

        if not self.headless and self.show_target_gizmo:
            self.select_target_gizmo_in_viewport()
        if not self.headless:
            self._build_control_ui()

    def _build_full_dof_vector(
        self,
        arm_q: np.ndarray,
        gripper_rad: float,
        sync_parallel_to_measured: bool = True,
    ) -> List[float]:
        vec = [0.0] * len(self._dof_names)
        for i, dof_idx in enumerate(self._arm_dof_indices):
            vec[dof_idx] = float(arm_q[i])
        g_target = float(gripper_rad)
        for _, (dof_idx, mult) in self._gripper_dof_map.items():
            vec[dof_idx] = g_target * mult
        return vec

    def read_sim_arm_joints(self) -> np.ndarray:
        try:
            pos_wp = self.articulation.get_dof_positions()
            pos_np = np.asarray(pos_wp.numpy() if hasattr(pos_wp, "numpy") else pos_wp, dtype=np.float64).reshape(-1)
            if self._l_finger_dof_idx is not None:
                self._measured_l_finger_rad = float(pos_np[self._l_finger_dof_idx])
            if self._r_finger_dof_idx is not None:
                self._measured_r_finger_rad = float(pos_np[self._r_finger_dof_idx])
            return np.array([pos_np[idx] for idx in self._arm_dof_indices], dtype=np.float64)
        except Exception:
            return self.commanded_arm_joints.copy()

    def select_target_gizmo_in_viewport(self) -> None:
        if not self.show_target_gizmo:
            self.set_target_gizmo_visibility(True)
        try:
            import omni.usd

            omni.usd.get_context().get_selection().set_selected_prim_paths([self.TARGET_PRIM_PATH], True)
        except Exception:
            pass

    def set_target_gizmo_visibility(self, visible: bool) -> None:
        from pxr import UsdGeom

        self.show_target_gizmo = bool(visible)
        if self.stage is not None:
            prim = self.stage.GetPrimAtPath(self.TARGET_PRIM_PATH)
            if prim.IsValid():
                imageable = UsdGeom.Imageable(prim)
                if self.show_target_gizmo:
                    imageable.MakeVisible()
                else:
                    imageable.MakeInvisible()
                    try:
                        import omni.usd

                        sel = omni.usd.get_context().get_selection()
                        if self.TARGET_PRIM_PATH in sel.get_selected_prim_paths():
                            sel.set_selected_prim_paths([], True)
                    except Exception:
                        pass

        if self._gizmo_cb_model is not None:
            try:
                self._gizmo_cb_model.set_value(self.show_target_gizmo)
            except Exception:
                pass

    def reset_to_home_pose(self) -> None:
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.cancel_all()
        self.commanded_arm_joints = DEFAULT_HOME_POS.copy()
        self.commanded_arm_vels = np.zeros(5, dtype=np.float64)
        self.gripper_open_rad = 0.02
        ee_pos, _, ee_quat = self.kinematics.forward_kinematics(self.commanded_arm_joints)
        self.target_pos = ee_pos.copy()
        self.target_quat_wxyz = ee_quat.copy()
        set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)
        if self.cube_pose_estimator is not None:
            self.cube_pose_estimator.reset_temporal_filter()
        self._sync_ui_widgets(force_all=True)

    def park_arm_camera_clear(self) -> None:
        """Move arm to `OBSERVE_CLEAR_JOINTS` so RealSense D435 has an unobstructed tabletop view."""
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.start_action(ManipulationAction.OBSERVE_CLEAR, latest_estimate=self.last_pose_estimate)

    def sync_target_to_current_ee(self) -> None:
        ee_pos, _, ee_quat = self.kinematics.forward_kinematics(self.measured_arm_joints)
        self.target_pos = ee_pos.copy()
        self.target_quat_wxyz = ee_quat.copy()
        set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)
        self._sync_ui_widgets(force_all=True)

    @staticmethod
    def _solve_kociemba_string(k_str: str) -> Optional[str]:
        if k_str == SOLVED_KOCIEMBA_STRING:
            return ""
        import kociemba

        return kociemba.solve(k_str)

    def _vision_refresh_for_manipulator(self) -> Optional[CubePoseEstimate]:
        """Callback invoked when arm parks at `OBSERVE_CLEAR` during scan or closed-loop solve."""
        if self.cube_pose_estimator is not None:
            self.cube_pose_estimator.reset_temporal_filter()
        if self.rubiks_manipulator is not None and self.rubiks_manipulator._scan_mode_active:
            self.capture_and_aggregate_scan()
            return self.last_pose_estimate
        return self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)

    def step_control(self, dt_s: float = SIM_FRAME_DT_S) -> None:
        """
        Execute one closed-loop control & perception cycle (`dt_s` seconds):
        1. Step passive Rubik's Cube internal detent/contact mechanics (`rubiks_cube.update()`).
        2. Advance `RubiksManipulator` physical trajectories OR interactive IK / Manual / Hardware Teach.
        3. Stream safe joint targets to Isaac Sim `Articulation` AND `HebiRealRobotBridge`.
        """
        self.measured_arm_joints = self.read_sim_arm_joints()

        # 1. Passive Rubik's Cube physics mechanics (detents & contact torsion clutch)
        if self.rubiks_cube is not None:
            self.rubiks_cube.update(dt_s=dt_s)

        # 2. Recorded session reconstruction in Isaac Sim (if active)
        if self.replay_controller.step_pre_physics(dt_s):
            pass

        # 3. Active physical robot manipulation trajectory
        elif self.rubiks_manipulator is not None and self.rubiks_manipulator.is_busy:
            q_cmd, qd_cmd, g_cmd = self.rubiks_manipulator.step(
                dt_s=dt_s,
                current_joints=self.commanded_arm_joints,
                current_grip_rad=self.gripper_open_rad,
                latest_estimate=self.last_pose_estimate,
                aggregator=self.state_aggregator,
                vision_refresh_cb=self._vision_refresh_for_manipulator,
                solve_planner_fn=self._solve_kociemba_string,
                measured_joints=self.measured_arm_joints,
            )
            self.commanded_arm_joints = q_cmd
            self.commanded_arm_vels = qd_cmd
            self.gripper_open_rad = g_cmd

            ee_pos, _, ee_quat = self.kinematics.forward_kinematics(self.commanded_arm_joints)
            self.target_pos = ee_pos
            self.target_quat_wxyz = ee_quat
            set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)

            # Also sample extra settled observations while paused for camera during scan
            if (
                self.rubiks_manipulator.is_paused_for_camera
                and self.rubiks_manipulator._scan_mode_active
                and self.rubiks_manipulator._seg_elapsed_s >= 0.16
            ):
                if self._step_counter % 5 == 0:
                    self.capture_and_aggregate_scan()

            # Mirror manipulation commands to physical HEBI arm if SIM_TO_REAL is active!
            self.hardware_bridge.step_bridge(
                self.commanded_arm_joints,
                self.gripper_open_rad,
                self.kinematics,
                sim_target_velocities=self.commanded_arm_vels,
                dt_s=dt_s,
            )

        # 3. Hardware bridge override (REAL_TO_SIM Teach / Soft E-Stop hold) or SIM_TO_REAL teleop
        elif (
            real_override_q := self.hardware_bridge.step_bridge(
                self.commanded_arm_joints,
                self.gripper_open_rad,
                self.kinematics,
                sim_target_velocities=self.commanded_arm_vels,
                dt_s=dt_s,
            )
        ) is not None:
            self.commanded_arm_joints = real_override_q.copy()
            self.commanded_arm_vels = np.zeros(5, dtype=np.float64)
            ee_pos, _, ee_quat = self.kinematics.forward_kinematics(self.commanded_arm_joints)
            self.target_pos = ee_pos
            self.target_quat_wxyz = ee_quat
            set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)

        elif self.control_mode == SimControlMode.TARGET_IK:
            gizmo_pos, gizmo_quat = read_xform_world_pose(self.stage, self.TARGET_PRIM_PATH)
            self.target_pos = gizmo_pos
            self.target_quat_wxyz = gizmo_quat
            q_prev = self.commanded_arm_joints.copy()
            self.commanded_arm_joints = self.kinematics.solve_ik_realtime(
                target_pos_world=self.target_pos,
                current_joints=self.commanded_arm_joints,
                target_quat_wxyz=self.target_quat_wxyz,
                track_orientation=self.track_orientation,
            )
            self.commanded_arm_vels = (self.commanded_arm_joints - q_prev) / max(dt_s, 1e-3)

        elif self.control_mode == SimControlMode.AUTO_TRAJECTORY:
            t = time.perf_counter() - self._traj_start_time
            omega = 0.9
            dx = 0.08 * math.sin(omega * t)
            dy = 0.14 * math.sin(omega * t) * math.cos(omega * t)
            dz = 0.06 * math.sin(0.5 * omega * t)
            self.target_pos = self._traj_center + np.array([dx, dy, dz], dtype=np.float64)
            set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)
            q_prev = self.commanded_arm_joints.copy()
            self.commanded_arm_joints = self.kinematics.solve_ik_realtime(
                target_pos_world=self.target_pos,
                current_joints=self.commanded_arm_joints,
                target_quat_wxyz=self.target_quat_wxyz,
                track_orientation=self.track_orientation,
            )
            self.commanded_arm_vels = (self.commanded_arm_joints - q_prev) / max(dt_s, 1e-3)

        elif self.control_mode == SimControlMode.MANUAL_JOINTS:
            self.commanded_arm_vels = np.zeros(5, dtype=np.float64)
            ee_pos, _, ee_quat = self.kinematics.forward_kinematics(self.commanded_arm_joints)
            self.target_pos = ee_pos
            self.target_quat_wxyz = ee_quat
            set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)

        full_targets = self._build_full_dof_vector(self.commanded_arm_joints, self.gripper_open_rad)
        self.articulation.set_dof_position_targets([full_targets])

        self._step_counter += 1
        if self.continuous_vision_tracking and (self._step_counter % 4 == 0) and not self.replay_controller.active:
            if not (self.rubiks_manipulator is not None and self.rubiks_manipulator.is_busy):
                self.estimate_cube_pose_from_camera()

        if not self.headless and (self._step_counter % 6 == 0):
            self._ensure_parent_gizmo_selected_if_child_clicked()
            self._update_telemetry_ui()

    def post_render_step(self, dt_s: float = SIM_FRAME_DT_S) -> None:
        """Called right after `sim_app.update()` so RTX RealSense captures match the latest rendered state."""
        if self.replay_controller.active:
            self.replay_controller.step_post_render(dt_s)
            if not self.headless and self._replay_status_label is not None:
                self._replay_status_label.text = self.replay_controller.status_text

    # ------------------------------------------------------------------
    # Docked Control Center UI
    # ------------------------------------------------------------------
    def _build_control_ui(self) -> None:
        import omni.ui as ui

        self._ui_window = ui.Window("HEBI A-2085-05G Rubik's Solver & Sim-to-Real", width=450, height=910)
        with self._ui_window.frame:
            with ui.ScrollingFrame():
                with ui.VStack(spacing=6, style={"margin": 8}):
                    ui.Label(
                        "HEBI A-2085-05G Pure-Physics Rubik's Solver",
                        style={"font_size": 16, "color": 0xFF55CCFF},
                    )
                    self._status_label = ui.Label(
                        "Mode: Follow 3D Target Point (5-DoF Manifold IK)",
                        word_wrap=True,
                        style={"color": 0xFF88FF88},
                    )

                    ui.Separator(height=6)
                    ui.Label("1. Arm Control Mode", style={"font_size": 14, "color": 0xFFFFCC66})
                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Follow 3D Target (IK)", clicked_fn=lambda: self._set_mode(SimControlMode.TARGET_IK))
                        ui.Button("Manual Joint Sliders", clicked_fn=lambda: self._set_mode(SimControlMode.MANUAL_JOINTS))
                        ui.Button("Auto Figure-8", clicked_fn=lambda: self._set_mode(SimControlMode.AUTO_TRAJECTORY))

                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Select Gizmo", clicked_fn=self.select_target_gizmo_in_viewport)
                        ui.Button("Park Camera Clear", clicked_fn=self.park_arm_camera_clear)
                        ui.Button("Reset Home Pose", clicked_fn=self.reset_to_home_pose)

                    with ui.HStack(height=24, spacing=8):
                        ui.Label("Show 3D Target Gizmo:", width=180)
                        gizmo_cb = ui.CheckBox(width=24)
                        gizmo_cb.model.set_value(self.show_target_gizmo)
                        gizmo_cb.model.add_value_changed_fn(
                            lambda m: self.set_target_gizmo_visibility(bool(m.get_value_as_bool()))
                        )
                        self._gizmo_cb_model = gizmo_cb.model

                        ui.Label("Track 5-DoF Orientation:", width=155)
                        orient_cb = ui.CheckBox(width=24)
                        orient_cb.model.set_value(self.track_orientation)
                        orient_cb.model.add_value_changed_fn(
                            lambda m: setattr(self, "track_orientation", bool(m.get_value_as_bool()))
                        )

                    ui.Separator(height=6)
                    ui.Label("2. 3D Target Position [m] (/World/IK_Target)", style={"font_size": 14, "color": 0xFFFFCC66})
                    self._target_xyz_models.clear()
                    for axis_idx, (label_txt, lo, hi) in enumerate(
                        [("Target X [m]", -0.65, 0.65), ("Target Y [m]", -0.65, 0.65), ("Target Z [m]", 0.015, 0.78)]
                    ):
                        with ui.HStack(height=24, spacing=6):
                            ui.Label(label_txt, width=105)
                            slider = ui.FloatSlider(min=lo, max=hi, step=0.002)
                            slider.model.set_value(float(self.target_pos[axis_idx]))
                            slider.model.add_value_changed_fn(
                                lambda m, idx=axis_idx: self._on_target_slider_changed(idx, m.get_value_as_float())
                            )
                            self._target_xyz_models.append(slider.model)

                    ui.Separator(height=6)
                    ui.Label("3. Manual Joint Control [rad] (5-DoF)", style={"font_size": 14, "color": 0xFFFFCC66})
                    self._joint_slider_models.clear()
                    for j_idx, j_name in enumerate(ARM_JOINT_NAMES):
                        with ui.HStack(height=24, spacing=6):
                            ui.Label(f"{j_name}", width=105)
                            j_slider = ui.FloatSlider(min=float(JOINT_MIN[j_idx]), max=float(JOINT_MAX[j_idx]), step=0.01)
                            j_slider.model.set_value(float(self.commanded_arm_joints[j_idx]))
                            j_slider.model.add_value_changed_fn(
                                lambda m, idx=j_idx: self._on_joint_slider_changed(idx, m.get_value_as_float())
                            )
                            self._joint_slider_models.append(j_slider.model)

                    ui.Separator(height=6)
                    ui.Label("4. X5Parallel Gripper (0.02=Open, 0.53=Clamp)", style={"font_size": 14, "color": 0xFFFFCC66})
                    with ui.HStack(height=26, spacing=6):
                        ui.Label("Gripper [rad]", width=95)
                        g_slider = ui.FloatSlider(min=0.0, max=1.05, step=0.01)
                        g_slider.model.set_value(self.gripper_open_rad)
                        g_slider.model.add_value_changed_fn(
                            lambda m: setattr(self, "gripper_open_rad", float(m.get_value_as_float()))
                        )
                        self._gripper_slider_model = g_slider.model
                        ui.Button("Open", width=55, clicked_fn=lambda: self._set_gripper(0.02))
                        ui.Button("Clamp Cube", width=85, clicked_fn=lambda: self._set_gripper(0.53))
                        ui.Button("Close", width=55, clicked_fn=lambda: self._set_gripper(1.05))

                    ui.Separator(height=6)
                    ui.Label("5. Sim-to-Real Hardware Bridge & Safety", style={"font_size": 14, "color": 0xFFFFCC66})
                    self._hw_status_label = ui.Label(
                        f"Hardware: {self.hardware_bridge.last_status_message}",
                        word_wrap=True,
                        style={"color": 0xFFCCCCCC},
                    )
                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Scan Network", clicked_fn=self._on_scan_network)
                        ui.Button("Connect Real Arm", clicked_fn=self._on_connect_real_arm)
                        ui.Button("Disconnect", clicked_fn=self._on_disconnect_real_arm)

                    with ui.HStack(height=28, spacing=6):
                        ui.Button("SIM_ONLY", clicked_fn=lambda: self._set_bridge_mode(ControlBridgeMode.SIM_ONLY))
                        ui.Button("SIM_TO_REAL", clicked_fn=lambda: self._set_bridge_mode(ControlBridgeMode.SIM_TO_REAL))
                        ui.Button("REAL_TO_SIM (Teach)", clicked_fn=lambda: self._set_bridge_mode(ControlBridgeMode.REAL_TO_SIM))

                    with ui.HStack(height=28, spacing=6):
                        ui.Button(
                            "SOFT E-STOP",
                            style={"background_color": 0xFF3333AA},
                            clicked_fn=self._on_trigger_estop,
                        )
                        ui.Button("Clear E-Stop", clicked_fn=self._on_clear_estop)
                        ui.Label("Gas Spring:", width=75)
                        gs_cb = ui.CheckBox(width=22)
                        gs_cb.model.set_value(self.kinematics.enable_gas_spring_comp)
                        gs_cb.model.add_value_changed_fn(
                            lambda m: self._on_gas_spring_toggled(bool(m.get_value_as_bool()))
                        )

                    ui.Separator(height=6)
                    ui.Label("6. Live Kinematics & Tracking Telemetry", style={"font_size": 14, "color": 0xFFFFCC66})
                    self._telemetry_label = ui.Label("", word_wrap=True, style={"font_size": 13, "color": 0xFFDDDDDD})

                    ui.Separator(height=6)
                    ui.Label("7. Pure-Physics Robot Rubik's Manipulation", style={"font_size": 14, "color": 0xFFFFCC66})
                    self._rubiks_status_label = ui.Label(
                        "Status: Solved | Robot: Ready",
                        word_wrap=True,
                        style={"color": 0xFF88FF88},
                    )

                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Scramble (8 Moves)", clicked_fn=self._on_rubik_scramble)
                        ui.Button("Scan & Robot Solve (Full Auto)", clicked_fn=self.start_full_scan_and_solve)
                        ui.Button("Reset Solved", clicked_fn=self._on_rubik_reset)

                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Hover", clicked_fn=lambda: self._trigger_manipulation(ManipulationAction.HOVER))
                        ui.Button("Align Cube", clicked_fn=lambda: self._trigger_manipulation(ManipulationAction.ALIGN_CUBE))
                        ui.Button("Pick & Place", clicked_fn=lambda: self._trigger_manipulation(ManipulationAction.PICK_AND_PLACE))
                        ui.Button("Stop Action", clicked_fn=self._on_cancel_manipulation)

                    ui.Label("Physical Robot Layer Twists (-45° Floor-Edge + Auto Flip):", style={"font_size": 12, "color": 0xFF88DDFF})
                    with ui.HStack(height=26, spacing=4):
                        for mv in ("U", "U'", "D", "D'", "R", "R'"):
                            ui.Button(mv, width=38, clicked_fn=lambda m=mv: self.execute_robot_move(m))
                    with ui.HStack(height=26, spacing=4):
                        for mv in ("L", "L'", "F", "F'", "B", "B'"):
                            ui.Button(mv, width=38, clicked_fn=lambda m=mv: self.execute_robot_move(m))

                    ui.Label("Physical 90° Whole-Cube Flip (Place Face on Floor):", style={"font_size": 12, "color": 0xFFCCCCCC})
                    with ui.HStack(height=26, spacing=4):
                        for fc in ("D", "U", "F", "B", "R", "L"):
                            ui.Button(f"Floor:{fc}", width=58, clicked_fn=lambda f=fc: self.realign_face_to_floor(f))

                    ui.Separator(height=6)
                    ui.Label("8. Intel RealSense D435 RGB-D Perception", style={"font_size": 14, "color": 0xFFFFCC66})
                    if self.use_real_camera and self.remote_host:
                        cam_hdr = f"Sensor: Remote RealSense D435 ({self.remote_host}:{self.remote_port}) | Live RGB-D"
                    elif self.use_real_camera:
                        cam_hdr = "Sensor: Local USB3 RealSense D435 | Live RGB-D"
                    else:
                        cam_hdr = "Sensor: 640x480 Sim RGB-D | Pitch: -45.0 deg | Ready"
                    self._camera_status_label = ui.Label(
                        cam_hdr,
                        word_wrap=True,
                        style={"color": 0xFF88DDFF},
                    )
                    with ui.HStack(height=28, spacing=6):
                        ui.Button(
                            "View RealSense (45°)",
                            clicked_fn=lambda: self.set_viewport_camera(StationaryRealSenseCamera.CAMERA_PRIM_PATH),
                        )
                        ui.Button("View Perspective", clicked_fn=lambda: self.set_viewport_camera("/OmniverseKit_Persp"))

                    self._vision_status_label = ui.Label("Pose: Initializing...", word_wrap=True, style={"color": 0xFF88FF88})
                    self._vision_stickers_label = ui.Label("Visible Faces: ...", word_wrap=True, style={"color": 0xFFDDDD88})
                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Estimate 6D Pose", clicked_fn=self.estimate_cube_pose_from_camera)
                        track_cb = ui.CheckBox(width=24)
                        track_cb.model.set_value(self.continuous_vision_tracking)
                        track_cb.model.add_value_changed_fn(lambda m: setattr(self, "continuous_vision_tracking", bool(m.get_value_as_bool())))
                        ui.Label("Continuous Auto-Track", width=180)

                    with ui.Frame(width=320, height=240):
                        self._camera_image_provider = ui.ByteImageProvider()
                        init_frame = np.zeros((240, 320, 4), dtype=np.uint8)
                        self._camera_image_provider.set_data_array(init_frame, [320, 240])
                        ui.ImageWithProvider(self._camera_image_provider, width=320, height=240)

                    ui.Separator(height=6)
                    ui.Label("9. Autonomous 6-Face (54/54) Vision Scanner & Solver", style={"font_size": 14, "color": 0xFFFFCC66})
                    self._full_scan_status_label = ui.Label(
                        "State: Ready (0/54 stickers). Click 'Scan Full Cube' or 'Scan & Robot Solve'.",
                        word_wrap=True,
                        style={"color": 0xFF88FF88},
                    )
                    with ui.HStack(height=28, spacing=6):
                        ui.Button("Scan Full Cube (54/54)", clicked_fn=self.start_full_cube_scan)
                        ui.Button("Robot Solve Scanned", clicked_fn=self.solve_from_vision_scan)
                        ui.Button("Reset Scan", clicked_fn=self.reset_scan_state)

                    self._unwrapped_net_label = ui.Label(
                        "U: [???|?W?|???]    R: [???|?B?|???]\n"
                        "F: [???|?R?|???]    D: [???|?Y?|???]\n"
                        "L: [???|?G?|???]    B: [???|?O?|???]",
                        word_wrap=True,
                        style={"font_size": 11, "color": 0xFFDDDD88},
                    )

                    ui.Separator(height=6)
                    with ui.CollapsableFrame("10. Recorded Run Reconstruction & POV Video", collapsed=True):
                        with ui.VStack(spacing=5, style={"margin": 4}):
                            self._replay_status_label = ui.Label(
                                "Replay: Idle (pick or enter a session in recordings/)",
                                word_wrap=True,
                                style={"color": 0xFF88DDFF},
                            )
                            recs = list_recordings(DEFAULT_RECORDINGS_DIR)
                            latest_sid = recs[0]["session_id"] if recs else ""
                            with ui.HStack(height=24, spacing=6):
                                ui.Label("Session ID:", width=80)
                                sf = ui.StringField()
                                sf.model.set_value(latest_sid)
                                self._replay_session_field = sf.model
                                ui.Button("Latest", width=60, clicked_fn=self._on_pick_latest_recording)
                            with ui.HStack(height=24, spacing=6):
                                cb_sync = ui.CheckBox(width=24)
                                cb_sync.model.set_value(False)
                                self._replay_sync_cube_cb = cb_sync.model
                                ui.Label("Sync Tabletop Cube Pose (when open)", width=260)
                            with ui.HStack(height=28, spacing=6):
                                ui.Button("Replay (POV Sync)", clicked_fn=lambda: self._on_start_replay("measured"))
                                ui.Button("Replay (Physics Cmd)", clicked_fn=lambda: self._on_start_replay("command"))
                                ui.Button("Stop Replay", clicked_fn=self._on_stop_replay)
                            with ui.HStack(height=28, spacing=6):
                                ui.Button("Export Transition Video (Showcase)", clicked_fn=self._on_export_transition_video)

    def _on_pick_latest_recording(self) -> None:
        recs = list_recordings(DEFAULT_RECORDINGS_DIR)
        if recs and self._replay_session_field is not None:
            self._replay_session_field.set_value(recs[0]["session_id"])
            if self._replay_status_label is not None:
                self._replay_status_label.text = f"Selected latest: {recs[0]['session_id']} ({len(recs)} saved)"
        elif self._replay_status_label is not None:
            self._replay_status_label.text = "No saved recordings found in recordings/."

    def _on_start_replay(self, mode: str) -> None:
        sid = self._replay_session_field.get_value_as_string().strip() if self._replay_session_field is not None else ""
        if not sid:
            if self._replay_status_label is not None:
                self._replay_status_label.text = "Enter or pick a recording session ID first."
            return
        sync_cube = bool(self._replay_sync_cube_cb.get_value_as_bool()) if self._replay_sync_cube_cb is not None else False
        try:
            info = self.replay_controller.load(
                DEFAULT_RECORDINGS_DIR / sid,
                replay_mode=mode,
                sync_cube_tabletop=sync_cube,
                switch_viewport_to_realsense=True,
            )
            if self._replay_status_label is not None:
                self._replay_status_label.text = (
                    f"Replaying {info['session_id']} ({info['replay_mode']}) | {info['duration_s']:.1f}s"
                )
        except Exception as exc:
            if self._replay_status_label is not None:
                self._replay_status_label.text = f"Replay error: {exc}"

    def _on_stop_replay(self) -> None:
        self.replay_controller.stop()
        if self._replay_status_label is not None:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_export_transition_video(self) -> None:
        sid = self._replay_session_field.get_value_as_string().strip() if self._replay_session_field is not None else ""
        if not sid:
            return
        try:
            out = render_transition_video(DEFAULT_RECORDINGS_DIR / sid, style="showcase", show_hud=True)
            if self._replay_status_label is not None:
                self._replay_status_label.text = f"Exported: {out}"
        except Exception as exc:
            if self._replay_status_label is not None:
                self._replay_status_label.text = f"Export error: {exc}"

    # ------------------------------------------------------------------
    # UI & Action Handlers
    # ------------------------------------------------------------------
    def _set_mode(self, mode: SimControlMode) -> None:
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.cancel_all()
        self.control_mode = mode
        if mode == SimControlMode.AUTO_TRAJECTORY:
            self._traj_start_time = time.perf_counter()
            ee_pos, _, _ = self.kinematics.forward_kinematics(self.measured_arm_joints)
            self._traj_center = ee_pos.copy()
        elif mode == SimControlMode.TARGET_IK:
            self.sync_target_to_current_ee()
            self.select_target_gizmo_in_viewport()

        if self._status_label is not None:
            self._status_label.text = f"Mode: {mode.value}"

    def _set_gripper(self, val: float) -> None:
        self.gripper_open_rad = float(val)
        if self._gripper_slider_model is not None:
            self._gripper_slider_model.set_value(float(val))

    def _on_target_slider_changed(self, axis_idx: int, value: float) -> None:
        if self._suppress_ui_callbacks:
            return
        if self.control_mode != SimControlMode.TARGET_IK:
            self.control_mode = SimControlMode.TARGET_IK
        self.target_pos[axis_idx] = value
        set_xform_world_pose(self.stage, self.TARGET_PRIM_PATH, self.target_pos, self.target_quat_wxyz)

    def _on_joint_slider_changed(self, joint_idx: int, value: float) -> None:
        if self._suppress_ui_callbacks:
            return
        if self.control_mode != SimControlMode.MANUAL_JOINTS:
            self._set_mode(SimControlMode.MANUAL_JOINTS)
        self.commanded_arm_joints[joint_idx] = value

    def _on_scan_network(self) -> None:
        self.hardware_bridge.scan_network(wait_time_s=1.5)
        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_connect_real_arm(self) -> None:
        self.hardware_bridge.connect(kinematics=self.kinematics, align_to_pose=self.commanded_arm_joints)
        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_disconnect_real_arm(self) -> None:
        self.hardware_bridge.disconnect()
        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_trigger_estop(self) -> None:
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.cancel_all()
        self.hardware_bridge.trigger_estop("User UI Soft E-Stop")
        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_clear_estop(self) -> None:
        self.hardware_bridge.clear_estop()
        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_gas_spring_toggled(self, enabled: bool) -> None:
        self.kinematics.enable_gas_spring_comp = bool(enabled)
        if hasattr(self.hardware_bridge, "set_gas_spring_enabled"):
            self.hardware_bridge.set_gas_spring_enabled(bool(enabled))

    def shutdown_remote(self) -> None:
        if self.remote_client is not None:
            self.remote_client.stop()

    def _set_bridge_mode(self, mode: ControlBridgeMode) -> None:
        if mode != ControlBridgeMode.SIM_ONLY and not self.hardware_bridge.is_connected:
            self.hardware_bridge.last_status_message = "Connect Real Arm first before enabling SIM_TO_REAL / REAL_TO_SIM."
        else:
            if mode == ControlBridgeMode.SIM_TO_REAL:
                self.hardware_bridge.smooth_move_to(self.commanded_arm_joints, duration_s=2.5, kinematics=self.kinematics)
            self.hardware_bridge.mode = mode
            self.hardware_bridge.last_status_message = f"Active Bridge Mode: {mode.value}"
        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

    def _on_cancel_manipulation(self) -> None:
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.cancel_all()

    def _on_rubik_scramble(self) -> None:
        if self.rubiks_manipulator is not None and self.rubiks_manipulator.is_busy:
            self.rubiks_manipulator.cancel_all()
        if self.rubiks_cube is not None:
            seq = self.rubiks_cube.scramble(num_moves=8)
            self.reset_scan_state()
            if self.cube_pose_estimator is not None:
                self.cube_pose_estimator.reset_temporal_filter()
            if self._rubiks_status_label is not None:
                self._rubiks_status_label.text = f"Tabletop Scrambled: {seq}"

    def _on_rubik_reset(self) -> None:
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.cancel_all()
        if self.rubiks_cube is not None:
            self.rubiks_cube.reset_solved()
            self.reset_scan_state()
            if self.cube_pose_estimator is not None:
                self.cube_pose_estimator.reset_temporal_filter()
            if self._rubiks_status_label is not None:
                self._rubiks_status_label.text = "Status: Reset to Solved on Tabletop"

    def _trigger_manipulation(self, action: ManipulationAction) -> None:
        if self.rubiks_manipulator is not None:
            self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            self.rubiks_manipulator.start_action(action, latest_estimate=self.last_pose_estimate)
            if self._status_label is not None:
                self._status_label.text = f"Robot Action: {action.value}"

    def execute_robot_move(self, move_str: str) -> None:
        if self.rubiks_manipulator is not None:
            self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            self.rubiks_manipulator.start_robotic_move(move_str, latest_estimate=self.last_pose_estimate)
            if self._status_label is not None:
                self._status_label.text = f"Robot Physical Move: {move_str}"

    def execute_robot_solution(self, solution_str: str, optimize_order: bool = True) -> None:
        if self.rubiks_manipulator is not None:
            self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            self.rubiks_manipulator.start_autonomous_solve(
                solution_str,
                latest_estimate=self.last_pose_estimate,
                optimize_order=optimize_order,
            )
            if self._status_label is not None:
                self._status_label.text = f"Robot Solving Physically: {solution_str}"

    def realign_face_to_floor(self, face: str) -> None:
        if self.rubiks_manipulator is not None:
            self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            self.rubiks_manipulator.start_realign_action(face, latest_estimate=self.last_pose_estimate)
            if self._status_label is not None:
                self._status_label.text = f"Robot Flipping Face '{face}' to Floor"

    def start_full_cube_scan(self) -> None:
        if self.cube_pose_estimator is not None:
            self.cube_pose_estimator.reset_temporal_filter()
        self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
        if self.state_aggregator is not None:
            self.state_aggregator.reset()
        if self._full_scan_status_label is not None:
            self._full_scan_status_label.text = "Starting physical 6-face (54/54) vision scan..."
        self._update_scan_ui()
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.start_full_cube_scan(
                solve_when_done=False,
                latest_estimate=self.last_pose_estimate,
            )

    def start_full_scan_and_solve(self) -> None:
        """Full autonomous pipeline: 100% camera scan (54/54) -> Kociemba -> physical robot solve!"""
        if self.cube_pose_estimator is not None:
            self.cube_pose_estimator.reset_temporal_filter()
        self.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
        if self.state_aggregator is not None:
            self.state_aggregator.reset()
        if self._full_scan_status_label is not None:
            self._full_scan_status_label.text = "Starting full autonomous 54-sticker scan + physical solve..."
        self._update_scan_ui()
        if self.rubiks_manipulator is not None:
            self.rubiks_manipulator.start_full_cube_scan(
                solve_when_done=True,
                latest_estimate=self.last_pose_estimate,
            )

    def solve_from_vision_scan(self) -> Optional[str]:
        """Compute Kociemba solution from the 54 visually scanned stickers and execute physically with the robot!"""
        if self.state_aggregator is None or not self.state_aggregator.is_complete():
            if self._full_scan_status_label is not None:
                pct = self.state_aggregator.completion_percentage if self.state_aggregator else 0.0
                self._full_scan_status_label.text = f"Scan incomplete ({pct:.0f}%). Run 'Scan Full Cube' first!"
            return None
        k_str = self.state_aggregator.get_kociemba_string()
        if not k_str:
            return None
        if k_str == SOLVED_KOCIEMBA_STRING:
            if self._full_scan_status_label is not None:
                self._full_scan_status_label.text = "Cube is already solved!"
            return ""
        import kociemba

        try:
            solution = kociemba.solve(k_str)
            self.execute_robot_solution(solution, optimize_order=True)
            if self._full_scan_status_label is not None:
                self._full_scan_status_label.text = f"Robot Executing Vision Solution: {solution}"
            return solution
        except Exception as exc:
            if self._full_scan_status_label is not None:
                self._full_scan_status_label.text = f"Kociemba error: {exc}"
            return None

    def set_viewport_camera(self, camera_prim_path: str) -> None:
        try:
            from omni.kit.viewport.utility import get_active_viewport

            vp = get_active_viewport()
            if vp is not None:
                vp.camera_path = camera_prim_path
        except Exception:
            pass

    def _ensure_parent_gizmo_selected_if_child_clicked(self) -> None:
        if not self.show_target_gizmo:
            return
        try:
            import omni.usd

            sel = omni.usd.get_context().get_selection()
            paths = sel.get_selected_prim_paths()
            if len(paths) == 1 and paths[0].startswith(f"{self.TARGET_PRIM_PATH}/"):
                sel.set_selected_prim_paths([self.TARGET_PRIM_PATH], True)
        except Exception:
            pass

    def _sync_ui_widgets(self, force_all: bool = False) -> None:
        self._suppress_ui_callbacks = True
        try:
            if self._gizmo_cb_model is not None and self._gizmo_cb_model.get_value_as_bool() != self.show_target_gizmo:
                self._gizmo_cb_model.set_value(self.show_target_gizmo)
            if force_all or self.control_mode != SimControlMode.MANUAL_JOINTS:
                for i, model in enumerate(self._joint_slider_models):
                    target_val = float(self.commanded_arm_joints[i])
                    if abs(model.get_value_as_float() - target_val) > 1e-3:
                        model.set_value(target_val)
            for i, model in enumerate(self._target_xyz_models):
                target_val = float(self.target_pos[i])
                if force_all or abs(model.get_value_as_float() - target_val) > 1e-3:
                    model.set_value(target_val)
        finally:
            self._suppress_ui_callbacks = False

    def _update_telemetry_ui(self) -> None:
        self._sync_ui_widgets()
        if self._telemetry_label is None:
            return
        ee_pos, _, _ = self.kinematics.forward_kinematics(self.measured_arm_joints)
        pos_err_mm = float(np.linalg.norm(self.target_pos - ee_pos) * 1000.0)
        q_deg = np.degrees(self.measured_arm_joints)
        q_str = ", ".join(f"{deg:+.1f}" for deg in q_deg)
        self._telemetry_label.text = (
            f"Target XYZ [m]:   [{self.target_pos[0]:+.3f}, {self.target_pos[1]:+.3f}, {self.target_pos[2]:+.3f}]\n"
            f"Measured TCP [m]: [{ee_pos[0]:+.3f}, {ee_pos[1]:+.3f}, {ee_pos[2]:+.3f}]\n"
            f"Tracking Error:   {pos_err_mm:.1f} mm\n"
            f"Joints [deg]:     [{q_str}]"
        )

        if self._hw_status_label is not None:
            self._hw_status_label.text = f"Hardware: {self.hardware_bridge.last_status_message}"

        if self._replay_status_label is not None and self.replay_controller.active:
            self._replay_status_label.text = self.replay_controller.status_text

        if self._rubiks_status_label is not None and self.rubiks_cube is not None:
            c_pos = self.rubiks_cube.get_cube_center_world()
            floor_face = self.rubiks_cube.get_bottom_face()
            manip_info = f" | Robot: {self.rubiks_manipulator.status_text}" if self.rubiks_manipulator else ""
            solve_q = (
                f" | Moves Left: {len(self.rubiks_manipulator.solve_queue)}"
                if self.rubiks_manipulator and self.rubiks_manipulator.solve_queue
                else ""
            )
            hist_str = "Solved!" if self.rubiks_cube.is_solved() else (
                self.rubiks_cube.move_history[-1] if self.rubiks_cube.move_history else "Scrambled"
            )
            axis_name = {0: "X(R/L)", 1: "Y(F/B)", 2: "Z(U/D)"}.get(self.rubiks_cube.active_axis, "Z")
            pos_str = f"Cube XYZ: [{c_pos[0]:.3f}, {c_pos[1]:.3f}, {c_pos[2]:.3f}] (Floor={floor_face}, Axis={axis_name})"
            self._rubiks_status_label.text = f"{pos_str}\nState: {hist_str}{solve_q}{manip_info}"

        if self._full_scan_status_label is not None and self.rubiks_manipulator is not None:
            if self.rubiks_manipulator.active_action == ManipulationAction.SOLVE_CUBE:
                n_left = len(self.rubiks_manipulator.solve_queue)
                self._full_scan_status_label.text = f"Robot Solving Physically ({n_left} moves left)... | {self.rubiks_manipulator.status_text}"
            elif self.rubiks_manipulator.status_text == "Already Solved!":
                self._full_scan_status_label.text = "Scan Complete: Cube is already solved!"
            elif self.rubiks_cube is not None and self.rubiks_cube.is_solved() and not self.rubiks_manipulator.is_busy:
                if "Scan Complete" not in self._full_scan_status_label.text and "Ready" not in self._full_scan_status_label.text:
                    self._full_scan_status_label.text = "Solve Complete! Cube is 100% solved on tabletop."

    def estimate_cube_pose_from_camera(self, bypass_temporal_filter: bool = False) -> Optional[CubePoseEstimate]:
        if self.realsense_camera is None or self.cube_pose_estimator is None:
            return None
        was_gizmo_visible = self.show_target_gizmo
        if was_gizmo_visible:
            self.set_target_gizmo_visibility(False)
        try:
            if bypass_temporal_filter and hasattr(self.realsense_camera, "capture_fresh_rgbd"):
                rgb, depth = self.realsense_camera.capture_fresh_rgbd(timeout_s=0.6)
            else:
                rgb, depth = self.realsense_camera.capture_rgbd()
            if rgb is None or depth is None:
                return None
            t_start = time.perf_counter()
            estimate = self.cube_pose_estimator.estimate_pose(
                rgb,
                depth,
                generate_annotated_overlay=True,
                bypass_temporal_filter=bypass_temporal_filter,
            )
            perception_dt_ms = (time.perf_counter() - t_start) * 1000.0
        finally:
            if was_gizmo_visible:
                self.set_target_gizmo_visibility(True)

        if estimate is not None:
            self.last_pose_estimate = estimate
            if self.rubiks_manipulator is not None and not self.rubiks_manipulator.is_busy:
                self.rubiks_manipulator.update_vision_estimate(estimate)

            set_xform_world_pose(
                self.stage,
                self.VISION_ESTIMATE_PRIM_PATH,
                estimate.position,
                estimate.quat_wxyz,
            )
            if not self.headless:
                self.pose_visualizer.draw_cube_pose(estimate.position, estimate.rot_mat)

            if self._vision_status_label is not None:
                gt_pos = self.rubiks_cube.get_cube_center_world() if self.rubiks_cube else estimate.position
                pos_err_mm = float(np.linalg.norm(estimate.position - gt_pos) * 1000.0)
                fps_val = 1000.0 / max(perception_dt_ms, 0.1)
                self._vision_status_label.text = (
                    f"Est Center: [{estimate.position[0]:.4f}, {estimate.position[1]:.4f}, {estimate.position[2]:.4f}] m\n"
                    f"Est Yaw={estimate.yaw_deg:+.1f}° | Pitch={estimate.pitch_deg:+.1f}° | Roll={estimate.roll_deg:+.1f}°\n"
                    f"Pos Err: {pos_err_mm:.2f} mm | {perception_dt_ms:.1f} ms ({fps_val:.0f} FPS)"
                )
            if self._vision_stickers_label is not None:
                faces_str = ", ".join(f"{f}: {v.color_grid[1][1]}" for f, v in estimate.visible_faces.items())
                self._vision_stickers_label.text = f"Visible Faces ({len(estimate.visible_faces)}): {faces_str}"

            if self._camera_image_provider is not None and estimate.annotated_rgb is not None:
                try:
                    resized_rgb = cv2.resize(estimate.annotated_rgb, (320, 240), interpolation=cv2.INTER_LINEAR)
                    rgba = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2RGBA)
                    self._camera_image_provider.set_data_array(rgba, [320, 240])
                except Exception:
                    pass
        else:
            # Always display the live RGB-D feed even when no Rubik's Cube is currently detected
            if self._camera_image_provider is not None and rgb is not None:
                try:
                    resized_rgb = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_LINEAR)
                    rgba = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2RGBA)
                    self._camera_image_provider.set_data_array(rgba, [320, 240])
                except Exception:
                    pass
            if self._vision_status_label is not None and depth is not None:
                h_d, w_d = depth.shape[:2]
                center_d = float(depth[h_d // 2, w_d // 2])
                valid_d = depth[depth > 0.0]
                med_d = float(np.median(valid_d)) if valid_d.size > 0 else 0.0
                self._vision_status_label.text = (
                    f"No Rubik's Cube detected yet (Live RGB-D streaming)\n"
                    f"Center Depth: {center_d:.3f} m | Median: {med_d:.3f} m | {perception_dt_ms:.1f} ms"
                )
            if self._vision_stickers_label is not None:
                self._vision_stickers_label.text = "Visible Faces (0): Place Rubik's Cube in camera view"
        return estimate

    def capture_and_aggregate_scan(self) -> Optional[Dict[str, Any]]:
        if self.realsense_camera is None or self.cube_pose_estimator is None or self.state_aggregator is None:
            return None
        was_gizmo_visible = self.show_target_gizmo
        if was_gizmo_visible:
            self.set_target_gizmo_visibility(False)
        try:
            if hasattr(self.realsense_camera, "capture_fresh_rgbd"):
                rgb, depth = self.realsense_camera.capture_fresh_rgbd(timeout_s=0.6)
            else:
                rgb, depth = self.realsense_camera.capture_rgbd()
            if rgb is None or depth is None:
                return None
            estimate = self.cube_pose_estimator.estimate_pose(
                rgb,
                depth,
                generate_annotated_overlay=True,
                bypass_temporal_filter=True,
            )
            if estimate is not None:
                self.last_pose_estimate = estimate
                res = self.state_aggregator.add_observation(rgb, depth, estimate=estimate)
                self._update_scan_ui()
                return res
            return None
        finally:
            if was_gizmo_visible:
                self.set_target_gizmo_visibility(True)

    def reset_scan_state(self) -> None:
        if self.state_aggregator is not None:
            self.state_aggregator.reset()
        if self._full_scan_status_label is not None:
            self._full_scan_status_label.text = "Scan reset (0/54 stickers)."
        self._update_scan_ui()

    def _update_scan_ui(self) -> None:
        if self.state_aggregator is None:
            return
        tot = self.state_aggregator.total_scanned_stickers
        pct = self.state_aggregator.completion_percentage
        is_comp = self.state_aggregator.is_complete()
        faces_str = ", ".join(sorted(self.state_aggregator.scanned_faces)) if self.state_aggregator.scanned_faces else "None"
        if self._full_scan_status_label is not None:
            if is_comp:
                k_str = self.state_aggregator.get_kociemba_string()
                self._full_scan_status_label.text = (
                    f"Scan Complete (54/54 direct stickers, 100%)!\n"
                    f"Faces: {faces_str} | Kociemba Solvable: YES\n"
                    f"State: {k_str[:18]}..."
                )
            else:
                self._full_scan_status_label.text = (
                    f"Scanning: {tot}/54 stickers ({pct:.0f}%) | "
                    f"Faces: {faces_str} ({len(self.state_aggregator.scanned_faces)}/6)"
                )
        if self._unwrapped_net_label is not None:
            lines = []
            for f1, f2 in [("U", "R"), ("F", "D"), ("L", "B")]:
                s1 = "".join(self.state_aggregator.facelet_chars[f1][i] or "?" for i in range(9))
                s2 = "".join(self.state_aggregator.facelet_chars[f2][i] or "?" for i in range(9))
                lines.append(f"{f1}: [{s1[:3]}|{s1[3:6]}|{s1[6:]}]    {f2}: [{s2[:3]}|{s2[3:6]}|{s2[6:]}]")
            self._unwrapped_net_label.text = "\n".join(lines)
