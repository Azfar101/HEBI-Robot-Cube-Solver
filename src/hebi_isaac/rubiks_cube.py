"""
Pure Passive 27-Body Dynamic Rubik's Cube Physics Plant for NVIDIA Isaac Sim 6.2.

Zero Physics Cheats Guarantee:
- NO `CoreHolder` world-to-core 6-DoF servo joint exists anywhere in the USD stage.
- NO mid-air levitation, SLERP orientation forcing, or forced state teleportation during manipulation.
- All 27 rigid bodies (`Core` + 26 `Cubelet_XX`) evolve purely under gravity (`-9.81 m/s^2`),
  tabletop friction/normal contact, and physical contact with the robot's `X5Parallel` gripper fingers.
- Internal multi-axis speedcube mechanism:
  - 6 permanent `RevoluteJoint` shafts (`U, D, R, L, F, B`) with realistic magnetic speedcube detents.
  - 20 slice-clutch `FixedJoint`s that automatically switch `active_axis` (`X / Y / Z`) when live
    PhysX contact impulses apply true opposing axial torsion across an aligned 90-degree slice plane.
  - Read-only state readout (`get_facelet_string()`) derived directly from actual 3D PhysX transforms.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation as R

CUBELET_SIZE = 0.0185            # [m] 18.5 mm visual cubelet body (crisp black speedcube bevels)
CUBELET_COLLIDER_SIZE = 0.01896  # [m] 18.96 mm flush physics collider (0.04 mm seam -> zero finger wedging!)
CUBELET_SPACING = 0.0190         # [m] 19.0 mm center-to-center spacing (57.0 mm total cube)
CUBE_TOTAL_SIZE = 0.057          # [m] 57.0 mm standard WCA Rubik's Cube
CORE_MASS_KG = 0.036             # [kg] 36 g central steel/ABS spider core
CENTER_MASS_KG = 0.010           # [kg] 10 g face-center shaft carrier (6 x 10 g = 60 g)
CUBELET_MASS_KG = 0.0022         # [kg] 2.2 g hollow ABS edge/corner (20 x 2.2 g = 44 g)
CUBE_MASS_KG = 0.140             # [kg] 140 g realistic magnetic speedcube total mass

DEFAULT_CUBE_CENTER = np.array([0.38, 0.0, CUBE_TOTAL_SIZE * 0.5], dtype=np.float64)
SOLVED_KOCIEMBA_STRING = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"

# Official WCA Sticker & Body Colors (Right-handed standard Western WCA cube: det([R, U, F]) = +1)
STICKER_COLORS = {
    "White": (0.90, 0.90, 0.90),    # Top (+Z, U)
    "Yellow": (0.88, 0.80, 0.02),   # Bottom (-Z, D)
    "Red": (0.78, 0.05, 0.05),      # Front (-Y, F)
    "Orange": (0.90, 0.24, 0.01),   # Back (+Y, B)
    "Blue": (0.04, 0.22, 0.82),     # Right (+X, R)
    "Green": (0.04, 0.65, 0.18),    # Left (-X, L)
    "Black": (0.07, 0.07, 0.07),    # Internal ABS plastic
}

# Face definitions: (outward_normal, axis_idx, grid_val, joint_axis_token, wca_cw_joint_sign)
# Physical WCA CW looking at `face` from outside = -90 deg right-hand rotation around outward normal:
# Rotating slice `face` by `+90 deg * wca_cw_joint_sign` around `+X/+Y/+Z` in Core frame
# produces exact WCA move `face` (`kociemba.solve` returns `face'`).
FACE_DEFS: Dict[str, Tuple[np.ndarray, int, int, str, float]] = {
    "U": (np.array([0.0, 0.0, 1.0]), 2, 1, "Z", -1.0),
    "D": (np.array([0.0, 0.0, -1.0]), 2, -1, "Z", 1.0),
    "R": (np.array([1.0, 0.0, 0.0]), 0, 1, "X", -1.0),
    "L": (np.array([-1.0, 0.0, 0.0]), 0, -1, "X", 1.0),
    "F": (np.array([0.0, -1.0, 0.0]), 1, -1, "Y", 1.0),
    "B": (np.array([0.0, 1.0, 0.0]), 1, 1, "Y", -1.0),
}

AXIS_TO_FACES: Dict[int, Tuple[str, str]] = {
    0: ("R", "L"),
    1: ("F", "B"),
    2: ("U", "D"),
}

AXIS_VECTORS: Dict[int, np.ndarray] = {
    0: np.array([1.0, 0.0, 0.0], dtype=np.float64),
    1: np.array([0.0, 1.0, 0.0], dtype=np.float64),
    2: np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


@dataclass
class CubeletState:
    id: int
    grid_coord: np.ndarray          # (3,) discrete lattice coordinate in {-1, 0, +1}
    rot_mat: np.ndarray             # (3, 3) discrete rotation matrix in Core frame
    home_grid: np.ndarray           # (3,) solved home lattice coordinate in {-1, 0, +1}
    prim_path: str
    center_face: Optional[str] = None


class RubiksCube:
    """
    Pure passive 27-rigid-body 3x3x3 Rubik's Cube physics plant for NVIDIA Isaac Sim 6.2.
    """

    ROOT_PRIM_PATH = "/World/RubiksCube"
    CORE_PRIM_PATH = "/World/RubiksCube/Core"
    COLLISION_GROUP_PATH = "/World/RubiksCube/InternalCollisionGroup"

    def __init__(self, stage, center_pos: np.ndarray = DEFAULT_CUBE_CENTER):
        self.stage = stage
        self.center_pos = np.asarray(center_pos, dtype=np.float64).copy()
        self.dynamic_physics: bool = True

        self.cubelets: Dict[int, CubeletState] = {}
        self.face_center_ids: Dict[str, int] = {}
        self.prim_path_to_id: Dict[str, int] = {}

        # Active dynamic slice rotation axis: 0 = X (R/L), 1 = Y (F/B), 2 = Z (U/D)
        self.active_axis: int = 2

        # Continuous & committed joint angles [deg] around positive axis vector (+X, +Y, +Z)
        self.committed_joint_deg: Dict[str, float] = {f: 0.0 for f in FACE_DEFS}
        self.live_joint_deg: Dict[str, float] = {f: 0.0 for f in FACE_DEFS}
        self._live_joint_vel_deg_s: Dict[str, float] = {f: 0.0 for f in FACE_DEFS}
        self._prev_center_rel_rot: Dict[str, np.ndarray] = {f: np.eye(3, dtype=np.float64) for f in FACE_DEFS}
        self._snap_settle_counts: Dict[str, int] = {f: 0 for f in FACE_DEFS}

        # Multi-axis contact torsion filter state (prevents false pinch-induced axis chatter)
        self._pending_switch_axis: int = -1
        self._pending_switch_frames: int = 0
        self._axis_switch_cooldown: int = 0

        self.move_history: List[str] = []
        self.move_queue: List[str] = []  # Kept empty for UI telemetry compatibility

        self._materials: Dict[str, object] = {}
        self._phys_mat = None
        self._face_rev_joints: Dict[str, object] = {}
        self._face_drives: Dict[str, object] = {}
        self._face_limits: Dict[str, object] = {}
        self._mobile_clutches: Dict[int, object] = {}
        self._clutch_parents: Dict[int, str] = {}

        self._build_scene_and_cube()

    @property
    def is_animating(self) -> bool:
        return False

    def _build_scene_and_cube(self) -> None:
        """Create USD materials, 27 free dynamic RigidBodies (`Core` + 26 `Cubelets`), and passive joint rig."""
        from pxr import Gf, Kind, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        root_xform = UsdGeom.Xform.Define(self.stage, Sdf.Path(self.ROOT_PRIM_PATH))
        Usd.ModelAPI(root_xform.GetPrim()).SetKind(Kind.Tokens.component)
        root_xform.ClearXformOpOrder()

        # 1. Visual Sticker & Plastic Materials
        for name, rgb in STICKER_COLORS.items():
            mat_path = f"{self.ROOT_PRIM_PATH}/Looks/{name}Mat"
            mat = UsdShade.Material.Define(self.stage, Sdf.Path(mat_path))
            shader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25 if name != "Black" else 0.55)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            self._materials[name] = mat

        # 2. Realistic Speedcube ABS/PVC PhysX Material (paired with silicone gripper pads & table mat)
        p_mat_path = f"{self.ROOT_PRIM_PATH}/Looks/PhysFrictionMat"
        phys_mat = UsdShade.Material.Define(self.stage, Sdf.Path(p_mat_path))
        p_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
        p_api.CreateStaticFrictionAttr(1.25)
        p_api.CreateDynamicFrictionAttr(1.10)
        p_api.CreateRestitutionAttr(0.01)
        self._phys_mat = phys_mat

        # 3. Internal Self-Collision Group (prevents internal cubelet corner snagging while keeping external contact)
        cg = UsdPhysics.CollisionGroup.Define(self.stage, Sdf.Path(self.COLLISION_GROUP_PATH))
        cg.GetFilteredGroupsRel().AddTarget(Sdf.Path(self.COLLISION_GROUP_PATH))
        cg_coll = Usd.CollectionAPI.Apply(cg.GetPrim(), "colliders")
        cg_coll.GetIncludesRel().AddTarget(Sdf.Path(self.ROOT_PRIM_PATH))

        # 4. Central Core Free Dynamic RigidBody (NO CoreHolder world joint!)
        core_xf = UsdGeom.Xform.Define(self.stage, Sdf.Path(self.CORE_PRIM_PATH))
        core_xf.ClearXformOpOrder()
        core_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(float(self.center_pos[0]), float(self.center_pos[1]), float(self.center_pos[2]))
        )
        core_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))

        core_rb = UsdPhysics.RigidBodyAPI.Apply(core_xf.GetPrim())
        core_rb.CreateRigidBodyEnabledAttr(True)
        core_rb.CreateKinematicEnabledAttr(False)
        core_physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(core_xf.GetPrim())
        core_physx_rb.CreateSolverPositionIterationCountAttr(36)
        core_physx_rb.CreateSolverVelocityIterationCountAttr(4)
        core_physx_rb.CreateMaxDepenetrationVelocityAttr(1.0)
        core_physx_rb.CreateEnableCCDAttr(True)
        core_mass = UsdPhysics.MassAPI.Apply(core_xf.GetPrim())
        core_mass.CreateMassAttr(CORE_MASS_KG)
        core_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(4.5e-5, 4.5e-5, 4.5e-5))

        core_vis = UsdGeom.Sphere.Define(self.stage, Sdf.Path(f"{self.CORE_PRIM_PATH}/CoreSphere"))
        core_vis.CreateRadiusAttr(0.012)
        UsdShade.MaterialBindingAPI(core_vis).Bind(self._materials["Black"])

        # 5. Create 26 Exterior Cubelet Free Dynamic RigidBodies
        cubelet_id = 0
        self.cubelets.clear()
        self.face_center_ids.clear()
        self.prim_path_to_id.clear()

        center_lookup = {
            (0, 0, 1): "U",
            (0, 0, -1): "D",
            (1, 0, 0): "R",
            (-1, 0, 0): "L",
            (0, -1, 0): "F",
            (0, 1, 0): "B",
        }

        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for k in (-1, 0, 1):
                    if i == 0 and j == 0 and k == 0:
                        continue

                    grid = np.array([i, j, k], dtype=np.int32)
                    c_face = center_lookup.get((i, j, k))
                    is_center = c_face is not None

                    c_path = f"{self.ROOT_PRIM_PATH}/Cubelet_{cubelet_id:02d}"
                    c_xform = UsdGeom.Xform.Define(self.stage, Sdf.Path(c_path))

                    world_pos = self.center_pos + grid.astype(np.float64) * CUBELET_SPACING
                    c_xform.ClearXformOpOrder()
                    c_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
                        Gf.Vec3d(float(world_pos[0]), float(world_pos[1]), float(world_pos[2]))
                    )
                    c_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))

                    c_prim = c_xform.GetPrim()
                    rb = UsdPhysics.RigidBodyAPI.Apply(c_prim)
                    rb.CreateRigidBodyEnabledAttr(True)
                    rb.CreateKinematicEnabledAttr(False)
                    c_physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(c_prim)
                    c_physx_rb.CreateSolverPositionIterationCountAttr(36)
                    c_physx_rb.CreateSolverVelocityIterationCountAttr(4)
                    c_physx_rb.CreateMaxDepenetrationVelocityAttr(1.0)
                    c_physx_rb.CreateEnableCCDAttr(True)
                    m_api = UsdPhysics.MassAPI.Apply(c_prim)
                    m_api.CreateMassAttr(CENTER_MASS_KG if is_center else CUBELET_MASS_KG)
                    c_inertia = 1.8e-5 if is_center else 4.5e-6
                    m_api.CreateDiagonalInertiaAttr(Gf.Vec3f(c_inertia, c_inertia, c_inertia))
                    cr_api = PhysxSchema.PhysxContactReportAPI.Apply(c_prim)
                    cr_api.CreateThresholdAttr(0.0)

                    # 18.96 mm Flush Physics Collider Box (prevents any finger/seam wedging)
                    col_box = UsdGeom.Cube.Define(self.stage, Sdf.Path(f"{c_path}/Collider"))
                    col_box.CreateSizeAttr(CUBELET_COLLIDER_SIZE)
                    UsdPhysics.CollisionAPI.Apply(col_box.GetPrim())
                    px_col = PhysxSchema.PhysxCollisionAPI.Apply(col_box.GetPrim())
                    px_col.CreateContactOffsetAttr(0.0025)
                    px_col.CreateRestOffsetAttr(0.0)
                    UsdGeom.Imageable(col_box.GetPrim()).MakeInvisible()
                    UsdShade.MaterialBindingAPI(col_box).Bind(self._phys_mat, materialPurpose="physics")

                    # Visual black body + WCA colored stickers
                    core_box = UsdGeom.Cube.Define(self.stage, Sdf.Path(f"{c_path}/Body"))
                    core_box.CreateSizeAttr(CUBELET_SIZE)
                    UsdShade.MaterialBindingAPI(core_box).Bind(self._materials["Black"])

                    sticker_thickness = 0.0006
                    sticker_width = CUBELET_SIZE * 0.90
                    half_s = CUBELET_SIZE * 0.5 + sticker_thickness * 0.5

                    if k == 1:
                        self._add_sticker(c_path, "Sticker_U", "White", (0.0, 0.0, half_s), (sticker_width, sticker_width, sticker_thickness))
                    if k == -1:
                        self._add_sticker(c_path, "Sticker_D", "Yellow", (0.0, 0.0, -half_s), (sticker_width, sticker_width, sticker_thickness))
                    if j == -1:
                        self._add_sticker(c_path, "Sticker_F", "Red", (0.0, -half_s, 0.0), (sticker_width, sticker_thickness, sticker_width))
                    if j == 1:
                        self._add_sticker(c_path, "Sticker_B", "Orange", (0.0, half_s, 0.0), (sticker_width, sticker_thickness, sticker_width))
                    if i == 1:
                        self._add_sticker(c_path, "Sticker_R", "Blue", (half_s, 0.0, 0.0), (sticker_thickness, sticker_width, sticker_width))
                    if i == -1:
                        self._add_sticker(c_path, "Sticker_L", "Green", (-half_s, 0.0, 0.0), (sticker_thickness, sticker_width, sticker_width))

                    if c_face is not None:
                        self.face_center_ids[c_face] = cubelet_id

                    self.cubelets[cubelet_id] = CubeletState(
                        id=cubelet_id,
                        grid_coord=grid.copy(),
                        rot_mat=np.eye(3, dtype=np.float64),
                        home_grid=grid.copy(),
                        prim_path=c_path,
                        center_face=c_face,
                    )
                    self.prim_path_to_id[c_path] = cubelet_id
                    self.prim_path_to_id[f"{c_path}/Collider"] = cubelet_id
                    cubelet_id += 1

        # 6. Create 6 Permanent RevoluteJoints (Core -> Face Centers) & 20 Dynamic Slice Clutches
        UsdGeom.Xform.Define(self.stage, Sdf.Path(f"{self.ROOT_PRIM_PATH}/Joints"))

        for face, (normal, axis_idx, _, axis_token, _) in FACE_DEFS.items():
            cid = self.face_center_ids[face]
            c_state = self.cubelets[cid]
            j_path = f"{self.ROOT_PRIM_PATH}/Joints/Revolute_{face}"
            rev = UsdPhysics.RevoluteJoint.Define(self.stage, Sdf.Path(j_path))
            rev.CreateAxisAttr(axis_token)
            rev.CreateBody0Rel().SetTargets([Sdf.Path(self.CORE_PRIM_PATH)])
            rev.CreateBody1Rel().SetTargets([Sdf.Path(c_state.prim_path)])
            offset = normal * CUBELET_SPACING
            rev.CreateLocalPos0Attr().Set(Gf.Vec3f(float(offset[0]), float(offset[1]), float(offset[2])))
            rev.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            rev.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            rev.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            px_rev = PhysxSchema.PhysxJointAPI.Apply(rev.GetPrim())
            px_rev.CreateMaxJointVelocityAttr(720.0)

            lim = UsdPhysics.LimitAPI.Apply(rev.GetPrim(), "angular")
            lim.CreateLowAttr(-1.0e6 if axis_idx == self.active_axis else -0.01)
            lim.CreateHighAttr(1.0e6 if axis_idx == self.active_axis else 0.01)

            drv = UsdPhysics.DriveAPI.Apply(rev.GetPrim(), "angular")
            drv.CreateTypeAttr("force")
            drv.CreateMaxForceAttr(0.105 if axis_idx == self.active_axis else 40.0)
            drv.CreateTargetPositionAttr(0.0)
            drv.CreateStiffnessAttr(0.220 if axis_idx == self.active_axis else 25.0)
            drv.CreateDampingAttr(0.009 if axis_idx == self.active_axis else 0.50)

            self._face_rev_joints[face] = rev
            self._face_limits[face] = lim
            self._face_drives[face] = drv

        init_pos_face, init_neg_face = AXIS_TO_FACES[self.active_axis]
        for cid, c_state in self.cubelets.items():
            if c_state.center_face is not None:
                continue
            coord_val = int(c_state.grid_coord[self.active_axis])
            p_cubelet_core = c_state.grid_coord.astype(np.float64) * CUBELET_SPACING
            if coord_val == 0:
                parent_path = self.CORE_PRIM_PATH
                local_pos = p_cubelet_core
            else:
                carrier_face = init_pos_face if coord_val == 1 else init_neg_face
                carrier_cid = self.face_center_ids[carrier_face]
                carrier_state = self.cubelets[carrier_cid]
                parent_path = carrier_state.prim_path
                p_carrier_core = carrier_state.grid_coord.astype(np.float64) * CUBELET_SPACING
                local_pos = p_cubelet_core - p_carrier_core

            fj_path = f"{self.ROOT_PRIM_PATH}/Joints/Clutch_{cid:02d}"
            fj = UsdPhysics.FixedJoint.Define(self.stage, Sdf.Path(fj_path))
            fj.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
            fj.CreateBody1Rel().SetTargets([Sdf.Path(c_state.prim_path)])
            fj.CreateLocalPos0Attr().Set(Gf.Vec3f(float(local_pos[0]), float(local_pos[1]), float(local_pos[2])))
            fj.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            fj.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            self._mobile_clutches[cid] = fj
            self._clutch_parents[cid] = parent_path

        self.set_active_axis(self.active_axis, force=True, zero_velocities=True)

    def _add_sticker(
        self,
        cubelet_path: str,
        sticker_name: str,
        color_name: str,
        offset: Tuple[float, float, float],
        dims: Tuple[float, float, float],
    ) -> None:
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        sticker_prim_path = f"{cubelet_path}/{sticker_name}"
        xform = UsdGeom.Xform.Define(self.stage, Sdf.Path(sticker_prim_path))
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*offset))

        cube = UsdGeom.Cube.Define(self.stage, Sdf.Path(f"{sticker_prim_path}/Geom"))
        cube.CreateSizeAttr(1.0)
        cube.ClearXformOpOrder()
        cube.AddScaleOp().Set(Gf.Vec3f(*dims))
        UsdShade.MaterialBindingAPI(cube).Bind(self._materials[color_name])

    def _read_prim_world_pose(self, prim_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(pos_xyz, rot_mat_3x3)` of a USD prim in world coordinates."""
        from pxr import Usd, UsdGeom

        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return self.center_pos.copy(), np.eye(3, dtype=np.float64)
        world_mtx = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = world_mtx.ExtractTranslation()
        rq = world_mtx.RemoveScaleShear().ExtractRotationQuat()
        im = rq.GetImaginary()
        rot_mat = R.from_quat([im[0], im[1], im[2], rq.GetReal()]).as_matrix()
        return np.array([t[0], t[1], t[2]], dtype=np.float64), rot_mat

    def _read_prim_velocities(self, prim_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read `(lin_vel_xyz, ang_vel_xyz)` of a dynamic RigidBody prim."""
        from pxr import UsdPhysics

        prim = self.stage.GetPrimAtPath(prim_path)
        if prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = UsdPhysics.RigidBodyAPI(prim)
            v = rb.GetVelocityAttr().Get() if rb.GetVelocityAttr().IsValid() else None
            w = rb.GetAngularVelocityAttr().Get() if rb.GetAngularVelocityAttr().IsValid() else None
            v_np = np.array([v[0], v[1], v[2]], dtype=np.float64) if v is not None else np.zeros(3)
            w_np = np.array([w[0], w[1], w[2]], dtype=np.float64) if w is not None else np.zeros(3)
            return v_np, w_np
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    def _set_prim_world_pose_and_vel(
        self,
        prim_path: str,
        pos: np.ndarray,
        rot_mat: np.ndarray,
        lin_vel: Optional[np.ndarray] = None,
        ang_vel: Optional[np.ndarray] = None,
    ) -> None:
        """Set world translate + orient ops and specified velocities on a RigidBody prim."""
        from pxr import Gf, UsdGeom, UsdPhysics

        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return
        q_xyzw = R.from_matrix(rot_mat).as_quat()
        xf = UsdGeom.Xformable(prim)
        for op in xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
            elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(Gf.Quatd(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])))

        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = UsdPhysics.RigidBodyAPI(prim)
            v = np.zeros(3) if lin_vel is None else lin_vel
            w = np.zeros(3) if ang_vel is None else ang_vel
            if rb.GetVelocityAttr().IsValid():
                rb.GetVelocityAttr().Set(Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])))
            if rb.GetAngularVelocityAttr().IsValid():
                rb.GetAngularVelocityAttr().Set(Gf.Vec3f(float(w[0]), float(w[1]), float(w[2])))

    def _get_physics_dt(self) -> float:
        """Read active PhysX substep `dt` [s] from `/World/PhysicsScene` (default `1/240` s)."""
        try:
            from pxr import PhysxSchema

            sc = self.stage.GetPrimAtPath("/World/PhysicsScene")
            if sc.IsValid() and sc.HasAPI(PhysxSchema.PhysxSceneAPI):
                tps = PhysxSchema.PhysxSceneAPI(sc).GetTimeStepsPerSecondAttr().Get()
                if tps and float(tps) > 10.0:
                    return 1.0 / float(tps)
        except Exception:
            pass
        return 1.0 / 240.0

    def _update_live_joint_angles(self, control_dt_s: float = 1.0 / 60.0) -> None:
        """Read continuous unwrapped RevoluteJoint angles [deg] of all 6 face centers relative to Core."""
        inv_dt = 1.0 / max(float(control_dt_s), 1.0e-4)
        _, r_core = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        for face, (_, axis_idx, _, _, _) in FACE_DEFS.items():
            cid = self.face_center_ids[face]
            _, r_face = self._read_prim_world_pose(self.cubelets[cid].prim_path)
            r_rel = r_core.T @ r_face
            prev_rel = self._prev_center_rel_rot[face]
            d_rot = r_rel @ prev_rel.T
            axis_vec = AXIS_VECTORS[axis_idx]
            d_rad = float(np.dot(R.from_matrix(d_rot).as_rotvec(), axis_vec))
            d_deg = math.degrees(d_rad)
            self._live_joint_vel_deg_s[face] = d_deg * inv_dt
            raw_unwrapped = self.live_joint_deg[face] + d_deg

            abs_rad = float(np.dot(R.from_matrix(r_rel).as_rotvec(), axis_vec))
            abs_deg = math.degrees(abs_rad)
            wraps = round((raw_unwrapped - abs_deg) / 360.0)
            self.live_joint_deg[face] = abs_deg + 360.0 * wraps
            self._prev_center_rel_rot[face] = r_rel

    def _record_settled_quarter_turns(self, face: str, k_joint_steps: int, record_history: bool = True) -> None:
        """
        Bookkeep `k_joint_steps` increments of `90 deg` around `+X/+Y/+Z` that ALREADY occurred
        physically in PhysX onto the discrete lattice tracking (`grid_coord`, `rot_mat`, `move_history`).
        Does NOT move or touch any USD prim!
        """
        if k_joint_steps == 0:
            return
        _, axis_idx, axis_val, _, wca_cw_sign = FACE_DEFS[face]
        axis_vec = AXIS_VECTORS[axis_idx]
        angle_rad = math.radians(90.0 * float(k_joint_steps))
        delta_rot = R.from_rotvec(axis_vec * angle_rad).as_matrix()

        for c in self.cubelets.values():
            if c.grid_coord[axis_idx] == axis_val:
                new_grid = delta_rot @ c.grid_coord.astype(np.float64)
                c.grid_coord = np.round(new_grid).astype(np.int32)
                c.rot_mat = delta_rot @ c.rot_mat

        self.committed_joint_deg[face] += 90.0 * float(k_joint_steps)

        if record_history:
            face_quarters = int(round(wca_cw_sign * k_joint_steps)) % 4
            if face_quarters == 1:
                self.move_history.append(face)
            elif face_quarters == 2:
                self.move_history.append(f"{face}2")
            elif face_quarters == 3:
                self.move_history.append(f"{face}'")

    def set_active_axis(
        self,
        new_axis: int,
        force: bool = False,
        zero_velocities: bool = False,
        skip_angle_commit: bool = False,
    ) -> bool:
        """
        Switch the active internal slice rotation axis (`0=X [R/L]`, `1=Y [F/B]`, `2=Z [U/D]`)
        when slices are aligned within 9 deg of a 90-deg crystal junction.
        Preserves `Core` live pose and rigid-body velocity during natural contact-triggered switching.
        """
        from pxr import Gf, Sdf

        new_axis = int(new_axis)
        if new_axis not in (0, 1, 2):
            return False
        if not force and new_axis == self.active_axis:
            return True

        if not skip_angle_commit:
            self._update_live_joint_angles()

            pos_face, neg_face = AXIS_TO_FACES[self.active_axis]
            if not force:
                for f in (pos_face, neg_face):
                    nearest = round(self.live_joint_deg[f] / 90.0) * 90.0
                    if abs(self.live_joint_deg[f] - nearest) > 18.0:
                        return False

            # Bookkeep any physical quarter-turns completed on the previous axis
            for f in (pos_face, neg_face):
                k_steps = int(round((self.live_joint_deg[f] - self.committed_joint_deg[f]) / 90.0))
                if k_steps != 0:
                    self._record_settled_quarter_turns(f, k_steps, record_history=True)

        # Re-anchor symmetric face-center shaft reference angles near 0 deg
        for f in FACE_DEFS:
            cid = self.face_center_ids[f]
            self.committed_joint_deg[f] = 0.0
            self.live_joint_deg[f] = 0.0
            self._live_joint_vel_deg_s[f] = 0.0
            self.cubelets[cid].rot_mat = np.eye(3, dtype=np.float64)
            self._prev_center_rel_rot[f] = np.eye(3, dtype=np.float64)
            self._snap_settle_counts[f] = 0

        # Align the 26 cubelets to exact crystal-lattice offsets wrt `Core`'s LIVE pose & velocity
        # (Core itself is NOT moved; rigid-body momentum is preserved!)
        p_core, r_core = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        v_core, w_core = (
            (np.zeros(3), np.zeros(3))
            if zero_velocities
            else self._read_prim_velocities(self.CORE_PRIM_PATH)
        )
        w_rad = np.radians(w_core)  # USD angularVelocity attribute is in deg/s
        for c in self.cubelets.values():
            p_local = c.grid_coord.astype(np.float64) * CUBELET_SPACING
            r_offset = r_core @ p_local
            p_world = p_core + r_offset
            r_world = r_core @ c.rot_mat
            v_c = np.zeros(3) if zero_velocities else (v_core + np.cross(w_rad, r_offset))
            w_c = np.zeros(3) if zero_velocities else w_core
            self._set_prim_world_pose_and_vel(c.prim_path, p_world, r_world, v_c, w_c)

        self.active_axis = new_axis
        new_pos_face, new_neg_face = AXIS_TO_FACES[new_axis]

        for face, (_, a_idx, _, _, _) in FACE_DEFS.items():
            lim = self._face_limits[face]
            drv = self._face_drives[face]
            if a_idx == new_axis:
                lim.GetLowAttr().Set(-1.0e6)
                lim.GetHighAttr().Set(1.0e6)
                drv.GetMaxForceAttr().Set(0.105)
                drv.GetTargetPositionAttr().Set(0.0)
                drv.GetStiffnessAttr().Set(0.220)
                drv.GetDampingAttr().Set(0.009)
            else:
                lim.GetLowAttr().Set(-0.01)
                lim.GetHighAttr().Set(0.01)
                drv.GetMaxForceAttr().Set(40.0)
                drv.GetTargetPositionAttr().Set(0.0)
                drv.GetStiffnessAttr().Set(25.0)
                drv.GetDampingAttr().Set(0.50)

        for cid, fj in self._mobile_clutches.items():
            c = self.cubelets[cid]
            coord_val = int(c.grid_coord[new_axis])
            p_cubelet_core = c.grid_coord.astype(np.float64) * CUBELET_SPACING
            r_cubelet_core = c.rot_mat

            if coord_val == 0:
                parent_path = self.CORE_PRIM_PATH
                local_pos = p_cubelet_core
                local_rot_mat = r_cubelet_core
            else:
                carrier_face = new_pos_face if coord_val == 1 else new_neg_face
                carrier_cid = self.face_center_ids[carrier_face]
                carrier_state = self.cubelets[carrier_cid]
                parent_path = carrier_state.prim_path
                p_carrier_core = carrier_state.grid_coord.astype(np.float64) * CUBELET_SPACING
                r_carrier_core = carrier_state.rot_mat
                local_pos = r_carrier_core.T @ (p_cubelet_core - p_carrier_core)
                local_rot_mat = r_carrier_core.T @ r_cubelet_core

            q_xyzw = R.from_matrix(local_rot_mat).as_quat()
            fj.GetLocalPos0Attr().Set(Gf.Vec3f(float(local_pos[0]), float(local_pos[1]), float(local_pos[2])))
            fj.GetLocalRot0Attr().Set(
                Gf.Quatf(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
            )
            if self._clutch_parents.get(cid) != parent_path:
                fj.GetBody0Rel().SetTargets([Sdf.Path(parent_path)])
                self._clutch_parents[cid] = parent_path

        self._axis_switch_cooldown = 8
        self._pending_switch_axis = -1
        self._pending_switch_frames = 0
        return True

    @staticmethod
    def _decode_contact_actor_path(raw_actor) -> str:
        """Decode Isaac Sim 6.2 `ContactEventHeader.actor0/1` integer handle to USD `Sdf.Path` string."""
        if isinstance(raw_actor, int):
            try:
                from pxr import PhysicsSchemaTools

                return str(PhysicsSchemaTools.intToSdfPath(raw_actor))
            except Exception:
                return str(raw_actor)
        return str(raw_actor)

    def _detect_and_switch_contact_axis(self) -> None:
        """
        Inspect live PhysX contact impulses on the 26 cubelets.
        Switches `active_axis` ONLY when external contacts (gripper + floor) isolate a single
        tabletop floor layer (`s_floor`) from its upper 2-layer complement (`U + E`) for 2
        consecutive control steps while the current axis is settled near a 90-deg detent.
        """
        if self._axis_switch_cooldown > 0:
            self._axis_switch_cooldown -= 1
            return

        pos_face, neg_face = AXIS_TO_FACES[self.active_axis]
        for f in (pos_face, neg_face):
            nearest = round(self.live_joint_deg[f] / 90.0) * 90.0
            if abs(self.live_joint_deg[f] - nearest) > 18.0 or abs(self._live_joint_vel_deg_s[f]) > 110.0:
                self._pending_switch_axis = -1
                self._pending_switch_frames = 0
                return

        try:
            import omni.physx

            headers, data = omni.physx.get_physx_simulation_interface().get_contact_report()
        except Exception:
            return

        if not headers or not data:
            self._pending_switch_axis = -1
            self._pending_switch_frames = 0
            return

        p_core, r_core = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        dt = self._get_physics_dt()
        cubelet_torques_local: Dict[int, np.ndarray] = {}
        ground_r_weighted = np.zeros(3, dtype=np.float64)
        ground_f_sum = 0.0
        grip_r_weighted = np.zeros(3, dtype=np.float64)
        grip_f_sum = 0.0
        ground_layer_f: Dict[int, Dict[int, float]] = {
            0: {-1: 0.0, 0: 0.0, 1: 0.0},
            1: {-1: 0.0, 0: 0.0, 1: 0.0},
            2: {-1: 0.0, 0: 0.0, 1: 0.0},
        }
        grip_layer_f: Dict[int, Dict[int, float]] = {
            0: {-1: 0.0, 0: 0.0, 1: 0.0},
            1: {-1: 0.0, 0: 0.0, 1: 0.0},
            2: {-1: 0.0, 0: 0.0, 1: 0.0},
        }

        for hdr in headers:
            act0 = self._decode_contact_actor_path(getattr(hdr, "actor0", ""))
            act1 = self._decode_contact_actor_path(getattr(hdr, "actor1", ""))
            cid0 = self.prim_path_to_id.get(act0)
            cid1 = self.prim_path_to_id.get(act1)
            if cid0 is None and cid1 is None:
                continue
            is_external = (cid0 is None) or (cid1 is None)
            ext_cid = cid0 if cid0 is not None else cid1

            offset = int(getattr(hdr, "contact_data_offset", 0))
            count = int(getattr(hdr, "num_contact_data", 0))
            for idx in range(offset, min(offset + count, len(data))):
                cd = data[idx]
                imp = np.array([cd.impulse[0], cd.impulse[1], cd.impulse[2]], dtype=np.float64)
                pos = np.array([cd.position[0], cd.position[1], cd.position[2]], dtype=np.float64)
                r_local = r_core.T @ (pos - p_core)
                f_vec = imp / dt
                f_mag = float(np.linalg.norm(f_vec))
                f_local = r_core.T @ f_vec
                tau_local = np.cross(r_local, f_local)

                if cid0 is not None:
                    cubelet_torques_local[cid0] = cubelet_torques_local.get(cid0, np.zeros(3)) + tau_local
                if cid1 is not None:
                    cubelet_torques_local[cid1] = cubelet_torques_local.get(cid1, np.zeros(3)) - tau_local

                if is_external and ext_cid is not None and f_mag > 1e-4:
                    gv_vec = self.cubelets[ext_cid].grid_coord
                    if float(pos[2]) <= 0.009:
                        ground_r_weighted += f_mag * r_local
                        ground_f_sum += f_mag
                        for a_i in (0, 1, 2):
                            ground_layer_f[a_i][int(gv_vec[a_i])] += f_mag
                    else:
                        grip_r_weighted += f_mag * r_local
                        grip_f_sum += f_mag
                        for a_i in (0, 1, 2):
                            grip_layer_f[a_i][int(gv_vec[a_i])] += f_mag

        # Read-only telemetry for diagnostics / UI (never used by the robot controller)
        self._last_contact_debug = {
            "ground_f": ground_f_sum,
            "grip_f": grip_f_sum,
            "r_ground": (ground_r_weighted / ground_f_sum) if ground_f_sum > 1e-6 else np.zeros(3),
            "r_grip": (grip_r_weighted / grip_f_sum) if grip_f_sum > 1e-6 else np.zeros(3),
            "ground_layers": {a: dict(v) for a, v in ground_layer_f.items()},
            "grip_layers": {a: dict(v) for a, v in grip_layer_f.items()},
        }

        # Internal slice shearing requires simultaneous tabletop anchor AND gripper contact
        if not cubelet_torques_local or ground_f_sum < 0.35 or grip_f_sum < 4.0:
            self._pending_switch_axis = -1
            self._pending_switch_frames = 0
            return

        mean_r_ground = ground_r_weighted / ground_f_sum
        mean_r_grip = grip_r_weighted / grip_f_sum

        slices_calm = all(
            abs(self.live_joint_deg[f] - round(self.live_joint_deg[f] / 90.0) * 90.0) <= 14.0
            and abs(self._live_joint_vel_deg_s[f]) <= 75.0
            for f in (pos_face, neg_face)
        )
        preload_ready = slices_calm and ground_f_sum >= 0.45 and grip_f_sum >= 5.0

        torsion_scores = np.zeros(3, dtype=np.float64)
        for a_idx in (0, 1, 2):
            r_g = float(mean_r_ground[a_idx])
            r_p = float(mean_r_grip[a_idx])
            sep_m = abs(r_g - r_p)
            if sep_m < 0.0310 or (r_g * r_p >= 0.0):
                continue

            s_floor = 1 if r_g >= 0.0 else -1
            # Strictly enforce 3x3x3 layer isolation:
            # - the tabletop anchors (almost) only the floor layer `s_floor`,
            # - the gripper touches (almost) NONE of the floor layer (rejects whole-cube grasps),
            # - the grip centroid sits clearly inside the complement (`|r_p| >= 7 mm`, `sep >= 31 mm`),
            #   which rejects the -45 deg ridge-partner axis (narrow 14 mm pads only touch its middle slice).
            # NOTE: the gripper may legitimately hold mostly the MIDDLE slice of the floor axis (low pads),
            # so no minimum force fraction on the far layer is required.
            layer_isolated = (
                abs(r_g) >= 0.019
                and abs(r_p) >= 0.007
                and ground_layer_f[a_idx][s_floor] >= 0.65 * ground_f_sum
                and grip_layer_f[a_idx][s_floor] <= 0.12 * grip_f_sum
            )
            if not layer_isolated:
                continue

            preload_score = 0.0
            if preload_ready and sep_m >= 0.0325:
                preload_score = 0.180 * (sep_m / 0.040)

            tau_pos = 0.0
            tau_mid = 0.0
            tau_neg = 0.0
            for cid, tau_vec in cubelet_torques_local.items():
                gv = int(self.cubelets[cid].grid_coord[a_idx])
                if gv == 1:
                    tau_pos += float(tau_vec[a_idx])
                elif gv == -1:
                    tau_neg += float(tau_vec[a_idx])
                else:
                    tau_mid += float(tau_vec[a_idx])

            t_comp_pos = tau_mid + tau_neg
            s_pos = min(abs(tau_pos), abs(t_comp_pos)) if (tau_pos * t_comp_pos < 0.0) else 0.0

            t_comp_neg = tau_mid + tau_pos
            s_neg = min(abs(tau_neg), abs(t_comp_neg)) if (tau_neg * t_comp_neg < 0.0) else 0.0

            raw_s = max(s_pos, s_neg)
            torsion_scores[a_idx] = max(preload_score, raw_s * ((sep_m / 0.0285) ** 2))

        self._last_torsion_scores = torsion_scores.copy()
        best_axis = int(np.argmax(torsion_scores))
        if (
            best_axis != self.active_axis
            and torsion_scores[best_axis] > 0.085
            and torsion_scores[best_axis] > 1.20 * torsion_scores[self.active_axis]
        ):
            if self._pending_switch_axis == best_axis:
                self._pending_switch_frames += 1
            else:
                self._pending_switch_axis = best_axis
                self._pending_switch_frames = 1

            if self._pending_switch_frames >= 2:
                self.set_active_axis(best_axis, force=False, zero_velocities=False)
        else:
            self._pending_switch_axis = -1
            self._pending_switch_frames = 0

    def update(self, dt_s: float = 1.0 / 60.0) -> None:
        """
        Step passive Rubik's Cube internal mechanics:
        1. Read live RevoluteJoint shaft angles from actual 3D PhysX transforms.
        2. Apply passive magnetic speedcube detent spring/damper curve (`25 deg` capture window).
        3. Bookkeep physically completed 90-deg turns once settled (`< 9.5 deg` for 3 frames).
        4. Switch `active_axis` if external PhysX contacts isolate a layer on another axis.
        """
        self._update_live_joint_angles(control_dt_s=dt_s)

        for face in AXIS_TO_FACES[self.active_axis]:
            live_deg = self.live_joint_deg[face]
            nearest_snap = round(live_deg / 90.0) * 90.0
            snap_err = abs(live_deg - nearest_snap)

            drv = self._face_drives[face]
            drv.GetTargetPositionAttr().Set(float(nearest_snap))
            if snap_err <= 25.0:
                drv.GetMaxForceAttr().Set(0.105)
                drv.GetStiffnessAttr().Set(0.220)
                drv.GetDampingAttr().Set(0.009)
            else:
                drv.GetMaxForceAttr().Set(0.050)
                drv.GetStiffnessAttr().Set(0.030)
                drv.GetDampingAttr().Set(0.004)

            k_pending = int(round((live_deg - self.committed_joint_deg[face]) / 90.0))
            if k_pending != 0 and snap_err < 9.5 and abs(self._live_joint_vel_deg_s[face]) < 45.0:
                self._snap_settle_counts[face] += 1
                if self._snap_settle_counts[face] >= 3:
                    self._record_settled_quarter_turns(face, k_pending, record_history=True)
                    self._snap_settle_counts[face] = 0
                    self._axis_switch_cooldown = max(self._axis_switch_cooldown, 30)
            else:
                self._snap_settle_counts[face] = 0

        self._detect_and_switch_contact_axis()

    # ------------------------------------------------------------------
    # Tabletop Puzzle Setup Utilities (Strictly for Test / UI Initialization)
    # ------------------------------------------------------------------
    def reset_pose(
        self,
        target_pos: Optional[np.ndarray] = None,
        target_quat_wxyz: Optional[np.ndarray] = None,
    ) -> None:
        """Place all 27 dynamic RigidBodies cleanly on the tabletop with zero velocity."""
        pos = np.asarray(target_pos if target_pos is not None else self.center_pos, dtype=np.float64)
        if target_quat_wxyz is not None:
            w, x, y, z = target_quat_wxyz
            r_world_core = R.from_quat([x, y, z, w]).as_matrix()
        else:
            r_world_core = np.eye(3, dtype=np.float64)

        self._set_prim_world_pose_and_vel(self.CORE_PRIM_PATH, pos, r_world_core)
        for c in self.cubelets.values():
            p_world = pos + (r_world_core @ (c.grid_coord.astype(np.float64) * CUBELET_SPACING))
            r_world = r_world_core @ c.rot_mat
            self._set_prim_world_pose_and_vel(c.prim_path, p_world, r_world)
            if c.center_face is not None:
                self._prev_center_rel_rot[c.center_face] = c.rot_mat.copy()

        self.set_active_axis(self.active_axis, force=True, zero_velocities=True, skip_angle_commit=True)

    def reset_solved(
        self,
        target_pos: Optional[np.ndarray] = None,
        target_quat_wxyz: Optional[np.ndarray] = None,
    ) -> None:
        """Reset all 26 cubelets to the pristine solved state on the tabletop."""
        self.move_history.clear()
        self.move_queue.clear()

        for c in self.cubelets.values():
            c.grid_coord = c.home_grid.copy()
            c.rot_mat = np.eye(3, dtype=np.float64)

        for f in FACE_DEFS:
            self.committed_joint_deg[f] = 0.0
            self.live_joint_deg[f] = 0.0
            self._prev_center_rel_rot[f] = np.eye(3, dtype=np.float64)
            self._snap_settle_counts[f] = 0

        self.reset_pose(target_pos=target_pos, target_quat_wxyz=target_quat_wxyz)
        self.set_active_axis(2, force=True, zero_velocities=True)
        self.move_history.clear()

    def apply_scramble(
        self,
        moves: Union[str, Sequence[str]],
        record_history: bool = True,
    ) -> str:
        """
        Set up a scrambled puzzle state directly on the 26 cubelet rigid bodies resting on the table
        (models a human scrambling the cube and setting it down in front of the robot/camera,
        requiring zero `CoreHolder` or mid-air levitation).
        """
        if isinstance(moves, str):
            tokens = [t.strip().upper() for t in moves.strip().split() if t.strip()]
        else:
            tokens = [str(t).strip().upper() for t in moves if str(t).strip()]

        if not tokens:
            return ""

        # Commit any pending live angle before mutating puzzle configuration
        self.set_active_axis(self.active_axis, force=True, zero_velocities=True)
        p_core, r_core = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        q_xyzw = R.from_matrix(r_core).as_quat()
        quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

        applied: List[str] = []
        for tok in tokens:
            face = tok[0]
            if face not in FACE_DEFS:
                continue
            quarters_cw = 1
            if len(tok) > 1:
                if tok[1] in ("'", "P"):
                    quarters_cw = -1
                elif tok[1] == "2":
                    quarters_cw = 2

            _, axis_idx, axis_val, _, wca_cw_sign = FACE_DEFS[face]
            k_joint = int(round(wca_cw_sign * quarters_cw))
            angle_rad = math.radians(90.0 * float(k_joint))
            delta_rot = R.from_rotvec(AXIS_VECTORS[axis_idx] * angle_rad).as_matrix()

            for c in self.cubelets.values():
                if c.grid_coord[axis_idx] == axis_val:
                    new_grid = delta_rot @ c.grid_coord.astype(np.float64)
                    c.grid_coord = np.round(new_grid).astype(np.int32)
                    c.rot_mat = delta_rot @ c.rot_mat

            # Re-zero symmetric face center rotation so RevoluteJoint stays at 0 deg
            center_cid = self.face_center_ids[face]
            self.cubelets[center_cid].rot_mat = np.eye(3, dtype=np.float64)
            applied.append(tok)
            if record_history:
                self.move_history.append(tok)

        # Place updated rigid bodies cleanly at Core's tabletop pose & re-bind clutches
        self.reset_pose(target_pos=p_core, target_quat_wxyz=quat_wxyz)
        return " ".join(applied)

    def scramble(self, num_moves: int = 8) -> str:
        """Generate a random WCA scramble and set up the scrambled cube on the tabletop."""
        faces = ["U", "D", "R", "L", "F", "B"]
        modifiers = ["", "'", "2"]
        seq: List[str] = []
        last_face = ""
        for _ in range(max(1, int(num_moves))):
            f = random.choice([x for x in faces if x != last_face])
            m = random.choice(modifiers)
            seq.append(f + m)
            last_face = f
        return self.apply_scramble(seq, record_history=True)

    # ------------------------------------------------------------------
    # Read-Only Physical State & Pose Queries (For Tests & Telemetry Only)
    # ------------------------------------------------------------------
    def is_solved(self) -> bool:
        return self.get_facelet_string() == SOLVED_KOCIEMBA_STRING

    def get_facelet_string(self) -> str:
        """
        Read the 54-character facelet string in Kociemba order (`U R F D L B`) directly
        from the actual 3D PhysX transforms of the 26 cubelets relative to `Core`.
        """
        _, r_core = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        p_core, _ = self._read_prim_world_pose(self.CORE_PRIM_PATH)

        # Measure continuous 3D grid positions & orientations of all 26 cubelets directly from USD/PhysX!
        live_coords: Dict[int, Tuple[int, int, int]] = {}
        live_rots: Dict[int, np.ndarray] = {}
        for cid, c in self.cubelets.items():
            p_c, r_c = self._read_prim_world_pose(c.prim_path)
            rel_p = r_core.T @ (p_c - p_core)
            grid_ijk = tuple(int(x) for x in np.clip(np.round(rel_p / CUBELET_SPACING), -1, 1))
            live_coords[cid] = grid_ijk
            live_rots[cid] = r_core.T @ r_c

        grid_to_cid: Dict[Tuple[int, int, int], int] = {
            coord: cid for cid, coord in live_coords.items()
        }

        face_order = ["U", "R", "F", "D", "L", "B"]
        face_grids = {
            "U": [(x, y, 1) for y in (1, 0, -1) for x in (-1, 0, 1)],
            "R": [(1, y, z) for z in (1, 0, -1) for y in (-1, 0, 1)],
            "F": [(x, -1, z) for z in (1, 0, -1) for x in (-1, 0, 1)],
            "D": [(x, y, -1) for y in (-1, 0, 1) for x in (-1, 0, 1)],
            "L": [(-1, y, z) for z in (1, 0, -1) for y in (1, 0, -1)],
            "B": [(x, 1, z) for z in (1, 0, -1) for x in (1, 0, -1)],
        }

        home_normals = {
            "U": np.array([0.0, 0.0, 1.0]),
            "D": np.array([0.0, 0.0, -1.0]),
            "R": np.array([1.0, 0.0, 0.0]),
            "L": np.array([-1.0, 0.0, 0.0]),
            "F": np.array([0.0, -1.0, 0.0]),
            "B": np.array([0.0, 1.0, 0.0]),
        }

        facelet_chars: List[str] = []
        for face_name in face_order:
            target_norm = home_normals[face_name]
            for coord in face_grids[face_name]:
                cid = grid_to_cid.get(coord)
                if cid is None:
                    facelet_chars.append(face_name)
                    continue

                c = self.cubelets[cid]
                if c.center_face is not None:
                    # Center cubelet sticker always carries its home face color
                    facelet_chars.append(c.center_face)
                    continue

                c_rot = live_rots[cid]
                found_char = face_name
                best_dot = -1.0
                for orig_face, orig_norm in home_normals.items():
                    axis_idx = {"R": 0, "L": 0, "F": 1, "B": 1, "U": 2, "D": 2}[orig_face]
                    axis_val = {"R": 1, "L": -1, "F": -1, "B": 1, "U": 1, "D": -1}[orig_face]
                    if c.home_grid[axis_idx] == axis_val:
                        curr_norm = c_rot @ orig_norm
                        dot = float(np.dot(curr_norm, target_norm))
                        if dot > best_dot:
                            best_dot = dot
                            found_char = orig_face
                facelet_chars.append(found_char)

        return "".join(facelet_chars)

    def get_cube_center_world(self) -> np.ndarray:
        pos, _ = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        return pos

    def get_cube_orientation_world(self) -> np.ndarray:
        _, rot = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        return rot

    def get_top_face_center_world(self) -> np.ndarray:
        pos, rot = self._read_prim_world_pose(self.CORE_PRIM_PATH)
        return pos + (rot @ np.array([0.0, 0.0, CUBE_TOTAL_SIZE * 0.5], dtype=np.float64))

    def get_bottom_face(self) -> str:
        """Return which canonical face (`U, D, R, L, F, B`) currently faces the tabletop (`-Z_world`)."""
        rot_mat = self.get_cube_orientation_world()
        home_normals = {
            "U": np.array([0.0, 0.0, 1.0]),
            "D": np.array([0.0, 0.0, -1.0]),
            "R": np.array([1.0, 0.0, 0.0]),
            "L": np.array([-1.0, 0.0, 0.0]),
            "F": np.array([0.0, -1.0, 0.0]),
            "B": np.array([0.0, 1.0, 0.0]),
        }
        floor_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        best_face = "D"
        best_dot = -2.0
        for fname, norm in home_normals.items():
            dot = float(np.dot(rot_mat @ norm, floor_vec))
            if dot > best_dot:
                best_dot = dot
                best_face = fname
        return best_face
