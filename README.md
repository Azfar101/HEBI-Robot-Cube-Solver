# HEBI Robotics A-2085-05G — 100% Pure-Physics Rubik's Cube Solver & Sim-to-Real Suite

Complete simulation, closed-form 5-DoF kinematics, RGB-D computer vision, **100% pure-physics robotic manipulation**, and **Sim-to-Real hardware control** for the **HEBI Robotics A-2085-05G** (5-DoF X-Series Arm with `X5Parallel` Gripper, `J5` omitted) built on **NVIDIA Isaac Sim 6.2.0**, **Intel RealSense D435 RGB-D**, **Kociemba Two-Phase Optimal Solver**, and **`hebi-py`**.

---

## 1. Zero-Cheat Pure-Physics Architecture

Previously, the Rubik's Cube had a hidden 6-DoF world-to-core servo (`/World/RubiksCube/Joints/CoreHolder`) and forced state commits that caused the cube to rotate/translate into the target state by itself even when the robot failed to physically grasp or turn it.

**Every simulator shortcut has been permanently removed:**
1. **Passive 27-Rigid-Body Cube (`src/hebi_isaac/rubiks_cube.py`)**:
   - No `CoreHolder` world joint, no kinematic toggling during manipulation, no mid-air SLERP levitation, and no motorized `queue_move` drives.
   - `Core` + 26 `Cubelet` rigid bodies interact strictly via PhysX rigid-body contact with the gripper finger pads and tabletop, coupled internally by 6 passive `RevoluteJoint` shafts (`U, D, R, L, F, B`), passive 90° magnetic detent springs, and opposing-slice contact torsion clutching (`X / Y / Z`).
2. **Decoupled Physical Manipulation Planner (`src/hebi_isaac/manipulator.py`)**:
   - `RubiksManipulator` holds **zero reference** to `RubiksCube` (`hasattr(manipulator, "cube") == False`).
   - Operates exclusively on live RGB-D `CubePoseEstimate` / `CubeStateAggregator` observations and outputs time-parameterized (`dt_s` seconds) 5th-order minimum-jerk joint position & velocity trajectories bounded by hardware actuator limits.
3. **Direct 54/54 Sticker Vision Scanner (`src/hebi_isaac/cube_pose_estimator.py`)**:
   - Directly observes **all 54 stickers across all 6 faces (`U, R, F, D, L, B`)** via robotic multi-view presentation (`allow_topological_d_inference=False` by default).
   - Combines vectorized multi-plane RANSAC, depth-occlusion gating (`d_expected - d_measured > 18 mm`), viewing-cosine weighting, and **6-center self-calibrating CIE Lab balanced assignment** (`scipy.optimize.linear_sum_assignment`) so illumination shifts between Isaac Sim RTX and a real room are automatically compensated.

---

## 2. Hardware Overview (`A-2085-05G` + `X5Parallel`)

In this 5-DoF X-Series configuration (`J5` omitted), the arm's end-effector orientation manifold is parameterized by radial base plane $q_1 = \operatorname{atan2}(y, x)$, pitch $\beta = q_2 - q_3 + q_4 - \pi/2$, and wrist roll $\gamma = q_6$:

| Joint | HEBI Module Name | Actuator Model | Continuous Torque | Safe Plan Vel | Position $K_p$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **J1** | `J1_base` | `X8-9` | 23.0 Nm | 1.80 rad/s | 50.0 |
| **J2** | `J2_shoulder` | `X8-16` | 44.0 Nm | 1.35 rad/s | 75.0 |
| **J3** | `J3_elbow` | `X8-9` | 23.0 Nm | 1.80 rad/s | 30.0 |
| **J4** | `J4_wrist1` | `X5-1` | 2.5 Nm | 3.20 rad/s | 10.0 |
| **J6** | `J6_wrist3` | `X5-1` | 2.5 Nm | 4.20 rad/s | 5.0 |
| **Gripper** | `gripperSpool` | `X5-1` + `X5Parallel` | **`+1.0 Nm` (open) / `-5.0 Nm` (clamp)** | — | 1.0 (Effort) |

---

## 3. Physical Manipulation Primitives

Because a 5-DoF arm without `J5` cannot yaw its wrist independently while tilted, all 18 WCA outer-layer moves (`U, D, R, L, F, B` with `CW`, `CCW`, `2`) are physically executed from two verified primitives:

1. **90° Whole-Cube Inward Pitch Flip (`FLIP_90`)**:
   - Grasps full cube (`Z_tcp = 16 mm`, `+10 mm` radial offset), lifts to `Z = 103 mm`, pitches inward to `beta = -84°` (`J6 = 0°`), sets gently onto tabletop (`Z_cube = 31 mm`), releases, and retracts clear along `+Z`.
2. **`-45°` Floor-Edge Isolated Layer Twist (`TWIST_FLOOR_LAYER`)**:
   - Clamps **only** the upper two layers (`U + E`) at `Z_tcp = 25.5 mm` (`5 mm` above the `18.8 mm` bottom layer).
   - Lifts and tilts to `beta = -45°` at `Z_cube = 39.2 mm` so the `57 mm` bottom edge of the floor slice locks geometrically into the high-friction tabletop mat.
   - Rotates `J6` with `4.5°` speedcube detent overtwist (`-94.5° -> -90°` for CW `X`, `+94.5° -> +90°` for CCW `X'`, `-184.5° -> -180°` for double turn `X2`), sets flat on the tabletop, releases, lifts vertically clear (`Z = 105 mm`), and rewinds `J6` to `0°`.

---

## 4. Project Structure

```text
D:\HEBI Rubick Solver\
├── launch_hebi_isaac.bat          # One-click Windows launcher for Isaac Sim 6.2 GUI
├── run_simulation.py              # Main entry point (GUI, --headless-test, --real-robot, --real-camera)
├── config/
│   ├── solver_sim2real.yaml       # Centralized Sim-to-Real calibration, limits, TCP heights & extrinsics
│   ├── A-2085-05G.cfg.yaml        # Official 5-DoF HEBI system configuration
│   ├── hrdf/A-2085-05G.hrdf       # Official HEBI Robot Description Format (95 mm X5Parallel TCP)
│   └── gains/
│       ├── A-2085-05.xml          # Official 5-DoF arm PID gains
│       └── A-2080-01.xml          # Official X5Parallel gripper spool gains
├── assets/
│   ├── meshes/                    # Official HEBI STL/OBJ meshes
│   ├── urdf/A-2085-05G.urdf       # Standalone URDF generated from official HEBI xacro
│   └── usd/A-2085-05G/            # OpenUSD robot asset for Isaac Sim 6.2
└── src/hebi_isaac/
    ├── __init__.py
    ├── kinematics.py              # Closed-form 5-DoF elbow-up IK, safety collision guard, gravity comp
    ├── rubiks_cube.py             # Pure passive 27-rigid-body PhysX Rubik's Cube (zero servo cheats)
    ├── manipulator.py             # Decoupled min-jerk physical manipulation & closed-loop solver engine
    ├── realsense_camera.py        # StationaryRealSenseCamera (Sim) + RealSenseHardwareCamera (pyrealsense2)
    ├── cube_pose_estimator.py     # Multi-plane RANSAC 6D pose + 6-center CIE Lab 54-sticker scanner
    ├── real_hardware.py           # HebiRealRobotBridge: velocity FF, slew limiter, gripper effort, Soft E-Stop
    └── sim_app.py                 # HebiIsaacSimulation + docked Control Center UI
```

---

## 5. Quick Start & Verification

### 1. Launch Interactive Isaac Sim 6.2 GUI
```powershell
.\launch_hebi_isaac.bat
```
Inside the **HEBI A-2085-05G Rubik's Solver & Sim-to-Real** panel:
- Click **Scramble (8 Moves)** to randomize the cube on the tabletop.
- Click **Scan & Robot Solve (Full Auto)** to watch the robot park clear for the camera, physically flip and rotate the cube to directly scan all 54/54 stickers, compute the optimal Kociemba solution, and physically solve the cube via `-84°` flips and `-45°` floor-edge twists.

### 2. Run the Automated Pure-Physics Headless Verification Suite
```powershell
.\.venv\Scripts\python.exe run_simulation.py --headless-test
```

---

## 6. Sim-to-Real Transfer Precautions & Deployment Checklist

All hardware parameters live in [`config/solver_sim2real.yaml`](file:///d:/HEBI%20Rubick%20Solver/config/solver_sim2real.yaml). Before running on your physical HEBI `A-2085-05G` arm:

1. **Worksurface & High-Friction Silicone Mat**:
   - Place a thin (`1–2 mm`) high-friction non-slip silicone/rubber mat centered at `[0.38 m, 0.00 m]` in front of the robot base (`table_surface_z_m` in `config/solver_sim2real.yaml`), matching the high-friction tabletop contact required for `-45°` floor-edge layer locking.
   - Use a magnetic speedcube (e.g., `56–57 mm` stickerless or stickered speedcube) lubricated for low breakaway torque (`< 0.15 Nm`).
   - Apply thin high-grip rubber/silicone tape to the inner `X5Parallel` finger pads.
2. **Verify Ethernet Actuator Discovery & Gains**:
   ```powershell
   .\.venv\Scripts\python.exe run_simulation.py --scan-only
   ```
   Confirm `J1_base`, `J2_shoulder`, `J3_elbow`, `J4_wrist1`, `J6_wrist3`, and `gripperSpool` appear under family `Arm`.
3. **Shoulder Gas Spring Setting**:
   - Official HEBI `A-2085-05G` kits often include a mechanical gas spring across `J2_shoulder`. Toggle `enable_gas_spring_comp: true` (or click the **Gas Spring** checkbox in the UI) if your physical arm has the gas spring installed (`-7.0 Nm` offset).
4. **Calibrate Physical Intel RealSense D435 Extrinsics (`pyrealsense2`)**:
   - Install `pip install pyrealsense2` in `.venv` if not already installed.
   - Place a `50 mm` `DICT_4X4_50` ArUco marker (ID `0`, `+X` forward, `+Y` left) flat on the mat at `[0.38, 0.0, 0.0]` and run:
     ```powershell
     .\.venv\Scripts\python.exe run_simulation.py --calibrate-camera --aruco-id 0
     ```
   - Paste the printed `4x4` `real_extrinsics_T_world_cam` matrix into `config/solver_sim2real.yaml`.
5. **Safe First Live Hardware Run**:
   - Keep a hand near power or the red **SOFT E-STOP** button in the UI (`HebiRealRobotBridge` also automatically trips Soft E-Stop into compliant gravity-compensated hold if joint following error exceeds `0.38 rad` for `> 0.35 s` or if any commanded link violates `min_link_table_clearance_m = 6 mm`).
   - Launch synchronized Sim-to-Real mode:
     ```powershell
     .\.venv\Scripts\python.exe run_simulation.py --real-robot --real-camera
     ```
