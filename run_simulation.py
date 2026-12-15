#!/usr/bin/env python3
"""
Main Entry Point for the HEBI Robotics A-2085-05G (5-DoF X-Series Arm + X5Parallel Gripper, J5 omitted)
100% Pure-Physics Rubik's Cube Solver & Sim-to-Real Environment in NVIDIA Isaac Sim 6.2.

Usage:
  1. Interactive GUI Mode (default):
     .venv\\Scripts\\python.exe run_simulation.py

  2. Automated Pure-Physics Headless Verification Suite (Zero Simulator Cheats):
     .venv\\Scripts\\python.exe run_simulation.py --headless-test

  3. Scan Ethernet Network for Physical HEBI X-Series Modules:
     .venv\\Scripts\\python.exe run_simulation.py --scan-only

  4. Live Sim-to-Real Execution (Physical HEBI Arm + Optional USB3 RealSense D435):
     .venv\\Scripts\\python.exe run_simulation.py --real-robot --real-camera

  5. Calibrate Physical RealSense D435 Tabletop Extrinsics from ArUco Marker:
     .venv\\Scripts\\python.exe run_simulation.py --calibrate-camera --aruco-id 0

  6. Remote Sim-to-Real via Ubuntu Laptop Agent (`scripts/robot_agent.py`):
     .venv\\Scripts\\python.exe run_simulation.py --remote-host 192.168.50.127 --real-robot --real-camera
     .venv\\Scripts\\python.exe run_simulation.py --scan-only --remote-host 192.168.50.127
     .venv\\Scripts\\python.exe run_simulation.py --calibrate-camera --remote-host 192.168.50.127 --save-calibration
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))
if str(WORKSPACE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))


def _disable_windows_console_quickedit() -> None:
    """
    Disable Windows Command Prompt 'QuickEdit Mode' so clicking inside the console window
    cannot pause stdout and cause the Isaac Sim GUI window to become 'Not Responding'.
    """
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        stdin_handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(stdin_handle, ctypes.byref(mode)):
            ENABLE_QUICK_EDIT_MODE = 0x0040
            ENABLE_EXTENDED_FLAGS = 0x0080
            new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
            kernel32.SetConsoleMode(stdin_handle, new_mode)
    except Exception:
        pass


def run_network_scan_only(remote_host: str | None = None, remote_port: int = 8765) -> int:
    print("=" * 72)
    if remote_host:
        from hebi_isaac.remote_bridge import RemoteHardwareClient, RemoteHebiRobotBridge

        print(f"Scanning Ethernet on remote Ubuntu agent ({remote_host}:{remote_port}) for HEBI actuators...")
        print("=" * 72)
        client = RemoteHardwareClient(host=remote_host, port=remote_port)
        if not client.start(wait_connect_s=3.0):
            print(f"[ERROR] Could not connect to Ubuntu robot_agent at ws://{remote_host}:{remote_port}")
            print(f"        Detail: {client.last_error}")
            client.stop()
            return 1
        try:
            bridge = RemoteHebiRobotBridge(client)
            modules = bridge.scan_network(wait_time_s=2.5)
        finally:
            client.stop()
    else:
        from hebi_isaac.real_hardware import HebiRealRobotBridge

        print("Scanning local network for physical HEBI Robotics actuators...")
        print("=" * 72)
        bridge = HebiRealRobotBridge()
        modules = bridge.scan_network(wait_time_s=2.5)

    if not modules:
        print("[INFO] No HEBI modules detected on the network right now.")
        print("       When you connect your HEBI arm via Ethernet and power it on,")
        print("       re-run this scan or click 'Scan Network' inside the Isaac Sim UI.")
    else:
        print(f"[OK] Discovered {len(modules)} HEBI module(s):")
        for m in modules:
            print(f"  - Family: {m.family:<12} Name: {m.name:<16} Serial: {m.serial_number:<12} MAC: {m.mac_address}")
    return 0


def run_camera_calibration_only(
    aruco_id: int = 0,
    remote_host: str | None = None,
    remote_port: int = 8765,
    save_to_yaml: bool = False,
) -> int:
    from hebi_isaac.kinematics import DEFAULT_SIM2REAL_YAML, load_sim2real_config

    cfg = load_sim2real_config()
    cam_cfg = cfg.get("camera", {})
    client = None
    if remote_host:
        from hebi_isaac.remote_bridge import RemoteHardwareClient, RemoteRealSenseCamera

        client = RemoteHardwareClient(host=remote_host, port=remote_port)
        if not client.start(wait_connect_s=3.0):
            print(f"[ERROR] Could not connect to Ubuntu robot_agent at ws://{remote_host}:{remote_port}")
            client.stop()
            return 1
        cam = RemoteRealSenseCamera(
            client,
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=int(cam_cfg.get("fps", 30)),
        )
    else:
        from hebi_isaac.realsense_camera import RealSenseHardwareCamera

        cam = RealSenseHardwareCamera(
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=int(cam_cfg.get("fps", 30)),
        )

    if not cam.initialize_sensor():
        print("[ERROR] Could not start Intel RealSense D435 camera.")
        if client is not None:
            client.stop()
        return 1
    try:
        marker_xy = cam_cfg.get("aruco_table_xy_m", [0.38, 0.0])
        marker_len = float(cam_cfg.get("aruco_marker_size_m", 0.050))
        yaml_target = DEFAULT_SIM2REAL_YAML if save_to_yaml else None
        T_world_cam = cam.calibrate_extrinsics_from_aruco(
            marker_size_m=marker_len,
            marker_world_center=(float(marker_xy[0]), float(marker_xy[1]), 0.0),
            marker_id=aruco_id,
            save_to_yaml=yaml_target,
        )
        if T_world_cam is None:
            print(f"[ERROR] ArUco marker ID={aruco_id} not detected in camera view.")
            return 1
        print("[OK] Calibrated RealSense D435 `real_extrinsics_T_world_cam`:")
        for row in T_world_cam:
            print(f"  - [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}, {row[3]:.6f}]")
        if save_to_yaml:
            print(f"[OK] Saved directly to {DEFAULT_SIM2REAL_YAML}")
        else:
            print("     (Re-run with --save-calibration to write automatically into config/solver_sim2real.yaml)")
        return 0
    finally:
        cam.stop()
        if client is not None:
            client.stop()


def _step_until_manipulator_idle(sim, sim_app, max_frames: int) -> int:
    """Step physics & closed-loop robot control until `sim.rubiks_manipulator` completes."""
    frames = 0
    for frames in range(1, max_frames + 1):
        sim.step_control()
        sim_app.update()
        if not sim.rubiks_manipulator.is_busy:
            return frames
    raise AssertionError(
        f"Robotic manipulation timed out after {max_frames} frames "
        f"(active_action={sim.rubiks_manipulator.active_action}, status='{sim.rubiks_manipulator.status_text}')"
    )


def run_simulation(
    headless_test: bool = False,
    max_frames: int = 0,
    hide_gizmo: bool = False,
    real_robot: bool = False,
    real_camera: bool = False,
    remote_host: str | None = None,
    remote_port: int = 8765,
    replay_dir: str | None = None,
    replay_mode: str = "measured",
    headless_replay: bool = False,
    transition_style: str = "showcase",
    show_hud: bool = True,
    sync_cube_tabletop: bool = False,
) -> int:
    _disable_windows_console_quickedit()

    from isaacsim import SimulationApp

    is_headless = bool(headless_test or headless_replay)
    sim_app = SimulationApp(
        {
            "headless": is_headless,
            "width": 1600,
            "height": 950,
            "window_width": 1680,
            "window_height": 980,
            "multi_gpu": False,
        }
    )
    exit_code = 0
    try:
        import kociemba
        import numpy as np
        from scipy.spatial.transform import Rotation as R

        from hebi_isaac.kinematics import OBSERVE_CLEAR_JOINTS
        from hebi_isaac.manipulator import ManipulationAction
        from hebi_isaac.real_hardware import ControlBridgeMode, HebiRealRobotBridge
        from hebi_isaac.rubiks_cube import SOLVED_KOCIEMBA_STRING
        from hebi_isaac.sim_app import (
            HebiIsaacSimulation,
            SimControlMode,
            read_xform_world_pose,
            set_xform_world_pose,
        )

        sim = HebiIsaacSimulation(
            sim_app,
            headless=is_headless,
            show_target_gizmo=(not is_headless and not hide_gizmo),
            use_real_camera=real_camera,
            remote_host=remote_host,
            remote_port=remote_port,
        )
        sim.setup_scene()
        sim.initialize_articulation()

        if real_robot:
            print("[Sim2Real] Connecting physical HEBI A-2085-05G arm...")
            if sim.hardware_bridge.connect(kinematics=sim.kinematics, align_to_pose=sim.commanded_arm_joints):
                sim.hardware_bridge.mode = ControlBridgeMode.SIM_TO_REAL
                print("[Sim2Real] Connected and synchronized in SIM_TO_REAL mode!")
            else:
                print(f"[Sim2Real] WARNING: {sim.hardware_bridge.last_status_message}")

        if headless_test:
            print("\n" + "=" * 76)
            print("Running 100% Pure-Physics Headless Verification Suite — HEBI A-2085-05G")
            print("=" * 76)

            # ------------------------------------------------------------------
            # TEST 1: Strict Zero-Cheat & Sim-to-Real Hardware Safety Audit
            # ------------------------------------------------------------------
            core_holder_prim = sim.stage.GetPrimAtPath("/World/RubiksCube/Joints/CoreHolder")
            stand_prim = sim.stage.GetPrimAtPath("/World/RubiksCubeStand")
            assert not core_holder_prim.IsValid(), "CHEAT DETECTED: /World/RubiksCube/Joints/CoreHolder must not exist!"
            assert not stand_prim.IsValid(), "Cube stand should be removed!"
            assert not hasattr(sim.rubiks_cube, "set_core_holder"), "CHEAT DETECTED: set_core_holder must be removed!"
            assert not hasattr(sim.rubiks_cube, "queue_move"), "CHEAT DETECTED: motorized queue_move must be removed!"
            assert not hasattr(sim.rubiks_manipulator, "cube"), "CHEAT DETECTED: Manipulator must have zero cube ref!"

            eff_open = sim.hardware_bridge.sim_gripper_rad_to_real_effort(0.02)
            eff_clamp = sim.hardware_bridge.sim_gripper_rad_to_real_effort(0.56)
            assert eff_open > 0.5 and eff_clamp < -3.5, (
                f"Hardware gripper effort polarity wrong: open={eff_open:.2f} Nm, clamp={eff_clamp:.2f} Nm"
            )
            sim.hardware_bridge.trigger_estop("Unit test E-Stop check")
            assert sim.hardware_bridge.estop_tripped, "Soft E-Stop failed to latch"
            sim.hardware_bridge.clear_estop()
            assert not sim.hardware_bridge.estop_tripped, "Soft E-Stop failed to clear"
            print(
                f"[TEST 1] Anti-Cheat & Hardware Safety Audit -> PASS "
                f"(Zero CoreHolder/queue_move; Gripper Open={eff_open:+.1f} Nm, Clamp={eff_clamp:+.1f} Nm)"
            )

            # ------------------------------------------------------------------
            # TEST 2: 5-DoF Analytical Manifold IK, Joint Control & Safety Guard
            # ------------------------------------------------------------------
            sim.control_mode = SimControlMode.MANUAL_JOINTS
            test_manual_q = np.array([0.35, 1.15, 1.45, 0.45, 0.25], dtype=np.float64)
            sim.commanded_arm_joints = test_manual_q.copy()
            sim.gripper_open_rad = 0.02
            for _ in range(110):
                sim.step_control()
                sim_app.update()

            measured_q = sim.read_sim_arm_joints()
            joint_err = float(np.max(np.abs(measured_q - test_manual_q)))
            assert joint_err < 0.08, f"Manual joint control error too high: {joint_err:.4f} rad"

            sim.control_mode = SimControlMode.TARGET_IK
            sim.track_orientation = False
            home_ee, _, _ = sim.kinematics.forward_kinematics(sim.measured_arm_joints)
            target_point = home_ee + np.array([-0.04, 0.05, 0.04], dtype=np.float64)
            set_xform_world_pose(sim.stage, sim.TARGET_PRIM_PATH, target_point, sim.target_quat_wxyz)
            for _ in range(150):
                sim.step_control()
                sim_app.update()

            final_ee, _, _ = sim.kinematics.forward_kinematics(sim.read_sim_arm_joints())
            ee_err_mm = float(np.linalg.norm(target_point - final_ee) * 1000.0)
            assert ee_err_mm < 15.0, f"IK tracking error too high: {ee_err_mm:.2f} mm"

            grav_torques = sim.kinematics.get_gravity_compensation_efforts(sim.read_sim_arm_joints())
            assert len(grav_torques) == 5 and np.all(np.isfinite(grav_torques))
            safe_obs = sim.kinematics.check_configuration_safety(OBSERVE_CLEAR_JOINTS, gripper_rad=0.02)
            assert safe_obs.is_safe, f"OBSERVE_CLEAR_JOINTS should be safe: {safe_obs.reason}"
            print(
                f"[TEST 2] 5-DoF Kinematics, IK & Gravity Comp -> PASS "
                f"(JointErr={joint_err:.4f} rad, IKErr={ee_err_mm:.2f} mm, Grav={np.round(grav_torques, 2)} Nm)"
            )

            # ------------------------------------------------------------------
            # TEST 3: Intel RealSense D435 RGB-D & Occlusion-Aware 6D Pose
            # ------------------------------------------------------------------
            sim.track_orientation = True
            sim.commanded_arm_joints = OBSERVE_CLEAR_JOINTS.copy()
            sim.control_mode = SimControlMode.MANUAL_JOINTS
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.reset_pose()
            sim.cube_pose_estimator.reset_temporal_filter()
            for _ in range(50):
                sim.step_control()
                sim_app.update()

            cam = sim.realsense_camera
            rgb_frame, depth_frame = cam.capture_rgbd()
            assert rgb_frame is not None and rgb_frame.shape == (480, 640, 3)
            assert depth_frame is not None and depth_frame.shape == (480, 640)

            est_id = sim.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            assert est_id is not None, "6D pose estimation failed on identity floor cube"
            gt_id = sim.rubiks_cube.get_cube_center_world()
            err_id_mm = float(np.linalg.norm(est_id.position - gt_id) * 1000.0)
            assert err_id_mm < 2.5 and abs(est_id.yaw_deg) < 2.5, (
                f"Identity pose error too high: {err_id_mm:.2f} mm, yaw={est_id.yaw_deg:+.2f} deg"
            )
            assert "U" in est_id.visible_faces, "Top face 'U' missing in identity pose"

            # Rotated +25 deg yaw & shifted XY
            rot_yaw_deg = 25.0
            q_rot = R.from_euler("z", rot_yaw_deg, degrees=True).as_quat()
            sim.rubiks_cube.reset_pose(
                target_pos=np.array([0.395, 0.020, 0.0285], dtype=np.float64),
                target_quat_wxyz=np.array([q_rot[3], q_rot[0], q_rot[1], q_rot[2]], dtype=np.float64),
            )
            for _ in range(25):
                sim.step_control()
                sim_app.update()

            est_rot = sim.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            assert est_rot is not None, "6D pose estimation failed on rotated cube"
            err_rot_mm = float(np.linalg.norm(est_rot.position - sim.rubiks_cube.get_cube_center_world()) * 1000.0)
            err_yaw_deg = abs(est_rot.yaw_deg - rot_yaw_deg)
            assert err_rot_mm < 2.5 and err_yaw_deg < 2.5, (
                f"Rotated pose error too high: {err_rot_mm:.2f} mm, yaw_err={err_yaw_deg:.2f} deg"
            )

            # 3c: Arm-occlusion robustness (anodized red HEBI gripper hovering directly above cube!)
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.reset_pose()
            for _ in range(20):
                sim.step_control()
                sim_app.update()
            sim._trigger_manipulation(ManipulationAction.HOVER)
            _step_until_manipulator_idle(sim, sim_app, max_frames=120)
            est_occ = sim.estimate_cube_pose_from_camera(bypass_temporal_filter=True)
            assert est_occ is not None, "6D pose estimation failed under direct gripper hover occlusion"
            err_occ_mm = float(np.linalg.norm(est_occ.position - sim.rubiks_cube.get_cube_center_world()) * 1000.0)
            assert err_occ_mm < 3.0 and abs(est_occ.yaw_deg) < 3.0, (
                f"Occluded pose error too high: {err_occ_mm:.2f} mm, yaw={est_occ.yaw_deg:+.2f} deg"
            )
            print(
                f"[TEST 3] RealSense 45-deg RGB-D 6D Pose -> PASS "
                f"(Identity={err_id_mm:.2f} mm, Rotated25={err_rot_mm:.2f} mm, Occluded={err_occ_mm:.2f} mm)"
            )

            # ------------------------------------------------------------------
            # TEST 4: Pure-Physics Perception-Guided Pick-and-Place
            # ------------------------------------------------------------------
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.reset_pose()
            for _ in range(30):
                sim.step_control()
                sim_app.update()

            cube_init_gt = sim.rubiks_cube.get_cube_center_world()
            sim._trigger_manipulation(ManipulationAction.PICK_AND_PLACE)
            max_lift_m = 0.0
            for _ in range(420):
                sim.step_control()
                sim_app.update()
                c_now = sim.rubiks_cube.get_cube_center_world()
                max_lift_m = max(max_lift_m, float(c_now[2]))
                if not sim.rubiks_manipulator.is_busy:
                    break
            assert not sim.rubiks_manipulator.is_busy, "PICK_AND_PLACE timed out"
            for _ in range(25):
                sim.step_control()
                sim_app.update()

            c_final = sim.rubiks_cube.get_cube_center_world()
            xy_disp_mm = float(np.linalg.norm(c_final[:2] - cube_init_gt[:2]) * 1000.0)
            resting_z_mm = float(c_final[2] * 1000.0)
            assert max_lift_m > 0.070, f"Pick&Place lift too low: {max_lift_m*1000:.1f} mm"
            assert xy_disp_mm > 50.0, f"Pick&Place XY transport too small: {xy_disp_mm:.1f} mm"
            assert 25.0 <= resting_z_mm <= 33.0, f"Cube not resting on tabletop: {resting_z_mm:.1f} mm"

            # Verify 27-body lattice integrity (< 0.45 mm distortion)
            p_core, q_core = read_xform_world_pose(sim.stage, "/World/RubiksCube/Core")
            r_core = R.from_quat([q_core[1], q_core[2], q_core[3], q_core[0]]).as_matrix()
            max_distort_mm = max(
                float(
                    np.linalg.norm(
                        (r_core.T @ (read_xform_world_pose(sim.stage, c.prim_path)[0] - p_core)) - c.home_grid * 0.019
                    )
                    * 1000.0
                )
                for c in sim.rubiks_cube.cubelets.values()
            )
            assert max_distort_mm < 0.45, f"Cubelet lattice distortion too high: {max_distort_mm:.3f} mm"
            print(
                f"[TEST 4] Pure-Physics Pick-and-Place -> PASS "
                f"(XYDisp={xy_disp_mm:.1f} mm, MaxLift={max_lift_m*1000:.1f} mm, LatticeErr={max_distort_mm:.3f} mm)"
            )

            # ------------------------------------------------------------------
            # TEST 5: Pure-Physics 90-Deg Whole-Cube Flip (`Floor:F`)
            # ------------------------------------------------------------------
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.reset_pose()
            for _ in range(30):
                sim.step_control()
                sim_app.update()

            sim.realign_face_to_floor("F")
            flip_frames = _step_until_manipulator_idle(sim, sim_app, max_frames=700)
            for _ in range(20):
                sim.step_control()
                sim_app.update()

            floor_after_flip = sim.rubiks_cube.get_bottom_face()
            assert floor_after_flip == "F", f"Expected physical flip to put 'F' on floor, got '{floor_after_flip}'"
            assert sim.rubiks_cube.is_solved(), "Whole-cube flip altered internal Rubik's state unexpectedly!"
            print(f"[TEST 5] Pure-Physics 90-Deg Whole-Cube Flip (D -> F on Floor) -> PASS ({flip_frames} frames)")

            # ------------------------------------------------------------------
            # TEST 6: Pure-Physics Multi-Axis -45 Deg Floor-Edge Twists & Double Turn
            # ------------------------------------------------------------------
            # Compute exact algebraic reference state for 'D R2' using a temporary reset
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.apply_scramble("D R2")
            expected_dr2_facelets = sim.rubiks_cube.get_facelet_string()

            # Reset back to solved and make the ROBOT physically execute 'D R2'!
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.reset_pose()
            for _ in range(30):
                sim.step_control()
                sim_app.update()

            sim.execute_robot_solution("D R2", optimize_order=False)
            twist_frames = _step_until_manipulator_idle(sim, sim_app, max_frames=2200)
            for _ in range(25):
                sim.step_control()
                sim_app.update()

            actual_dr2_facelets = sim.rubiks_cube.get_facelet_string()
            assert actual_dr2_facelets == expected_dr2_facelets, (
                f"Physical robot 'D R2' mismatch!\n"
                f"  Expected: {expected_dr2_facelets}\n"
                f"  Actual:   {actual_dr2_facelets}\n"
                f"  History:  {sim.rubiks_cube.move_history}"
            )
            print(
                f"[TEST 6] Pure-Physics Multi-Axis Twists & 180-Deg Turn ('D R2') -> PASS "
                f"({twist_frames} frames, History={sim.rubiks_cube.move_history})"
            )

            # ------------------------------------------------------------------
            # TEST 7: Full End-to-End Scrambled 54-Sticker Scan + Physical Robot Kociemba Solve
            # ------------------------------------------------------------------
            print("\n" + "-" * 76)
            print("[TEST 7] End-to-End Scrambled 6-Face (54/54) Vision Scan + Physical Robot Solve")
            print("-" * 76)
            sim.rubiks_cube.reset_solved()
            sim.rubiks_cube.reset_pose()
            scramble_seq = "R U' F2 D"
            sim.rubiks_cube.apply_scramble(scramble_seq)
            for _ in range(35):
                sim.step_control()
                sim_app.update()

            gt_scrambled = sim.rubiks_cube.get_facelet_string()
            assert not sim.rubiks_cube.is_solved(), "Cube should be scrambled before Test 7!"
            print(f"[TEST 7a] Applied Tabletop Scramble: '{scramble_seq}' -> GT={gt_scrambled[:27]}...")

            # 7b: Autonomous 6-Face Robotic Scan (must observe all 54/54 stickers directly!)
            sim.start_full_cube_scan()
            scan_frames = _step_until_manipulator_idle(sim, sim_app, max_frames=3600)
            scanned_faces = sorted(sim.state_aggregator.scanned_faces)
            total_stk = sim.state_aggregator.total_scanned_stickers
            scanned_kociemba = sim.state_aggregator.get_kociemba_string()
            print(
                f"[TEST 7b] Autonomous Robot Vision Scan Finished in {scan_frames} frames: "
                f"Faces={scanned_faces}, DirectStickers={total_stk}/54"
            )
            print(f"          Ground Truth: {gt_scrambled}")
            print(f"          Camera Scan:  {scanned_kociemba}")
            assert total_stk == 54 and len(scanned_faces) == 6, (
                f"Expected 54/54 directly scanned stickers across 6 faces, got {total_stk}/54 ({scanned_faces})"
            )
            assert sim.state_aggregator.is_complete(), "Scanned 54-sticker state failed Kociemba/count validation!"
            assert scanned_kociemba == gt_scrambled, (
                f"Camera-scanned Kociemba string did not match physical cube!\n"
                f"  GT:      {gt_scrambled}\n"
                f"  Scanned: {scanned_kociemba}"
            )

            # 7c: Compute Kociemba solution from camera scan & physically solve with the robot!
            vision_solution = sim.solve_from_vision_scan()
            assert vision_solution is not None and len(vision_solution.strip()) > 0, (
                f"Kociemba failed to produce a solution from {scanned_kociemba}"
            )
            num_sol_moves = len(vision_solution.split())
            print(f"[TEST 7c] Kociemba Solution ({num_sol_moves} moves): '{vision_solution}' — Robot executing physically...")

            solve_frames = _step_until_manipulator_idle(sim, sim_app, max_frames=num_sol_moves * 1500 + 800)
            for _ in range(30):
                sim.step_control()
                sim_app.update()

            final_facelets = sim.rubiks_cube.get_facelet_string()
            print(f"[TEST 7c] Physical Robot Solve Finished in {solve_frames} frames!")
            print(f"          Final Cube State: {final_facelets}")
            assert final_facelets == SOLVED_KOCIEMBA_STRING, (
                f"Cube NOT solved after physical robot execution!\n"
                f"  Expected: {SOLVED_KOCIEMBA_STRING}\n"
                f"  Actual:   {final_facelets}\n"
                f"  Executed Physical Moves: {sim.rubiks_cube.move_history}"
            )
            assert sim.rubiks_cube.is_solved(), "sim.rubiks_cube.is_solved() returned False!"

            print("\n" + "=" * 76)
            print("[PASS] ALL 100% PURE-PHYSICS PERCEPTION, MANIPULATION & SOLVER TESTS PASSED!")
            print("=" * 76)
            return 0

        if replay_dir:
            info = sim.replay_controller.load(
                replay_dir,
                replay_mode=replay_mode,
                sync_cube_tabletop=sync_cube_tabletop,
                switch_viewport_to_realsense=True,
            )
            print("=" * 72)
            print(f"[Replay] Loaded {info['session_id']} ({info['replay_mode']}) | {info['duration_s']:.2f}s | {info['num_frames']} frames")
            print("=" * 72)
            # Warm up RTX sensor & PhysX for 5 frames so first captured POV frame is crisp
            for _ in range(5):
                sim.step_control()
                sim_app.update()
            if headless_replay:
                while sim.replay_controller.active:
                    sim.step_control()
                    sim_app.update()
                    sim.post_render_step()
                from hebi_isaac.session_recorder import render_transition_video
                metrics = sim.replay_controller._last_metrics
                if transition_style != "showcase" or not show_hud:
                    render_transition_video(
                        sim.replay_controller.session_dir,
                        style=transition_style,
                        show_hud=show_hud,
                    )
                print(f"[Replay] Complete! Metrics: {metrics}", flush=True)
                return 0

        # Interactive GUI Loop
        print("\n" + "=" * 72)
        print("HEBI A-2085-05G Pure-Physics Rubik's Solver is running!")
        print(" - Use the 'HEBI A-2085-05G Rubik's Solver & Sim-to-Real' panel on the right.")
        print(" - Click 'Scramble (8 Moves)' -> 'Scan & Robot Solve (Full Auto)' to watch")
        print("   100% pure-physics 54-sticker scanning and robotic solving!")
        print("=" * 72)
        frame_count = 0
        while sim_app.is_running():
            sim.step_control()
            sim_app.update()
            sim.post_render_step()
            frame_count += 1
            if max_frames > 0 and frame_count >= max_frames:
                print(f"[OK] Interactive GUI smoke test completed ({frame_count} frames rendered).")
                break
    except Exception:
        import traceback

        print("\n[FAIL] Simulation or headless verification raised an exception:", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        exit_code = 1
    finally:
        try:
            if "sim" in locals() and sim.hardware_bridge.is_connected:
                sim.hardware_bridge.disconnect()
            if "sim" in locals() and hasattr(sim.realsense_camera, "stop"):
                sim.realsense_camera.stop()
            if "sim" in locals():
                sim.shutdown_remote()
        except Exception:
            pass
        if exit_code != 0:
            os._exit(exit_code)
        sim_app.close()
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="HEBI A-2085-05G Pure-Physics Rubik's Solver (Isaac Sim 6.2)")
    parser.add_argument("--headless-test", action="store_true", help="Run 100%% pure-physics headless verification suite")
    parser.add_argument("--scan-only", action="store_true", help="Scan Ethernet network for physical HEBI actuators and exit")
    parser.add_argument("--real-robot", action="store_true", help="Connect to physical HEBI A-2085-05G arm in SIM_TO_REAL mode")
    parser.add_argument("--real-camera", action="store_true", help="Use physical USB3 Intel RealSense D435 camera (`pyrealsense2`)")
    parser.add_argument("--calibrate-camera", action="store_true", help="Calibrate physical RealSense extrinsics from tabletop ArUco marker")
    parser.add_argument("--aruco-id", type=int, default=0, help="ArUco marker ID (DICT_4X4_50) for --calibrate-camera")
    parser.add_argument("--save-calibration", action="store_true", help="Write calibrated RealSense extrinsics directly to config/solver_sim2real.yaml")
    parser.add_argument("--remote-host", type=str, default=None, help="Connect to Ubuntu robot_agent.py at this IP/hostname (e.g. 192.168.50.127)")
    parser.add_argument("--remote-port", type=int, default=8765, help="WebSocket port for Ubuntu robot_agent.py (default: 8765)")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for automated GUI smoke testing")
    parser.add_argument("--hide-gizmo", action="store_true", help="Hide 3D target gizmo meshes from viewport")
    parser.add_argument("--replay", type=str, default=None, help="Reconstruct a saved recording folder in Isaac Sim")
    parser.add_argument("--replay-mode", type=str, default="measured", choices=["measured", "command"], help="Replay measured joints (POV sync) or commanded joints (physics eval)")
    parser.add_argument("--headless-replay", action="store_true", help="Run recording reconstruction headlessly, export sim POV frames, metrics, and transition video")
    parser.add_argument("--transition-style", type=str, default="showcase", choices=["showcase", "wipe", "diagonal", "split", "crossfade"], help="Seamless transition video style")
    parser.add_argument("--no-hud", action="store_true", help="Export clean transition video without telemetry HUD sidebar")
    parser.add_argument("--sync-cube", action="store_true", help="Sync resting tabletop cube pose during open-gripper measured replay")
    args = parser.parse_args()

    if args.scan_only:
        return run_network_scan_only(remote_host=args.remote_host, remote_port=args.remote_port)
    if args.calibrate_camera:
        return run_camera_calibration_only(
            aruco_id=args.aruco_id,
            remote_host=args.remote_host,
            remote_port=args.remote_port,
            save_to_yaml=args.save_calibration,
        )
    return run_simulation(
        headless_test=args.headless_test,
        max_frames=args.max_frames,
        hide_gizmo=args.hide_gizmo,
        real_robot=args.real_robot,
        real_camera=args.real_camera,
        remote_host=args.remote_host,
        remote_port=args.remote_port,
        replay_dir=args.replay,
        replay_mode=args.replay_mode,
        headless_replay=args.headless_replay,
        transition_style=args.transition_style,
        show_hud=not args.no_hud,
        sync_cube_tabletop=args.sync_cube,
    )


if __name__ == "__main__":
    raise SystemExit(main())
