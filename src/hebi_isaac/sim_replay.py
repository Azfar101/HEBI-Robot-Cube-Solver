"""
Isaac Sim Recording Reconstructor & Sim-to-Real Performance Evaluator (`src/hebi_isaac/sim_replay.py`).

Loads a saved real-world (or mock) recording bundle from `recordings/<session_id>/`,
reconfigures Isaac Sim's `StationaryRealSenseCamera` to match the recorded camera
intrinsics & calibrated extrinsics, initializes the 27-body `RubiksCube` to the exact
scanned 54-sticker state & 6D tabletop pose, replays the trajectory in PhysX, renders
synchronized Isaac Sim POV frames (`sim_frames/sim_XXXXXX.jpg`), evaluates Sim-vs-Real
tracking & manipulation metrics, and exports the seamless transition video.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .rubiks_cube import SOLVED_KOCIEMBA_STRING
from .session_recorder import (
    DEFAULT_RECORDINGS_DIR,
    export_telemetry_report_png,
    load_recording,
    render_transition_video,
)


def invert_wca_move(token: str) -> str:
    t = token.strip().upper()
    if not t:
        return ""
    if t.endswith("2"):
        return t
    if t.endswith("'"):
        return t[:-1]
    return t + "'"


def invert_wca_sequence(moves_str: str) -> List[str]:
    tokens = [t.strip().upper() for t in str(moves_str).split() if t.strip()]
    return [invert_wca_move(t) for t in reversed(tokens)]


class IsaacSimReplayController:
    """Drives `HebiIsaacSimulation` from a saved recording and renders RealSense POV frames."""

    def __init__(self, sim):
        self.sim = sim
        self.active: bool = False
        self.paused: bool = False
        self.finished: bool = False

        self.session_dir: Optional[Path] = None
        self.session_id: str = ""
        self.replay_mode: str = "measured"  # "measured" (POV sync) | "command" (physics eval)
        self.sync_cube_tabletop: bool = False

        self.metadata: Dict[str, Any] = {}
        self.telem: Dict[str, np.ndarray] = {}
        self.frames_index: List[Dict[str, Any]] = []
        self.sim_frames_dir: Optional[Path] = None

        self.t_play: float = 0.0
        self.duration_s: float = 0.0
        self._frame_ptr: int = 0
        self._comparison_rows: List[List[float]] = []
        self._last_metrics: Dict[str, Any] = {}
        self.status_text: str = "Replay: Idle"

    def load(
        self,
        session_dir: Path | str,
        replay_mode: str = "measured",
        sync_cube_tabletop: bool = False,
        switch_viewport_to_realsense: bool = True,
    ) -> Dict[str, Any]:
        rec = load_recording(Path(session_dir))
        self.session_dir = rec["session_dir"]
        self.metadata = rec["metadata"]
        self.telem = rec["telemetry"]
        self.frames_index = rec["frames_index"]
        self.session_id = str(self.metadata.get("session_id") or self.session_dir.name)

        if not self.telem or "t_s" not in self.telem or len(self.telem["t_s"]) < 2:
            raise RuntimeError(f"Recording {self.session_id} has insufficient telemetry samples.")

        self.replay_mode = "command" if str(replay_mode).lower().startswith("cmd") or str(replay_mode).lower() == "command" else "measured"
        self.sync_cube_tabletop = bool(sync_cube_tabletop)
        self.t_play = 0.0
        self.duration_s = float(self.telem["t_s"][-1])
        self._frame_ptr = 0
        self._comparison_rows = []
        self._last_metrics = {}
        self.finished = False
        self.paused = False

        # 1. Cancel any active autonomous manipulation in Isaac Sim
        if self.sim.rubiks_manipulator is not None:
            self.sim.rubiks_manipulator.cancel_all()

        # 2. Match RealSense camera extrinsics & intrinsics to the physical recording
        ext = self.metadata.get("camera_extrinsics_T_world_cam")
        K_mat = self.metadata.get("camera_intrinsics_K")
        if self.sim.realsense_camera is not None and hasattr(self.sim.realsense_camera, "set_camera_calibration"):
            self.sim.realsense_camera.set_camera_calibration(
                extrinsics_T_world_cam=np.asarray(ext, dtype=np.float64) if ext is not None else None,
                intrinsics_K=np.asarray(K_mat, dtype=np.float64) if K_mat is not None else None,
            )
            if switch_viewport_to_realsense and not self.sim.headless:
                self.sim.set_viewport_camera(self.sim.realsense_camera.CAMERA_PRIM_PATH)

        # 3. Hide IK Target gizmo during replay so it doesn't clutter the RealSense POV
        if not self.sim.headless:
            self.sim.set_target_gizmo_visibility(False)

        # 4. Reconstruct initial Rubik's Cube 54-sticker state & 6D tabletop pose
        self._reconstruct_initial_cube_state()

        # 5. Snap robot to initial t=0 pose cleanly
        q0 = self.telem["q_cmd"][0] if self.replay_mode == "command" else self.telem["q_meas"][0]
        g0 = float(self.telem["gripper_cmd_rad"][0])
        self.sim.commanded_arm_joints = np.asarray(q0, dtype=np.float64).copy()
        self.sim.commanded_arm_vels = np.zeros(5, dtype=np.float64)
        self.sim.gripper_open_rad = g0
        full_q0 = self.sim._build_full_dof_vector(self.sim.commanded_arm_joints, g0)
        try:
            self.sim.articulation.set_dof_positions([full_q0])
            self.sim.articulation.set_dof_position_targets([full_q0])
        except Exception:
            pass

        # 6. Prepare sim_frames/ output directory
        self.sim_frames_dir = self.session_dir / "sim_frames"
        self.sim_frames_dir.mkdir(parents=True, exist_ok=True)
        for old_f in self.sim_frames_dir.glob("sim_*.jpg"):
            try:
                old_f.unlink()
            except Exception:
                pass

        self.active = True
        self.status_text = f"Replaying {self.session_id} ({self.replay_mode}) | 0.0 / {self.duration_s:.1f}s"
        return {
            "session_id": self.session_id,
            "duration_s": self.duration_s,
            "num_samples": int(len(self.telem["t_s"])),
            "num_frames": len(self.frames_index),
            "replay_mode": self.replay_mode,
        }

    def _reconstruct_initial_cube_state(self) -> None:
        if self.sim.rubiks_cube is None:
            return
        cube = self.sim.rubiks_cube
        cube.reset_solved()

        init_k = self.metadata.get("initial_kociemba") or self.metadata.get("scanned_kociemba")
        if isinstance(init_k, str) and len(init_k) == 54 and init_k != SOLVED_KOCIEMBA_STRING:
            try:
                import kociemba

                sol = kociemba.solve(init_k)
                if sol:
                    inv = invert_wca_sequence(sol)
                    cube.apply_scramble(inv, record_history=False)
            except Exception as exc:
                print(f"[Replay] Warning: could not reconstruct initial_kociemba ({exc}); using solved cube.", flush=True)

        init_pose = self.metadata.get("initial_cube_pose")
        pos = None
        quat_wxyz = None
        if isinstance(init_pose, dict) and init_pose.get("pos") and init_pose.get("quat_wxyz"):
            pos = np.asarray(init_pose["pos"], dtype=np.float64)
            quat_wxyz = np.asarray(init_pose["quat_wxyz"], dtype=np.float64)
        else:
            confs = self.telem.get("cube_confidence")
            cpos = self.telem.get("cube_pos")
            cquat = self.telem.get("cube_quat_wxyz")
            if confs is not None and cpos is not None and cquat is not None:
                valid_idxs = np.where((confs >= 0.85) & np.all(np.isfinite(cpos), axis=1) & np.all(np.isfinite(cquat), axis=1))[0]
                if len(valid_idxs) > 0:
                    idx0 = int(valid_idxs[0])
                    pos = cpos[idx0].copy()
                    quat_wxyz = cquat[idx0].copy()

        if pos is not None and quat_wxyz is not None and np.all(np.isfinite(pos)) and np.all(np.isfinite(quat_wxyz)):
            # Clamp Z cleanly to at least half cube size so cube rests on tabletop
            pos[2] = max(float(pos[2]), 0.0285)
            cube.reset_pose(target_pos=pos, target_quat_wxyz=quat_wxyz)
        else:
            cube.reset_pose()

    def _interp_telemetry(self, t_s: float) -> Tuple[np.ndarray, np.ndarray, float, Optional[np.ndarray], Optional[np.ndarray], float]:
        t_arr = self.telem["t_s"]
        t_c = float(np.clip(t_s, float(t_arr[0]), float(t_arr[-1])))
        q_meas = np.array([np.interp(t_c, t_arr, self.telem["q_meas"][:, j]) for j in range(5)], dtype=np.float64)
        q_cmd = np.array([np.interp(t_c, t_arr, self.telem["q_cmd"][:, j]) for j in range(5)], dtype=np.float64)
        g_cmd = float(np.interp(t_c, t_arr, self.telem["gripper_cmd_rad"]))

        idx = int(np.searchsorted(t_arr, t_c))
        idx = min(max(idx, 0), len(t_arr) - 1)
        c_pos = self.telem["cube_pos"][idx] if "cube_pos" in self.telem else None
        c_quat = self.telem["cube_quat_wxyz"][idx] if "cube_quat_wxyz" in self.telem else None
        c_conf = float(self.telem["cube_confidence"][idx]) if "cube_confidence" in self.telem else 0.0
        return q_meas, q_cmd, g_cmd, c_pos, c_quat, c_conf

    def step_pre_physics(self, dt_s: float) -> bool:
        """
        Update Isaac Sim joint & gripper targets from recorded telemetry for the next physics step.
        Returns True while replay is active and advancing.
        """
        if not self.active or self.paused or self.finished:
            return False

        q_meas, q_cmd, g_cmd, c_pos, c_quat, c_conf = self._interp_telemetry(self.t_play)
        q_target = q_cmd if self.replay_mode == "command" else q_meas

        self.sim.commanded_arm_joints = q_target.copy()
        self.sim.commanded_arm_vels = np.zeros(5, dtype=np.float64)
        self.sim.gripper_open_rad = g_cmd

        if (
            self.sync_cube_tabletop
            and self.replay_mode == "measured"
            and self.sim.rubiks_cube is not None
            and g_cmd < 0.25
            and c_conf >= 0.90
            and c_pos is not None
            and c_quat is not None
            and np.all(np.isfinite(c_pos))
            and np.all(np.isfinite(c_quat))
        ):
            pos_sync = np.asarray(c_pos, dtype=np.float64).copy()
            pos_sync[2] = max(float(pos_sync[2]), 0.0285)
            self.sim.rubiks_cube.reset_pose(target_pos=pos_sync, target_quat_wxyz=c_quat)

        return True

    def step_post_render(self, dt_s: float) -> bool:
        """
        Evaluate Sim vs. Real tracking error, capture synchronized `sim_frames/sim_XXXXXX.jpg`
        at recorded camera frame timestamps, and finalize metrics & video at end of recording.
        """
        if not self.active or self.paused or self.finished:
            return False

        q_meas, q_cmd, g_cmd, real_cpos, _, c_conf = self._interp_telemetry(self.t_play)
        sim_q = self.sim.measured_arm_joints.copy()
        sim_tcp, _, _ = self.sim.kinematics.forward_kinematics(sim_q)
        real_tcp, _, _ = self.sim.kinematics.forward_kinematics(q_meas)
        sim_cpos = (
            self.sim.rubiks_cube.get_cube_center_world()
            if self.sim.rubiks_cube is not None
            else np.full(3, float("nan"), dtype=np.float64)
        )

        j_err_deg = np.degrees(np.abs(sim_q - q_meas))
        tcp_err_mm = float(np.linalg.norm(sim_tcp - real_tcp) * 1000.0)
        cube_err_mm = (
            float(np.linalg.norm(sim_cpos - real_cpos) * 1000.0)
            if (real_cpos is not None and c_conf >= 0.85 and np.all(np.isfinite(real_cpos)))
            else float("nan")
        )
        self._comparison_rows.append(
            [self.t_play]
            + sim_q.tolist()
            + q_meas.tolist()
            + j_err_deg.tolist()
            + sim_tcp.tolist()
            + real_tcp.tolist()
            + [tcp_err_mm, cube_err_mm]
        )

        # Capture Isaac Sim RTX RealSense POV frame matching any crossed recorded frame timestamp
        while self._frame_ptr < len(self.frames_index) and self.t_play >= float(self.frames_index[self._frame_ptr]["t_s"]) - 1e-4:
            entry = self.frames_index[self._frame_ptr]
            fidx = int(entry["frame_idx"])
            self._capture_sim_pov_frame(fidx)
            self._frame_ptr += 1

        self.status_text = (
            f"Replaying {self.session_id} ({self.replay_mode}) | {self.t_play:.1f}/{self.duration_s:.1f}s | "
            f"Frame {self._frame_ptr}/{len(self.frames_index)} | TCP Err={tcp_err_mm:.1f} mm"
        )

        self.t_play += dt_s
        if self.t_play > self.duration_s + 0.05:
            # Flush any trailing frame index
            while self._frame_ptr < len(self.frames_index):
                entry = self.frames_index[self._frame_ptr]
                self._capture_sim_pov_frame(int(entry["frame_idx"]))
                self._frame_ptr += 1
            self.finalize()
            return False
        return True

    def _capture_sim_pov_frame(self, fidx: int) -> None:
        if self.sim.realsense_camera is None or self.sim_frames_dir is None:
            return
        rgb, _ = self.sim.realsense_camera.capture_rgbd()
        if rgb is None:
            return
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out_p = self.sim_frames_dir / f"sim_{fidx:06d}.jpg"
        cv2.imwrite(str(out_p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    def finalize(self, render_video: bool = True, video_style: str = "showcase", show_hud: bool = True) -> Dict[str, Any]:
        self.finished = True
        self.active = False
        if self.session_dir is None:
            return {}

        # Write replay_comparison.csv
        comp_csv = self.session_dir / "replay_comparison.csv"
        hdr = (
            ["t_s"]
            + [f"sim_q_{i}" for i in range(5)]
            + [f"real_q_{i}" for i in range(5)]
            + [f"err_deg_{i}" for i in range(5)]
            + ["sim_tcp_x", "sim_tcp_y", "sim_tcp_z", "real_tcp_x", "real_tcp_y", "real_tcp_z", "tcp_err_mm", "cube_err_mm"]
        )
        with comp_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            for row in self._comparison_rows:
                w.writerow([f"{v:.6f}" if math.isfinite(v) else "" for v in row])

        # Compute summary metrics
        arr = np.asarray(self._comparison_rows, dtype=np.float64) if self._comparison_rows else np.zeros((0, len(hdr)))
        j_rmse = float(np.sqrt(np.mean(arr[:, 11:16] ** 2))) if len(arr) > 0 else None
        j_max = float(np.max(arr[:, 11:16])) if len(arr) > 0 else None
        tcp_rmse = float(np.sqrt(np.mean(arr[:, 22] ** 2))) if len(arr) > 0 else None
        cube_errs = arr[:, 23] if len(arr) > 0 else np.array([])
        fin_cube = cube_errs[np.isfinite(cube_errs)]
        cube_rmse = float(np.sqrt(np.mean(fin_cube ** 2))) if fin_cube.size > 0 else None

        sim_solved = bool(self.sim.rubiks_cube.is_solved()) if self.sim.rubiks_cube is not None else False
        sim_facelets = self.sim.rubiks_cube.get_facelet_string() if self.sim.rubiks_cube is not None else ""

        metrics = {
            "session_id": self.session_id,
            "replay_mode": self.replay_mode,
            "duration_s": round(self.duration_s, 3),
            "frames_rendered": self._frame_ptr,
            "sim_vs_real_joint_rmse_deg": round(j_rmse, 3) if j_rmse is not None else None,
            "sim_vs_real_joint_max_deg": round(j_max, 3) if j_max is not None else None,
            "sim_vs_real_tcp_rmse_mm": round(tcp_rmse, 2) if tcp_rmse is not None else None,
            "sim_vs_real_cube_rmse_mm": round(cube_rmse, 2) if cube_rmse is not None else None,
            "sim_final_cube_solved": sim_solved,
            "sim_final_facelets": sim_facelets,
        }
        (self.session_dir / "replay_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        self._last_metrics = metrics

        video_path = None
        if render_video and self._frame_ptr > 0:
            try:
                video_path = render_transition_video(
                    self.session_dir,
                    style=video_style,
                    show_hud=show_hud,
                )
            except Exception as exc:
                print(f"[Replay] Video render warning: {exc}", flush=True)
        export_telemetry_report_png(self.session_dir)

        self.status_text = (
            f"Done ({self.replay_mode}): Joint RMSE={metrics['sim_vs_real_joint_rmse_deg']} deg | "
            f"TCP RMSE={metrics['sim_vs_real_tcp_rmse_mm']} mm | "
            + (f"Video={video_path.name}" if video_path else "No video")
        )
        return metrics

    def stop(self) -> None:
        self.active = False
        self.paused = False
        self.status_text = "Replay: Stopped"
