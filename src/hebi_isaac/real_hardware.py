"""
Production Sim-to-Real & Digital Twin Hardware Bridge for the HEBI A-2085-05G Arm
(5-DoF X-Series Arm with X5Parallel Gripper, J5 omitted) using `hebi-py`.

Sim-to-Real Safety Architecture:
1. Corrected X5Parallel Gripper Effort Polarity:
   - Simulation `0.00..0.25 rad` (Open jaws)  -> Physical `+1.0 Nm` (`gripper_open_effort`).
   - Simulation `0.48..1.05 rad` (Clamp cube) -> Physical `-5.0 Nm` (`gripper_close_effort`).
2. Full Position + Velocity + Live-Feedback Gravity Compensation (`hebi-py` 100 Hz command loop
   with 250 ms hardware `command_lifetime` watchdog).
3. Hardware Slew-Rate Limiter: prevents sudden slider or IK gizmo jumps from jerking real actuators.
4. Pre-Send Tabletop & Elbow-Up Collision Guard (`kinematics.check_configuration_safety`).
5. Following-Error Soft E-Stop: trips into compliant gravity-compensated hold if the arm encounters
   an unexpected physical obstruction (`|q_cmd - q_real| > 0.38 rad` for `> 0.35 s`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kinematics import (
    ARM_JOINT_NAMES,
    JOINT_MAX,
    JOINT_MIN,
    SAFE_VEL_LIMITS,
    HebiKinematics,
    load_sim2real_config,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ARM_GAINS_XML = WORKSPACE_ROOT / "config" / "gains" / "A-2085-05.xml"
DEFAULT_GRIPPER_GAINS_XML = WORKSPACE_ROOT / "config" / "gains" / "A-2080-01.xml"


class ControlBridgeMode(str, Enum):
    SIM_ONLY = "SIM_ONLY"
    SIM_TO_REAL = "SIM_TO_REAL"
    REAL_TO_SIM = "REAL_TO_SIM"


@dataclass
class DiscoveredModule:
    family: str
    name: str
    mac_address: str
    ip_address: str
    serial_number: str = ""


class HebiRealRobotBridge:
    """
    Hardware-safe Sim-to-Real & Digital Twin interface for HEBI A-2085-05G + X5Parallel Gripper.
    """

    def __init__(
        self,
        family: Optional[str] = None,
        joint_names: Optional[Sequence[str]] = None,
        gripper_name: Optional[str] = None,
        arm_gains_xml: Optional[Path] = None,
        gripper_gains_xml: Optional[Path] = None,
        feedback_frequency_hz: Optional[float] = None,
        command_lifetime_ms: Optional[int] = None,
        config: Optional[Dict] = None,
    ):
        cfg = config if config is not None else load_sim2real_config()
        rcfg = cfg.get("robot", {})
        scfg = cfg.get("safety", {})
        gcfg = cfg.get("gripper", {})
        wcfg = cfg.get("workspace", {})

        self.family: str = family or str(rcfg.get("family", "Arm"))
        self.joint_names: List[str] = list(joint_names or rcfg.get("joint_names", ARM_JOINT_NAMES))
        self.gripper_name: str = gripper_name or str(rcfg.get("gripper_name", "gripperSpool"))
        def _resolve_cfg_path(val: Optional[object], default_path: Path) -> Path:
            if val is None:
                return default_path
            p = Path(str(val))
            return p if p.is_absolute() else (WORKSPACE_ROOT / p)

        self.arm_gains_xml: Path = _resolve_cfg_path(arm_gains_xml or rcfg.get("arm_gains_xml"), DEFAULT_ARM_GAINS_XML)
        self.gripper_gains_xml: Path = _resolve_cfg_path(
            gripper_gains_xml or rcfg.get("gripper_gains_xml"), DEFAULT_GRIPPER_GAINS_XML
        )
        self.feedback_frequency_hz: float = float(feedback_frequency_hz or rcfg.get("feedback_frequency_hz", 100.0))
        self.command_lifetime_ms: int = int(command_lifetime_ms or rcfg.get("command_lifetime_ms", 250))

        self.real_open_effort_nm: float = float(gcfg.get("real_open_effort_nm", 1.0))
        self.real_close_effort_nm: float = float(gcfg.get("real_close_effort_nm", -5.0))
        self.grip_force_n: float = float(gcfg.get("grip_force_n", 32.5))
        self.real_open_pos_rad: Optional[float] = (
            float(gcfg["real_open_pos_rad"]) if gcfg.get("real_open_pos_rad") is not None else None
        )
        self.real_closed_pos_rad: Optional[float] = (
            float(gcfg["real_closed_pos_rad"]) if gcfg.get("real_closed_pos_rad") is not None else None
        )
        self.table_z_m: float = float(wcfg.get("table_surface_z_m", 0.0))
        self.min_clearance_m: float = float(scfg.get("min_link_table_clearance_m", 0.006))

        self.max_joint_vel = np.asarray(
            scfg.get("max_joint_vel_rad_s", SAFE_VEL_LIMITS.tolist()),
            dtype=np.float64,
        )
        self.max_joint_acc = np.asarray(
            scfg.get("max_joint_acc_rad_s2", [1.0, 0.8, 1.0, 1.8, 2.2]),
            dtype=np.float64,
        )
        self.max_following_error_rad: float = float(scfg.get("max_following_error_rad", 0.38))
        self.following_error_trip_s: float = float(scfg.get("following_error_trip_time_s", 0.35))

        self.mode: ControlBridgeMode = ControlBridgeMode.SIM_ONLY
        self._lookup = None
        self.arm_group = None
        self.arm_command = None
        self.arm_feedback = None
        self.gripper_group = None
        self.gripper_command = None
        self.gripper_feedback = None
        self._last_real_gripper_pos: Optional[float] = None
        self._last_real_gripper_effort: Optional[float] = None

        self.estop_tripped: bool = False
        self.hold_gripper_in_teach: bool = False
        self._high_error_accum_s: float = 0.0
        self._last_sent_q: Optional[np.ndarray] = None
        self._last_sent_qd: Optional[np.ndarray] = None
        self._last_real_q: Optional[np.ndarray] = None
        self._last_real_qd: Optional[np.ndarray] = None
        self._last_real_effort: Optional[np.ndarray] = None
        self._last_joint_voltages: Optional[np.ndarray] = None
        self._last_joint_temps: Optional[np.ndarray] = None
        self._last_step_wall_t: Optional[float] = None
        self.last_status_message: str = "Disconnected (SIM_ONLY)"

    @property
    def is_connected(self) -> bool:
        return self.arm_group is not None

    @property
    def estop_active(self) -> bool:
        return self.estop_tripped

    def sim_gripper_rad_to_real_effort(self, sim_gripper_rad: float) -> float:
        """
        Convert simulation jaw driver angle `[0.0 rad = open .. 1.05 rad = closed]` into
        calibrated physical HEBI `gripperSpool` effort `[+1.0 Nm = open .. -5.0 Nm = close]`.
        """
        g = float(np.clip(sim_gripper_rad, 0.0, 1.15))
        if g <= 0.22:
            return self.real_open_effort_nm
        if g >= 0.48:
            return self.real_close_effort_nm
        alpha = (g - 0.22) / (0.48 - 0.22)
        return (1.0 - alpha) * self.real_open_effort_nm + alpha * self.real_close_effort_nm

    def sim_gripper_rad_to_real_position(self, sim_gripper_rad: float) -> Optional[float]:
        """
        Convert simulation jaw driver angle `[0.02 = open .. 0.53 = grasp]` into calibrated
        physical `gripperSpool` encoder position `[real_open_pos_rad .. real_closed_pos_rad]`.
        Adds a small `-0.03 rad` preload when clamping so the 57 mm cube gets full `-6.5 Nm` grip
        while still stopping gently on empty air.
        """
        if self.real_open_pos_rad is None or self.real_closed_pos_rad is None:
            return None
        g = float(np.clip(sim_gripper_rad, 0.02, 0.53))
        alpha = (g - 0.02) / (0.53 - 0.02)
        closed_target = self.real_closed_pos_rad - (0.03 if g >= 0.45 else 0.0)
        return (1.0 - alpha) * self.real_open_pos_rad + alpha * closed_target

    def _send_gripper_target(self, sim_gripper_open_rad: float) -> None:
        if self.gripper_group is None or self.gripper_command is None:
            return
        self.gripper_command.clear()
        pos_target = self.sim_gripper_rad_to_real_position(sim_gripper_open_rad)
        if pos_target is not None:
            self.gripper_command.position = [pos_target]
        else:
            g_effort = self.sim_gripper_rad_to_real_effort(sim_gripper_open_rad)
            self.gripper_command.effort = [g_effort]
        self.gripper_group.send_command(self.gripper_command)

    def clear_estop(self) -> None:
        """Clear a soft E-Stop latch and re-seed slew-rate tracking from live joint feedback."""
        self.estop_tripped = False
        self._high_error_accum_s = 0.0
        real_q = self.get_real_joint_positions()
        if real_q is not None:
            self._last_sent_q = real_q.copy()
            self._last_sent_qd = np.zeros_like(real_q)
        self.last_status_message = f"E-Stop cleared ({self.mode.value})"

    def trigger_estop(self, reason: str = "Manual E-Stop") -> None:
        """Latch soft E-Stop (holds compliant gravity compensation so arm never drops)."""
        self.estop_tripped = True
        self.last_status_message = f"SOFT E-STOP: {reason}"

    def scan_network(self, wait_time_s: float = 2.0) -> List[DiscoveredModule]:
        import hebi

        if self._lookup is None:
            self._lookup = hebi.Lookup()
        time.sleep(wait_time_s)

        modules: List[DiscoveredModule] = []
        for entry in self._lookup.entrylist:
            serial_str = ""
            try:
                single_grp = self._lookup.get_group_from_names([entry.family], [entry.name], timeout_ms=500)
                if single_grp is not None:
                    info = single_grp.request_info(timeout_ms=500)
                    if info is not None and len(info.serial) > 0:
                        serial_str = str(info.serial[0])
            except Exception:
                pass

            modules.append(
                DiscoveredModule(
                    family=entry.family,
                    name=entry.name,
                    mac_address=str(entry.mac_address),
                    ip_address=str(getattr(entry, "ip_address", "")),
                    serial_number=serial_str,
                )
            )

        if modules:
            summary = ", ".join(
                f"{m.family}/{m.name}" + (f" [{m.serial_number}]" if m.serial_number else "")
                for m in modules
            )
            self.last_status_message = f"Found {len(modules)} module(s): {summary}"
        else:
            self.last_status_message = "No HEBI modules found on network (check Ethernet & 24-48V power)"
        return modules

    def connect(
        self,
        kinematics: Optional[HebiKinematics] = None,
        align_to_pose: Optional[np.ndarray] = None,
    ) -> bool:
        import hebi

        if self._lookup is None:
            self._lookup = hebi.Lookup()
            time.sleep(1.5)

        self.arm_group = self._lookup.get_group_from_names([self.family], self.joint_names, timeout_ms=1500)
        if self.arm_group is None:
            alt_names = list(self.joint_names)
            if "J6_wrist3" in alt_names:
                alt_names[alt_names.index("J6_wrist3")] = "J5_wrist2"
            elif "J5_wrist2" in alt_names:
                alt_names[alt_names.index("J5_wrist2")] = "J6_wrist3"
            self.arm_group = self._lookup.get_group_from_names([self.family], alt_names, timeout_ms=1500)
            if self.arm_group is not None:
                self.joint_names = alt_names

        if self.arm_group is None:
            self.last_status_message = (
                f"Could not find family='{self.family}' with names={self.joint_names}. "
                "Use 'Scan Network' to inspect connected modules."
            )
            return False

        self.arm_group.feedback_frequency = self.feedback_frequency_hz
        self.arm_group.command_lifetime = self.command_lifetime_ms
        self.arm_command = hebi.GroupCommand(self.arm_group.size)
        self.arm_feedback = hebi.GroupFeedback(self.arm_group.size)

        if self.arm_gains_xml.exists():
            gains_cmd = hebi.GroupCommand(self.arm_group.size)
            gains_cmd.read_gains(str(self.arm_gains_xml))
            self.arm_group.send_command_with_acknowledgement(gains_cmd, timeout_ms=1000)

        self.gripper_group = self._lookup.get_group_from_names([self.family], [self.gripper_name], timeout_ms=500)
        if self.gripper_group is not None:
            self.gripper_group.feedback_frequency = self.feedback_frequency_hz
            self.gripper_group.command_lifetime = self.command_lifetime_ms
            self.gripper_command = hebi.GroupCommand(1)
            self.gripper_feedback = hebi.GroupFeedback(1)
            if self.gripper_gains_xml.exists():
                g_gains = hebi.GroupCommand(1)
                g_gains.read_gains(str(self.gripper_gains_xml))
                self.gripper_group.send_command_with_acknowledgement(g_gains, timeout_ms=1000)
            self.set_grip_force_n(self.grip_force_n)

        self.estop_tripped = False
        self._high_error_accum_s = 0.0
        real_q = self.get_real_joint_positions()
        if real_q is not None:
            self._last_sent_q = real_q.copy()
            self._last_sent_qd = np.zeros_like(real_q)

        if align_to_pose is not None:
            self.smooth_move_to(align_to_pose, duration_s=3.0, kinematics=kinematics)

        gripper_str = " + Gripper" if self.gripper_group is not None else " (no gripper module)"
        self.last_status_message = f"Connected to {self.family} (5-DoF{gripper_str})"
        return True

    def disconnect(self) -> None:
        if self.arm_group is not None:
            try:
                self.arm_command.clear()
                self.arm_group.send_command(self.arm_command)
            except Exception:
                pass
        if self.gripper_group is not None and self.gripper_command is not None:
            try:
                self.gripper_command.clear()
                self.gripper_group.send_command(self.gripper_command)
            except Exception:
                pass
        self.arm_group = None
        self.gripper_group = None
        self.estop_tripped = False
        self.hold_gripper_in_teach = False
        self._last_sent_q = None
        self._last_sent_qd = None
        self._last_real_q = None
        self._last_real_qd = None
        self._last_real_effort = None
        self._last_real_gripper_pos = None
        self._last_real_gripper_effort = None
        self._last_joint_voltages = None
        self._last_joint_temps = None
        self.mode = ControlBridgeMode.SIM_ONLY
        self.last_status_message = "Disconnected (SIM_ONLY)"

    def _cache_arm_feedback(self, fbk) -> np.ndarray:
        q = np.asarray(fbk.position, dtype=np.float64).copy()
        self._last_real_q = q
        try:
            self._last_real_qd = np.asarray(fbk.velocity, dtype=np.float64).copy()
        except Exception:
            pass
        try:
            self._last_real_effort = np.asarray(fbk.effort, dtype=np.float64).copy()
        except Exception:
            pass
        try:
            if hasattr(fbk, "voltage") and len(fbk.voltage) > 0:
                self._last_joint_voltages = np.asarray(fbk.voltage, dtype=np.float64).copy()
        except Exception:
            pass
        try:
            if hasattr(fbk, "motor_temperature") and len(fbk.motor_temperature) > 0:
                self._last_joint_temps = np.asarray(fbk.motor_temperature, dtype=np.float64).copy()
        except Exception:
            pass
        return q

    def get_real_joint_positions(self) -> Optional[np.ndarray]:
        if self.arm_group is None:
            return None
        fbk = self.arm_group.get_next_feedback(reuse_fbk=self.arm_feedback, timeout_ms=20)
        if fbk is None:
            return self._last_real_q.copy() if self._last_real_q is not None else None
        return self._cache_arm_feedback(fbk).copy()

    def get_cached_joint_positions(self) -> Optional[np.ndarray]:
        """Non-blocking readout of the latest feedback already received in `step_bridge`."""
        return self._last_real_q.copy() if self._last_real_q is not None else None

    def get_cached_joint_velocities(self) -> Optional[np.ndarray]:
        """Non-blocking readout of latest measured 5-DoF joint velocities [rad/s]."""
        return self._last_real_qd.copy() if self._last_real_qd is not None else None

    def get_cached_joint_efforts(self) -> Optional[np.ndarray]:
        """Non-blocking readout of latest measured 5-DoF joint torques [Nm]."""
        return self._last_real_effort.copy() if self._last_real_effort is not None else None

    def get_cached_gripper_effort(self) -> Optional[float]:
        """Non-blocking readout of latest measured `gripperSpool` torque [Nm]."""
        return self._last_real_gripper_effort

    def poll_real_joint_positions(self) -> Optional[np.ndarray]:
        """Non-blocking drain of queued arm feedback (keeps 100 Hz command loop immune to Wi-Fi stalls)."""
        if self.arm_group is None:
            return None
        for _ in range(8):
            fbk = self.arm_group.get_next_feedback(reuse_fbk=self.arm_feedback, timeout_ms=0)
            if fbk is None:
                break
            self._cache_arm_feedback(fbk)
        return self._last_real_q.copy() if self._last_real_q is not None else None

    def set_grip_force_n(self, force_n: float) -> Tuple[float, float]:
        """
        Live-adjust X5Parallel jaw clamping force [N] (`8..45 N`) by updating `gripperSpool`'s
        compliant torque cap (`~5.0 N per Nm`, safely bounded to `[1.6, 9.0] Nm` on X5-9).
        Returns `(clamped_force_n, torque_cap_nm)`.
        """
        f_n = float(np.clip(float(force_n), 8.0, 45.0))
        tau_cap = float(np.clip(f_n / 5.0, 1.6, 9.0))
        self.grip_force_n = f_n
        self.real_close_effort_nm = -tau_cap
        if self.gripper_group is not None:
            import hebi

            g_cmd = hebi.GroupCommand(1)
            g_cmd.position_kp = [42.0]
            g_cmd.position_min_output = [-tau_cap]
            g_cmd.position_max_output = [tau_cap]
            g_cmd.effort_min_target = [-tau_cap]
            g_cmd.effort_max_target = [tau_cap]
            self.gripper_group.send_command_with_acknowledgement(g_cmd, timeout_ms=800)
        return f_n, tau_cap

    def get_real_gripper_position(self, blocking: bool = False) -> Optional[float]:
        """Return latest physical `gripperSpool` encoder position [rad]."""
        if self.gripper_group is None:
            return None
        if blocking or self._last_real_gripper_pos is None:
            fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=40 if blocking else 5)
            if fbk is not None and len(fbk.position) > 0:
                self._last_real_gripper_pos = float(fbk.position[0])
                try:
                    if len(fbk.effort) > 0:
                        self._last_real_gripper_effort = float(fbk.effort[0])
                except Exception:
                    pass
        return self._last_real_gripper_pos

    def check_cube_grasped(self) -> Tuple[Optional[bool], str]:
        """
        Hardware closed-loop grasp detector using calibrated `gripperSpool` encoder limits.
        When clamping a 57 mm cube, the jaws stop well short of `real_closed_pos_rad` (empty jaws).
        Returns `(has_cube_or_None_if_uncalibrated, diagnostic_text)`.
        """
        if (
            self.gripper_group is None
            or self.real_open_pos_rad is None
            or self.real_closed_pos_rad is None
            or self._last_real_gripper_pos is None
        ):
            return None, "uncalibrated"
        travel = abs(self.real_open_pos_rad - self.real_closed_pos_rad)
        if travel < 0.10:
            return None, "tiny_travel"
        # Signed distance away from empty-closed stop toward open stop
        sign_open = 1.0 if self.real_open_pos_rad >= self.real_closed_pos_rad else -1.0
        margin = sign_open * (self._last_real_gripper_pos - self.real_closed_pos_rad)
        # Empty jaws settle near margin <= 0.015 rad; a 57 mm cube (including tightly squeezed 2-layer
        # twist grasps at 40 N where margin ~ +0.036 rad) stops jaws cleanly above 0.022 rad.
        min_cube_margin = max(0.020, 0.065 * travel)
        max_cube_margin = 0.92 * travel
        if margin < min_cube_margin:
            return False, f"EMPTY (margin={margin:+.3f} rad < {min_cube_margin:.3f})"
        if margin > max_cube_margin:
            return False, f"NO_CLOSE (margin={margin:+.3f} rad, jaws still wide open)"
        return True, f"HELD (margin={margin:+.3f} rad)"

    def auto_calibrate_gripper_torque(
        self,
        close_torque_nm: float = 0.75,
        open_travel_rad: float = 0.72,
        sweep_speed_rad_s: float = 0.45,
        max_sweep_s: float = 6.5,
        close_backoff_rad: float = 0.02,
    ) -> Dict[str, float]:
        """
        Automatic torque-sensing homing for the tethered X5Parallel `gripperSpool` (keep gripper EMPTY!).
          1. Gently winds in the closing (`-`) direction until torque rises & velocity stalls -> `closed_stop`.
          2. Unwinds by an exact controlled `open_travel_rad` (default `0.72 rad`, stopping early if any
             open hard-stop torque >= 0.85 Nm is felt) so the tendon never goes slack or over-opens!
          3. Saves updated hardware position limits (`[closed-0.25, open+0.25]`) to `gripperSpool` flash
             so open & close always stay in `Inside (2)` (green LED, zero red limit flashing!).
          4. Parks gently at `real_open_pos_rad` (~0 Nm resting torque).
        """
        if self.gripper_group is None or self.gripper_command is None:
            raise RuntimeError("gripperSpool is not connected.")

        import hebi

        open_travel_rad = float(np.clip(open_travel_rad, 0.20, 1.20))

        # Temporarily widen software position limits so stale limits don't block homing
        lim_cmd = hebi.GroupCommand(1)
        lim_cmd.position_limit_min = [-float("inf")]
        lim_cmd.position_limit_max = [float("inf")]
        self.gripper_group.send_command_with_acknowledgement(lim_cmd, timeout_ms=1000)

        # Gentle homing torque cap (+/- 1.6 Nm) so tendon & jaws are never strained
        homing_gains = hebi.GroupCommand(1)
        homing_gains.position_kp = [6.0]
        homing_gains.position_kd = [0.2]
        homing_gains.position_min_output = [-1.6]
        homing_gains.position_max_output = [1.6]
        homing_gains.effort_min_target = [-1.6]
        homing_gains.effort_max_target = [1.6]
        self.gripper_group.send_command_with_acknowledgement(homing_gains, timeout_ms=1000)

        def _sweep_close_to_contact() -> Tuple[float, float]:
            fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=200)
            if fbk is None:
                raise RuntimeError("Lost feedback from gripperSpool during torque homing.")
            start_pos = float(fbk.position[0])
            target_pos = start_pos
            stall_accum = 0.0
            last_t = time.perf_counter()
            t0 = last_t
            last_pos = start_pos
            peak_eff = 0.0
            detected = False

            while (time.perf_counter() - t0) < max_sweep_s:
                now = time.perf_counter()
                dt = float(np.clip(now - last_t, 0.002, 0.05))
                last_t = now

                target_pos -= sweep_speed_rad_s * dt
                target_pos = float(np.clip(target_pos, last_pos - 0.25, last_pos + 0.25))

                self.gripper_command.clear()
                self.gripper_command.position = [target_pos]
                self.gripper_command.velocity = [-sweep_speed_rad_s]
                self.gripper_group.send_command(self.gripper_command)

                fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=30)
                if fbk is None:
                    continue
                pos = float(fbk.position[0])
                vel = float(fbk.velocity[0])
                eff = float(fbk.effort[0])
                last_pos = pos
                self._last_real_gripper_pos = pos
                peak_eff = max(peak_eff, abs(eff))

                if (now - t0) > 0.25 and abs(vel) < 0.05 and abs(eff) >= close_torque_nm:
                    stall_accum += dt
                    if stall_accum >= 0.18:
                        detected = True
                        break
                else:
                    stall_accum = max(0.0, stall_accum - 0.5 * dt)

                if abs(pos - start_pos) > 3.2:
                    break
                time.sleep(0.005)

            if not detected:
                raise RuntimeError(
                    f"Gripper CLOSE contact not detected (moved {last_pos - start_pos:+.3f} rad, peak torque {peak_eff:.2f} Nm)."
                )
            return last_pos, peak_eff

        def _unwind_to_open(closed_stop: float, desired_open: float) -> Tuple[float, float]:
            target_pos = closed_stop
            last_t = time.perf_counter()
            t0 = last_t
            last_pos = closed_stop
            stall_accum = 0.0
            peak_eff = 0.0
            hit_early_stop = False

            while target_pos < desired_open and (time.perf_counter() - t0) < max_sweep_s:
                now = time.perf_counter()
                dt = float(np.clip(now - last_t, 0.002, 0.05))
                last_t = now

                target_pos = min(desired_open, target_pos + sweep_speed_rad_s * dt)
                self.gripper_command.clear()
                self.gripper_command.position = [target_pos]
                self.gripper_command.velocity = [sweep_speed_rad_s if target_pos < desired_open else 0.0]
                self.gripper_group.send_command(self.gripper_command)

                fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=30)
                if fbk is None:
                    continue
                pos = float(fbk.position[0])
                vel = float(fbk.velocity[0])
                eff = float(fbk.effort[0])
                last_pos = pos
                self._last_real_gripper_pos = pos
                peak_eff = max(peak_eff, abs(eff))

                # Safety guard: if an unexpected open hard-stop is hit before desired_open, back off cleanly
                if (now - t0) > 0.30 and abs(vel) < 0.04 and abs(eff) >= 0.85:
                    stall_accum += dt
                    if stall_accum >= 0.18:
                        hit_early_stop = True
                        break
                else:
                    stall_accum = max(0.0, stall_accum - 0.5 * dt)
                time.sleep(0.005)

            final_open = (last_pos - 0.04) if hit_early_stop else desired_open
            return final_open, peak_eff

        try:
            # Phase 1: Gentle torque-sensed CLOSE (-) until jaws touch
            closed_stop, close_peak = _sweep_close_to_contact()
            time.sleep(0.15)

            # Phase 2: Controlled unwind to exact open_travel_rad (no slack over-unwind!)
            desired_open = closed_stop + open_travel_rad
            safe_open, open_peak = _unwind_to_open(closed_stop, desired_open)

            travel = safe_open - closed_stop
            if travel < 0.15:
                raise RuntimeError(
                    f"Measured gripper travel ({travel:.3f} rad) is too small — make sure jaws are empty."
                )
            safe_closed = closed_stop + min(close_backoff_rad, travel * 0.05)

            # Phase 3: Save generous hardware safety limits around calibrated travel (green LED!)
            new_lim = hebi.GroupCommand(1)
            new_lim.position_limit_min = [closed_stop - 0.25]
            new_lim.position_limit_max = [safe_open + 0.25]
            new_lim.save_current_settings = True
            self.gripper_group.send_command_with_acknowledgement(new_lim, timeout_ms=1500)

            self.real_closed_pos_rad = float(safe_closed)
            self.real_open_pos_rad = float(safe_open)

            # Phase 4: Settle cleanly at safe_open (~0 Nm, green LED)
            for _ in range(30):
                self.gripper_command.clear()
                self.gripper_command.position = [safe_open]
                self.gripper_group.send_command(self.gripper_command)
                fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=30)
                if fbk is not None:
                    self._last_real_gripper_pos = float(fbk.position[0])
                time.sleep(0.015)

            fbk_end = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=100)
            lim_state = int(fbk_end.position_limit_state[0]) if fbk_end is not None else -1
            rest_eff = float(fbk_end.effort[0]) if fbk_end is not None else 0.0
        finally:
            if self.gripper_gains_xml.exists():
                g_gains = hebi.GroupCommand(1)
                g_gains.read_gains(str(self.gripper_gains_xml))
                self.gripper_group.send_command_with_acknowledgement(g_gains, timeout_ms=1000)
            self.set_grip_force_n(self.grip_force_n)

        return {
            "closed_stop_rad": round(closed_stop, 4),
            "open_stop_rad": round(safe_open, 4),
            "real_closed_pos_rad": round(safe_closed, 4),
            "real_open_pos_rad": round(safe_open, 4),
            "travel_rad": round(travel, 4),
            "close_peak_nm": round(close_peak, 2),
            "open_peak_nm": round(open_peak, 2),
            "resting_effort_nm": round(rest_eff, 3),
            "pos_limit_state": lim_state,
        }

    def get_health_telemetry(self) -> Dict[str, Optional[float]]:
        """Return latest bus voltage [V] and peak motor temperature [C] from cached feedback."""
        if self.arm_feedback is None or self.arm_group is None:
            return {"bus_voltage_v": None, "max_temp_c": None}
        bus_v = None
        max_temp = None
        try:
            if hasattr(self.arm_feedback, "voltage") and len(self.arm_feedback.voltage) > 0:
                vals = np.asarray(self.arm_feedback.voltage, dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                if finite.size > 0:
                    bus_v = float(np.mean(finite))
            if hasattr(self.arm_feedback, "motor_temperature") and len(self.arm_feedback.motor_temperature) > 0:
                vals = np.asarray(self.arm_feedback.motor_temperature, dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                if finite.size > 0:
                    max_temp = float(np.max(finite))
        except Exception:
            pass
        return {"bus_voltage_v": bus_v, "max_temp_c": max_temp}

    def get_sensor_telemetry_dict(self) -> Dict[str, object]:
        """Return non-blocking snapshot of all cached per-joint and gripper sensor telemetry."""
        health = self.get_health_telemetry()
        return {
            "qd": self._last_real_qd.tolist() if self._last_real_qd is not None else None,
            "effort": self._last_real_effort.tolist() if self._last_real_effort is not None else None,
            "voltage": self._last_joint_voltages.tolist() if self._last_joint_voltages is not None else None,
            "temp_c": self._last_joint_temps.tolist() if self._last_joint_temps is not None else None,
            "gripper_pos_rad": self._last_real_gripper_pos,
            "gripper_effort_nm": self._last_real_gripper_effort,
            "bus_voltage_v": health.get("bus_voltage_v"),
            "max_temp_c": health.get("max_temp_c"),
        }

    def smooth_move_to(
        self,
        target_joints: np.ndarray,
        duration_s: float = 3.0,
        kinematics: Optional[HebiKinematics] = None,
    ) -> bool:
        if self.arm_group is None:
            return False

        import hebi

        current_q = self.get_real_joint_positions()
        if current_q is None:
            return False

        num_joints = self.arm_group.size
        q_goal = np.clip(np.asarray(target_joints[:num_joints], dtype=np.float64), JOINT_MIN[:num_joints], JOINT_MAX[:num_joints])
        dq_max = float(np.max(np.abs(q_goal - current_q[:num_joints]) / np.maximum(self.max_joint_vel[:num_joints], 0.2)))
        safe_dur = max(float(duration_s), 2.0 * dq_max, 1.0)

        waypoints = np.column_stack([current_q[:num_joints], q_goal])
        time_vec = np.array([0.0, safe_dur], dtype=np.float64)
        traj = hebi.trajectory.create_trajectory(time_vec, waypoints)

        t0 = time.perf_counter()
        dt = 1.0 / self.feedback_frequency_hz
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed > traj.duration:
                break
            pos, vel, _ = traj.get_state(elapsed)
            self.arm_command.position = pos
            self.arm_command.velocity = vel
            if kinematics is not None:
                self.arm_command.effort = kinematics.get_gravity_compensation_efforts(pos)
            self.arm_group.send_command(self.arm_command)
            time.sleep(dt)

        self._last_sent_q = q_goal.copy()
        return True

    def step_bridge(
        self,
        sim_target_joints: np.ndarray,
        sim_gripper_open_rad: float,
        kinematics: HebiKinematics,
        sim_target_velocities: Optional[np.ndarray] = None,
        dt_s: Optional[float] = None,
        extra_downforce_n: float = 0.0,
        allow_floor_contact: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Execute one real-time Sim-to-Real or Real-to-Sim bridge cycle with full hardware guards.
        """
        if not self.is_connected or self.mode == ControlBridgeMode.SIM_ONLY:
            return None

        now = time.perf_counter()
        if dt_s is None:
            dt = (now - self._last_step_wall_t) if self._last_step_wall_t is not None else (1.0 / self.feedback_frequency_hz)
            dt = float(np.clip(dt, 1e-3, 0.05))
        else:
            dt = float(np.clip(dt_s, 1e-3, 0.05))
        self._last_step_wall_t = now

        num_joints = self.arm_group.size
        real_q = self.poll_real_joint_positions()

        # Soft E-Stop hold: zero-stiffness compliant gravity compensation so arm never drops!
        if self.estop_tripped:
            if real_q is not None:
                self.arm_command.clear()
                self.arm_command.effort = kinematics.get_gravity_compensation_efforts(real_q)
                self.arm_group.send_command(self.arm_command)
                return real_q.copy()
            return None

        if self.mode == ControlBridgeMode.SIM_TO_REAL:
            q_des = np.clip(
                np.asarray(sim_target_joints[:num_joints], dtype=np.float64),
                JOINT_MIN[:num_joints],
                JOINT_MAX[:num_joints],
            )

            if self._last_sent_q is None:
                self._last_sent_q = real_q.copy() if real_q is not None else q_des.copy()
            if self._last_sent_qd is None:
                self._last_sent_qd = np.zeros(num_joints, dtype=np.float64)

            # 1. Following-error collision / obstruction detector
            if real_q is not None:
                max_err = float(np.max(np.abs(self._last_sent_q - real_q[:num_joints])))
                if max_err > self.max_following_error_rad:
                    self._high_error_accum_s += dt
                    if self._high_error_accum_s >= self.following_error_trip_s:
                        self.trigger_estop(f"Following error {math.degrees(max_err):.1f} deg exceeded safety limit")
                        return real_q.copy()
                else:
                    self._high_error_accum_s = max(0.0, self._high_error_accum_s - 0.5 * dt)

            # 2. Smooth 2nd-order velocity & acceleration slew-rate filter
            # Eliminates sudden step jerks and prevents qd=0 from fighting a moving position target.
            v_lim = self.max_joint_vel[:num_joints]
            a_lim = self.max_joint_acc[:num_joints]
            pos_err = q_des - self._last_sent_q
            # Smooth stopping velocity curve: v_stop = sign(e) * sqrt(2 * a * |e|)
            v_brake = np.sign(pos_err) * np.sqrt(2.0 * a_lim * np.abs(pos_err))
            v_target = np.clip(pos_err / max(dt, 1e-3), -v_lim, v_lim)
            v_target = np.where(np.abs(v_target) > np.abs(v_brake), v_brake, v_target)
            if sim_target_velocities is not None:
                v_ff = np.clip(np.asarray(sim_target_velocities[:num_joints], dtype=np.float64), -v_lim, v_lim)
                # Blend trajectory feedforward only when trajectory is actively moving with pos_err
                active_ff = np.abs(v_ff) > 1e-3
                v_target = np.where(active_ff, np.clip(v_ff + 5.0 * pos_err, -v_lim, v_lim), v_target)

            max_dv = a_lim * dt
            v_smooth = self._last_sent_qd + np.clip(v_target - self._last_sent_qd, -max_dv, max_dv)
            v_smooth = np.clip(v_smooth, -v_lim, v_lim)
            dq_step = v_smooth * dt
            # Snap cleanly when within tiny deadband of stationary target
            close_mask = (np.abs(pos_err) < 1e-4) & (np.abs(v_smooth) < 0.02)
            q_slew = np.where(close_mask, q_des, self._last_sent_q + dq_step)
            qd_cmd = np.where(close_mask, 0.0, v_smooth)

            # 3. Tabletop, elbow-up, and camera keep-out collision safety guard
            # (with monotonic escape; during intentional floor-press twist `extra_downforce_n > 0`,
            #  allow elastic Z preload below nominal tip_z while strictly guarding arm links & camera!)
            eff_table_clr = -0.015 if (allow_floor_contact or extra_downforce_n > 0.05) else self.min_clearance_m
            safety = kinematics.check_configuration_safety(
                q_slew,
                gripper_rad=sim_gripper_open_rad,
                table_z_m=self.table_z_m,
                min_clearance_m=eff_table_clr,
            )
            if not safety.is_safe:
                safety_curr = kinematics.check_configuration_safety(
                    self._last_sent_q,
                    gripper_rad=sim_gripper_open_rad,
                    table_z_m=self.table_z_m,
                    min_clearance_m=eff_table_clr,
                )
                allow_escape = False
                if not safety_curr.is_safe:
                    if "Camera keep-out" in safety.reason and "Camera keep-out" in safety_curr.reason:
                        allow_escape = safety.min_camera_clearance_m > safety_curr.min_camera_clearance_m + 1e-5
                    elif ("table" in safety.reason.lower() or "fingertips" in safety.reason.lower()) and (
                        "table" in safety_curr.reason.lower() or "fingertips" in safety_curr.reason.lower()
                    ):
                        allow_escape = (
                            safety.fingertip_z_m > safety_curr.fingertip_z_m + 1e-5
                            and safety.min_link_z_m >= safety_curr.min_link_z_m - 1e-4
                        )
                    elif "Elbow-up" in safety.reason and "Elbow-up" in safety_curr.reason:
                        allow_escape = float(q_slew[2]) > float(self._last_sent_q[2]) + 1e-5

                if not allow_escape:
                    q_slew = self._last_sent_q.copy()
                    qd_cmd = np.zeros(num_joints, dtype=np.float64)
                    self.last_status_message = f"Safety Clamp: {safety.reason}"
                else:
                    self.last_status_message = f"Active Mode: {self.mode.value} (Escaping safety boundary)"
            elif self.last_status_message.startswith("Safety Clamp:") or "Escaping safety" in self.last_status_message:
                self.last_status_message = f"Active Mode: {self.mode.value}"

            q_grav_ref = real_q[:num_joints] if real_q is not None else q_slew
            grav_effort = kinematics.get_gravity_compensation_efforts(q_grav_ref)
            if extra_downforce_n > 0.05 and safety.is_safe:
                f_n = float(np.clip(extra_downforce_n, 0.0, 10.0))
                J_lin = kinematics.get_jacobian(q_grav_ref)[:3, :num_joints]
                tau_press = J_lin.T @ np.array([0.0, 0.0, -f_n], dtype=np.float64)
                grav_effort = grav_effort + tau_press

            self.arm_command.position = q_slew
            self.arm_command.velocity = qd_cmd
            self.arm_command.effort = grav_effort
            self.arm_group.send_command(self.arm_command)
            self._last_sent_q = q_slew.copy()
            self._last_sent_qd = qd_cmd.copy()

            # 4. Calibrated X5Parallel Gripper (position-controlled when calibrated, else effort fallback)
            self._send_gripper_target(sim_gripper_open_rad)
            if self.gripper_group is not None:
                g_fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=0)
                if g_fbk is not None and len(g_fbk.position) > 0:
                    self._last_real_gripper_pos = float(g_fbk.position[0])
                    try:
                        if len(g_fbk.effort) > 0:
                            self._last_real_gripper_effort = float(g_fbk.effort[0])
                    except Exception:
                        pass
            return None

        if self.mode == ControlBridgeMode.REAL_TO_SIM:
            if real_q is not None:
                grav_effort = kinematics.get_gravity_compensation_efforts(real_q)
                self.arm_command.clear()
                self.arm_command.effort = grav_effort
                self.arm_group.send_command(self.arm_command)
                self._last_sent_q = real_q.copy()
                if self.hold_gripper_in_teach:
                    self._send_gripper_target(sim_gripper_open_rad)
                if self.gripper_group is not None:
                    g_fbk = self.gripper_group.get_next_feedback(reuse_fbk=self.gripper_feedback, timeout_ms=0)
                    if g_fbk is not None and len(g_fbk.position) > 0:
                        self._last_real_gripper_pos = float(g_fbk.position[0])
                        try:
                            if len(g_fbk.effort) > 0:
                                self._last_real_gripper_effort = float(g_fbk.effort[0])
                        except Exception:
                            pass
                return real_q.copy()

        return None
