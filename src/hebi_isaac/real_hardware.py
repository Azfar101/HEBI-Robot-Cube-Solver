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
from typing import Dict, List, Optional, Sequence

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
        self.arm_gains_xml: Path = Path(arm_gains_xml) if arm_gains_xml else DEFAULT_ARM_GAINS_XML
        self.gripper_gains_xml: Path = Path(gripper_gains_xml) if gripper_gains_xml else DEFAULT_GRIPPER_GAINS_XML
        self.feedback_frequency_hz: float = float(feedback_frequency_hz or rcfg.get("feedback_frequency_hz", 100.0))
        self.command_lifetime_ms: int = int(command_lifetime_ms or rcfg.get("command_lifetime_ms", 250))

        self.real_open_effort_nm: float = float(gcfg.get("real_open_effort_nm", 1.0))
        self.real_close_effort_nm: float = float(gcfg.get("real_close_effort_nm", -5.0))
        self.table_z_m: float = float(wcfg.get("table_surface_z_m", 0.0))
        self.min_clearance_m: float = float(scfg.get("min_link_table_clearance_m", 0.006))

        self.max_joint_vel = np.asarray(
            scfg.get("max_joint_vel_rad_s", SAFE_VEL_LIMITS.tolist()),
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

        self.estop_tripped: bool = False
        self._high_error_accum_s: float = 0.0
        self._last_sent_q: Optional[np.ndarray] = None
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

    def clear_estop(self) -> None:
        """Clear a soft E-Stop latch and re-seed slew-rate tracking from live joint feedback."""
        self.estop_tripped = False
        self._high_error_accum_s = 0.0
        real_q = self.get_real_joint_positions()
        if real_q is not None:
            self._last_sent_q = real_q.copy()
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
            if self.gripper_gains_xml.exists():
                g_gains = hebi.GroupCommand(1)
                g_gains.read_gains(str(self.gripper_gains_xml))
                self.gripper_group.send_command_with_acknowledgement(g_gains, timeout_ms=1000)

        self.estop_tripped = False
        self._high_error_accum_s = 0.0
        real_q = self.get_real_joint_positions()
        if real_q is not None:
            self._last_sent_q = real_q.copy()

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
        self._last_sent_q = None
        self.mode = ControlBridgeMode.SIM_ONLY
        self.last_status_message = "Disconnected (SIM_ONLY)"

    def get_real_joint_positions(self) -> Optional[np.ndarray]:
        if self.arm_group is None:
            return None
        fbk = self.arm_group.get_next_feedback(reuse_fbk=self.arm_feedback, timeout_ms=20)
        if fbk is None:
            return None
        return np.asarray(fbk.position, dtype=np.float64).copy()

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
        real_q = self.get_real_joint_positions()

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

            # 2. Hardware slew-rate limiter
            max_step = self.max_joint_vel[:num_joints] * dt * 1.35
            dq_step = np.clip(q_des - self._last_sent_q, -max_step, max_step)
            q_slew = self._last_sent_q + dq_step

            # 3. Tabletop & elbow-up collision safety guard
            safety = kinematics.check_configuration_safety(
                q_slew,
                gripper_rad=sim_gripper_open_rad,
                table_z_m=self.table_z_m,
                min_clearance_m=self.min_clearance_m,
            )
            if not safety.is_safe:
                q_slew = self._last_sent_q.copy()
                qd_cmd = np.zeros(num_joints, dtype=np.float64)
                self.last_status_message = f"Safety Clamp: {safety.reason}"
            else:
                if sim_target_velocities is not None:
                    qd_cmd = np.clip(
                        np.asarray(sim_target_velocities[:num_joints], dtype=np.float64),
                        -self.max_joint_vel[:num_joints],
                        self.max_joint_vel[:num_joints],
                    )
                else:
                    qd_cmd = dq_step / max(dt, 1e-3)

            q_grav_ref = real_q[:num_joints] if real_q is not None else q_slew
            grav_effort = kinematics.get_gravity_compensation_efforts(q_grav_ref)

            self.arm_command.position = q_slew
            self.arm_command.velocity = qd_cmd
            self.arm_command.effort = grav_effort
            self.arm_group.send_command(self.arm_command)
            self._last_sent_q = q_slew.copy()

            # 4. Calibrated X5Parallel Gripper effort (+1.0 Nm Open, -5.0 Nm Grip)
            if self.gripper_group is not None and self.gripper_command is not None:
                g_effort = self.sim_gripper_rad_to_real_effort(sim_gripper_open_rad)
                self.gripper_command.effort = [g_effort]
                self.gripper_group.send_command(self.gripper_command)
            return None

        if self.mode == ControlBridgeMode.REAL_TO_SIM:
            if real_q is not None:
                grav_effort = kinematics.get_gravity_compensation_efforts(real_q)
                self.arm_command.clear()
                self.arm_command.effort = grav_effort
                self.arm_group.send_command(self.arm_command)
                self._last_sent_q = real_q.copy()
                return real_q.copy()

        return None
