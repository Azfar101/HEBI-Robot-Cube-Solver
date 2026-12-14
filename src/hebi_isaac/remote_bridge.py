"""
Windows-Side Non-Blocking Remote Hardware & RealSense Client (`src/hebi_isaac/remote_bridge.py`).

Drop-in replacements for `HebiRealRobotBridge` and `RealSenseHardwareCamera` that communicate
with `scripts/robot_agent.py` running on the Ubuntu laptop connected to the physical HEBI
A-2085-05G arm (Ethernet) and Intel RealSense D435 camera (USB 3).

Weak-Wi-Fi Hardening:
1. Background asyncio WebSocket thread with automatic reconnection and RTT monitoring.
2. Coalesced latest-target sender (never queues stale motor targets during Wi-Fi hiccups).
3. Zero-blocking `step_bridge()` and zero-blocking cached `capture_rgbd()` so Isaac Sim UI
   and PhysX never stutter waiting on Wi-Fi.
4. On-demand fresh snapshot RPC (`capture_fresh_rgbd`) used when the robot pauses at
   `OBSERVE_CLEAR` for 6D pose estimation and 54-sticker scanning.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .kinematics import HebiKinematics, load_sim2real_config
from .real_hardware import ControlBridgeMode, DiscoveredModule
from .realsense_camera import (
    DEFAULT_CAM_POS,
    DEFAULT_LOOK_AT,
    REALSENSE_FOCAL_LENGTH_MM,
    REALSENSE_H_APERTURE_MM,
    REALSENSE_HEIGHT,
    REALSENSE_WIDTH,
    compute_lookat_frames,
)
from .remote_protocol import DEFAULT_BRIDGE_PORT, DecodedRGBDFrame, decode_rgbd_frame

try:
    from websockets.asyncio.client import connect as ws_connect
except ImportError:  # pragma: no cover - legacy websockets < 13 fallback
    from websockets import connect as ws_connect


class RemoteHardwareClient:
    """
    Shared background WebSocket client connecting the Windows PC to the Ubuntu `robot_agent.py`.
    """

    def __init__(
        self,
        host: str,
        port: int = DEFAULT_BRIDGE_PORT,
        reconnect_delay_s: float = 1.0,
    ):
        self.host: str = str(host).strip()
        self.port: int = int(port)
        self.uri: str = f"ws://{self.host}:{self.port}"
        self.reconnect_delay_s: float = float(reconnect_delay_s)

        self._stop_event = threading.Event()
        self._connected_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws: Any = None

        # Pending RPC futures keyed by req_id (only accessed on event loop thread)
        self._pending_rpcs: Dict[str, asyncio.Future] = {}

        # Coalesced latest motor target (prevents lag buildup on slow Wi-Fi)
        self._target_lock = threading.Lock()
        self._latest_target_payload: Optional[str] = None
        self._target_wake_event: Optional[asyncio.Event] = None

        # Latest telemetry snapshot from Ubuntu agent
        self._telemetry_lock = threading.Lock()
        self._telemetry: Dict[str, Any] = {
            "connected": False,
            "mode": ControlBridgeMode.SIM_ONLY.value,
            "estop_tripped": False,
            "status_message": f"Connecting to {self.uri}...",
            "real_q": None,
            "real_qd": None,
            "gripper_effort": 0.0,
            "bus_voltage_v": None,
            "max_temp_c": None,
            "loop_hz": 0.0,
            "camera_ready": False,
            "mock_mode": False,
            "link_rx_age_s": None,
        }
        self._last_telemetry_wall_t: float = 0.0
        self._rtt_ms: Optional[float] = None
        self._last_error: str = ""

        # Latest decoded RGB-D frame from Ubuntu agent
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[DecodedRGBDFrame] = None
        self._frame_cond = threading.Condition(self._frame_lock)

    @property
    def is_link_up(self) -> bool:
        return self._connected_event.is_set()

    @property
    def rtt_ms(self) -> Optional[float]:
        return self._rtt_ms

    @property
    def last_error(self) -> str:
        return self._last_error

    def start(self, wait_connect_s: float = 2.0) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return self._connected_event.wait(timeout=max(0.0, float(wait_connect_s)))
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop_thread,
            name=f"hebi-remote-ws-{self.host}",
            daemon=True,
        )
        self._thread.start()
        if wait_connect_s > 0.0:
            return self._connected_event.wait(timeout=float(wait_connect_s))
        return self.is_link_up

    def stop(self) -> None:
        self._stop_event.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            def _wake() -> None:
                if self._target_wake_event is not None:
                    self._target_wake_event.set()
                if self._ws is not None:
                    asyncio.create_task(self._safe_close_ws())
            try:
                loop.call_soon_threadsafe(_wake)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._connected_event.clear()

    async def _safe_close_ws(self) -> None:
        ws = self._ws
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    def _run_loop_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._connection_manager())
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()
            self._loop = None

    async def _connection_manager(self) -> None:
        while not self._stop_event.is_set():
            try:
                async with ws_connect(
                    self.uri,
                    ping_interval=5.0,
                    ping_timeout=10.0,
                    max_size=16 * 1024 * 1024,
                    open_timeout=5.0,
                ) as ws:
                    self._ws = ws
                    self._target_wake_event = asyncio.Event()
                    self._last_error = ""
                    self._connected_event.set()

                    recv_task = asyncio.create_task(self._recv_loop(ws))
                    send_task = asyncio.create_task(self._target_send_loop(ws))
                    ping_task = asyncio.create_task(self._ping_loop(ws))
                    done, pending = await asyncio.wait(
                        {recv_task, send_task, ping_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for t in done:
                        if not t.cancelled():
                            exc = t.exception()
                            if exc is not None:
                                self._last_error = str(exc)
            except Exception as exc:
                self._last_error = str(exc)
            finally:
                self._connected_event.clear()
                self._ws = None
                self._fail_pending_rpcs(ConnectionError(self._last_error or "WebSocket disconnected"))
                with self._telemetry_lock:
                    self._telemetry["status_message"] = (
                        f"Link down ({self.uri})" + (f": {self._last_error}" if self._last_error else "")
                    )

            if not self._stop_event.is_set():
                await asyncio.sleep(self.reconnect_delay_s)

    def _fail_pending_rpcs(self, exc: Exception) -> None:
        for req_id, fut in list(self._pending_rpcs.items()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending_rpcs.clear()

    async def _recv_loop(self, ws: Any) -> None:
        async for message in ws:
            if isinstance(message, bytes):
                try:
                    frame = decode_rgbd_frame(message)
                    with self._frame_cond:
                        self._latest_frame = frame
                        self._frame_cond.notify_all()
                except Exception as exc:
                    self._last_error = f"RGBD decode error: {exc}"
                continue

            try:
                data = json.loads(message)
            except Exception:
                continue

            msg_type = data.get("type")
            if msg_type == "telemetry":
                with self._telemetry_lock:
                    self._telemetry.update(data)
                    self._last_telemetry_wall_t = time.perf_counter()
            elif msg_type == "rpc_response":
                req_id = data.get("req_id")
                fut = self._pending_rpcs.pop(req_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(data)
            elif msg_type == "pong":
                t0 = data.get("client_t")
                if t0 is not None:
                    self._rtt_ms = (time.perf_counter() - float(t0)) * 1000.0

    async def _target_send_loop(self, ws: Any) -> None:
        assert self._target_wake_event is not None
        while not self._stop_event.is_set():
            await self._target_wake_event.wait()
            self._target_wake_event.clear()
            if self._stop_event.is_set():
                break
            with self._target_lock:
                payload = self._latest_target_payload
                self._latest_target_payload = None
            if payload is not None:
                await ws.send(payload)

    async def _ping_loop(self, ws: Any) -> None:
        while not self._stop_event.is_set():
            try:
                await ws.send(json.dumps({"type": "ping", "client_t": time.perf_counter()}))
            except Exception:
                return
            await asyncio.sleep(1.0)

    def send_target_nowait(
        self,
        q_des: np.ndarray,
        qd_des: Optional[np.ndarray],
        gripper_rad: float,
        gas_spring_enabled: bool,
    ) -> None:
        """Coalesce and schedule the latest target command without blocking the caller."""
        if not self.is_link_up or self._loop is None:
            return
        msg = {
            "type": "set_target",
            "q": [float(x) for x in q_des],
            "qd": [float(x) for x in qd_des] if qd_des is not None else None,
            "gripper_rad": float(gripper_rad),
            "gas_spring": bool(gas_spring_enabled),
            "t": time.perf_counter(),
        }
        payload = json.dumps(msg, separators=(",", ":"))
        with self._target_lock:
            self._latest_target_payload = payload

        def _signal() -> None:
            if self._target_wake_event is not None:
                self._target_wake_event.set()

        try:
            self._loop.call_soon_threadsafe(_signal)
        except Exception:
            pass

    def call_rpc(
        self,
        action: str,
        params: Optional[Dict[str, Any]] = None,
        timeout_s: float = 5.0,
    ) -> Dict[str, Any]:
        """Execute a synchronous RPC request against the Ubuntu agent."""
        if not self.is_link_up:
            self.start(wait_connect_s=min(2.0, timeout_s))
        if not self.is_link_up or self._loop is None:
            return {
                "ok": False,
                "error": f"Not connected to remote Ubuntu agent at {self.uri} ({self._last_error or 'unreachable'})",
            }

        req_id = uuid.uuid4().hex[:12]
        req_payload = json.dumps(
            {
                "type": "rpc",
                "req_id": req_id,
                "action": action,
                "params": params or {},
            }
        )

        async def _send_and_wait() -> Dict[str, Any]:
            if self._ws is None:
                raise ConnectionError("WebSocket closed before send")
            fut = self._loop.create_future()
            self._pending_rpcs[req_id] = fut
            await self._ws.send(req_payload)
            return await asyncio.wait_for(fut, timeout=timeout_s)

        try:
            cfut = asyncio.run_coroutine_threadsafe(_send_and_wait(), self._loop)
            return cfut.result(timeout=timeout_s + 0.5)
        except Exception as exc:
            return {"ok": False, "error": f"RPC '{action}' failed: {exc}"}

    def get_telemetry(self) -> Dict[str, Any]:
        with self._telemetry_lock:
            return dict(self._telemetry)

    def get_latest_frame(self) -> Optional[DecodedRGBDFrame]:
        with self._frame_lock:
            return self._latest_frame

    def wait_for_fresh_frame(
        self,
        after_frame_id: int,
        timeout_s: float = 0.8,
    ) -> Optional[DecodedRGBDFrame]:
        deadline = time.perf_counter() + float(timeout_s)
        with self._frame_cond:
            while True:
                if self._latest_frame is not None and self._latest_frame.frame_id > after_frame_id:
                    return self._latest_frame
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return self._latest_frame
                self._frame_cond.wait(timeout=rem)


class RemoteHebiRobotBridge:
    """
    Drop-in replacement for `HebiRealRobotBridge` delegating 100 Hz Ethernet control,
    gravity compensation, and collision/following-error safety to the Ubuntu laptop.
    """

    def __init__(
        self,
        client: RemoteHardwareClient,
        config: Optional[Dict[str, Any]] = None,
    ):
        cfg = config if config is not None else load_sim2real_config()
        gcfg = cfg.get("gripper", {})
        self.client = client
        self.real_open_effort_nm: float = float(gcfg.get("real_open_effort_nm", 1.0))
        self.real_close_effort_nm: float = float(gcfg.get("real_close_effort_nm", -5.0))
        self._mode: ControlBridgeMode = ControlBridgeMode.SIM_ONLY
        self._status_override: Optional[str] = None
        self._last_status_t: float = 0.0

    @property
    def is_connected(self) -> bool:
        if not self.client.is_link_up:
            return False
        return bool(self.client.get_telemetry().get("connected", False))

    @property
    def estop_tripped(self) -> bool:
        return bool(self.client.get_telemetry().get("estop_tripped", False))

    @property
    def estop_active(self) -> bool:
        return self.estop_tripped

    @property
    def mode(self) -> ControlBridgeMode:
        tel = self.client.get_telemetry()
        raw = tel.get("mode", self._mode.value)
        try:
            return ControlBridgeMode(raw)
        except Exception:
            return self._mode

    @mode.setter
    def mode(self, new_mode: ControlBridgeMode) -> None:
        self._mode = ControlBridgeMode(new_mode)
        resp = self.client.call_rpc("set_mode", {"mode": self._mode.value}, timeout_s=3.0)
        if not resp.get("ok", False):
            self._set_local_status(resp.get("error", f"Failed to switch mode to {self._mode.value}"))

    @property
    def last_status_message(self) -> str:
        tel = self.client.get_telemetry()
        # Never mask an active remote Soft E-Stop behind a stale local override
        if (
            not tel.get("estop_tripped", False)
            and self._status_override is not None
            and (time.perf_counter() - self._last_status_t) < 2.5
        ):
            return self._status_override
        base = str(tel.get("status_message", "Disconnected"))
        rtt = self.client.rtt_ms
        extras: List[str] = []
        if tel.get("mock_mode"):
            extras.append("MOCK")
        if rtt is not None and self.client.is_link_up:
            extras.append(f"RTT {rtt:.0f}ms")
        if tel.get("bus_voltage_v") is not None:
            extras.append(f"{float(tel['bus_voltage_v']):.1f}V")
        if tel.get("loop_hz"):
            extras.append(f"{float(tel['loop_hz']):.0f}Hz")
        suffix = f" [{' | '.join(extras)}]" if extras else ""
        return f"[Remote {self.client.host}] {base}{suffix}"

    @last_status_message.setter
    def last_status_message(self, msg: str) -> None:
        self._set_local_status(msg)

    def _set_local_status(self, msg: str) -> None:
        self._status_override = str(msg)
        self._last_status_t = time.perf_counter()

    def sim_gripper_rad_to_real_effort(self, sim_gripper_rad: float) -> float:
        g = float(np.clip(sim_gripper_rad, 0.0, 1.15))
        if g <= 0.22:
            return self.real_open_effort_nm
        if g >= 0.48:
            return self.real_close_effort_nm
        alpha = (g - 0.22) / (0.48 - 0.22)
        return (1.0 - alpha) * self.real_open_effort_nm + alpha * self.real_close_effort_nm

    def scan_network(self, wait_time_s: float = 2.0) -> List[DiscoveredModule]:
        resp = self.client.call_rpc(
            "scan_network",
            {"wait_time_s": float(wait_time_s)},
            timeout_s=float(wait_time_s) + 5.0,
        )
        if not resp.get("ok", False):
            self._set_local_status(resp.get("error", "Remote network scan failed"))
            return []
        modules: List[DiscoveredModule] = []
        for item in resp.get("modules", []):
            modules.append(
                DiscoveredModule(
                    family=str(item.get("family", "")),
                    name=str(item.get("name", "")),
                    mac_address=str(item.get("mac_address", "")),
                    ip_address=str(item.get("ip_address", "")),
                    serial_number=str(item.get("serial_number", "")),
                )
            )
        if resp.get("status_message"):
            self._set_local_status(str(resp["status_message"]))
        return modules

    def connect(
        self,
        kinematics: Optional[HebiKinematics] = None,
        align_to_pose: Optional[np.ndarray] = None,
    ) -> bool:
        params: Dict[str, Any] = {}
        if align_to_pose is not None:
            params["align_to_pose"] = [float(x) for x in np.asarray(align_to_pose, dtype=np.float64)]
        if kinematics is not None:
            params["gas_spring"] = bool(kinematics.enable_gas_spring_comp)
        resp = self.client.call_rpc("connect", params, timeout_s=12.0)
        ok = bool(resp.get("ok", False))
        if resp.get("status_message") or resp.get("error"):
            self._set_local_status(str(resp.get("status_message") or resp.get("error")))
        return ok

    def disconnect(self) -> None:
        resp = self.client.call_rpc("disconnect", {}, timeout_s=4.0)
        self._mode = ControlBridgeMode.SIM_ONLY
        if resp.get("status_message"):
            self._set_local_status(str(resp["status_message"]))

    def get_real_joint_positions(self) -> Optional[np.ndarray]:
        tel = self.client.get_telemetry()
        q = tel.get("real_q")
        if q is None:
            return None
        return np.asarray(q, dtype=np.float64).copy()

    def smooth_move_to(
        self,
        target_joints: np.ndarray,
        duration_s: float = 3.0,
        kinematics: Optional[HebiKinematics] = None,
    ) -> bool:
        params: Dict[str, Any] = {
            "target_joints": [float(x) for x in np.asarray(target_joints, dtype=np.float64)],
            "duration_s": float(duration_s),
        }
        if kinematics is not None:
            params["gas_spring"] = bool(kinematics.enable_gas_spring_comp)
        resp = self.client.call_rpc("smooth_move_to", params, timeout_s=max(10.0, float(duration_s) + 8.0))
        if not resp.get("ok", False):
            self._set_local_status(str(resp.get("error", "Remote smooth_move_to failed")))
            return False
        return True

    def trigger_estop(self, reason: str = "Manual E-Stop") -> None:
        resp = self.client.call_rpc("trigger_estop", {"reason": str(reason)}, timeout_s=2.0)
        self._set_local_status(str(resp.get("status_message") or f"SOFT E-STOP: {reason}"))

    def clear_estop(self) -> None:
        resp = self.client.call_rpc("clear_estop", {}, timeout_s=2.0)
        self._set_local_status(str(resp.get("status_message") or "E-Stop cleared"))

    def set_gas_spring_enabled(self, enabled: bool) -> None:
        self.client.call_rpc("set_gas_spring", {"enabled": bool(enabled)}, timeout_s=2.0)

    def step_bridge(
        self,
        sim_target_joints: np.ndarray,
        sim_gripper_open_rad: float,
        kinematics: HebiKinematics,
        sim_target_velocities: Optional[np.ndarray] = None,
        dt_s: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Non-blocking remote bridge step: streams targets to Ubuntu and mirrors real joints back."""
        if not self.client.is_link_up:
            return None

        tel = self.client.get_telemetry()
        if not tel.get("connected", False):
            return None

        remote_mode = str(tel.get("mode", ControlBridgeMode.SIM_ONLY.value))
        real_q_list = tel.get("real_q")
        real_q = np.asarray(real_q_list, dtype=np.float64).copy() if real_q_list is not None else None

        if tel.get("estop_tripped", False):
            return real_q

        if remote_mode == ControlBridgeMode.SIM_TO_REAL.value:
            self.client.send_target_nowait(
                q_des=np.asarray(sim_target_joints, dtype=np.float64),
                qd_des=np.asarray(sim_target_velocities, dtype=np.float64)
                if sim_target_velocities is not None
                else None,
                gripper_rad=float(sim_gripper_open_rad),
                gas_spring_enabled=bool(kinematics.enable_gas_spring_comp),
            )
            return None

        if remote_mode == ControlBridgeMode.REAL_TO_SIM.value:
            return real_q

        return None


class RemoteRealSenseCamera:
    """
    Drop-in replacement for `RealSenseHardwareCamera` / `StationaryRealSenseCamera`
    receiving compressed RGB-D frames from the Ubuntu laptop over WebSockets.
    """

    def __init__(
        self,
        client: RemoteHardwareClient,
        width: int = REALSENSE_WIDTH,
        height: int = REALSENSE_HEIGHT,
        fps: int = 30,
        camera_pos: np.ndarray = DEFAULT_CAM_POS,
        look_at: np.ndarray = DEFAULT_LOOK_AT,
        extrinsics_T_world_cam: Optional[np.ndarray] = None,
    ):
        self.client = client
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._explicit_extrinsics: Optional[np.ndarray] = (
            np.asarray(extrinsics_T_world_cam, dtype=np.float64).copy()
            if extrinsics_T_world_cam is not None
            else None
        )

        if self._explicit_extrinsics is not None:
            self.set_extrinsics_cam_to_world(self._explicit_extrinsics)
        else:
            self.camera_pos = np.asarray(camera_pos, dtype=np.float64).copy()
            _, self.rot_world_opencv, self.pitch_down_deg = compute_lookat_frames(self.camera_pos, look_at)

        fx = (REALSENSE_FOCAL_LENGTH_MM / REALSENSE_H_APERTURE_MM) * float(self.width)
        self._intrinsics_K = np.array(
            [[fx, 0.0, self.width * 0.5], [0.0, fx, self.height * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._dist_coeffs = np.zeros(5, dtype=np.float64)
        self._last_rgb: Optional[np.ndarray] = None
        self._last_depth: Optional[np.ndarray] = None
        self._initialized: bool = False

    def initialize_sensor(self) -> bool:
        self.client.start(wait_connect_s=3.0)
        resp = self.client.call_rpc("get_camera_info", {}, timeout_s=5.0)
        if not resp.get("ok", False):
            return False

        self.width = int(resp.get("width", self.width))
        self.height = int(resp.get("height", self.height))
        self.fps = int(resp.get("fps", self.fps))
        if resp.get("intrinsics_K") is not None:
            self._intrinsics_K = np.asarray(resp["intrinsics_K"], dtype=np.float64)
        if resp.get("dist_coeffs") is not None:
            self._dist_coeffs = np.asarray(resp["dist_coeffs"], dtype=np.float64)

        # Prefer local solver_sim2real.yaml override if provided, otherwise use Ubuntu agent extrinsics
        if self._explicit_extrinsics is None and resp.get("extrinsics_T_world_cam") is not None:
            self.set_extrinsics_cam_to_world(np.asarray(resp["extrinsics_T_world_cam"], dtype=np.float64))

        self._initialized = True
        self.capture_fresh_rgbd(timeout_s=1.2)
        return True

    def stop(self) -> None:
        self._initialized = False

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
        """Non-blocking read of the latest cached RGB-D frame from the background WebSocket thread."""
        frame = self.client.get_latest_frame()
        if frame is not None:
            self._last_rgb = frame.rgb
            self._last_depth = frame.depth_m
            return frame.rgb.copy(), frame.depth_m.copy()
        return self._last_rgb, self._last_depth

    def capture_fresh_rgbd(self, timeout_s: float = 0.8) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Request an immediate fresh snapshot from the Ubuntu laptop (ideal when parked at OBSERVE_CLEAR)."""
        cur = self.client.get_latest_frame()
        cur_id = cur.frame_id if cur is not None else 0
        self.client.call_rpc("capture_snapshot", {}, timeout_s=min(2.0, timeout_s + 0.5))
        fresh = self.client.wait_for_fresh_frame(after_frame_id=cur_id, timeout_s=timeout_s)
        if fresh is not None:
            self._last_rgb = fresh.rgb
            self._last_depth = fresh.depth_m
            return fresh.rgb.copy(), fresh.depth_m.copy()
        return self.capture_rgbd()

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
        marker_size_m: float = 0.050,
        marker_world_center: Tuple[float, float, float] = (0.38, 0.0, 0.0),
        marker_id: int = 0,
        save_to_yaml: Optional[Path] = None,
    ) -> Optional[np.ndarray]:
        """Run ArUco extrinsics calibration on the remote Ubuntu RealSense and sync back to Windows."""
        resp = self.client.call_rpc(
            "calibrate_aruco",
            {
                "marker_size_m": float(marker_size_m),
                "marker_world_center": [float(x) for x in marker_world_center],
                "marker_id": int(marker_id),
            },
            timeout_s=6.0,
        )
        if not resp.get("ok", False) or resp.get("T_world_cam") is None:
            return None

        T_world_cam = np.asarray(resp["T_world_cam"], dtype=np.float64)
        self.set_extrinsics_cam_to_world(T_world_cam)

        if save_to_yaml is not None and Path(save_to_yaml).exists():
            import yaml

            with Path(save_to_yaml).open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            data.setdefault("camera", {})["real_extrinsics_T_world_cam"] = T_world_cam.tolist()
            with Path(save_to_yaml).open("w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)

        return T_world_cam
