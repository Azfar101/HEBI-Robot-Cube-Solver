"""
Session Telemetry Ring Buffer, Synchronized Recorder, and Isaac Sim <-> Real World POV Video Exporter.

Designed to work cleanly both inside the lightweight Ubuntu Docker container (`hebi-robot-agent`)
and inside NVIDIA Isaac Sim (`run_simulation.py`) with zero external plotting/video dependencies
beyond `numpy` and `opencv-python`.

Recording Bundle Structure (`recordings/<session_id>/`):
  - `metadata.json`          : Camera intrinsics/extrinsics, robot config, initial/final cube state, events
  - `telemetry.csv`          : Full human-readable sensor & state time-series (for progress reports)
  - `telemetry.npz`          : Exact binary NumPy arrays for fast Isaac Sim reconstruction
  - `frames_index.json`      : Per-frame timestamps & synchronized robot/cube states
  - `frames/rgb_XXXXXX.jpg`  : Raw clean Intel RealSense D435i RGB frames (640x480)
  - `real_pov.mp4`           : Real-world RealSense POV video
  - `telemetry_summary.png`  : Multi-panel dark-theme summary chart image
  - `sim_frames/sim_XXXXXX.jpg` : Rendered Isaac Sim RTX RealSense POV frames (after replay)
  - `replay_metrics.json`    : Sim vs. Real performance comparison metrics (after replay)
  - `replay_comparison.csv`  : Frame-by-frame Sim vs. Real comparison table (after replay)
  - `sim_to_real_transition.mp4` : Seamless 720p HD Isaac Sim <-> Real World transition video
"""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import re
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RECORDINGS_DIR = WORKSPACE_ROOT / "recordings"

TELEMETRY_CSV_HEADER: List[str] = [
    "t_s",
    "q_meas_0", "q_meas_1", "q_meas_2", "q_meas_3", "q_meas_4",
    "q_cmd_0", "q_cmd_1", "q_cmd_2", "q_cmd_3", "q_cmd_4",
    "qd_meas_0", "qd_meas_1", "qd_meas_2", "qd_meas_3", "qd_meas_4",
    "qd_cmd_0", "qd_cmd_1", "qd_cmd_2", "qd_cmd_3", "qd_cmd_4",
    "effort_meas_0", "effort_meas_1", "effort_meas_2", "effort_meas_3", "effort_meas_4",
    "effort_grav_0", "effort_grav_1", "effort_grav_2", "effort_grav_3", "effort_grav_4",
    "tcp_x", "tcp_y", "tcp_z",
    "gripper_cmd_rad", "gripper_real_pos_rad", "gripper_effort_nm", "downforce_n",
    "bus_voltage_v", "max_temp_c", "loop_hz",
    "cube_x", "cube_y", "cube_z",
    "cube_qw", "cube_qx", "cube_qy", "cube_qz",
    "cube_yaw_deg", "cube_pitch_deg", "cube_roll_deg", "cube_confidence",
    "scanned_stickers", "frame_idx", "mode", "action_state",
]


def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _pad_vec(arr: Optional[Sequence[float]], length: int, default: float = float("nan")) -> List[float]:
    if arr is None:
        return [default] * length
    out: List[float] = []
    for i in range(length):
        if i < len(arr):
            out.append(_safe_float(arr[i], default))
        else:
            out.append(default)
    return out


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _fmt_csv_float(v: float) -> str:
    if v is None or not math.isfinite(float(v)):
        return ""
    return f"{float(v):.6f}"


def sanitize_session_name(raw: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip()).strip("._-")
    return clean[:48]


class TelemetryRingBuffer:
    """Thread-safe ring buffer storing recent live robot sensor & state snapshots for UI graphing."""

    def __init__(self, maxlen: int = 6000):
        self._lock = threading.Lock()
        self._buf: deque = deque(maxlen=int(maxlen))
        self._seq: int = 0
        self._t0: Optional[float] = None

    def append(self, sample: Dict[str, Any], wall_time: Optional[float] = None) -> int:
        wt = float(wall_time if wall_time is not None else time.perf_counter())
        with self._lock:
            if self._t0 is None:
                self._t0 = wt
            self._seq += 1
            entry = dict(sample)
            entry["seq"] = self._seq
            entry["t_s"] = round(wt - self._t0, 4)
            self._buf.append(entry)
            return self._seq

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._t0 = None

    def query(
        self,
        since_seq: int = -1,
        window_s: Optional[float] = None,
        max_points: int = 720,
    ) -> Dict[str, Any]:
        with self._lock:
            latest_seq = self._seq
            if not self._buf:
                return {"latest_seq": latest_seq, "t_now": 0.0, "samples": []}
            t_now = float(self._buf[-1]["t_s"])
            if since_seq >= 0:
                items = [s for s in self._buf if int(s["seq"]) > since_seq]
            elif window_s is not None and window_s > 0.0:
                t_min = t_now - float(window_s)
                items = [s for s in self._buf if float(s["t_s"]) >= t_min]
            else:
                items = list(self._buf)

        if max_points > 0 and len(items) > max_points:
            step = max(1, len(items) // max_points)
            sampled = items[::step]
            if sampled[-1] is not items[-1]:
                sampled.append(items[-1])
            items = sampled

        return {
            "latest_seq": latest_seq,
            "t_now": round(t_now, 4),
            "samples": _sanitize_for_json(items),
        }


def make_telemetry_sample(
    q_meas: Sequence[float],
    q_cmd: Sequence[float],
    qd_meas: Optional[Sequence[float]],
    qd_cmd: Optional[Sequence[float]],
    effort_meas: Optional[Sequence[float]],
    effort_grav: Optional[Sequence[float]],
    tcp_pos: Sequence[float],
    gripper_cmd_rad: float,
    gripper_real_pos_rad: Optional[float],
    gripper_effort_nm: Optional[float],
    downforce_n: float,
    bus_voltage_v: Optional[float],
    max_temp_c: Optional[float],
    loop_hz: float,
    cube_pos: Optional[Sequence[float]],
    cube_quat_wxyz: Optional[Sequence[float]],
    cube_rpy_deg: Optional[Sequence[float]],
    cube_confidence: float,
    scanned_stickers: int,
    frame_idx: int,
    mode: str,
    action_state: str,
) -> Dict[str, Any]:
    """Construct a normalized sensor + state sample dict shared by Live Graphs and SessionRecorder."""
    qm = _pad_vec(q_meas, 5, 0.0)
    qc = _pad_vec(q_cmd, 5, 0.0)
    qdm = _pad_vec(qd_meas, 5, float("nan"))
    qdc = _pad_vec(qd_cmd, 5, 0.0)
    em = _pad_vec(effort_meas, 5, float("nan"))
    eg = _pad_vec(effort_grav, 5, 0.0)
    tcp = _pad_vec(tcp_pos, 3, 0.0)
    cp = _pad_vec(cube_pos, 3, float("nan"))
    cq = _pad_vec(cube_quat_wxyz, 4, float("nan"))
    crpy = _pad_vec(cube_rpy_deg, 3, float("nan"))
    err_deg = [abs(qc[i] - qm[i]) * (180.0 / math.pi) for i in range(5)]

    return {
        "q_meas": qm,
        "q_cmd": qc,
        "q_err_deg": err_deg,
        "qd_meas": qdm,
        "qd_cmd": qdc,
        "effort_meas": em,
        "effort_grav": eg,
        "tcp_pos": tcp,
        "gripper_cmd_rad": _safe_float(gripper_cmd_rad, 0.02),
        "gripper_real_pos_rad": _safe_float(gripper_real_pos_rad),
        "gripper_effort_nm": _safe_float(gripper_effort_nm),
        "downforce_n": _safe_float(downforce_n, 0.0),
        "bus_voltage_v": _safe_float(bus_voltage_v),
        "max_temp_c": _safe_float(max_temp_c),
        "loop_hz": _safe_float(loop_hz, 0.0),
        "cube_pos": cp,
        "cube_quat_wxyz": cq,
        "cube_rpy_deg": crpy,
        "cube_confidence": _safe_float(cube_confidence, 0.0),
        "scanned_stickers": int(scanned_stickers),
        "frame_idx": int(frame_idx),
        "mode": str(mode),
        "action_state": str(action_state),
    }


class SessionRecorder:
    """
    Non-blocking background session recorder saving synchronized robot sensor/state telemetry,
    clean raw Intel RealSense RGB frames, discrete events, CSV/NPZ data, and summary charts.
    """

    def __init__(self, recordings_dir: Optional[Path] = None):
        self.recordings_dir = Path(recordings_dir) if recordings_dir else DEFAULT_RECORDINGS_DIR
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._active: bool = False
        self._session_id: str = ""
        self._session_dir: Optional[Path] = None
        self._frames_dir: Optional[Path] = None
        self._t0: float = 0.0
        self._last_telem_t: float = -1.0
        self._telem_min_dt: float = 0.02  # 50 Hz max telemetry capture rate

        self._queue: queue.Queue = queue.Queue(maxsize=400)
        self._writer_thread: Optional[threading.Thread] = None

        self._metadata: Dict[str, Any] = {}
        self._events: List[Dict[str, Any]] = []
        self._frames_index: List[Dict[str, Any]] = []
        self._frame_count: int = 0
        self._sample_count: int = 0

        # Numeric arrays accumulated on writer thread for fast NPZ output
        self._rows_numeric: List[List[float]] = []
        self._rows_mode: List[str] = []
        self._rows_action: List[str] = []

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active

    def status_dict(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = (time.perf_counter() - self._t0) if self._active else 0.0
            return {
                "recording": self._active,
                "session_id": self._session_id if self._active else None,
                "elapsed_s": round(elapsed, 2),
                "num_samples": self._sample_count,
                "num_frames": self._frame_count,
                "queue_depth": self._queue.qsize() if self._active else 0,
            }

    def start(self, label: str = "", metadata: Optional[Dict[str, Any]] = None, hz: float = 50.0) -> str:
        with self._lock:
            if self._active:
                return self._session_id

            ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            slug = sanitize_session_name(label)
            session_id = f"{ts_tag}_{slug}" if slug else f"run_{ts_tag}"
            session_dir = self.recordings_dir / session_id
            suffix = 1
            while session_dir.exists():
                session_dir = self.recordings_dir / f"{session_id}_{suffix}"
                suffix += 1

            self._session_id = session_dir.name
            self._session_dir = session_dir
            self._frames_dir = session_dir / "frames"
            self._frames_dir.mkdir(parents=True, exist_ok=True)

            self._t0 = time.perf_counter()
            self._last_telem_t = -1.0
            self._telem_min_dt = 1.0 / max(1.0, min(float(hz), 100.0))
            self._events = []
            self._frames_index = []
            self._frame_count = 0
            self._sample_count = 0
            self._rows_numeric = []
            self._rows_mode = []
            self._rows_action = []
            self._metadata = dict(metadata or {})
            self._metadata["session_id"] = self._session_id
            self._metadata["created_at_iso"] = datetime.now().isoformat(timespec="seconds")

            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            self._active = True
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name=f"session-rec-{self._session_id}",
                daemon=True,
            )
            self._writer_thread.start()
            return self._session_id

    def record_telemetry(self, sample: Dict[str, Any], wall_time: Optional[float] = None) -> None:
        if not self._active:
            return
        now = float(wall_time if wall_time is not None else time.perf_counter())
        if self._last_telem_t >= 0.0 and (now - self._last_telem_t) < (self._telem_min_dt * 0.85):
            return
        self._last_telem_t = now
        t_s = max(0.0, now - self._t0)
        try:
            self._queue.put_nowait(("telemetry", t_s, sample))
        except queue.Full:
            pass

    def record_frame(
        self,
        rgb_raw: np.ndarray,
        state_meta: Optional[Dict[str, Any]] = None,
        wall_time: Optional[float] = None,
    ) -> Optional[int]:
        if not self._active or rgb_raw is None:
            return None
        now = float(wall_time if wall_time is not None else time.perf_counter())
        t_s = max(0.0, now - self._t0)
        with self._lock:
            if not self._active:
                return None
            fidx = self._frame_count
            self._frame_count += 1
        try:
            self._queue.put_nowait(("frame", t_s, fidx, rgb_raw.copy(), dict(state_meta or {})))
            return fidx
        except queue.Full:
            return None

    def record_event(self, kind: str, detail: str = "", wall_time: Optional[float] = None) -> None:
        if not self._active:
            return
        now = float(wall_time if wall_time is not None else time.perf_counter())
        t_s = max(0.0, now - self._t0)
        try:
            self._queue.put_nowait(("event", t_s, str(kind), str(detail)))
        except queue.Full:
            pass

    def stop(self, final_metadata: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._active:
                return None
            self._active = False
            session_dir = self._session_dir
            session_id = self._session_id
            duration_s = max(0.0, time.perf_counter() - self._t0)
            wt = self._writer_thread

        if wt is not None:
            try:
                self._queue.put(("stop",), timeout=1.0)
            except Exception:
                pass
            wt.join(timeout=8.0)

        if session_dir is None:
            return None

        if final_metadata:
            self._metadata.update(final_metadata)
        self._metadata["duration_s"] = round(duration_s, 3)
        self._metadata["num_samples"] = len(self._rows_numeric)
        self._metadata["num_frames"] = len(self._frames_index)
        self._metadata["events"] = _sanitize_for_json(self._events)

        # Save binary NPZ for ultra-fast Isaac Sim reconstruction
        self._save_npz(session_dir)

        # Save summary statistics into metadata
        summary = self._compute_summary_stats()
        self._metadata["summary"] = _sanitize_for_json(summary)

        # Write frames_index.json and metadata.json
        frames_idx_path = session_dir / "frames_index.json"
        frames_idx_path.write_text(
            json.dumps(_sanitize_for_json(self._frames_index), indent=2),
            encoding="utf-8",
        )
        meta_path = session_dir / "metadata.json"
        meta_path.write_text(
            json.dumps(_sanitize_for_json(self._metadata), indent=2),
            encoding="utf-8",
        )

        # Compile RealSense POV MP4 & summary chart image for progress report
        real_mp4 = compile_frames_to_mp4(
            frames_dir=session_dir / "frames",
            pattern="rgb_*.jpg",
            frame_times=[float(f["t_s"]) for f in self._frames_index],
            output_path=session_dir / "real_pov.mp4",
        )
        chart_png = export_telemetry_report_png(session_dir)

        return {
            "session_id": session_id,
            "session_dir": str(session_dir),
            "duration_s": round(duration_s, 2),
            "num_samples": len(self._rows_numeric),
            "num_frames": len(self._frames_index),
            "real_pov_mp4": str(real_mp4) if real_mp4 else None,
            "summary_chart_png": str(chart_png) if chart_png else None,
        }

    def _writer_loop(self) -> None:
        assert self._session_dir is not None
        csv_path = self._session_dir / "telemetry.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as csv_f:
            writer = csv.writer(csv_f)
            writer.writerow(TELEMETRY_CSV_HEADER)

            while True:
                item = self._queue.get()
                kind = item[0]
                if kind == "stop":
                    # Drain any remaining telemetry/frames before exiting
                    while not self._queue.empty():
                        rem = self._queue.get_nowait()
                        if rem[0] != "stop":
                            self._handle_write_item(rem, writer)
                    break
                self._handle_write_item(item, writer)
                if (self._sample_count % 25) == 0:
                    csv_f.flush()

    def _handle_write_item(self, item: Tuple[Any, ...], csv_writer: Any) -> None:
        kind = item[0]
        if kind == "telemetry":
            _, t_s, sample = item
            num_row = self._sample_to_numeric_row(t_s, sample)
            mode_s = str(sample.get("mode", ""))
            act_s = str(sample.get("action_state", ""))
            self._rows_numeric.append(num_row)
            self._rows_mode.append(mode_s)
            self._rows_action.append(act_s)
            self._sample_count = len(self._rows_numeric)
            csv_writer.writerow([_fmt_csv_float(v) for v in num_row] + [mode_s, act_s])
        elif kind == "frame":
            _, t_s, fidx, rgb_raw, state_meta = item
            if self._frames_dir is not None:
                fname = f"rgb_{fidx:06d}.jpg"
                fpath = self._frames_dir / fname
                bgr = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(fpath), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                entry = {"frame_idx": int(fidx), "t_s": round(float(t_s), 4), "rgb_file": f"frames/{fname}"}
                entry.update(state_meta)
                self._frames_index.append(entry)
        elif kind == "event":
            _, t_s, ev_kind, ev_detail = item
            self._events.append({"t_s": round(float(t_s), 4), "kind": ev_kind, "detail": ev_detail})

    @staticmethod
    def _sample_to_numeric_row(t_s: float, s: Dict[str, Any]) -> List[float]:
        qm = _pad_vec(s.get("q_meas"), 5)
        qc = _pad_vec(s.get("q_cmd"), 5)
        qdm = _pad_vec(s.get("qd_meas"), 5)
        qdc = _pad_vec(s.get("qd_cmd"), 5)
        em = _pad_vec(s.get("effort_meas"), 5)
        eg = _pad_vec(s.get("effort_grav"), 5)
        tcp = _pad_vec(s.get("tcp_pos"), 3)
        cp = _pad_vec(s.get("cube_pos"), 3)
        cq = _pad_vec(s.get("cube_quat_wxyz"), 4)
        crpy = _pad_vec(s.get("cube_rpy_deg"), 3)
        return (
            [float(t_s)]
            + qm + qc + qdm + qdc + em + eg + tcp
            + [
                _safe_float(s.get("gripper_cmd_rad")),
                _safe_float(s.get("gripper_real_pos_rad")),
                _safe_float(s.get("gripper_effort_nm")),
                _safe_float(s.get("downforce_n"), 0.0),
                _safe_float(s.get("bus_voltage_v")),
                _safe_float(s.get("max_temp_c")),
                _safe_float(s.get("loop_hz"), 0.0),
            ]
            + cp + cq + crpy
            + [
                _safe_float(s.get("cube_confidence"), 0.0),
                float(s.get("scanned_stickers", 0)),
                float(s.get("frame_idx", -1)),
            ]
        )

    def _save_npz(self, session_dir: Path) -> None:
        if not self._rows_numeric:
            return
        mat = np.asarray(self._rows_numeric, dtype=np.float64)
        # Numeric column mapping matches TELEMETRY_CSV_HEADER[:-2]
        np.savez_compressed(
            session_dir / "telemetry.npz",
            t_s=mat[:, 0],
            q_meas=mat[:, 1:6],
            q_cmd=mat[:, 6:11],
            qd_meas=mat[:, 11:16],
            qd_cmd=mat[:, 16:21],
            effort_meas=mat[:, 21:26],
            effort_grav=mat[:, 26:31],
            tcp_pos=mat[:, 31:34],
            gripper_cmd_rad=mat[:, 34],
            gripper_real_pos_rad=mat[:, 35],
            gripper_effort_nm=mat[:, 36],
            downforce_n=mat[:, 37],
            bus_voltage_v=mat[:, 38],
            max_temp_c=mat[:, 39],
            loop_hz=mat[:, 40],
            cube_pos=mat[:, 41:44],
            cube_quat_wxyz=mat[:, 44:48],
            cube_rpy_deg=mat[:, 48:51],
            cube_confidence=mat[:, 51],
            scanned_stickers=mat[:, 52].astype(np.int32),
            frame_idx=mat[:, 53].astype(np.int32),
            mode=np.asarray(self._rows_mode, dtype=object),
            action_state=np.asarray(self._rows_action, dtype=object),
        )

    def _compute_summary_stats(self) -> Dict[str, Any]:
        if not self._rows_numeric:
            return {}
        mat = np.asarray(self._rows_numeric, dtype=np.float64)
        q_meas = mat[:, 1:6]
        q_cmd = mat[:, 6:11]
        err_deg = np.degrees(np.abs(q_cmd - q_meas))
        effort = mat[:, 21:26]
        temps = mat[:, 39]
        volts = mat[:, 38]

        finite_eff = effort[np.isfinite(effort)]
        finite_temp = temps[np.isfinite(temps)]
        finite_volt = volts[np.isfinite(volts)]
        return {
            "rms_tracking_err_deg": float(np.sqrt(np.mean(err_deg ** 2))),
            "max_tracking_err_deg": float(np.max(err_deg)),
            "peak_abs_effort_nm": float(np.max(np.abs(finite_eff))) if finite_eff.size else None,
            "max_temp_c": float(np.max(finite_temp)) if finite_temp.size else None,
            "mean_bus_voltage_v": float(np.mean(finite_volt)) if finite_volt.size else None,
        }


def list_recordings(recordings_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return metadata summaries for all saved recordings sorted newest-first."""
    base = Path(recordings_dir) if recordings_dir else DEFAULT_RECORDINGS_DIR
    if not base.exists():
        return []
    out: List[Dict[str, Any]] = []
    for child in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        if not child.is_dir():
            continue
        meta_path = child / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        sim_frames_dir = child / "sim_frames"
        n_sim_frames = len(list(sim_frames_dir.glob("sim_*.jpg"))) if sim_frames_dir.exists() else 0
        out.append(
            {
                "session_id": child.name,
                "created_at_iso": meta.get("created_at_iso", ""),
                "duration_s": meta.get("duration_s", 0.0),
                "num_samples": meta.get("num_samples", 0),
                "num_frames": meta.get("num_frames", 0),
                "num_sim_frames": n_sim_frames,
                "has_sim_pov": n_sim_frames > 0,
                "has_real_pov_mp4": (child / "real_pov.mp4").exists(),
                "has_real_pov_webm": (child / "real_pov.webm").exists(),
                "has_transition_video": (child / "sim_to_real_transition.mp4").exists(),
                "has_transition_webm": (child / "sim_to_real_transition.webm").exists(),
                "has_summary_chart": (child / "telemetry_summary.png").exists(),
                "has_replay_metrics": (child / "replay_metrics.json").exists(),
                "mock_mode": bool(meta.get("mock_mode", False)),
                "summary": meta.get("summary", {}),
            }
        )
    return out


def load_recording(session_dir: Path) -> Dict[str, Any]:
    """Load `metadata.json`, `frames_index.json`, and `telemetry.npz` from a recording directory."""
    sdir = Path(session_dir)
    if not sdir.is_absolute():
        sdir = DEFAULT_RECORDINGS_DIR / sdir
    if not sdir.exists():
        raise FileNotFoundError(f"Recording directory not found: {sdir}")

    meta = json.loads((sdir / "metadata.json").read_text(encoding="utf-8"))
    frames_idx_p = sdir / "frames_index.json"
    frames_index = json.loads(frames_idx_p.read_text(encoding="utf-8")) if frames_idx_p.exists() else []

    telem: Dict[str, np.ndarray] = {}
    npz_p = sdir / "telemetry.npz"
    if npz_p.exists():
        with np.load(npz_p, allow_pickle=True) as data:
            for k in data.files:
                telem[k] = data[k]
    elif (sdir / "telemetry.csv").exists():
        telem = _load_telem_from_csv(sdir / "telemetry.csv")

    return {
        "session_dir": sdir,
        "metadata": meta,
        "frames_index": frames_index,
        "telemetry": telem,
    }


def _load_telem_from_csv(csv_path: Path) -> Dict[str, np.ndarray]:
    rows: List[List[float]] = []
    modes: List[str] = []
    acts: List[str] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _hdr = next(reader, None)
        for row in reader:
            if len(row) < 56:
                continue
            nums = [float(x) if x != "" else float("nan") for x in row[:54]]
            rows.append(nums)
            modes.append(row[54])
            acts.append(row[55])
    if not rows:
        return {}
    mat = np.asarray(rows, dtype=np.float64)
    return {
        "t_s": mat[:, 0],
        "q_meas": mat[:, 1:6],
        "q_cmd": mat[:, 6:11],
        "qd_meas": mat[:, 11:16],
        "qd_cmd": mat[:, 16:21],
        "effort_meas": mat[:, 21:26],
        "effort_grav": mat[:, 26:31],
        "tcp_pos": mat[:, 31:34],
        "gripper_cmd_rad": mat[:, 34],
        "gripper_real_pos_rad": mat[:, 35],
        "gripper_effort_nm": mat[:, 36],
        "downforce_n": mat[:, 37],
        "bus_voltage_v": mat[:, 38],
        "max_temp_c": mat[:, 39],
        "loop_hz": mat[:, 40],
        "cube_pos": mat[:, 41:44],
        "cube_quat_wxyz": mat[:, 44:48],
        "cube_rpy_deg": mat[:, 48:51],
        "cube_confidence": mat[:, 51],
        "scanned_stickers": mat[:, 52].astype(np.int32),
        "frame_idx": mat[:, 53].astype(np.int32),
        "mode": np.asarray(modes, dtype=object),
        "action_state": np.asarray(acts, dtype=object),
    }


def load_recording_as_telemetry_samples(session_dir: Path, max_points: int = 1200) -> Dict[str, Any]:
    """Convert a saved recording into the exact JSON format consumed by the UI Graphs panel."""
    rec = load_recording(session_dir)
    t_dict = rec["telemetry"]
    meta = rec["metadata"]
    if not t_dict or "t_s" not in t_dict or len(t_dict["t_s"]) == 0:
        return {"session_id": meta.get("session_id"), "samples": [], "events": meta.get("events", [])}

    n = len(t_dict["t_s"])
    step = max(1, n // max(1, int(max_points)))
    indices = list(range(0, n, step))
    if indices[-1] != n - 1:
        indices.append(n - 1)

    samples: List[Dict[str, Any]] = []
    for seq_i, idx in enumerate(indices):
        qm = t_dict["q_meas"][idx]
        qc = t_dict["q_cmd"][idx]
        err_deg = np.degrees(np.abs(qc - qm))
        samples.append(
            {
                "seq": seq_i + 1,
                "t_s": float(t_dict["t_s"][idx]),
                "q_meas": qm.tolist(),
                "q_cmd": qc.tolist(),
                "q_err_deg": err_deg.tolist(),
                "qd_meas": t_dict["qd_meas"][idx].tolist(),
                "qd_cmd": t_dict["qd_cmd"][idx].tolist(),
                "effort_meas": t_dict["effort_meas"][idx].tolist(),
                "effort_grav": t_dict["effort_grav"][idx].tolist(),
                "tcp_pos": t_dict["tcp_pos"][idx].tolist(),
                "gripper_cmd_rad": float(t_dict["gripper_cmd_rad"][idx]),
                "gripper_real_pos_rad": float(t_dict["gripper_real_pos_rad"][idx]),
                "gripper_effort_nm": float(t_dict["gripper_effort_nm"][idx]),
                "downforce_n": float(t_dict["downforce_n"][idx]),
                "bus_voltage_v": float(t_dict["bus_voltage_v"][idx]),
                "max_temp_c": float(t_dict["max_temp_c"][idx]),
                "loop_hz": float(t_dict["loop_hz"][idx]),
                "cube_pos": t_dict["cube_pos"][idx].tolist(),
                "cube_quat_wxyz": t_dict["cube_quat_wxyz"][idx].tolist(),
                "cube_rpy_deg": t_dict["cube_rpy_deg"][idx].tolist(),
                "cube_confidence": float(t_dict["cube_confidence"][idx]),
                "scanned_stickers": int(t_dict["scanned_stickers"][idx]),
                "frame_idx": int(t_dict["frame_idx"][idx]),
                "mode": str(t_dict["mode"][idx]) if "mode" in t_dict else "",
                "action_state": str(t_dict["action_state"][idx]) if "action_state" in t_dict else "",
            }
        )

    return _sanitize_for_json(
        {
            "session_id": meta.get("session_id"),
            "duration_s": meta.get("duration_s"),
            "events": meta.get("events", []),
            "samples": samples,
        }
    )


def delete_recording(session_dir: Path) -> bool:
    sdir = Path(session_dir)
    if not sdir.is_absolute():
        sdir = DEFAULT_RECORDINGS_DIR / sdir
    if sdir.exists() and sdir.is_dir() and sdir.parent.resolve() == DEFAULT_RECORDINGS_DIR.resolve():
        shutil.rmtree(sdir)
        return True
    return False


def _open_webm_writer(webm_path: Path, fps: float, size: Tuple[int, int]) -> Optional[cv2.VideoWriter]:
    """Open a Chrome-playable WebM VideoWriter (`VP80` / `VP90`)."""
    for cc in ("VP80", "VP90"):
        w = cv2.VideoWriter(str(webm_path), cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            return w
        w.release()
    return None


def transcode_mp4_to_webm(mp4_path: Path, webm_path: Optional[Path] = None) -> Optional[Path]:
    """Convert an existing `mp4v` MP4 file into a browser-playable `VP80` WebM file."""
    mp4_p = Path(mp4_path)
    if not mp4_p.exists():
        return None
    out_p = Path(webm_path) if webm_path else mp4_p.with_suffix(".webm")
    cap = cv2.VideoCapture(str(mp4_p))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if not math.isfinite(fps) or fps < 1.0:
        fps = 15.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer = _open_webm_writer(out_p, fps, (w, h))
    if writer is None:
        cap.release()
        return None
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    return out_p if out_p.exists() and out_p.stat().st_size > 0 else None


def compile_frames_to_mp4(
    frames_dir: Path,
    pattern: str,
    frame_times: Optional[Sequence[float]],
    output_path: Path,
    default_fps: float = 15.0,
) -> Optional[Path]:
    """Encode sequential image frames into an MP4 + browser-playable WebM video using OpenCV."""
    paths = sorted(Path(frames_dir).glob(pattern))
    if not paths:
        return None

    first = cv2.imread(str(paths[0]))
    if first is None:
        return None
    h, w = first.shape[:2]

    fps = float(default_fps)
    if frame_times and len(frame_times) >= 2:
        dt_tot = float(frame_times[-1]) - float(frame_times[0])
        if dt_tot > 0.2:
            fps = float(np.clip((len(frame_times) - 1) / dt_tot, 5.0, 60.0))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    webm_writer = _open_webm_writer(Path(output_path).with_suffix(".webm"), fps, (w, h))
    if not writer.isOpened() and webm_writer is None:
        return None
    try:
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h))
            if writer.isOpened():
                writer.write(img)
            if webm_writer is not None:
                webm_writer.write(img)
    finally:
        writer.release()
        if webm_writer is not None:
            webm_writer.release()
    return output_path


def export_telemetry_report_png(session_dir: Path, output_name: str = "telemetry_summary.png") -> Optional[Path]:
    """
    Render a clean 4-panel progress-report summary figure (`telemetry_summary.png`)
    from saved `telemetry.npz` using pure NumPy + OpenCV (zero matplotlib dependency).
    """
    rec = load_recording(session_dir)
    td = rec["telemetry"]
    meta = rec["metadata"]
    if not td or "t_s" not in td or len(td["t_s"]) < 2:
        return None

    t = td["t_s"]
    t_min, t_max = float(t[0]), max(float(t[-1]), float(t[0]) + 0.1)

    W, H = 1400, 900
    canvas = np.full((H, W, 3), (18, 22, 29), dtype=np.uint8)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (W, 58), (24, 30, 40), -1)
    cv2.line(canvas, (0, 58), (W, 58), (52, 62, 78), 1)
    title = f"HEBI A-2085-05G Telemetry Report  |  Session: {meta.get('session_id', 'Run')}  |  Duration: {t_max:.1f}s"
    cv2.putText(canvas, title, (24, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)

    colors_bgr = [
        (255, 166, 88),   # J1 blue-cyan
        (135, 231, 126),  # J2 green
        (41, 180, 240),   # J3 amber
        (114, 123, 255),  # J4 coral/red
        (247, 168, 210),  # J6 purple
    ]
    j_names = ["J1", "J2", "J3", "J4", "J6"]

    def draw_panel(px: int, py: int, pw: int, ph: int, heading: str, series_list: List[Tuple[str, np.ndarray, Tuple[int, int, int], bool]], y_unit: str):
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (22, 27, 34), -1)
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (46, 54, 66), 1)
        cv2.putText(canvas, heading, (px + 14, py + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (88, 166, 255), 1, cv2.LINE_AA)

        gx0, gy0 = px + 60, py + 42
        gx1, gy1 = px + pw - 18, py + ph - 32
        gw, gh = gx1 - gx0, gy1 - gy0

        vals = [arr[np.isfinite(arr)] for _, arr, _, _ in series_list if arr.size > 0]
        vals = [v for v in vals if v.size > 0]
        if vals:
            vmin = float(min(np.min(v) for v in vals))
            vmax = float(max(np.max(v) for v in vals))
        else:
            vmin, vmax = -1.0, 1.0
        if abs(vmax - vmin) < 1e-4:
            vmin -= 0.5
            vmax += 0.5
        pad = 0.08 * (vmax - vmin)
        vmin -= pad
        vmax += pad

        # Grid lines
        for k in range(5):
            yy = int(round(gy0 + k * gh / 4.0))
            cv2.line(canvas, (gx0, yy), (gx1, yy), (35, 42, 52), 1)
            yv = vmax - k * (vmax - vmin) / 4.0
            cv2.putText(canvas, f"{yv:.1f}", (px + 8, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 155, 168), 1, cv2.LINE_AA)
        cv2.putText(canvas, y_unit, (px + 8, py + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (145, 155, 168), 1, cv2.LINE_AA)

        # Time axis ticks
        for k in range(5):
            xx = int(round(gx0 + k * gw / 4.0))
            cv2.line(canvas, (xx, gy0), (xx, gy1), (32, 38, 48), 1)
            tv = t_min + k * (t_max - t_min) / 4.0
            cv2.putText(canvas, f"{tv:.1f}s", (xx - 12, gy1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 155, 168), 1, cv2.LINE_AA)

        # Plot lines
        for label, arr, col, dashed in series_list:
            pts = []
            for ti, yi in zip(t, arr):
                if not math.isfinite(float(yi)):
                    if len(pts) >= 2:
                        cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
                    pts = []
                    continue
                x_px = int(round(gx0 + ((float(ti) - t_min) / (t_max - t_min)) * gw))
                y_px = int(round(gy1 - ((float(yi) - vmin) / (vmax - vmin)) * gh))
                pts.append((x_px, int(np.clip(y_px, gy0, gy1))))
            if len(pts) >= 2:
                if dashed:
                    for p_i in range(0, len(pts) - 1, 2):
                        cv2.line(canvas, pts[p_i], pts[p_i + 1], col, 1, cv2.LINE_AA)
                else:
                    cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

        # Legend
        lx = px + pw - 16 - 68 * min(len(series_list), 6)
        for idx_s, (label, _, col, dashed) in enumerate(series_list[:6]):
            x_cur = max(px + 250, lx + idx_s * 68)
            if x_cur + 55 > px + pw:
                break
            cv2.line(canvas, (x_cur, py + 19), (x_cur + 14, py + 19), col, 2 if not dashed else 1, cv2.LINE_AA)
            cv2.putText(canvas, label, (x_cur + 18, py + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (205, 212, 222), 1, cv2.LINE_AA)

    # Panel 1: Joint Positions [deg]
    q_meas_deg = np.degrees(td["q_meas"])
    q_cmd_deg = np.degrees(td["q_cmd"])
    s_pos = [(j_names[i], q_meas_deg[:, i], colors_bgr[i], False) for i in range(5)]
    draw_panel(20, 74, 670, 388, "1. Arm Joint Angles (Measured)", s_pos, "deg")

    # Panel 2: Tracking Error & Joint Efforts
    eff = td["effort_meas"]
    if np.any(np.isfinite(eff)):
        s_eff = [(j_names[i], eff[:, i], colors_bgr[i], False) for i in range(5)]
        draw_panel(710, 74, 670, 388, "2. Actuator Joint Torques / Efforts", s_eff, "Nm")
    else:
        err_deg = np.degrees(np.abs(td["q_cmd"] - td["q_meas"]))
        s_err = [(j_names[i], err_deg[:, i], colors_bgr[i], False) for i in range(5)]
        draw_panel(710, 74, 670, 388, "2. Joint Tracking Error |cmd - meas|", s_err, "deg")

    # Panel 3: End-Effector TCP XYZ [mm] + Gripper
    tcp_mm = td["tcp_pos"] * 1000.0
    s_tcp = [
        ("X", tcp_mm[:, 0], (114, 123, 255), False),
        ("Y", tcp_mm[:, 1], (135, 231, 126), False),
        ("Z", tcp_mm[:, 2], (255, 166, 88), False),
    ]
    draw_panel(20, 480, 670, 396, "3. End-Effector TCP Cartesian Position", s_tcp, "mm")

    # Panel 4: Cube 6D Vision Position [mm] & Confidence
    c_mm = td["cube_pos"] * 1000.0
    s_cube = [
        ("CubeX", c_mm[:, 0], (114, 123, 255), False),
        ("CubeY", c_mm[:, 1], (135, 231, 126), False),
        ("CubeZ", c_mm[:, 2], (255, 166, 88), False),
        ("Err", np.degrees(np.max(np.abs(td["q_cmd"] - td["q_meas"]), axis=1)), (41, 180, 240), True),
    ]
    draw_panel(710, 480, 670, 396, "4. Vision 6D Cube Position & Max Joint Error", s_cube, "mm/deg")

    out_path = Path(rec["session_dir"]) / output_name
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _draw_glow_line(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    core_color: Tuple[int, int, int] = (255, 250, 220),
    glow_color: Tuple[int, int, int] = (255, 180, 40),
) -> None:
    overlay = frame.copy()
    cv2.line(overlay, pt1, pt2, glow_color, 10, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0.0, frame)
    cv2.line(frame, pt1, pt2, glow_color, 4, cv2.LINE_AA)
    cv2.line(frame, pt1, pt2, core_color, 2, cv2.LINE_AA)


def _draw_badge(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    accent_bgr: Tuple[int, int, int],
    align_right: bool = False,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    pad_x, pad_y = 12, 8
    bw = tw + pad_x * 2 + 14
    bh = th + pad_y * 2
    bx = (x - bw) if align_right else x
    by = y
    overlay = img.copy()
    cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (14, 18, 24), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0.0, img)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), accent_bgr, 1, cv2.LINE_AA)
    cv2.circle(img, (bx + 12, by + bh // 2), 4, accent_bgr, -1, cv2.LINE_AA)
    cv2.putText(img, text, (bx + 22, by + bh - pad_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 250), 2, cv2.LINE_AA)


def _smoothstep(u: float) -> float:
    u = min(max(float(u), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def render_transition_video(
    session_dir: Path,
    style: str = "showcase",
    fps: Optional[float] = None,
    show_hud: bool = True,
    output_name: str = "sim_to_real_transition.mp4",
) -> Optional[Path]:
    """
    Composite a seamless HD transition video between NVIDIA Isaac Sim and the Real World
    from the exact Intel RealSense D435i camera POV.

    Requires `frames/rgb_*.jpg` (real camera) and `sim_frames/sim_*.jpg` (Isaac Sim replay)
    inside `session_dir`. Produces a 1280x720 16:9 HD MP4 (960x720 exact 4:3 POV + 320x720
    live sensor & state telemetry sidebar when `show_hud=True`).
    """
    rec = load_recording(session_dir)
    sdir: Path = rec["session_dir"]
    frames_index: List[Dict[str, Any]] = rec["frames_index"]
    td = rec["telemetry"]
    meta = rec["metadata"]

    if not frames_index:
        raise RuntimeError(f"No recorded camera frames found in {sdir}")

    sim_dir = sdir / "sim_frames"
    if not sim_dir.exists():
        raise RuntimeError(f"No Isaac Sim rendered POV frames found in {sim_dir}. Run Isaac Sim replay first.")

    paired: List[Tuple[Dict[str, Any], Path, Path]] = []
    for entry in frames_index:
        fidx = int(entry["frame_idx"])
        real_p = sdir / entry["rgb_file"]
        sim_p = sim_dir / f"sim_{fidx:06d}.jpg"
        if real_p.exists() and sim_p.exists():
            paired.append((entry, real_p, sim_p))

    if not paired:
        raise RuntimeError(f"Could not find matching real + sim frames in {sdir}")

    t_frames = np.asarray([float(p[0]["t_s"]) for p in paired], dtype=np.float64)
    if fps is None:
        dt_tot = float(t_frames[-1] - t_frames[0]) if len(t_frames) >= 2 else 1.0
        out_fps = float(np.clip((len(t_frames) - 1) / max(dt_tot, 0.2), 10.0, 60.0))
    else:
        out_fps = float(fps)

    # Load optional replay comparison metrics
    replay_metrics: Dict[str, Any] = {}
    rm_path = sdir / "replay_metrics.json"
    if rm_path.exists():
        try:
            replay_metrics = json.loads(rm_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    pov_w, pov_h = 960, 720
    side_w = 320 if show_hud else 0
    out_w, out_h = pov_w + side_w, pov_h

    out_path = sdir / output_name
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
    webm_writer = _open_webm_writer(out_path.with_suffix(".webm"), out_fps, (out_w, out_h))
    if not writer.isOpened() and webm_writer is None:
        raise RuntimeError(f"Failed to open VideoWriter at {out_path}")

    t_telem = td.get("t_s", np.array([], dtype=np.float64))
    has_telem = len(t_telem) > 0
    yy_grid, xx_grid = np.mgrid[0:pov_h, 0:pov_w]

    # Pre-normalize history arrays for HUD sparklines
    hist_err_deg: List[float] = []
    hist_eff_j2: List[float] = []
    style_norm = str(style or "showcase").strip().lower()

    try:
        total_n = len(paired)
        for k, (entry, real_p, sim_p) in enumerate(paired):
            real_img = cv2.imread(str(real_p))
            sim_img = cv2.imread(str(sim_p))
            if real_img is None or sim_img is None:
                continue
            if real_img.shape[:2] != (pov_h, pov_w):
                real_img = cv2.resize(real_img, (pov_w, pov_h), interpolation=cv2.INTER_CUBIC)
            if sim_img.shape[:2] != (pov_h, pov_w):
                sim_img = cv2.resize(sim_img, (pov_w, pov_h), interpolation=cv2.INTER_CUBIC)

            u = k / max(1, total_n - 1)
            t_cur = float(entry["t_s"])
            frame_pov = sim_img.copy()
            sim_vis_label = "ISAAC SIM 6.2 | DIGITAL TWIN"
            real_vis_label = "REAL WORLD | HEBI + D435i"
            show_sim_badge = False
            show_real_badge = False

            if style_norm == "crossfade":
                alpha = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
                frame_pov = cv2.addWeighted(sim_img, 1.0 - alpha, real_img, alpha, 0.0)
                if alpha < 0.75:
                    show_sim_badge = True
                if alpha > 0.25:
                    show_real_badge = True
            elif style_norm == "split":
                split_x = int(round(pov_w * (0.5 + 0.36 * math.sin(2.0 * math.pi * u))))
                frame_pov[:, split_x:] = real_img[:, split_x:]
                _draw_glow_line(frame_pov, (split_x, 0), (split_x, pov_h))
                show_sim_badge = split_x > 160
                show_real_badge = (pov_w - split_x) > 160
            elif style_norm == "wipe":
                pos_u = _smoothstep(u * 2.0) if u < 0.5 else _smoothstep((1.0 - u) * 2.0)
                split_x = int(round(pov_w * pos_u))
                frame_pov[:, :split_x] = real_img[:, :split_x]
                if 3 < split_x < pov_w - 3:
                    _draw_glow_line(frame_pov, (split_x, 0), (split_x, pov_h))
                show_real_badge = split_x > 180
                show_sim_badge = (pov_w - split_x) > 180
            elif style_norm == "diagonal":
                c_val = (u * 1.4 - 0.2) * (pov_w + pov_h)
                mask = (xx_grid + yy_grid) < c_val
                frame_pov[mask] = real_img[mask]
                # Draw glowing diagonal edge
                p1 = (int(np.clip(c_val, 0, pov_w)), int(np.clip(c_val - pov_w, 0, pov_h)))
                p2 = (int(np.clip(c_val - pov_h, 0, pov_w)), int(np.clip(c_val, 0, pov_h)))
                if 10 < c_val < (pov_w + pov_h - 10):
                    _draw_glow_line(frame_pov, p1, p2)
                show_real_badge = c_val > 260
                show_sim_badge = c_val < (pov_w + pov_h - 260)
            else:
                # "showcase" progress-report hero sequence
                if u < 0.14:
                    frame_pov = sim_img.copy()
                    show_sim_badge = True
                elif u < 0.32:
                    s = _smoothstep((u - 0.14) / 0.18)
                    sx = int(round(pov_w * s))
                    frame_pov[:, :sx] = real_img[:, :sx]
                    if 4 < sx < pov_w - 4:
                        _draw_glow_line(frame_pov, (sx, 0), (sx, pov_h))
                    show_real_badge = sx > 180
                    show_sim_badge = (pov_w - sx) > 180
                elif u < 0.45:
                    frame_pov = real_img.copy()
                    show_real_badge = True
                elif u < 0.68:
                    # Smooth diagonal hold around 50/50 split so Sim & Real alignment is crystal clear
                    sub = (u - 0.45) / 0.23
                    if sub < 0.35:
                        diag_frac = 0.52 * _smoothstep(sub / 0.35)
                    elif sub < 0.65:
                        diag_frac = 0.52
                    else:
                        diag_frac = 0.52 + 0.48 * _smoothstep((sub - 0.65) / 0.35)
                    c_val = diag_frac * (pov_w + pov_h)
                    mask = (xx_grid + yy_grid) < c_val
                    # Sim on top-left, Real on bottom-right during split showcase
                    frame_pov = real_img.copy()
                    frame_pov[mask] = sim_img[mask]
                    x_top = int(round(c_val))
                    y_left = int(round(c_val))
                    pts = []
                    if 0 <= x_top <= pov_w:
                        pts.append((x_top, 0))
                    else:
                        pts.append((pov_w, int(round(c_val - pov_w))))
                    if 0 <= y_left <= pov_h:
                        pts.append((0, y_left))
                    else:
                        pts.append((int(round(c_val - pov_h)), pov_h))
                    if 10 < c_val < (pov_w + pov_h - 10):
                        _draw_glow_line(frame_pov, pts[0], pts[1])
                    show_sim_badge = diag_frac > 0.18
                    show_real_badge = diag_frac < 0.85
                elif u < 0.86:
                    # Circular spotlight iris reveal of Real World over Isaac Sim
                    sub = (u - 0.68) / 0.18
                    rad = _smoothstep(sub) * math.hypot(pov_w * 0.5, pov_h * 0.5) * 1.05
                    cx_i, cy_i = pov_w // 2, pov_h // 2
                    dist_map = np.hypot(xx_grid - cx_i, yy_grid - cy_i)
                    mask = dist_map <= rad
                    frame_pov = sim_img.copy()
                    frame_pov[mask] = real_img[mask]
                    r_int = int(round(rad))
                    if 8 < r_int < int(math.hypot(pov_w * 0.5, pov_h * 0.5)):
                        cv2.circle(frame_pov, (cx_i, cy_i), r_int, (255, 180, 40), 5, cv2.LINE_AA)
                        cv2.circle(frame_pov, (cx_i, cy_i), r_int, (255, 250, 220), 2, cv2.LINE_AA)
                    show_sim_badge = True
                    show_real_badge = sub > 0.25
                else:
                    # Gentle crossfade ending cleanly on Real World
                    alpha = _smoothstep((u - 0.86) / 0.14)
                    frame_pov = cv2.addWeighted(real_img, 0.5 + 0.5 * alpha, sim_img, 0.5 - 0.5 * alpha, 0.0)
                    show_real_badge = True
                    show_sim_badge = alpha < 0.7

            if show_hud:
                if show_sim_badge:
                    _draw_badge(frame_pov, sim_vis_label, 16, 16, (255, 180, 40), align_right=False)
                if show_real_badge:
                    _draw_badge(frame_pov, real_vis_label, pov_w - 16, 16, (100, 235, 125), align_right=True)

                # Lookup nearest telemetry row
                sidebar = np.full((pov_h, side_w, 3), (15, 19, 25), dtype=np.uint8)
                cv2.line(sidebar, (0, 0), (0, pov_h), (48, 56, 70), 2)

                cv2.putText(sidebar, "REALSENSE D435i POV", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (88, 166, 255), 2, cv2.LINE_AA)
                cv2.putText(sidebar, f"t = {t_cur:6.2f} s   frame #{k:04d}", (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 204), 1, cv2.LINE_AA)
                cv2.line(sidebar, (16, 66), (side_w - 16, 66), (40, 48, 60), 1)

                if has_telem:
                    ti = int(np.searchsorted(t_telem, t_cur))
                    ti = min(max(ti, 0), len(t_telem) - 1)
                    qm = td["q_meas"][ti]
                    qc = td["q_cmd"][ti]
                    eff = td["effort_meas"][ti]
                    tcp = td["tcp_pos"][ti]
                    cpos = td["cube_pos"][ti]
                    act_s = str(td["action_state"][ti]) if "action_state" in td else ""
                    err_max = float(np.max(np.degrees(np.abs(qc - qm))))
                    hist_err_deg.append(err_max)
                    j2_eff = float(eff[1]) if math.isfinite(float(eff[1])) else 0.0
                    hist_eff_j2.append(j2_eff)

                    cv2.putText(sidebar, f"State: {act_s[:26]}", (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (126, 231, 135), 1, cv2.LINE_AA)
                    cv2.putText(sidebar, f"Max Track Err: {err_max:5.2f} deg", (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 200, 90), 1, cv2.LINE_AA)
                    cv2.putText(sidebar, f"TCP [mm]: [{tcp[0]*1000:+.0f}, {tcp[1]*1000:+.0f}, {tcp[2]*1000:+.0f}]", (16, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 218, 228), 1, cv2.LINE_AA)
                    if np.all(np.isfinite(cpos)):
                        cv2.putText(sidebar, f"Cube[mm]: [{cpos[0]*1000:+.0f}, {cpos[1]*1000:+.0f}, {cpos[2]*1000:+.0f}]", (16, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 218, 228), 1, cv2.LINE_AA)

                    # Joint Angle Bar Gauges
                    cv2.putText(sidebar, "JOINT ANGLES [deg] (Meas | Cmd)", (16, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (88, 166, 255), 1, cv2.LINE_AA)
                    j_lbls = ["J1", "J2", "J3", "J4", "J6"]
                    j_cols = [(255, 166, 88), (135, 231, 126), (41, 180, 240), (114, 123, 255), (247, 168, 210)]
                    for ji in range(5):
                        by = 202 + ji * 30
                        qm_d = float(math.degrees(qm[ji]))
                        qc_d = float(math.degrees(qc[ji]))
                        cv2.putText(sidebar, f"{j_lbls[ji]} {qm_d:+5.1f}", (16, by + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 225, 235), 1, cv2.LINE_AA)
                        bx0, bx1 = 104, side_w - 18
                        cv2.rectangle(sidebar, (bx0, by + 3), (bx1, by + 15), (32, 38, 48), -1)
                        mid_x = (bx0 + bx1) // 2
                        cv2.line(sidebar, (mid_x, by + 1), (mid_x, by + 17), (70, 80, 95), 1)
                        val_x = int(np.clip(mid_x + (qm_d / 180.0) * (bx1 - bx0) * 0.5, bx0, bx1))
                        cmd_x = int(np.clip(mid_x + (qc_d / 180.0) * (bx1 - bx0) * 0.5, bx0, bx1))
                        cv2.rectangle(sidebar, (min(mid_x, val_x), by + 4), (max(mid_x, val_x), by + 14), j_cols[ji], -1)
                        cv2.line(sidebar, (cmd_x, by + 1), (cmd_x, by + 17), (255, 255, 255), 2)

                    # Rolling Tracking Error Sparkline
                    sx0, sy0, sx1, sy1 = 16, 376, side_w - 16, 476
                    cv2.putText(sidebar, "TRACKING ERROR [deg]", (16, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (88, 166, 255), 1, cv2.LINE_AA)
                    cv2.rectangle(sidebar, (sx0, sy0), (sx1, sy1), (22, 27, 34), -1)
                    cv2.rectangle(sidebar, (sx0, sy0), (sx1, sy1), (45, 54, 68), 1)
                    tail_err = hist_err_deg[-120:]
                    if len(tail_err) >= 2:
                        emax = max(2.0, max(tail_err) * 1.15)
                        pts_e = [
                            (
                                int(round(sx0 + i * (sx1 - sx0) / max(1, len(tail_err) - 1))),
                                int(round(sy1 - (v / emax) * (sy1 - sy0 - 6) - 3)),
                            )
                            for i, v in enumerate(tail_err)
                        ]
                        cv2.polylines(sidebar, [np.asarray(pts_e, dtype=np.int32)], False, (41, 180, 240), 2, cv2.LINE_AA)

                    # Rolling J2 Shoulder Effort Sparkline
                    ex0, ey0, ex1, ey1 = 16, 514, side_w - 16, 614
                    cv2.putText(sidebar, "J2 SHOULDER TORQUE [Nm]", (16, 506), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (88, 166, 255), 1, cv2.LINE_AA)
                    cv2.rectangle(sidebar, (ex0, ey0), (ex1, ey1), (22, 27, 34), -1)
                    cv2.rectangle(sidebar, (ex0, ey0), (ex1, ey1), (45, 54, 68), 1)
                    tail_eff = hist_eff_j2[-120:]
                    if len(tail_eff) >= 2:
                        lo_e = min(-5.0, min(tail_eff) - 1.0)
                        hi_e = max(12.0, max(tail_eff) + 1.0)
                        pts_t = [
                            (
                                int(round(ex0 + i * (ex1 - ex0) / max(1, len(tail_eff) - 1))),
                                int(round(ey1 - ((v - lo_e) / max(hi_e - lo_e, 1e-3)) * (ey1 - ey0 - 6) - 3)),
                            )
                            for i, v in enumerate(tail_eff)
                        ]
                        cv2.polylines(sidebar, [np.asarray(pts_t, dtype=np.int32)], False, (135, 231, 126), 2, cv2.LINE_AA)

                # Sim vs Real Summary Footer
                cv2.line(sidebar, (16, 632), (side_w - 16, 632), (40, 48, 60), 1)
                if replay_metrics:
                    j_rmse = replay_metrics.get("sim_vs_real_joint_rmse_deg")
                    tcp_mm_e = replay_metrics.get("sim_vs_real_tcp_rmse_mm")
                    rmode = replay_metrics.get("replay_mode", "measured")
                    cv2.putText(sidebar, f"Isaac Sim Replay ({rmode})", (16, 654), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 180, 40), 1, cv2.LINE_AA)
                    if j_rmse is not None:
                        cv2.putText(sidebar, f"Sim-Real Joint RMSE: {j_rmse:.2f} deg", (16, 676), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (220, 225, 235), 1, cv2.LINE_AA)
                    if tcp_mm_e is not None:
                        cv2.putText(sidebar, f"Sim-Real TCP RMSE:   {tcp_mm_e:.1f} mm", (16, 698), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (220, 225, 235), 1, cv2.LINE_AA)
                else:
                    cv2.putText(sidebar, "HEBI A-2085-05G Sim2Real", (16, 668), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 225), 1, cv2.LINE_AA)

                combined = np.hstack([frame_pov, sidebar])
                if writer.isOpened():
                    writer.write(combined)
                if webm_writer is not None:
                    webm_writer.write(combined)
            else:
                if writer.isOpened():
                    writer.write(frame_pov)
                if webm_writer is not None:
                    webm_writer.write(frame_pov)
    finally:
        writer.release()
        if webm_writer is not None:
            webm_writer.release()

    return out_path
