#!/usr/bin/env python3
"""
Lightweight Localhost-Only Live RGB + Colorized Depth Web Viewer (`scripts/live_camera_web_viewer.py`).

Connects as a read-only WebSocket client to `ws://127.0.0.1:8765` (`robot_agent.py`)
and serves a live side-by-side RGB + Depth MJPEG dashboard strictly on `http://127.0.0.1:8766`
so Ubuntu can display a live RealSense window without conflicting with Windows Isaac Sim 6.2.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))

from hebi_isaac.remote_protocol import decode_rgbd_frame

try:
    from websockets.asyncio.client import connect as ws_connect
except ImportError:  # pragma: no cover
    from websockets import connect as ws_connect


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>HEBI RealSense D435i Live Monitor (Ubuntu)</title>
<style>
  body { margin: 0; padding: 14px; background: #0f1117; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif; }
  .hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; border-bottom: 1px solid #262c36; padding-bottom: 8px; }
  .title { font-size: 16px; font-weight: 600; color: #58a6ff; }
  .pill { font-size: 13px; font-family: monospace; background: #161b22; border: 1px solid #30363d; padding: 4px 10px; border-radius: 6px; color: #7ee787; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }
  .card h3 { margin: 0; padding: 7px 12px; font-size: 13px; color: #c9d1d9; border-bottom: 1px solid #262c36; }
  .card img { width: 100%; height: auto; display: block; background: #000; }
</style>
</head>
<body>
  <div class="hdr">
    <div class="title">Intel RealSense D435i — Live Ubuntu Feed (Shared with Windows Isaac Sim)</div>
    <div id="status" class="pill">Connecting...</div>
  </div>
  <div class="grid">
    <div class="card">
      <h3>RGB Camera (640 &times; 480)</h3>
      <img src="/rgb.mjpg" alt="Live RGB" />
    </div>
    <div class="card">
      <h3>Aligned Depth Map (0.15 m &ndash; 1.50 m)</h3>
      <img src="/depth.mjpg" alt="Live Depth" />
    </div>
  </div>
  <script>
    async function poll() {
      try {
        const r = await fetch('/status.json');
        const s = await r.json();
        document.getElementById('status').textContent =
          `Frame #${s.frame_id} | ${s.fps.toFixed(1)} FPS | Center Depth: ${s.center_depth_m.toFixed(3)} m | Mode: ${s.mode}`;
      } catch (e) {}
    }
    setInterval(poll, 500);
    poll();
  </script>
</body>
</html>
"""


class LiveState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.rgb_jpg: Optional[bytes] = None
        self.depth_jpg: Optional[bytes] = None
        self.frame_id: int = 0
        self.fps: float = 0.0
        self.center_depth_m: float = 0.0
        self.mode: str = "SIM_ONLY"
        self.last_t: float = 0.0


STATE = LiveState()


async def ws_reader(ws_uri: str) -> None:
    while True:
        try:
            async with ws_connect(ws_uri, max_size=16 * 1024 * 1024) as ws:
                async for msg in ws:
                    if isinstance(msg, str):
                        try:
                            data = json.loads(msg)
                            if data.get("type") == "telemetry":
                                with STATE.lock:
                                    STATE.mode = str(data.get("mode", STATE.mode))
                        except Exception:
                            pass
                        continue

                    frame = decode_rgbd_frame(msg)
                    now = time.perf_counter()
                    h, w = frame.depth_m.shape
                    center_d = float(frame.depth_m[h // 2, w // 2])

                    # Annotate RGB with subtle center crosshair + depth reading
                    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                    cx, cy = w // 2, h // 2
                    cv2.drawMarker(bgr, (cx, cy), (80, 255, 120), cv2.MARKER_CROSS, 18, 2)
                    cv2.putText(
                        bgr,
                        f"Center: {center_d:.3f} m",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (80, 255, 120),
                        2,
                        cv2.LINE_AA,
                    )
                    ok1, rgb_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

                    # Colorize depth [0.15 m .. 1.50 m] using TURBO colormap
                    d_norm = np.clip((frame.depth_m - 0.15) / (1.50 - 0.15), 0.0, 1.0)
                    d_u8 = (d_norm * 255.0).astype(np.uint8)
                    d_col = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                    d_col[frame.depth_m <= 0.0] = (15, 15, 20)
                    ok2, depth_buf = cv2.imencode(".jpg", d_col, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

                    with STATE.lock:
                        if STATE.last_t > 0.0:
                            inst_fps = 1.0 / max(now - STATE.last_t, 1e-3)
                            STATE.fps = 0.8 * STATE.fps + 0.2 * inst_fps if STATE.fps > 0 else inst_fps
                        STATE.last_t = now
                        STATE.frame_id = frame.frame_id
                        STATE.center_depth_m = center_d
                        if ok1:
                            STATE.rgb_jpg = rgb_buf.tobytes()
                        if ok2:
                            STATE.depth_jpg = depth_buf.tobytes()
        except Exception:
            await asyncio.sleep(0.5)


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _stream_mjpeg(self, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        last_sent_id = -1
        try:
            while True:
                with STATE.lock:
                    fid = STATE.frame_id
                    jpg = STATE.rgb_jpg if kind == "rgb" else STATE.depth_jpg
                if jpg is not None and fid != last_sent_id:
                    last_sent_id = fid
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                else:
                    time.sleep(0.03)
        except Exception:
            return

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/rgb.mjpg"):
            self._stream_mjpeg("rgb")
        elif self.path.startswith("/depth.mjpg"):
            self._stream_mjpeg("depth")
        elif self.path.startswith("/status.json"):
            with STATE.lock:
                payload = json.dumps(
                    {
                        "frame_id": STATE.frame_id,
                        "fps": STATE.fps,
                        "center_depth_m": STATE.center_depth_m,
                        "mode": STATE.mode,
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()


def main() -> int:
    parser = argparse.ArgumentParser(description="Localhost-only RGB-D live web viewer")
    parser.add_argument("--ws-uri", type=str, default="ws://127.0.0.1:8765")
    parser.add_argument("--http-port", type=int, default=8766)
    args = parser.parse_args()

    t = threading.Thread(target=lambda: asyncio.run(ws_reader(args.ws_uri)), daemon=True)
    t.start()

    server = ThreadingHTTPServer(("127.0.0.1", int(args.http_port)), ViewerHandler)
    print(f"[Viewer] Live RGB+Depth viewer running at http://127.0.0.1:{args.http_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
