"""
Shared Lightweight WebSocket Protocol for Remote Sim-to-Real Bridge
(Windows Isaac Sim 6.2 PC <-> Ubuntu Laptop + HEBI A-2085-05G + RealSense D435).

Binary RGB-D frame layout (little-endian, 32-byte fixed header):
  - magic       : 4s  (b"RGBD")
  - frame_id    : Q   (uint64 monotonically increasing frame sequence)
  - timestamp   : d   (float64 UNIX timestamp from sender)
  - width       : H   (uint16 image width)
  - height      : H   (uint16 image height)
  - depth_scale : f   (float32 meters per uint16 depth count, default 0.001 m = 1 mm)
  - rgb_len     : I   (uint32 JPEG payload length in bytes)
  - depth_len   : I   (uint32 zlib-compressed uint16 depth payload length in bytes)
Followed by `rgb_bytes` (JPEG) + `depth_bytes` (zlib(uint16[H, W])).

Design goals:
- Zero Base64 overhead on images (~100-160 KB/frame vs ~1.54 MB raw).
- Preserves exact RGB channel ordering (OpenCV BGR <-> RGB handled symmetrically).
- Preserves 1 mm lossless depth precision matching native Intel RealSense D435 z16 output.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

DEFAULT_BRIDGE_PORT = 8765
RGBD_MAGIC = b"RGBD"
RGBD_HEADER_FMT = "<4sQdHHfII"
RGBD_HEADER_SIZE = struct.calcsize(RGBD_HEADER_FMT)  # 32 bytes


@dataclass
class DecodedRGBDFrame:
    frame_id: int
    timestamp: float
    width: int
    height: int
    rgb: np.ndarray       # (H, W, 3) uint8 in RGB order
    depth_m: np.ndarray   # (H, W) float32 in meters


def encode_rgbd_frame(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    frame_id: int,
    timestamp: float,
    jpeg_quality: int = 85,
    depth_scale: float = 0.001,
) -> bytes:
    """
    Compress an `(H, W, 3)` uint8 RGB image and `(H, W)` float32 depth map [m]
    into a compact binary WebSocket payload.
    """
    rgb_arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb_arr.shape}")
    if rgb_arr.shape[2] == 4:
        rgb_arr = rgb_arr[..., :3]

    h, w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    ok, jpg_buf = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 30, 98))],
    )
    if not ok:
        raise RuntimeError("Failed to JPEG-encode RGB frame.")
    rgb_bytes = jpg_buf.tobytes()

    depth_arr = np.asarray(depth_m, dtype=np.float32)
    if depth_arr.shape != (h, w):
        depth_arr = cv2.resize(depth_arr, (w, h), interpolation=cv2.INTER_NEAREST)
    clean_depth = np.where(np.isfinite(depth_arr) & (depth_arr > 0.0), depth_arr, 0.0)
    scale = float(depth_scale) if depth_scale > 0.0 else 0.001
    depth_u16 = np.round(np.clip(clean_depth / scale, 0.0, 65535.0)).astype(np.uint16)
    depth_bytes = zlib.compress(depth_u16.tobytes(), level=1)

    header = struct.pack(
        RGBD_HEADER_FMT,
        RGBD_MAGIC,
        int(frame_id),
        float(timestamp),
        w,
        h,
        scale,
        len(rgb_bytes),
        len(depth_bytes),
    )
    return header + rgb_bytes + depth_bytes


def decode_rgbd_frame(payload: bytes) -> DecodedRGBDFrame:
    """Decode a binary WebSocket RGB-D payload back into RGB uint8 and depth float32 [m]."""
    if len(payload) < RGBD_HEADER_SIZE:
        raise ValueError(f"RGBD payload too short: {len(payload)} bytes")

    magic, frame_id, timestamp, w, h, scale, rgb_len, depth_len = struct.unpack_from(
        RGBD_HEADER_FMT, payload, 0
    )
    if magic != RGBD_MAGIC:
        raise ValueError(f"Invalid RGBD magic header: {magic!r}")

    expected_len = RGBD_HEADER_SIZE + rgb_len + depth_len
    if len(payload) < expected_len:
        raise ValueError(f"Truncated RGBD payload: got {len(payload)}, expected {expected_len}")

    rgb_start = RGBD_HEADER_SIZE
    rgb_end = rgb_start + rgb_len
    depth_end = rgb_end + depth_len

    jpg_arr = np.frombuffer(payload, dtype=np.uint8, count=rgb_len, offset=rgb_start)
    bgr = cv2.imdecode(jpg_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to JPEG-decode RGB frame.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raw_depth = zlib.decompress(payload[rgb_end:depth_end])
    depth_u16 = np.frombuffer(raw_depth, dtype=np.uint16).reshape((h, w))
    depth_m = depth_u16.astype(np.float32) * float(scale)

    return DecodedRGBDFrame(
        frame_id=int(frame_id),
        timestamp=float(timestamp),
        width=int(w),
        height=int(h),
        rgb=rgb,
        depth_m=depth_m,
    )


def summarize_payload_bytes(payload: bytes) -> Tuple[int, int, int]:
    """Return `(total_bytes, rgb_bytes, depth_bytes)` for diagnostics."""
    if len(payload) < RGBD_HEADER_SIZE:
        return (len(payload), 0, 0)
    _, _, _, _, _, _, rgb_len, depth_len = struct.unpack_from(RGBD_HEADER_FMT, payload, 0)
    return (len(payload), int(rgb_len), int(depth_len))
