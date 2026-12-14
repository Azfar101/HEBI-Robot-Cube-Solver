#!/usr/bin/env python3
"""
Generate a printable, true-to-scale 50 mm DICT_4X4_50 ArUco calibration sheet (ID 0)
for single-shot RealSense D435 tabletop extrinsics calibration (`--calibrate-camera`).

Print at 100% scale ("Actual Size" — do NOT "Fit to Page"), measure the black marker square
with a ruler to verify it is 50 mm x 50 mm, and place it flat on the mat centered at
`[0.38 m, 0.00 m]` with the `+X (Forward)` arrow pointing away from the HEBI arm base and
`+Y (Left)` pointing to the robot's left.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def generate_aruco_sheet(
    output_path: Path,
    marker_id: int = 0,
    marker_mm: float = 50.0,
    dpi: int = 300,
) -> Path:
    mm_per_inch = 25.4
    marker_px = int(round((marker_mm / mm_per_inch) * dpi))
    margin_px = int(round((35.0 / mm_per_inch) * dpi))
    canvas_w = marker_px + 2 * margin_px
    canvas_h = marker_px + 2 * margin_px + int(round((25.0 / mm_per_inch) * dpi))

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), marker_px)
    else:
        marker_gray = cv2.aruco.drawMarker(aruco_dict, int(marker_id), marker_px)
    marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

    x0 = margin_px
    y0 = margin_px
    canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker_bgr

    # Draw subtle alignment crosshairs & robot world axes (+X up on sheet = forward, +Y left = left)
    cx = x0 + marker_px // 2
    cy = y0 + marker_px // 2
    # +X arrow (top of marker -> away from robot base)
    cv2.arrowedLine(canvas, (cx, y0 - 20), (cx, y0 - 150), (0, 0, 210), 6, tipLength=0.25)
    cv2.putText(canvas, "+X FORWARD (away from arm base)", (x0 - 110, y0 - 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 210), 3, cv2.LINE_AA)
    # +Y arrow (left of marker -> robot left)
    cv2.arrowedLine(canvas, (x0 - 20, cy), (x0 - 150, cy), (0, 150, 0), 6, tipLength=0.25)
    cv2.putText(canvas, "+Y LEFT", (x0 - 260, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 150, 0), 3, cv2.LINE_AA)

    footer_y = y0 + marker_px + 95
    cv2.putText(
        canvas,
        f"DICT_4X4_50 | ID={marker_id} | Print 100% Actual Size ({marker_mm:.0f} mm x {marker_mm:.0f} mm @ {dpi} DPI)",
        (45, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (20, 20, 20),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Place center at [X=0.38 m, Y=0.00 m] in front of HEBI A-2085-05G base.",
        (45, footer_y + 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate printable 50 mm ArUco calibration marker")
    parser.add_argument("--id", type=int, default=0, help="ArUco marker ID in DICT_4X4_50 (default: 0)")
    parser.add_argument("--size-mm", type=float, default=50.0, help="Black square side length in mm (default: 50.0)")
    parser.add_argument("--dpi", type=int, default=300, help="Print resolution DPI (default: 300)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "aruco_4x4_id0_50mm_300dpi.png",
        help="Output PNG path",
    )
    args = parser.parse_args()
    out = generate_aruco_sheet(args.out, marker_id=args.id, marker_mm=args.size_mm, dpi=args.dpi)
    print(f"[OK] Saved printable ArUco calibration sheet ({args.size_mm:.0f} mm @ {args.dpi} DPI): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
