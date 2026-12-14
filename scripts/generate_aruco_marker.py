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
import struct
import zlib
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def _write_png_with_dpi(path: Path, img_bgr: np.ndarray, dpi: int = 300) -> None:
    """Write PNG with an exact `pHYs` physical-pixel-density chunk so printers honor DPI."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG for {path}")
    raw = buf.tobytes()
    # Insert pHYs chunk right after PNG signature (8B) + IHDR chunk (25B)
    ppm = int(round(float(dpi) / 0.0254))
    phys_data = struct.pack(">IIB", ppm, ppm, 1)  # pixels per meter, unit=meter
    phys_crc = zlib.crc32(b"pHYs" + phys_data) & 0xFFFFFFFF
    phys_chunk = struct.pack(">I", len(phys_data)) + b"pHYs" + phys_data + struct.pack(">I", phys_crc)
    # Locate end of IHDR
    ihdr_len = struct.unpack(">I", raw[8:12])[0]
    pos = 8 + 12 + ihdr_len
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw[:pos] + phys_chunk + raw[pos:])


def _write_exact_scale_pdf(pdf_path: Path, img_bgr: np.ndarray, dpi: int = 300) -> None:
    """
    Write a self-contained single-page true-to-scale A4 PDF (zero extra dependencies)
    centering `img_bgr` at its exact physical millimeter size (`px * 72 / dpi` pt).
    """
    ok, jpg_buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG for PDF {pdf_path}")
    jpg = jpg_buf.tobytes()
    img_h, img_w = img_bgr.shape[:2]

    # A4 page in PDF points (1 pt = 1/72 in): 210 mm x 297 mm
    page_w_pt = 210.0 * 72.0 / 25.4
    page_h_pt = 297.0 * 72.0 / 25.4
    draw_w_pt = img_w * 72.0 / float(dpi)
    draw_h_pt = img_h * 72.0 / float(dpi)
    ox = (page_w_pt - draw_w_pt) * 0.5
    oy = (page_h_pt - draw_h_pt) * 0.5

    content = f"q {draw_w_pt:.4f} 0 0 {draw_h_pt:.4f} {ox:.4f} {oy:.4f} cm /Im0 Do Q\n".encode("ascii")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w_pt:.2f} {page_h_pt:.2f}] "
            f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ).encode("ascii"),
        (
            f"4 0 obj\n<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >>\nstream\n"
        ).encode("ascii")
        + jpg
        + b"\nendstream\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(content)} >>\nstream\n"
        ).encode("ascii")
        + content
        + b"endstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(bytes(pdf))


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

    _write_png_with_dpi(output_path, canvas, dpi=dpi)
    return output_path


def _make_aruco_bgr(marker_id: int, marker_px: int) -> np.ndarray:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), marker_px)
    else:
        marker_gray = cv2.aruco.drawMarker(aruco_dict, int(marker_id), marker_px)
    return cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int] = (140, 140, 140),
    thickness: int = 2,
    dash_px: int = 16,
) -> None:
    x0, y0 = pt1
    x1, y1 = pt2
    for x in range(x0, x1, dash_px * 2):
        cv2.line(img, (x, y0), (min(x + dash_px, x1), y0), color, thickness)
        cv2.line(img, (x, y1), (min(x + dash_px, x1), y1), color, thickness)
    for y in range(y0, y1, dash_px * 2):
        cv2.line(img, (x0, y), (x0, min(y + dash_px, y1)), color, thickness)
        cv2.line(img, (x1, y), (x1, min(y + dash_px, y1)), color, thickness)


def generate_cube_marker_sheet(
    output_path: Path,
    marker_id: int = 1,
    marker_mm: float = 35.0,
    cut_box_mm: float = 54.0,
    dpi: int = 300,
) -> Path:
    """
    Generate a printable true-to-scale Cube-Face ArUco marker (default ID 1, 35 mm black square
    centered inside a 54 mm x 54 mm dashed cut box so it fits a 57 mm Rubik's cube with full white quiet zone).
    """
    mm_per_inch = 25.4
    marker_px = int(round((marker_mm / mm_per_inch) * dpi))
    cut_px = int(round((cut_box_mm / mm_per_inch) * dpi))
    margin_px = int(round((22.0 / mm_per_inch) * dpi))
    footer_px = int(round((28.0 / mm_per_inch) * dpi))

    canvas_w = cut_px + 2 * margin_px
    canvas_h = cut_px + 2 * margin_px + footer_px
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    cx0 = margin_px
    cy0 = margin_px
    _draw_dashed_rect(canvas, (cx0, cy0), (cx0 + cut_px, cy0 + cut_px), color=(130, 130, 130), thickness=2)

    pad = (cut_px - marker_px) // 2
    mx0 = cx0 + pad
    my0 = cy0 + pad
    canvas[my0 : my0 + marker_px, mx0 : mx0 + marker_px] = _make_aruco_bgr(marker_id, marker_px)

    fy = cy0 + cut_px + 65
    cv2.putText(
        canvas,
        f"CUBE STICKER: DICT_4X4_50 | ID={marker_id} | {marker_mm:.0f} mm square ({cut_box_mm:.0f} mm cut box)",
        (35, fy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Print 100% Actual Size. Cut dashed square & tape flat onto one Rubik's cube face.",
        (35, fy + 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (70, 70, 70),
        2,
        cv2.LINE_AA,
    )
    _write_png_with_dpi(output_path, canvas, dpi=dpi)
    return output_path


def generate_combined_hand_eye_sheet(
    output_path: Path,
    cube_id: int = 1,
    cube_mm: float = 35.0,
    table_id: int = 0,
    table_mm: float = 50.0,
    dpi: int = 300,
) -> Path:
    """
    Generate ONE print-and-go 300 DPI calibration page containing BOTH:
      1. Cube-Face ArUco (ID 1, 35 mm inside 54 mm cut box) for Eye-to-Hand calibration
      2. Tabletop ArUco (ID 0, 50 mm) — lay flat ANYWHERE on the front table
      3. A 50 mm ruler scale check bar to verify 100% Actual Size printing.
    """
    mm_per_inch = 25.4
    px_per_mm = dpi / mm_per_inch

    # Fits comfortably inside both A4 (210x297 mm) and US Letter (215.9x279.4 mm) printable area
    canvas_w = int(round(180.0 * px_per_mm))
    canvas_h = int(round(230.0 * px_per_mm))
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    # Title
    cv2.putText(
        canvas,
        "HEBI Eye-to-Hand + Front Table Calibration Sheet (300 DPI - Print 100% Actual Size!)",
        (int(10 * px_per_mm), int(14 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (20, 20, 20),
        3,
        cv2.LINE_AA,
    )

    # 1. Left: Cube Sticker (ID 1, 35 mm inside 54 mm cut box)
    cut_px = int(round(54.0 * px_per_mm))
    cube_px = int(round(cube_mm * px_per_mm))
    cx0 = int(round(16 * px_per_mm))
    cy0 = int(round(34 * px_per_mm))
    cv2.putText(
        canvas,
        f"1) CUBE STICKER (ID {cube_id}, {cube_mm:.0f} mm)",
        (cx0, cy0 - int(6 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (0, 110, 0),
        2,
        cv2.LINE_AA,
    )
    _draw_dashed_rect(canvas, (cx0, cy0), (cx0 + cut_px, cy0 + cut_px), color=(110, 110, 110), thickness=3)
    pad = (cut_px - cube_px) // 2
    canvas[cy0 + pad : cy0 + pad + cube_px, cx0 + pad : cx0 + pad + cube_px] = _make_aruco_bgr(cube_id, cube_px)
    cv2.putText(
        canvas,
        "Cut along dashed 54 mm box",
        (cx0, cy0 + cut_px + int(8 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "& tape flat on 1 cube face.",
        (cx0, cy0 + cut_px + int(15 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )

    # 2. Right: Tabletop Marker (ID 0, 50 mm inside 74 mm quiet-zone box)
    t_box_px = int(round(74.0 * px_per_mm))
    table_px = int(round(table_mm * px_per_mm))
    tx0 = int(round(92 * px_per_mm))
    ty0 = int(round(34 * px_per_mm))
    cv2.putText(
        canvas,
        f"2) TABLE MARKER (ID {table_id}, {table_mm:.0f} mm)",
        (tx0, ty0 - int(6 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (160, 80, 0),
        2,
        cv2.LINE_AA,
    )
    _draw_dashed_rect(canvas, (tx0, ty0), (tx0 + t_box_px, ty0 + t_box_px), color=(110, 110, 110), thickness=3)
    tpad = (t_box_px - table_px) // 2
    canvas[ty0 + tpad : ty0 + tpad + table_px, tx0 + tpad : tx0 + tpad + table_px] = _make_aruco_bgr(table_id, table_px)
    cv2.putText(
        canvas,
        "Lay flat ANYWHERE on front table",
        (tx0, ty0 + t_box_px + int(8 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "(no tape-measure alignment needed!).",
        (tx0, ty0 + t_box_px + int(15 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )

    # 3. Bottom: 50 mm Scale Verification Ruler Bar + Quick Instructions
    ry = int(round(145 * px_per_mm))
    rx0 = int(round(16 * px_per_mm))
    rx1 = rx0 + int(round(50.0 * px_per_mm))
    cv2.line(canvas, (rx0, ry), (rx1, ry), (0, 0, 0), 5)
    cv2.line(canvas, (rx0, ry - 25), (rx0, ry + 25), (0, 0, 0), 5)
    cv2.line(canvas, (rx1, ry - 25), (rx1, ry + 25), (0, 0, 0), 5)
    cv2.putText(
        canvas,
        "SCALE CHECK: Measure this bar -> must equal EXACTLY 50.0 mm!",
        (rx1 + int(6 * px_per_mm), ry + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (0, 0, 190),
        2,
        cv2.LINE_AA,
    )

    notes = [
        "QUICK CALIBRATION STEPS (Control Center http://127.0.0.1:8766):",
        "  Step 1: Tape ID 1 (35 mm) onto 1 face of the Rubik's cube & clamp cube in gripper.",
        "  Step 2: Click 'Start Eye-to-Hand (Teach + Hold Cube)' -> move arm by hand through ~12",
        "          varied angles (tilt, twist wrist, shift X/Y/Z); pause 0.5 s at each pose.",
        "  Step 3: Click 'Solve Camera Pose' -> verify green EXCELLENT/GOOD (< 2 px, < 6 mm).",
        "  Step 4: Release cube, lay ID 0 (50 mm) flat anywhere on the front table, and click",
        "          'Calibrate Table & Save' -> robot, table, camera, and cube are now synced!",
    ]
    for i, line in enumerate(notes):
        cv2.putText(
            canvas,
            line,
            (rx0, int((166 + i * 9) * px_per_mm)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66 if i > 0 else 0.72,
            (25, 25, 25) if i == 0 else (55, 55, 55),
            2,
            cv2.LINE_AA,
        )

    _write_png_with_dpi(output_path, canvas, dpi=dpi)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate printable ArUco calibration sheets")
    parser.add_argument("--id", type=int, default=0, help="Tabletop ArUco marker ID in DICT_4X4_50 (default: 0)")
    parser.add_argument("--size-mm", type=float, default=50.0, help="Tabletop black square side length in mm (default: 50.0)")
    parser.add_argument("--cube-id", type=int, default=1, help="Cube-face ArUco marker ID in DICT_4X4_50 (default: 1)")
    parser.add_argument("--cube-size-mm", type=float, default=35.0, help="Cube-face black square side length in mm (default: 35.0)")
    parser.add_argument("--dpi", type=int, default=300, help="Print resolution DPI (default: 300)")
    parser.add_argument("--all", action="store_true", help="Generate tabletop, cube-face, and combined 2-in-1 sheets")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "aruco_4x4_id0_50mm_300dpi.png",
        help="Output PNG path (for single tabletop marker)",
    )
    args = parser.parse_args()
    assets_dir = Path(__file__).resolve().parent.parent / "assets"

    out = generate_aruco_sheet(args.out, marker_id=args.id, marker_mm=args.size_mm, dpi=args.dpi)
    print(f"[OK] Saved tabletop ArUco sheet ({args.size_mm:.0f} mm @ {args.dpi} DPI): {out}")

    if args.all:
        cube_out = assets_dir / f"aruco_4x4_id{args.cube_id}_{int(round(args.cube_size_mm))}mm_cube_{args.dpi}dpi.png"
        generate_cube_marker_sheet(cube_out, marker_id=args.cube_id, marker_mm=args.cube_size_mm, dpi=args.dpi)
        print(f"[OK] Saved cube-face ArUco sheet ({args.cube_size_mm:.0f} mm @ {args.dpi} DPI): {cube_out}")

        comb_out = assets_dir / f"aruco_hand_eye_calibration_sheet_{args.dpi}dpi.png"
        generate_combined_hand_eye_sheet(
            comb_out,
            cube_id=args.cube_id,
            cube_mm=args.cube_size_mm,
            table_id=args.id,
            table_mm=args.size_mm,
            dpi=args.dpi,
        )
        comb_pdf = assets_dir / "aruco_hand_eye_calibration_sheet.pdf"
        _write_exact_scale_pdf(comb_pdf, cv2.imread(str(comb_out)), dpi=args.dpi)
        print(f"[OK] Saved 2-in-1 Eye-to-Hand + Table sheet (@ {args.dpi} DPI): {comb_out}")
        print(f"[OK] Saved true-to-scale A4 PDF: {comb_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
