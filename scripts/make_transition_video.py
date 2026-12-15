#!/usr/bin/env python3
"""
Generate a seamless HD transition video between NVIDIA Isaac Sim and the Real World
from the Intel RealSense D435i camera POV using a saved recording bundle.

Usage:
  python3 scripts/make_transition_video.py recordings/<session_id>
  python3 scripts/make_transition_video.py recordings/<session_id> --style diagonal --no-hud
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def _load_session_recorder():
    mod_path = WORKSPACE_ROOT / "src" / "hebi_isaac" / "session_recorder.py"
    spec = importlib.util.spec_from_file_location("hebi_session_recorder", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render seamless Isaac Sim <-> Real World POV transition video from a saved recording"
    )
    parser.add_argument("session_dir", type=str, help="Recording session folder name or path under recordings/")
    parser.add_argument(
        "--style",
        type=str,
        default="showcase",
        choices=["showcase", "wipe", "diagonal", "split", "crossfade"],
        help="Transition style (default: showcase)",
    )
    parser.add_argument("--fps", type=float, default=None, help="Output video FPS (default: match recorded FPS)")
    parser.add_argument("--no-hud", action="store_true", help="Disable live sensor telemetry sidebar and badges")
    parser.add_argument(
        "--output",
        type=str,
        default="sim_to_real_transition.mp4",
        help="Output filename inside session directory (default: sim_to_real_transition.mp4)",
    )
    args = parser.parse_args()

    sr = _load_session_recorder()
    out = sr.render_transition_video(
        session_dir=Path(args.session_dir),
        style=args.style,
        fps=args.fps,
        show_hud=not args.no_hud,
        output_name=args.output,
    )
    chart = sr.export_telemetry_report_png(Path(args.session_dir))
    print(f"[OK] Transition video saved: {out}")
    if chart:
        print(f"[OK] Telemetry summary chart saved: {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
