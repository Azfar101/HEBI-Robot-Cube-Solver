#!/usr/bin/env python3
"""
Convert `assets/urdf/A-2085-05G.urdf` into an OpenUSD Multi-Physics asset
(`assets/usd/A-2085-05G/A-2085-05G.usda`) using NVIDIA Isaac Sim 6.2's `URDFImporter`
and `URDFImporterConfig`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "src"))
if str(WORKSPACE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))

URDF_PATH = WORKSPACE_ROOT / "assets" / "urdf" / "A-2085-05G.urdf"
USD_OUT_DIR = WORKSPACE_ROOT / "assets" / "usd"
EXPECTED_USDA_PATH = USD_OUT_DIR / "A-2085-05G" / "A-2085-05G.usda"


def import_urdf_to_usd(urdf_path: Path = URDF_PATH, usd_out_dir: Path = USD_OUT_DIR) -> Path:
    """
    Import `urdf_path` into `usd_out_dir` inside an active Isaac Sim 6.2 session
    with position-controlled joint drives (`joint_drive_type="force"`, `joint_target_type="position"`),
    fixed base (`fix_base=True`), and multi-physics conversion (`PhysX` + `Newton`/`MuJoCo`).
    """
    if not urdf_path.exists():
        from build_urdf import build_urdf

        build_urdf(urdf_path)

    usd_out_dir.mkdir(parents=True, exist_ok=True)

    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = URDFImporterConfig(
        urdf_path=str(urdf_path),
        usd_path=str(usd_out_dir),
        merge_fixed_joints=False,
        merge_mesh=True,
        fix_base=True,
        allow_self_collision=False,
        joint_drive_type="force",
        joint_target_type="position",
        override_joint_stiffness=1800.0,
        override_joint_damping=80.0,
        robot_type="Manipulator",
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
    )

    importer = URDFImporter(config)
    output_path = importer.import_urdf()
    resolved_out = Path(output_path) if output_path else EXPECTED_USDA_PATH
    print(f"[OK] Imported HEBI A-2085-05G Multi-Physics USD asset at: {resolved_out}")
    return resolved_out


if __name__ == "__main__":
    from isaacsim import SimulationApp

    sim_app = SimulationApp({"headless": True})
    try:
        import_urdf_to_usd()
    finally:
        sim_app.close()
