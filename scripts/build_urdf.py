#!/usr/bin/env python3
"""
Build a clean, standalone, Isaac Sim 6.2-ready URDF for the HEBI A-2085-05G (5-DoF X-Series Arm with Parallel Gripper)
from the official HEBI Robotics Xacro description (HebiRobotics/hebi_description).

This configuration removes the J5 joint (wrist pitch), retaining:
J1_base, J2_shoulder, J3_elbow, J4_wrist1, J6_wrist3, and the X5Parallel gripper.

Key transformations applied for Isaac Sim / OpenUSD compatibility:
1. Resolves `$(find hebi_description)` without requiring a ROS workspace.
2. Rewrites mesh paths to portable relative paths (`../meshes/<file>.stl`).
3. Sanitizes `/` characters in link and sub-joint names to `_` for USD prim naming.
4. Names the 5 arm actuator joints: J1_base, J2_shoulder, J3_elbow, J4_wrist1, J6_wrist3.
5. Converts the arm joints to `revolute` with [-2*pi, +2*pi] rad limits.
6. Cleans up Gazebo-only workarounds in `X5Parallel` gripper.
"""

import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
HEBI_DESC_DIR = WORKSPACE_ROOT / "external" / "hebi_description"
OUTPUT_URDF_PATH = WORKSPACE_ROOT / "assets" / "urdf" / "A-2085-05G.urdf"

MAIN_ARM_JOINTS = [
    "J1_base",
    "J2_shoulder",
    "J3_elbow",
    "J4_wrist1",
    "J5_wrist2",
    "J6_wrist3",
]


def sanitize_name(name: str) -> str:
    """Replace '/' with '_' for valid OpenUSD prim names."""
    return name.replace("/", "_")


def prepare_temp_xacro_tree(temp_dir: Path) -> Path:
    """Copy xacro files to a temporary directory and replace $(find hebi_description) with local path."""
    urdf_src = HEBI_DESC_DIR / "urdf"
    urdf_dst = temp_dir / "urdf"
    shutil.copytree(urdf_src, urdf_dst)

    # Replace $(find hebi_description) in all .xacro files with the temp directory
    temp_posix = temp_dir.as_posix()
    for xacro_file in urdf_dst.rglob("*.xacro"):
        text = xacro_file.read_text(encoding="utf-8")
        text = text.replace("$(find hebi_description)", temp_posix)
        xacro_file.write_text(text, encoding="utf-8")

    # Use A-2085-05G (5-DoF without J5)
    kit_xacro = urdf_dst / "kits" / "A-2085-05G.urdf.xacro"
    kit_text = kit_xacro.read_text(encoding="utf-8")

    # Ensure link_1 includes mass_offset="0.5" matching A-2085-05G.hrdf
    kit_text = kit_text.replace(
        '<xacro:link type="X5" extension="0.325" twist="${pi}" name="$(arg prefix)link_1" child="$(arg prefix)J3_elbow/body"/>',
        '<xacro:link type="X5" extension="0.325" twist="${pi}" mass_offset="0.5" name="$(arg prefix)link_1" child="$(arg prefix)J3_elbow/body"/>',
    )
    # The user configuration removes J5; label the 5th joint J6_wrist3
    kit_text = kit_text.replace("J5_wrist2", "J6_wrist3")
    kit_xacro.write_text(kit_text, encoding="utf-8")
    return kit_xacro


def build_urdf(output_path: Path = OUTPUT_URDF_PATH) -> Path:
    import xacro

    with tempfile.TemporaryDirectory() as tmp:
        kit_xacro_path = prepare_temp_xacro_tree(Path(tmp))
        doc = xacro.process_file(str(kit_xacro_path))
        raw_xml = doc.toxml()

    root = ET.fromstring(raw_xml)

    # Remove <gazebo> tags
    for gz in list(root.findall("gazebo")):
        root.remove(gz)

    # Process all <link> elements
    for link in root.findall("link"):
        orig_name = link.attrib.get("name", "")
        link.attrib["name"] = sanitize_name(orig_name)

        # Remove non-standard <self_collide>
        for sc in list(link.findall("self_collide")):
            link.remove(sc)

        # Ensure TCP output link has valid inertial
        if link.attrib["name"] == "end_effector_1_output" and link.find("inertial") is None:
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            ET.SubElement(inertial, "mass", {"value": "0.001"})
            ET.SubElement(
                inertial,
                "inertia",
                {
                    "ixx": "1e-6",
                    "ixy": "0.0",
                    "ixz": "0.0",
                    "iyy": "1e-6",
                    "iyz": "0.0",
                    "izz": "1e-6",
                },
            )

        # Rewrite mesh filenames to relative "../meshes/<filename>"
        for mesh in link.findall(".//mesh"):
            fn = mesh.attrib.get("filename", "")
            mesh_basename = os.path.basename(fn.replace("file://", ""))
            mesh.attrib["filename"] = f"../meshes/{mesh_basename}"

    # Process all <joint> elements
    for joint in root.findall("joint"):
        orig_jname = joint.attrib.get("name", "")
        new_jname = sanitize_name(orig_jname)
        joint.attrib["name"] = new_jname

        parent = joint.find("parent")
        if parent is not None and "link" in parent.attrib:
            parent.attrib["link"] = sanitize_name(parent.attrib["link"])

        child = joint.find("child")
        if child is not None and "link" in child.attrib:
            child.attrib["link"] = sanitize_name(child.attrib["link"])

        mimic = joint.find("mimic")
        if mimic is not None and "joint" in mimic.attrib:
            mimic.attrib["joint"] = sanitize_name(mimic.attrib["joint"])

        # Remove Gazebo <physics> inside <joint>
        for phys in list(joint.findall("physics")):
            joint.remove(phys)

        # Convert main arm joints to revolute with [-2*pi, 2*pi] limits
        if new_jname in MAIN_ARM_JOINTS:
            joint.attrib["type"] = "revolute"
            limit_el = joint.find("limit")
            if limit_el is not None:
                limit_el.attrib["lower"] = "-6.283185307179586"
                limit_el.attrib["upper"] = "6.283185307179586"

        # Fix Gazebo-only dummy prismatic pinion joint in parallel gripper
        if new_jname == "end_effector_1_center_hub_pinion":
            joint.attrib["type"] = "fixed"
            for tag in ("axis", "limit", "mimic"):
                el = joint.find(tag)
                if el is not None:
                    joint.remove(el)

        # Ensure gripper revolute joints have explicit <axis xyz="1 0 0"/> and revolute bounds
        if new_jname.startswith("end_effector_1_") and joint.attrib.get("type") in ("revolute", "continuous"):
            if joint.find("axis") is None:
                ET.SubElement(joint, "axis", {"xyz": "1 0 0"})
            if joint.attrib.get("type") == "continuous":
                joint.attrib["type"] = "revolute"
                if joint.find("limit") is None:
                    ET.SubElement(
                        joint,
                        "limit",
                        {
                            "effort": "1000.0",
                            "velocity": "1000.0",
                            "lower": "-1.57079632679",
                            "upper": "1.57079632679",
                        },
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    output_path.write_bytes(xml_bytes)
    print(f"[OK] Generated standalone URDF at: {output_path}")
    return output_path


if __name__ == "__main__":
    build_urdf()
