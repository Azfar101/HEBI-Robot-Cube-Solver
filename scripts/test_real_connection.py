#!/usr/bin/env python3
"""
HEBI Physical Robot Network Discovery & Pre-Flight Diagnostics CLI.

Verifies Ethernet connectivity, IP addressing, actuator power, and group naming
between your laptop and the physical HEBI A-2085-05G arm before launching NVIDIA Isaac Sim.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT / "src"))

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="HEBI Robot Network Discovery & Diagnostic Tool")
    parser.add_argument("--family", type=str, default=None, help="Override target module family (default from config: 'Arm')")
    parser.add_argument("--timeout", type=float, default=3.0, help="Network discovery scan timeout in seconds (default: 3.0s)")
    parser.add_argument("--monitor", action="store_true", help="Continuously monitor live joint feedback & voltages (Ctrl+C to stop)")
    args = parser.parse_args()

    print("=" * 70)
    print("  HEBI A-2085-05G — Real Robot Network & Hardware Bridge Check")
    print("=" * 70)

    try:
        import hebi
    except ImportError:
        print("[ERROR] 'hebi' python package is not installed in the active environment.")
        print("Run: pip install hebi-py")
        return 1

    from hebi_isaac.kinematics import load_sim2real_config
    from hebi_isaac.real_hardware import HebiRealRobotBridge

    cfg = load_sim2real_config()
    rcfg = cfg.get("robot", {})
    target_family = args.family or str(rcfg.get("family", "Arm"))
    expected_joints = list(rcfg.get("joint_names", ["J1_base", "J2_shoulder", "J3_elbow", "J4_wrist1", "J6_wrist3"]))
    gripper_name = str(rcfg.get("gripper_name", "gripperSpool"))

    print(f"\n[Config] Target Family  : '{target_family}'")
    print(f"[Config] Expected Joints: {expected_joints}")
    print(f"[Config] Gripper Module : '{gripper_name}'")
    print(f"\nScanning Ethernet network interfaces for HEBI modules ({args.timeout:.1f}s)...", flush=True)

    lookup = hebi.Lookup()
    time.sleep(args.timeout)

    entries = list(lookup.entrylist)
    if not entries:
        print("\n" + "!" * 70)
        print("  [WARNING] NO HEBI MODULES FOUND ON THE NETWORK!")
        print("!" * 70)
        print("\nTroubleshooting Checklist:")
        print("1. Power Check:")
        print("   - Are the HEBI actuators powered with 24V-48V DC? (LEDs should be pulsing green).")
        print("2. Ethernet Topology:")
        print("   - Laptop -> Ethernet Cable -> Router LAN Port.")
        print("   - HEBI Arm Base/Hub -> Ethernet Cable -> Router LAN Port.")
        print("3. Windows Firewall Settings:")
        print("   - HEBI discovery uses UDP broadcast on port 43838.")
        print("   - Make sure your Ethernet connection profile in Windows Settings is set to 'Private Network'.")
        print("   - Ensure Windows Defender Firewall allows python.exe through the firewall.")
        print("4. IP Subnet / DHCP:")
        print("   - Verify that your router is serving DHCP addresses (e.g. 192.168.1.x).")
        print("5. HEBI Scope App:")
        print("   - Run official HEBI Scope (https://www.hebirobotics.com/downloads) to confirm physical detection.")
        return 1

    print(f"\n[Found {len(entries)} Module(s) on Network]:")
    print("-" * 75)
    print(f"{'Family':<15} {'Name':<18} {'IP Address':<18} {'MAC Address':<20}")
    print("-" * 75)
    for e in entries:
        ip = str(getattr(e, "ip_address", "Unknown"))
        mac = str(e.mac_address)
        print(f"{e.family:<15} {e.name:<18} {ip:<18} {mac:<20}")
    print("-" * 75)

    # Check for expected arm group
    bridge = HebiRealRobotBridge(family=target_family, joint_names=expected_joints, gripper_name=gripper_name)
    print(f"\nAttempting connection to group Family='{target_family}'...", flush=True)
    success = bridge.connect()

    if not success:
        print(f"\n[FAIL] {bridge.last_status_message}")
        print("Tip: If module names in the table above differ, update `config/solver_sim2real.yaml`.")
        return 1

    print(f"\n[SUCCESS] {bridge.last_status_message}")

    # Inspect feedback: voltage, temperature, positions
    fbk = bridge.arm_group.get_next_feedback(timeout_ms=1000)
    if fbk is not None:
        print("\n[Actuator Health & Live Feedback]:")
        for i, jname in enumerate(bridge.joint_names):
            pos_rad = float(fbk.position[i])
            pos_deg = float(np.degrees(pos_rad))
            v_dc = float(fbk.voltage[i]) if hasattr(fbk, "voltage") and len(fbk.voltage) > i else 0.0
            temp_c = float(fbk.motor_temperature[i]) if hasattr(fbk, "motor_temperature") and len(fbk.motor_temperature) > i else 0.0
            print(f"  {jname:<12} | Pos: {pos_rad:+6.3f} rad ({pos_deg:+6.1f} deg) | Bus: {v_dc:4.1f} V | Temp: {temp_c:4.1f} C")

        if bridge.gripper_group is not None:
            g_fbk = bridge.gripper_group.get_next_feedback(timeout_ms=500)
            if g_fbk is not None:
                g_pos = float(g_fbk.position[0])
                g_eff = float(g_fbk.effort[0])
                print(f"  {bridge.gripper_name:<12} | Pos: {g_pos:+6.3f} rad | Effort: {g_eff:+5.2f} Nm")

    if args.monitor:
        print("\n[Monitoring Live Telemetry (Press Ctrl+C to exit)]...")
        try:
            while True:
                fbk = bridge.arm_group.get_next_feedback(timeout_ms=50)
                if fbk is not None:
                    degs = [f"{np.degrees(p):+6.1f}" for p in fbk.position]
                    sys.stdout.write(f"\rPositions [deg]: [{' '.join(degs)}] | Freq: {bridge.arm_group.feedback_frequency:.0f} Hz   ")
                    sys.stdout.flush()
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopped monitoring.")

    bridge.disconnect()
    print("\nDisconnected safely. Physical arm is ready for Isaac Sim Sim-to-Real control!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
