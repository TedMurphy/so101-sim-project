#!/usr/bin/env python3
"""
check_fk_against_real.py — Stage 1 of the real-hardware bring-up: read the
arm's CURRENT real joint positions (no send_action anywhere in this file —
it cannot move the arm), run them through so101_kinematics.py's forward
kinematics, and print where that math thinks the gripper tip currently is.

Run this, then physically measure (tape measure is fine) the real gripper's
current position relative to the robot's base, and compare:
  - "horizontal distance" below vs. the straight-line distance from the
    center of the base's rotation axis (where shoulder_pan turns) to the
    gripper tip, as seen from directly above
  - "height" below vs. the gripper tip's height above the base's own
    mounting surface (not above the table/mat — the base_link origin this
    math uses is the robot's own base, not whatever surface it's bolted to)

This does NOT need the camera at all, so it's left out of the connection
below to keep this check as small and fast as possible.

Requires so101_kinematics.py to be in the same directory as this file.

Run in whichever environment has `lerobot` installed (the same one that
ran probe_real_robot.py successfully):
    python3 check_fk_against_real.py

Paste back everything it prints, plus your tape-measure numbers.
"""

import math
import sys
import traceback

try:
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.robots import make_robot_from_config
except ImportError as _imp_e:
    print(f"[FK-CHECK] FAILED to import lerobot modules ({_imp_e}) — run this "
          f"in the same environment probe_real_robot.py ran in successfully.")
    sys.exit(1)

try:
    from so101_kinematics import forward_kinematics, ARM_JOINT_NAMES
except ImportError as _imp_e:
    print(f"[FK-CHECK] FAILED to import so101_kinematics.py ({_imp_e}) — make "
          f"sure it's in the same directory as this script.")
    sys.exit(1)

PORT = "/dev/ttyACM1"
ROBOT_ID = "SO101_follower_arm"

# Copied VERBATIM from sim_to_real_so101/utils/lerobot_interface.py
# (SO101_USD_MAPPING + the math inside get_mapped_actions_vectorized) so
# this script doesn't need that package importable here. This is the same
# conversion, not a re-derivation of it — if lerobot_interface.py's version
# ever changes, this copy needs updating to match, not the other way around.
_JOINT_MIN_MAX_DEG = {
    "shoulder_pan":  (-100, 100),
    "shoulder_lift": (-100, 100),
    "elbow_flex":    (-100, 100),
    "wrist_flex":    (-100, 100),
    "wrist_roll":    (-160, 160),
    "gripper":       (-10, 100),
}
_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def raw_obs_to_sim_radians(obs: dict):
    """obs: the dict from robot.get_observation() (raw '<joint>.pos' keys).
    Returns a dict {joint_name: sim_radians} for all 6 joints, using the
    same math as LeRobotSO101Interface.get_mapped_actions_vectorized()."""
    out = {}
    for name in _ORDER:
        raw_val = obs[f"{name}.pos"]
        jmin, jmax = _JOINT_MIN_MAX_DEG[name]
        if name != "gripper":
            normalized = (raw_val + 100) / 200.0
        else:
            normalized = raw_val / 100.0
        mapped_deg = jmin + normalized * (jmax - jmin)
        out[name] = mapped_deg
    out["wrist_roll"] -= 90.0  # same offset lerobot_interface.py applies
    return {k: math.radians(v) for k, v in out.items()}


def main():
    print(f"[FK-CHECK] connecting (read-only — no send_action anywhere in "
          f"this script) to port={PORT!r} id={ROBOT_ID!r}, no camera...")
    cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID)
    robot = make_robot_from_config(cfg)
    robot.connect()
    print("[FK-CHECK] connected.")

    obs = robot.get_observation()
    print("[FK-CHECK] raw joint readings:")
    for name in _ORDER:
        print(f"[FK-CHECK]   {name}.pos = {obs[name + '.pos']}")

    sim_rad = raw_obs_to_sim_radians(obs)
    print("[FK-CHECK] converted to sim-convention radians (deg shown for readability):")
    for name in _ORDER:
        print(f"[FK-CHECK]   {name}: {sim_rad[name]:+.4f} rad "
              f"({math.degrees(sim_rad[name]):+.1f} deg)")

    arm_q = [sim_rad[name] for name in ["shoulder_pan", "shoulder_lift",
                                          "elbow_flex", "wrist_flex", "wrist_roll"]]
    T = forward_kinematics(arm_q)
    pos_m = T[:3, 3]
    horiz_cm = math.hypot(pos_m[0], pos_m[1]) * 100
    height_cm = pos_m[2] * 100

    print(f"\n[FK-CHECK] computed gripper_frame_link position in base_link "
          f"frame (meters): x={pos_m[0]:+.4f} y={pos_m[1]:+.4f} z={pos_m[2]:+.4f}")
    print(f"[FK-CHECK] => horizontal distance from base rotation axis: {horiz_cm:.1f}cm")
    print(f"[FK-CHECK] => height above base_link origin: {height_cm:.1f}cm")
    print(f"\n[FK-CHECK] Now measure the real arm (tape measure, from the "
          f"shoulder_pan rotation axis to the gripper tip, as seen from "
          f"directly above, and separately the gripper tip's height above "
          f"the base) and compare against the two numbers above. Paste back "
          f"everything printed here plus your measured numbers.")

    robot.disconnect()
    print("[FK-CHECK] disconnected cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[FK-CHECK] FAILED with an exception:")
        traceback.print_exc()
        sys.exit(1)