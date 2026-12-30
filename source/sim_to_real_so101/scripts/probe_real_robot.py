#!/usr/bin/env python3
"""
probe_real_robot.py — minimal, READ-ONLY connection check for the real SO-101.

This is step zero before any IK/agent work on real hardware. It does NOT
drive the arm — there is no send_action() call anywhere in this file, only
connect() and get_observation(). The goal is just to confirm, from real
output instead of from reading lerobot_interface.py and guessing, that:

  - the robot connects at all with this port/id (the same ones your known-
    working `lerobot-rollout ... --robot.port=/dev/ttyACM1
    --robot.id=SO101_follower_arm` command uses)
  - get_observation() actually returns the six joint keys
    (shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos,
    wrist_roll.pos, gripper.pos) in the names/order lerobot_interface.py's
    SO101_JOINT_ORDER assumes
  - a real camera frame comes back alongside them, with a sane shape

One open question this script does NOT resolve, because I don't want to
guess: lerobot_interface.py imports SO101FollowerConfig (used below), but
your own lerobot-rollout command used --robot.type=so100_follower for this
same physical arm. If this script errors out on the config/class itself
(not the port/camera), that mismatch is the first thing to check — tell me
and I'll fix it rather than have you work around it by hand.

Run this in whatever Python environment normally runs `lerobot-rollout`
for you (most likely a separate venv/conda env from the one `isaaclab.sh -p`
wraps, since lerobot-rollout is its own installed console script):

    python3 probe_real_robot.py

Paste back everything it prints.
"""

import sys
import traceback

try:
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots import make_robot_from_config
except ImportError as _imp_e:
    print(f"[PROBE] FAILED to import lerobot modules ({_imp_e}) — this needs "
          f"to run in the Python environment that has `lerobot` installed "
          f"(the one `lerobot-rollout` uses), not necessarily the isaaclab.sh "
          f"environment.")
    sys.exit(1)

# Matches your known-working lerobot-rollout invocation:
#   --robot.type=so100_follower --robot.id=SO101_follower_arm
#   --robot.port=/dev/ttyACM1
#   --robot.cameras="{overhead: {type: opencv, index_or_path: 4, width: 640, height: 480, fps: 30}}"
PORT = "/dev/ttyACM1"
ROBOT_ID = "SO101_follower_arm"
CAMERA_INDEX = 4
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

EXPECTED_JOINTS = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
]


def main():
    print(f"[PROBE] building config: port={PORT!r} id={ROBOT_ID!r} "
          f"camera_index={CAMERA_INDEX} ({CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_FPS}fps)")
    cfg = SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        cameras={
            "overhead": OpenCVCameraConfig(
                index_or_path=CAMERA_INDEX,
                width=CAMERA_WIDTH,
                height=CAMERA_HEIGHT,
                fps=CAMERA_FPS,
            )
        },
    )

    robot = make_robot_from_config(cfg)

    print("[PROBE] connecting (read-only — nothing in this script can "
          "command the arm to move)...")
    robot.connect()
    print("[PROBE] connected.")

    try:
        print(f"[PROBE] robot.observation_features = {robot.observation_features}")
    except Exception as _e:
        print(f"[PROBE] robot.observation_features FAILED to read: {_e}")
    try:
        print(f"[PROBE] robot.action_features      = {robot.action_features}")
    except Exception as _e:
        print(f"[PROBE] robot.action_features FAILED to read: {_e}")

    obs = robot.get_observation()
    print(f"[PROBE] get_observation() returned {len(obs)} key(s): {list(obs.keys())}")

    for key, val in obs.items():
        if hasattr(val, "shape"):
            print(f"[PROBE]   {key}: array, shape={val.shape}, "
                  f"dtype={getattr(val, 'dtype', '?')}")
        else:
            print(f"[PROBE]   {key}: {val!r}")

    print("[PROBE] expected six joint readings (names/order from "
          "lerobot_interface.py's SO101_JOINT_ORDER):")
    for j in EXPECTED_JOINTS:
        if j in obs:
            print(f"[PROBE]   {j} = {obs[j]}")
        else:
            print(f"[PROBE]   {j} = MISSING from observation dict!")

    robot.disconnect()
    print("[PROBE] disconnected cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[PROBE] FAILED with an exception:")
        traceback.print_exc()
        sys.exit(1)