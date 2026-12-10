"""print_sim_joint_limits.py — Read the SIM articulation's ACTUAL, PhysX-enforced
joint position limits straight out of Isaac Lab, and compare them to what
SO101_USD_MAPPING (in lerobot_interface.py) currently assumes it's scaling
into.

Why this script exists: check_offset_and_clipping.py (run on 15 episodes /
6288 frames of real recorded data) found that elbow_flex's ACHIEVED sim
state never exceeds ~90 degrees anywhere in the dataset, and its tracking
error blows up specifically at high commanded magnitudes - even though
lerobot_interface.py's SO101_USD_MAPPING table says elbow_flex's range was
already widened from (-90,90) to (-100,100) to "fix over-reach". That
strongly suggests the PYTHON value-mapping table got updated, but the
actual PhysX joint limit baked into the robot asset / articulation config
was never updated to match - so the sim still physically can't swing past
~90 degrees no matter what the mapping table claims it's allowed to do.
shoulder_lift showed a milder version of the same pattern.

This script queries the live articulation directly (the actual numbers
PhysX is enforcing at runtime) so we can see exactly which joints are
affected and by how much, instead of inferring it indirectly from replay
data.

Usage:
    ./isaaclab.sh -p print_sim_joint_limits.py
    ./isaaclab.sh -p print_sim_joint_limits.py --task Lerobot-So101-Teleop-Cylinder-To-Target
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Print SIM robot joint position limits.")
parser.add_argument("--task", type=str, default="Lerobot-So101-Teleop-Cylinder-To-Target")
AppLauncher.add_app_launcher_args(parser)

_task = "Lerobot-So101-Teleop-Cylinder-To-Target"
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--task" and _i + 1 < len(sys.argv):
        _task = sys.argv[_i + 1]

args_cli = parser.parse_args([
    "--livestream", "2",
    "--enable_cameras",
    "--task", _task,
    "--kit_args",
    "--ext-folder /home/ted/isaac-sim/extsDeprecated "
    "--enable isaacsim.core.utils "
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
])
args_cli.device = "cpu"

app_launcher   = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks                          # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import sim_to_real_so101.tasks                 # noqa: F401

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=None, use_fabric=True)
env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()
for _ in range(10):
    simulation_app.update()

scene = env.unwrapped.scene

robot = None
robot_key = None
for candidate in ["robot", "so101", "arm", "so_arm101"]:
    if candidate in scene.keys():
        robot = scene[candidate]
        robot_key = candidate
        break
if robot is None:
    print("[WARN] Couldn't find an obvious robot key in scene.keys():", list(scene.keys()))
    simulation_app.close()
    sys.exit(1)

print(f"[ROBOT] Using scene key '{robot_key}'\n")

joint_names = robot.data.joint_names
print(f"[ROBOT] joint_names ({len(joint_names)}): {joint_names}\n")

# Hard (PhysX-enforced) limits, in radians, shape (num_envs, num_joints, 2) -> [min, max]
hard_limits = None
for attr in ["joint_pos_limits", "default_joint_pos_limits"]:
    if hasattr(robot.data, attr):
        hard_limits = getattr(robot.data, attr)
        print(f"[ROBOT] Using robot.data.{attr} for hard limits")
        break

# Soft limits, if the asset/env defines them separately (often a tighter
# envelope used for e.g. reward shaping, not necessarily what clips actions)
soft_limits = None
for attr in ["soft_joint_pos_limits"]:
    if hasattr(robot.data, attr):
        soft_limits = getattr(robot.data, attr)
        print(f"[ROBOT] Also found robot.data.{attr} (soft limits)")

if hard_limits is None:
    print("[WARN] Could not find joint_pos_limits / default_joint_pos_limits on robot.data. "
          f"Available attributes with 'limit' in the name: "
          f"{[a for a in dir(robot.data) if 'limit' in a.lower()]}")
    simulation_app.close()
    sys.exit(1)

hard_deg = hard_limits[0].cpu().numpy() * 180.0 / np.pi  # (num_joints, 2), degrees
soft_deg = None
if soft_limits is not None:
    soft_deg = soft_limits[0].cpu().numpy() * 180.0 / np.pi

# What lerobot_interface.py's SO101_USD_MAPPING currently claims it maps
# -100..100 (raw) into, per joint - hardcoded here for direct comparison.
PYTHON_MAPPING_DEG = {
    "shoulder_pan":  (-100, 100),
    "shoulder_lift": (-100, 100),
    "elbow_flex":    (-100, 100),
    "wrist_flex":    (-100, 100),
    "wrist_roll":    (-160, 160),
    "gripper":       (-10, 100),
}

print(f"\n{'joint name':20s}  {'PhysX hard min':>14s}  {'PhysX hard max':>14s}", end="")
if soft_deg is not None:
    print(f"  {'soft min':>9s}  {'soft max':>9s}", end="")
print(f"  {'python-table claims':>20s}")

for i, name in enumerate(joint_names):
    line = f"{name:20s}  {hard_deg[i,0]:14.2f}  {hard_deg[i,1]:14.2f}"
    if soft_deg is not None:
        line += f"  {soft_deg[i,0]:9.2f}  {soft_deg[i,1]:9.2f}"
    # try to find a matching entry in PYTHON_MAPPING_DEG by substring
    match = next((k for k in PYTHON_MAPPING_DEG if k in name), None)
    if match:
        pmin, pmax = PYTHON_MAPPING_DEG[match]
        line += f"  ({pmin:+d} to {pmax:+d}) [{match}]"
    else:
        line += "  (no python-side match found - check name)"
    print(line)

print("""
[DONE] For each joint, compare "PhysX hard min/max" (what the live sim
articulation will actually let the joint do, right now) against what the
python-side SO101_USD_MAPPING table claims it's scaling into. If elbow_flex
or shoulder_lift's PhysX hard max comes out well short of +100, that
confirms the earlier "fix over-reach" change updated the wrong place: the
value-mapping table was widened, but the actual physical/USD joint limit
was never widened to match, so the joint still can't physically reach what
the mapping table now promises. The fix in that case belongs wherever this
PhysX limit is actually set - most likely the robot's USD asset itself, or
an explicit joint-limit override in the task's ArticulationCfg - not in
lerobot_interface.py, which is already asking for the right thing.
""")

env.close()
simulation_app.close()