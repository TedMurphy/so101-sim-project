"""test_joint_range_live.py — Directly confirm whether the SIM joints now
physically bend further after the Elbow/Wrist_Pitch USD limit fix, WITHOUT
re-recording a whole episode dataset.

Commands every joint to its full positive extreme (raw REAL action = +100,
or 0 for the gripper), lets it settle for ~2s of sim time, then reads back
the ACTUAL achieved joint angle straight from Isaac Lab's live observation
(obs['policy']['joint_pos_obs'] - same key record_sim_episodes.py reads from
to record observation.state), and compares it against what was commanded.
Then repeats for the negative extreme.

This is the most direct possible check: it drives the real articulation
and reads back what actually happened, in the exact same code path
(LeRobotSO101Interface.get_mapped_actions_vectorized, env.step(), the same
joint_pos_obs observation term) that record_sim_episodes.py uses — so if
this shows Elbow/Wrist_Pitch now reaching ~100 degrees instead of
stalling at ~90/95, the fix is confirmed live, independent of whether a
newly-recorded dataset "looks" different.

Usage:
    ./isaaclab.sh -p test_joint_range_live.py
    ./isaaclab.sh -p test_joint_range_live.py --task Lerobot-So101-Teleop-Cylinder-To-Target
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Drive SIM joints to their extremes and read back achieved angles.")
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

import warnings

import gymnasium as gym
import torch

import isaaclab_tasks                          # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import sim_to_real_so101.tasks                 # noqa: F401
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface

JOINT_LABELS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                "wrist_flex", "wrist_roll", "gripper"]
JOINT_POS_OBS_KEY = "joint_pos_obs"  # same key record_sim_episodes.py reads
N_SETTLE = 120  # ~2s of sim time at this env's step size - plenty for these PD gains

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=None, use_fabric=True)
env = gym.make(args_cli.task, cfg=env_cfg)

robot_iface = LeRobotSO101Interface(
    device=env.unwrapped.device,
    port="dummy", id="range_test", cameras={}, fps=30, kind="leader",
)

env.reset()
for _ in range(10):
    simulation_app.update()

try:
    from omni.timeline import get_timeline_interface
    get_timeline_interface().play()
except Exception as _tl_e:
    print(f"[WARN] Could not start timeline (continuing anyway): {_tl_e}")


def run_test(raw_vals, label):
    real_action = torch.tensor(raw_vals, dtype=torch.float32, device=env.unwrapped.device)
    sim_action = robot_iface.get_mapped_actions_vectorized(real_action)  # radians, shape (6,)

    obs = None
    for _ in range(N_SETTLE):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            obs, _, _, _, _ = env.step(sim_action.unsqueeze(0))
        simulation_app.update()

    achieved_rad = obs["policy"][JOINT_POS_OBS_KEY]
    if achieved_rad.ndim > 1:
        achieved_rad = achieved_rad[0]

    commanded_deg = (sim_action * 180.0 / torch.pi).cpu().numpy()
    achieved_deg = (achieved_rad * 180.0 / torch.pi).cpu().numpy()

    print(f"\n--- {label} ---")
    print(f"raw REAL action commanded: {raw_vals}")
    print(f"{'joint':16s}  {'commanded (sim deg)':>20s}  {'achieved (sim deg)':>19s}  {'gap':>7s}")
    for i, name in enumerate(JOINT_LABELS):
        gap = float(achieved_deg[i] - commanded_deg[i])
        flag = "  <-- still short!" if abs(gap) > 3.0 else ""
        print(f"{name:16s}  {commanded_deg[i]:20.2f}  {achieved_deg[i]:19.2f}  {gap:7.2f}{flag}")


print("\n" + "=" * 70)
print("Pushing every joint to its POSITIVE extreme (raw REAL action = +100,"
      " gripper raw = 100)")
print("=" * 70)
run_test([100, 100, 100, 100, 100, 100], "POSITIVE EXTREME")

env.reset()
for _ in range(20):
    simulation_app.update()

print("\n" + "=" * 70)
print("Pushing every joint to its NEGATIVE extreme (raw REAL action = -100,"
      " gripper raw = 0)")
print("=" * 70)
run_test([-100, -100, -100, -100, -100, 0], "NEGATIVE EXTREME")

print("""
[DONE] Look specifically at elbow_flex and wrist_flex in the POSITIVE
EXTREME block above - before the USD fix, elbow_flex would have achieved
~90 deg against a commanded 100 (gap ~-10), and wrist_flex would have
been limited to ~95 deg either direction. If both now show "achieved"
within a couple degrees of "commanded" (small gap, no "<-- still short!"
flag), the fix is confirmed live: those joints physically bend as far as
intended now. If you're still seeing a large gap specifically on these
two, something is still clamping them (possibly a stale cached USD, or
a second limit definition - worth asking which, if that happens).
""")

env.close()
simulation_app.close()