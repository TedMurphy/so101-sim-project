"""test_wrist_flex_settle.py — Is wrist_flex's ~6-8 degree shortfall (found
in check_clipping_sign.py, on real replayed episodes where REAL only ever
asks for ~79 degrees - well inside even the OLD position limit) a TRANSIENT
tracking lag, or a genuine STEADY-STATE droop?

Commands wrist_flex to +79 degrees (matching what your real reach episodes
actually ask for) while holding every other joint at a neutral raw=0, and
prints the achieved angle over time across a MUCH longer hold than any real
episode gives it (6 seconds instead of the ~1s a reach motion might allow).

  - If it climbs up to ~79 and STAYS there (plateaus near 0 gap) given
    enough time, this is a transient tracking-speed issue: the actuator
    gain is fine at steady state, it's just too slow to keep up with the
    commanded trajectory in real time during an actual reach - the fix
    would be about response speed (raise stiffness/damping together, or
    accept a few extra warm-up frames before trusting the state).
  - If it plateaus noticeably short of 79 even after 6 full seconds, that's
    a genuine steady-state droop - most likely stiffness=12 (so101.py,
    "wrist_pitch" actuator) is just too soft to hold that angle against
    gravity/load, and raising stiffness (and probably damping to match)
    is the real fix.

Usage:
    ./isaaclab.sh -p test_wrist_flex_settle.py
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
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
JOINT_POS_OBS_KEY = "joint_pos_obs"
TARGET_WRIST_FLEX_RAW = 79.0   # matches what REAL actually commands at the reach moments
TOTAL_STEPS = 360               # ~6s of sim time at this env's step size
PRINT_EVERY = 15                # ~0.25s

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=None, use_fabric=True)
env = gym.make(args_cli.task, cfg=env_cfg)

robot_iface = LeRobotSO101Interface(
    device=env.unwrapped.device,
    port="dummy", id="wrist_settle_test", cameras={}, fps=30, kind="leader",
)

env.reset()
for _ in range(10):
    simulation_app.update()

try:
    from omni.timeline import get_timeline_interface
    get_timeline_interface().play()
except Exception as _tl_e:
    print(f"[WARN] Could not start timeline (continuing anyway): {_tl_e}")

raw_vals = [0, 0, 0, TARGET_WRIST_FLEX_RAW, 0, 50]  # everything neutral except wrist_flex
real_action = torch.tensor(raw_vals, dtype=torch.float32, device=env.unwrapped.device)
sim_action = robot_iface.get_mapped_actions_vectorized(real_action)
commanded_deg = float(sim_action[3] * 180.0 / torch.pi)

print(f"\nCommanding wrist_flex to raw={TARGET_WRIST_FLEX_RAW} -> {commanded_deg:.2f} sim-deg, "
      f"holding {TOTAL_STEPS} steps (~{TOTAL_STEPS/60:.1f}s)\n")
print(f"{'step':>5s}  {'t(s)':>6s}  {'achieved wrist_flex (deg)':>26s}  {'gap vs target':>14s}")

for step in range(1, TOTAL_STEPS + 1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        obs, _, _, _, _ = env.step(sim_action.unsqueeze(0))
    simulation_app.update()

    if step % PRINT_EVERY == 0 or step == TOTAL_STEPS:
        achieved_rad = obs["policy"][JOINT_POS_OBS_KEY]
        if achieved_rad.ndim > 1:
            achieved_rad = achieved_rad[0]
        achieved_deg = float(achieved_rad[3] * 180.0 / torch.pi)
        gap = achieved_deg - commanded_deg
        print(f"{step:5d}  {step/60:6.2f}  {achieved_deg:26.2f}  {gap:14.2f}")

print("""
[DONE] If the last few rows have settled close to 0 gap, wrist_flex CAN
reach this angle - it just needs more time than a real episode gives it
(a transient tracking-speed problem). If the gap is still several degrees
even after 6 seconds, it's plateaued short - a genuine steady-state droop,
most likely fixed by raising "wrist_pitch" stiffness (currently 12) in
so101.py, probably along with a proportional bump in damping to keep it
from oscillating.
""")

env.close()
simulation_app.close()