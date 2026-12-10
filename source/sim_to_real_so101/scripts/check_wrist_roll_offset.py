"""check_wrist_roll_offset.py - Is there a consistent SIM-vs-REAL bias on
wrist_roll specifically, across the WHOLE ExtensionTest episode (not just
the 3 sampled left/center/right frames)?

Motivation: with the SIM/REAL image labeling now corrected (cylinder =
SIM, no cylinder = REAL - the task is Cylinder-To-Target, so SIM is
expected to render it), the overlay shows the REAL gripper looking more
"extended/straight" than SIM's at the same nominal pose, even though link
lengths were independently confirmed equal via the Runs Isaac Sim Ruler
tool. One candidate explanation: if wrist_roll differs between SIM and
REAL, the gripper's silhouette as seen from DIRECTLY OVERHEAD would change
shape/apparent length (since the gripper's jaws aren't a perfectly
axisymmetric shape about the roll axis) even though the physical gripper
length itself hasn't changed at all.

This pulls every frame of the ExtensionTest episode (not a few samples),
aligns SIM frame k with REAL frame k+SKIP_FRAMES as established, and
reports:
  1. SIM state vs REAL state difference statistics for wrist_roll.pos
     across the whole episode (mean/std/min/max) - is it a roughly
     CONSTANT bias (supports "fixed wrist_roll miscalibration" hypothesis)
     or does it swing with motion (more like noise/no fixed cause)?
  2. SIM's own tracking error (SIM state - REAL action, i.e. does SIM
     track the commanded value) and REAL's own tracking error (REAL state
     - REAL action), the same style of check used for the other joints
     earlier in this investigation, so wrist_roll gets the same scrutiny.

Usage:
    python3 check_wrist_roll_offset.py
"""

import os

import numpy as np
import pandas as pd

SIM_REPO_ID = "Screener2/ExtensionTest_20261110_sim"
REAL_REPO_ID = "Screener2/ExtensionTest_20261110_111513"
SKIP_FRAMES = 30  # 1s at 30fps, same alignment used throughout this investigation

sim_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{SIM_REPO_ID}")
real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{REAL_REPO_ID}")

import glob


def find_data_parquet(root):
    matches = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not matches:
        raise RuntimeError(f"No data parquet found under {root}/data/")
    return matches[0]


sim_df = pd.read_parquet(find_data_parquet(sim_root)).sort_values("frame_index").reset_index(drop=True)
real_df = pd.read_parquet(find_data_parquet(real_root)).sort_values("frame_index").reset_index(drop=True)

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
J = JOINTS.index("wrist_roll.pos")

n = min(len(sim_df), len(real_df) - SKIP_FRAMES)
print(f"Aligning {n} frame pairs (SIM frame k <-> REAL frame k+{SKIP_FRAMES})\n")

sim_state = np.array([sim_df.iloc[k]["observation.state"][J] for k in range(n)])
real_state = np.array([real_df.iloc[k + SKIP_FRAMES]["observation.state"][J] for k in range(n)])
real_action = np.array([real_df.iloc[k + SKIP_FRAMES]["action"][J] for k in range(n)])
sim_action = np.array([sim_df.iloc[k]["action"][J] for k in range(n)])

sim_minus_real = sim_state - real_state
sim_tracking_err = sim_state - real_action   # does SIM track the commanded action?
real_tracking_err = real_state - real_action  # does REAL track its own commanded action?

print("=== wrist_roll: SIM state - REAL state (direct SIM-vs-REAL bias) ===")
print(f"  mean={sim_minus_real.mean():+.3f}  std={sim_minus_real.std():.3f}  "
      f"min={sim_minus_real.min():+.3f}  max={sim_minus_real.max():+.3f}")

print("\n=== wrist_roll: SIM state - REAL commanded action (SIM tracking error) ===")
print(f"  mean={sim_tracking_err.mean():+.3f}  std={sim_tracking_err.std():.3f}  "
      f"min={sim_tracking_err.min():+.3f}  max={sim_tracking_err.max():+.3f}")

print("\n=== wrist_roll: REAL state - REAL commanded action (REAL's own tracking error) ===")
print(f"  mean={real_tracking_err.mean():+.3f}  std={real_tracking_err.std():.3f}  "
      f"min={real_tracking_err.min():+.3f}  max={real_tracking_err.max():+.3f}")

# how much does the bias vary over the episode? bucket into quarters by frame index
quarters = np.array_split(np.arange(n), 4)
print("\n=== SIM - REAL bias by quarter of the episode (constant bias vs. drifting/noisy) ===")
for i, idx in enumerate(quarters):
    vals = sim_minus_real[idx]
    print(f"  Q{i+1} (frames {idx[0]}-{idx[-1]}): mean={vals.mean():+.3f}  std={vals.std():.3f}")

print("""
How to read this:
  - If "SIM state - REAL state" mean is clearly non-zero AND std is small
    relative to the mean (and the per-quarter means all agree in sign and
    rough magnitude), that's a genuine CONSTANT wrist_roll bias between
    SIM and REAL - plausibly a zero-calibration mismatch (SIM's "0 rad"
    wrist_roll position doesn't correspond to the same physical gripper
    orientation as REAL's "0 raw" position), independent of the already-
    known -90/+90 offset in get_mapped_actions_vectorized /
    get_raw_actions_from_radians (which should already cancel out if
    correctly inverse of each other - this checks for a RESIDUAL bias on
    top of that).
  - If the per-quarter means disagree in sign/magnitude, or std is large
    relative to the mean, it's more likely noise/motion-dependent, not a
    fixed miscalibration - and the "shorter-looking SIM gripper" is more
    likely a rendering/projection effect than a real angle bug.
""")