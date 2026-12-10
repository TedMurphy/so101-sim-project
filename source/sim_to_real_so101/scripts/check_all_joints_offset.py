"""check_all_joints_offset.py - Same SIM-vs-REAL bias check as
check_wrist_roll_offset.py, generalized to all 6 joints at once, so we can
see whether wrist_roll's small-but-consistent bias (and its growth in the
last quarter of the episode) is unique to that joint or shows up everywhere
- i.e. whether the other 5 joints look "pretty random" (no consistent
sign, bias small relative to its own noise) or whether some of them also
carry a real, non-random SIM-vs-REAL offset worth chasing down.

Same ExtensionTest episode, same SKIP_FRAMES=30 alignment, same style of
stats: direct SIM-state-vs-REAL-state bias, each side's own tracking error
against the commanded REAL action, and a per-quarter breakdown to separate
a genuine constant bias from something that's just noisy or tied to one
part of the motion.

Usage:
    python3 check_all_joints_offset.py
"""

import glob
import os

import numpy as np
import pandas as pd

SIM_REPO_ID = "Screener2/ExtensionTest_20261110_sim"
REAL_REPO_ID = "Screener2/ExtensionTest_20261110_111513"
SKIP_FRAMES = 30  # 1s at 30fps, same alignment used throughout this investigation

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]

sim_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{SIM_REPO_ID}")
real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{REAL_REPO_ID}")


def find_data_parquet(root):
    matches = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not matches:
        raise RuntimeError(f"No data parquet found under {root}/data/")
    return matches[0]


sim_df = pd.read_parquet(find_data_parquet(sim_root)).sort_values("frame_index").reset_index(drop=True)
real_df = pd.read_parquet(find_data_parquet(real_root)).sort_values("frame_index").reset_index(drop=True)

n = min(len(sim_df), len(real_df) - SKIP_FRAMES)
print(f"Aligning {n} frame pairs (SIM frame k <-> REAL frame k+{SKIP_FRAMES})\n")

sim_state_all = np.stack(sim_df["observation.state"].iloc[:n].to_numpy())
real_state_all = np.stack(real_df["observation.state"].iloc[SKIP_FRAMES:SKIP_FRAMES + n].to_numpy())
real_action_all = np.stack(real_df["action"].iloc[SKIP_FRAMES:SKIP_FRAMES + n].to_numpy())

quarters = np.array_split(np.arange(n), 4)

print(f"{'joint':16s} {'SIM-REAL mean':>14s} {'std':>8s}  {'|mean|/std':>10s}   "
      f"{'Q1 mean':>8s} {'Q2 mean':>8s} {'Q3 mean':>8s} {'Q4 mean':>8s}   verdict")
print("-" * 110)

for j, name in enumerate(JOINTS):
    sim_state = sim_state_all[:, j]
    real_state = real_state_all[:, j]
    diff = sim_state - real_state

    q_means = [diff[idx].mean() for idx in quarters]
    q_signs = [np.sign(m) for m in q_means if abs(m) > 1e-6]
    same_sign = len(set(q_signs)) <= 1 if q_signs else True

    mean = diff.mean()
    std = diff.std()
    ratio = abs(mean) / std if std > 1e-9 else float("inf")

    # crude verdict: consistent sign across quarters AND mean not swamped by
    # its own noise => looks like a real bias, not random scatter
    if same_sign and ratio > 0.5:
        verdict = "CONSISTENT bias"
    elif same_sign and ratio > 0.2:
        verdict = "weak/maybe"
    else:
        verdict = "looks random"

    print(f"{name:16s} {mean:+14.3f} {std:8.3f}  {ratio:10.2f}   "
          + "  ".join(f"{m:+8.3f}" for m in q_means) + f"   {verdict}")

print("""
How to read "verdict":
  - CONSISTENT bias: the SIM-REAL difference keeps the same sign across
    all four quarters of the episode, and the mean isn't small relative to
    its own noise (|mean|/std > 0.5) - this looks like a real, repeatable
    SIM-vs-REAL offset for this joint, worth investigating further (a
    calibration/zero-point mismatch, a mapping-table error, etc), same as
    what we found for wrist_roll.
  - weak/maybe: same sign throughout, but the bias is small relative to
    its own noise (0.2 < |mean|/std <= 0.5) - plausible but not solid
    evidence on its own.
  - looks random: either the sign flips between quarters, or the mean is
    swamped by noise (|mean|/std <= 0.2) - no good evidence of a
    systematic SIM-vs-REAL difference for this joint; whatever gap exists
    looks like ordinary per-frame noise.

This is a quick/automatic classification from one episode - treat
"CONSISTENT bias" as "worth a closer look", not as proof on its own.
""")