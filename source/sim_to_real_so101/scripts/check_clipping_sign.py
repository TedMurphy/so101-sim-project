"""check_clipping_sign.py — Since the Elbow/Wrist_Pitch USD fix didn't
visibly change the re-recorded sim episodes, find out directly whether the
under-reach in your actual reach trajectories comes from the POSITIVE or
NEGATIVE direction on shoulder_lift / elbow_flex / wrist_flex - rather than
guessing from the synthetic all-joints-at-once extreme test.

For each of these three joints, finds the frames (across every shared
episode) with the largest-magnitude REAL commanded action, and prints the
SIGNED value alongside the paired SIM achieved state - so we can see at a
glance whether your real reach motions are driving these joints toward
+100 (already confirmed fixed) or toward -100 (where we just found a
~10-14 degree shortfall, which looks like an actuator-effort issue rather
than a position-limit issue, and would need a different fix).

Run this AFTER re-recording the sim dataset with the USD fix in place, so
the SIM side reflects current behavior, not the pre-fix recording.

Usage:
    python3 check_clipping_sign.py
"""

import os
import numpy as np
import pandas as pd

real_root = os.path.expanduser(
    "~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_141938"
)
sim_root = os.path.expanduser(
    "~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_sim"
)

real_df = pd.read_parquet(f"{real_root}/data/chunk-000/file-000.parquet")
sim_df = pd.read_parquet(f"{sim_root}/data/chunk-000/file-000.parquet")

SKIP = 30
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
WATCH = ["shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos"]
TOP_N = 10

episodes = sorted(set(sim_df["episode_index"]) & set(real_df["episode_index"]))

rows = []  # one dict per paired frame: ep, k, real_action(6,), sim_state(6,)
for ep in episodes:
    real_ep = real_df[real_df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
    sim_ep = sim_df[sim_df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
    n = min(len(sim_ep), len(real_ep) - SKIP)
    for k in range(n):
        rows.append({
            "ep": ep,
            "k": k,
            "real_action": np.array(real_ep.iloc[k + SKIP]["action"]),
            "sim_state": np.array(sim_ep.iloc[k]["observation.state"]),
        })

print(f"Paired {len(rows)} frames across {len(episodes)} episodes.\n")

for name in WATCH:
    j = JOINTS.index(name)
    # sort all paired frames by |REAL action| for this joint, descending
    ranked = sorted(rows, key=lambda r: abs(r["real_action"][j]), reverse=True)[:TOP_N]

    n_pos = sum(1 for r in rows if r["real_action"][j] > 50)
    n_neg = sum(1 for r in rows if r["real_action"][j] < -50)

    print(f"=== {name} ===")
    print(f"  Frames with REAL action > +50: {n_pos}   Frames with REAL action < -50: {n_neg}")
    print(f"  Top {TOP_N} frames by |REAL action| (signed values shown):")
    print(f"  {'ep':>4s}  {'k':>5s}  {'REAL action':>12s}  {'SIM state':>10s}  {'gap':>8s}")
    for r in ranked:
        real_v = r["real_action"][j]
        sim_v = r["sim_state"][j]
        gap = sim_v - real_v
        print(f"  {r['ep']:4d}  {r['k']:5d}  {real_v:12.2f}  {sim_v:10.2f}  {gap:8.2f}")
    print()

print("""
How to read this:
  If the top-magnitude frames for a joint are mostly POSITIVE and the gap
  there is now small (since the USD fix), that direction is confirmed
  fixed and not your remaining problem.
  If the top-magnitude frames are mostly (or significantly) NEGATIVE and
  the gap is still large, your actual reach motion DOES push that joint
  toward the direction where we found the ~10-14 degree shortfall in
  test_joint_range_live.py - meaning that's likely an actuator
  effort/stiffness issue (not a position limit), and worth raising
  effort_limit_sim / stiffness for that joint in so101.py next.
  If both directions show up with large gaps, both issues may be
  contributing - worth fixing both.
""")