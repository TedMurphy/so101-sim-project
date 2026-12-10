"""
Tests hypotheses #1 (fixed angular zero-offset on some joint) and #2 (joint
limit / soft-limit clipping) in ONE pass, using only the parquet files
already on disk - no Isaac Sim needed, plain python3.

Why this works for #1 (offset):
  Our earlier REAL-vs-SIM comparisons (test_joints_ep3/ep8) compare
  REAL's raw action against SIM's raw-degree-equivalent action/state -
  i.e. both sides already pass through get_mapped_actions_vectorized /
  get_raw_actions_from_radians, which are exact inverses of each other
  for every joint EXCEPT the deliberate wrist_roll -90/+90 pair. So if
  some OTHER joint has an uncorrected offset baked into the actual sim
  physical pose (something the mapping functions don't know about),
  it would NOT show up as a REAL-action-vs-SIM-state mismatch, because
  both numbers are just round-tripping the same convention. It WOULD
  show up here, because we're regressing SIM's achieved state against
  REAL's raw commanded action across the FULL swing of many episodes:
  a real uncorrected offset shows up as a nonzero intercept (the fit
  line is shifted up/down, not just noisy).

Why this works for #2 (clipping):
  If PhysX's actual joint limit on some link is tighter than the range
  SO101_USD_MAPPING assumes it's scaling into, the achieved angle will
  track the commanded one closely at small-to-medium magnitudes, then
  flatten out (stop increasing) as the commanded magnitude approaches
  the extremes. We check for this directly by binning frames into
  magnitude quartiles (by |REAL action|) and comparing the SIM-state
  vs REAL-action gap in the lowest-magnitude bin against the
  highest-magnitude bin - a gap that's small normally but blows up
  specifically in the top bin is the clipping signature.

Usage:
    python3 check_offset_and_clipping.py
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

SKIP = 30  # SKIP_FRAMES in record_sim_episodes.py - SIM k <-> REAL k+SKIP
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
# Nominal full-swing bound in REAL's own raw units, used only to flag
# "near the edge" frames for the clipping check (gripper is 0-100, the
# other five are -100..100 in this convention).
NOMINAL_MAX = {"shoulder_pan.pos": 100, "shoulder_lift.pos": 100,
               "elbow_flex.pos": 100, "wrist_flex.pos": 100,
               "wrist_roll.pos": 100, "gripper.pos": 100}

episodes = sorted(set(sim_df["episode_index"]) & set(real_df["episode_index"]))
print(f"Found {len(episodes)} episodes present in both datasets: {episodes}\n")

real_actions = []  # what was commanded (REAL's own raw units)
sim_states = []    # what SIM actually achieved, converted back to the
                    # same raw-unit space via get_raw_actions_from_radians
                    # (this already happened when the dataset was recorded -
                    # we're just reading observation.state here)

for ep in episodes:
    real_ep = real_df[real_df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
    sim_ep = sim_df[sim_df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
    n = min(len(sim_ep), len(real_ep) - SKIP)
    if n <= 0:
        continue
    for k in range(n):
        real_actions.append(np.array(real_ep.iloc[k + SKIP]["action"]))
        sim_states.append(np.array(sim_ep.iloc[k]["observation.state"]))

real_actions = np.stack(real_actions)  # (N, 6)
sim_states = np.stack(sim_states)      # (N, 6)
N = len(real_actions)
print(f"Paired {N} frames across all episodes.\n")

print(f"{'joint':16s}  {'slope':>7s}  {'intercept':>10s}  "
      f"{'gap_Q1':>8s}  {'gap_Q2':>8s}  {'gap_Q3':>8s}  {'gap_Q4':>8s}  "
      f"{'max|sim|':>9s}  {'verdict'}")

for j, name in enumerate(JOINTS):
    x = real_actions[:, j]
    y = sim_states[:, j]

    slope, intercept = np.polyfit(x, y, 1)

    gap = y - x  # raw achieved-minus-commanded, same units throughout
    abs_x = np.abs(x)
    q = np.quantile(abs_x, [0.25, 0.5, 0.75])
    bins = np.digitize(abs_x, q)  # 0=Q1(smallest mag) .. 3=Q4(largest mag)
    gap_by_q = [np.mean(np.abs(gap[bins == b])) for b in range(4)]

    max_abs_sim = np.max(np.abs(y))

    verdicts = []
    if abs(intercept) > 3.0 and abs(slope - 1.0) < 0.15:
        verdicts.append(f"OFFSET suspected (intercept={intercept:+.1f} deg)")
    if gap_by_q[3] > 3.0 and gap_by_q[3] > 2.5 * max(gap_by_q[0], 0.3):
        verdicts.append(f"CLIPPING suspected (gap jumps to {gap_by_q[3]:.1f} at high magnitude)")
    verdict = "; ".join(verdicts) if verdicts else "looks OK"

    print(f"{name:16s}  {slope:7.3f}  {intercept:10.2f}  "
          f"{gap_by_q[0]:8.2f}  {gap_by_q[1]:8.2f}  {gap_by_q[2]:8.2f}  {gap_by_q[3]:8.2f}  "
          f"{max_abs_sim:9.2f}  {verdict}")

print("""
How to read this:
  slope/intercept: straight-line fit of SIM achieved state vs REAL
    commanded action, across every frame of every shared episode.
    slope should be ~1.0; intercept should be ~0. A clean joint with
    neither a scale nor an offset problem looks like slope=1.00,
    intercept=0.00.
  gap_Q1..Q4: mean |achieved - commanded|, binned from smallest (Q1)
    to largest (Q4) commanded magnitude. A joint with NO problem has
    all four roughly equal and small (just tracking noise). A joint
    that's being clipped will have a small gap in Q1-Q3 and a much
    bigger one in Q4 - because clipping only bites once the commanded
    angle nears the physical limit.
  max|sim|: the largest magnitude SIM's achieved state ever reaches
    for that joint, in REAL's own raw units. If this tops out well
    short of 100 (or well short of whatever REAL itself reaches for
    that joint - check the REAL side with the same script by swapping
    x and y) across the whole dataset, that's independent evidence the
    joint is pinned at a tighter limit than intended.
""")