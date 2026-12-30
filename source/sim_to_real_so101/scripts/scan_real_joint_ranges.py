"""scan_real_joint_ranges.py — Scan the ENTIRE real dataset (every episode,
every frame — not just a 30-frame warm-up window) and report the true min/
max recorded value for every joint, in degrees.

Why: run_agent_in_sim.py's [WARMUP-CLIP] diagnostic showed the Pitch
(shoulder) joint's recorded real action hitting ~-103 deg on two different
episodes (0 and 1), while this sim's current USD joint limit for Pitch is
-100 deg — so every episode's warm-up silently clips Pitch at the same
spot, degrades the arm's manipulability for the rest of the episode, and
(per Ted, via screenshot) visibly drags the gripper toward vertical instead
of the horizontal orientation used throughout this project's real
teleop/policy work.

Before widening Pitch's limit in the USD asset (the same way
fix_elbow_wristpitch_limits.py already did for Elbow/Wrist_Pitch), we want
the TRUE required range across the whole dataset, not just two anecdotal
episodes — so we don't under-widen (leaving some other episode still
clipped) or guess an arbitrary, unjustified new value.

This script is pure pandas/pyarrow — no Isaac Sim / isaaclab imports, no
AppLauncher — so it runs fast with plain python3 (no need for
./isaaclab.sh -p, though that interpreter works fine too since it's a
superset).

Usage:
    python3 scan_real_joint_ranges.py --repo-id Screener2/AllWhiteRobot_Sim
"""

import argparse
import glob
import os

import pandas as pd

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]

parser = argparse.ArgumentParser()
parser.add_argument("--repo-id", type=str, default="Screener2/AllWhiteRobot_Sim")
parser.add_argument("--real-root", type=str, default=None,
                     help="Override the dataset root (defaults to ~/.cache/huggingface/lerobot/<repo-id>)")
args = parser.parse_args()

real_root = args.real_root or os.path.expanduser(f"~/.cache/huggingface/lerobot/{args.repo_id}")
if not os.path.isdir(real_root):
    raise SystemExit(f"[ERROR] Dataset root not found: {real_root}")

meta_pq = os.path.join(real_root, "meta", "episodes", "chunk-000", "file-000.parquet")
episode_indices = sorted(pd.read_parquet(meta_pq)["episode_index"].unique().tolist())
print(f"[INFO] Dataset: {real_root}")
print(f"[INFO] Found {len(episode_indices)} episodes: {episode_indices}")

# Cache parquet files per chunk so we don't re-read the same file for every episode.
_df_cache = {}


def load_full_episode_actions(episode_idx: int):
    chunk_idx = episode_idx // 500
    candidates = [
        f"{real_root}/data/chunk-000/file-000.parquet",
        f"{real_root}/data/chunk-{chunk_idx:03d}/file-000.parquet",
        f"{real_root}/data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet",
        f"{real_root}/data/chunk-000/episode_{episode_idx:06d}.parquet",
    ]
    for p in candidates:
        if p not in _df_cache and os.path.exists(p):
            _df_cache[p] = pd.read_parquet(p)
        if p in _df_cache and episode_idx in _df_cache[p]["episode_index"].values:
            df = _df_cache[p]
            ep_df = df[df["episode_index"] == episode_idx].sort_values("frame_index")
            return [row["action"] for _, row in ep_df.iterrows()]
    for p in sorted(glob.glob(f"{real_root}/data/**/*.parquet", recursive=True)):
        if p not in _df_cache:
            _df_cache[p] = pd.read_parquet(p)
        if episode_idx in _df_cache[p]["episode_index"].values:
            df = _df_cache[p]
            ep_df = df[df["episode_index"] == episode_idx].sort_values("frame_index")
            return [row["action"] for _, row in ep_df.iterrows()]
    raise RuntimeError(f"Episode {episode_idx} not found in any parquet under {real_root}/data/")


mins = [float("inf")] * 6
maxs = [float("-inf")] * 6
min_ep = [None] * 6
max_ep = [None] * 6
total_frames = 0

for ep_idx in episode_indices:
    actions = load_full_episode_actions(ep_idx)
    total_frames += len(actions)
    for act in actions:
        for j in range(6):
            v = float(act[j])
            if v < mins[j]:
                mins[j] = v
                min_ep[j] = ep_idx
            if v > maxs[j]:
                maxs[j] = v
                max_ep[j] = ep_idx

print(f"[INFO] Scanned {total_frames} total frames across {len(episode_indices)} episodes.\n")
print(f"{'joint':14s}  {'min (deg)':>12s}  {'(episode)':>10s}  {'max (deg)':>12s}  {'(episode)':>10s}")
for j, name in enumerate(JOINT_NAMES):
    print(f"{name:14s}  {mins[j]:12.2f}  {min_ep[j]:>10}  {maxs[j]:12.2f}  {max_ep[j]:>10}")

print("\n[INFO] Compare these to the sim's current USD joint limits (run print_sim_joint_limits.py).")
print("       Any min/max here that falls outside the sim's configured limit for that joint will get")
print("       silently clamped every time it's replayed in sim, regardless of which episode hits it.")