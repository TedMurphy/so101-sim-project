#!/usr/bin/env python3
"""
check_row_timestamp.py
=======================
One focused question: does the per-ROW "timestamp" column in the data
parquet (the field LeRobotDataset actually uses, at training time, to seek
the correct frame in the shared chunk video — separate from, and NOT
necessarily the same as, meta/episodes' from_timestamp/to_timestamp, which
only the HF web viewer and our own verify_*.py scripts have checked so far)
get reset when create_augmented_datasets.py reindexes a duplicated episode
into a new position?

If "timestamp" is RELATIVE to each episode's own start (0.0, 1/fps, 2/fps, …)
then it's fine as-is regardless of where the episode moved to — no bug.

If "timestamp" is ABSOLUTE (reflecting the episode's original position in the
SOURCE REAL video), then it was never updated when we rebuilt the video, and
both duplicate occurrences carry a STALE absolute position pointing into the
old source layout — which would make LeRobotDataset load the WRONG video
frames during actual training, completely undetected by the meta-boundary
checks we've already run (those all passed).

Usage:
    python3 check_row_timestamp.py \\
        --real_root        ~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_141938 \\
        --double_real_root ~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_double_real \\
        --orig_episode 0 --new_episodes 17 18
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--real_root", required=True)
ap.add_argument("--double_real_root", required=True)
ap.add_argument("--orig_episode", type=int, required=True,
                help="original REAL episode_index to check")
ap.add_argument("--new_episodes", type=int, nargs="+", required=True,
                help="the double_real episode_index values this original episode landed at "
                     "(from the earlier verify_duplicate_integrity.py output, e.g. 17 18)")
ap.add_argument("--n_rows", type=int, default=5, help="how many rows to print from each")
args = ap.parse_args()

real_root = Path(args.real_root).expanduser()
dr_root = Path(args.double_real_root).expanduser()

real_data = pd.read_parquet(real_root / "data" / "chunk-000" / "file-000.parquet")
dr_data = pd.read_parquet(dr_root / "data" / "chunk-000" / "file-000.parquet")

print(f"Columns in data parquet: {list(real_data.columns)}\n")

ts_cols = [c for c in real_data.columns if "timestamp" in c.lower()]
print(f"Column(s) with 'timestamp' in the name: {ts_cols}\n")

real_ep = (real_data[real_data["episode_index"] == args.orig_episode]
           .sort_values("frame_index").reset_index(drop=True))
print(f"=== REAL episode {args.orig_episode} — first {args.n_rows} rows ===")
cols_to_show = ["episode_index", "frame_index"] + ts_cols
print(real_ep[cols_to_show].head(args.n_rows).to_string(index=False))

for new_idx in args.new_episodes:
    dr_ep = (dr_data[dr_data["episode_index"] == new_idx]
             .sort_values("frame_index").reset_index(drop=True))
    print(f"\n=== double_real episode {new_idx} (should be a duplicate of REAL ep {args.orig_episode}) "
          f"— first {args.n_rows} rows ===")
    print(dr_ep[cols_to_show].head(args.n_rows).to_string(index=False))

print("""
How to read this:
  - If the timestamp column's values for double_real's episode(s) are small
    and RELATIVE (0.0, 0.0333, 0.0667, ... — i.e. restart near 0 regardless
    of where the episode sits in the new video), this is fine: nothing to fix.
  - If double_real's timestamp values are the SAME large absolute numbers as
    the ORIGINAL REAL episode's own position in the source video (not reset
    to match this episode's new position), that's the bug: LeRobotDataset
    would seek to the wrong spot in the rebuilt video during training.
""")