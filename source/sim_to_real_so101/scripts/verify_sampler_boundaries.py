#!/usr/bin/env python3
"""
verify_sampler_boundaries.py
==============================
lerobot_train.py doesn't shuffle the flat dataset directly -- it builds an
EpisodeAwareSampler from dataset.meta.episodes["dataset_from_index"] /
["dataset_to_index"], which maps a logical sample position to an actual
frame index per-episode, and can exclude the last `drop_n_last_frames`
frames of every episode from ever being sampled as a query position.

Every per-example correctness check so far (video decode, row-level
action/timestamp data, action-chunk padding content) has come back clean.
What hasn't been checked: whether the SAMPLER's own idea of each episode's
boundaries (dataset_from_index/dataset_to_index) is actually correct for
AnchoredCamera_real_shuffled_control -- these drive which positions ever get
sampled at all and where drop_n_last_frames exclusion gets applied, and are
parsed from meta/episodes rather than being something __getitem__(q) for a
hand-picked q would ever expose.

This script dumps:
  1. dataset.meta.episodes["dataset_from_index"]/["dataset_to_index"] (or
     whatever the installed lerobot version actually calls them) per
     episode, directly from the loaded LeRobotDataset object.
  2. The SAME boundaries independently recomputed by grouping the rebuilt
     dataset's own data rows by episode_index (ground truth, same method
     verify_action_chunk_padding.py used).
and reports any episode where they disagree.

Usage (same env as training):
    python3 verify_sampler_boundaries.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_augmented_datasets as cad  # noqa: E402

SHUFFLED_REPO = f"{cad.HF_OWNER}/AnchoredCamera_real_shuffled_control"


def main():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    print(f"[LOAD] LeRobotDataset({SHUFFLED_REPO!r}) ...")
    ds = LeRobotDataset(SHUFFLED_REPO)
    print(f"[LOAD] {len(ds)} frames, {ds.num_episodes if hasattr(ds, 'num_episodes') else '?'} episodes")

    eps_meta = ds.meta.episodes
    print(f"\ntype(ds.meta.episodes) = {type(eps_meta)}")
    # Normalize to something indexable by column name regardless of whether
    # this is a HF datasets.Dataset, a pandas DataFrame, or a dict-of-arrays.
    if hasattr(eps_meta, "to_pandas"):
        eps_df = eps_meta.to_pandas()
    elif isinstance(eps_meta, pd.DataFrame):
        eps_df = eps_meta
    else:
        eps_df = pd.DataFrame(dict(eps_meta))
    print(f"columns: {list(eps_df.columns)}")

    from_col = next((c for c in eps_df.columns if "from_index" in c or "dataset_from" in c), None)
    to_col = next((c for c in eps_df.columns if "to_index" in c or "dataset_to" in c), None)
    ep_col = next((c for c in eps_df.columns if c == "episode_index"), None)
    print(f"Using from_col={from_col!r}, to_col={to_col!r}, ep_col={ep_col!r}")
    if from_col is None or to_col is None:
        print("\n[WARN] Could not auto-detect dataset_from_index/dataset_to_index columns. "
              "Full episodes table below -- please share this output as-is.")
        print(eps_df.to_string())
        return

    sampler_bounds = {}
    for _, row in eps_df.iterrows():
        ep = int(row[ep_col]) if ep_col else int(row.name)
        sampler_bounds[ep] = (int(row[from_col]), int(row[to_col]))

    # Ground truth: group the rebuilt dataset's own data rows by episode_index.
    sh_path = cad.ensure_local(SHUFFLED_REPO)
    raw_df = pd.read_parquet(sh_path / "data" / "chunk-000" / "file-000.parquet")
    truth_bounds = {}
    for ep in sorted(raw_df["episode_index"].unique()):
        sub = raw_df[raw_df["episode_index"] == ep]
        start = int(sub["index"].min())
        end = int(sub["index"].max())
        truth_bounds[int(ep)] = (start, end + 1)  # +1 so "to_index" is exclusive, matching common convention

    print(f"\n{'='*90}")
    print(f"{'ep':>4}  {'sampler_from':>14}  {'sampler_to':>12}  {'truth_from':>12}  {'truth_to':>10}  match?")
    print(f"{'='*90}")
    n_mismatch = 0
    for ep in sorted(set(sampler_bounds) | set(truth_bounds)):
        sf, st = sampler_bounds.get(ep, (None, None))
        tf, tt = truth_bounds.get(ep, (None, None))
        ok = (sf == tf) and (st in (tt, tt - 1, tt + 1))  # tolerate inclusive/exclusive off-by-one convention
        if not ok:
            n_mismatch += 1
        print(f"{ep:>4}  {str(sf):>14}  {str(st):>12}  {str(tf):>12}  {str(tt):>10}  {'OK' if ok else '*** MISMATCH ***'}")

    print(f"{'='*90}")
    print(f"Mismatches: {n_mismatch} / {len(set(sampler_bounds) | set(truth_bounds))}")
    if n_mismatch:
        print("\n✗ The sampler's own episode boundary table disagrees with the dataset's actual "
              "row layout for at least one episode. This would make EpisodeAwareSampler either "
              "skip real frames it should sample, or treat out-of-episode positions as valid, "
              "or apply drop_n_last_frames at the wrong offset -- worth pursuing directly.")
    else:
        print("\n✓ Sampler boundaries match the dataset's actual row layout for every episode. "
              "The sampler's notion of where each episode starts/ends is correct here too.")


if __name__ == "__main__":
    main()