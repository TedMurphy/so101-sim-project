#!/usr/bin/env python3
"""
Find which episode(s) in a local LeRobot v3.0 dataset have a mismatch between
their stored `length` (frame count) and the frame range implied by
`from_timestamp` / `to_timestamp` * fps.

This is the exact check that crashes `lerobot-edit-dataset --operation.type
delete_episodes` inside `_copy_and_reindex_videos()` in dataset_tools.py:

    from_frame = round(src_ep[f"videos/{video_key}/from_timestamp"] * fps)
    to_frame   = round(src_ep[f"videos/{video_key}/to_timestamp"] * fps)
    assert src_ep["length"] == to_frame - from_frame

That assertion only ever runs for a video file that is "mixed" - i.e. a
single physical video file that contains BOTH an episode you're keeping and
an episode you're deleting. Files that are entirely kept or entirely deleted
are just copied/dropped whole and never hit this check. So the crash doesn't
necessarily implicate one of the episodes you asked to delete - it can just
as easily be a mismatch in one of the episodes you're keeping, if it happens
to share a video file with a deleted one.

This script:
  1. Walks every episode and flags any stored-length vs computed-length
     mismatch (mirrors the assertion above, but doesn't stop at the first one
     - it reports all of them).
  2. Groups episodes by the physical video file they live in, per camera/
     video_key, so you can see which files are "mixed" and cross-reference
     that against the mismatch list.
  3. Optionally, if you pass --delete_indices, tells you specifically which
     of those files your intended delete operation would touch, and whether
     any of them contain a mismatched episode.

Usage:
    python find_bad_episodes.py --repo_id Screener2/AnchoredCamera_20261028_141938
    python find_bad_episodes.py --repo_id Screener2/AnchoredCamera_20261028_141938 \
        --delete_indices "1,3,10,14"

If the dataset isn't in the default HF_LEROBOT_HOME cache (or if loading via
repo_id tries to reach the Hub and you want to force local-only), pass
--root pointing directly at the dataset's folder on disk, e.g.:
    --root ~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_141938
"""

import argparse
from collections import defaultdict

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def parse_indices(s):
    s = s.strip().strip("[]")
    return [int(x) for x in s.replace(",", " ").split()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", required=True)
    parser.add_argument("--root", default=None, help="Optional explicit local dataset root (bypasses Hub lookup)")
    parser.add_argument(
        "--delete_indices",
        default=None,
        help='Episode indices you intend to delete, e.g. "1,3,10,14" or "[1,3,10,14]"',
    )
    parser.add_argument(
        "--dump",
        action="store_true",
        help="Print a full per-episode table (length, from_timestamp, to_timestamp, computed "
        "frames, diff, and the time gap to the next episode's from_timestamp). Uses the first "
        "video_key only - fine for single-camera datasets.",
    )
    args = parser.parse_args()

    print(f"Loading dataset metadata for {args.repo_id} ...")
    dataset = LeRobotDataset(repo_id=args.repo_id, root=args.root)
    meta = dataset.meta

    fps = meta.fps
    video_keys = meta.video_keys
    total_episodes = meta.total_episodes

    print(f"fps = {fps}, total_episodes = {total_episodes}, video_keys = {video_keys}\n")

    if not video_keys:
        print("This dataset has no video keys - the length-mismatch check doesn't apply here.")
        return

    if meta.episodes is None:
        from lerobot.datasets.utils import load_episodes

        meta.episodes = load_episodes(meta.root)

    # --- 1) per-episode length-vs-timestamp mismatch check ---
    mismatches = []  # (ep_idx, video_key, stored_len, computed_len, diff)
    for ep_idx in range(total_episodes):
        ep = meta.episodes[ep_idx]
        for video_key in video_keys:
            from_ts_key = f"videos/{video_key}/from_timestamp"
            to_ts_key = f"videos/{video_key}/to_timestamp"
            if from_ts_key not in ep or to_ts_key not in ep:
                continue
            from_frame = round(ep[from_ts_key] * fps)
            to_frame = round(ep[to_ts_key] * fps)
            computed_len = to_frame - from_frame
            stored_len = ep["length"]
            if stored_len != computed_len:
                mismatches.append((ep_idx, video_key, stored_len, computed_len, stored_len - computed_len))

    print("=" * 78)
    if mismatches:
        print(f"FOUND {len(mismatches)} episode/video-key length mismatch(es):\n")
        print(f"{'episode':>8}  {'video_key':<26} {'stored_len':>10} {'computed_len':>13} {'diff':>6}")
        for ep_idx, video_key, stored_len, computed_len, diff in mismatches:
            print(f"{ep_idx:>8}  {video_key:<26} {stored_len:>10} {computed_len:>13} {diff:>6}")
    else:
        print("No length mismatches found for ANY episode - stored `length` matches")
        print("round(to_timestamp*fps) - round(from_timestamp*fps) everywhere.")
        print("(That would mean this specific check isn't the cause of your crash -")
        print(" worth double-checking the exact traceback/episode indices again.)")
    print("=" * 78)

    mismatched_eps = {m[0] for m in mismatches}

    # --- 2) group episodes by physical video file, per video_key ---
    print("\nEpisode -> video file grouping (per video_key):\n")
    file_groups = {}  # video_key -> {(chunk_idx, file_idx): [ep indices]}
    for video_key in video_keys:
        chunk_key = f"videos/{video_key}/chunk_index"
        file_key = f"videos/{video_key}/file_index"
        file_to_eps = defaultdict(list)
        for ep_idx in range(total_episodes):
            ep = meta.episodes[ep_idx]
            if chunk_key in ep and file_key in ep:
                file_to_eps[(ep[chunk_key], ep[file_key])].append(ep_idx)
        file_groups[video_key] = file_to_eps

        print(f"  [{video_key}]")
        for (chunk_idx, file_idx), eps in sorted(file_to_eps.items()):
            flagged = [e for e in eps if e in mismatched_eps]
            flag_str = f"  <-- contains mismatched episode(s) {flagged}" if flagged else ""
            print(f"    chunk {chunk_idx}, file {file_idx}: episodes {eps}{flag_str}")
        print()

    # --- 3) optional: cross-check against a specific intended delete set ---
    if args.delete_indices:
        delete_set = set(parse_indices(args.delete_indices))
        print("=" * 78)
        print(f"Checking your intended delete set {sorted(delete_set)} against the file groups:\n")
        any_risk = False
        for video_key, file_to_eps in file_groups.items():
            for (chunk_idx, file_idx), eps in sorted(file_to_eps.items()):
                eps_set = set(eps)
                overlap_delete = eps_set & delete_set
                overlap_keep = eps_set - delete_set
                if overlap_delete and overlap_keep:
                    # this file is "mixed" w.r.t. the intended delete
                    risky_kept = overlap_keep & mismatched_eps
                    if risky_kept:
                        any_risk = True
                        print(
                            f"  [{video_key}] chunk {chunk_idx}, file {file_idx}: "
                            f"MIXED file - deleting {sorted(overlap_delete)} would re-encode "
                            f"kept episode(s) {sorted(overlap_keep)}, and {sorted(risky_kept)} "
                            f"has/have a length mismatch -> THIS is almost certainly what crashes."
                        )
                    else:
                        print(
                            f"  [{video_key}] chunk {chunk_idx}, file {file_idx}: mixed file, "
                            f"deleting {sorted(overlap_delete)} keeps {sorted(overlap_keep)} "
                            f"(no known mismatch there - should be fine)."
                        )
        if not any_risk:
            print(
                "\n  No mixed file in your intended delete set touches a mismatched episode. "
                "If the crash still happens, the mismatch may be in an episode not covered "
                "by this pass, or something else is going on."
            )
        print("=" * 78)

    # --- 4) optional: full raw boundary table, to see the actual gap pattern ---
    if args.dump:
        video_key = video_keys[0]
        from_ts_key = f"videos/{video_key}/from_timestamp"
        to_ts_key = f"videos/{video_key}/to_timestamp"

        print(f"\nFull episode boundary table (video_key = {video_key}):\n")
        header = f"{'ep':>4} {'length':>7} {'from_ts':>10} {'to_ts':>10} {'computed':>9} {'diff':>6} {'gap_to_next':>12}"
        print(header)
        print("-" * len(header))
        for ep_idx in range(total_episodes):
            ep = meta.episodes[ep_idx]
            from_ts = ep[from_ts_key]
            to_ts = ep[to_ts_key]
            computed = round(to_ts * fps) - round(from_ts * fps)
            diff = ep["length"] - computed
            gap_str = ""
            if ep_idx + 1 < total_episodes:
                next_from_ts = meta.episodes[ep_idx + 1][from_ts_key]
                gap_str = f"{next_from_ts - to_ts:.4f}"
            print(
                f"{ep_idx:>4} {ep['length']:>7} {from_ts:>10.4f} {to_ts:>10.4f} "
                f"{computed:>9} {diff:>6} {gap_str:>12}"
            )


if __name__ == "__main__":
    main()