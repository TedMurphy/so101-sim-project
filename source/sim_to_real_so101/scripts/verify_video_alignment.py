#!/usr/bin/env python3
"""
verify_video_alignment.py
==========================
Sanity-checks an augmented dataset built by create_augmented_datasets.py for
video/metadata misalignment introduced by the extract-clip + concat-demuxer
pipeline (as opposed to the single continuous encode used by
replay_episodes.py / record_sim_episodes.py for the original REAL/SIM sets).

What it checks, all from files already on disk (no network, no source
datasets needed):

  1. Row-count consistency: does
         sum(meta/episodes length)  ==  total_frames in meta/info.json
                                     ==  number of rows in data/chunk-000/file-000.parquet
                                     ==  actual decoded frame count of the video (ffprobe)?
     A mismatch here alone proves something is structurally wrong.

  2. Per-frame timestamp drift: ffprobe gives the REAL decoded timestamp of
     every frame in the concatenated video. If the video were truly uniform
     CFR with no duplicated/dropped frames at the clip-concat splice points,
     frame i's timestamp should equal i/fps to within half a frame. This
     script computes, for every episode boundary (from meta/episodes'
     videos/.../from_timestamp column), the actual video frame living at
     that position and reports the drift in frames. Drift that grows with
     episode index (i.e. gets worse later in the file) is the fingerprint of
     concat-seam accumulation.

Usage:
    python3 verify_video_alignment.py --repo_id Screener2/AnchoredCamera_double_real
    python3 verify_video_alignment.py --repo_id Screener2/AnchoredCamera_double_real \
        --root ~/.cache/huggingface/lerobot --out_dir /tmp/align_check

Requires: pandas, pyarrow, ffprobe (system binary). Run this on the machine
that has the dataset cached locally (your Isaac/lerobot box), not in a
sandbox that doesn't have the actual video file.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

VIDEO_CAM = "observation.images.overhead"
VIDEO_TS_COL = f"videos/{VIDEO_CAM}/from_timestamp"


def ffprobe_frame_timestamps(video_path: Path) -> list[float]:
    """Return the decoded presentation timestamp (seconds) of every frame."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "csv=p=0",
        str(video_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {r.stderr[:500]}")
    out = []
    for line in r.stdout.strip().splitlines():
        line = line.strip()
        if not line or line == "N/A":
            continue
        try:
            out.append(float(line))
        except ValueError:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", required=True,
                     help="e.g. Screener2/AnchoredCamera_double_real")
    ap.add_argument("--root", default=str(Path.home() / ".cache" / "huggingface" / "lerobot"))
    args = ap.parse_args()

    local = Path(args.root) / args.repo_id
    if not local.exists():
        sys.exit(f"Dataset not found locally at {local} — download/cache it first.")

    info_path = local / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    fps = info["fps"]
    declared_total_frames = info["total_frames"]

    eps_path = local / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    eps_df = pd.read_parquet(eps_path).sort_values("episode_index").reset_index(drop=True)
    sum_ep_lengths = int(eps_df["length"].sum())

    data_path = local / "data" / "chunk-000" / "file-000.parquet"
    data_df = pd.read_parquet(data_path)
    n_data_rows = len(data_df)

    video_path = local / "videos" / VIDEO_CAM / "chunk-000" / "file-000.mp4"
    print(f"[1/2] Row-count consistency check")
    print(f"      meta/info.json total_frames        = {declared_total_frames}")
    print(f"      sum(meta/episodes.length)           = {sum_ep_lengths}")
    print(f"      data/chunk-000/file-000.parquet rows = {n_data_rows}")
    print(f"      Probing actual video frame count ({video_path.name}) …")
    frame_ts = ffprobe_frame_timestamps(video_path)
    n_video_frames = len(frame_ts)
    print(f"      actual decoded video frames          = {n_video_frames}")

    ok = (declared_total_frames == sum_ep_lengths == n_data_rows == n_video_frames)
    if ok:
        print("      ✓ All four counts agree.\n")
    else:
        print("      ✗ MISMATCH — these should all be identical. This alone can "
              "explain corrupted training (video/metadata disagree on how many "
              "frames exist, so some sampled rows almost certainly point at the "
              "wrong frame).\n")

    print(f"[2/2] Per-episode boundary timestamp drift (fps={fps})")
    print(f"      For each episode's declared start, checking how far the "
          f"ACTUAL video frame at that timestamp is from the expected one.")
    print(f"      {'ep':>4}  {'declared_from_ts':>17}  {'expected_frame':>14}  "
          f"{'actual_frame_ts':>16}  {'drift_frames':>12}")

    max_abs_drift = 0.0
    drift_rows = []
    for _, row in eps_df.iterrows():
        ep_idx = int(row["episode_index"])
        from_ts = float(row[VIDEO_TS_COL])
        expected_frame_idx = round(from_ts * fps)
        if expected_frame_idx >= len(frame_ts):
            print(f"      ep{ep_idx:02d}: expected frame index {expected_frame_idx} "
                  f"is beyond the video's {len(frame_ts)} frames — video is SHORTER "
                  f"than the metadata claims.")
            continue
        actual_ts = frame_ts[expected_frame_idx]
        drift_frames = (actual_ts - from_ts) * fps
        max_abs_drift = max(max_abs_drift, abs(drift_frames))
        drift_rows.append((ep_idx, drift_frames))
        flag = "  <-- " if abs(drift_frames) > 0.5 else ""
        print(f"      {ep_idx:4d}  {from_ts:17.4f}  {expected_frame_idx:14d}  "
              f"{actual_ts:16.4f}  {drift_frames:12.2f}{flag}")

    print(f"\n      Max |drift| across all episode boundaries: {max_abs_drift:.2f} frames")
    if max_abs_drift > 0.5:
        print("      ✗ Drift exceeds half a frame somewhere — image/action pairing "
              "is measurably wrong for at least one episode. Check whether drift "
              "GROWS with episode_index (concat-seam accumulation) by scanning the "
              "table above.")
    else:
        print("      ✓ No meaningful drift detected at any episode boundary.")


if __name__ == "__main__":
    main()