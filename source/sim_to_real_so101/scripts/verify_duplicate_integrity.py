#!/usr/bin/env python3
"""
verify_duplicate_integrity.py
==============================
double_real is built from `[("real", i) for i in range(15)] * 2` then shuffled
— i.e. it contains ZERO new data, just each of the 15 REAL episodes appearing
TWICE. If the pipeline is correct, both occurrences of a given original
episode must show exactly the same image + action content, at every matching
within-episode frame, as the original REAL dataset. This script recomputes
the exact (seed-determined, reproducible) shuffle create_augmented_datasets.py
used, then for each of the 15 original episodes:

  1. Finds both new episode_index values double_real placed it at.
  2. Samples a few frames (first / middle / last) from that episode.
  3. Extracts the corresponding frame from:
       - the ORIGINAL REAL video, at the original episode's position
       - occurrence A's position in the double_real video
       - occurrence B's position in the double_real video
     and reports the mean absolute pixel difference between ORIGINAL and each
     occurrence (saves PNGs so you can eyeball them too).
  4. Compares the "action" array at the same within-episode frame_index across
     all three (should be bit-identical / ~0 diff).

A clean pipeline shows ~0 pixel diff and ~0 action diff everywhere. A nonzero
diff — especially a LARGE one, meaning two completely different scenes are
being compared — tells you exactly which occurrence of which episode is wrong,
which is the fastest way to find a mislabeled/misaligned duplicate.

Usage (run where both datasets are already cached locally, e.g. after the
same snapshot_download approach used for verify_video_alignment.py):

    python3 verify_duplicate_integrity.py \\
        --real_root        ~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_141938 \\
        --double_real_root ~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_double_real

Requires: pandas, pyarrow, ffmpeg (system binary). No lerobot/torch needed —
reads the parquet/video files directly, the same way verify_video_alignment.py
does.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VIDEO_CAM = "observation.images.overhead"
VIDEO_TS_COL = f"videos/{VIDEO_CAM}/from_timestamp"
FRAME_W, FRAME_H = 640, 480


def load_eps_and_info(local: Path):
    eps_path = local / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    info_path = local / "meta" / "info.json"
    if not eps_path.exists() or not info_path.exists():
        sys.exit(f"Missing meta files under {local} — is this a valid local dataset dir?")
    info = json.loads(info_path.read_text())
    eps = pd.read_parquet(eps_path)
    return info, eps


def load_data(local: Path) -> pd.DataFrame:
    p = local / "data" / "chunk-000" / "file-000.parquet"
    if not p.exists():
        sys.exit(f"Missing {p}")
    return pd.read_parquet(p)


def recompute_double_real_plan(seed: int = 42):
    """
    Exactly reproduces create_augmented_datasets.py's shuffle for double_real:
    TARGETS[1] ("real"), rng = random.Random(seed + 1), list = [("real", i)
    for i in range(15)] * 2, then rng.shuffle(list). new_idx = position in
    the shuffled list.
    """
    rng = random.Random(seed + 1)   # TARGETS index 1 == "real" -> seed+1
    ep_plan = [("real", i) for i in range(15)] * 2
    rng.shuffle(ep_plan)
    return ep_plan


def decode_single_frame(video: Path, frame_idx: int, fps: int,
                         width: int = FRAME_W, height: int = FRAME_H) -> np.ndarray:
    t = frame_idx / fps
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{t:.6f}",
        "-i", str(video),
        "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-vcodec", "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < width * height * 3:
        raise RuntimeError(f"Failed to decode frame {frame_idx} from {video}: "
                            f"{proc.stderr.decode()[:500]}")
    return np.frombuffer(proc.stdout[:width * height * 3], dtype=np.uint8).reshape(height, width, 3)


def save_frame_png(video: Path, frame_idx: int, fps: int, out_png: Path):
    t = frame_idx / fps
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t:.6f}", "-i", str(video),
         "-frames:v", "1", str(out_png)],
        check=True, capture_output=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_root", required=True, help="local path to the REAL dataset")
    ap.add_argument("--double_real_root", required=True, help="local path to double_real")
    ap.add_argument("--seed", type=int, default=42, help="must match the --seed used to build (default 42)")
    ap.add_argument("--out_dir", default="/tmp/dup_check", help="where to save comparison PNGs")
    ap.add_argument("--n_check_frames", type=int, default=3, help="frames sampled per episode (first/mid/last)")
    args = ap.parse_args()

    real_root = Path(args.real_root).expanduser()
    dr_root = Path(args.double_real_root).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    real_info, real_eps = load_eps_and_info(real_root)
    dr_info, dr_eps = load_eps_and_info(dr_root)
    real_data = load_data(real_root)
    dr_data = load_data(dr_root)
    fps = real_info["fps"]
    if dr_info["fps"] != fps:
        sys.exit(f"fps mismatch: real={fps} double_real={dr_info['fps']}")

    real_video = real_root / "videos" / VIDEO_CAM / "chunk-000" / "file-000.mp4"
    dr_video = dr_root / "videos" / VIDEO_CAM / "chunk-000" / "file-000.mp4"

    ep_plan = recompute_double_real_plan(args.seed)
    if len(ep_plan) != len(dr_eps):
        print(f"[WARN] recomputed plan has {len(ep_plan)} episodes but double_real has "
              f"{len(dr_eps)} — seed mismatch? Continuing anyway with what overlaps.")

    occurrences: dict[int, list[int]] = {}
    for new_idx, (_src, orig_idx) in enumerate(ep_plan):
        occurrences.setdefault(orig_idx, []).append(new_idx)

    print(f"Recomputed double_real shuffle (seed={args.seed}, rng seed={args.seed + 1}).")
    bad = {k: v for k, v in occurrences.items() if len(v) != 2}
    if bad:
        print(f"  !! unexpected occurrence counts: {bad}")
    else:
        print("  OK: every original episode appears exactly twice, as expected.")

    max_pixel_diff = 0.0
    max_action_diff = 0.0
    n_mismatches = 0

    for orig_idx in range(15):
        if orig_idx not in occurrences:
            continue
        new_idxs = occurrences[orig_idx]
        real_row = real_eps[real_eps["episode_index"] == orig_idx].iloc[0]
        real_from_frame = round(float(real_row[VIDEO_TS_COL]) * fps)
        n_frames = int(real_row["length"])
        offsets = sorted(set([0, n_frames // 2, max(0, n_frames - 1)]))[: args.n_check_frames]

        real_ep_data = (real_data[real_data["episode_index"] == orig_idx]
                         .sort_values("frame_index").reset_index(drop=True))

        print(f"\n=== orig REAL ep{orig_idx:02d}  (→ double_real new_idx {new_idxs}) ===")

        for off in offsets:
            real_frame_abs = real_from_frame + off
            real_arr = decode_single_frame(real_video, real_frame_abs, fps)
            save_frame_png(real_video, real_frame_abs, fps,
                            out_dir / f"ep{orig_idx:02d}_off{off:03d}_ORIG.png")
            real_action = np.asarray(real_ep_data.iloc[off]["action"], dtype=np.float64)

            for tag, new_idx in zip(("A", "B"), new_idxs):
                dr_row = dr_eps[dr_eps["episode_index"] == new_idx].iloc[0]
                dr_from_frame = round(float(dr_row[VIDEO_TS_COL]) * fps)
                dr_frame_abs = dr_from_frame + off
                dr_arr = decode_single_frame(dr_video, dr_frame_abs, fps)
                save_frame_png(dr_video, dr_frame_abs, fps,
                                out_dir / f"ep{orig_idx:02d}_off{off:03d}_DUP{tag}_new{new_idx:02d}.png")

                pix_diff = float(np.abs(real_arr.astype(np.int16) - dr_arr.astype(np.int16)).mean())
                max_pixel_diff = max(max_pixel_diff, pix_diff)

                dr_ep_data = (dr_data[dr_data["episode_index"] == new_idx]
                              .sort_values("frame_index").reset_index(drop=True))
                dr_action = np.asarray(dr_ep_data.iloc[off]["action"], dtype=np.float64)
                if dr_action.shape == real_action.shape:
                    action_diff = float(np.abs(real_action - dr_action).max())
                else:
                    action_diff = float("inf")
                max_action_diff = max(max_action_diff, action_diff)

                is_mismatch = pix_diff > 2.0 or action_diff > 1e-3
                n_mismatches += int(is_mismatch)
                flag = "  <-- MISMATCH" if is_mismatch else ""
                print(f"  off={off:3d}  occurrence {tag} (new_idx={new_idx:02d})  "
                      f"pixel_mean_abs_diff={pix_diff:8.3f}  "
                      f"action_max_abs_diff={action_diff:10.6f}{flag}")

    print(f"\n{'='*70}")
    print(f"Max pixel diff across all checks:  {max_pixel_diff:.3f}  "
          f"(expect ~0-2, i.e. lossy-reencode noise only)")
    print(f"Max action diff across all checks: {max_action_diff:.6f}  (expect ~0, exact duplicate data)")
    print(f"Mismatches flagged: {n_mismatches}")
    print(f"Comparison PNGs saved under: {out_dir}")
    print(f"{'='*70}")
    if n_mismatches:
        print("\n✗ At least one duplicate occurrence does not match its original episode.")
        print("  Open the matching *_ORIG.png / *_DUPA_*.png / *_DUPB_*.png trio under")
        print(f"  {out_dir} to see directly what's wrong.")
    else:
        print("\n✓ All sampled frames/actions match across both duplicate occurrences.")
        print("  The duplication itself looks byte-correct — the problem (if real-robot")
        print("  success is still 0%) is likely downstream of the data (training config,")
        print("  policy/VAE behavior on exact-duplicate data, or normalization stats).")


if __name__ == "__main__":
    main()