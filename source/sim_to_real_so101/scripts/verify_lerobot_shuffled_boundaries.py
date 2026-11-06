#!/usr/bin/env python3
"""
verify_lerobot_shuffled_boundaries.py
======================================
rebuild_real_control.py (REAL's own 15 episodes, our decode+re-encode
pipeline, NO shuffle) succeeded as well as native REAL. rebuild_real_shuffled_
control.py (the SAME 15 episodes, SAME pipeline, but shuffled into a new
order before being written) FAILED. The only difference between those two
datasets is episode order in the packed video -- so the bug lives either in
how create_augmented_datasets.py's build script handles order, or in how
LeRobot itself reads video back during training when the "next" physical
content in the stream is an unrelated episode instead of the natural next
episode of the same recording.

We've already ruled out the build script's own metadata bookkeeping on a FAR
more aggressive case: verify_duplicate_integrity.py and check_row_timestamp.py
showed double_real's episode_index/frame_index/timestamp/action columns are
byte-correct regardless of shuffle order. Both those checks used ffmpeg CLI
decoding (`ffmpeg -ss ... -frames:v 1 ...`) as ground truth -- which is NOT
necessarily the same code path LeRobot's own training-time video backend
uses internally (torchcodec/decord/pyav, reading a video encoded with a very
short -g 2 GOP). If that backend's seek isn't perfectly frame-exact, a small
systematic offset would be invisible when the "wrong" frame is just a
neighboring moment of the SAME episode (every succeeding dataset's episode
adjacency is always within-episode or into the next REAL episode of the same
session) -- but would inject completely incongruous content when the
neighbor in storage is an unrelated shuffled episode instead.

This script tests that directly: it instantiates LeRobotDataset exactly the
way training does (same repo_id, same default cache/video backend) against
AnchoredCamera_real_shuffled_control, and for every one of the 14 internal
episode-boundary transitions, compares the image LeRobotDataset actually
returns for the last few / first few frames of each episode against an
independent ffmpeg-CLI ground-truth decode of the exact same global frame
position in the packed video. Interior (mid-episode) frames are checked too,
as a control for the background noise floor.

  - If boundary frames show LeRobotDataset returning images that don't match
    ffmpeg ground truth (while interior frames do match) -- that's direct,
    conclusive evidence of a video-backend seek/alignment problem specific to
    episode transitions, independent of any live robot test.
  - If boundary and interior frames both match ground truth equally well --
    video-backend misalignment is NOT the cause, and the bug must be
    elsewhere (e.g. something order-dependent in action-chunk construction,
    or in how delta_timestamps/padding behaves against this dataset's
    specific episode-length distribution).

Usage (run in the same environment used for lerobot-train, e.g. the
`lerobot` conda/mamba env):
    python3 verify_lerobot_shuffled_boundaries.py
    python3 verify_lerobot_shuffled_boundaries.py --seed 42   # must match the
                                                                # --seed used
                                                                # to build
                                                                # real_shuffled_control
"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_augmented_datasets as cad  # noqa: E402

SHUFFLED_REPO = f"{cad.HF_OWNER}/AnchoredCamera_real_shuffled_control"
MISMATCH_THRESHOLD = 5.0   # pixel_mean_abs_diff above this = probably wrong frame,
                            # not just recompression noise (observed noise floor in
                            # earlier checks was ~1.5-3.8 for genuine matches)


def recompute_shuffled_plan(seed: int):
    rng = random.Random(seed)
    ep_plan = [("real", i) for i in range(15)]
    rng.shuffle(ep_plan)
    return ep_plan


def decode_frame_ffmpeg(video: Path, frame_idx: int, fps: int,
                         w: int = cad.FRAME_W, h: int = cad.FRAME_H) -> np.ndarray:
    t = frame_idx / fps
    cmd = ["ffmpeg", "-y", "-ss", f"{t:.6f}", "-i", str(video),
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-vcodec", "rawvideo", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < w * h * 3:
        raise RuntimeError(f"ffmpeg decode failed at frame {frame_idx}: "
                            f"{proc.stderr.decode()[:300]}")
    return np.frombuffer(proc.stdout[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def to_hwc_uint8(img) -> np.ndarray:
    arr = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[0] != arr.shape[-1]:
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def pix_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42,
                     help="must match the --seed used by rebuild_real_shuffled_control.py")
    args = ap.parse_args()

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    real_path = cad.ensure_local(cad.REAL_REPO)
    real_info, real_eps = cad.load_source(real_path)
    fps = real_info["fps"]

    ep_plan = recompute_shuffled_plan(args.seed)
    print(f"Recomputed shuffle order (seed={args.seed}):")
    for new_idx, (_src, orig) in enumerate(ep_plan):
        print(f"  new ep{new_idx:02d} <- real ep{orig:02d}")

    lengths = {}
    for orig in range(15):
        row = real_eps[real_eps["episode_index"] == orig].iloc[0]
        lengths[orig] = int(row["length"])

    cum = 0
    bounds = []  # (new_idx, orig_idx, start, length)
    for new_idx, (_src, orig) in enumerate(ep_plan):
        n = lengths[orig]
        bounds.append((new_idx, orig, cum, n))
        cum += n
    total = cum
    print(f"\nRecomputed total frames: {total}")

    print(f"\n[LOAD] LeRobotDataset({SHUFFLED_REPO!r}) ...")
    ds = LeRobotDataset(SHUFFLED_REPO)
    print(f"[LOAD] {len(ds)} frames loaded (expect {total})")
    if len(ds) != total:
        print(f"[WARN] length mismatch — recomputed plan may not match seed used at build time; "
              f"re-run with the correct --seed.")

    sh_path = cad.ensure_local(SHUFFLED_REPO)
    sh_video = cad.video_path(sh_path)
    print(f"[VIDEO] ground-truth source: {sh_video}")

    def get_lerobot_image(global_idx: int) -> np.ndarray:
        sample = ds[global_idx]
        if global_idx == 0:
            print(f"  (sample keys: {list(sample.keys())})")
        img = sample[cad.VIDEO_CAM]
        return to_hwc_uint8(img)

    print(f"\n{'='*70}\nBOUNDARY CHECKS (per-transition: end of ep A, start of ep B)\n{'='*70}")
    boundary_diffs = []
    interior_diffs = []

    for i in range(len(bounds)):
        new_idx, orig, start, n = bounds[i]
        mid = start + n // 2
        lr_img = get_lerobot_image(mid)
        gt_img = decode_frame_ffmpeg(sh_video, mid, fps)
        d = pix_diff(lr_img, gt_img)
        interior_diffs.append(d)
        print(f"  ep{new_idx:02d} (real ep{orig:02d}) INTERIOR frame (global={mid}): diff={d:.3f}")

        if i + 1 < len(bounds):
            next_new_idx, next_orig, next_start, next_n = bounds[i + 1]
            for off in (-2, -1, 0):
                g = start + n + off
                if g < 0 or g >= total:
                    continue
                lr_img = get_lerobot_image(g)
                gt_img = decode_frame_ffmpeg(sh_video, g, fps)
                d = pix_diff(lr_img, gt_img)
                boundary_diffs.append(d)
                flag = "  <-- MISMATCH" if d > MISMATCH_THRESHOLD else ""
                print(f"  ep{new_idx:02d} (real ep{orig:02d}) END   frame (global={g}, offset={off:+d}): "
                      f"diff={d:8.3f}{flag}")
            for off in (0, 1, 2):
                g = next_start + off
                lr_img = get_lerobot_image(g)
                gt_img = decode_frame_ffmpeg(sh_video, g, fps)
                d = pix_diff(lr_img, gt_img)
                boundary_diffs.append(d)
                flag = "  <-- MISMATCH" if d > MISMATCH_THRESHOLD else ""
                print(f"  ep{next_new_idx:02d} (real ep{next_orig:02d}) START frame (global={g}, offset={off:+d}): "
                      f"diff={d:8.3f}{flag}")

    print(f"\n{'='*70}")
    print(f"Interior frames:  n={len(interior_diffs)}  mean diff={np.mean(interior_diffs):.3f}  "
          f"max diff={np.max(interior_diffs):.3f}")
    print(f"Boundary frames:  n={len(boundary_diffs)}  mean diff={np.mean(boundary_diffs):.3f}  "
          f"max diff={np.max(boundary_diffs):.3f}")
    n_mismatch = sum(1 for d in boundary_diffs if d > MISMATCH_THRESHOLD)
    print(f"Boundary frames flagged as mismatches (diff > {MISMATCH_THRESHOLD}): {n_mismatch} / {len(boundary_diffs)}")
    print(f"{'='*70}")

    if n_mismatch > 0 and max(boundary_diffs) > 2 * max(interior_diffs + [1e-6]):
        print("\n✗ LeRobot's own video decoding returns MISALIGNED frames near episode")
        print("  boundaries in the shuffled dataset, while interior frames are clean.")
        print("  This points at the video backend's seek precision at episode")
        print("  transitions as the root cause of the shuffled-dataset failure.")
    else:
        print("\n✓ LeRobot's frame retrieval matches ffmpeg ground truth equally well at")
        print("  both interior and boundary positions -- video-backend misalignment is")
        print("  NOT the cause. Look elsewhere: action-chunk/delta_timestamps padding")
        print("  behavior, or something else specifically sensitive to episode order.")


if __name__ == "__main__":
    main()