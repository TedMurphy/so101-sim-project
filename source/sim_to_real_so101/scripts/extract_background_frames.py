"""extract_background_frames.py — Dump one frame per second from a REAL rollout video.

Standalone video utility — does NOT need Isaac Lab/Isaac Sim, just ffmpeg (already a
dependency of this project; the same binary record_sim_episodes.py/run_policy_in_sim.py
call for frame-0 extraction). Run this with plain python3, no ./isaaclab.sh wrapper needed.

Context: Ted wants to build a SIM background that's a pixel-perfect replica of a REAL
rollout video (Screener2/rollout_act_AnchoredCamera_Final_20261028_141938_20261207_103953
by default), to isolate whether the remaining SIM-vs-REAL mismatch is the robot arm's own
appearance rather than the mat/cylinder/cup he's already spent most of his tuning effort on.
First step: pull one frame per second out of that video so he can look through them and pick
(or tell Claude to help build) whichever frame(s) actually give a clean, arm-clear view of
the mat/cylinder/cup to use as the new background.

Usage:
    python3 extract_background_frames.py
    python3 extract_background_frames.py --episode 2 --fps 2
    python3 extract_background_frames.py --video_path /path/to/some_rollout.mp4

    --repo_id     REAL (or real-rollout) dataset repo id to pull the video from, resolved
                  the same way record_sim_episodes.py/run_policy_in_sim.py resolve REAL
                  videos (~/.cache/huggingface/lerobot/<repo_id>/videos/...). Defaults to
                  Screener2/rollout_act_AnchoredCamera_Final_20261028_141938_20261207_103953.
    --episode     Episode index within the dataset to pull the video for (default 0).
    --video_path  Skip repo_id/episode resolution entirely and use this exact .mp4 path
                  instead — use this if the rollout isn't sitting in the usual HuggingFace
                  lerobot cache location (e.g. recorded straight to a local folder instead
                  of pushed to the Hub).
    --out_dir     Directory to write the extracted frames into (default:
                  ~/so101-sim-project/bg_frames).
    --fps         Frames per second to extract (default 1.0 — one image per second of
                  video, as requested). Use e.g. 2 for finer granularity around a moment
                  of interest, or a fraction like 0.5 for one frame every two seconds.
"""

import argparse
import glob
import os
import subprocess


def resolve_video_path(repo_id: str, episode_idx: int):
    """Same candidate-path / fallback-scan pattern record_sim_episodes.py and
    run_policy_in_sim.py use to locate a REAL dataset episode's video — tries the usual
    LeRobot v3.0 layouts first, then falls back to scanning every .mp4 under the dataset's
    videos/ tree and taking the first hit.
    """
    real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{repo_id}")
    candidates = [
        os.path.join(
            real_root,
            f"videos/observation.images.overhead/chunk-000/episode_{episode_idx:06d}.mp4",
        ),
        os.path.join(
            real_root,
            f"videos/observation.images.overhead/chunk-{episode_idx // 500:03d}/"
            f"episode_{episode_idx:06d}.mp4",
        ),
        os.path.join(real_root, "videos/observation.images.overhead/chunk-000/file-000.mp4"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p

    hits = sorted(glob.glob(os.path.join(real_root, "videos", "**", "*.mp4"), recursive=True))
    if hits:
        return hits[0]
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Dump one frame per second from a REAL rollout video for building a "
                     "real-photo SIM background."
    )
    parser.add_argument(
        "--repo_id", type=str,
        default="Screener2/rollout_act_AnchoredCamera_Final_20261028_141938_20261207_103953",
        help="REAL (or real-rollout) dataset repo id to pull the video from.",
    )
    parser.add_argument("--episode", type=int, default=0,
                         help="Episode index within the dataset to pull the video for (default 0).")
    parser.add_argument(
        "--video_path", type=str, default=None,
        help="Skip repo_id/episode resolution entirely and use this exact .mp4 path instead.",
    )
    parser.add_argument(
        "--out_dir", type=str, default=os.path.expanduser("~/so101-sim-project/bg_frames"),
        help="Directory to write the extracted frames into.",
    )
    parser.add_argument("--fps", type=float, default=1.0,
                         help="Frames per second to extract (default 1.0 = one image per second).")
    args = parser.parse_args()

    if args.video_path:
        video_path = args.video_path
    else:
        video_path = resolve_video_path(args.repo_id, args.episode)

    if video_path is None or not os.path.exists(video_path):
        raise SystemExit(
            f"Could not find a video for repo_id={args.repo_id!r} episode={args.episode} under "
            f"~/.cache/huggingface/lerobot/{args.repo_id}/videos/... and no --video_path was "
            f"given. If this rollout wasn't pushed/cached under the usual HuggingFace lerobot "
            f"cache path, pass --video_path /exact/path/to/the.mp4 instead."
        )

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[EXTRACT] Video:  {video_path}")
    print(f"[EXTRACT] Output: {args.out_dir}  (fps={args.fps})")

    out_pattern = os.path.join(args.out_dir, "bg_frame_%04d.png")
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vf", f"fps={args.fps}", out_pattern]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-4000:])
        raise SystemExit(f"ffmpeg failed (exit {result.returncode}) — see ffmpeg output above.")

    saved = sorted(
        f for f in os.listdir(args.out_dir) if f.startswith("bg_frame_") and f.endswith(".png")
    )
    print(f"[EXTRACT] Wrote {len(saved)} frame(s) to {args.out_dir}:")
    for f in saved:
        print(f"    {f}")


if __name__ == "__main__":
    main()