"""extract_extension_frames.py — Pull exactly-time-matched SIM/REAL frame
pairs (left/center/right max-extension poses) as PNGs, plus the full
6-joint action/observation.state values for each, straight from the
parquet + video files. No manual slider-dragging, no frame-matching guesswork.

Uses the three SIM frame numbers you already identified by eye (from the
HF viewer) as the max-extension moments for left/center/right, and
computes the correctly time-matched REAL frame for each as
SIM_frame + SKIP_FRAMES (30, i.e. 1 second - see record_sim_episodes.py's
SKIP_FRAMES constant), rather than relying on matching slider positions.

Defaults assume this ExtensionTest episode is episode_index 0 in both
datasets (single-episode recording) - adjust --episode if not.

Usage:
    python3 extract_extension_frames.py
    python3 extract_extension_frames.py --sim-left 671 --sim-center 902 --sim-right 1062
    python3 extract_extension_frames.py --sim-repo-id Screener2/ExtensionTest_20261110_sim \\
                                         --real-repo-id Screener2/ExtensionTest_20261110_111513
"""

import argparse
import glob
import os
import subprocess

import numpy as np
import pandas as pd

SKIP_FRAMES = 30  # 1 second at 30fps - record_sim_episodes.py's SKIP_FRAMES constant
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]

parser = argparse.ArgumentParser()
parser.add_argument("--sim-repo-id", type=str, default="Screener2/ExtensionTest_20261110_sim")
parser.add_argument("--real-repo-id", type=str, default="Screener2/ExtensionTest_20261110_111513")
parser.add_argument("--episode", type=int, default=0)
parser.add_argument("--sim-left", type=int, default=671)
parser.add_argument("--sim-center", type=int, default=902)
parser.add_argument("--sim-right", type=int, default=1062)
parser.add_argument("--out-dir", type=str, default=os.path.expanduser("~/extension_frames"))
args = parser.parse_args()

sim_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args.sim_repo_id}")
real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args.real_repo_id}")
os.makedirs(args.out_dir, exist_ok=True)

POSES = {
    "left":   args.sim_left,
    "center": args.sim_center,
    "right":  args.sim_right,
}


def find_data_parquet(root):
    matches = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not matches:
        raise RuntimeError(f"No data parquet found under {root}/data/")
    return matches[0]


def find_video(root):
    matches = sorted(glob.glob(os.path.join(root, "videos", "**", "*.mp4"), recursive=True))
    if not matches:
        raise RuntimeError(f"No video file found under {root}/videos/")
    return matches[0]


def absolute_frame_index(df, episode, local_idx):
    df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    before = df[df["episode_index"] < episode]
    offset = len(before)
    return offset + local_idx


def extract_frame(video_path, frame_num, out_path):
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"select='eq(n\\,{frame_num})'",
        "-vsync", "vfr", "-frames:v", "1",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] ffmpeg failed for {out_path}:\n{result.stderr[-1500:]}")
        return False
    print(f"  saved {out_path}")
    return True


def get_row(df, episode, local_idx):
    row = df[(df["episode_index"] == episode) & (df["frame_index"] == local_idx)]
    if row.empty:
        print(f"  [WARN] No row found for episode={episode} frame_index={local_idx}")
        return None
    return row.iloc[0]


def print_joint_row(label, row):
    if row is None:
        print(f"  {label}: (no data)")
        return
    action = np.array(row["action"])
    state = np.array(row["observation.state"])
    print(f"  {label}  (episode {row['episode_index']}, frame {row['frame_index']}, "
          f"t={row['timestamp']:.2f}s)")
    for j, name in enumerate(JOINTS):
        print(f"      {name:16s}  action={action[j]:+8.2f}   state={state[j]:+8.2f}")


print(f"SIM  dataset: {sim_root}")
print(f"REAL dataset: {real_root}\n")

sim_df = pd.read_parquet(find_data_parquet(sim_root))
real_df = pd.read_parquet(find_data_parquet(real_root))
sim_video = find_video(sim_root)
real_video = find_video(real_root)
print(f"SIM  video: {sim_video}")
print(f"REAL video: {real_video}\n")

for pose, sim_frame in POSES.items():
    real_frame = sim_frame + SKIP_FRAMES
    print(f"=== {pose.upper()}  (SIM frame {sim_frame}  <->  REAL frame {real_frame} = {sim_frame}+{SKIP_FRAMES}) ===")

    sim_abs = absolute_frame_index(sim_df, args.episode, sim_frame)
    real_abs = absolute_frame_index(real_df, args.episode, real_frame)

    sim_out = os.path.join(args.out_dir, f"ext_{pose}_SIM_f{sim_frame}.png")
    real_out = os.path.join(args.out_dir, f"ext_{pose}_REAL_f{real_frame}.png")

    extract_frame(sim_video, sim_abs, sim_out)
    extract_frame(real_video, real_abs, real_out)

    sim_row = get_row(sim_df, args.episode, sim_frame)
    real_row = get_row(real_df, args.episode, real_frame)
    print_joint_row("SIM ", sim_row)
    print_joint_row("REAL", real_row)
    print()

print(f"[DONE] Images saved under: {args.out_dir}")
print("       Attach the 6 PNGs from that folder back to me (or just the ones you want checked).")