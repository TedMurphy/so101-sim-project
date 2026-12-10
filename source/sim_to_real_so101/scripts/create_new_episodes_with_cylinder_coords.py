"""create_new_episodes_with_cylinder_coords.py — Harvest NEW training episodes
across a hardcoded grid of cylinder placements, cup held fixed, by brute-
force-retrying the closed-loop ACT policy.

Fork of create_new_episodes.py (2026-11-21): identical rollout/dataset-
writing mechanics, but --anchors/--world_coords are gone. Instead, the
cylinder spots are the CYLINDER_JUNCTIONS list hardcoded near the top of
this file (527 points — the 1cm-grid junctions inside the hand-drawn
left-side coverage outline from that day's grid photo), and the cup is a
single fixed spot passed via --cup_coords. Use this when you want to sweep
the whole embedded grid without retyping a --world_coords string; use the
original create_new_episodes.py when you want to specify spots by hand.

Why this is a separate script (not a run_policy_in_sim.py flag): the goal
here isn't to *watch* a rollout, it's to *produce dataset rows* — captured
camera frames + actions + joint states, written out in the exact LeRobot
v3.0 format record_sim_episodes.py uses — so the output can become new
training data. That's a different job from run_policy_in_sim.py's (print a
rollout summary), so it gets its own file, built by combining:
  - run_policy_in_sim.py's closed-loop policy-rollout mechanics (read sim
    state → ask the policy → step the sim), and
  - record_sim_episodes.py's LeRobot-dataset-writing mechanics (AV1 video
    encoder, parquet writers, meta/episodes + stats.json + info.json).

What it does, per placement "spot" (a cylinder position + cup position):
  1. Place the cylinder/cup at that spot's coordinates.
  2. Replay a short warm-up (same contracted-pose trick the other scripts
     use), then hand control to the policy.
  3. Run the closed-loop rollout, buffering every step's frame/action/state
     in memory (nothing written to disk yet).
  4. Check success the same way run_policy_in_sim.py does (cylinder-target
     XY distance), with a short post-success settle window.
  5. Runs exactly --num_attempts attempts per spot, regardless of success
     — it does NOT stop at the first win. Every attempt that succeeds is
     written out as its own new episode in a brand-new LeRobot v3.0
     dataset, even if several successes at the same spot land on
     near-identical trajectories (duplicates are kept, not deduped).
     Attempts that fail are simply discarded.
  6. If a spot never succeeds in --num_attempts tries, no episode is
     added for it, and that's reported in the final summary.

IMPORTANT — this writes a NEW, STANDALONE dataset, not an in-place addition
to your existing training set. Episode indices in the output start at 0.
Safely appending new episodes into an existing dataset's single
concatenated chunk video would mean decoding + re-encoding that whole
video — exactly what create_augmented_datasets.py already does when it
combines datasets (see its ContinuousVideoWriter / decode_episode_frames).
So: once you have new episodes here, use that same
build-a-new-combined-dataset approach (or your own merge step) to fold
them into the dataset your policy actually trains on. This script only
does the hard-to-automate part: finding a successful trajectory at a spot
your policy has never seen placed at before.

Placement spots: the cylinder positions are NOT a CLI flag here — they're
the CYLINDER_JUNCTIONS list hardcoded below (527 already-corrected
real-world (wx, wy) points, metres). The cup is a single fixed spot you DO
pass in, via --cup_coords. Every (spot × attempt) places the cylinder at
one CYLINDER_JUNCTIONS entry and the cup at the one --cup_coords value —
same "vary the cylinder, keep the cup stable" convention as the earlier
left/right/top/bottom sweeps, just scaled to the whole outlined region.

Usage:
    ./isaaclab.sh -p create_new_episodes_with_cylinder_coords.py \\
        --policy_path ~/lerobot/outputs/train/local_act_Final_Sim/checkpoints/last/pretrained_model \\
        --out_id Screener2/AnchoredCamera_Final_20261028_newspots_1 \\
        --real_repo_id Screener2/AnchoredCamera_Final_20261028_141938 \\
        --post_success_steps 150 \\
        --cup_coords 0.6081,0.0828 \\
        --num_attempts 1 \\
        --no_debug_images \\
        --headless \\
        --overwrite

    --policy_path      REQUIRED. Local checkpoint dir or HF Hub repo id.
    --out_id            REQUIRED. New dataset repo id to create under
                        ~/.cache/huggingface/lerobot/. Must not already
                        exist unless --overwrite is passed.
    --cup_coords        REQUIRED. Single fixed cup placement for the whole
                        run, as ALREADY-CORRECTED real-world metres
                        "cupWx,cupWy" (e.g. "0.6081,0.0828"). Held constant
                        across every spot and every attempt — only the
                        cylinder moves, through CYLINDER_JUNCTIONS below.
    --num_attempts      Number of policy-rollout attempts to run per spot,
                        regardless of success (default 100). There's no
                        early stop on a win — every attempt that succeeds
                        is kept as its own new episode, even duplicates
                        from the same spot. "Run it 100 times, keep every
                        win," not "stop at the first win."
    --max_steps         Max sim steps per attempt before it counts as a
                        timeout/fail (default 450 = 15s at 30fps).
    --success_xy_tol    Cylinder-to-target XY distance (meters) counted as
                        success (default 0.04 = 4cm).
    --post_success_steps  Extra sim steps to keep recording after the first
                        success, so the harvested episode has a short
                        settle instead of ending the instant the cylinder
                        drops in (default 15 = 0.5s at 30fps — short on
                        purpose: a long post-success window is how the
                        "drop and regrab" behavior showed up in earlier
                        rollouts, and we don't want to bake that into new
                        training data). Set to 0 to cut immediately on
                        success.
    --real_repo_id      REAL dataset to pull the warm-up pose from (default
                        "Screener2/AnchoredCamera_Final_20261028_141938").
    --warmup_episode    Which episode of --real_repo_id to replay the first
                        --skip_frames actions from, for the warm-up
                        (default 0 — any episode works, it's just settling
                        the arm pose, not placing objects).
    --skip_frames       Warm-up window length, sim frames at 30fps (default
                        30 = 1s). Set to 0 to disable.
    --task_text         Natural-language task string recorded for the new
                        episodes (default "Pick cylinder to target").
    --overwrite         Delete and recreate --out_id if it already exists.
    --no_debug_images  Skip saving debug_newep_*.png snapshots (saved for
                        each spot's first attempt and its successful
                        attempt only — NOT for every failed attempt, which
                        would be hundreds of images per spot).
    --headless          Suppress the viewport window. Also turns off the
                        WebRTC livestream server by default (see
                        --force_livestream) since an unattended headless
                        harvest run has no one watching it.
    --force_livestream  Force the WebRTC livestream server on even when
                        --headless is given. Only use this if you actually
                        plan to connect and watch — leaving it on for a
                        long unattended run is what hung the 2026-11-19
                        overnight run (repeated NVST_R_BUSY encoder errors,
                        then no further progress while still burning CPU).
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import warnings

from isaaclab.app import AppLauncher

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Harvest new training episodes at novel placement spots.")
parser.add_argument("--task",            type=str, default="Lerobot-So101-Teleop-Cylinder-To-Target")
parser.add_argument("--policy_path",     type=str, required=True)
parser.add_argument("--out_id",          type=str, required=True,
                     help="New dataset repo id to create under "
                          "~/.cache/huggingface/lerobot/. Must not already "
                          "exist unless --overwrite is passed.")
parser.add_argument("--cup_coords",      type=str, required=True,
                     help="Single fixed cup placement for the whole run, "
                          "as ALREADY-CORRECTED real-world metres "
                          "'cupWx,cupWy' (e.g. '0.6081,0.0828'). The cup "
                          "is held at this one spot for every spot/attempt "
                          "— only the cylinder moves, stepping through "
                          "each of the CYLINDER_JUNCTIONS points hardcoded "
                          "near the top of this file (the 527 1cm-grid "
                          "junctions inside the 2026-11-21 left-side "
                          "coverage outline).")
parser.add_argument("--spot_start",      type=str, default="0",
                     help="Where to start this run in CYLINDER_JUNCTIONS. "
                          "Accepts either a plain 0-based index ('159') or a "
                          "cylinder world coordinate 'wx,wy' (e.g. "
                          "'0.0200,0.0300') — the same coordinate printed in "
                          "this script's own [SPOT] log lines — which is "
                          "resolved to its matching CYLINDER_JUNCTIONS index. "
                          "Pair with --spot_end to cover only a slice of the "
                          "527 points — use this to split one big sweep into "
                          "smaller chunked runs (separate --out_id per chunk) "
                          "so a crash/hang in one chunk only costs that "
                          "chunk, not the whole sweep. Default '0' (start "
                          "from the first point).")
parser.add_argument("--spot_end",        type=int, default=None,
                     help="0-based index into CYLINDER_JUNCTIONS to stop this "
                          "run before (exclusive) — this run covers "
                          "CYLINDER_JUNCTIONS[spot_start:spot_end]. Default: "
                          "None (run through the last point, index 526).")
parser.add_argument("--checkpoint_every", type=int, default=5,
                     help="Flush the dataset to disk every N successful "
                          "episodes, instead of only once at the very end. "
                          "Each checkpoint closes out the current video/data "
                          "segment and rewrites the (small) cumulative "
                          "metadata, so out_id is a complete, loadable "
                          "LeRobot v3.0 dataset at every checkpoint boundary "
                          "— a crash/hang (like the 2026-11-21/22 overnight "
                          "run) then costs at most this many episodes, not "
                          "the whole run. Default 5.")
parser.add_argument("--num_attempts",    type=int, default=100)
parser.add_argument("--max_steps",       type=int, default=450)
parser.add_argument("--success_xy_tol",  type=float, default=0.04)
parser.add_argument("--post_success_steps", type=int, default=15)
parser.add_argument("--real_repo_id",    type=str,
                     default="Screener2/AnchoredCamera_Final_20261028_141938")
parser.add_argument("--warmup_episode",  type=int, default=0)
parser.add_argument("--skip_frames",     type=int, default=30)
parser.add_argument("--task_text",       type=str, default="Pick cylinder to target")
parser.add_argument("--overwrite",       action="store_true")
parser.add_argument("--no_debug_images", action="store_true")
parser.add_argument("--force_livestream", action="store_true",
                     help="Force the WebRTC livestream server on even for a "
                          "--headless run. (Named --force_livestream, not "
                          "--livestream, because AppLauncher.add_app_launcher_"
                          "args() below already owns that flag name — it's "
                          "what actually gets passed '--livestream 2'.) Off "
                          "by default when --headless is given (nothing is "
                          "watching an unattended overnight harvest run, and "
                          "leaving it on is what hung the 2026-11-19 run — "
                          "see comment above _launch_argv). Always on when "
                          "--headless is NOT given, same as before.")
AppLauncher.add_app_launcher_args(parser)

# Parse user flags before AppLauncher consumes sys.argv (same trick the
# other scripts use — AppLauncher's own parser doesn't know these flags).
_policy_path      = None
_out_id            = None
_cup_coords_arg    = None
_spot_start_raw    = "0"
_spot_end          = None
_checkpoint_every  = 5
_num_attempts      = 100
_max_steps         = 450
_success_xy_tol    = 0.04
_post_success_steps = 15
_real_repo_id      = "Screener2/AnchoredCamera_Final_20261028_141938"
_warmup_episode    = 0
_skip_frames       = 30
_task_text         = "Pick cylinder to target"
_overwrite         = False
_no_debug_images   = False
_force_livestream  = False
_headless          = False
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--policy_path" and _i + 1 < len(sys.argv):
        _policy_path = sys.argv[_i + 1]
    elif _a == "--out_id" and _i + 1 < len(sys.argv):
        _out_id = sys.argv[_i + 1]
    elif _a == "--cup_coords" and _i + 1 < len(sys.argv):
        _cup_coords_arg = sys.argv[_i + 1]
    elif _a == "--spot_start" and _i + 1 < len(sys.argv):
        _spot_start_raw = sys.argv[_i + 1]
    elif _a == "--spot_end" and _i + 1 < len(sys.argv):
        _spot_end = int(sys.argv[_i + 1])
    elif _a == "--checkpoint_every" and _i + 1 < len(sys.argv):
        _checkpoint_every = int(sys.argv[_i + 1])
    elif _a == "--num_attempts" and _i + 1 < len(sys.argv):
        _num_attempts = int(sys.argv[_i + 1])
    elif _a == "--max_steps" and _i + 1 < len(sys.argv):
        _max_steps = int(sys.argv[_i + 1])
    elif _a == "--success_xy_tol" and _i + 1 < len(sys.argv):
        _success_xy_tol = float(sys.argv[_i + 1])
    elif _a == "--post_success_steps" and _i + 1 < len(sys.argv):
        _post_success_steps = int(sys.argv[_i + 1])
    elif _a == "--real_repo_id" and _i + 1 < len(sys.argv):
        _real_repo_id = sys.argv[_i + 1]
    elif _a == "--warmup_episode" and _i + 1 < len(sys.argv):
        _warmup_episode = int(sys.argv[_i + 1])
    elif _a == "--skip_frames" and _i + 1 < len(sys.argv):
        _skip_frames = int(sys.argv[_i + 1])
    elif _a == "--task_text" and _i + 1 < len(sys.argv):
        _task_text = sys.argv[_i + 1]
    elif _a == "--overwrite":
        _overwrite = True
    elif _a == "--no_debug_images":
        _no_debug_images = True
    elif _a == "--force_livestream":
        _force_livestream = True
    elif _a == "--headless":
        _headless = True

if _policy_path is None:
    raise SystemExit("--policy_path is required (local checkpoint dir or HF Hub repo id)")
if _out_id is None:
    raise SystemExit("--out_id is required (new dataset repo id, e.g. Screener2/AnchoredCamera_Final_20261028_newspots)")
if not _cup_coords_arg or not _cup_coords_arg.strip():
    raise SystemExit(
        "--cup_coords is required — a single already-corrected real-world "
        "'cupWx,cupWy' (e.g. '0.6081,0.0828'). The cylinder positions come "
        "from the hardcoded CYLINDER_JUNCTIONS list near the top of this "
        "file, not from a CLI flag."
    )
_cup_parts = [p.strip() for p in _cup_coords_arg.split(",")]
if len(_cup_parts) != 2:
    raise SystemExit(f"--cup_coords {_cup_coords_arg!r} must be 'cupWx,cupWy' (2 numbers, metres)")

_kit_args = [
    "--kit_args",
    "--ext-folder /home/ted/isaac-sim/extsDeprecated "
    "--enable isaacsim.core.utils "
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
]
_launch_argv = [
    "--enable_cameras",
    "--policy_path",    _policy_path,
    "--out_id",          _out_id,
    "--cup_coords",      _cup_coords_arg,
    "--spot_start",      "0",  # placeholder; resolved from _spot_start_raw
    "--checkpoint_every", str(_checkpoint_every),
    "--num_attempts",   str(_num_attempts),
    "--max_steps",       str(_max_steps),
    "--success_xy_tol",  str(_success_xy_tol),
    "--post_success_steps", str(_post_success_steps),
    "--real_repo_id",    _real_repo_id,
    "--warmup_episode",  str(_warmup_episode),
    "--skip_frames",     str(_skip_frames),
    "--task_text",       _task_text,
] + _kit_args
if _spot_end is not None:
    _launch_argv += ["--spot_end", str(_spot_end)]
if _overwrite:
    _launch_argv.append("--overwrite")
if _no_debug_images:
    _launch_argv.append("--no_debug_images")
if _headless:
    _launch_argv.append("--headless")
# --livestream was previously forced on unconditionally. On the 2026-11-19
# overnight run, the WebRTC livestream server's NVIDIA encoder started
# logging repeated "NVST_R_BUSY" errors and the process stopped making
# forward progress while still burning CPU — consistent with the encoder
# getting stuck acquiring a session (no one was ever connected to watch
# an unattended --headless batch run) and the render/capture calls the
# harvest loop makes every step stalling behind it. Default: skip
# --livestream for --headless runs (nothing is watching anyway); keep it
# on for non-headless runs as before. --livestream forces it on either way.
if _force_livestream or not _headless:
    _launch_argv += ["--livestream", "2"]

args_cli = parser.parse_args(_launch_argv)
args_cli.device              = "cpu"
args_cli.policy_path         = _policy_path
args_cli.out_id              = _out_id
args_cli.cup_coords          = _cup_coords_arg
args_cli.cup_wx              = float(_cup_parts[0])
args_cli.cup_wy              = float(_cup_parts[1])
args_cli.spot_start          = 0  # placeholder; resolved below, once CYLINDER_JUNCTIONS exists
args_cli.spot_end            = _spot_end
args_cli.checkpoint_every    = _checkpoint_every
args_cli.num_attempts        = _num_attempts
args_cli.max_steps           = _max_steps
args_cli.success_xy_tol      = _success_xy_tol
args_cli.post_success_steps  = _post_success_steps
args_cli.real_repo_id        = _real_repo_id
args_cli.warmup_episode      = _warmup_episode
args_cli.skip_frames         = _skip_frames
args_cli.task_text           = _task_text
args_cli.overwrite           = _overwrite
args_cli.no_debug_images     = _no_debug_images

app_launcher   = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Post-launch imports ───────────────────────────────────────────────────────
import os                                                           # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
import subprocess                                                   # noqa: E402
import gymnasium as gym                                            # noqa: E402
import torch                                                       # noqa: E402

import isaaclab_tasks                                               # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg                      # noqa: E402
import sim_to_real_so101.tasks                                      # noqa: F401,E402
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface  # noqa: E402

from lerobot.common.control_utils import predict_action as lerobot_predict_action  # noqa: E402
from lerobot.utils.device_utils import get_safe_torch_device                       # noqa: E402

# ── Dataset constants (match record_sim_episodes.py exactly) ─────────────────
CHUNKS_SIZE  = 1000    # episodes per chunk — fine for this script, output is small
FPS          = 30
IMG_H, IMG_W = 480, 640
VIDEO_KEY    = "observation.images.overhead"
TS_COL       = f"videos/{VIDEO_KEY}/from_timestamp"
CHUNK_COL    = f"videos/{VIDEO_KEY}/chunk_index"
FILE_COL     = f"videos/{VIDEO_KEY}/file_index"
JOINT_NAMES  = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos",   "wrist_roll.pos",    "gripper.pos",
]
TASK_INDEX   = 0
JOINT_POS_OBS_KEY = "joint_pos_obs"

# Same debug-image folder the other scripts use.
OUT_DIR = os.path.expanduser("~/so101-sim-project")
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset-writer helpers — ported verbatim from record_sim_episodes.py
# (2026-11-18) so the output here is byte-for-byte the same LeRobot v3.0
# format. Keep these in sync if record_sim_episodes.py's writers change.
# ─────────────────────────────────────────────────────────────────────────────

def write_data_parquet(rows: list[dict], chunk_dir: str, file_idx: int):
    os.makedirs(chunk_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    for col in ["frame_index", "episode_index", "index", "task_index"]:
        df[col] = df[col].astype("int64")
    df["timestamp"] = df["timestamp"].astype("float32")
    path = os.path.join(chunk_dir, f"file-{file_idx:03d}.parquet")
    df.to_parquet(path, index=False)
    print(f"[PARQUET] {len(df)} rows → {path}")
    return path


def compute_ep_stats(ep_rows: list[dict]) -> dict:
    """Per-episode statistics for all features (matches real dataset columns)."""
    action = np.array([r["action"] for r in ep_rows], dtype=np.float32)
    state  = np.array([r["observation.state"] for r in ep_rows], dtype=np.float32)
    ts     = np.array([r["timestamp"] for r in ep_rows], dtype=np.float32).reshape(-1, 1)
    fi     = np.array([r["frame_index"] for r in ep_rows], dtype=np.float32).reshape(-1, 1)
    ei     = np.array([r["episode_index"] for r in ep_rows], dtype=np.float32).reshape(-1, 1)
    idx    = np.array([r["index"] for r in ep_rows], dtype=np.float32).reshape(-1, 1)
    ti     = np.array([r["task_index"] for r in ep_rows], dtype=np.float32).reshape(-1, 1)
    n      = len(ep_rows)

    def _s(arr):
        return {
            "min":   arr.min(axis=0).tolist(),
            "max":   arr.max(axis=0).tolist(),
            "mean":  arr.mean(axis=0).tolist(),
            "std":   arr.std(axis=0).clip(min=0.0).tolist(),
            "count": [int(n)] * arr.shape[1],
            "q01":   np.percentile(arr,  1, axis=0).tolist(),
            "q10":   np.percentile(arr, 10, axis=0).tolist(),
            "q50":   np.percentile(arr, 50, axis=0).tolist(),
            "q90":   np.percentile(arr, 90, axis=0).tolist(),
            "q99":   np.percentile(arr, 99, axis=0).tolist(),
        }

    img = {
        "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0],
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "count": [int(n), int(n), int(n)],
        "q01": [0.0, 0.0, 0.0], "q10": [0.0, 0.0, 0.0],
        "q50": [0.485, 0.456, 0.406], "q90": [1.0, 1.0, 1.0], "q99": [1.0, 1.0, 1.0],
    }

    return {
        "action":                          _s(action),
        "observation.state":               _s(state),
        "observation.images.overhead":     img,
        "timestamp":                       _s(ts),
        "frame_index":                     _s(fi),
        "episode_index":                   _s(ei),
        "index":                           _s(idx),
        "task_index":                      _s(ti),
    }


def write_episodes_meta(episode_list: list[dict], out_root: str):
    chunk_eps: dict[int, list[dict]] = {}
    for ep in episode_list:
        c = int(ep["episode_index"]) // CHUNKS_SIZE
        chunk_eps.setdefault(c, []).append(ep)

    for c_idx, eps in sorted(chunk_eps.items()):
        ep_dir = os.path.join(out_root, "meta", "episodes", f"chunk-{c_idx:03d}")
        os.makedirs(ep_dir, exist_ok=True)
        ep_df = pd.DataFrame(eps)
        ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)

        for col in ["episode_index", "length",
                    "dataset_from_index", "dataset_to_index",
                    "data/chunk_index", "data/file_index",
                    CHUNK_COL, FILE_COL,
                    "meta/episodes/chunk_index", "meta/episodes/file_index"]:
            if col in ep_df.columns:
                ep_df[col] = ep_df[col].astype("int64")
        for col in [TS_COL, f"videos/{VIDEO_KEY}/to_timestamp"]:
            if col in ep_df.columns:
                ep_df[col] = ep_df[col].astype("float64")

        path = os.path.join(ep_dir, f"file-{c_idx:03d}.parquet")
        ep_df.to_parquet(path, index=False)
        print(f"[META] episodes parquet → {path}")
        print(f"       columns ({len(ep_df.columns)}): {list(ep_df.columns)}")


def write_tasks_parquet(out_root: str, task: str = "Pick cylinder to target"):
    meta_dir = os.path.join(out_root, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    df = pd.DataFrame([{"task_index": 0, "task": task}])
    df["task_index"] = df["task_index"].astype("int64")
    path = os.path.join(meta_dir, "tasks.parquet")
    df.to_parquet(path, index=False)
    print(f"[META] tasks.parquet → {path}")


def write_stats_json(out_root: str, all_rows: list[dict]):
    action = np.array([r["action"] for r in all_rows], dtype=np.float32)
    state  = np.array([r["observation.state"] for r in all_rows], dtype=np.float32)
    stats = {
        "action": {
            "mean": action.mean(axis=0).tolist(), "std": action.std(axis=0).clip(min=1e-6).tolist(),
            "min": action.min(axis=0).tolist(), "max": action.max(axis=0).tolist(),
        },
        "observation.state": {
            "mean": state.mean(axis=0).tolist(), "std": state.std(axis=0).clip(min=1e-6).tolist(),
            "min": state.min(axis=0).tolist(), "max": state.max(axis=0).tolist(),
        },
        "observation.images.overhead": {
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0],
        },
    }
    path = os.path.join(out_root, "meta", "stats.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[META] stats.json → {path}")


def write_info_json(out_root: str, total_episodes: int, total_frames: int):
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "features": {
            "action":            {"dtype": "float32", "names": JOINT_NAMES, "shape": [6]},
            "observation.state": {"dtype": "float32", "names": JOINT_NAMES, "shape": [6]},
            VIDEO_KEY: {
                "dtype": "video", "names": ["height", "width", "channel"],
                "shape": [IMG_H, IMG_W, 3],
                "info": {
                    "video.codec": "av1", "video.pix_fmt": "yuv420p", "video.fps": FPS,
                    "video.crf": 30, "video.g": 2, "video.preset": 12,
                },
            },
            "timestamp":     {"dtype": "float32", "names": None, "shape": [1]},
            "frame_index":   {"dtype": "int64",   "names": None, "shape": [1]},
            "episode_index": {"dtype": "int64",   "names": None, "shape": [1]},
            "index":         {"dtype": "int64",   "names": None, "shape": [1]},
            "task_index":    {"dtype": "int64",   "names": None, "shape": [1]},
        },
        "total_episodes": total_episodes,
        "total_frames":   total_frames,
        "total_tasks":    1,
        "chunks_size":    CHUNKS_SIZE,
        "data_path":      "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path":     f"videos/{VIDEO_KEY}/chunk-{{chunk_index:03d}}/file-{{file_index:03d}}.mp4",
        "robot_type":     "so_follower",
        "splits":         {"train": f"0:{total_episodes}"},
    }
    meta_dir = os.path.join(out_root, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    path = os.path.join(meta_dir, "info.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[META] info.json → {path}")


class AV1VideoWriter:
    """Pipe numpy RGB frames into one ffmpeg AV1 process for an entire chunk."""

    def __init__(self, path: str, fps: int = 30, width: int = 640, height: int = 480):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v",     "libsvtav1",
            "-crf",     "30",
            "-g",       "2",
            "-preset",  "12",
            "-pix_fmt", "yuv420p",
            path,
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        self._path = path
        self._n    = 0
        self._fps  = fps
        self._chunk_duration_s = 0.0

    @property
    def current_offset_s(self) -> float:
        return self._chunk_duration_s

    def write(self, frame_rgb: np.ndarray):
        assert frame_rgb.dtype == np.uint8
        assert frame_rgb.shape == (480, 640, 3), f"Unexpected shape {frame_rgb.shape}"
        self._proc.stdin.write(frame_rgb.tobytes())
        self._n += 1

    def end_episode(self, n_frames: int):
        self._chunk_duration_s += n_frames / self._fps

    def close(self):
        _, stderr = self._proc.communicate()
        rc = self._proc.returncode
        if rc != 0:
            print(f"[FFMPEG] ERROR (rc={rc}) encoding {self._path}:\n{stderr.decode()}")
        else:
            print(f"[VIDEO] {self._n} frames → {self._path}")
        return rc == 0


# ─────────────────────────────────────────────────────────────────────────────
# Rollout helpers — ported from run_policy_in_sim.py (2026-11-18)
# ─────────────────────────────────────────────────────────────────────────────

def get_joint_pos_rad(obs: dict) -> torch.Tensor:
    pos = obs["policy"][JOINT_POS_OBS_KEY]
    if pos.ndim > 1:
        pos = pos[0]
    return pos


def check_distance(env) -> float:
    cyl = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
    tgt = env.unwrapped.scene["target"].data.root_pos_w[0]
    return float(torch.norm(cyl[:2] - tgt[:2]))


def capture_frame(obs: dict) -> np.ndarray | None:
    """Same extraction record_sim_episodes.py uses — the exact image the
    policy itself saw this step, from obs['visual']['rgb_overhead']."""
    try:
        rgb = obs["visual"]["rgb_overhead"]
        if rgb.ndim == 4:
            rgb = rgb[0]
        frame = rgb.cpu().numpy()
        if frame.dtype != np.uint8:
            frame = (frame * 255).clip(0, 255).astype(np.uint8)
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        return frame
    except Exception as e:
        print(f"[CAMERA] Capture from obs failed: {e}")
        return None


def get_sim_observation_state(obs: dict, robot_iface: "LeRobotSO101Interface",
                               row_fallback: list) -> list[float]:
    """Live post-step joint state, converted into the same real-robot units
    the dataset's observation.state column uses. See record_sim_episodes.py
    for the full rationale — this is ported verbatim."""
    try:
        sim_joint_pos_rad = obs["policy"][JOINT_POS_OBS_KEY]
        if sim_joint_pos_rad.ndim > 1:
            sim_joint_pos_rad = sim_joint_pos_rad[0]
        sim_state = robot_iface.get_raw_actions_from_radians(sim_joint_pos_rad)
        return [float(v) for v in sim_state.cpu().tolist()]
    except Exception as e:
        print(f"[STATE] WARNING: could not read live sim joint state via "
              f"obs['policy']['{JOINT_POS_OBS_KEY}'] ({e}). Falling back — "
              f"observation.state will be WRONG for this frame.")
        return list(map(float, row_fallback))


def save_sim_frame(env, path_out: str):
    import cv2
    try:
        rgb = env.unwrapped.scene["camera_overhead"].data.output["rgb"]
        frame_np = rgb[0].cpu().numpy().astype(np.uint8)
        if frame_np.shape[-1] == 4:
            frame_np = frame_np[..., :3]
        bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path_out, bgr)
        print(f"[DEBUG-IMG] Saved {path_out}")
    except Exception as e:
        print(f"[DEBUG-IMG] Capture failed ({path_out}): {e}")


def _to_list6(x) -> list[float]:
    """Flatten a policy action (tensor/ndarray/list, possibly batched) into
    a plain 6-float list, for the 'action' column."""
    if torch.is_tensor(x):
        x = x.detach().cpu()
        if x.ndim > 1:
            x = x.reshape(-1)
        return [float(v) for v in x.tolist()]
    try:
        return [float(v) for v in x]
    except TypeError:
        return [float(x)]


def clear_reset_buf(env):
    try:
        u = env.unwrapped
        if hasattr(u, "reset_buf"):
            u.reset_buf[:] = 0
        elif hasattr(u, "_reset_buf"):
            u._reset_buf[:] = 0
        elif hasattr(u, "episode_length_buf"):
            u.episode_length_buf[:] = 0
        if hasattr(u, "termination_manager") and hasattr(u.termination_manager, "reset"):
            u.termination_manager.reset()
    except Exception as e:
        print(f"[WARN] Could not clear reset_buf: {e}")


# Real-camera pixel → world homography — identical to the one in
# record_sim_episodes.py / replay_episodes.py / run_policy_in_sim.py. Used
# here only to build CYLINDER_JUNCTIONS (not at runtime — this script's
# spots are already real-world metres, fed straight to
# place_cylinder_at_coords()/place_cup_at_coords()). The
# correct_cylinder_anchor_px()/correct_cup_anchor_px()/anchor_ambiguity_warning()
# helpers below are unused leftovers from create_new_episodes.py's
# --anchors path (this script has no --anchors flag) — kept only so this
# stays a near-verbatim fork; harmless, just dead code.
_H_REAL = np.array([
    [+1.0172143528975417e-03, -1.0438413127852382e-05, +4.9999998882412910e-03],
    [+0.0000000000000000e+00, +1.0074649824954689e-03, +0.0000000000000000e+00],
    [+0.0000000000000000e+00, -3.1631727276393699e-05, +1.0000000000000000e+00],
], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# Hardcoded cylinder placement grid — the 527 "1cm junction" points (already-
# corrected real-world metres, cylWx,cylWy) that fall inside the hand-drawn
# left-side coverage outline from the 2026-11-21 grid photo. Computed by
# flood-filling the drawn polygon in pixel space and testing every 1cm-
# spaced world-coordinate grid point (same _H_REAL homography as this file
# uses everywhere else) for containment. Every attempt in this script places
# the cylinder at one of these points in turn, with the cup held at a single
# fixed spot supplied via --cup_coords — this is the "vary the cylinder,
# keep the cup stable" sweep, scaled up to the whole outlined region instead
# of a handful of manually-typed spots.
# ─────────────────────────────────────────────────────────────────────────────
CYLINDER_JUNCTIONS: list[tuple[float, float]] = [
    (0.0200, 0.0300), (0.0200, 0.0400), (0.0200, 0.0500), (0.0200, 0.0600), (0.0200, 0.0700),
    (0.0200, 0.0800), (0.0200, 0.0900), (0.0200, 0.1000), (0.0200, 0.1100), (0.0200, 0.1200),
    (0.0200, 0.1300), (0.0200, 0.1400), (0.0200, 0.1500), (0.0200, 0.1600), (0.0200, 0.1700),
    (0.0300, 0.0300), (0.0300, 0.0400), (0.0300, 0.0500), (0.0300, 0.0600), (0.0300, 0.0700),
    (0.0300, 0.0800), (0.0300, 0.0900), (0.0300, 0.1000), (0.0300, 0.1100), (0.0300, 0.1200),
    (0.0300, 0.1300), (0.0300, 0.1400), (0.0300, 0.1500), (0.0300, 0.1600), (0.0300, 0.1700),
    (0.0300, 0.1800), (0.0300, 0.1900), (0.0300, 0.2000), (0.0400, 0.0300), (0.0400, 0.0400),
    (0.0400, 0.0500), (0.0400, 0.0600), (0.0400, 0.0700), (0.0400, 0.0800), (0.0400, 0.0900),
    (0.0400, 0.1000), (0.0400, 0.1100), (0.0400, 0.1200), (0.0400, 0.1300), (0.0400, 0.1400),
    (0.0400, 0.1500), (0.0400, 0.1600), (0.0400, 0.1700), (0.0400, 0.1800), (0.0400, 0.1900),
    (0.0400, 0.2000), (0.0400, 0.2100), (0.0400, 0.2200), (0.0500, 0.0400), (0.0500, 0.0500),
    (0.0500, 0.0600), (0.0500, 0.0700), (0.0500, 0.0800), (0.0500, 0.0900), (0.0500, 0.1000),
    (0.0500, 0.1100), (0.0500, 0.1200), (0.0500, 0.1300), (0.0500, 0.1400), (0.0500, 0.1500),
    (0.0500, 0.1600), (0.0500, 0.1700), (0.0500, 0.1800), (0.0500, 0.1900), (0.0500, 0.2000),
    (0.0500, 0.2100), (0.0500, 0.2200), (0.0500, 0.2300), (0.0600, 0.0500), (0.0600, 0.0600),
    (0.0600, 0.0700), (0.0600, 0.0800), (0.0600, 0.0900), (0.0600, 0.1000), (0.0600, 0.1100),
    (0.0600, 0.1200), (0.0600, 0.1300), (0.0600, 0.1400), (0.0600, 0.1500), (0.0600, 0.1600),
    (0.0600, 0.1700), (0.0600, 0.1800), (0.0600, 0.1900), (0.0600, 0.2000), (0.0600, 0.2100),
    (0.0600, 0.2200), (0.0600, 0.2300), (0.0600, 0.2400), (0.0600, 0.2500), (0.0700, 0.0600),
    (0.0700, 0.0700), (0.0700, 0.0800), (0.0700, 0.0900), (0.0700, 0.1000), (0.0700, 0.1100),
    (0.0700, 0.1200), (0.0700, 0.1300), (0.0700, 0.1400), (0.0700, 0.1500), (0.0700, 0.1600),
    (0.0700, 0.1700), (0.0700, 0.1800), (0.0700, 0.1900), (0.0700, 0.2000), (0.0700, 0.2100),
    (0.0700, 0.2200), (0.0700, 0.2300), (0.0700, 0.2400), (0.0700, 0.2500), (0.0700, 0.2600),
    (0.0800, 0.0700), (0.0800, 0.0800), (0.0800, 0.0900), (0.0800, 0.1000), (0.0800, 0.1100),
    (0.0800, 0.1200), (0.0800, 0.1300), (0.0800, 0.1400), (0.0800, 0.1500), (0.0800, 0.1600),
    (0.0800, 0.1700), (0.0800, 0.1800), (0.0800, 0.1900), (0.0800, 0.2000), (0.0800, 0.2100),
    (0.0800, 0.2200), (0.0800, 0.2300), (0.0800, 0.2400), (0.0800, 0.2500), (0.0800, 0.2600),
    (0.0800, 0.2700), (0.0800, 0.2800), (0.0900, 0.0800), (0.0900, 0.0900), (0.0900, 0.1000),
    (0.0900, 0.1100), (0.0900, 0.1200), (0.0900, 0.1300), (0.0900, 0.1400), (0.0900, 0.1500),
    (0.0900, 0.1600), (0.0900, 0.1700), (0.0900, 0.1800), (0.0900, 0.1900), (0.0900, 0.2000),
    (0.0900, 0.2100), (0.0900, 0.2200), (0.0900, 0.2300), (0.0900, 0.2400), (0.0900, 0.2500),
    (0.0900, 0.2600), (0.0900, 0.2700), (0.0900, 0.2800), (0.0900, 0.2900), (0.0900, 0.3000),
    (0.1000, 0.0900), (0.1000, 0.1000), (0.1000, 0.1100), (0.1000, 0.1200), (0.1000, 0.1300),
    (0.1000, 0.1400), (0.1000, 0.1500), (0.1000, 0.1600), (0.1000, 0.1700), (0.1000, 0.1800),
    (0.1000, 0.1900), (0.1000, 0.2000), (0.1000, 0.2100), (0.1000, 0.2200), (0.1000, 0.2300),
    (0.1000, 0.2400), (0.1000, 0.2500), (0.1000, 0.2600), (0.1000, 0.2700), (0.1000, 0.2800),
    (0.1000, 0.2900), (0.1000, 0.3000), (0.1000, 0.3100), (0.1100, 0.0900), (0.1100, 0.1000),
    (0.1100, 0.1100), (0.1100, 0.1200), (0.1100, 0.1300), (0.1100, 0.1400), (0.1100, 0.1500),
    (0.1100, 0.1600), (0.1100, 0.1700), (0.1100, 0.1800), (0.1100, 0.1900), (0.1100, 0.2000),
    (0.1100, 0.2100), (0.1100, 0.2200), (0.1100, 0.2300), (0.1100, 0.2400), (0.1100, 0.2500),
    (0.1100, 0.2600), (0.1100, 0.2700), (0.1100, 0.2800), (0.1100, 0.2900), (0.1100, 0.3000),
    (0.1100, 0.3100), (0.1100, 0.3200), (0.1200, 0.1000), (0.1200, 0.1100), (0.1200, 0.1200),
    (0.1200, 0.1300), (0.1200, 0.1400), (0.1200, 0.1500), (0.1200, 0.1600), (0.1200, 0.1700),
    (0.1200, 0.1800), (0.1200, 0.1900), (0.1200, 0.2000), (0.1200, 0.2100), (0.1200, 0.2200),
    (0.1200, 0.2300), (0.1200, 0.2400), (0.1200, 0.2500), (0.1200, 0.2600), (0.1200, 0.2700),
    (0.1200, 0.2800), (0.1200, 0.2900), (0.1200, 0.3000), (0.1200, 0.3100), (0.1200, 0.3200),
    (0.1200, 0.3300), (0.1200, 0.3400), (0.1300, 0.1100), (0.1300, 0.1200), (0.1300, 0.1300),
    (0.1300, 0.1400), (0.1300, 0.1500), (0.1300, 0.1600), (0.1300, 0.1700), (0.1300, 0.1800),
    (0.1300, 0.1900), (0.1300, 0.2000), (0.1300, 0.2100), (0.1300, 0.2200), (0.1300, 0.2300),
    (0.1300, 0.2400), (0.1300, 0.2500), (0.1300, 0.2600), (0.1300, 0.2700), (0.1300, 0.2800),
    (0.1300, 0.2900), (0.1300, 0.3000), (0.1300, 0.3100), (0.1300, 0.3200), (0.1300, 0.3300),
    (0.1300, 0.3400), (0.1300, 0.3500), (0.1400, 0.1200), (0.1400, 0.1300), (0.1400, 0.1400),
    (0.1400, 0.1500), (0.1400, 0.1600), (0.1400, 0.1700), (0.1400, 0.1800), (0.1400, 0.1900),
    (0.1400, 0.2000), (0.1400, 0.2100), (0.1400, 0.2200), (0.1400, 0.2300), (0.1400, 0.2400),
    (0.1400, 0.2500), (0.1400, 0.2600), (0.1400, 0.2700), (0.1400, 0.2800), (0.1400, 0.2900),
    (0.1400, 0.3000), (0.1400, 0.3100), (0.1400, 0.3200), (0.1400, 0.3300), (0.1400, 0.3400),
    (0.1400, 0.3500), (0.1500, 0.1300), (0.1500, 0.1400), (0.1500, 0.1500), (0.1500, 0.1600),
    (0.1500, 0.1700), (0.1500, 0.1800), (0.1500, 0.1900), (0.1500, 0.2000), (0.1500, 0.2100),
    (0.1500, 0.2200), (0.1500, 0.2300), (0.1500, 0.2400), (0.1500, 0.2500), (0.1500, 0.2600),
    (0.1500, 0.2700), (0.1500, 0.2800), (0.1500, 0.2900), (0.1500, 0.3000), (0.1500, 0.3100),
    (0.1500, 0.3200), (0.1500, 0.3300), (0.1500, 0.3400), (0.1500, 0.3500), (0.1600, 0.1400),
    (0.1600, 0.1500), (0.1600, 0.1600), (0.1600, 0.1700), (0.1600, 0.1800), (0.1600, 0.1900),
    (0.1600, 0.2000), (0.1600, 0.2100), (0.1600, 0.2200), (0.1600, 0.2300), (0.1600, 0.2400),
    (0.1600, 0.2500), (0.1600, 0.2600), (0.1600, 0.2700), (0.1600, 0.2800), (0.1600, 0.2900),
    (0.1600, 0.3000), (0.1600, 0.3100), (0.1600, 0.3200), (0.1600, 0.3300), (0.1600, 0.3400),
    (0.1600, 0.3500), (0.1700, 0.1500), (0.1700, 0.1600), (0.1700, 0.1700), (0.1700, 0.1800),
    (0.1700, 0.1900), (0.1700, 0.2000), (0.1700, 0.2100), (0.1700, 0.2200), (0.1700, 0.2300),
    (0.1700, 0.2400), (0.1700, 0.2500), (0.1700, 0.2600), (0.1700, 0.2700), (0.1700, 0.2800),
    (0.1700, 0.2900), (0.1700, 0.3000), (0.1700, 0.3100), (0.1700, 0.3200), (0.1700, 0.3300),
    (0.1700, 0.3400), (0.1700, 0.3500), (0.1800, 0.1600), (0.1800, 0.1700), (0.1800, 0.1800),
    (0.1800, 0.1900), (0.1800, 0.2000), (0.1800, 0.2100), (0.1800, 0.2200), (0.1800, 0.2300),
    (0.1800, 0.2400), (0.1800, 0.2500), (0.1800, 0.2600), (0.1800, 0.2700), (0.1800, 0.2800),
    (0.1800, 0.2900), (0.1800, 0.3000), (0.1800, 0.3100), (0.1800, 0.3200), (0.1800, 0.3300),
    (0.1800, 0.3400), (0.1800, 0.3500), (0.1900, 0.1600), (0.1900, 0.1700), (0.1900, 0.1800),
    (0.1900, 0.1900), (0.1900, 0.2000), (0.1900, 0.2100), (0.1900, 0.2200), (0.1900, 0.2300),
    (0.1900, 0.2400), (0.1900, 0.2500), (0.1900, 0.2600), (0.1900, 0.2700), (0.1900, 0.2800),
    (0.1900, 0.2900), (0.1900, 0.3000), (0.1900, 0.3100), (0.1900, 0.3200), (0.1900, 0.3300),
    (0.1900, 0.3400), (0.1900, 0.3500), (0.2000, 0.1700), (0.2000, 0.1800), (0.2000, 0.1900),
    (0.2000, 0.2000), (0.2000, 0.2100), (0.2000, 0.2200), (0.2000, 0.2300), (0.2000, 0.2400),
    (0.2000, 0.2500), (0.2000, 0.2600), (0.2000, 0.2700), (0.2000, 0.2800), (0.2000, 0.2900),
    (0.2000, 0.3000), (0.2000, 0.3100), (0.2000, 0.3200), (0.2000, 0.3300), (0.2000, 0.3400),
    (0.2000, 0.3500), (0.2100, 0.1800), (0.2100, 0.1900), (0.2100, 0.2000), (0.2100, 0.2100),
    (0.2100, 0.2200), (0.2100, 0.2300), (0.2100, 0.2400), (0.2100, 0.2500), (0.2100, 0.2600),
    (0.2100, 0.2700), (0.2100, 0.2800), (0.2100, 0.2900), (0.2100, 0.3000), (0.2100, 0.3100),
    (0.2100, 0.3200), (0.2100, 0.3300), (0.2100, 0.3400), (0.2100, 0.3500), (0.2200, 0.2000),
    (0.2200, 0.2100), (0.2200, 0.2200), (0.2200, 0.2300), (0.2200, 0.2400), (0.2200, 0.2500),
    (0.2200, 0.2600), (0.2200, 0.2700), (0.2200, 0.2800), (0.2200, 0.2900), (0.2200, 0.3000),
    (0.2200, 0.3100), (0.2200, 0.3200), (0.2200, 0.3300), (0.2200, 0.3400), (0.2200, 0.3500),
    (0.2300, 0.2100), (0.2300, 0.2200), (0.2300, 0.2300), (0.2300, 0.2400), (0.2300, 0.2500),
    (0.2300, 0.2600), (0.2300, 0.2700), (0.2300, 0.2800), (0.2300, 0.2900), (0.2300, 0.3000),
    (0.2300, 0.3100), (0.2300, 0.3200), (0.2300, 0.3300), (0.2300, 0.3400), (0.2300, 0.3500),
    (0.2400, 0.2200), (0.2400, 0.2300), (0.2400, 0.2400), (0.2400, 0.2500), (0.2400, 0.2600),
    (0.2400, 0.2700), (0.2400, 0.2800), (0.2400, 0.2900), (0.2400, 0.3000), (0.2400, 0.3100),
    (0.2400, 0.3200), (0.2400, 0.3300), (0.2400, 0.3400), (0.2500, 0.2300), (0.2500, 0.2400),
    (0.2500, 0.2500), (0.2500, 0.2600), (0.2500, 0.2700), (0.2500, 0.2800), (0.2500, 0.2900),
    (0.2500, 0.3000), (0.2500, 0.3100), (0.2500, 0.3200), (0.2500, 0.3300), (0.2500, 0.3400),
    (0.2600, 0.2400), (0.2600, 0.2500), (0.2600, 0.2600), (0.2600, 0.2700), (0.2600, 0.2800),
    (0.2600, 0.2900), (0.2600, 0.3000), (0.2600, 0.3100), (0.2600, 0.3200), (0.2600, 0.3300),
    (0.2600, 0.3400), (0.2700, 0.2600), (0.2700, 0.2700), (0.2700, 0.2800), (0.2700, 0.2900),
    (0.2700, 0.3000), (0.2700, 0.3100), (0.2700, 0.3200), (0.2700, 0.3300), (0.2700, 0.3400),
    (0.2800, 0.2700), (0.2800, 0.2800), (0.2800, 0.2900), (0.2800, 0.3000), (0.2800, 0.3100),
    (0.2800, 0.3200), (0.2800, 0.3300), (0.2800, 0.3400), (0.2900, 0.2800), (0.2900, 0.2900),
    (0.2900, 0.3000), (0.2900, 0.3100), (0.2900, 0.3200), (0.2900, 0.3300), (0.2900, 0.3400),
    (0.3000, 0.2900), (0.3000, 0.3000), (0.3000, 0.3100), (0.3000, 0.3200), (0.3000, 0.3300),
    (0.3000, 0.3400), (0.3100, 0.3100), (0.3100, 0.3200), (0.3100, 0.3300), (0.3100, 0.3400),
    (0.3200, 0.3300), (0.3200, 0.3400),
]


def _find_spot_index(wx: float, wy: float, tol: float = 1e-4) -> int:
    """Look up a (wx, wy) world coordinate's 0-based index in
    CYLINDER_JUNCTIONS, within a small floating-point tolerance. Raises a
    clear error (naming the nearest candidates) rather than silently
    matching the wrong grid point if nothing is close enough."""
    for idx, (jx, jy) in enumerate(CYLINDER_JUNCTIONS):
        if abs(jx - wx) < tol and abs(jy - wy) < tol:
            return idx
    nearest_idxs = sorted(
        range(len(CYLINDER_JUNCTIONS)),
        key=lambda i: (CYLINDER_JUNCTIONS[i][0] - wx) ** 2 + (CYLINDER_JUNCTIONS[i][1] - wy) ** 2,
    )[:3]
    nearest = ", ".join(
        f"[{i}]=({CYLINDER_JUNCTIONS[i][0]:.4f},{CYLINDER_JUNCTIONS[i][1]:.4f})"
        for i in nearest_idxs
    )
    raise SystemExit(
        f"--spot_start coordinate ({wx:.4f},{wy:.4f}) doesn't match any "
        f"CYLINDER_JUNCTIONS point. Closest candidates: {nearest}"
    )


def _resolve_spot_start(raw: str) -> int:
    """--spot_start accepts either a plain 0-based index ('159') or a
    cylinder world coordinate 'wx,wy' (e.g. '0.0200,0.0300') — the same
    coordinate printed in this script's own [SPOT] log lines — and this
    resolves either form to the 0-based CYLINDER_JUNCTIONS index to start
    at. A coordinate matching CYLINDER_JUNCTIONS[0] resolves to 0, i.e. the
    very start of the sweep, same as the default."""
    raw = raw.strip()
    if "," in raw:
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 2:
            raise SystemExit(f"--spot_start coordinate {raw!r} must be 'wx,wy' (2 numbers, metres)")
        wx, wy = float(parts[0]), float(parts[1])
        return _find_spot_index(wx, wy)
    return int(raw)


args_cli.spot_start = _resolve_spot_start(_spot_start_raw)


def pix2world_real(col: float, row: float):
    """Real-camera pixel (col, row) → world (X, Y) in metres."""
    import cv2 as _cv2_h
    pt  = np.array([[[float(col), float(row)]]], dtype=np.float32)
    out = _cv2_h.perspectiveTransform(pt, _H_REAL.astype(np.float32))
    return float(out[0, 0, 0]), float(out[0, 0, 1])


# ── Anchor-pixel parallax correction ────────────────────────────────────────
# Ported verbatim (2026-11-19) from run_policy_in_sim.py's
# detect_cylinder_in_real(), which applies this same fixed cm-based pixel
# offset to a detected blob's bounding-box corner before the pix2world_real()
# homography. Here it's applied directly to a manually-specified --anchors
# pixel instead of a detected corner — same offsets, same half-image-
# dependent direction flip (the camera's tilt means the "near" and "far"
# edges of an object's silhouette swap sides between the top and bottom
# halves of the frame, at the row=240 midline).
#
# PX_PER_CM = 9.6 is the same scale factor used there (1.5cm → round(1.5*9.6)
# = 14px, matching detect_cylinder_in_real()'s "anchor-corner method, 1.5 cm
# = 14 px" comment exactly).
_PX_PER_CM          = 9.6
_CYL_ANCHOR_OFF_PX  = round(1.5 * _PX_PER_CM)   # 14 — cylinder, both axes
_CUP_ANCHOR_X_OFF_PX = round(3.0 * _PX_PER_CM)  # 29 — cup, column axis
_CUP_ANCHOR_Y_OFF_PX = round(4.0 * _PX_PER_CM)  # 38 — cup, row axis


#   detect_cylinder_in_real() picks which half-offset to apply using the
#   detected blob's CENTROID row (py / cup_py) vs 240 — but by the time an
#   --anchors spot gets here, the centroid is gone; all we have is the
#   anchor pixel itself (the point the user clicked, or a value copied
#   from print_real_episode_pixels.py's "anchor" column). So this
#   approximates the branch decision using the ANCHOR row instead of the
#   true centroid row. Those normally land on the same side of 240 — but
#   not always: the anchor row IS the centroid row shifted toward 240 by
#   the correction offset itself (object's bbox far edge), so whenever the
#   true centroid sits within the offset distance of 240 (38px for the
#   cup's row offset, 14px for the cylinder's), the anchor can cross to
#   the OTHER side of 240 and this picks the wrong — opposite-sign —
#   correction (confirmed 2026-11-20: REAL episode 2's cup centroid row is
#   195 — comfortably top-half — but its anchor row is exactly 240, so
#   this function's `< 240` test picked the bottom-half branch, landing
#   ~76px / ~7.8cm off from the real placement). There is no way to fully
#   fix this from the anchor pixel alone — the centroid information is
#   lost by design (that's what makes --anchors take a single raw point).
#   To reproduce a KNOWN real episode exactly, use --world_coords with its
#   printed "Cylinder world:"/"Cup world:" values instead — that bypasses
#   this whole reconstruction. See the ambiguous-zone warning printed
#   below when building spots.
def correct_cylinder_anchor_px(anchor_col: float, anchor_row: float):
    """Raw cylinder anchor pixel → parallax-corrected pixel.

    Approximates detect_cylinder_in_real()'s cylinder branch — see the
    ambiguous-zone caveat in the comment above this function."""
    if anchor_row >= 240:
        return anchor_col - _CYL_ANCHOR_OFF_PX, anchor_row + _CYL_ANCHOR_OFF_PX
    else:
        return anchor_col - _CYL_ANCHOR_OFF_PX, anchor_row - _CYL_ANCHOR_OFF_PX


def correct_cup_anchor_px(anchor_col: float, anchor_row: float):
    """Raw cup anchor pixel → parallax-corrected pixel.

    Approximates detect_cylinder_in_real()'s cup branch (same
    tuned-2026-11-18 3.0cm/4.0cm offsets) — see the ambiguous-zone caveat
    in the comment above correct_cylinder_anchor_px()."""
    if anchor_row < 240:
        return anchor_col + _CUP_ANCHOR_X_OFF_PX, anchor_row - _CUP_ANCHOR_Y_OFF_PX
    else:
        return anchor_col + _CUP_ANCHOR_X_OFF_PX, anchor_row + _CUP_ANCHOR_Y_OFF_PX


def anchor_ambiguity_warning(cyl_anchor_row: float, cup_anchor_row: float) -> str | None:
    """Returns a warning string if either anchor row is close enough to the
    240 midline that correct_cylinder_anchor_px()/correct_cup_anchor_px()
    could plausibly have picked the wrong half (see the caveat above those
    functions) — or None if both are safely outside that band."""
    msgs = []
    if 240 - _CYL_ANCHOR_OFF_PX <= cyl_anchor_row <= 240 + _CYL_ANCHOR_OFF_PX:
        msgs.append(f"cylinder anchor row {cyl_anchor_row:.0f} is within "
                     f"{_CYL_ANCHOR_OFF_PX}px of the row=240 midline")
    if 240 - _CUP_ANCHOR_Y_OFF_PX <= cup_anchor_row <= 240 + _CUP_ANCHOR_Y_OFF_PX:
        msgs.append(f"cup anchor row {cup_anchor_row:.0f} is within "
                     f"{_CUP_ANCHOR_Y_OFF_PX}px of the row=240 midline")
    if not msgs:
        return None
    return ("ambiguous correction direction — " + "; ".join(msgs) + " — the "
            "placement may land on the wrong side; verify with a debug "
            "image, or use --world_coords instead if you already know the "
            "corrected real-world coordinate for this spot")


REAL_TO_ISAAC_X_OFFSET_M = +0.32
REAL_TO_ISAAC_Y_OFFSET_M = +0.11


def real_world_to_isaac(wx, wy):
    return (
        float(-wx + REAL_TO_ISAAC_X_OFFSET_M),
        float( wy + REAL_TO_ISAAC_Y_OFFSET_M),
    )


def list_real_episode_indices(real_root: str) -> list[int]:
    meta_pq = os.path.join(real_root, "meta", "episodes", "chunk-000", "file-000.parquet")
    df = pd.read_parquet(meta_pq)
    return sorted(df["episode_index"].unique().tolist())


def load_real_episode_actions(real_root: str, episode_idx: int, n_frames: int):
    """First n_frames 'action' rows for episode_idx — used only for the
    warm-up replay (settling the arm pose before the policy takes over)."""
    chunk_idx = episode_idx // 500
    candidates = [
        f"{real_root}/data/chunk-000/file-000.parquet",
        f"{real_root}/data/chunk-{chunk_idx:03d}/file-000.parquet",
        f"{real_root}/data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet",
        f"{real_root}/data/chunk-000/episode_{episode_idx:06d}.parquet",
    ]
    df = None
    for p in candidates:
        if os.path.exists(p):
            _df = pd.read_parquet(p)
            if episode_idx in _df["episode_index"].values:
                df = _df
                break
    if df is None:
        for p in sorted(glob.glob(f"{real_root}/data/**/*.parquet", recursive=True)):
            _df = pd.read_parquet(p)
            if episode_idx in _df["episode_index"].values:
                df = _df
                break
    if df is None:
        raise RuntimeError(f"Episode {episode_idx} not found in any parquet under {real_root}/data/")
    ep_df = df[df["episode_index"] == episode_idx].sort_values("frame_index")
    return [row["action"] for _, row in ep_df.head(n_frames).iterrows()]


def place_cylinder_at_coords(env, wx, wy):
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.059)
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["cylinder"]

    pose_t = torch.tensor([[_ix, _iy, 0.059, 1.0, 0.0, 0.0, 0.0]],
                          dtype=torch.float32, device=device)
    vel_t  = torch.zeros(1, 6, dtype=torch.float32, device=device)

    physx_ok = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            obj.write_root_link_pose_to_sim(pose_t)
            obj.write_root_com_velocity_to_sim(vel_t)
        physx_ok = True
    except Exception as _e1:
        print(f"[PLACE] write_root_link_pose_to_sim failed ({_e1})")

    if not physx_ok:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                _view = obj.root_view
            try:
                _view.set_transforms(pose_t.cpu().numpy(), indices=None)
                _view.set_velocities(vel_t.cpu().numpy(), indices=None)
                physx_ok = True
            except Exception:
                pos_np = pose_t[:, :3].cpu().numpy()
                rot_np = pose_t[:, 3:].cpu().numpy()
                _view.set_world_poses(positions=pos_np, orientations=rot_np, indices=None)
                physx_ok = True
        except Exception as _e2:
            print(f"[PLACE] root_view access failed ({_e2})")

    if not physx_ok:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                state = obj.data.root_state_w.clone()
                state[:, :3]  = torch.tensor([list(xyz)], dtype=torch.float32, device=device)
                state[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
                state[:, 7:]  = 0.0
                obj.write_root_state_to_sim(state)
        except Exception as _e3:
            print(f"[PLACE] write_root_state_to_sim failed ({_e3})")

    stage = omni.usd.get_context().get_stage()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                _prim_paths = obj.root_view.prim_paths
            except AttributeError:
                _prim_paths = obj.root_physx_view.prim_paths
        prim_path = "/".join(_prim_paths[0].split("/")[:5])
    except Exception:
        prim_path = obj.cfg.prim_path.replace("{ENV_IDX}", "0")
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        xf   = UsdGeom.Xformable(prim)
        t_op = next((op for op in xf.GetOrderedXformOps()
                     if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
        if t_op is None:
            t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*xyz))
    else:
        print(f"[PLACE] WARNING: cylinder prim not found at {prim_path}")


def place_cup_at_coords(env, wx, wy):
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.060)
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["target"]

    pose_t = torch.tensor([[_ix, _iy, 0.060, 1.0, 0.0, 0.0, 0.0]],
                          dtype=torch.float32, device=device)
    vel_t  = torch.zeros(1, 6, dtype=torch.float32, device=device)

    physx_ok = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            obj.write_root_link_pose_to_sim(pose_t)
            obj.write_root_com_velocity_to_sim(vel_t)
        physx_ok = True
    except Exception as _e1:
        print(f"[CUP] write_root_link_pose_to_sim failed ({_e1})")

    if not physx_ok:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                _view = obj.root_view
            try:
                _view.set_transforms(pose_t.cpu().numpy(), indices=None)
                _view.set_velocities(vel_t.cpu().numpy(), indices=None)
                physx_ok = True
            except Exception:
                pos_np = pose_t[:, :3].cpu().numpy()
                rot_np = pose_t[:, 3:].cpu().numpy()
                _view.set_world_poses(positions=pos_np, orientations=rot_np, indices=None)
                physx_ok = True
        except Exception as _e2:
            print(f"[CUP] root_view access failed ({_e2})")

    if not physx_ok:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                state = obj.data.root_state_w.clone()
                state[:, :3]  = torch.tensor([list(xyz)], dtype=torch.float32, device=device)
                state[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
                state[:, 7:]  = 0.0
                obj.write_root_state_to_sim(state)
        except Exception as _e3:
            print(f"[CUP] write_root_state_to_sim failed ({_e3})")

    stage = omni.usd.get_context().get_stage()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                _prim_paths = obj.root_view.prim_paths
            except AttributeError:
                _prim_paths = obj.root_physx_view.prim_paths
        prim_path = "/".join(_prim_paths[0].split("/")[:5])
    except Exception:
        prim_path = obj.cfg.prim_path.replace("{ENV_IDX}", "0")
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        xf   = UsdGeom.Xformable(prim)
        t_op = next((op for op in xf.GetOrderedXformOps()
                     if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
        if t_op is None:
            t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*xyz))
    else:
        print(f"[CUP] WARNING: target prim not found at {prim_path}")


def main():
    real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args_cli.real_repo_id}")
    out_root  = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args_cli.out_id}")

    if os.path.exists(out_root):
        if args_cli.overwrite:
            shutil.rmtree(out_root)
            print(f"[OUT] Deleted existing dataset at {out_root}")
        else:
            raise RuntimeError(
                f"Output dataset already exists: {out_root}\nUse --overwrite to delete and recreate it."
            )
    os.makedirs(out_root, exist_ok=True)

    # ── Resolve which spots to try ────────────────────────────────────────────
    # Exactly one of two ways in (enforced above, at arg-parse time):
    #   --anchors: RAW anchor pixel coords, 'cylCol,cylRow,cupCol,cupRow' per
    #     spot, semicolon-separated. Each anchor is run through
    #     correct_cylinder_anchor_px()/correct_cup_anchor_px() (parallax
    #     correction) and then pix2world_real() (pixel → world metres) here —
    #     callers never need to compute the corrected pixel or world
    #     position themselves, just supply the anchor point.
    #   --world_coords: ALREADY-CORRECTED real-world metres,
    #     'cylWx,cylWy,cupWx,cupWy' per spot — fed straight to
    #     place_cylinder_at_coords()/place_cup_at_coords() with no further
    #     correction or homography. Use this to reproduce a known REAL
    #     episode's exact placement from its printed "Cylinder world:"/
    #     "Cup world:" values (its printed pixel CENTROID is a different
    #     point than the anchor-corner the correction is computed from, so
    #     --anchors with that centroid pixel will NOT reproduce it).
    # Every spot = one of the hardcoded CYLINDER_JUNCTIONS points, paired
    # with the single --cup_coords value (cup held fixed for the whole run).
    # No --anchors/--world_coords parsing here — this script's whole point
    # is to sweep the embedded 527-point grid without retyping coordinates.
    # --spot_start/--spot_end slice into CYLINDER_JUNCTIONS (Python slice
    # semantics: start inclusive, end exclusive) so one run can cover just
    # part of the 527 points — the dataset is only written to disk once, at
    # the very end of this whole loop, so splitting a big sweep into several
    # --out_id-separated chunk runs bounds how much a crash/hang in any one
    # of them can cost you.
    cup_wx, cup_wy = args_cli.cup_wx, args_cli.cup_wy
    _junction_slice = CYLINDER_JUNCTIONS[args_cli.spot_start:args_cli.spot_end]
    spots: list[dict] = []
    for cyl_wx, cyl_wy in _junction_slice:
        spots.append({
            "label":        f"world(cyl=({cyl_wx:+.4f},{cyl_wy:.4f}) "
                             f"cup=({cup_wx:+.4f},{cup_wy:.4f}))",
            "cyl_anchor_px": None, "cup_anchor_px": None,
            "cyl_corr_px":   None, "cup_corr_px":   None,
            "cyl_wx": cyl_wx, "cyl_wy": cyl_wy,
            "cup_wx": cup_wx, "cup_wy": cup_wy,
        })
    if not spots:
        _end_disp = args_cli.spot_end if args_cli.spot_end is not None else len(CYLINDER_JUNCTIONS)
        raise SystemExit(
            f"CYLINDER_JUNCTIONS[{args_cli.spot_start}:{_end_disp}] is empty — "
            f"nothing to run (list has {len(CYLINDER_JUNCTIONS)} entries total, "
            f"check --spot_start/--spot_end)"
        )

    print("=" * 70)
    print("  create_new_episodes.py — harvest new training episodes")
    print(f"  Task          : {args_cli.task}")
    print(f"  Policy        : {args_cli.policy_path}")
    print(f"  Output dataset: {out_root}")
    _end_disp = args_cli.spot_end if args_cli.spot_end is not None else len(CYLINDER_JUNCTIONS)
    print(f"  Spots         : {len(spots)}  "
          f"(CYLINDER_JUNCTIONS[{args_cli.spot_start}:{_end_disp}] of {len(CYLINDER_JUNCTIONS)} total)")
    for _s in spots:
        print(f"    {_s['label']}")
        if _s["cyl_corr_px"] is not None:
            _ccx, _ccy = _s["cyl_corr_px"]
            _kcx, _kcy = _s["cup_corr_px"]
            print(f"      cyl: anchor_px={_s['cyl_anchor_px']}  corrected_px=({_ccx:.0f},{_ccy:.0f})  "
                  f"world=({_s['cyl_wx'] * 100:+.2f}cm, {_s['cyl_wy'] * 100:+.2f}cm) "
                  f"= ({_s['cyl_wx']:+.4f}, {_s['cyl_wy']:.4f})m")
            print(f"      cup: anchor_px={_s['cup_anchor_px']}  corrected_px=({_kcx:.0f},{_kcy:.0f})  "
                  f"world=({_s['cup_wx'] * 100:+.2f}cm, {_s['cup_wy'] * 100:+.2f}cm) "
                  f"= ({_s['cup_wx']:+.4f}, {_s['cup_wy']:.4f})m")
        else:
            print(f"      cyl: world=({_s['cyl_wx'] * 100:+.2f}cm, {_s['cyl_wy'] * 100:+.2f}cm) "
                  f"= ({_s['cyl_wx']:+.4f}, {_s['cyl_wy']:.4f})m  (given directly, no correction applied)")
            print(f"      cup: world=({_s['cup_wx'] * 100:+.2f}cm, {_s['cup_wy'] * 100:+.2f}cm) "
                  f"= ({_s['cup_wx']:+.4f}, {_s['cup_wy']:.4f})m  (given directly, no correction applied)")
    print(f"  Checkpoint    : every {args_cli.checkpoint_every} successful episode(s)")
    print(f"  Num attempts  : {args_cli.num_attempts} per spot (runs all of them, keeps every success)")
    print(f"  Max steps     : {args_cli.max_steps} per attempt")
    print(f"  Success tol   : {args_cli.success_xy_tol * 100:.1f} cm")
    print(f"  Post-success  : {args_cli.post_success_steps} extra step(s)")
    print("=" * 70)

    # ── Init Isaac Lab env ────────────────────────────────────────────────────
    print("\n[SIM] Initialising Isaac Lab …")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=None, use_fabric=True)
    env = gym.make(args_cli.task, cfg=env_cfg)
    cameras = {
        obj.replace("camera_", ""): {
            "height": getattr(env.unwrapped.scene.cfg, obj).height,
            "width":  getattr(env.unwrapped.scene.cfg, obj).width,
        }
        for obj in env.unwrapped.scene.keys()
        if obj.startswith("camera_")
    }
    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device, port="dummy", id="harvest",
        cameras=cameras, fps=FPS, kind="follower",
    )
    robot_iface.init_device()
    robot_iface.make_policy(args_cli.policy_path)

    obs, _ = env.reset()
    for _ in range(10):
        simulation_app.update()

    # ── Cosmetic setup — camera pose / mat texture / robot recolor ───────────
    # Best-effort, non-fatal — same as the other two scripts, so debug images
    # look the same.
    try:
        import omni.usd
        import omni.kit.viewport.utility as _vp_util
        from pxr import UsdGeom, Gf, Sdf
        stage = omni.usd.get_context().get_stage()
        _CAM_PATH = "/World/envs/env_0/CameraOverhead"
        for _old in ["/World/envs/env_0/DebugSideCamera", "/World/envs/env_0/DebugPerspCamera"]:
            if stage.GetPrimAtPath(_old).IsValid():
                stage.RemovePrim(Sdf.Path(_old))
        cam_prim = stage.GetPrimAtPath(_CAM_PATH)
        if cam_prim.IsValid():
            xf  = UsdGeom.Xformable(cam_prim)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            _cp = env_cfg.scene.camera_overhead.offset.pos
            for t in ("xformOp:translate", "xformOp:translation"):
                if t in ops:
                    ops[t].Set(Gf.Vec3d(float(_cp[0]), float(_cp[1]), float(_cp[2]))); break
            _rot = env_cfg.scene.camera_overhead.offset.rot
            qx, qy, qz, qw = float(_rot[0]), float(_rot[1]), float(_rot[2]), float(_rot[3])
            for r in ("xformOp:orient", "xformOp:orientation"):
                if r in ops:
                    ops[r].Set(Gf.Quatd(qw, qx, qy, qz)); break
            if "xformOp:rotateXYZ" in ops:
                ops["xformOp:rotateXYZ"].Set(Gf.Vec3f(0.0, 0.0, 180.0))
            simulation_app.update()
            try:
                _vp = _vp_util.get_active_viewport()
                _vp.camera_path = _CAM_PATH
                try:
                    _vp.set_texture_resolution((640, 480))
                except Exception:
                    pass
            except Exception as _vp_e:
                print(f"[CAM] Viewport camera_path setup failed (continuing): {_vp_e}")
        else:
            print(f"[CAM] WARNING: {_CAM_PATH} not found in stage")
    except Exception as _cam_e:
        print(f"[CAM] USD camera setup failed (continuing): {_cam_e}")

    try:
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _tex_path   = os.path.join(_script_dir, "graphpaper_mat.png")
        sys.path.insert(0, _script_dir)
        from apply_graphpaper_texture import apply_graphpaper_texture as _apply_tex
        import omni.usd as _omni_usd_tex
        _tex_stage = _omni_usd_tex.get_context().get_stage()
        _apply_tex(_tex_stage, texture_path=_tex_path)
        simulation_app.update()
    except Exception as _tex_e:
        print(f"[SIM] apply_graphpaper_texture failed (continuing): {_tex_e}")

    try:
        import omni.usd as _omni_usd_rc
        _rc_stage = _omni_usd_rc.get_context().get_stage()
        from apply_robot_recolor import apply_robot_recolor as _apply_recolor
        _n_recoloured = _apply_recolor(_rc_stage)
        if _n_recoloured:
            simulation_app.update()
    except Exception as _rc_e:
        print(f"[SIM] Robot recolour failed (continuing): {_rc_e}")

    from omni.timeline import get_timeline_interface
    timeline = get_timeline_interface()
    timeline.play()

    # ── Harvest loop ──────────────────────────────────────────────────────────
    # The dataset is checkpointed to disk every --checkpoint_every successful
    # episodes, not just once at the very end. Each checkpoint closes out the
    # current video/data "file" segment (file_index N) and rewrites the small
    # cumulative metadata (tasks/episodes/stats/info), so out_root is a
    # complete, loadable LeRobot v3.0 dataset at every checkpoint boundary.
    # This bounds how much a crash or hang (like the 2026-11-21/22 overnight
    # run, which lost 188 in-memory episodes because nothing had ever hit
    # disk) can cost you to at most --checkpoint_every episodes.
    all_rows:     list[dict] = []   # every row ever captured (for stats.json)
    seg_rows:     list[dict] = []   # rows captured since the last checkpoint
    episode_meta: list[dict] = []
    global_index  = 0
    new_ep_idx    = 0
    current_file_idx = 0
    episodes_since_checkpoint = 0
    results_summary: list[dict] = []

    def _video_path(file_idx: int) -> str:
        return os.path.join(out_root, "videos", VIDEO_KEY, "chunk-000", f"file-{file_idx:03d}.mp4")

    writer = AV1VideoWriter(_video_path(current_file_idx), fps=FPS, width=IMG_W, height=IMG_H)

    def _checkpoint(final: bool = False):
        """Flush everything captured so far to disk. Safe to call repeatedly:
        closes out the current video/data segment (if it has any new rows)
        and rewrites the cumulative metadata so out_root is a complete,
        loadable dataset up to this point even if the process dies right
        after this call returns."""
        nonlocal writer, seg_rows, current_file_idx

        wrote_segment = len(seg_rows) > 0
        if wrote_segment:
            writer.close()
            write_data_parquet(seg_rows, os.path.join(out_root, "data", "chunk-000"),
                                file_idx=current_file_idx)
            seg_rows = []
            current_file_idx += 1
            if not final:
                writer = AV1VideoWriter(_video_path(current_file_idx), fps=FPS,
                                         width=IMG_W, height=IMG_H)
        elif final:
            # Nothing new since the last checkpoint — just close the empty
            # trailing writer, don't write a 0-row segment file for it.
            writer.close()

        if not episode_meta:
            return  # nothing captured yet at all — no metadata to write

        write_tasks_parquet(out_root, task=args_cli.task_text)

        episode_meta.sort(key=lambda x: x["episode_index"])
        cumulative = 0
        for ep in episode_meta:
            ep["dataset_from_index"] = cumulative
            cumulative += ep["length"]
            ep["dataset_to_index"]   = cumulative

        write_episodes_meta(episode_meta, out_root)
        write_stats_json(out_root, all_rows)
        write_info_json(out_root, len(episode_meta), len(all_rows))
        print(f"  [CHECKPOINT] {len(episode_meta)} episode(s), {len(all_rows)} frame(s) "
              f"saved to disk so far → {out_root}", flush=True)

    for _spot_i, spot in enumerate(spots):
        cyl_wx, cyl_wy = spot["cyl_wx"], spot["cyl_wy"]
        cup_wx, cup_wy = spot["cup_wx"], spot["cup_wy"]
        _tag = f"spot{_spot_i:02d}"
        print(f"\n[SPOT] {spot['label']}  cyl=({cyl_wx:+.4f},{cyl_wy:.4f})m  "
              f"cup=({cup_wx:+.4f},{cup_wy:.4f})m — "
              f"{args_cli.num_attempts} attempt(s), keeping every success")

        spot_success_count = 0
        last_final_dist = None

        for attempt in range(args_cli.num_attempts):
            attempt_start_t = time.time()
            print(f"  attempt {attempt}: started {time.strftime('%H:%M:%S')}", flush=True)

            obs, _ = env.reset()
            for _ in range(20):
                simulation_app.update()
            clear_reset_buf(env)

            # Double-place pattern (clears stale TGS warm-starts from reset).
            place_cylinder_at_coords(env, cyl_wx, cyl_wy)
            place_cup_at_coords(env, cup_wx, cup_wy)
            env.unwrapped.sim.step(render=False)
            place_cylinder_at_coords(env, cyl_wx, cyl_wy)
            place_cup_at_coords(env, cup_wx, cup_wy)
            for _ in range(5):
                simulation_app.update()

            # Only save debug images for the first attempt of a spot and
            # (later, retroactively) each successful attempt — not all
            # --num_attempts of them.
            save_imgs = (attempt == 0) and not args_cli.no_debug_images
            if save_imgs:
                save_sim_frame(env, os.path.join(OUT_DIR, f"debug_newep_{_tag}_preskip.png"))

            # ── Warm-up (not recorded) ────────────────────────────────────────
            if args_cli.skip_frames > 0:
                try:
                    _warmup_actions = load_real_episode_actions(
                        real_root, args_cli.warmup_episode, args_cli.skip_frames
                    )
                    for _wa in _warmup_actions:
                        _real_action_t = torch.tensor(_wa, dtype=torch.float32, device=env.unwrapped.device)
                        _sim_action_t = robot_iface.get_mapped_actions_vectorized(_real_action_t)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", DeprecationWarning)
                            obs, _, _, _, _ = env.step(_sim_action_t.unsqueeze(0))
                        simulation_app.update()
                        env.unwrapped.sim.render()
                except Exception as _wu_e:
                    print(f"[WARMUP] failed ({_wu_e}) — policy starts from raw post-reset pose")

            if save_imgs:
                save_sim_frame(env, os.path.join(OUT_DIR, f"debug_newep_{_tag}_step000.png"))

            robot_iface.policy.reset()

            # ── Closed-loop rollout, buffered in memory ───────────────────────
            buf_frames:  list[np.ndarray] = []
            buf_actions: list[list] = []
            buf_states:  list[list] = []
            success = False
            success_step = None
            post_success_remaining = None
            final_dist = None
            term_flag = trunc_flag = False
            step = 0
            last_heartbeat_t = attempt_start_t
            attempt_crashed = False
            crash_info = None

            try:
                for step in range(args_cli.max_steps):
                    now_t = time.time()
                    if now_t - last_heartbeat_t >= 10.0:
                        elapsed = now_t - attempt_start_t
                        rate = (step + 1) / elapsed if elapsed > 0 else 0.0
                        print(f"    [heartbeat {time.strftime('%H:%M:%S')}] "
                              f"attempt {attempt}: step {step}/{args_cli.max_steps}  "
                              f"elapsed={elapsed:.1f}s  ~{rate:.1f} steps/s", flush=True)
                        last_heartbeat_t = now_t

                    joint_pos_rad = get_joint_pos_rad(obs)
                    observation_frame = robot_iface.sim_obs_to_policy_processor(joint_pos_rad, obs["visual"])

                    action_values = lerobot_predict_action(
                        observation=observation_frame,
                        policy=robot_iface.policy,
                        device=get_safe_torch_device(robot_iface.policy.config.device),
                        preprocessor=robot_iface.preprocessor,
                        postprocessor=robot_iface.postprocessor,
                        use_amp=robot_iface.policy.config.use_amp,
                        task=args_cli.task_text,
                        robot_type=robot_iface.robot.robot_type,
                    )
                    sim_action = robot_iface.prediction_to_sim_processor(action_values, observation_frame)

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        obs, _, term_flag, trunc_flag, _ = env.step(sim_action.unsqueeze(0))

                    simulation_app.update()
                    env.unwrapped.sim.render()

                    frame_rgb = capture_frame(obs)
                    if frame_rgb is None:
                        frame_rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
                    sim_state = get_sim_observation_state(obs, robot_iface, row_fallback=[0.0] * 6)
                    action_list = _to_list6(action_values)

                    buf_frames.append(frame_rgb)
                    buf_actions.append(action_list)
                    buf_states.append(sim_state)

                    dist = check_distance(env)
                    final_dist = dist

                    if not success and dist <= args_cli.success_xy_tol:
                        success = True
                        success_step = step
                        post_success_remaining = args_cli.post_success_steps

                    if success:
                        if post_success_remaining <= 0:
                            break
                        post_success_remaining -= 1

                    if bool(term_flag) or bool(trunc_flag):
                        break
            except Exception:
                attempt_crashed = True
                crash_info = traceback.format_exc()
                print(f"  attempt {attempt}: [CRASH] unhandled exception at step {step} "
                      f"(elapsed={time.time() - attempt_start_t:.1f}s) — treating this "
                      f"attempt as failed and continuing:", flush=True)
                print(crash_info, flush=True)

            attempt_elapsed = time.time() - attempt_start_t
            last_final_dist = final_dist

            if success:
                spot_success_count += 1
                recorded = len(buf_actions)
                _crash_note = "  [crashed during post-success settle, settle truncated]" if attempt_crashed else ""
                print(f"  attempt {attempt}: SUCCESS at step {success_step}  "
                      f"final_dist={final_dist * 100:.1f}cm  ({recorded} frame(s) captured) "
                      f"→ episode {new_ep_idx}  elapsed={attempt_elapsed:.1f}s{_crash_note}")

                if not args_cli.no_debug_images:
                    # Suffixed with the new episode index (not just _tag) —
                    # a spot can now succeed more than once, and each
                    # success's debug image should survive, not get
                    # overwritten by the next one.
                    save_sim_frame(env, os.path.join(OUT_DIR, f"debug_newep_{_tag}_ep{new_ep_idx:04d}_success.png"))

                ep_from_ts = writer.current_offset_s
                ep_rows: list[dict] = []
                for i in range(recorded):
                    writer.write(buf_frames[i])
                    row = {
                        "action":            buf_actions[i],
                        "observation.state": buf_states[i],
                        "timestamp":         float(i) / FPS,
                        "frame_index":       int(i),
                        "episode_index":     int(new_ep_idx),
                        "index":             int(global_index),
                        "task_index":        TASK_INDEX,
                    }
                    ep_rows.append(row)
                    global_index += 1
                writer.end_episode(recorded)
                all_rows.extend(ep_rows)
                seg_rows.extend(ep_rows)

                ep_to_ts = ep_from_ts + recorded / FPS
                ep_stats = compute_ep_stats(ep_rows)
                ep_entry: dict = {
                    "episode_index":    int(new_ep_idx),
                    "tasks":            [args_cli.task_text],
                    "length":           int(recorded),
                    "data/chunk_index": 0,
                    "data/file_index":  current_file_idx,
                    "dataset_from_index": 0,
                    "dataset_to_index":   0,
                    TS_COL:                              ep_from_ts,
                    f"videos/{VIDEO_KEY}/to_timestamp":  ep_to_ts,
                    CHUNK_COL:                           0,
                    FILE_COL:                            current_file_idx,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index":  current_file_idx,
                }
                for feat, stat_dict in ep_stats.items():
                    for stat_name, val in stat_dict.items():
                        ep_entry[f"stats/{feat}/{stat_name}"] = val
                episode_meta.append(ep_entry)

                results_summary.append({
                    "label": spot["label"], "attempts": attempt + 1,
                    "success": True, "episode_index": new_ep_idx,
                    "final_dist_cm": final_dist * 100,
                })
                new_ep_idx += 1
                episodes_since_checkpoint += 1
                if episodes_since_checkpoint >= args_cli.checkpoint_every:
                    _checkpoint(final=False)
                    episodes_since_checkpoint = 0
                # No break — run every attempt for this spot regardless of
                # success, and keep each successful one as its own episode
                # (duplicates included).
            else:
                _fd_str = f"{final_dist * 100:.1f}cm" if final_dist is not None else "n/a"
                if attempt_crashed or (attempt + 1) % 10 == 0 or attempt == args_cli.num_attempts - 1:
                    _crash_note = "  [CRASHED — see traceback above]" if attempt_crashed else ""
                    print(f"  attempt {attempt}: failed  final_dist={_fd_str}  "
                          f"elapsed={attempt_elapsed:.1f}s{_crash_note}")

        if spot_success_count == 0:
            print(f"  [SPOT] {spot['label']}: no success in "
                  f"{args_cli.num_attempts} attempt(s) — skipped, no episode added")
            results_summary.append({
                "label": spot["label"], "attempts": args_cli.num_attempts,
                "success": False, "episode_index": None,
                "final_dist_cm": last_final_dist * 100 if last_final_dist is not None else None,
            })
        else:
            print(f"  [SPOT] {spot['label']}: {spot_success_count}/"
                  f"{args_cli.num_attempts} attempt(s) succeeded — "
                  f"{spot_success_count} episode(s) added")

    # Final checkpoint — flushes any partial trailing segment and rewrites
    # the cumulative metadata one last time (also closes the video writer).
    _checkpoint(final=True)

    if new_ep_idx == 0:
        print("\n" + "=" * 70)
        print("  NO NEW EPISODES CAPTURED — nothing written to", out_root)
        print("=" * 70)
        env.close()
        return

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  HARVEST SUMMARY")
    n_ok = sum(1 for r in results_summary if r["success"])
    print(f"  {n_ok}/{len(results_summary)} spot(s) produced a new episode")
    for r in results_summary:
        if r["success"]:
            print(f"    {r['label']}: SUCCESS on attempt "
                  f"{r['attempts']:3d}  → episode {r['episode_index']}  "
                  f"final_dist={r['final_dist_cm']:.1f}cm")
        else:
            dist_str = f"{r['final_dist_cm']:.1f}cm" if r["final_dist_cm"] is not None else "n/a"
            print(f"    {r['label']}: no success in "
                  f"{r['attempts']} attempt(s)  (last final_dist={dist_str})")
    print(f"\n  New dataset written to: {out_root}")
    print(f"  {new_ep_idx} new episode(s), {len(all_rows)} total frame(s)")
    print("  This is a SEPARATE dataset — merge it into your training set the")
    print("  same way create_augmented_datasets.py combines datasets (decode")
    print("  + re-encode a combined video) before training on it.")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()