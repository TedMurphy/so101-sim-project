"""run_agent_in_sim.py — Vision-LLM agent control of the SO-101 in Isaac Lab,
as a head-to-head comparison against run_policy_in_sim.py's trained-ACT-policy
closed loop.

WHAT THIS IS, AND HOW IT DIFFERS FROM run_policy_in_sim.py
------------------------------------------------------------------------------
run_policy_in_sim.py asks a TRAINED ACT POLICY what to do every single sim
step (closed loop, continuous joint-space actions, learned from demonstration
data). This script instead asks an LLM (Claude, via the Anthropic API) what
to do — no training, no checkpoint, no demonstration data required at all.
Each "stage" (not every physics step — see QUERY RATE below), the agent is
shown the current overhead camera frame plus its own exact gripper world
position (from forward kinematics — see ORACLE STATE below for what's still
oracle and what isn't), and picks ONE of a small set of high-level motion
primitives via tool-calling. That primitive is then executed as a short
closed-loop inverse-kinematics move in sim (not raw joint deltas — an LLM
reasoning over a top-down image has a much easier time saying "move 3cm
toward the cylinder" than picking six joint angles), and the agent is asked
again once it's done.

This is directly inspired by Ilia Larchenko's "robot_MCP" project
(github.com/IliaLarchenko/robot_MCP, the subject of the "I Gave an Agent
Control of My Robot Arm" video) — same core idea (LLM + camera + tool-calling
instead of a trained policy) — but reimplemented from scratch against this
project's actual Isaac Lab sim env rather than robot_MCP's own real-hardware
MCP server, since robot_MCP has no sim backend and no IK/action plumbing for
this specific env. The REAL-episode-anchored starting positions, success
check, debug-image conventions, and summary table are all ported directly
from run_policy_in_sim.py so the two scripts' results are directly comparable.

ORACLE STATE — now split: gripper is oracle, cylinder/cup are vision-estimated
------------------------------------------------------------------------------
robot_MCP's real-hardware agent gets ONLY camera pixels — no ground truth,
because on a real robot there isn't any. This script originally handed the
agent exact world coordinates for the gripper, cylinder, AND target every
stage; that's now split, as a deliberate step toward running this on REAL
next: the GRIPPER's own position is still given as exact text (forward
kinematics from joint encoders is legitimately available on real hardware
too — it's proprioception, not vision), but the cylinder's and the target
cup's positions are NOT handed over anymore. The agent must call the
locate_object tool with a pixel coordinate it reads off the image to get a
world-frame estimate of where they are (see "Vision-based object
localization" near pixel_to_world_xy() for how that conversion works) —
exactly the capability the real robot will need, with no oracle to fall back
on. check_distance() still uses true oracle positions internally for scoring
episodes (never shown to the agent), same as before.

QUERY RATE: one Claude call per MOTION STAGE, not per physics step
------------------------------------------------------------------------------
Each stage = one primitive (move_relative / open_gripper / close_gripper /
done), executed open-loop in sim via inverse kinematics until it converges
or times out, THEN a fresh image+state is shown and the agent is asked again.
This is ~10-50x cheaper than re-querying every physics step, and since sim
isn't real-time-constrained there's no latency reason to go finer — if a
primitive's execution turns out to be wrong, the agent sees the consequence
at the next stage and can correct, same as a person would.

HIGH-LEVEL PRIMITIVES (the only five tools the agent can call)
------------------------------------------------------------------------------
  locate_object(object, pixel_col, pixel_row) — convert a pixel the agent
    identified in the current image into a SIM world (x, y) estimate, via
    pinhole back-projection against the object's known resting-height plane.
    See "Vision-based object localization" near pixel_to_world_xy().
  move_relative(dx_cm, dy_cm, dz_cm) — move the gripper by this much in SIM
    WORLD-frame cm (same frame place_cylinder_at_coords/place_cup_at_coords
    use), orientation held fixed (gripper always points straight down — this
    task has never needed any other wrist orientation; see WRIST ORIENTATION
    below). Clamped to ±args_cli.move_clamp_cm per axis per call (safety: no
    trained policy's implicit limits are protecting the hardware/sim here).
  open_gripper() / close_gripper() — drive the Jaw joint to this episode's
    OPEN / CLOSED setpoint. These setpoints are NOT hand-guessed radian
    values — see resolve_gripper_setpoints() below for why.
  done(success) — the agent's own belief that it finished (or has given up).
    This does NOT decide the recorded success/failure — exactly like
    run_policy_in_sim.py's own philosophy ("do our own geometric check
    rather than trusting the env's flags"), this script trusts only
    check_distance(), never the agent's self-report. done() just ends the
    episode early instead of burning the rest of --max_stages.

WRIST ORIENTATION
------------------------------------------------------------------------------
Every other script in this project (teleop recording, replay, ACT training/
inference) only ever operates with the gripper pointing straight down at the
mat — there is no evidence this task needs any other wrist orientation, and
giving the agent control over orientation too would both complicate the tool
schema and add a failure mode with no corresponding upside. So target
orientation is HELD FIXED every stage, at whatever orientation the arm
actually has at episode start (read once after warm-up, then reused as the
IK target orientation for every subsequent move_relative this episode) —
this sidesteps needing to hand-pick a "canonical down" quaternion ourselves.

INVERSE KINEMATICS — the one genuinely new, UNTESTED piece of this script
------------------------------------------------------------------------------
Everything else in this file is either ported near-verbatim from
run_policy_in_sim.py (REAL-episode anchoring, cosmetic setup, success check,
debug images, summary) or is new-but-low-risk (the Anthropic tool-calling
loop). The IK plumbing (isaaclab.controllers.DifferentialIKController) is
the one part that has NOT been run against this project's actual Isaac Lab
install and so is the most likely thing to need a fix on first run. Two
specific assumptions are flagged in-line where they occur:
  1. The PhysX Jacobian tensor omits the fixed base body, so body index N in
     robot.data corresponds to row N-1 in the Jacobian tensor (the standard
     offset applied in Isaac Lab's own IK example tasks for a fixed-base
     articulation — SO101_CFG sets fix_root_link=True, so this should apply
     here too, but hasn't been verified against this exact Isaac Lab build).
  2. robot.data.body_pos_w / body_quat_w (per-body world poses) and
     robot.data.root_pos_w / root_quat_w (articulation root world pose)
     exist with these exact names — standard Isaac Lab Articulation data
     fields, and root_pos_w is already proven in this codebase (RigidObjects
     use it identically — see check_distance() below), but body_pos_w itself
     isn't exercised anywhere else in this project's pasted scripts.
If the first run's IK output looks wrong (gripper doesn't move toward the
intended delta, or moves in a wrong/scaled direction), start by printing
jacobian.shape and robot.num_bodies right after get_jacobian() runs, and
check assumption 1 above first — that's the single most common Isaac Lab IK
integration bug.

GRIPPER OPEN/CLOSED SETPOINTS — data-driven, not guessed
------------------------------------------------------------------------------
Rather than hand-picking Jaw-joint radian values for "open" and "closed"
(risking a value that's mechanically wrong for this arm, or doesn't match
how the REAL teleop data defines open/closed), resolve_gripper_setpoints()
reads the actual min/max gripper.pos values out of this episode's own REAL
demonstration data and runs them through robot_iface.get_mapped_actions_
vectorized() — the exact same real-units→sim-radians conversion every other
script in this project already uses. This guarantees "open"/"closed" mean
the same thing here as they do in the training data.

Usage:
    ./isaaclab.sh -p run_agent_in_sim.py \\
        --num_episodes 5 \\
        --model claude-sonnet-4-5 \\
        --real_repo_id Screener2/AnchoredCamera_Final_20261028_141938

    --model             Anthropic model id to drive the agent (default
                        "claude-sonnet-4-5" — check
                        docs.claude.com/en/docs/about-claude/models for the
                        current recommended id; models are retired/renamed
                        over time so don't assume this default stays current).
    --api_key_env       Env var holding the Anthropic API key (default
                        "ANTHROPIC_API_KEY"). The key itself is never taken
                        as a CLI flag, to keep it out of shell history/process
                        listings — export it in your shell before running.
    --num_episodes, --episodes, --real_repo_id, --max_steps, --success_xy_tol,
    --post_success_steps, --skip_frames, --no_debug_images, --headless,
    --device            Same meaning as run_policy_in_sim.py's flags of the
                        same name.
    --max_stages        Max agent decision-calls per episode before forcing
                        a timeout (default 20 — a full approach/descend/
                        grasp/lift/transport/release/retreat sequence with a
                        couple of corrections, PLUS locate_object calls now
                        that the agent has to find the cylinder/cup itself
                        instead of being handed oracle coordinates).
    --stage_max_substeps  Max physics sub-steps a single move_relative/
                        gripper primitive is allowed to run before giving up
                        on convergence and moving to the next stage anyway
                        (default 180 = ~3s at the env's 60Hz control rate).
    --pos_tol_cm        IK convergence tolerance for move_relative, in cm
                        (default 1.5cm).
    --move_clamp_cm     Max |dx|,|dy|,|dz| the agent may request in one
                        move_relative call, in cm (default 8.0). Safety
                        clamp — there's no trained policy's implicit limits
                        protecting against a wild single-step command here.
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import warnings

from isaaclab.app import AppLauncher

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Vision-LLM agent control of the SO-101 in Isaac Lab.")
parser.add_argument("--task",            type=str, default="Lerobot-So101-Teleop-Cylinder-To-Target")
parser.add_argument("--model",           type=str, default="claude-sonnet-4-5",
                     help="Anthropic model id. Check docs.claude.com/en/docs/about-claude/models "
                          "for the current recommended id — this default may be stale by the "
                          "time you run this.")
parser.add_argument("--api_key_env",     type=str, default="ANTHROPIC_API_KEY",
                     help="Env var holding the Anthropic API key. Never pass the key itself as "
                          "a CLI flag.")
parser.add_argument("--num_episodes",    type=int, default=5)
parser.add_argument("--episodes",        type=str, default="",
                     help="Which REAL episode(s) to use as rollout starting positions, as a "
                          "comma list (e.g. '0,3,7') or 'all'. Same semantics as "
                          "run_policy_in_sim.py's --episodes.")
parser.add_argument("--real_repo_id",    type=str,
                     default="Screener2/AnchoredCamera_Final_20261028_141938")
parser.add_argument("--world_coords",    type=str, default="",
                     help="Placement spots as ALREADY-CORRECTED real-world metres — the same "
                          "(wx, wy) convention detect_cylinder_in_real() prints as 'Cylinder "
                          "world:'/'Cup world:' — fed straight to place_cylinder_at_coords()/"
                          "place_cup_at_coords() with NO anchor-pixel correction and NO "
                          "pix2world_real() homography applied. Semicolon-separated list of one "
                          "placement per synthetic episode, each as 'cylWx,cylWy,cupWx,cupWy' "
                          "(e.g. '0.0376,0.1165,0.6081,0.0828;0.1197,0.1977,0.6081,0.0828' for "
                          "two spots sharing one cup position). When given, this OVERRIDES "
                          "--episodes entirely — rollout_plan becomes sequential synthetic "
                          "indices 0..N-1 over these spots instead of real episode indices, and "
                          "no real-episode video detection runs at all. --real_repo_id is still "
                          "used, but only as the source for --warmup_episode's warm-up replay "
                          "and gripper-open/close calibration (there's no 'this episode's own "
                          "recorded data' for a synthetic spot). Ported from "
                          "create_new_episodes.py's --world_coords (same format, same offsets).")
parser.add_argument("--warmup_episode",  type=int, default=0,
                     help="Only used when --world_coords is given (a synthetic spot has no real "
                          "episode of its own to pull a warm-up/gripper-calibration source from). "
                          "Which episode of --real_repo_id to borrow for the warm-up replay "
                          "(first --skip_frames actions) and gripper open/close calibration "
                          "for EVERY synthetic episode (default 0 — any episode works, it's just "
                          "settling the arm pose and reading recorded gripper min/max, not "
                          "placing objects). Ignored entirely in normal --episodes mode, where "
                          "each episode still uses its own real_ep_idx for both, as before.")
parser.add_argument("--max_steps",       type=int, default=450,
                     help="Hard cap on total physics steps per episode (across all stages), "
                          "same safety role as run_policy_in_sim.py's --max_steps.")
parser.add_argument("--wrist_roll_test_deg", type=str, default="",
                     help="DIAGNOSTIC ONLY (2026-12-17, Ted): skips the whole agent loop for "
                          "episode 0 of whatever --episodes/--world_coords you also pass. Resets, "
                          "runs warm-up as normal, then holds Wrist_Roll at this many DEGREES "
                          "(instead of the normal _WRIST_ROLL_HORIZONTAL_RAD default) and idles "
                          "forever so you can look at the jaws in the viewport and tell whether "
                          "they read as horizontal or vertical. Ctrl+C to stop, then rerun with a "
                          "different value to try another candidate.")
parser.add_argument("--max_stages",      type=int, default=15,
                     help="NOMINAL agent decision-call budget per episode — a failed/stuck "
                          "attempt is cut off here, but once reached, an episode keeps running "
                          "past it as long as the cylinder is still visibly moving stage to "
                          "stage (still being carried), stopping the moment it stalls; "
                          "--max_steps is still the hard backstop regardless. Lowered from 20: "
                          "at small --move_clamp_cm the approach+grasp eats fewer of the old 20 "
                          "than it used to, but low-cm moves need more stages to cross the whole "
                          "workspace to the cup, so a lower nominal cap + stall-based extension "
                          "fits better than one fixed hard number either way.")
parser.add_argument("--stage_max_substeps", type=int, default=180,
                     help="Max physics sub-steps one primitive may run before giving up on "
                          "convergence and moving on anyway (default 180 ~= 3s at 60Hz).")
parser.add_argument("--pos_tol_cm",      type=float, default=1.5,
                     help="IK convergence tolerance for move_relative, in cm (default 1.5).")
parser.add_argument("--move_clamp_cm",   type=float, default=8.0,
                     help="Max |dx|,|dy|,|dz| the agent may request in one move_relative call, "
                          "in cm (default 8.0).")
parser.add_argument("--success_xy_tol",  type=float, default=0.04)
parser.add_argument("--post_success_steps", type=int, default=60)
parser.add_argument("--skip_frames",     type=int, default=30)
parser.add_argument("--no_debug_images", action="store_true")
AppLauncher.add_app_launcher_args(parser)

# Parse user flags before AppLauncher consumes sys.argv (same trick
# run_policy_in_sim.py/record_sim_episodes.py use).
_model            = "claude-sonnet-4-5"
_api_key_env      = "ANTHROPIC_API_KEY"
_num_episodes     = 5
_episodes_arg     = ""
_real_repo_id     = "Screener2/AnchoredCamera_Final_20261028_141938"
_world_coords_arg = ""
_warmup_episode   = 0
_max_steps        = 450
_wrist_roll_test_deg = ""
_max_stages       = 15
_stage_max_substeps = 180
_pos_tol_cm       = 1.5
_move_clamp_cm    = 8.0
_success_xy_tol   = 0.04
_post_success_steps = 60
_skip_frames      = 30
_no_debug_images  = False
_headless         = False
_device           = "cpu"
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--model" and _i + 1 < len(sys.argv):
        _model = sys.argv[_i + 1]
    elif _a == "--api_key_env" and _i + 1 < len(sys.argv):
        _api_key_env = sys.argv[_i + 1]
    elif _a == "--num_episodes" and _i + 1 < len(sys.argv):
        _num_episodes = int(sys.argv[_i + 1])
    elif _a == "--episodes" and _i + 1 < len(sys.argv):
        _episodes_arg = sys.argv[_i + 1]
    elif _a == "--real_repo_id" and _i + 1 < len(sys.argv):
        _real_repo_id = sys.argv[_i + 1]
    elif _a == "--world_coords" and _i + 1 < len(sys.argv):
        _world_coords_arg = sys.argv[_i + 1]
    elif _a == "--warmup_episode" and _i + 1 < len(sys.argv):
        _warmup_episode = int(sys.argv[_i + 1])
    elif _a == "--max_steps" and _i + 1 < len(sys.argv):
        _max_steps = int(sys.argv[_i + 1])
    elif _a == "--wrist_roll_test_deg" and _i + 1 < len(sys.argv):
        _wrist_roll_test_deg = sys.argv[_i + 1]
    elif _a == "--max_stages" and _i + 1 < len(sys.argv):
        _max_stages = int(sys.argv[_i + 1])
    elif _a == "--stage_max_substeps" and _i + 1 < len(sys.argv):
        _stage_max_substeps = int(sys.argv[_i + 1])
    elif _a == "--pos_tol_cm" and _i + 1 < len(sys.argv):
        _pos_tol_cm = float(sys.argv[_i + 1])
    elif _a == "--move_clamp_cm" and _i + 1 < len(sys.argv):
        _move_clamp_cm = float(sys.argv[_i + 1])
    elif _a == "--success_xy_tol" and _i + 1 < len(sys.argv):
        _success_xy_tol = float(sys.argv[_i + 1])
    elif _a == "--post_success_steps" and _i + 1 < len(sys.argv):
        _post_success_steps = int(sys.argv[_i + 1])
    elif _a == "--skip_frames" and _i + 1 < len(sys.argv):
        _skip_frames = int(sys.argv[_i + 1])
    elif _a == "--no_debug_images":
        _no_debug_images = True
    elif _a == "--headless":
        _headless = True
    elif _a == "--device" and _i + 1 < len(sys.argv):
        _device = sys.argv[_i + 1]

_kit_args = [
    "--kit_args",
    "--ext-folder /home/ted/isaac-sim/extsDeprecated "
    "--enable isaacsim.core.utils "
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
]
_launch_argv = [
    "--enable_cameras",
    "--model",              _model,
    "--api_key_env",        _api_key_env,
    "--num_episodes",       str(_num_episodes),
    "--episodes",           _episodes_arg,
    "--real_repo_id",       _real_repo_id,
    "--world_coords",       _world_coords_arg,
    "--warmup_episode",     str(_warmup_episode),
    "--max_steps",          str(_max_steps),
    "--wrist_roll_test_deg", _wrist_roll_test_deg,
    "--max_stages",         str(_max_stages),
    "--stage_max_substeps", str(_stage_max_substeps),
    "--pos_tol_cm",         str(_pos_tol_cm),
    "--move_clamp_cm",      str(_move_clamp_cm),
    "--success_xy_tol",     str(_success_xy_tol),
    "--post_success_steps", str(_post_success_steps),
    "--skip_frames",        str(_skip_frames),
    "--device",             _device,
] + _kit_args
if not _headless:
    _launch_argv += ["--livestream", "2"]
if _no_debug_images:
    _launch_argv.append("--no_debug_images")
if _headless:
    _launch_argv.append("--headless")

args_cli = parser.parse_args(_launch_argv)
args_cli.model               = _model
args_cli.api_key_env         = _api_key_env
args_cli.num_episodes        = _num_episodes
args_cli.episodes            = _episodes_arg
args_cli.real_repo_id        = _real_repo_id
args_cli.world_coords        = _world_coords_arg
args_cli.warmup_episode      = _warmup_episode
args_cli.max_steps           = _max_steps
args_cli.wrist_roll_test_deg = _wrist_roll_test_deg
args_cli.max_stages          = _max_stages
args_cli.stage_max_substeps  = _stage_max_substeps
args_cli.pos_tol_cm          = _pos_tol_cm
args_cli.move_clamp_cm       = _move_clamp_cm
args_cli.success_xy_tol      = _success_xy_tol
args_cli.post_success_steps  = _post_success_steps
args_cli.skip_frames         = _skip_frames
args_cli.no_debug_images     = _no_debug_images
args_cli.device              = _device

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
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms, matrix_from_quat, quat_inv, quat_apply  # noqa: E402

try:
    import anthropic
except ImportError:
    raise SystemExit(
        "The 'anthropic' package isn't installed in this Python environment. "
        "Install it with: pip install anthropic --break-system-packages "
        "(run from the same shell ./isaaclab.sh -p uses)."
    )

FPS = 30
JOINT_POS_OBS_KEY = "joint_pos_obs"
ACTION_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
ARM_JOINT_NAMES    = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
GRIPPER_JOINT_NAME = "Jaw"

# 2026-12-17 (Ted): "we want the open grip width to be a little wider than
# it is now (maybe 15% wider)". Applied as a fraction of the recorded
# OPEN-CLOSED swing (see resolve_gripper_setpoints) rather than scaling the
# raw radian value directly — the Jaw joint's zero position isn't physically
# "closed" (CLOSED itself is a negative radian value), so only a swing-based
# scale has a clean physical meaning ("spread 15% further than before").
# CLOSED is left untouched; only how far OPEN opens changes.
_GRIP_OPEN_WIDEN_FACTOR = 1.15
# Jaw joint's own physical upper position limit, from this robot's fixed
# SO101 config — same number the "Simulation Joint Information" table prints
# at sim startup every run ("Jaw ... Position Limits [-0.175, 1.745]").
# Re-check against that table if this project ever switches robot configs.
_JAW_UPPER_LIMIT_RAD = 1.745

OUT_DIR = os.path.expanduser("~/so101-sim-project")
os.makedirs(OUT_DIR, exist_ok=True)

# Every process run gets its own tag so debug images from different runs
# never collide/overwrite each other. Without this, the locate_object and
# calibration-check filenames (ep{N}_stage{N}) repeat across runs whenever
# the agent happens to call locate_object at the same stage index twice in
# a row (which it often does) — so a NEWER run's image silently overwrote
# an OLDER run's, while a cup/cylinder call that landed on a different stage
# number in two different runs left both files sitting side by side with no
# way to tell which run either came from. That's exactly what Ted hit:
# `ls` turned up 4 files instead of the 3 expected from one run, including
# a stage03_cup.png (12:52 local) and a stage04_cup.png (12:49 local) with
# timestamps from two DIFFERENT older runs, neither matching the stage00/02
# cylinder files' timestamps (from yet a THIRD, newer run) that were in fact
# correctly overwriting each other run-to-run.
RUN_ID = time.strftime("%H%M%S")

# Every frame actually sent to Claude gets saved here, unconditionally (not
# gated by --no_debug_images — Ted asked for these specifically, separate
# from the existing debug_agent_ep*_stage*.png dump).
SENT_TO_CLAUDE_DIR = os.path.join(OUT_DIR, "sent_to_claude")
os.makedirs(SENT_TO_CLAUDE_DIR, exist_ok=True)

_api_key = os.environ.get(args_cli.api_key_env)
if not _api_key:
    raise SystemExit(
        f"${args_cli.api_key_env} is not set. Export your Anthropic API key in this shell "
        f"before running (e.g. export {args_cli.api_key_env}=sk-ant-...)."
    )
_claude = anthropic.Anthropic(api_key=_api_key)


# ─────────────────────────────────────────────────────────────────────────────
# Ported near-verbatim from run_policy_in_sim.py — REAL-episode cylinder/cup
# detection+placement, warm-up replay, success check, debug images. See that
# file for the full rationale on each of these; kept here unchanged so both
# scripts place objects identically and the two results are comparable.
# ─────────────────────────────────────────────────────────────────────────────

_H_REAL = np.array([
    [+1.0172143528975417e-03, -1.0438413127852382e-05, +4.9999998882412910e-03],
    [+0.0000000000000000e+00, +1.0074649824954689e-03, +0.0000000000000000e+00],
    [+0.0000000000000000e+00, -3.1631727276393699e-05, +1.0000000000000000e+00],
], dtype=np.float64)

_CYL_HSV_LO = np.array(( 35,  40,  40), dtype=np.uint8)
_CYL_HSV_HI = np.array(( 85, 255, 255), dtype=np.uint8)
_CUP_HSV_LO = np.array(( 15,  50,  50), dtype=np.uint8)
_CUP_HSV_HI = np.array(( 38, 255, 255), dtype=np.uint8)

REAL_TO_ISAAC_X_OFFSET_M = +0.32
REAL_TO_ISAAC_Y_OFFSET_M = +0.11


def pix2world_real(col: float, row: float):
    import cv2 as _cv2_h
    pt  = np.array([[[float(col), float(row)]]], dtype=np.float32)
    out = _cv2_h.perspectiveTransform(pt, _H_REAL.astype(np.float32))
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def real_world_to_isaac(wx, wy):
    return (float(-wx + REAL_TO_ISAAC_X_OFFSET_M), float(wy + REAL_TO_ISAAC_Y_OFFSET_M))


def list_real_episode_indices(real_root: str) -> list[int]:
    meta_pq = os.path.join(real_root, "meta", "episodes", "chunk-000", "file-000.parquet")
    df = pd.read_parquet(meta_pq)
    return sorted(df["episode_index"].unique().tolist())


def load_real_episode_actions(real_root: str, episode_idx: int, n_frames: int):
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
        import glob
        for p in sorted(glob.glob(f"{real_root}/data/**/*.parquet", recursive=True)):
            _df = pd.read_parquet(p)
            if episode_idx in _df["episode_index"].values:
                df = _df
                break
    if df is None:
        raise RuntimeError(f"Episode {episode_idx} not found in any parquet under {real_root}/data/")
    ep_df = df[df["episode_index"] == episode_idx].sort_values("frame_index")
    return [row["action"] for _, row in ep_df.head(n_frames).iterrows()]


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


def detect_cylinder_in_real(real_root, episode_idx):
    import cv2

    video_path = None
    vid_offset = 0.0
    for pat in [
        f"videos/observation.images.overhead/chunk-000/episode_{episode_idx:06d}.mp4",
        f"videos/observation.images.overhead/chunk-{episode_idx // 500:03d}/episode_{episode_idx:06d}.mp4",
    ]:
        p = os.path.join(real_root, pat)
        if os.path.exists(p):
            video_path = p
            break
    if video_path is None:
        _chunk_vid = os.path.join(real_root, "videos/observation.images.overhead/chunk-000/file-000.mp4")
        if os.path.exists(_chunk_vid):
            video_path = _chunk_vid
            try:
                _meta_pq = os.path.join(real_root, "meta/episodes/chunk-000/file-000.parquet")
                _ep_meta = pd.read_parquet(_meta_pq)
                _row = _ep_meta[_ep_meta["episode_index"] == episode_idx]
                if not _row.empty:
                    vid_offset = float(_row["videos/observation.images.overhead/from_timestamp"].iloc[0])
            except Exception as _te:
                print(f"[REAL] Warning: could not read episode timestamps: {_te}")
    if video_path is None:
        raise RuntimeError(f"No video found for episode {episode_idx} under {real_root}")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", video_path],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {probe.stderr[:200]}")
    w, h = map(int, probe.stdout.strip().split(","))

    cmd = ["ffmpeg", "-ss", str(vid_offset), "-i", video_path,
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True)
    expected = w * h * 3
    if r.returncode != 0 or len(r.stdout) != expected:
        raise RuntimeError(f"ffmpeg failed: ret={r.returncode} got={len(r.stdout)} expected={expected}")
    frame = np.frombuffer(r.stdout, dtype=np.uint8).reshape(h, w, 3).copy()
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    if not args_cli.no_debug_images:
        cv2.imwrite(os.path.join(OUT_DIR, f"debug_real_agent_ep{episode_idx:03d}_frame0.png"), frame)

    mask = cv2.inRange(hsv, _CYL_HSV_LO, _CYL_HSV_HI)
    k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,   k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No green contours found in real frame-0")
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        raise RuntimeError(f"Green contour too small: area={cv2.contourArea(c):.0f}")
    M = cv2.moments(c)
    if M["m00"] == 0:
        raise RuntimeError("Zero-area moment on green contour")
    py = int(M["m01"] / M["m00"])
    cyl_bx, cyl_by, cyl_bw, cyl_bh = cv2.boundingRect(c)
    _dil = 4
    cyl_bx += _dil; cyl_by += _dil; cyl_bw -= 2 * _dil; cyl_bh -= 2 * _dil

    _cyl_off_px = round(1.5 * 9.6)
    if py >= 240:
        _cyl_anchor_col, _cyl_anchor_row = cyl_bx + cyl_bw, cyl_by
        _cyl_corr_col = _cyl_anchor_col - _cyl_off_px
        _cyl_corr_row = _cyl_anchor_row + _cyl_off_px
    else:
        _cyl_anchor_col, _cyl_anchor_row = cyl_bx + cyl_bw, cyl_by + cyl_bh
        _cyl_corr_col = _cyl_anchor_col - _cyl_off_px
        _cyl_corr_row = _cyl_anchor_row - _cyl_off_px
    wx, wy = pix2world_real(_cyl_corr_col, _cyl_corr_row)

    cup_wx, cup_wy = None, None
    try:
        right_hsv = hsv.copy()
        right_hsv[:, :w // 2] = 0
        cup_mask  = cv2.inRange(right_hsv, _CUP_HSV_LO, _CUP_HSV_HI)
        cup_mask  = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN,   k)
        cup_mask  = cv2.morphologyEx(cup_mask, cv2.MORPH_DILATE, k)
        cup_contours, _ = cv2.findContours(cup_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cup_contours:
            cc = max(cup_contours, key=cv2.contourArea)
            if cv2.contourArea(cc) >= 50:
                Mc = cv2.moments(cc)
                if Mc["m00"] != 0:
                    cup_py = int(Mc["m01"] / Mc["m00"])
                    cup_bx, cup_by, cup_bw, cup_bh = cv2.boundingRect(cc)
                    cup_bx += _dil; cup_by += _dil; cup_bw -= 2 * _dil; cup_bh -= 2 * _dil
                    _cup_x_off_px = round(3.0 * 9.6)
                    _cup_y_off_px = round(4.0 * 9.6)
                    if cup_py < 240:
                        _cup_anchor_col, _cup_anchor_row = cup_bx, cup_by + cup_bh
                        _cup_corr_col = _cup_anchor_col + _cup_x_off_px
                        _cup_corr_row = _cup_anchor_row - _cup_y_off_px
                    else:
                        _cup_anchor_col, _cup_anchor_row = cup_bx, cup_by
                        _cup_corr_col = _cup_anchor_col + _cup_x_off_px
                        _cup_corr_row = _cup_anchor_row + _cup_y_off_px
                    cup_wx, cup_wy = pix2world_real(_cup_corr_col, _cup_corr_row)
    except Exception as _cup_e:
        print(f"[REAL] Cup detection failed: {_cup_e}")

    return wx, wy, cup_wx, cup_wy


def place_cylinder_at_coords(env, wx, wy):
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.059)
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["cylinder"]

    pose_t = torch.tensor([[_ix, _iy, 0.059, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    vel_t  = torch.zeros(1, 6, dtype=torch.float32, device=device)
    try:
        obj.write_root_link_pose_to_sim(pose_t)
        obj.write_root_com_velocity_to_sim(vel_t)
    except Exception as _e1:
        print(f"[PLACE] write_root_link_pose_to_sim failed ({_e1})")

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


def place_cup_at_coords(env, wx, wy):
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.035)
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["target"]

    pose_t = torch.tensor([[_ix, _iy, 0.035, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    try:
        obj.write_root_link_pose_to_sim(pose_t)
    except Exception as _e1:
        print(f"[CUP] write_root_link_pose_to_sim failed ({_e1})")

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


def check_distance(env) -> float:
    cyl = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
    tgt = env.unwrapped.scene["target"].data.root_pos_w[0]
    return float(torch.norm(cyl[:2] - tgt[:2]))


def get_cyl_and_target_pos(env):
    cyl = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
    tgt = env.unwrapped.scene["target"].data.root_pos_w[0]
    return cyl, tgt


def save_sim_frame(env, path_out: str) -> np.ndarray | None:
    """Save + return the current overhead RGB frame (plain BGR np array,
    same array written to disk) — returning it lets the caller reuse the
    exact same frame for the agent's vision input instead of re-grabbing it."""
    import cv2
    try:
        rgb = env.unwrapped.scene["camera_overhead"].data.output["rgb"]
        frame_np = rgb[0].cpu().numpy().astype(np.uint8)
        if frame_np.shape[-1] == 4:
            frame_np = frame_np[..., :3]
        bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        if path_out is not None:
            cv2.imwrite(path_out, bgr)
        return bgr
    except Exception as e:
        print(f"[DEBUG-IMG] Capture failed ({path_out}): {e}")
        return None


def frame_to_base64_png(frame_bgr: np.ndarray) -> str:
    # Sent at full camera resolution, by design — Ted wants the agent seeing
    # the real overhead frame, not a downscaled one. The per-stage pause is
    # entirely the Anthropic API round-trip (network + model), not local
    # encode/render work, so this isn't on the hot path for that anyway.
    import cv2
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("cv2.imencode failed on overhead frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ─────────────────────────────────────────────────────────────────────────────
# Vision-based object localization — the piece needed to run this on REAL.
# Until now the agent was handed the cylinder's/cup's exact world position as
# oracle ground truth every stage. There's no such ground truth on the real
# robot — the only way to know where they are is from the camera — so this
# converts a PIXEL location the agent identifies in the image it's shown into
# a SIM world-frame (x, y), the same job detect_cylinder_in_real()/
# pix2world_real() do for the REAL camera via a fitted homography. Here we
# have exact camera intrinsics+extrinsics (it's sim), so this does a proper
# pinhole back-projection against a known table-height plane instead of
# fitting a homography — more precise, and conceptually the same operation.
# ─────────────────────────────────────────────────────────────────────────────

def _get_camera_geometry(env):
    """One-time-per-call read of the overhead camera's intrinsics + extrinsics.
    Returns (K, cam_pos_w, cam_quat_w) where K is the (3,3) pinhole intrinsic
    matrix and cam_quat_w is a quaternion such that applying it (via
    quat_apply) to a LOCAL ray/axis in the standard pinhole convention
    (X right, Y down, Z forward-into-scene) gives that direction in SIM
    world frame.

    2026-12-17 REVERTED: tried switching cam_quat_w to cam.data.quat_w_ros
    directly (reasoning: it's IsaacLab's own camera orientation already in
    the X-right/Y-down/Z-forward optical convention this pinhole math wants,
    so no permutation should be needed). That reasoning turned out wrong in
    practice — Ted's next real run broke outright on quat_w_ros: the
    forward-projection self-check failed every single episode ("Point is
    behind the camera"), and locate_object returned meters-scale garbage
    (a cylinder actually at (+0.28,+0.15) reported as (+1.04,+0.99), one at
    (+0.26,+0.30) reported as (+3.14,+2.18)). Meanwhile the ROLLED
    quat_w_world form below is what every run that actually worked — the
    clean 4/4, and a later full 15-episode run with 7/15 success and sane
    locate_object numbers throughout — turns out to have really been
    running the whole time (confirmed by this function's own diagnostic
    print, which showed the rolled value, not quat_w_ros, in both of those
    logs: the quat_w_ros change had never actually been exercised by a real
    run until just now). So: back to the rolled form, which has multiple
    real successful runs behind it and zero behind quat_w_ros. Whatever
    caused Ted's original ep008 calibration-photo mismatch, it wasn't this —
    don't re-attempt the quat_w_ros swap without new evidence pointing at
    it specifically."""
    cam = env.unwrapped.scene["camera_overhead"]
    K = cam.data.intrinsic_matrices[0]
    cam_pos_w = cam.data.pos_w[0:1]
    _raw_quat_w_world = cam.data.quat_w_world[0:1]
    cam_quat_w = _raw_quat_w_world[:, [1, 2, 3, 0]]  # roll left by one — see docstring, 2026-12-17

    if not _get_camera_geometry._printed:
        _get_camera_geometry._printed = True
        _has_ros = hasattr(cam.data, "quat_w_ros")
        print(f"[CAMERA-GEOM] diagnostic dump (printed once): has_quat_w_ros={_has_ros}  "
              f"K={K.tolist()}  cam_pos_w={cam_pos_w.tolist()}  "
              f"quat_w_ros={(cam.data.quat_w_ros[0:1].tolist() if _has_ros else 'N/A')}  "
              f"quat_w_world_raw={_raw_quat_w_world.tolist()}  "
              f"cam_quat_w_used(rolled)={cam_quat_w.tolist()}  "
              f"cfg_offset_pos={list(env.unwrapped.scene.cfg.camera_overhead.offset.pos)}  "
              f"cfg_offset_rot={list(env.unwrapped.scene.cfg.camera_overhead.offset.rot)}  "
              f"cfg_offset_convention={getattr(env.unwrapped.scene.cfg.camera_overhead.offset, 'convention', 'N/A')}")

    return K, cam_pos_w, cam_quat_w


_get_camera_geometry._printed = False


def pixel_to_world_xy(env, pixel_col: float, pixel_row: float, assumed_world_z: float):
    """Back-project a pixel (col, row) from the overhead camera into SIM
    world-frame (x, y), assuming the point lies on the horizontal plane
    Z=assumed_world_z (true for anything resting on the table — see the
    per-object resting heights used in place_cylinder_at_coords/
    place_cup_at_coords, reused here). Standard pinhole back-projection: cast
    a ray from the camera through the pixel, rotate it into world frame,
    intersect with the known-height plane."""
    K, cam_pos_w, cam_quat_w = _get_camera_geometry(env)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    dir_cam = torch.tensor([[(pixel_col - cx) / fx, (pixel_row - cy) / fy, 1.0]],
                            dtype=torch.float32, device=env.unwrapped.device)
    dir_world = quat_apply(cam_quat_w, dir_cam)
    origin = cam_pos_w[0]
    d = dir_world[0]
    if abs(float(d[2])) < 1e-6:
        raise RuntimeError("Camera ray is parallel to the table plane — can't back-project.")
    t = (assumed_world_z - float(origin[2])) / float(d[2])
    world_x = float(origin[0]) + t * float(d[0])
    world_y = float(origin[1]) + t * float(d[1])
    return world_x, world_y


def world_to_pixel(env, world_xyz, verbose: bool = True) -> tuple[float, float]:
    """Forward projection, the inverse of pixel_to_world_xy. Originally used
    only for the one-time-per-episode calibration self-check against the
    oracle cylinder position (never shown to the agent); now also called
    once per STAGE (2026-12-16, Ted's EE-position-marker diagnostic) to plot
    where the agent's reported gripper position actually lands on the image —
    still never shown to the agent, only saved for us to look at. verbose
    defaults True to keep the original calibration-check call site's
    behavior unchanged; the per-stage caller passes False so it doesn't spam
    a [CAMERA-GEOM] line into every single stage's log output."""
    K, cam_pos_w, cam_quat_w = _get_camera_geometry(env)
    world_pt = torch.tensor([list(world_xyz)], dtype=torch.float32, device=env.unwrapped.device)
    rel = world_pt - cam_pos_w
    dir_cam = quat_apply(quat_inv(cam_quat_w), rel)[0]
    # This was originally only ever called once per episode (the calibration
    # self-check), so always printing its internals was cheap and — since
    # this exact call kept failing even after the quat_w_world fix (which
    # fixed locate_object, confirmed visually) — necessary to see WHY rather
    # than guess a third time: is dir_cam actually negative/near-zero, or is
    # something upstream (rel, cam_pos_w) not what's expected for this
    # episode's actual cylinder placement? Now that it's also called every
    # stage, gate it behind verbose so that diagnosis is still available
    # (pass verbose=True) without spamming by default.
    if verbose:
        print(f"[CAMERA-GEOM] world_to_pixel internals: world_xyz={list(world_xyz)}  "
              f"cam_pos_w={cam_pos_w.tolist()}  rel={rel.tolist()}  dir_cam={dir_cam.tolist()}")
    if float(dir_cam[2]) <= 0:
        raise RuntimeError("Point is behind the camera — can't forward-project.")
    u = float(K[0, 0]) * float(dir_cam[0]) / float(dir_cam[2]) + float(K[0, 2])
    v = float(K[1, 1]) * float(dir_cam[1]) / float(dir_cam[2]) + float(K[1, 2])
    return u, v


def save_marked_frame(frame_bgr, pixel_col: float, pixel_row: float, path_out: str,
                       label: str = "", color=(0, 0, 255)) -> None:
    """Draw a crosshair + label at (pixel_col, pixel_row) on a COPY of
    frame_bgr and save it — the visual ground-truth check for the camera
    geometry math: does the marker actually land on the object in the image?
    Numbers alone (the self-check's round-trip error) can't catch a
    left/right or up/down mixup, since forward+back projection through the
    SAME (possibly wrong) quaternion are mathematically inverses of each
    other regardless — only looking at the picture can."""
    import cv2
    img = frame_bgr.copy()
    u, v = int(round(pixel_col)), int(round(pixel_row))
    cv2.drawMarker(img, (u, v), color, markerType=cv2.MARKER_CROSS,
                    markerSize=24, thickness=2)
    cv2.circle(img, (u, v), 14, color, 2)
    if label:
        cv2.putText(img, label, (max(0, u + 16), max(12, v - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    ok = cv2.imwrite(path_out, img)
    if not ok:
        # cv2.imwrite fails silently (returns False, never raises) on a bad
        # path — e.g. the directory not existing — so without this check the
        # caller's "saved to ..." print would lie.
        raise RuntimeError(f"cv2.imwrite returned False for {path_out} — file was NOT written "
                            f"(bad directory? disk full? check it exists: "
                            f"{os.path.dirname(os.path.abspath(path_out))})")


def resolve_gripper_setpoints(real_root: str, episode_idx: int, robot_iface, device):
    """Derive OPEN/CLOSED Jaw-joint setpoints (SIM radians) from THIS
    episode's own recorded gripper actions, run through the same real-units
    -> sim-radians conversion every other script in this project uses
    (robot_iface.get_mapped_actions_vectorized()) — rather than guessing a
    radian range for 'open'/'closed' from scratch. See the module docstring."""
    acts = load_real_episode_actions(real_root, episode_idx, n_frames=1_000_000)
    arr  = np.array(acts, dtype=np.float32)   # (N, 6) real-units actions
    gripper_real = arr[:, 5]
    open_row   = arr[int(np.argmax(gripper_real))]
    closed_row = arr[int(np.argmin(gripper_real))]
    open_t   = torch.tensor(open_row,   dtype=torch.float32, device=device)
    closed_t = torch.tensor(closed_row, dtype=torch.float32, device=device)
    sim_open   = float(robot_iface.get_mapped_actions_vectorized(open_t)[5].item())
    sim_closed = float(robot_iface.get_mapped_actions_vectorized(closed_t)[5].item())

    # Widen OPEN by _GRIP_OPEN_WIDEN_FACTOR, measured against the recorded
    # open-closed swing (not the raw radian value — see the constant's
    # comment above for why), then clamp to the Jaw joint's own physical
    # upper limit so a source episode whose recorded open value is already
    # close to the hardware's max can't get pushed past what it can do.
    _sim_open_recorded = sim_open
    sim_open = sim_closed + _GRIP_OPEN_WIDEN_FACTOR * (sim_open - sim_closed)
    if sim_open > _JAW_UPPER_LIMIT_RAD:
        print(f"[GRIPPER] Episode {episode_idx}: widened OPEN ({sim_open:+.4f} rad) exceeds the "
              f"Jaw joint's physical upper limit ({_JAW_UPPER_LIMIT_RAD:+.4f} rad) — clamping to it.")
        sim_open = _JAW_UPPER_LIMIT_RAD

    print(f"[GRIPPER] Episode {episode_idx}: OPEN={sim_open:+.4f} rad  CLOSED={sim_closed:+.4f} rad "
          f"(derived from this episode's own recorded min/max gripper action; OPEN widened "
          f"{(_GRIP_OPEN_WIDEN_FACTOR - 1) * 100:.0f}% from the recorded {_sim_open_recorded:+.4f} rad)")
    return sim_open, sim_closed


# ─────────────────────────────────────────────────────────────────────────────
# Inverse kinematics — the new, unverified-against-your-install piece. See
# the module docstring's "INVERSE KINEMATICS" section before debugging this.
# ─────────────────────────────────────────────────────────────────────────────

def setup_ik(env):
    robot = env.unwrapped.scene["robot"]
    ee_body_ids, ee_body_names   = robot.find_bodies("gripper")
    arm_joint_ids, arm_names     = robot.find_joints(ARM_JOINT_NAMES)
    gripper_joint_ids, _         = robot.find_joints([GRIPPER_JOINT_NAME])
    print(f"[IK] end-effector body: {ee_body_names} (idx {ee_body_ids})  "
          f"arm joints: {arm_names} (idx {arm_joint_ids})  "
          f"num_bodies={robot.num_bodies}")
    # Ted reported the gripper "reaching too far" at grasp time, by amounts as
    # small as a couple cm — nothing in this script hardcodes an approach/grasp
    # distance (move_relative's dx/dy/dz are entirely the agent's own choice,
    # computed from the exact world-frame coordinates it's handed every stage —
    # see build_stage_user_content), so a small, roughly fixed-size overshoot
    # like that is much more consistent with a geometric offset between the
    # TRACKED "gripper" body frame (whatever find_bodies("gripper") matched —
    # possibly the wrist/palm mount rather than the fingertip contact point)
    # and where the jaws actually close: driving that tracked frame onto the
    # cylinder's reported center would then always leave the real fingertip
    # overshooting by that same fixed physical offset, regardless of how
    # precisely the agent (or the IK) converges. Print every body name so we
    # can check whether a more precise fingertip/TCP frame exists that we
    # should be tracking instead.
    print(f"[IK] all robot body names (looking for a more precise fingertip/TCP frame "
          f"than whatever 'gripper' matched): {robot.body_names}")
    # Ted's hypothesis (2026-12-15): the TRACKED "gripper" body might be the
    # gripper's mounting/palm frame, not the pincer midpoint — meaning IK is
    # driving the wrong point onto the cylinder's reported position, and the
    # actual fingertips land short/long by however far "gripper" sits from
    # where the jaws actually meet. Print the real numbers instead of
    # guessing: every body's current world position, plus the gripper->jaw
    # offset both in world frame and in the gripper's OWN local frame (the
    # local-frame number is the one that matters — it's what a fixed
    # correction offset, applied every stage regardless of current
    # orientation, would need to be).
    _all_pos_w = robot.data.body_pos_w[0]
    _all_quat_w = robot.data.body_quat_w[0]
    for _i, _n in enumerate(robot.body_names):
        print(f"[IK]   body '{_n}' (idx {_i}): pos_w={_all_pos_w[_i].tolist()}")
    _jaw_ids, _jaw_names = robot.find_bodies("jaw")
    if _jaw_ids:
        _jaw_pos_w = _all_pos_w[_jaw_ids[0]]
        _grip_pos_w = _all_pos_w[ee_body_ids[0]]
        _grip_quat_w = _all_quat_w[ee_body_ids[0]:ee_body_ids[0] + 1]
        _offset_world = (_jaw_pos_w - _grip_pos_w).unsqueeze(0)
        _offset_local = quat_apply(quat_inv(_grip_quat_w), _offset_world)[0]
        print(f"[IK] gripper->jaw ('{_jaw_names[0]}') offset: "
              f"world={_offset_world[0].tolist()} (|.|={float(torch.norm(_offset_world))*100:.2f}cm)  "
              f"in gripper's own local frame={_offset_local.tolist()} — if this magnitude is close "
              f"to the couple-cm overshoot Ted originally reported, that's this bug, not (just) "
              f"orientation drift.")
    # command_type="position" (not "pose"): with only 5 arm joints, asking the
    # solver to also hold a fixed gripper orientation turns this into a 6-goal
    # problem with 5 (or fewer, once a joint saturates) DOF to solve it — the
    # DLS solver then settles on a joint-space compromise that satisfies
    # orientation at the expense of ever closing the position error, which is
    # exactly the "commanded deltas stay nonzero but joints never move" stall
    # observed in the agent-driven run. Position-only mode truncates the task
    # Jacobian to its 3 position rows (confirmed via isaaclab's own
    # DifferentialIKController source), so every free joint goes toward
    # closing the position gap and none of it is spent protecting orientation.
    # ik_params={"lambda_val": 0.05} (library default is 0.01): extra DLS damping.
    # Right at full arm extension the position Jacobian becomes near-singular — picture
    # the arm straight out, where moving the gripper a hair further "out" would need a
    # joint rotation approaching infinity. DLS's whole purpose is damping that blow-up,
    # but the default damping is tuned for the well-conditioned middle of the workspace;
    # right at the edge it isn't enough, so sub-millimeter position noise between
    # substeps turns into a commanded joint delta that flips direction substep-to-
    # substep — this is almost certainly "shaking exactly when fully extended," as a
    # different mechanism than the "DLS recomputes from scratch" delta-SIZE problem the
    # rate limiter below already handles (this one is about delta DIRECTION noise).
    ik_cfg = DifferentialIKControllerCfg(command_type="position", use_relative_mode=False, ik_method="dls",
                                          ik_params={"lambda_val": 0.05})
    ik = DifferentialIKController(ik_cfg, num_envs=1, device=env.unwrapped.device)
    return robot, ik, ee_body_ids[0], arm_joint_ids, gripper_joint_ids[0]


def get_jacobian(robot, ee_body_idx, arm_joint_ids):
    # ASSUMPTION 1 (see module docstring): fixed-base articulation → PhysX's
    # Jacobian tensor omits the root body, so body index N corresponds to
    # Jacobian row N-1. Confirmed correct for this build via one-time debug
    # print: jacobian_all.shape == (num_envs, num_bodies-1, 6, num_joints).
    # Suppressed: this is called once per IK substep (up to --stage_max_substeps
    # times per move), so the DeprecationWarning for root_physx_view floods the
    # log with hundreds of identical lines. root_view is Isaac Lab's suggested
    # replacement, but switching now would be an unverified API change on top
    # of everything else being debugged — suppress the noise instead and leave
    # a real migration to root_view for later, once the control loop itself
    # is confirmed working end-to-end.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        jacobian_all = robot.root_physx_view.get_jacobians()
    if not isinstance(jacobian_all, torch.Tensor):
        # On this Isaac Sim/PhysX build, get_jacobians() returns a native
        # warp.array rather than a torch.Tensor. warp.array doesn't support
        # the mixed int/list/slice fancy-indexing below, so convert first
        # (zero-copy where possible) via Warp's own torch interop helper.
        import warp as wp
        jacobian_all = wp.to_torch(jacobian_all)
    jac_body_idx = ee_body_idx - 1
    jacobian = jacobian_all[:, jac_body_idx, :, arm_joint_ids]  # (1, 6, num_arm_joints), WORLD frame

    # CRITICAL: PhysX's get_jacobians() returns the Jacobian in the WORLD
    # frame, but move_ee_by_delta() feeds ik.compute() poses/targets that
    # were rotated into the robot's BASE frame (via subtract_frame_transforms,
    # matching this robot's base, which is NOT world-aligned — so101.py's
    # init_state has rot=(0,0,0.999946,0.010415), a ~180 deg yaw). Feeding a
    # world-frame Jacobian alongside base-frame poses is a frame mismatch that
    # silently produces a sign-flipped/garbage control law (this is exactly
    # what caused the observed divergence: error growing every substep,
    # joint_delta blowing up — see the [IK-DEBUG] trace that diagnosed this).
    # Isaac Lab's own DifferentialInverseKinematicsAction rotates the
    # Jacobian's linear/angular blocks into the base frame the same way
    # before using it; do that here too.
    base_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w[0:1]))  # (1,3,3)
    jacobian = jacobian.clone()
    jacobian[:, 0:3, :] = torch.bmm(base_rot_matrix, jacobian[:, 0:3, :])
    jacobian[:, 3:6, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:6, :])

    if not get_jacobian._printed:
        get_jacobian._printed = True
        print(f"[IK-DEBUG] jacobian_all.shape (pre-index) = {tuple(jacobian_all.shape)}  "
              f"robot.num_bodies={robot.num_bodies}  robot.num_joints={robot.num_joints}  "
              f"is_fixed_base={getattr(robot, 'is_fixed_base', 'N/A')}  "
              f"ee_body_idx={ee_body_idx}  jac_body_idx={jac_body_idx}  "
              f"arm_joint_ids={arm_joint_ids}  jacobian.shape (post-rotate)="
              f"{tuple(jacobian.shape)}")

    return jacobian


get_jacobian._printed = False


def move_ee_by_delta(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                      delta_xyz_m: torch.Tensor, hold_quat_w: torch.Tensor,
                      gripper_hold_value: float, max_substeps: int, pos_tol_m: float,
                      orientation_mode: bool = False):
    """Drive the gripper by delta_xyz_m (WORLD frame, meters) via IK, holding
    orientation at hold_quat_w and the gripper joint at gripper_hold_value,
    stepping physics until converged or max_substeps is hit. Returns
    (final_pos_err_m, substeps_used).

    2026-12-16 (straighten_gripper tool): orientation_mode=True is for a
    dedicated orientation-recovery call (delta_xyz_m=[0,0,0], i.e. "hold
    still and just fix tilt"). Normally this loop exits the instant POSITION
    error is small (see `if final_err <= pos_tol_m: break` below) — with a
    zero commanded delta that happens on substep 0, before the null-space
    orientation correction (which gets only its own small per-substep budget,
    same as during a real move) has had more than one substep to work. That's
    the whole reason a straighten call needs to behave differently: it should
    keep running — same per-substep orientation budget as always, just MANY
    more substeps of it, completely uncontested by a competing position
    target — until ORIENTATION itself converges or plateaus, not bail out
    after one substep just because position was already fine."""
    ik.reset()
    root_pos_w  = robot.data.root_pos_w[0:1]     # ASSUMPTION 2, see docstring
    root_quat_w = robot.data.root_quat_w[0:1]
    ee_pos_w0   = robot.data.body_pos_w[0:1, ee_body_idx]
    target_pos_w = ee_pos_w0 + delta_xyz_m.unsqueeze(0)

    # hold_quat_w is captured as robot.data.body_quat_w[0:1, ee_body_idx] at episode
    # start, which is already shape [1,4] (batch=1) — no extra unsqueeze needed.
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pos_w, root_quat_w, target_pos_w, hold_quat_w
    )
    # Position-only command: in command_type="position" mode, set_command()
    # still requires an ee_quat argument (it raises ValueError without one),
    # but — per isaaclab's own DifferentialIKController source — this branch
    # never uses it for the control law, only stores it for display. So we
    # still pass target_quat_b to satisfy the API, but (per the
    # command_type="position" comment in setup_ik()) it no longer influences
    # which joint targets get computed, which is the whole point of the fix.
    ik.set_command(target_pos_b, ee_quat=target_quat_b)

    trace = move_ee_by_delta._trace_calls_left > 0
    if trace:
        move_ee_by_delta._trace_calls_left -= 1
        _ee_pos_b_start, _ = subtract_frame_transforms(
            root_pos_w, root_quat_w, ee_pos_w0.unsqueeze(0) if ee_pos_w0.dim() == 1 else ee_pos_w0,
            robot.data.body_quat_w[0:1, ee_body_idx],
        )
        print(f"[IK-DEBUG] move_ee_by_delta: delta_xyz_m={delta_xyz_m.tolist()}  "
              f"ee_pos_w0={ee_pos_w0.tolist()}  target_pos_w={target_pos_w.tolist()}  "
              f"target_pos_b={target_pos_b.tolist()}  ee_pos_b_start={_ee_pos_b_start.tolist()}  "
              f"joint_pos_curr0={robot.data.joint_pos[0:1][:, arm_joint_ids].tolist()}")

    # Hard position limits for just the 5 arm joints (same indexing/order as
    # joint_pos, confirmed via isaaclab's Articulation data: joint_pos_limits
    # shape is (num_instances, num_joints, 2) = [..., lower, upper]). The DLS
    # IK solver has no notion of joint limits — it will happily keep asking a
    # joint already pinned against its mechanical stop to go further. Clamping
    # the commanded target here stops that joint's actuator setpoint from
    # endlessly chasing an unreachable value (which otherwise keeps shifting
    # substep to substep even though the joint physically can't move), while
    # leaving the other joints' computed corrections untouched so they can
    # still make progress.
    joint_limits = robot.data.joint_pos_limits[0:1][:, arm_joint_ids, :]  # (1, 5, 2) = [lower, upper]
    joint_lower = joint_limits[..., 0]
    joint_upper = joint_limits[..., 1]

    # Per-substep RATE limit, on top of the absolute position-limit clamp
    # above. Switching the IK to command_type="position" (see setup_ik())
    # fixed the dead-stall bug, but exposed a different problem: DLS
    # recomputes a brand-new full joint-space solution from scratch every
    # substep, sized to whatever the CURRENT pose error is — for the 8-11cm
    # errors typical at the start of a move, that's commanded deltas of
    # 1-2+ rad in a single substep (observed directly: Elbow jumped 2.39rad
    # in one substep in Ted's trace). These joints' own velocity limits
    # (robot.data.joint_vel_limits, printed as 10 rad/s in the sim's own
    # joint table) cap how far they can physically travel in one env step
    # (~0.0167s per the env's own "Environment step-size" printout) to
    # about 0.17rad. Commanding far beyond that doesn't move the joint any
    # faster — it just makes the PD actuator chase an unreachable, rapidly
    #-stale target, which is exactly the "violent, spastic shake" Ted
    # reported after the position-only-mode fix. Clamping the commanded
    # DELTA (not just the absolute target) to a safety-margined fraction of
    # the physical per-step limit keeps the commanded trajectory smooth
    # without slowing down genuine convergence once the solver is within
    # range of actually reaching the target each step.
    _env_step_dt = float(getattr(env.unwrapped, "step_dt", 0.016666666666666666))
    _vel_limits = robot.data.joint_vel_limits[0:1][:, arm_joint_ids]  # (1, 5), rad/s, symmetric
    _max_step_rad = 0.5 * _vel_limits * _env_step_dt  # 50% margin below the physical per-step cap

    final_err = float("inf")
    substeps_used = 0
    _err_window = []            # rolling window for plateau detection, see below
    _orient_err_window = []     # same idea, but for orientation_mode's own convergence check
    _ORIENT_CONVERGE_DEG = 5.0  # orientation_mode: "good enough, stop" — matched to the
                                # close_gripper lift-test tolerance, not a hard physical limit
    _ORIENT_PLATEAU_EPS_DEG = 0.3  # orientation_mode: less than this improvement over the
                                   # window = plateaued (stuck at whatever the kinematics allow)
    _PLATEAU_WINDOW = 20
    _PLATEAU_EPS_M = 0.001      # 0.1cm of improvement or less over the window = plateaued.
                                # Loosened from 0.03cm — Ted reported the "3-second freeze"
                                # persisting after the first version of this fix. 0.03cm per
                                # 20-substep (~0.33s) window required near-ZERO progress to
                                # trigger; a move that was still inching forward at, say,
                                # 0.05-0.08cm per window — imperceptible to the eye, but not
                                # "zero" by that strict bar — would still run out the entire
                                # substep budget. 0.1cm per 0.33s (≈0.3cm/s) is already far
                                # slower than any progress worth waiting on.
    _delta_ema = None           # exponential smoothing of the raw IK solution, see below
    _EMA_ALPHA = 0.4
    for sub in range(max_substeps):
        ee_pos_w  = robot.data.body_pos_w[0:1, ee_body_idx]
        ee_quat_w = robot.data.body_quat_w[0:1, ee_body_idx]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)

        jacobian = get_jacobian(robot, ee_body_idx, arm_joint_ids)
        joint_pos_curr = robot.data.joint_pos[0:1][:, arm_joint_ids]
        arm_targets_raw = ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos_curr)
        raw_delta = arm_targets_raw - joint_pos_curr

        # Null-space secondary task: pull orientation back toward hold_quat_w
        # using whatever joint freedom is LEFT OVER from the primary 3-DOF
        # position task (5 joints solving 3 constraints leaves 2 spare DOF).
        # command_type="position" (see setup_ik()) fixed the original 6-DOF
        # dead-stall, but it also means nothing holds orientation anymore — and
        # Ted's latest run confirmed this directly: the [IK-ORIENTATION] drift
        # print climbed past 100 degrees over one episode, almost certainly why
        # the tracked gripper frame ends up several cm from the real grasp
        # point. This restores SOFT orientation control (a secondary objective
        # that can never override position, via null-space projection) instead
        # of the original hard 6-DOF equality constraint that caused the freeze.
        _J_pos = jacobian[0, 0:3, :]   # (3, 5), base frame
        _J_ang = jacobian[0, 3:6, :]   # (3, 5), base frame — same rotation-into-base-frame fix as _J_pos
        _eye3 = torch.eye(3, device=_J_pos.device)
        _eye5 = torch.eye(5, device=_J_pos.device)

        # 2026-12-16 (verifying the assumption behind the Wrist_Roll lock
        # above, rather than just trusting it): print each joint's column
        # norm in the POSITION Jacobian, once, the very first substep of the
        # whole run. A column norm is "meters of end-effector position
        # change per rad/s of that joint moving alone" — if Wrist_Roll's
        # number here is much smaller than Rotation/Pitch/Elbow/Wrist_Pitch's,
        # that confirms locking it costs little reaching ability (it wasn't
        # doing much useful position work anyway). If it's comparable to the
        # others, locking it may make some reaches noticeably harder, and
        # that would show up here immediately rather than as a new mystery
        # several fixes from now.
        if not hasattr(move_ee_by_delta, '_wrist_roll_col_printed'):
            move_ee_by_delta._wrist_roll_col_printed = True
            _pos_col_norms = torch.linalg.norm(_J_pos, dim=0)  # (5,), one per arm joint
            print(f"  [WRIST-ROLL-CHECK] position-Jacobian column norms "
                  f"(R,P,E,WP,WR) = {_pos_col_norms.tolist()}  (m of ee position change "
                  f"per rad/s of that joint alone, at this configuration — Wrist_Roll is "
                  f"the last value; much smaller than the rest = cheap to lock, "
                  f"comparable = locking it may cost some reach)")

        # 2026-12-16 (Ted's "gripper is vertical by the time it reaches the
        # cylinder" report): manipulability computed HERE (moved up from the
        # [IK-SINGULARITY] print below, which now reuses this same value) so
        # it can drive an ADAPTIVE damping term instead of the fixed one this
        # block used to have. Evidence this is the real mechanism: Ted's own
        # new log shows manipulability ~0.0010-0.0013 ("near-singular" by
        # this file's own 4e-3 print threshold) at EVERY substep of EVERY
        # stage, starting from substep 0 of stage 1 — before the orientation
        # correction (or the agent) has done anything — and the post-warmup
        # joint dump shows Elbow at 1.599rad against its 1.745rad limit, i.e.
        # the arm parks itself close to full extension every single episode.
        # That's exactly the classic position-Jacobian singularity the
        # ik_params comment in setup_ik() already names ("right at full arm
        # extension... the default damping is tuned for the well-conditioned
        # middle of the workspace; right at the edge it isn't enough") — and
        # it was previously misattributed (see the REVERTED/OVERTURNED
        # comments above) to a bad hold_quat_w target. It isn't: manipulability
        # is a property of the POSITION Jacobian alone, independent of
        # hold_quat_w's own tilt (which the axis-sign fix above confirmed was
        # fine). The fixed lambda2=0.05**2 used below for _J_pos_pinv AND for
        # _J_ang_pinv/_null_proj (the orientation secondary task) is the same
        # "tuned for mid-workspace" damping the setup_ik() comment already
        # flags as inadequate at the edge — so right where the gripper most
        # needs its orientation held (fully extended, reaching for a cylinder
        # at the edge of the workspace), the null-space PROJECTION used to
        # hold it is itself built from the least trustworthy pseudo-inverse,
        # since (I - J_pinv@J) is only an exact projector onto null(J) for the
        # TRUE Moore-Penrose pinv — a damped approximation degrades exactly as
        # the configuration gets more singular. That's why raising
        # _ORIENT_GAIN/_ORIENT_MAX_STEP_RAD alone (the 2026-12-16 fix above)
        # didn't fix this: it pushed harder on a correction whose DIRECTION,
        # not just magnitude, is unreliable in this regime. Fix: ramp the
        # damping UP as manipulability drops below the near-singular
        # threshold (quadratically, capped), instead of using one fixed value
        # everywhere — this trades a bit of correction aggressiveness near
        # singularities for a projection/solve that stays numerically sane
        # there, rather than chasing a direction that's actually noise.
        _jac_pos = jacobian[:, 0:3, :]
        _manip = float(torch.sqrt(torch.clamp(
            torch.det(torch.bmm(_jac_pos, _jac_pos.transpose(1, 2))), min=0.0)))
        _MANIP_NEAR_SINGULAR = 4e-3   # matches the existing [IK-SINGULARITY] print threshold
        _MANIP_FLOOR = 2e-4           # never divide by less than this
        _damp_scale = 1.0
        if _manip < _MANIP_NEAR_SINGULAR:
            _ratio = _MANIP_NEAR_SINGULAR / max(_manip, _MANIP_FLOOR)
            _damp_scale = min(_ratio * _ratio, 25.0)   # quadratic ramp, capped at 25x base damping
        _lam2 = (0.05 ** 2) * _damp_scale
        _J_pos_pinv = _J_pos.T @ torch.linalg.inv(_J_pos @ _J_pos.T + _lam2 * _eye3)
        _null_proj = _eye5 - _J_pos_pinv @ _J_pos  # (5,5): projects onto directions that don't move the gripper

        # 2026-12-16 (Ted confirmed run_policy_in_sim.py uses the IDENTICAL
        # skip_frames=30 dataset-replay warm-up as this script — same
        # load_real_episode_actions() call, same default, same env.step()
        # replay mechanism — so both scripts converge on the SAME cramped
        # starting pose from the SAME real episode. That rules out "change
        # the warm-up pose" as a fix: it would break the apples-to-apples
        # comparison this whole project is for, since the policy was
        # trained on demonstrations that themselves started from exactly
        # this pose). The original hypothesis here — "the null space has NO
        # usable rotational authority at this configuration" — was REFUTED
        # by Ted's next run: singular values of (J_ang @ null_proj) came
        # back [0.9998, 0.5525, 0.0527] and [1.0001, 0.5749, 0.0264], i.e.
        # substantial authority in at least 2 of 3 directions, not
        # near-zero everywhere. Yet the practical outcome was still mixed
        # that same run: one straighten_gripper call improved tilt by ~6deg
        # over 120 substeps, the other plateaued after only 22 substeps
        # with tilt flat-to-worse (50.5->51.4deg) despite that authority
        # existing. So "no room at all" is ruled out, but "plenty of room,
        # used well" isn't what's happening either. Remaining candidate:
        # the correction below targets the FULL orientation error (tilt +
        # harmless spin, combined into one 3-vector, no priority between
        # them) — and the 3 authority directions are NOT equally cheap
        # (sigma ~1.0 and ~0.55 vs. ~0.03-0.05). If the specific rotation
        # needed to fix TILT happens to lie mostly along the expensive
        # (small-sigma) direction while spin happens to be cheap, the
        # rate-limited, substep-budgeted correction could spend most of
        # its practical motion on spin while tilt barely moves — even
        # though tilt is technically reachable given unlimited joint
        # velocity. Test this directly below: build a TILT-ONLY axis-angle
        # error (ignoring spin entirely) and report how many rad/s of
        # null-space joint velocity it costs to produce 1 rad/s of actual
        # tilt-correcting angular velocity specifically, vs. the cheapest/
        # most-expensive directions this configuration's authority matrix
        # offers overall.
        if orientation_mode and sub == 0:
            _null_orient_authority = _J_ang @ _null_proj  # (3,5)
            _authority_svals = torch.linalg.svdvals(_null_orient_authority)
            print(f"  [NULL-SPACE-AUTHORITY] straighten_gripper substep 0: singular values of "
                  f"(J_ang @ null_proj) = {_authority_svals.tolist()}  (rad/s per unit-norm "
                  f"null-space joint velocity; near-zero across all of these means this "
                  f"configuration's null space cannot rotate the gripper AT ALL, regardless of "
                  f"gain or substep budget — a structural kinematic limit, not a tuning one)")

            # Tilt-only axis-angle error: rotate the gripper's local -Z
            # (its pointing/grasp axis — see the local +Z/-Z sign writeup
            # elsewhere in this file for why -Z) by the current vs. target
            # quaternion, and take the shortest rotation between the two
            # resulting directions. This is exactly the "tilt away from
            # pointing straight down" quantity [IK-ORIENTATION] already
            # reports elsewhere, isolated as its own 3-vector — unlike
            # _orient_err_vec below (built from the FULL quaternion error,
            # tilt and spin both, which is what's ACTUALLY being chased).
            _local_negz = torch.tensor([0.0, 0.0, -1.0], device=_J_pos.device, dtype=_J_pos.dtype)

            def _rotate_by_quat(q, v):
                w, x, y, z = q[0], q[1], q[2], q[3]
                qv = torch.stack([x, y, z])
                t = 2.0 * torch.cross(qv, v)
                return v + w * t + torch.cross(qv, t)

            _cur_negz_b = _rotate_by_quat(ee_quat_b[0], _local_negz)
            _tgt_negz_b = _rotate_by_quat(target_quat_b[0], _local_negz)
            _tilt_cross = torch.cross(_cur_negz_b, _tgt_negz_b)
            _tilt_cross_norm = torch.linalg.norm(_tilt_cross)
            _tilt_angle_deg = float(torch.rad2deg(torch.atan2(
                _tilt_cross_norm, torch.clamp(torch.dot(_cur_negz_b, _tgt_negz_b), -1.0, 1.0))))
            _tilt_dir_unit = (_tilt_cross / _tilt_cross_norm if _tilt_cross_norm > 1e-8
                              else torch.zeros(3, device=_J_pos.device, dtype=_J_pos.dtype))

            # Cost of a direction = null-space joint velocity (rad/s)
            # needed to produce a UNIT angular velocity there (min-norm
            # solve via pinv of the authority matrix). Bounded between
            # 1/sigma_max (cheapest possible direction) and 1/sigma_min
            # (most expensive this configuration offers) — a tilt-only
            # cost near the expensive end, while the full combined error
            # converges fine, would confirm tilt specifically is what's
            # starved.
            _authority_pinv = torch.linalg.pinv(_null_orient_authority)  # (5,3)
            _tilt_cost = float(torch.linalg.norm(_authority_pinv @ _tilt_dir_unit))
            _cheapest = float(1.0 / _authority_svals.max())
            _priciest = float(1.0 / _authority_svals.min())
            print(f"  [NULL-SPACE-AUTHORITY] tilt-only error={_tilt_angle_deg:.1f}deg; costs "
                  f"{_tilt_cost:.2f} rad/s of null-space joint velocity per 1 rad/s of actual "
                  f"tilt-correcting angular velocity (this configuration's cheapest direction "
                  f"costs {_cheapest:.2f}, most expensive costs {_priciest:.2f} — tilt near the "
                  f"expensive end while straighten_gripper still converges on TOTAL error would "
                  f"mean the correction is spending its budget on harmless spin instead of tilt)")

        # Orientation error as a full (not small-angle) axis-angle vector, so
        # this stays correct even at the large errors actually observed.
        # q_err = q_target * q_current^-1 (Hamilton product); its angle/axis
        # give the rotation that takes current -> target.
        _q_cur = ee_quat_b[0]
        _q_tgt = target_quat_b[0]
        _q_cur_inv = torch.stack([_q_cur[0], -_q_cur[1], -_q_cur[2], -_q_cur[3]])
        w1, x1, y1, z1 = _q_tgt[0], _q_tgt[1], _q_tgt[2], _q_tgt[3]
        w2, x2, y2, z2 = _q_cur_inv[0], _q_cur_inv[1], _q_cur_inv[2], _q_cur_inv[3]
        _q_err = torch.stack([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])
        if _q_err[0] < 0:
            _q_err = -_q_err  # shortest-path rotation
        _w_clamped = torch.clamp(_q_err[0], -1.0, 1.0)
        _half_angle = torch.acos(_w_clamped)
        _sin_half = torch.sqrt(torch.clamp(1.0 - _w_clamped * _w_clamped, min=1e-12))
        _orient_err_vec = (2.0 * _half_angle) * (_q_err[1:4] / _sin_half)  # axis * angle, base frame
        # Live total orientation error (deg) remaining vs. hold_quat_w — same
        # quantity _orient_drift_deg computes once at the END of the loop below,
        # just available every substep here too, for orientation_mode's own
        # convergence/plateau check (see that branch further down).
        _live_orient_err_deg = float(torch.rad2deg(2.0 * _half_angle))

        # RESOLVED (2026-12-15 20:49 run): a quat_mul/quat_inv cross-check was
        # added here to test whether this hand-rolled Hamilton-product error
        # has the same component-order bug the camera's quat_w_world turned
        # out to have. It does NOT: at substep 0 (current==target, physically
        # must be a zero-rotation error) this hand-rolled formula correctly
        # gave ~0deg, and gave a smooth, monotonically-increasing angle every
        # substep after — both exactly what correct quaternion-error math
        # should produce. The cross-check itself reported ~180deg at that
        # same identity case, which is mathematically impossible for a
        # correctly-matched quat_mul(q, quat_inv(q)) call — so the bug was in
        # that diagnostic's own use of quat_mul (argument order/convention),
        # not in this code. Removed rather than left in, since it was
        # reporting a false "convention mismatch" every substep.
        #
        # The REAL, data-backed finding from that run: tilt-from-vertical is
        # already ~155deg at the very FIRST substep of the very FIRST move —
        # i.e. the gripper's reset/home orientation (hold_quat_w, captured
        # once at episode start — see WRIST ORIENTATION above) is nowhere
        # near pointing straight down to begin with, contrary to this
        # script's documented assumption that it would be. The null-space
        # correction below IS working — tilt trended steadily down all
        # episode (155.6 -> 131.3 -> 127.8 -> 110.5 -> 98.5 -> 92.2 -> 91.4
        # -> ... -> 65.2) — it's just far too slow relative to the stage
        # budget: the agent called close_gripper() at stage 8 while still
        # 91.4deg off vertical (essentially sideways), which is almost
        # certainly the real explanation for that stage's large GRASP-CHECK
        # dx (-5.92cm) — a badly-tilted gripper measured against a
        # vertically-defined target position will show exactly this kind of
        # offset, independent of (on top of) the separate gripper-vs-jaw body
        # offset. Fix: let this correction use more of its per-substep budget
        # and a larger gain, since it's null-space projected and therefore
        # mathematically guaranteed to never rob the position task no matter
        # how large these are set.
        # REVERTED (2026-12-15 21:04 run): the gain/budget increase above was
        # based on the premise that hold_quat_w (whatever orientation the arm
        # has after warm-up) was a valid "horizontal" target worth converging
        # to harder. New [POSE-DEBUG] data shows that's very likely false FOR
        # THIS EPISODE: the real recorded action stream's last warm-up frame
        # commands Pitch to -103.2deg, but this sim's Pitch joint is hard-
        # limited to +/-100deg (+/-1.745rad) — so warm-up drives Pitch
        # straight into (and permanently stuck at) that limit before the
        # agent ever acts, which also explains the constant near-singular
        # manipulability (~0.001) seen in every run. hold_quat_w, captured
        # right after that clamp, is therefore captured from an already-
        # degenerate pose, not a clean "horizontal" reference — and Ted
        # confirmed via screenshot that chasing it harder visibly drives the
        # gripper toward VERTICAL, the opposite of the horizontal orientation
        # every real teleop/policy run in this project actually uses. Until
        # that's sorted out (does run_policy_in_sim.py hit the same Pitch
        # clamp on this same real episode? does a different --episodes index
        # avoid it?), reverting this to its pre-2026-12-15 value rather than
        # continuing to push a correction toward a target we now have reason
        # to distrust.
        #
        # OVERTURNED (2026-12-16): the premise above was wrong, and the
        # numbers to prove it are already in Ted's own batch-run log. Every
        # tilt-from-vertical/tilt-from-pointing-down diagnostic in this file
        # (this one AND the [POSE-DEBUG] hold_quat_w one) measures tilt using
        # the gripper BODY's local +Z axis rotated into world, compared
        # against world -Z. Recomputing that directly from the actual printed
        # quat_w values (ep000, hold_quat_w capture: gripper quat_w=
        # [-0.1948,0.0228,-0.0952,-0.9759]) shows local +Z maps to world
        # [-0.007,0.195,0.981] — 168.8deg from straight down, i.e. almost
        # pointing UP. But local -Z maps to [0.007,-0.195,-0.981] — only
        # 11.2deg from straight down, i.e. basically correct. Same story on
        # 'jaw' (14.7deg via -Z vs 165.3deg via +Z). So this robot's gripper
        # body has its local Z axis authored backwards relative to its true
        # down/grasp direction, and every tilt number ever printed has been
        # reporting (180 - true_tilt), not the true tilt. hold_quat_w was
        # NEVER a degenerate near-vertical pose — at capture time, across
        # EVERY episode in the 15-ep batch (146-172deg printed = 8-34deg true
        # tilt, all small), it was already a good, basically-down-pointing
        # reference. The Pitch-clamp theory doesn't explain this (it would
        # predict a bad reference, not a uniformly good one), and the
        # "chasing it harder drove the gripper toward VERTICAL" screenshot is
        # far more likely explained by this correction also fighting harmless
        # SPIN about the pointing axis (it matches the FULL captured
        # quaternion, roll included, not just the pointing direction) than by
        # the target itself being bad. Fixing the +Z/-Z sign (see both
        # diagnostic sites below) and restoring the gain/budget increase that
        # was reverted on the disproven premise.
        _ORIENT_GAIN = 4.0
        _J_ang_pinv = _J_ang.T @ torch.linalg.inv(_J_ang @ _J_ang.T + _lam2 * _eye3)
        _orient_joint_delta = (_null_proj @ (_J_ang_pinv @ (_ORIENT_GAIN * _orient_err_vec))).unsqueeze(0)
        # NOT summed into raw_delta here anymore — see why below, right where
        # the two get recombined after rate-limiting.

        # 2026-12-16 (Ted's wrist-pitch insight): hold_quat_w was captured at
        # the home/warm-up pose, where tilt-from-vertical is a steep ~22.6deg
        # — nearly pointing straight down. Reaching ~27-30cm out across the
        # table is not achievable from that same steep wrist angle without
        # real cost: Wrist_Pitch has repeatedly shown up at_limit=True during
        # exactly these long reaches in Ted's logs, meaning it's already being
        # heavily spent on the POSITION task. Pulling the pointing axis back
        # toward hold_quat_w's steep starting angle on top of that isn't
        # correcting drift — it's fighting the position task for the same
        # joint range, on exactly the reaches where we've seen the worst
        # singularities and grasp failures. Zeroing this out stops that fight;
        # the Wrist_Roll lock (jaw/roll alignment, a separate and already-
        # validated fix — see the screwdriver writeup) is untouched, since
        # it's enforced later by directly overriding arm_targets[...,4], not
        # through this null-space term. [IK-ORIENTATION] and the other tilt
        # diagnostics are left printing as before so we can see what tilt
        # does on its own now, un-fought.
        _orient_joint_delta = torch.zeros_like(_orient_joint_delta)

        # Exponential smoothing of the raw per-substep IK solution, on top of the
        # uniform rate-limit scaling below. Near a kinematic singularity (full arm
        # extension is the classic case — see the ik_params comment in setup_ik())
        # the DLS pseudo-inverse amplifies tiny, sub-millimeter noise in the measured
        # ee position into a commanded delta that can flip DIRECTION from one substep
        # to the next — the rate limiter caps how FAR each step goes, but does
        # nothing about it reversing direction every ~1/60s, which is exactly what
        # "shaking in place" looks like. Blending each substep's raw solution with
        # the previous one (instead of reacting to it 100%) damps out that frame-to-
        # frame direction noise while still tracking the true, slower-moving
        # underlying correction.
        if _delta_ema is None:
            _delta_ema = raw_delta.clone()
        else:
            _delta_ema = _EMA_ALPHA * raw_delta + (1.0 - _EMA_ALPHA) * _delta_ema

        # One-time-ish diagnostic: flag a near-singular configuration via the
        # Yoshikawa manipulability measure sqrt(det(J J^T)) of the 3xN POSITION
        # Jacobian — near 0 means "about to run out of usable degrees of freedom,"
        # which for this arm is what "fully extended" actually means kinematically.
        # This should correlate exactly with when/where the shaking happens — and
        # if it fires on a stage where the arm had no reason to stretch that far,
        # that points at a different bug (e.g. the agent, or the detected cylinder/
        # target position, being further away than they should be) rather than just
        # an IK-damping issue.
        # 2026-12-16: _manip is now computed ONCE, up where _lam2 is derived from
        # it (see that comment) — reusing it here instead of recomputing, since
        # it's the same Jacobian this same substep.
        if _manip < 4e-3 and move_ee_by_delta._singularity_prints_left > 0:
            move_ee_by_delta._singularity_prints_left -= 1
            print(f"  [IK-SINGULARITY] substep {sub}: near-singular configuration "
                  f"(manipulability={_manip:.6f}, lower=more singular, "
                  f"damp_scale={_damp_scale:.2f}x base)  "
                  f"joint_pos(R,P,E,WP,WR)={joint_pos_curr.tolist()}")

        # Rate-limit by UNIFORMLY scaling the whole delta vector, not by
        # clamping each joint independently. DLS solved for this specific
        # combination of joint deltas to produce a clean straight-line
        # correction in Cartesian space; independently clamping each joint
        # to the same absolute cap shrinks different joints by wildly
        # different ratios (observed directly: one run clamped Rotation to
        # ~4.5% of its raw value but Elbow to ~23%), which warps the
        # resulting motion into a different direction than the solver
        # intended. That distortion is what was causing the residual
        # shudder/back-and-forth even after the per-joint clamp was added —
        # each substep's distorted step created a new error that the next
        # substep then had to correct, in a slightly different direction
        # again. Scaling the whole vector by one shared factor (set by
        # whichever single joint is most constrained) slows the step down
        # evenly instead, preserving the solver's intended direction exactly.
        _per_joint_scale = _max_step_rad / (_delta_ema.abs() + 1e-9)
        _scale = torch.clamp(_per_joint_scale.min(dim=-1, keepdim=True).values, max=1.0)
        rate_limited_delta = _delta_ema * _scale

        # The orientation correction gets its OWN, separate rate-limit budget
        # instead of being summed into raw_delta before the scaling above.
        # Measured directly (2026-12-15 run): early in a move the position
        # delta is huge (e.g. -0.72 rad raw on Rotation) and gets scaled down
        # to ~11% of itself to respect _max_step_rad — if the orientation
        # correction had been added in BEFORE that scaling, as it was before,
        # it got crushed down to the same ~11% too, every substep, which is
        # exactly why drift still hit 131 degrees even with the null-space
        # fix active: the correction was there in the math but almost never
        # actually reached the joints. Giving it its own small, guaranteed
        # per-substep budget (independent of however big the position error
        # happens to be that substep) means it keeps making steady progress
        # throughout the move instead of only once the position task is
        # nearly converged and stops dominating the shared scale factor.
        # 2026-12-16: budget raised 0.3 -> 0.5 alongside the _ORIENT_GAIN
        # restore above (see that comment) — still null-space projected, so
        # this is mathematically guaranteed to never rob the position task,
        # only to use more of what's left over for orientation.
        _ORIENT_MAX_STEP_RAD = 0.5 * _max_step_rad
        _orient_per_joint_scale = _ORIENT_MAX_STEP_RAD / (_orient_joint_delta.abs() + 1e-9)
        _orient_scale = torch.clamp(_orient_per_joint_scale.min(dim=-1, keepdim=True).values, max=1.0)
        rate_limited_orient_delta = _orient_joint_delta * _orient_scale

        arm_targets = torch.clamp(joint_pos_curr + rate_limited_delta + rate_limited_orient_delta,
                                   joint_lower, joint_upper)

        # 2026-12-16 (Ted's screwdriver insight): override whatever the IK
        # solve and the orientation correction each independently decided
        # for Wrist_Roll (index 4) — neither of them knows about the lock,
        # they just keep solving as if all 5 joints are free, so we overwrite
        # their combined answer for this one joint every substep, right
        # before it's sent to the sim. The other 4 joints' deltas above were
        # still computed as if Wrist_Roll could help with position, so this
        # is an approximation of a true 4-DOF-constrained solve, not the
        # genuine article — but each substep re-solves from the robot's
        # actual current position, so it should still converge, possibly
        # taking a few more substeps in return for the gripper no longer
        # getting spun off-axis.
        if hasattr(move_ee_by_delta, '_locked_wrist_roll_val'):
            arm_targets[..., 4] = move_ee_by_delta._locked_wrist_roll_val

        full_action = torch.zeros(1, 6, device=env.unwrapped.device)
        full_action[:, 0:5] = arm_targets
        full_action[:, 5] = gripper_hold_value

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            env.step(full_action)
        simulation_app.update()
        env.unwrapped.sim.render()

        final_err = float(torch.norm(ee_pos_b - target_pos_b))
        substeps_used = sub + 1

        if trace and (sub < 10 or sub % 20 == 0 or sub == max_substeps - 1):
            at_limit = (joint_pos_curr <= joint_lower + 1e-3) | (joint_pos_curr >= joint_upper - 1e-3)
            disp_from_start = ee_pos_b - _ee_pos_b_start
            print(f"[IK-DEBUG]   substep {sub}: err={final_err*100:.2f}cm  "
                  f"ee_pos_b={ee_pos_b.tolist()}  disp_from_start_cm="
                  f"{(disp_from_start * 100).tolist()}  joint_pos_curr={joint_pos_curr.tolist()}  "
                  f"raw_delta={(arm_targets_raw - joint_pos_curr).tolist()}  "
                  f"clamped_delta={(arm_targets - joint_pos_curr).tolist()}  "
                  f"at_limit(R,P,E,WP,WR)={at_limit.tolist()}")

        if not orientation_mode:
            if final_err <= pos_tol_m:
                break

            # Plateau detection: once the error stops improving meaningfully
            # over a rolling window of substeps, break out immediately instead
            # of grinding through the rest of max_substeps for no benefit. This
            # is the actual fix for the "moves for 3s, freezes for 3s" pattern —
            # the arm makes its real progress in the first 20-60 substeps, then
            # (whenever it ends up just outside pos_tol_m, or genuinely stuck
            # against a joint-limit configuration) spends the rest of the
            # substep budget making microscopic/zero corrections that render in
            # real time but produce no visible motion. There was previously no
            # way to stop early short of the exact tolerance; this makes "no
            # further progress possible" its own stopping condition, independent
            # of whatever pos_tol_cm happens to be set to.
            _err_window.append(final_err)
            if len(_err_window) > _PLATEAU_WINDOW:
                _err_window.pop(0)
            if len(_err_window) == _PLATEAU_WINDOW and (max(_err_window) - min(_err_window)) < _PLATEAU_EPS_M:
                # Print at_limit on EVERY plateau (not just the first move, which is
                # all the original `trace` flag covers) — Ted's log showed several
                # plateaus stalling with 2.5-5cm of residual error, far more than
                # "basically arrived, just grinding." That size of stall looks like
                # the solver hitting a genuine reachability wall (a joint pinned at
                # its limit), not noise — this makes it visible on every occurrence.
                _at_limit = (joint_pos_curr <= joint_lower + 1e-3) | (joint_pos_curr >= joint_upper - 1e-3)
                print(f"  [IK] move plateaued at err={final_err*100:.2f}cm after {substeps_used} substep(s) "
                      f"(no improvement over the last {_PLATEAU_WINDOW} substeps) — moving on instead of "
                      f"grinding through the remaining {max_substeps - substeps_used} substep(s). "
                      f"at_limit(R,P,E,WP,WR)={_at_limit.tolist()}")
                break
        else:
            # orientation_mode: ignore position convergence entirely (delta_xyz_m
            # is [0,0,0] for this call — position is trivially satisfied on
            # substep 0, which is exactly the early-exit this mode exists to
            # avoid). Instead keep running, letting the SAME per-substep
            # orientation budget used during a normal move accumulate over many
            # uncontested substeps, until orientation itself converges or
            # plateaus (i.e. has hit whatever the remaining null-space DOF can
            # actually achieve — see the 2026-12-16 docstring note above).
            if _live_orient_err_deg <= _ORIENT_CONVERGE_DEG:
                break
            _orient_err_window.append(_live_orient_err_deg)
            if len(_orient_err_window) > _PLATEAU_WINDOW:
                _orient_err_window.pop(0)
            if (len(_orient_err_window) == _PLATEAU_WINDOW
                    and (max(_orient_err_window) - min(_orient_err_window)) < _ORIENT_PLATEAU_EPS_DEG):
                _at_limit = (joint_pos_curr <= joint_lower + 1e-3) | (joint_pos_curr >= joint_upper - 1e-3)
                print(f"  [STRAIGHTEN] plateaued at {_live_orient_err_deg:.1f}deg orientation error "
                      f"after {substeps_used} substep(s) (no improvement over the last "
                      f"{_PLATEAU_WINDOW} substeps) — this is likely the kinematic limit at the "
                      f"current position, not a budget/gain problem. at_limit(R,P,E,WP,WR)="
                      f"{_at_limit.tolist()}")
                break

    # Diagnostic: how far has the actual gripper orientation drifted from the
    # orientation we're nominally "holding" (hold_quat_w, captured once at
    # episode start)? command_type="position" mode (see setup_ik()) targets
    # ONLY position — per isaaclab's own DifferentialIKController source, the
    # ee_quat passed to set_command() is never used in the control law in this
    # mode, just stored for display — so nothing is actually constraining
    # orientation anymore across a long multi-stage episode. If the gripper
    # tilts away from straight-down over several moves, the TRACKED FRAME's
    # position can land right on target while the actual fingertips (offset
    # from that frame along the gripper's own pointing axis) end up several cm
    # away from where the numbers say — which would look exactly like "the arm
    # reached past the cylinder" even though every reported coordinate matched.
    _quat_dot = torch.clamp((hold_quat_w * ee_quat_w).sum(dim=-1).abs(), max=1.0)
    _orient_drift_deg = float(torch.rad2deg(2.0 * torch.acos(_quat_dot)))
    if _orient_drift_deg > 3.0:
        # The TOTAL drift number above conflates two very different things: a
        # SPIN about the gripper's own pointing axis (harmless for picking up
        # a round cylinder — doesn't matter which way the jaws are rotated
        # around vertical) vs an actual TILT away from pointing straight down
        # (harmful — the gripper would be approaching from an angle instead
        # of from directly above, which is what's actually likely to cause a
        # bad/missed grasp). Decompose by comparing the gripper's local -Z
        # axis, rotated into world by the CURRENT orientation, against
        # straight down (world -Z) — the angle between those two is the tilt
        # alone, with spin-about-that-axis removed.
        #
        # 2026-12-16: this was local +Z until today — flipped after directly
        # computing, from this robot's own logged quat_w values, which local
        # axis of the gripper BODY actually points down. +Z maps to ~169deg
        # from world -Z (almost straight UP); -Z maps to ~11deg (correct).
        # This body's local Z is authored backwards relative to its physical
        # down/grasp direction, so every tilt number this file ever printed
        # before today was really (180 - true_tilt) — see the 2026-12-16
        # comment next to _ORIENT_GAIN above for the full writeup and why it
        # reverses an earlier (wrong) conclusion about hold_quat_w.
        _local_z = torch.tensor([[0.0, 0.0, -1.0]], device=ee_quat_w.device, dtype=ee_quat_w.dtype)
        _cur_pointing_w = quat_apply(ee_quat_w, _local_z)[0]
        _down_w = torch.tensor([0.0, 0.0, -1.0], device=ee_quat_w.device, dtype=ee_quat_w.dtype)
        _cos_tilt = torch.clamp((_cur_pointing_w * _down_w).sum(), -1.0, 1.0)
        _tilt_from_vertical_deg = float(torch.rad2deg(torch.acos(_cos_tilt)))
        # 2026-12-17: this print used to judge _tilt_from_vertical_deg against
        # a hardcoded "< 20deg = fine" threshold, i.e. it assumed 0deg
        # (pointing straight down) was the good target — stale as of the
        # hold_quat_w-snapping fix above, which moved the actual target to
        # _HOLD_TILT_TARGET_DEG (90deg/horizontal, per Ted: "the closer to 90
        # degrees the better in almost all instances for this pick and
        # place"). Judging the raw 87.5deg that run's stage 9-10 logged
        # against the OLD threshold printed "large — likely a problem" for
        # what was actually a near-perfect reading. Report deviation from the
        # real target instead, so the interpretation stays correct if the
        # target ever changes again.
        _tilt_target_dev_deg = abs(_tilt_from_vertical_deg - _HOLD_TILT_TARGET_DEG)
        print(f"  [IK-ORIENTATION] gripper has drifted {_orient_drift_deg:.1f} deg TOTAL from its "
              f"held-fixed starting orientation (position-only IK mode doesn't actively correct "
              f"this); of that, {_tilt_from_vertical_deg:.1f} deg is actual TILT away from "
              f"pointing straight down (the rest is harmless spin about its own pointing axis) — "
              f"{_tilt_target_dev_deg:.1f} deg off the {_HOLD_TILT_TARGET_DEG:.0f}deg hold target — "
              f"{'close to the target, likely still fine for grasping' if _tilt_target_dev_deg < 20 else 'far from the target — likely the real source of grasp/reach problems, not just the total number'}.")

    return final_err, substeps_used


move_ee_by_delta._trace_calls_left = 1
move_ee_by_delta._singularity_prints_left = 20


_MOVE_CHUNK_M = 0.10  # max straight-line distance per internal IK waypoint — see move_ee_by_delta_chunked docstring


def move_ee_by_delta_chunked(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                              delta_xyz_m: torch.Tensor, hold_quat_w: torch.Tensor,
                              gripper_hold_value: float, max_substeps: int, pos_tol_m: float):
    """Wraps move_ee_by_delta(): splits a large commanded delta into a sequence
    of smaller waypoints (each <= _MOVE_CHUNK_M straight-line distance) instead
    of handing one huge delta to a single continuous IK sweep. Falls through to
    a single plain move_ee_by_delta() call, unchanged, when the delta is already
    small.

    2026-12-16 (Ted: "still vertical by the time it reaches the cylinder," after
    the adaptive-damping fix above): that fix engaged exactly as intended —
    Ted's next run showed damp_scale up to ~15x during the move — but tilt was
    essentially unchanged (74-95deg, one spike to 155deg, vs. 83-159deg before).
    So an unreliable null-space projection near the singularity wasn't the
    dominant mechanism after all. The real evidence is in the same log: the
    orientation correction's own per-substep rate budget (_ORIENT_MAX_STEP_RAD,
    ~0.0416rad on whichever joint is tightest) is pinned at that exact cap on
    nearly EVERY substep of the move (see the Wrist_Roll column of
    clamped_delta: 0.0415, 0.0416, 0.0415, 0.0416, substep after substep) — it's
    already firing flat-out, continuously, for the whole ~115-substep move, and
    still losing. It isn't failing to fire; it's being outrun.
    Outrun by what: Ted's own --move_clamp_cm 40 (raised two runs ago to let a
    single move_relative cover more ground) now lets the agent request a single
    28+cm reach in ONE call. The PRIMARY position solver has to sweep through a
    correspondingly huge, continuous joint-space arc to get there (Rotation,
    Pitch and Elbow each swing through roughly half their total range within
    this one move, per the raw joint_pos_curr trace) — and on a serial arm, that
    much joint motion reorients the gripper by a lot, as a pure side effect,
    continuously, for as long as the primary sweep is still in progress. The
    capped secondary task can claw back only ~2.4deg/substep on its tightest
    joint; it simply can't out-pace a primary sweep that large, running that
    long, in one unbroken push.
    Splitting the SAME total delta into several shorter legs doesn't touch
    either budget — it changes how continuous the primary sweep is. Each leg
    gets its own move_ee_by_delta() call, which means its own ik.reset() and its
    own fresh plateau/EMA state, so whatever ground the orientation task wins
    on a short leg isn't immediately re-opened by many more seconds of one
    still-continuing giant primary move before it gets a chance to count.
    """
    _total_dist_m = float(torch.norm(delta_xyz_m))
    _num_legs = max(1, int(np.ceil(_total_dist_m / _MOVE_CHUNK_M)))
    if _num_legs == 1:
        return move_ee_by_delta(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                                 delta_xyz_m, hold_quat_w, gripper_hold_value, max_substeps, pos_tol_m)

    _leg_delta = delta_xyz_m / _num_legs
    # Floor of 40 keeps enough room for the 20-substep plateau-detection window
    # inside move_ee_by_delta even when max_substeps is split many ways.
    _substeps_per_leg = max(40, max_substeps // _num_legs)
    _total_used = 0
    _final_err = 0.0
    print(f"  [MOVE-CHUNK] splitting a {_total_dist_m*100:.1f}cm move into {_num_legs} leg(s) of "
          f"~{_total_dist_m*100/_num_legs:.1f}cm each ({_substeps_per_leg} substep(s)/leg budget)")
    for _leg in range(_num_legs):
        if _total_used >= max_substeps:
            break
        _final_err, _used = move_ee_by_delta(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                                              _leg_delta, hold_quat_w, gripper_hold_value,
                                              _substeps_per_leg, pos_tol_m)
        _total_used += _used
    return _final_err, _total_used


def set_gripper(env, robot, gripper_joint_idx, arm_hold_values: torch.Tensor,
                 gripper_target: float, steps: int = 30):
    """Drive just the Jaw joint to gripper_target while holding the arm
    joints at arm_hold_values (no IK — nothing is moving in XYZ).

    Ramps the commanded Jaw target linearly across `steps` substeps instead
    of jumping straight to gripper_target on step 1 and holding it there for
    the rest. OPEN<->CLOSED is a ~0.74rad swing, and the Jaw joint has the
    weakest stiffness/damping of any joint (4.0/0.3, vs. 25-55/0.5-0.8 for
    the arm joints) — commanding that instantly is exactly the same "snap
    and oscillate" problem the arm joints had before the rate limiter was
    added (see move_ee_by_delta above), just never fixed for the gripper
    itself. This is almost certainly the shaking reported at grasp time.
    """
    gripper_start = float(robot.data.joint_pos[0, gripper_joint_idx])
    full_action = torch.zeros(1, 6, device=env.unwrapped.device)
    full_action[:, 0:5] = arm_hold_values
    for _i in range(steps):
        frac = (_i + 1) / steps
        full_action[:, 5] = gripper_start + frac * (gripper_target - gripper_start)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            env.step(full_action)
        simulation_app.update()
        env.unwrapped.sim.render()


# ─────────────────────────────────────────────────────────────────────────────
# Claude tool-calling agent loop
# ─────────────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "locate_object",
        "description": "Convert a pixel location you've identified in the CURRENT overhead "
                        "camera image into a SIM world-frame (x, y) position. Look at the image, "
                        "estimate the (column, row) pixel at the center of the object, and call "
                        "this to get its world coordinates back — this is a vision-based estimate "
                        "from YOUR pixel read, not ground truth, so call it again if you're unsure "
                        "or after a move that changed what's in view.",
        "input_schema": {
            "type": "object",
            "properties": {
                "object": {"type": "string", "enum": ["cylinder", "cup"],
                           "description": "Which object you're locating."},
                "pixel_col": {"type": "number", "description": "Column in the image, 0 = left edge."},
                "pixel_row": {"type": "number", "description": "Row in the image, 0 = top edge."},
            },
            "required": ["object", "pixel_col", "pixel_row"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "move_relative",
        "description": "Move the gripper by this much in SIM world-frame centimeters. "
                        "Orientation (gripper pointing straight down) is only PARTLY corrected "
                        "automatically during the move, and can still drift on long/extreme reaches.",
        "input_schema": {
            "type": "object",
            "properties": {
                "dx_cm": {"type": "number", "description": "World X delta, centimeters."},
                "dy_cm": {"type": "number", "description": "World Y delta, centimeters."},
                "dz_cm": {"type": "number", "description": "World Z delta, centimeters (positive = up)."},
            },
            "required": ["dx_cm", "dy_cm", "dz_cm"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "open_gripper",
        "description": "Open the gripper to this episode's calibrated OPEN position.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "close_gripper",
        "description": "Close the gripper to this episode's calibrated CLOSED position.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "done",
        "description": "Call this when you believe the task is complete (cylinder placed at the "
                        "target) or you want to stop trying. This does not itself determine "
                        "success — the episode is scored independently by measuring the actual "
                        "cylinder-to-target distance.",
        "input_schema": {
            "type": "object",
            "properties": {
                "believed_success": {"type": "boolean",
                                      "description": "Your own best guess at whether you succeeded."},
            },
            "required": ["believed_success"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

SYSTEM_PROMPT = """You are controlling a 5-DOF SO-101 robot arm with a gripper, viewed from a \
fixed overhead camera, to pick up a green cylinder and place it inside a yellow/orange target cup. \
The gripper is INTENDED to point straight down at the table at all times, but with only 5 joints, \
holding both an exact position and a perfectly fixed orientation everywhere in the workspace isn't \
always possible — on longer reaches, especially near the edge of what the arm can physically reach, \
the gripper can tilt away from straight-down as a side effect of getting the position right. If a \
reach feels "out of whack" (several moves in a row haven't made the progress you expected, a grasp \
attempt failed for no clear reason, or the image looks like you're seeing things from an odd angle \
rather than straight down), the fix is to back off to a less extreme position and re-approach rather \
than fight the tilt in place — on the longest reaches some of it is a real mechanical limit of this \
arm, not something that clears up by trying again from the same spot.

Each turn you are shown the current overhead camera image and your gripper's exact world-frame \
position (meters, from forward kinematics — this part is exact, not an estimate). World Z is the \
ABSOLUTE height above the floor the arm is bolted to — it is NOT already measured from the table/mat \
surface. The table/mat sits ON TOP of that floor, raised to Z=0.035m, so your real clearance above \
the mat is (your Z) MINUS 0.035, not your Z value directly — a reported Z of 0.08m means only \
0.08-0.035=0.045m (4.5cm) of actual clearance above the mat, not 8cm. Keep that subtraction in mind \
every time you reason about height, or you will systematically believe you have ~3.5cm more \
clearance than you really do. The target cup has walls — its rim top is at about Z=0.082m, i.e. \
only (0.082-0.035)=0.047m (4.7cm) of mat clearance — so carrying the cylinder at just barely above \
that absolute Z risks clipping the rim or dragging the cylinder into it instead of dropping cleanly \
inside. Once you have grasped the object, climb well above the rim — to an absolute Z of 0.15m or \
higher (that's still only ~0.115m of real mat clearance, not 15cm) — before moving horizontally \
across the workspace, and stay at that height for the whole crossing; only descend once you are \
positioned directly above the target. A low, dragged carry is a common and avoidable failure mode \
— don't let Z sag back down during a long horizontal move just because the move_relative call \
didn't ask for a dz change. You are NOT given the cylinder's or the \
target cup's world position — there is no ground truth for those, exactly like the real robot \
this is rehearsing for. To find out where they are, look at the image, pick the (column, row) \
pixel at the center of the object you care about, and call locate_object with that pixel — it \
converts your pixel estimate into a world coordinate assuming the object rests on the table. That \
conversion trusts YOUR pixel read, so it's only as good as your estimate — call it again if \
you're unsure, or after a move that changed what's in view. The cylinder is GREEN and the cup is \
YELLOW/ORANGE — the robot arm and gripper themselves are white/grey. After the arm has moved, it \
may be closer to (or overlapping) one of the objects in the image than before; look carefully and \
pick a pixel that's actually the right COLOR for the object you're locating, not a pixel on the \
arm/gripper itself.

After you call close_gripper, do NOT judge whether the grasp worked from the camera image alone. \
The overhead camera looks straight down, so a cylinder held firmly between the jaws can still show \
green pixels from directly above — seeing green near/under the gripper after closing is NOT reliable \
evidence that you missed it, and closing on the cylinder successfully is common even when it still \
looks "visible" from this angle. Never call open_gripper as your very next action right after \
close_gripper based on the image alone — that throws away a grasp that very likely succeeded. \
Instead, always verify by lifting first: call move_relative with a small positive dz only (e.g. \
+3 to +5cm, dx=dy=0) and look at the next image. If the cylinder moved up with the gripper (it has \
left its old spot on the table, shrunk, or disappeared from view because it's now behind/under the \
gripper), the grasp succeeded — keep it closed and proceed to carry it to the cup. Only if the \
cylinder is still sitting in its old spot on the table, unmoved, after that lift, should you \
conclude the grasp missed and call open_gripper to retry. IMPORTANT exception: if the cylinder was \
already close to the CENTER of the image right before you closed the gripper (near where the \
overhead camera looks straight down), a pure vertical lift there barely shifts its PIXEL position \
at all — centered objects don't move sideways in frame when they rise straight toward a camera \
looking straight down at them, they mainly look BIGGER/closer instead. In that situation, "same \
pixel position as before" is NOT evidence of a miss — judge success by whether the cylinder looks \
noticeably larger/closer and still sits between the jaws, not by whether its on-screen position \
changed. Only read "unchanged position AND unchanged size" as a miss. This lift-test is the one \
reliable way to tell a successful grasp from a miss — trust it over any visual impression formed \
before lifting. \
Your very next action after a lift-test move_relative must be preceded by a reasoning sentence \
that explicitly says whether the cylinder visibly moved up with the gripper or is still sitting on \
the table — before you decide anything else. Do not continue carrying, and do not pick a bigger \
follow-up move, until you have stated that in words; if you genuinely cannot tell from the image, \
treat it as a miss and call open_gripper to retry rather than assuming success and moving on.

That "within 1cm" comparison is only as good as how recent your last locate_object call on the \
cylinder was — a few-stage-old estimate can be off by more than your tracked position has actually \
closed by the time you check it, which means a corrective move sized for the OLD, bigger gap can \
overshoot into the cylinder instead of stopping short of it. If it's been more than a stage or two \
since you last called locate_object on the cylinder, call it again before trusting this comparison \
— one extra stage is cheap, overshooting into the cylinder is not.

Once your tracked gripper position is already within about 1cm of your last (RECENT) locate_object \
estimate for the cylinder, and you're at or near grasp height (roughly the cylinder's table height, \
not several cm above it), close the gripper rather than making yet another small corrective \
move_relative. The grasp tolerates a couple cm of residual misalignment, so committing beats \
re-centering again — for two reasons: every extra stage spent nudging is one you don't get back, \
and lingering at grasp height while you keep making small x/y adjustments lets your height drift \
further than you intend as a side effect, even on moves that don't ask for any dz change — that's \
how a cylinder ends up bumped or toppled before you ever call close_gripper. If you keep seeing a \
small, sub-1cm visual offset stage after stage, trust your tracked position over the image and \
close — don't hold out for a perfectly centered picture.

Before every tool call, first write ONE short sentence (two at most) stating what you observe and \
what you've decided to do about it, in plain concrete terms — for example: "I see the cylinder is \
about 6cm right and 3cm toward me from the gripper, so I'll move (6, -3, 0) cm to get above it." or \
"The gripper is now directly over the cylinder at grasp height, so I'll close the gripper." Always \
state the actual numbers you're acting on (the pixel/offset you read, the distance you estimate, \
the delta you're about to send), not just a vague description. Then make EXACTLY ONE TOOL CALL. \
Never respond with text only and no tool call, and never more than one tool call. Choose one of: \
locate_object to find the cylinder's or cup's world position from a pixel you've identified, \
move_relative to reposition the gripper, open_gripper / close_gripper to operate the jaw, or done \
when you believe you've finished or want to stop. A typical successful sequence looks like: \
locate_object(cylinder), move above it, locate_object(cylinder) again to confirm/refine as you get \
close, descend to grasp height, close_gripper, do the small lift-test described above to confirm \
the grasp before trusting it, then lift well above the cup's rim (Z=0.15m or higher — not just a \
token few cm), locate_object(cup), cross the workspace at that height, move above the \
cup, THEN descend, open_gripper, retreat upward, done. Take small, deliberate moves — you'll see \
the result and can correct next turn. A turn with no tool call ends the episode as a failure."""


# 2026-12-15: Ted caught the agent reasoning "9cm still to go" when the image
# showed ~2cm — the "gripper" body ORIGIN tracked for FK isn't where the jaws
# actually meet an object. The [GRASP-CHECK] diagnostic already measured this
# as a fixed offset in the gripper's own local frame, from two samples at
# close_gripper time (different episodes/orientations, both episode 0):
#   sample A: (-1.39,+1.36,+6.44) cm   sample B: (-2.05,+2.06,+6.34) cm
# i.e. the tracked body origin sits ~6.4cm further along its own pointing
# axis (plus a ~1.7cm lateral offset) than the real contact point. Ted's
# stage-4 catch is a third, independent confirmation of the same number,
# seen from the approach side (world-x error ~7cm, since the gripper stays
# roughly horizontal through the approach, so its pointing axis ~= world x
# there) rather than the grasp side. Averaging the two samples gave
# magnitude ~6.8cm, used for a while:
#   _GRIPPER_LOCAL_OFFSET_M = torch.tensor([-0.0172, 0.0171, 0.0639])
#
# 2026-12-16: Ted's EE-marked images from episode 1 (high tilt, 60-85deg
# through the approach) show the blue crosshair sitting at the base of the
# fingers, not between them — Ted: "it should be between the gripper
# fingers, not at the base of the fingers," and "push the blue circle
# further from the arm, not closer." i.e. the point needs to move further
# OUT along the pointing axis (deeper past the base, further from the body)
# than the 6.8cm samples above gave — the same direction as Ted's original
# "2cm beyond the bottom of the fingers" ask. Extending the same local
# direction (unit vector unchanged) from ~6.8cm to ~8.8cm:
_GRIPPER_LOCAL_OFFSET_M = torch.tensor([-0.01963, 0.01951, 0.07291])  # |.|=7.8cm, was 8.8cm (6.8cm before that)

# 2026-12-16 (Ted): at small --move_clamp_cm, crossing the whole workspace to
# the cup takes more stages than it used to at --move_clamp_cm 8, so a fixed
# --max_stages cuts off episodes that are still actively carrying the
# cylinder toward the cup. Used by the stage-cap-extension check in
# run_agent_episode: how far (cm) the oracle cylinder position (scoring-only,
# never shown to the agent) has to move stage-to-stage to count as "still
# being carried" rather than stalled, once the nominal --max_stages budget is
# reached.
_CYL_STILL_MOVING_THRESHOLD_CM = 0.3

# 2026-12-15: Ted's next catch — the agent grasped fine (GRASP-VERIFY confirmed
# it), but lost the cylinder en route to the cup, and Ted's read from the
# viewport is that the arm never got high enough to clear the cup. From
# cylinder_to_target_env_cfg.py: TABLE_Z=0.035, TARGET_HEIGHT=0.047 (cup is
# only 4.7cm tall) => the cup's rim top sits at ~0.082m world z, only ~2-3cm
# above a typical grasp height — not much margin. Two different explanations
# are possible: (a) the IK genuinely couldn't reach/hold the commanded height
# (it did plateau near a singularity right before the cylinder fell — see
# stage 13's "[IK] move plateaued" right before it), or (b) the height WE
# REPORT to the agent (_true_gripper_pos_w, which rotates the fixed
# _GRIPPER_LOCAL_OFFSET_M correction by the gripper's CURRENT orientation) is
# itself swinging with orientation — and during transit the gripper's
# orientation drifts heavily (IK-ORIENTATION showed up to ~177deg "drift"
# mid-transit, much more than during the short, roughly-constant-orientation
# approach where the offset constant was validated against GRASP-CHECK). If
# that's happening, the agent could be shown a safe-looking height number
# while the real jaws are actually lower. Printing both numbers side by side
# settles which one it is instead of guessing.
_CUP_RIM_TOP_M = 0.035 + 0.047


def _true_gripper_pos_w(robot, ee_body_idx):
    """Where the jaws actually meet/contact something, not the tracked
    'gripper' body origin — see _GRIPPER_LOCAL_OFFSET_M above. Only corrects
    what's REPORTED (to the LLM and to diagnostics); the IK control target
    and move_relative mechanics are untouched (a pure rigid offset washes
    out of relative deltas, so there's no need to touch them, and touching
    them would risk changing robot behavior we haven't tested)."""
    _pos = robot.data.body_pos_w[0, ee_body_idx]
    _quat = robot.data.body_quat_w[0:1, ee_body_idx]
    _off_w = quat_apply(_quat, _GRIPPER_LOCAL_OFFSET_M.unsqueeze(0).to(_pos.device))[0]
    return _pos - _off_w


# 2026-12-17 (Ted, after watching a carry burn 298 of 579 steps plateaued at
# stages 17-20): the straight line from grasp point to cup happened to pass
# almost directly over the robot's OWN base (world xy ~(-0.015, 0.107)) —
# confirmed from that run's gripper-x trace crossing through ~0 right where
# the plateaus hit, with Elbow/Wrist_Pitch/Pitch pinned simultaneously at
# their limits and tilt blown out to 150-178deg (position winning over the
# null-space orientation correction when there's no spare joint range left).
# The agent itself worked this out live from vision alone ("the arm is
# struggling near its base... I'll swing out to larger y") and that's what
# got it through. Rather than leaving every future episode to rediscover
# this the expensive way, _CROSSING_BASE_CLEARANCE_M computes a one-time
# suggested detour waypoint — offered as INFORMATION on top of the
# locate_object(cup) result, not a hard override — the moment the agent
# learns the cup's position, i.e. exactly when it has enough information to
# plan the crossing.
_CROSSING_BASE_CLEARANCE_M = 0.15  # how close to the base counts as "awkward" — a guess,
                                    # not measured from the arm's reachability map; tighten/
                                    # loosen based on whether future runs still plateau near it


def _compute_crossing_waypoint(start_xy, target_xy, base_xy,
                                clearance_m: float = _CROSSING_BASE_CLEARANCE_M):
    """If the straight line from start_xy to target_xy (both (x, y) tuples,
    world meters) would pass within clearance_m of base_xy, return a single
    intermediate (x, y) waypoint that routes around it instead — biased
    toward LARGER y (away from the robot's own working side), matching what
    the agent worked out live and what that run's evidence showed actually
    helped. Returns None if the direct line already clears base_xy by
    >= clearance_m (no detour needed)."""
    _s = np.array(start_xy, dtype=float)
    _t = np.array(target_xy, dtype=float)
    _b = np.array(base_xy, dtype=float)
    _seg = _t - _s
    _seg_len2 = float(_seg @ _seg)
    if _seg_len2 < 1e-9:
        return None
    _proj_t = float(((_b - _s) @ _seg) / _seg_len2)
    _proj_t = max(0.0, min(1.0, _proj_t))
    _closest = _s + _proj_t * _seg
    _dist = float(np.linalg.norm(_closest - _b))
    if _dist >= clearance_m:
        return None
    _perp = np.array([-_seg[1], _seg[0]])
    _perp_norm = float(np.linalg.norm(_perp))
    if _perp_norm < 1e-9:
        return None
    _perp = _perp / _perp_norm
    if _perp[1] < 0:  # always detour toward larger y, never toward the robot
        _perp = -_perp
    _waypoint = _closest + _perp * (clearance_m - _dist + 0.05)  # +5cm extra margin past clearance
    return float(_waypoint[0]), float(_waypoint[1])


def build_stage_user_content(frame_bgr: np.ndarray, gripper_pos,
                              gripper_is_open: bool, stage: int, max_stages: int):
    png_b64 = frame_to_base64_png(frame_bgr)
    img_h, img_w = frame_bgr.shape[:2]
    state_text = (
        # 2026-12-16 (Ted): across every run so far, the agent has quit with
        # done(believed_success=False) a stage or two BEFORE ever reaching
        # max_stages, reasoning things like "I have very few stages left" —
        # because this was the only place it learned the stage count, and
        # "X/{max_stages}" reads as a hard wall. That's why the stall-based
        # extension logic (see the bottom of the stage loop in
        # run_agent_episode) has never actually fired: the agent talks
        # itself out of a real, grasped, in-progress carry before ever
        # hitting the cap that would have let it keep going. Telling it the
        # truth here — that the budget is nominal and extends while it's
        # still making progress — removes the reason to quit early.
        f"Stage {stage + 1} (nominal budget: {max_stages} stages — this is NOT a hard cutoff: "
        f"as long as you're actively carrying a grasped object toward the cup and still making "
        f"progress, the episode keeps running past {max_stages}, so don't quit or call done early "
        f"just because the count is close to {max_stages}; only stop before finishing the task if "
        f"you're genuinely stuck, not because of the stage count alone).\n"
        f"Gripper jaws' world position (forward kinematics, with the measured "
        f"body-frame-to-jaws correction applied — exact, not estimated): "
        f"({gripper_pos[0]:+.4f}, {gripper_pos[1]:+.4f}, {gripper_pos[2]:+.4f}) m\n"
        f"Gripper is currently: {'OPEN' if gripper_is_open else 'CLOSED'}\n"
        f"Image size: {img_w}x{img_h} px, column 0..{img_w - 1} left-to-right, "
        f"row 0..{img_h - 1} top-to-bottom.\n"
        "You are NOT given the cylinder's or target cup's world position directly — use "
        "locate_object with a pixel you read off the image above to find them (this mirrors what "
        "you'll have to do on the real robot, where there's no ground truth either).\n"
        "Respond with exactly one tool call now (locate_object, move_relative, open_gripper, "
        "close_gripper, or done)."
    )
    return [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
        {"type": "text", "text": state_text},
    ]


def _call_claude_with_heartbeat(model, messages, tools, system_prompt, max_tokens=1024):
    """Call the Anthropic API in a background thread while the MAIN thread keeps
    pumping simulation_app.update() in a loop, instead of blocking it outright.

    Why: _claude.messages.create() is a synchronous network call — typically
    1-4+ seconds for a vision + tool-call turn — and nothing was calling
    simulation_app.update()/sim.render() while waiting on it. The robot isn't
    SUPPOSED to move during that wait (nothing is being commanded — see the
    module docstring's QUERY RATE section, one Claude call per stage), but
    with the render/streaming loop completely unserviced for that whole span,
    the viewport can look outright frozen/unresponsive rather than just "not
    moving right now." That's almost certainly the repeating "moves for 3s,
    freezes for 3s" pattern Ted is still seeing even after the substep-level
    plateau fix. This keeps the app loop alive during the wait and returns how
    long the round-trip actually took, so the log makes it unambiguous whether
    a given freeze was "waiting on Claude" versus something in the IK loop.
    """
    result = {}

    def _worker():
        try:
            result["response"] = _claude.messages.create(
                model=model, max_tokens=max_tokens, system=system_prompt,
                tools=tools,
                # Sonnet 5.5 / Opus 5.5 reject forced tool_choice ({"type":"any"}/
                # {"type":"tool",...}) with a 400 error — see
                # platform.claude.com/docs/en/build-with-claude/tool-use. Use
                # "auto" plus strict:true on each tool (above) and an explicit
                # per-turn instruction (system prompt + user text) instead.
                tool_choice={"type": "auto"},
                messages=messages,
            )
        except Exception as e:
            result["error"] = e

    t0 = time.time()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    while th.is_alive():
        simulation_app.update()
        th.join(timeout=0.05)
    elapsed = time.time() - t0
    if "error" in result:
        raise result["error"]
    return result["response"], elapsed


# Target tilt (deg) for hold_quat_w: 0/180deg=vertical, 90deg=horizontal —
# same convention as every [POSE-DEBUG]/[IK-ORIENTATION] tilt print in this
# file. Ted (2026-12-17), after watching the 0.0250,0.0403 world_coords run
# stall with the gripper pointing straight UP (tilt had drifted from its
# 22.6deg starting value, through 90deg, out to 175deg): "the closer to 90
# degrees the better in almost all instances for this pick and place" — i.e.
# the hold target itself was wrong, not just "whatever got captured, held
# without drifting." _HOLD_TILT_TARGET_DEG fixes the target; _snap_quat_tilt
# below builds a hold_quat_w that actually sits there.
_HOLD_TILT_TARGET_DEG = 90.0

# 2026-12-17 (Ted): "we want the wrist roll to be horizontal regardless of
# start point." Previously _locked_wrist_roll_val was just whatever
# Wrist_Roll happened to be right after warm-up — i.e. whatever the real
# teleop demo used for --warmup_episode's warm-up replay had it at,
# unpredictable/inconsistent if --warmup_episode or --real_repo_id ever
# changes. This fixes it to one constant, used every episode regardless of
# warm-up source.
#
# Value: -90deg (-1.5707963268 rad), confirmed by Ted directly in the
# viewport via --wrist_roll_test_deg (jaws open, idling, camera rotated
# freely around the gripper) — not a guess or a carried-over default. The
# earlier -77.7rad default (this episode's own natural post-warmup value)
# was close but visibly off-horizontal in his screenshot; -90deg is the
# confirmed correct one.
_WRIST_ROLL_HORIZONTAL_RAD = -1.5707963267948966


def _snap_quat_tilt(quat_w: torch.Tensor, target_tilt_deg: float = _HOLD_TILT_TARGET_DEG) -> torch.Tensor:
    """Return a quaternion (same shape [1,4]/device/dtype as quat_w) that
    keeps quat_w's azimuthal pointing direction and spin-about-the-pointing-
    axis exactly as they are, but forces its local -Z ('pointing') axis to
    sit at exactly target_tilt_deg from world-down [0,0,-1] instead of
    whatever tilt it happened to have. Geometry: pointing_w = quat_apply
    (quat_w, [0,0,-1]); axis = normalize(cross(down_w, pointing_w)) is the
    (unique, up to degeneracy) axis such that rotating down_w by
    current_tilt about it reproduces pointing_w exactly (standard
    cross-product rotation-axis identity) — so rotating pointing_w FURTHER
    about that SAME axis by (target_tilt - current_tilt) lands it at exactly
    target_tilt from down_w, with the azimuthal plane and spin untouched.
    Degenerate case (already pointing dead up/down, cross product ~0): any
    perpendicular axis works, so fall back to world +X."""
    _local_negz = torch.tensor([0.0, 0.0, -1.0], device=quat_w.device, dtype=quat_w.dtype)
    _down_w = torch.tensor([0.0, 0.0, -1.0], device=quat_w.device, dtype=quat_w.dtype)
    _pointing_w = quat_apply(quat_w, _local_negz.unsqueeze(0))[0]  # (3,)

    _cos_tilt = torch.clamp((_pointing_w * _down_w).sum(), -1.0, 1.0)
    _current_tilt_rad = torch.acos(_cos_tilt)

    _axis = torch.cross(_down_w, _pointing_w, dim=0)
    _axis_norm = torch.linalg.norm(_axis)
    if float(_axis_norm) < 1e-6:
        _axis = torch.tensor([1.0, 0.0, 0.0], device=quat_w.device, dtype=quat_w.dtype)
    else:
        _axis = _axis / _axis_norm

    _target_tilt_rad = torch.deg2rad(torch.tensor(float(target_tilt_deg), device=quat_w.device, dtype=quat_w.dtype))
    _delta_rad = _target_tilt_rad - _current_tilt_rad
    _half = _delta_rad * 0.5
    _delta_quat = torch.cat([torch.cos(_half).reshape(1), _axis * torch.sin(_half)]).unsqueeze(0)  # (1,4) w,x,y,z

    def _qmul(q1, q2):
        w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        return torch.stack([w, x, y, z], dim=1)

    return _qmul(_delta_quat, quat_w)


def run_agent_episode(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                       gripper_open_val, gripper_closed_val, max_stages, max_steps,
                       stage_max_substeps, pos_tol_m, move_clamp_m, real_ep_idx):
    """One episode of agent-driven control. Returns a results dict matching
    run_policy_in_sim.py's own results schema (episode/success/final_dist_cm/
    steps), plus stages_used and an end_reason."""
    messages = []
    total_substeps = 0
    gripper_is_open = None   # unknown until the agent moves it; informational only
    # 2026-12-17: previously just robot.data.body_quat_w[0:1, ee_body_idx]
    # .clone() — whatever tilt the arm happened to have post-warmup, held
    # fixed. Ted confirmed that's the wrong target (~90deg/horizontal is
    # right "in almost all instances" for this task, not whatever gets
    # captured) — snap it to _HOLD_TILT_TARGET_DEG instead, same azimuth/spin.
    hold_quat_w = _snap_quat_tilt(robot.data.body_quat_w[0:1, ee_body_idx].clone())

    # 2026-12-16 (Ted's screwdriver insight): Wrist_Roll (arm_joint_ids[4])
    # rotates the gripper about its own POINTING axis — it's the handle of
    # the screwdriver, and the jaw-opening axis (which fingers the cylinder
    # has to sit between) is the blade. Twisting the handle sweeps the blade
    # from horizontal to vertical even while the shaft keeps pointing the
    # same way the whole time. Every tilt fix so far (adaptive damping,
    # move-chunking, the dedicated straighten_gripper budget) only measured
    # and corrected POINTING-axis tilt, and explicitly treated rotation
    # about the pointing axis as "harmless spin" to be ignored — exactly
    # backwards for a parallel-jaw gripper, where that spin is the jaw's
    # own orientation and is NOT harmless at all. Fix: capture Wrist_Roll's
    # value once, right here (same moment as hold_quat_w), and never let
    # ANY downstream commanded target move it away from this value for the
    # rest of the episode — see where move_ee_by_delta applies this, below.
    _natural_wrist_roll_val = float(robot.data.joint_pos[0:1][:, arm_joint_ids][0, 4])
    move_ee_by_delta._locked_wrist_roll_val = _WRIST_ROLL_HORIZONTAL_RAD
    print(f"  [WRIST-ROLL-LOCK] locking Wrist_Roll at a FIXED {_WRIST_ROLL_HORIZONTAL_RAD:+.4f} rad "
          f"({float(torch.rad2deg(torch.tensor(_WRIST_ROLL_HORIZONTAL_RAD))):+.1f}deg) for the rest "
          f"of this episode, regardless of start point (warm-up's own natural value this episode "
          f"was {_natural_wrist_roll_val:+.4f} rad / "
          f"{float(torch.rad2deg(torch.tensor(_natural_wrist_roll_val))):+.1f}deg — see "
          f"_WRIST_ROLL_HORIZONTAL_RAD's comment above if these two ever diverge a lot and the "
          f"jaws no longer look horizontal).")

    # 2026-12-17 (Ted): "how do I help you" figure out the right horizontal
    # value — this diagnostic mode is the answer. --wrist_roll_test_deg
    # skips the whole agent/API loop entirely: hold Wrist_Roll at the given
    # angle, open the jaws so the two-finger plane is easy to see, and idle
    # forever so Ted can freely rotate the viewport camera and judge it with
    # his own eyes, no screenshot ambiguity, no API calls burned. Ctrl+C
    # stops it; a different --wrist_roll_test_deg tries another candidate.
    if args_cli.wrist_roll_test_deg.strip():
        _test_deg = float(args_cli.wrist_roll_test_deg)
        _test_rad = float(torch.deg2rad(torch.tensor(_test_deg)))
        move_ee_by_delta._locked_wrist_roll_val = _test_rad
        _joint_pos_curr_test = robot.data.joint_pos[0:1][:, arm_joint_ids].clone()
        _arm_targets_test = _joint_pos_curr_test.clone()
        _arm_targets_test[..., 4] = _test_rad
        _full_action_test = torch.zeros(1, 6, device=env.unwrapped.device)
        _full_action_test[:, 0:5] = _arm_targets_test
        _full_action_test[:, 5] = gripper_open_val  # jaws OPEN — easiest to judge the finger plane
        print(f"  [WRIST-ROLL-TEST] --wrist_roll_test_deg={_test_deg:+.1f} given — holding Wrist_Roll "
              f"there ({_test_rad:+.4f} rad) with jaws OPEN, skipping the agent loop entirely. Look "
              f"at the gripper in the viewport (rotate your camera around it) and tell me whether "
              f"the two fingers read as side-by-side/horizontal or stacked/vertical. Ctrl+C here "
              f"when you're done, then rerun with a different --wrist_roll_test_deg to compare "
              f"another value.")
        try:
            while True:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    env.step(_full_action_test)
                simulation_app.update()
                env.unwrapped.sim.render()
        except KeyboardInterrupt:
            print("  [WRIST-ROLL-TEST] stopped by Ctrl+C.")
        return {
            "episode": real_ep_idx, "real_episode": real_ep_idx, "success": False,
            "final_dist_cm": None, "steps": 0, "stages": 0, "end_reason": "wrist_roll_test",
        }

    # 2026-12-15 Pitch-limit-fix follow-up: now that Pitch is no longer
    # clamped during warm-up, does the CAPTURED reference orientation itself
    # already read as horizontal (~90deg tilt-from-vertical), or is it
    # already bad at the moment of capture, before the agent's first move
    # has run even one substep? The [IK-ORIENTATION] print further down only
    # fires AFTER a move's substeps have executed, so it can't distinguish
    # "hold_quat_w was already bad when captured" from "it started fine and
    # drifted away within the very first move." This answers that directly.
    #
    # 2026-12-16: local axis flipped +Z -> -Z (see the matching 2026-12-16
    # comments on [IK-ORIENTATION] and _ORIENT_GAIN) — this body's local Z is
    # authored backwards relative to its true down/grasp direction, so every
    # "tilt-from-vertical" this print ever showed before today was actually
    # (180 - true_tilt). Across the whole 15-episode batch, true tilt at
    # capture time (this line, before the agent's first move) was 8-34deg in
    # EVERY episode — a consistently good, basically down-pointing start —
    # not the "already-degenerate, near-vertical" picture the un-flipped
    # number gave.
    _hold_local_z = torch.tensor([[0.0, 0.0, -1.0]], device=hold_quat_w.device, dtype=hold_quat_w.dtype)
    _hold_pointing_w = quat_apply(hold_quat_w, _hold_local_z)[0]
    _hold_down_w = torch.tensor([0.0, 0.0, -1.0], device=hold_quat_w.device, dtype=hold_quat_w.dtype)
    _hold_cos_tilt = torch.clamp((_hold_pointing_w * _hold_down_w).sum(), -1.0, 1.0)
    _hold_tilt_deg = float(torch.rad2deg(torch.acos(_hold_cos_tilt)))
    print(f"[POSE-DEBUG] hold_quat_w captured this episode: quat_w={hold_quat_w[0].tolist()}  "
          f"tilt-from-vertical={_hold_tilt_deg:.1f}deg (90deg=horizontal, 0/180deg=vertical) — "
          f"this is the TRUE as-captured value, before the agent's first move runs any substeps.")

    # Since the bad tilt is present at the INSTANT of capture (not drifting in
    # during the episode), and the joint angles feeding it already match the
    # real recorded "horizontal" pose (Pitch settled at ~-1.81rad vs real's
    # -1.80rad), the problem can't be in this script's control loop at all —
    # it has to be in how the robot's OWN kinematic chain (link offsets/joint
    # axes baked into the USD) turns those joint angles into body orientation.
    # Dump every body's world orientation + its own "local +Z pointing"
    # tilt-from-vertical right now, at this exact post-warmup configuration,
    # so we can see WHERE along the chain (which joint) the orientation goes
    # from sane to near-vertical, the same way the earlier one-time [IK] body
    # dump showed positions (that one was captured at the generic pre-episode
    # pose, not this episode's actual post-warmup pose, so it isn't useful
    # for this question).
    #
    # 2026-12-16: this loop reuses the single _hold_local_z axis (now -Z, see
    # above) across every body purely as a one-shot tracer to spot where the
    # chain goes wrong — it isn't claiming -Z is each body's own true
    # physical pointing axis. It happens to be right for 'gripper' and 'jaw'
    # (confirmed directly from logged quats — see the 2026-12-16 writeup by
    # _ORIENT_GAIN), which is the only body this file's control logic and
    # grasp diagnostics actually depend on; the other bodies' numbers here
    # are FYI only.
    print(f"[POSE-DEBUG] per-body world orientation at hold_quat_w capture (post-warmup, episode {real_ep_idx}):")
    _all_body_names = robot.body_names
    _all_body_quat_w = robot.data.body_quat_w[0]  # (num_bodies, 4)
    for _bi, _bname in enumerate(_all_body_names):
        _bq = _all_body_quat_w[_bi:_bi + 1]
        _b_pointing_w = quat_apply(_bq, _hold_local_z)[0]
        _b_cos_tilt = torch.clamp((_b_pointing_w * _hold_down_w).sum(), -1.0, 1.0)
        _b_tilt_deg = float(torch.rad2deg(torch.acos(_b_cos_tilt)))
        print(f"    body '{_bname}' (idx {_bi}): quat_w={_bq[0].tolist()}  "
              f"local+Z-tilt-from-vertical={_b_tilt_deg:.1f}deg")

    success = False
    final_dist = None
    end_reason = "max_stages"
    stage = 0
    # 2026-12-16 (Ted): max_stages is now a NOMINAL budget, not a hard wall —
    # see the stage-cap-extension check at the bottom of this loop and the
    # --max_stages help text above. This tracks the oracle cylinder position
    # (scoring-only, never shown to the agent) stage to stage so that check
    # can tell "still being carried" from "stalled."
    _prev_cyl_pos_for_stall_check = None

    while True:
        if total_substeps >= max_steps:
            end_reason = "max_steps"
            break

        frame_bgr = save_sim_frame(
            env,
            None if args_cli.no_debug_images else
            os.path.join(OUT_DIR, f"debug_agent_ep{real_ep_idx:03d}_stage{stage:02d}.png"),
        )

        # Computed here (moved up from below the image-save block) so the
        # EE-position marker below can use it — this is the SAME number
        # build_stage_user_content reports to the agent as its current
        # position, not a separate estimate.
        gripper_pos = _true_gripper_pos_w(robot, ee_body_idx).tolist()

        # Always save the EXACT frame about to be sent to Claude (this is the
        # same frame_bgr build_stage_user_content base64-encodes below — not a
        # re-capture, so there's no chance of it drifting from what the agent
        # actually sees), independent of --no_debug_images, into its own
        # subdirectory, tagged with this run's RUN_ID so it never collides
        # with another run's images (see the locate_object/calibration image
        # history earlier this session for why that tagging matters).
        if frame_bgr is not None:
            _sent_path = os.path.join(
                SENT_TO_CLAUDE_DIR, f"run{RUN_ID}_ep{real_ep_idx:03d}_stage{stage:02d}.png")
            try:
                import cv2
                if not cv2.imwrite(_sent_path, frame_bgr):
                    raise RuntimeError("cv2.imwrite returned False")
            except Exception as _sent_e:
                print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: FAILED to save "
                      f"sent-to-Claude image to {_sent_path} ({_sent_e})")

            # 2026-12-16 (Ted): a SEPARATE marked copy — never sent to the
            # agent, exactly like the locate_object crosshair images — showing
            # where the gripper position we just told the agent (gripper_pos,
            # the same number build_stage_user_content reports) actually
            # projects to on the image. This is the one way to directly see
            # whether "where we say the gripper is" and "where it visibly is"
            # agree, independent of anything the agent itself estimates.
            try:
                _ee_u, _ee_v = world_to_pixel(env, gripper_pos, verbose=False)
                _ee_marked_path = os.path.join(
                    SENT_TO_CLAUDE_DIR,
                    f"run{RUN_ID}_ep{real_ep_idx:03d}_stage{stage:02d}_EEmarked.png")
                save_marked_frame(
                    frame_bgr, _ee_u, _ee_v, _ee_marked_path,
                    label=f"EE ({gripper_pos[0]:+.3f},{gripper_pos[1]:+.3f},{gripper_pos[2]:+.3f})",
                    color=(255, 0, 0),  # blue, to stay visually distinct from
                                        # locate_object's red crosshairs
                )
            except Exception as _ee_mark_e:
                print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: FAILED to save "
                      f"EE-position-marked image ({_ee_mark_e})")

        # Oracle cylinder/target positions — used ONLY for scoring (the success
        # check below, and the final summary), exactly like run_policy_in_sim.py's
        # own philosophy of never trusting self-reports. NOT shown to the agent
        # anymore (see build_stage_user_content) — it must locate_object() them
        # from the image instead, same as it'll have to on real hardware.
        dist = check_distance(env)
        final_dist = dist
        if dist <= args_cli.success_xy_tol:
            success = True

        user_content = build_stage_user_content(
            frame_bgr, gripper_pos,
            gripper_is_open if gripper_is_open is not None else True,
            stage, max_stages,
        )
        messages.append({"role": "user", "content": user_content})

        print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: waiting on Claude ({args_cli.model})…")
        try:
            response, _api_elapsed = _call_claude_with_heartbeat(
                args_cli.model, messages, TOOLS, SYSTEM_PROMPT,
            )
            print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: Claude responded in "
                  f"{_api_elapsed:.2f}s")
        except Exception as _api_e:
            print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: Anthropic API call failed "
                  f"({_api_e}) — ending episode early")
            end_reason = "api_error"
            break

        # Trace what the agent is actually basing its decisions on. The system
        # prompt now requires one short sentence before the tool call, stating
        # what it sees and what it decided to do about it in concrete numbers
        # (e.g. "cylinder is 6cm right / 3cm toward me, so I'll move
        # (6,-3,0)cm"). Printed here, before the tool call is executed, so it
        # reads as the agent's own stated reasoning for the action that
        # follows on the next line.
        #
        # 2026-12-16 (Ted): a missing reasoning block isn't just a logging
        # gap. Episode 3 (--move_clamp_cm 4) failed because right after its
        # own lift-test move it skipped the reasoning sentence entirely and
        # went straight into continuing the carry — never actually checking
        # whether the cylinder came up — even though the (silent, oracle-
        # only) GRASP-VERIFY probe says it hadn't. The system prompt already
        # REQUIRES that sentence before every tool call; this makes it an
        # enforced requirement instead of a hope. If it's missing, reject the
        # response and ask again for this SAME stage (no new image, no stage-
        # budget cost) before letting the tool call through, up to a small
        # retry cap so a model that's genuinely stuck can't loop forever.
        _text_block = next((b for b in response.content if b.type == "text" and b.text.strip()), None)
        _reasoning_retries = 0
        _reasoning_retry_api_failed = False
        while _text_block is None and _reasoning_retries < 2:
            _reasoning_retries += 1
            print(f"  [AGENT-REASONING] ep{real_ep_idx:03d} stage {stage}: (no reasoning text — "
                  f"rejecting and re-asking, attempt {_reasoning_retries}/2)")
            messages.append({"role": "assistant", "content": response.content})
            # 2026-12-16 (Ted's crash log): if the rejected response contains a tool_use
            # block, the Anthropic API requires a matching tool_result in the very next
            # message — a plain text user message there is structurally invalid and the
            # API returns a 400 ("tool_use ids were found without tool_result blocks
            # immediately after"). We never execute the rejected tool call (that's the
            # point of the rejection), but we still have to formally resolve it with a
            # tool_result so the next message is valid; the rejection/nudge goes in that
            # tool_result's content instead of a separate text block.
            _rejected_tool_use = next((b for b in response.content if b.type == "tool_use"), None)
            _nudge_text = (
                "You must write one short sentence of reasoning — what you observe, what "
                "you've decided to do, in concrete numbers — BEFORE every tool call. Your "
                "last response had none. Respond again for this same stage: state your "
                "observation first, THEN make exactly one tool call."
            )
            if _rejected_tool_use is not None:
                messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": _rejected_tool_use.id, "content": (
                        "Rejected: not executed. " + _nudge_text
                    )},
                ]})
            else:
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": _nudge_text},
                ]})
            try:
                response, _api_elapsed = _call_claude_with_heartbeat(
                    args_cli.model, messages, TOOLS, SYSTEM_PROMPT,
                )
            except Exception as _api_e:
                print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: Anthropic API call failed "
                      f"on reasoning-retry ({_api_e}) — ending episode early")
                _reasoning_retry_api_failed = True
                break
            _text_block = next((b for b in response.content if b.type == "text" and b.text.strip()), None)

        if _reasoning_retry_api_failed:
            end_reason = "api_error"
            break

        if _text_block is not None:
            print(f"  [AGENT-REASONING] ep{real_ep_idx:03d} stage {stage}: {_text_block.text.strip()}")
        else:
            print(f"  [AGENT-REASONING] ep{real_ep_idx:03d} stage {stage}: (still no reasoning text "
                  f"after {_reasoning_retries} retries — proceeding with its tool call anyway so "
                  f"the episode doesn't stall)")

        tool_use = next((b for b in response.content if b.type == "tool_use"), None)
        if tool_use is None:
            print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: model returned no tool_use block "
                  f"— ending episode early")
            end_reason = "no_tool_call"
            break

        messages.append({"role": "assistant", "content": response.content})
        name, tin = tool_use.name, tool_use.input
        tool_result_text = "ok"

        if name == "move_relative":
            dx = float(np.clip(tin.get("dx_cm", 0.0), -args_cli.move_clamp_cm, args_cli.move_clamp_cm)) / 100.0
            dy = float(np.clip(tin.get("dy_cm", 0.0), -args_cli.move_clamp_cm, args_cli.move_clamp_cm)) / 100.0
            dz = float(np.clip(tin.get("dz_cm", 0.0), -args_cli.move_clamp_cm, args_cli.move_clamp_cm)) / 100.0
            delta = torch.tensor([dx, dy, dz], dtype=torch.float32, device=env.unwrapped.device)
            gripper_hold = gripper_closed_val if gripper_is_open is False else gripper_open_val
            err, used = move_ee_by_delta_chunked(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                                                  delta, hold_quat_w, gripper_hold, stage_max_substeps, pos_tol_m)
            total_substeps += used
            tool_result_text = f"Moved (clamped to ±{args_cli.move_clamp_cm}cm/axis). Final IK position error: {err*100:.2f}cm over {used} substep(s)."
            print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: move_relative("
                  f"{dx*100:+.1f},{dy*100:+.1f},{dz*100:+.1f})cm  err={err*100:.2f}cm  substeps={used}")
            # Height sanity check (not shown to the agent) — see _CUP_RIM_TOP_M
            # above. Compares the RAW tracked body-origin height against the
            # CORRECTED (what-the-agent-sees) height, so a big gap between
            # them — rather than both tracking together — points at the
            # orientation-dependent correction swinging, not a real IK height
            # shortfall.
            _raw_ee_z_cm = float(robot.data.body_pos_w[0, ee_body_idx, 2]) * 100
            _true_ee_z_cm = float(_true_gripper_pos_w(robot, ee_body_idx)[2]) * 100
            print(f"  [HEIGHT-CHECK] ep{real_ep_idx:03d} stage {stage}: raw body-origin "
                  f"z={_raw_ee_z_cm:+.2f}cm  corrected(jaws) z={_true_ee_z_cm:+.2f}cm  "
                  f"(cup rim top ≈ {_CUP_RIM_TOP_M*100:.2f}cm — need corrected z clearly above "
                  f"this while over the cup)")
        elif name == "locate_object":
            _obj = tin.get("object")
            # Resting-height planes, same constants used to actually place these
            # objects in place_cylinder_at_coords (z=0.059, cylinder CENTER height)
            # and place_cup_at_coords (z=0.035, table/cup-base height).
            _assumed_z = 0.059 if _obj == "cylinder" else 0.035
            try:
                _wx, _wy = pixel_to_world_xy(env, float(tin.get("pixel_col", 0.0)),
                                              float(tin.get("pixel_row", 0.0)), _assumed_z)
                tool_result_text = (
                    f"Estimated world position of the {_obj}: ({_wx:+.4f}, {_wy:+.4f}, "
                    f"{_assumed_z:+.4f}) m. This is a vision-based ESTIMATE from the pixel you "
                    f"gave, not ground truth — it won't be perfectly exact."
                )
                print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: locate_object({_obj}, "
                      f"pixel={tin.get('pixel_col')},{tin.get('pixel_row')}) -> world=("
                      f"{_wx:+.4f},{_wy:+.4f},{_assumed_z:+.4f})")
                # 2026-12-17 (Ted): the moment the agent learns the cup's
                # position is exactly when it has enough information to plan
                # the whole crossing — so this is where we offer the
                # base-clearance waypoint, as a suggestion layered onto the
                # same tool result, not a separate/hidden instruction. See
                # _compute_crossing_waypoint's docstring for why.
                if _obj == "cup":
                    _base_xy = (float(robot.data.body_pos_w[0, 0, 0]),
                                float(robot.data.body_pos_w[0, 0, 1]))
                    _cur_pos_w = _true_gripper_pos_w(robot, ee_body_idx)
                    _cur_xy = (float(_cur_pos_w[0]), float(_cur_pos_w[1]))
                    _cur_z = float(_cur_pos_w[2])
                    _wp = _compute_crossing_waypoint(_cur_xy, (_wx, _wy), _base_xy)
                    if _wp is not None:
                        tool_result_text += (
                            f" Heads up: a direct line from your current position to the cup "
                            f"would pass close to the robot's own base (around world x={_base_xy[0]:+.3f}, "
                            f"y={_base_xy[1]:+.3f}) — that tends to force several joints to their "
                            f"limits at once and the gripper's orientation can swing wildly there, "
                            f"which has caused plateaued, wasted moves before. Consider routing "
                            f"through approximately ({_wp[0]:+.4f}, {_wp[1]:+.4f}, {_cur_z:+.4f}) "
                            f"first, then continuing to the cup from there, instead of a straight line."
                        )
                        print(f"  [CROSSING-WAYPOINT] ep{real_ep_idx:03d} stage {stage}: direct "
                              f"path from ({_cur_xy[0]:+.4f},{_cur_xy[1]:+.4f}) to cup "
                              f"({_wx:+.4f},{_wy:+.4f}) passes within {_CROSSING_BASE_CLEARANCE_M*100:.0f}cm "
                              f"of base ({_base_xy[0]:+.3f},{_base_xy[1]:+.3f}) — suggested detour "
                              f"waypoint ({_wp[0]:+.4f},{_wp[1]:+.4f},{_cur_z:+.4f})")
            except Exception as _loc_e:
                tool_result_text = f"locate_object failed: {_loc_e}"
                print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: locate_object failed ({_loc_e})")
            # Separate try/except: a failure saving the DEBUG image must never
            # overwrite tool_result_text or be reported as "locate_object
            # failed" — that would wrongly tell the agent its position estimate
            # was bad when only the picture-saving step had a problem.
            if frame_bgr is not None:
                _loc_path = os.path.join(
                    OUT_DIR, f"locate_object_run{RUN_ID}_ep{real_ep_idx:03d}_stage{stage:02d}_{_obj}.png")
                try:
                    save_marked_frame(frame_bgr, float(tin.get("pixel_col", 0.0)),
                                       float(tin.get("pixel_row", 0.0)), _loc_path, label=_obj)
                    print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: marked image saved to "
                          f"{_loc_path} — check the crosshair lands on the {_obj}")
                except Exception as _img_e:
                    print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: FAILED to save marked "
                          f"image to {_loc_path} ({_img_e})")
        elif name in ("open_gripper", "close_gripper"):
            if name == "close_gripper":
                # Ted reported the gripper "reaching too far" at grasp time, by as
                # little as a couple cm — nothing in this script hardcodes a grasp
                # distance (every move_relative delta is the agent's own choice
                # computed from the exact oracle coordinates it's handed, see
                # build_stage_user_content), so a small, roughly fixed-size
                # overshoot like that is more consistent with a geometric offset
                # between the TRACKED "gripper" body frame (see the body_names
                # print in setup_ik() — find_bodies("gripper") might not be
                # resolving to the actual fingertip contact point) and where the
                # jaws physically close. Print the measured offset at the exact
                # moment the agent believes it's aligned to grasp, so we can
                # confirm/measure this directly instead of guessing.
                _ee_now = robot.data.body_pos_w[0, ee_body_idx]
                _cyl_now, _ = get_cyl_and_target_pos(env)
                _off_m = (_ee_now - _cyl_now)
                _off_cm = (_off_m * 100).tolist()
                print(f"  [GRASP-CHECK] ep{real_ep_idx:03d} stage {stage}: at close_gripper, "
                      f"tracked-gripper-frame minus cylinder, world cm (dx,dy,dz)="
                      f"{_off_cm[0]:+.2f},{_off_cm[1]:+.2f},{_off_cm[2]:+.2f} — a persistent "
                      f"nonzero dx/dy here across episodes points at a fixed body-frame-vs-"
                      f"fingertip offset rather than agent imprecision.")
                # The world-frame dx/dy above won't look consistent across episodes
                # even if this IS a fixed gripper-frame offset, because it rotates
                # into different world dx/dy depending on which way the gripper
                # happens to be facing (yaw about the vertical approach axis) at
                # each specific grasp. Also log this same offset expressed in the
                # GRIPPER'S OWN local frame (world offset rotated by the inverse of
                # its current orientation) — if this really is a fixed body-frame
                # miscalibration, THIS vector (not the world one) should come out
                # consistent across episodes, and that consistent vector is exactly
                # the correction we'd bake into the grasp-target offset.
                _ee_quat_now = robot.data.body_quat_w[0:1, ee_body_idx]
                _off_local_cm = (quat_apply(quat_inv(_ee_quat_now), _off_m.unsqueeze(0))[0] * 100).tolist()
                print(f"  [GRASP-CHECK] ep{real_ep_idx:03d} stage {stage}: same offset in the "
                      f"gripper's OWN local frame, cm (x,y,z)={_off_local_cm[0]:+.2f},"
                      f"{_off_local_cm[1]:+.2f},{_off_local_cm[2]:+.2f}  (gripper quat_w="
                      f"{_ee_quat_now[0].tolist()}) — compare this vector across episodes, not "
                      f"the world-frame one above, to find the real fixed correction.")
                # Self-check: recompute the same offset using the NOW-corrected
                # position (_true_gripper_pos_w, applying _GRIPPER_LOCAL_OFFSET_M
                # above). If that offset constant is right, this should land close
                # to (0,0,0) regardless of orientation — if it doesn't, the
                # averaged correction needs adjusting, not another guess.
                _true_ee_now = _true_gripper_pos_w(robot, ee_body_idx)
                _corrected_off_cm = ((_true_ee_now - _cyl_now) * 100).tolist()
                print(f"  [GRASP-CHECK] ep{real_ep_idx:03d} stage {stage}: AFTER applying "
                      f"_GRIPPER_LOCAL_OFFSET_M, same offset recomputed, world cm (dx,dy,dz)="
                      f"{_corrected_off_cm[0]:+.2f},{_corrected_off_cm[1]:+.2f},"
                      f"{_corrected_off_cm[2]:+.2f} — should now be near (0,0,0); if it isn't, "
                      f"tell me the number and we'll refine the constant.")
            target_val = gripper_open_val if name == "open_gripper" else gripper_closed_val
            arm_hold = robot.data.joint_pos[0:1][:, arm_joint_ids]
            set_gripper(env, robot, gripper_joint_idx, arm_hold, target_val, steps=30)
            total_substeps += 30
            gripper_is_open = (name == "open_gripper")
            tool_result_text = f"Gripper now {'OPEN' if gripper_is_open else 'CLOSED'}."
            print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: {name}()")
            if name == "close_gripper":
                # Ted's read on the ep000/stage5 run: the corrected position was
                # within ~1cm on every axis (see [GRASP-CHECK] above), yet the
                # agent saw cylinder pixels on the NEXT frame and concluded it
                # missed — then opened the gripper, which would release a
                # cylinder that was actually captured. "Still visible from
                # directly overhead" doesn't by itself prove "missed" (a
                # cylinder held between side-closing jaws can still show from
                # above). Settle it empirically instead of debating the image:
                # silently lift a few cm and see whether the cylinder's height
                # actually follows the gripper, then lower back to exactly
                # where it was so this probe is invisible to the agent (same
                # position, same image, on its next turn) and never changes
                # the real episode or its step budget.
                _cyl_before_probe, _ = get_cyl_and_target_pos(env)
                _z_before_probe = float(_cyl_before_probe[2])
                _ee_z_before_probe = float(_true_gripper_pos_w(robot, ee_body_idx)[2])
                _probe_delta = torch.tensor([0.0, 0.0, 0.03], dtype=torch.float32,
                                             device=env.unwrapped.device)
                move_ee_by_delta(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                                  _probe_delta, hold_quat_w, gripper_closed_val,
                                  stage_max_substeps, pos_tol_m)
                _cyl_after_probe, _ = get_cyl_and_target_pos(env)
                _ee_z_after_probe = float(_true_gripper_pos_w(robot, ee_body_idx)[2])
                _rose_cm = (float(_cyl_after_probe[2]) - _z_before_probe) * 100
                _ee_rose_cm = (_ee_z_after_probe - _ee_z_before_probe) * 100
                move_ee_by_delta(env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
                                  -_probe_delta, hold_quat_w, gripper_closed_val,
                                  stage_max_substeps, pos_tol_m)
                # 2026-12-16 (Ted): a genuinely-grasped cylinder (Ted confirmed visually)
                # got misjudged NOT GRASPED at +0.35cm here, at a stage where IK had
                # been plateauing/near-singular for several stages running (manipulability
                # ~0.001, moves falling short of their commanded target) -- the probe's own
                # commanded 3cm lift likely didn't execute anywhere near 3cm of real travel
                # either, so judging against a fixed absolute-cm threshold silently assumes
                # the full 3cm happened. Compare the cylinder's rise to how far the gripper
                # ITSELF actually moved during this same probe instead, so a partially
                # executed lift at a joint/reach limit still gets judged correctly.
                if _ee_rose_cm > 0.15:
                    _rise_ratio = _rose_cm / _ee_rose_cm
                    _grasped = _rise_ratio > 0.6
                    _ratio_text = f", gripper itself rose {_ee_rose_cm:+.2f}cm => ratio {_rise_ratio:.2f}"
                else:
                    # probe itself barely moved (fully stuck at a limit) -- the ratio is
                    # meaningless with a near-zero denominator, fall back to the old
                    # absolute reading rather than divide by near-nothing
                    _grasped = _rose_cm > 1.5
                    _ratio_text = f", gripper itself only rose {_ee_rose_cm:+.2f}cm (probe stuck — used absolute fallback)"
                _grasped_verdict = ("GRASPED (came up with the gripper)" if _grasped
                                    else "NOT GRASPED (stayed on the table)")
                print(f"  [GRASP-VERIFY] ep{real_ep_idx:03d} stage {stage}: silent 3cm "
                      f"lift-and-lower probe (NOT shown to the agent, arm restored right after) "
                      f"— cylinder height changed {_rose_cm:+.2f}cm during the lift{_ratio_text} => "
                      f"{_grasped_verdict}")
                # 2026-12-15: Ted's read on the cup-drop run — hold_quat_w was
                # captured ONCE near the start of the episode (near the
                # cylinder) and held fixed the whole episode, including the
                # long carry to the cup on the far side of the workspace.
                # IK-ORIENTATION showed tilt swinging from ~124deg to ~178deg
                # over that carry, and Wrist_Pitch pegged at its joint limit
                # right as the arm stalled short of the cup — consistent with
                # "hold this exact orientation" becoming kinematically
                # expensive the further the arm has to travel from where it
                # was captured. Re-anchor it here, right after the grasp
                # (arm is back at its exact post-grasp pose, post-probe), so
                # the orientation being held during the long carry is the one
                # the arm is actually starting that carry from, not a
                # leftover from the approach phase on the other side of the
                # workspace.
                hold_quat_w = _snap_quat_tilt(robot.data.body_quat_w[0:1, ee_body_idx].clone())
                print(f"  [ORIENT-REFRESH] ep{real_ep_idx:03d} stage {stage}: re-captured "
                      f"hold_quat_w right after the grasp (quat_w={hold_quat_w[0].tolist()}, "
                      f"snapped to {_HOLD_TILT_TARGET_DEG:.0f}deg tilt) — see comment above for why.")
        elif name == "done":
            print(f"  [AGENT] ep{real_ep_idx:03d} stage {stage}: done(believed_success="
                  f"{tin.get('believed_success')})")
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tool_use.id, "content": "Episode ended."}
            ]})
            end_reason = "agent_done"
            stage += 1
            break
        else:
            tool_result_text = f"Unknown tool {name!r} — ignored."

        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_use.id, "content": tool_result_text}
        ]})

        dist = check_distance(env)
        final_dist = dist
        if dist <= args_cli.success_xy_tol:
            success = True
            if args_cli.post_success_steps > 0:
                print(f"  [AGENT] ep{real_ep_idx:03d}: within {dist*100:.1f}cm of target after stage "
                      f"{stage} — settling {args_cli.post_success_steps} step(s) then ending")
                _hold = robot.data.joint_pos[0:1][:, arm_joint_ids]
                _grip = gripper_closed_val if gripper_is_open is not False else gripper_open_val
                set_gripper(env, robot, gripper_joint_idx, _hold, _grip,
                            steps=args_cli.post_success_steps)
                total_substeps += args_cli.post_success_steps
            end_reason = "success"
            stage += 1
            break

        # 2026-12-16 (Ted): reached only when nothing above already ended the
        # episode (no success, no agent_done, no api/tool error). max_stages
        # is a NOMINAL budget — cut off a failed/stuck attempt here, but keep
        # going past it if the cylinder is still visibly moving stage to
        # stage (still being carried toward the cup), since at a small
        # --move_clamp_cm the crossing alone can need more stages than the
        # approach+grasp used to leave in the old fixed-20 budget.
        # --max_steps (checked at the very top of this loop) is still the
        # hard backstop regardless, so this can't run away unbounded.
        _cyl_pos_now, _ = get_cyl_and_target_pos(env)
        _cyl_moved_cm = (0.0 if _prev_cyl_pos_for_stall_check is None else
                         float(torch.norm(_cyl_pos_now - _prev_cyl_pos_for_stall_check)) * 100.0)
        _prev_cyl_pos_for_stall_check = _cyl_pos_now.clone()

        stage += 1
        if stage >= max_stages:
            # 2026-12-16 (Ted: real ep 3 of the --episodes 0,2,3,8 run "stopped
            # too early"). Root cause, read straight off that log: stage 14
            # carried the cylinder 1.04cm and correctly extended past the
            # nominal budget; stage 15 was a locate_object(cup) call — a pure
            # perception stage that CANNOT move the cylinder at all, by
            # design — so _cyl_moved_cm came back ~0 and the check below read
            # that as "stalled," ending the episode immediately with
            # max_stages/final_dist=53.7cm, one stage before the agent could
            # even act on the cup location it had just asked for. A
            # locate_object stage is never evidence of stalling — it's
            # evidence the agent is actively re-anchoring mid-carry — so it
            # must not count against the cylinder-still-moving check; only
            # judge stalling on stages whose action could have moved the
            # cylinder at all.
            if name == "locate_object":
                print(f"  [STAGE-EXTEND] ep{real_ep_idx:03d}: reached the nominal "
                      f"{max_stages}-stage budget right after a locate_object call (zero "
                      f"cylinder motion by design, not evidence of stalling) — extending so "
                      f"the agent can act on what it just located instead of being cut off "
                      f"mid-re-anchor.")
                continue
            if _cyl_moved_cm > _CYL_STILL_MOVING_THRESHOLD_CM:
                print(f"  [STAGE-EXTEND] ep{real_ep_idx:03d}: reached the nominal "
                      f"{max_stages}-stage budget, but the cylinder moved {_cyl_moved_cm:.2f}cm "
                      f"last stage (still being carried) — extending past it instead of cutting "
                      f"the carry off mid-way (--max_steps={max_steps} is still the hard backstop).")
                continue
            end_reason = "max_stages"
            break

    if not args_cli.no_debug_images:
        save_sim_frame(env, os.path.join(OUT_DIR, f"debug_agent_ep{real_ep_idx:03d}_final.png"))

    return {
        "episode": real_ep_idx, "real_episode": real_ep_idx, "success": success,
        "final_dist_cm": final_dist * 100 if final_dist is not None else None,
        "steps": total_substeps, "stages": stage + 1, "end_reason": end_reason,
    }


def main():
    real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args_cli.real_repo_id}")
    real_episode_indices = list_real_episode_indices(real_root)

    # --world_coords mode: synthetic spots, no real episode backs any of
    # them. OVERRIDES --episodes entirely (same precedence create_new_
    # episodes.py gives --world_coords over --anchors — one placement
    # source wins, not a merge). rollout_plan becomes plain sequential
    # indices 0..N-1; world_coord_spots[i] holds that index's
    # (cyl_wx, cyl_wy, cup_wx, cup_wy), read directly in the main loop
    # below instead of calling detect_cylinder_in_real().
    world_coord_spots = None
    _world_coords_raw = args_cli.world_coords.strip()
    if _world_coords_raw:
        if args_cli.episodes.strip():
            print(f"[WORLD-COORDS] --world_coords given — ignoring --episodes "
                  f"({args_cli.episodes.strip()!r})")
        world_coord_spots = []
        for _tok in _world_coords_raw.split(";"):
            _tok = _tok.strip()
            if not _tok:
                continue
            _parts = [p.strip() for p in _tok.split(",")]
            if len(_parts) != 4:
                raise SystemExit(
                    f"--world_coords entry {_tok!r} must be 'cylWx,cylWy,cupWx,cupWy' "
                    f"(4 numbers, metres)"
                )
            _cyl_wx, _cyl_wy, _cup_wx, _cup_wy = map(float, _parts)
            world_coord_spots.append((_cyl_wx, _cyl_wy, _cup_wx, _cup_wy))
        if not world_coord_spots:
            raise SystemExit("--world_coords was given but produced no entries")
        rollout_plan = list(range(len(world_coord_spots)))
    else:
        _episodes_raw = args_cli.episodes.strip()
        if _episodes_raw:
            if _episodes_raw.lower() == "all":
                rollout_plan = list(real_episode_indices)
            else:
                requested = [int(x.strip()) for x in _episodes_raw.split(",") if x.strip()]
                rollout_plan = [r for r in requested if r in real_episode_indices]
                if not rollout_plan:
                    raise SystemExit(f"None of --episodes {requested} exist in {real_episode_indices}")
        else:
            rollout_plan = [real_episode_indices[ep % len(real_episode_indices)]
                             for ep in range(args_cli.num_episodes)]

    print("=" * 70)
    print("  run_agent_in_sim.py — Claude-driven closed-loop pick-and-place")
    print(f"  Model         : {args_cli.model}")
    if world_coord_spots is not None:
        print(f"  Episodes      : {len(rollout_plan)}  (SYNTHETIC --world_coords spots, "
              f"warm-up/gripper-calib borrowed from real ep {args_cli.warmup_episode} "
              f"of {args_cli.real_repo_id})")
        for _i, (_cwx, _cwy, _kwx, _kwy) in enumerate(world_coord_spots):
            print(f"    spot {_i}: cyl=({_cwx:+.4f},{_cwy:.4f})m  cup=({_kwx:+.4f},{_kwy:.4f})m")
    else:
        print(f"  Episodes      : {len(rollout_plan)}  (REAL episode indices: {rollout_plan})")
    print(f"  Max stages/ep : {args_cli.max_stages}   Max steps/ep: {args_cli.max_steps}")
    print(f"  Success tol   : {args_cli.success_xy_tol * 100:.1f} cm")
    print("=" * 70)

    print("\n[SIM] Initialising Isaac Lab …")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=None, use_fabric=True)
    env = gym.make(args_cli.task, cfg=env_cfg)
    cameras = {
        obj.replace("camera_", ""): {
            "height": getattr(env.unwrapped.scene.cfg, obj).height,
            "width":  getattr(env.unwrapped.scene.cfg, obj).width,
        }
        for obj in env.unwrapped.scene.keys() if obj.startswith("camera_")
    }
    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device, port="dummy", id="agent",
        cameras=cameras, fps=FPS, kind="follower",
    )
    robot_iface.init_device()

    obs, _ = env.reset()
    for _ in range(10):
        simulation_app.update()

    # Camera viewport / mat texture / robot recolor — same cosmetic setup as
    # run_policy_in_sim.py, best-effort/non-fatal, so debug images look the same.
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
                print(f"[CAM] Viewport setup failed (continuing): {_vp_e}")
    except Exception as _cam_e:
        print(f"[CAM] USD camera setup failed (continuing): {_cam_e}")

    try:
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _tex_path   = os.path.join(_script_dir, "graphpaper_mat.png")
        sys.path.insert(0, _script_dir)
        from apply_graphpaper_texture import apply_graphpaper_texture as _apply_tex
        import omni.usd as _omni_usd_tex
        _apply_tex(_omni_usd_tex.get_context().get_stage(), texture_path=_tex_path)
        simulation_app.update()
    except Exception as _tex_e:
        print(f"[SIM] apply_graphpaper_texture failed (continuing): {_tex_e}")

    try:
        import omni.usd as _omni_usd_rc
        from apply_robot_recolor import apply_robot_recolor as _apply_recolor
        if _apply_recolor(_omni_usd_rc.get_context().get_stage()):
            simulation_app.update()
    except Exception as _rc_e:
        print(f"[SIM] Robot recolour failed (continuing): {_rc_e}")

    from omni.timeline import get_timeline_interface
    get_timeline_interface().play()

    robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx = setup_ik(env)

    results = []
    for ep, real_ep_idx in enumerate(rollout_plan):
        if world_coord_spots is not None:
            print(f"\n[EPISODE {ep}] Resetting … (start position ← WORLD COORDS spot {real_ep_idx}, "
                  f"warm-up/gripper-calib ← real episode {args_cli.warmup_episode})")
        else:
            print(f"\n[EPISODE {ep}] Resetting … (start position ← REAL episode {real_ep_idx})")
        # In --world_coords mode, real_ep_idx is actually a synthetic spot
        # index (0..N-1), not a real LeRobot episode index — it has no
        # recorded actions/gripper data of its own. _warmup_src_idx is the
        # REAL episode index to borrow for warm-up replay + gripper
        # calibration in that case (args_cli.warmup_episode, same source
        # for both, every synthetic episode); in normal mode it's just
        # real_ep_idx, unchanged.
        _warmup_src_idx = args_cli.warmup_episode if world_coord_spots is not None else real_ep_idx
        obs, _ = env.reset()
        for _ in range(20):
            simulation_app.update()
        clear_reset_buf(env)

        # Ted's 2026-12-15 20:55 screenshot shows the gripper hanging roughly
        # VERTICAL at the end of an episode — he confirms every real teleop/
        # policy run in this project has ALWAYS kept the gripper HORIZONTAL,
        # contradicting this script's own documented assumption (see WRIST
        # ORIENTATION above) that reset gives "pointing straight down." Since
        # hold_quat_w (captured in run_agent_episode, right after warm-up
        # below) is just whatever orientation the arm happens to have at that
        # point, the question is WHERE the bad orientation first appears: is
        # the raw post-reset pose already wrong, or does the warm-up replay
        # (real recorded actions run through robot_iface.get_mapped_actions_
        # vectorized) introduce it? Every substep trace so far also shows
        # Pitch pinned at (or just past) its -1.745rad hard lower limit from
        # the very first substep of the episode's first move, and a
        # constant near-singular manipulability (~0.001) all episode — both
        # consistent with Pitch being stuck, not just orientation being
        # "uncorrected." Printing the full joint vector here (before
        # detection/warm-up) isolates whether reset ALONE already pins
        # Pitch, or whether warm-up (and therefore the real-to-sim action
        # mapping) does it.
        print(f"[POSE-DEBUG] joint_pos right after bare reset+settle (before detect/warmup): "
              f"{robot.data.joint_pos[0].tolist()}  (order: {robot.joint_names})")

        # 2026-12-17 (Ted's theory): a FAILED prior episode often leaves the arm
        # at some wild, far-flung, heavily-tilted configuration (chasing a
        # pushed cylinder to the edge of reach, or an IK/singularity blowout —
        # see the ep000/ep003 end states this run: 155-165deg and 82.8deg
        # tilt respectively). Ted's hypothesis: when the NEXT episode's
        # cylinder gets placed, the still-settling/still-nearby arm knocks it
        # away before the agent ever sees a clean frame — exactly what
        # happened between this run's real ep 3 (ended max_stages, cylinder
        # pushed to the far edge, arm at 82.8deg tilt) and real ep 8 (agent
        # searched 8 stages across many viewpoints and never found a green
        # cylinder anywhere, eventually guessing and giving up). _placement_ok
        # and the actual-vs-intended position readback right below this block
        # exist to measure that directly instead of guessing further.
        _placement_ok = False
        try:
            if world_coord_spots is not None:
                # Synthetic spot — already-corrected real-world coords given
                # straight on the CLI, no video detection involved at all.
                _det_wx, _det_wy, _det_cup_wx, _det_cup_wy = world_coord_spots[real_ep_idx]
            else:
                _det_wx, _det_wy, _det_cup_wx, _det_cup_wy = detect_cylinder_in_real(real_root, real_ep_idx)
            place_cylinder_at_coords(env, _det_wx, _det_wy)
            if _det_cup_wx is not None:
                place_cup_at_coords(env, _det_cup_wx, _det_cup_wy)
            env.unwrapped.sim.step(render=False)
            place_cylinder_at_coords(env, _det_wx, _det_wy)
            if _det_cup_wx is not None:
                place_cup_at_coords(env, _det_cup_wx, _det_cup_wy)
            for _ in range(5):
                simulation_app.update()
            _placement_ok = True
        except Exception as _det_e:
            _src_label = f"world-coords spot {real_ep_idx}" if world_coord_spots is not None else f"real ep {real_ep_idx}"
            print(f"[DETECT] Ep {ep} ({_src_label}): detection/placement failed ({_det_e}) "
                  f"— falling back to env's default randomized reset position")

        # 2026-12-17 (Ted's theory, continued): read back where the cylinder
        # ACTUALLY ended up (oracle, scoring-only — never shown to the agent)
        # right after the placement sequence above finishes, and compare it
        # to where we just told it to go. If something (most likely the
        # robot's own body, still nearby from last episode's reset) displaced
        # it during that brief window, this drift number will show it in cm
        # — directly, instead of inferring it from the agent failing to find
        # the cylinder several stages later.
        if _placement_ok:
            try:
                _actual_cyl_pos = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
                _intended_ix, _intended_iy = real_world_to_isaac(_det_wx, _det_wy)
                _placement_drift_cm = float((
                    (float(_actual_cyl_pos[0]) - _intended_ix) ** 2
                    + (float(_actual_cyl_pos[1]) - _intended_iy) ** 2
                ) ** 0.5) * 100
                print(f"  [RESET-PLACEMENT-CHECK] ep{real_ep_idx:03d}: cylinder was told to go to "
                      f"isaac-frame ({_intended_ix:+.4f},{_intended_iy:+.4f}) but now actually sits at "
                      f"({float(_actual_cyl_pos[0]):+.4f},{float(_actual_cyl_pos[1]):+.4f},"
                      f"{float(_actual_cyl_pos[2]):+.4f}) — drift {_placement_drift_cm:.2f}cm since "
                      f"placement. Anything over ~1cm here means it got knocked during reset, before "
                      f"the agent's first frame — the more surprising the number, the more that points "
                      f"at whatever episode ran immediately before this one.")
            except Exception as _drift_e:
                print(f"  [RESET-PLACEMENT-CHECK] failed to read back cylinder position ({_drift_e})")

        # Calibration self-check for the new locate_object pixel->world math: project
        # the TRUE (oracle) cylinder position forward into pixel space, then back-project
        # that exact pixel and see if we recover the same world position. This never
        # touches what the agent sees — it's purely to catch a wrong camera convention
        # (see _get_camera_geometry) before trusting locate_object's answers all episode.
        _chk_u = _chk_v = None
        try:
            _true_cyl = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
            _chk_u, _chk_v = world_to_pixel(env, _true_cyl.tolist())
            _chk_x, _chk_y = pixel_to_world_xy(env, _chk_u, _chk_v, float(_true_cyl[2]))
            _chk_err_cm = float(((_chk_x - float(_true_cyl[0])) ** 2
                                  + (_chk_y - float(_true_cyl[1])) ** 2) ** 0.5) * 100
            print(f"[CAMERA-GEOM] calibration self-check: true cylinder world pos projects to "
                  f"pixel ({_chk_u:.1f},{_chk_v:.1f}); back-projecting that pixel recovers world "
                  f"({_chk_x:+.4f},{_chk_y:+.4f}) vs true ({float(_true_cyl[0]):+.4f},"
                  f"{float(_true_cyl[1]):+.4f}) — round-trip error {_chk_err_cm:.2f}cm "
                  f"({'OK' if _chk_err_cm < 1.0 else 'CHECK CAMERA CONVENTION — see _get_camera_geometry'})")
        except Exception as _geom_e:
            print(f"[CAMERA-GEOM] self-check failed ({_geom_e}) — locate_object will likely also "
                  f"fail; this usually means an attribute name in _get_camera_geometry doesn't "
                  f"match this Isaac Lab build's Camera sensor API.")

        # Separate try/except: an image-SAVE failure here must never be
        # reported as "self-check failed" (which blames the camera geometry
        # math) — those are different failure modes and conflating them cost
        # a round of confusion already (see run_agent_in_sim.py history).
        if _chk_u is not None:
            try:
                _chk_frame = save_sim_frame(env, None)
                if _chk_frame is not None:
                    _chk_path = os.path.join(OUT_DIR, f"camera_calib_check_run{RUN_ID}_ep{real_ep_idx:03d}.png")
                    save_marked_frame(_chk_frame, _chk_u, _chk_v, _chk_path,
                                       label="computed=true cylinder")
                    print(f"[CAMERA-GEOM] marked calibration image saved to {_chk_path} — "
                          f"look at it: does the crosshair sit on the cylinder?")
            except Exception as _img_e:
                print(f"[CAMERA-GEOM] FAILED to save marked calibration image ({_img_e})")

        if args_cli.skip_frames > 0:
            try:
                _warmup_actions = load_real_episode_actions(real_root, _warmup_src_idx, args_cli.skip_frames)
                _first_real_action = _last_real_action = _last_sim_action = None
                _all_joint_limits = robot.data.joint_pos_limits[0]  # (6, 2) = [lower, upper]
                _clip_counts = [0] * 6
                _warmup_real_actions_all = []  # 2026-12-16: every frame's real_action, see TED-Q below
                for _wa in _warmup_actions:
                    _real_action_t = torch.tensor(_wa, dtype=torch.float32, device=env.unwrapped.device)
                    _warmup_real_actions_all.append(_wa)
                    if _first_real_action is None:
                        _first_real_action = _real_action_t
                    _sim_action_t = robot_iface.get_mapped_actions_vectorized(_real_action_t)
                    _last_real_action, _last_sim_action = _real_action_t, _sim_action_t
                    for _j in range(6):
                        if (_sim_action_t[_j] < _all_joint_limits[_j, 0]
                                or _sim_action_t[_j] > _all_joint_limits[_j, 1]):
                            _clip_counts[_j] += 1
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        env.step(_sim_action_t.unsqueeze(0))
                    simulation_app.update()
                    env.unwrapped.sim.render()
                # Same investigation as the [POSE-DEBUG] print above, other end
                # of the warm-up: if joint_pos here ALREADY shows Pitch pinned
                # at/past its -1.745rad limit but the bare-reset print above
                # did NOT, the warm-up replay (specifically the real-to-sim
                # action mapping for Pitch) is where the bad orientation gets
                # introduced, not the environment's own reset.
                if _last_real_action is not None:
                    print(f"[POSE-DEBUG] last warm-up frame: real_action={_last_real_action.tolist()}  "
                          f"sim_mapped_action={_last_sim_action.tolist()}  (order: {robot.joint_names})")
                # 2026-12-16 (Ted's question: "is the arm at rest for the first
                # ~0.5s of every episode?"): first-vs-last isn't enough to answer
                # that (a frame could wander out and back without us seeing it),
                # so print the per-joint SPAN (max-min) across EVERY recorded
                # warm-up frame's real_action, not just the endpoints. A span
                # near 0 on a joint means it never commanded that joint to move
                # at all during this whole window — i.e. the replayed "warm-up"
                # is really just holding a static recorded starting pose, not
                # executing any real motion. A large span means real recorded
                # motion happens inside this window and the final pose is a
                # consequence of that, not just wherever frame 0 already was.
                if _first_real_action is not None and len(_warmup_real_actions_all) > 1:
                    _wa_arr = np.array(_warmup_real_actions_all, dtype=np.float64)  # (n_frames, 6)
                    _wa_span = _wa_arr.max(axis=0) - _wa_arr.min(axis=0)
                    print(f"[POSE-DEBUG] warm-up real_action per-joint SPAN across all "
                          f"{len(_warmup_real_actions_all)} frame(s) (max-min, REAL units same as "
                          f"real_action above): {_wa_span.tolist()}  (order: {robot.joint_names[:6]}) — "
                          f"near-zero on a joint means it never moved during warm-up (static start "
                          f"pose, not real recorded motion); frame 0 vs last: "
                          f"{_first_real_action.tolist()} -> {_last_real_action.tolist()}")
                print(f"[POSE-DEBUG] joint_pos right after warm-up ({len(_warmup_actions)} frames replayed): "
                      f"{robot.data.joint_pos[0].tolist()}  (order: {robot.joint_names})")
                # 2026-12-17 (Ted's ep001 photo + corrected theory): the
                # [RESET-PLACEMENT-CHECK] above only proves the cylinder was
                # placed correctly BEFORE this warm-up loop ran — it says
                # nothing about what the warm-up loop itself did to it. And
                # this loop is not a no-op even when the per-joint action
                # SPAN above reads ~0: span 0 only means the warm-up's
                # TARGET pose didn't change frame to frame, not that the
                # robot didn't move — every one of these 30 frames is a real
                # env.step() (two lines up), and the robot starts warm-up at
                # the bare canonical reset pose (the [POSE-DEBUG] print
                # before placement, identical every episode) and ends it at
                # this episode's own recorded starting pose, often a large
                # joint-space swing (compare that bare-reset print to the
                # joint_pos line right above this comment). So the arm
                # genuinely sweeps through physical space during warm-up,
                # AFTER the cylinder is already sitting at its placed
                # position — if that sweep passes through where the cylinder
                # is, THIS is the window that knocks it, invisibly to the
                # placement check. Measuring the same way, after warm-up
                # instead of before it, checks that directly.
                if _placement_ok:
                    try:
                        _post_warmup_cyl_pos = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
                        _wu_intended_ix, _wu_intended_iy = real_world_to_isaac(_det_wx, _det_wy)
                        _warmup_drift_cm = float((
                            (float(_post_warmup_cyl_pos[0]) - _wu_intended_ix) ** 2
                            + (float(_post_warmup_cyl_pos[1]) - _wu_intended_iy) ** 2
                        ) ** 0.5) * 100
                        print(f"  [WARMUP-DISPLACEMENT-CHECK] ep{real_ep_idx:03d}: cylinder sat at "
                              f"isaac-frame ({_wu_intended_ix:+.4f},{_wu_intended_iy:+.4f}) right after "
                              f"placement; after the {len(_warmup_actions)}-frame warm-up replay it's now "
                              f"at ({float(_post_warmup_cyl_pos[0]):+.4f},{float(_post_warmup_cyl_pos[1]):+.4f},"
                              f"{float(_post_warmup_cyl_pos[2]):+.4f}) — drift {_warmup_drift_cm:.2f}cm "
                              f"DURING warm-up (this is on top of, and separate from, the "
                              f"[RESET-PLACEMENT-CHECK] drift above). Anything over ~1cm here means the "
                              f"warm-up replay's arm sweep is what's knocking the cylinder, not the "
                              f"reset/placement sequence before it.")
                    except Exception as _wu_drift_e:
                        print(f"  [WARMUP-DISPLACEMENT-CHECK] failed to read back cylinder position "
                              f"({_wu_drift_e})")
                # Direct confirmation/quantification of the 2026-12-15 21:04 finding:
                # a real-recorded action commanding a joint beyond this sim's
                # configured joint_pos_limits gets silently clamped by the
                # simulator every time it happens, not just on the last frame.
                # This is the actual root cause of the constant near-singular
                # manipulability and the drift-toward-vertical seen in every
                # run so far, NOT an IK/orientation-math bug.
                for _j in range(6):
                    if _clip_counts[_j] > 0:
                        print(f"[WARMUP-CLIP] joint '{robot.joint_names[_j]}': {_clip_counts[_j]}/"
                              f"{len(_warmup_actions)} warm-up frame(s) commanded a value outside this "
                              f"sim's configured limits [{float(_all_joint_limits[_j,0]):.3f}, "
                              f"{float(_all_joint_limits[_j,1]):.3f}]rad and got silently clamped by "
                              f"the simulator — the real recorded demonstration for this episode asks "
                              f"for more range than this sim joint allows.")
            except Exception as _wu_e:
                print(f"[WARMUP] failed ({_wu_e}) — agent starts from raw post-reset pose")

        try:
            gripper_open_val, gripper_closed_val = resolve_gripper_setpoints(
                real_root, _warmup_src_idx, robot_iface, env.unwrapped.device
            )
        except Exception as _grip_e:
            print(f"[GRIPPER] Calibration failed ({_grip_e}) — falling back to this episode's "
                  f"post-warmup joint value for both OPEN and CLOSED (gripper control will be a no-op "
                  f"until this is fixed)")
            _fallback = float(robot.data.joint_pos[0, robot.find_joints([GRIPPER_JOINT_NAME])[0][0]])
            gripper_open_val, gripper_closed_val = _fallback, _fallback

        result = run_agent_episode(
            env, robot, ik, ee_body_idx, arm_joint_ids, gripper_joint_idx,
            gripper_open_val, gripper_closed_val,
            args_cli.max_stages, args_cli.max_steps, args_cli.stage_max_substeps,
            args_cli.pos_tol_cm / 100.0, args_cli.move_clamp_cm / 100.0, real_ep_idx,
        )
        results.append(result)
        print(f"  [EP {ep}] end_reason={result['end_reason']}  success={result['success']}  "
              f"stages={result['stages']}  steps={result['steps']}  "
              f"final_dist={result['final_dist_cm']:.1f}cm" if result['final_dist_cm'] is not None else
              f"  [EP {ep}] end_reason={result['end_reason']}  success={result['success']}")

    n_success = sum(r["success"] for r in results)
    print("\n" + "=" * 70)
    print("  AGENT ROLLOUT SUMMARY")
    print(f"  {n_success}/{len(results)} episode(s) succeeded "
          f"(cylinder within {args_cli.success_xy_tol * 100:.0f}cm of target)")
    for r in results:
        status = "SUCCESS" if r["success"] else "fail"
        dist_str = f"{r['final_dist_cm']:.1f}cm" if r["final_dist_cm"] is not None else "n/a"
        print(f"    ep{r['episode']:02d} (real ep {r['real_episode']:02d}): {status:7s}  "
              f"end={r['end_reason']:12s}  stages={r['stages']:2d}  steps={r['steps']:4d}  "
              f"final_dist={dist_str}")
    print("=" * 70)
    print("\n  Compare these numbers directly against run_policy_in_sim.py's own summary")
    print("  (same REAL episode indices, same success_xy_tol) to see which approach wins.")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()