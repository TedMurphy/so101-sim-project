"""run_policy_in_sim.py — Closed-loop ACT policy rollout in Isaac Lab.

Loads a trained LeRobot policy (ACT, by default) and runs it in CLOSED LOOP
against the Lerobot-So101-Teleop-Cylinder-To-Target Isaac Lab env: each step,
reads the current camera image + live joint state from the sim, asks the
policy what to do, and applies its predicted action — as opposed to
replay_episodes.py / record_sim_episodes.py, which play back a FIXED,
pre-recorded action sequence regardless of what's currently happening.

Cylinder/cup start position: for each rollout episode, this detects the
starting cylinder/cup position from frame 0 of a REAL episode's overhead
video (detect_cylinder_in_real()) and places both objects at that exact sim
coordinate (place_cylinder_at_coords()/place_cup_at_coords()) — the same
REAL→Isaac calibration pipeline record_sim_episodes.py uses — rather than
the env's own randomized reset event. Use --real_repo_id to pick which REAL
dataset to pull starting positions from, and --episodes to pick which
episode(s) of it (default: cycle through all of them, --num_episodes times).
If detection/placement fails for an episode, it falls back to the env's
default randomized reset.

--no_objects: skip the detection/placement step above entirely and instead
hide + physically relocate both the cylinder and the target cup far out of
the scene, so the policy runs against JUST the robot arm, with no cylinder
or cup rendered or present to collide with. Use this together with a
background mat texture that already shows a cylinder/cup baked into the
image (e.g. a perspective-warped composite of a real overhead photo) to
isolate whether the sim robot arm's own visual fidelity is a bottleneck,
independent of cylinder/cup placement or appearance. Success/distance
checks are meaningless in this mode (there's no real cylinder to measure
against) and are skipped — every episode runs for the full --max_steps and
is reported with final distance "n/a".

Warm-up (pose matching): the sim robot's own reset pose is extended/
default, but every REAL (and REAL-derived SIM) training episode actually
started from a contracted "ready" pose — record_sim_episodes.py trims
exactly SKIP_FRAMES (default 30 = 1s at 30fps) off the front of each
training episode for this reason, so the policy never saw the extended-pose
transient. To match that at inference time, this replays each rollout
episode's REAL episode's own first --skip_frames actions (physics steps,
nothing evaluated) before handing control to the policy. Set --skip_frames 0
to disable and start the policy immediately from the raw post-reset pose.

Success / episode end: this does its OWN geometric check (cylinder/target XY
distance) rather than trusting the env's terminated/truncated flags, since
I haven't verified what those actually signal for this env. The first time
the cylinder comes within --success_xy_tol of the target, the episode is
marked a success — but instead of ending right there, the policy keeps
running for --post_success_steps more sim steps (default 60 = 2s at 30fps)
so you can actually watch what the arm does next (release, retract, settle)
rather than cutting the episode the instant the drop happens. Pass
--post_success_steps 0 to go back to ending immediately on success. (This
whole success check is skipped in --no_objects mode — see above.)

Debug images: unless --no_debug_images is passed, each episode saves plain
(unannotated) snapshots to ~/so101-sim-project/ —
debug_real_ep{N}_frame0.png (the REAL overhead video frame the cylinder/cup
coordinates for this episode were detected from), debug_sim_ep{N}_preskip.png
(SIM, right after placement, before warm-up), debug_sim_ep{N}_step000.png
(SIM, the actual first frame the policy acts on, post warm-up),
debug_sim_ep{N}_step005.png (SIM, after 5 policy actions — for comparing
against replay_episodes.py's own debug_sim_ep{N}_step005.png),
debug_sim_ep{N}_step020.png / _step040.png / _step045.png / _step050.png /
_step055.png / _step060.png / _step080.png / _step100.png / _step200.png /
_step300.png (SIM, after 20/40/45/50/55/60/80/100/200/300 policy actions —
the 20/40/60/80 checkpoints added 2026-11-19 right after the 100/200/300
ones to bisect the step005-to-step100 window once that window was shown to
be where two runs of the same episode actually fork; the 45/50/55
checkpoints added immediately after that, once the fork was narrowed
further to the step040-to-step060 window, to pin down the exact step the
two runs' commanded arm pose first splits; each is only saved if the
episode is still running at that step), and, on a successful episode,
debug_sim_ep{N}_postsuccess.png (SIM, at the end of the post-success
observation window described above).

Usage:
    ./isaaclab.sh -p run_policy_in_sim.py \\
        --policy_path ~/lerobot/outputs/train/local_act_AnchoredCamera_Final_20261028_sim/checkpoints/last/pretrained_model \\
        --num_episodes 5

    (or point --policy_path at the Hub repo id instead of a local dir:
     --policy_path Screener2/act_AnchoredCamera_Final_20261028_sim)

    --policy_path     REQUIRED. Local dir (must contain config.json +
                      model.safetensors) or a Hugging Face Hub repo id.
    --num_episodes    How many rollout episodes to run (default 5). Ignored
                      if --episodes is set.
    --max_steps       Max sim steps per episode before calling it a timeout
                      (default 450 = 15s at 30fps; your recorded episodes
                      ranged roughly 350-700 frames, so adjust if needed).
    --task_text       Natural-language task string passed to the policy.
                      Defaults to "Pick cylinder to target" — matches
                      record_sim_episodes.py's write_tasks_parquet() default.
                      Change this if your dataset's meta/tasks.parquet says
                      something else.
    --success_xy_tol  Cylinder-to-target XY distance (meters) counted as a
                      success (default 0.04 = 4cm — tune to your cylinder/
                      cup size). Ignored in --no_objects mode.
    --post_success_steps  After the cylinder first comes within
                      --success_xy_tol of the target, keep running the
                      policy for this many more sim steps (default 60 = 2s
                      at 30fps) before ending the episode, so you can watch
                      what the arm does next instead of cutting the episode
                      the instant the drop happens. Set to 0 to restore
                      the old behavior of stopping immediately on success.
                      Ignored in --no_objects mode (success is never
                      detected there).
    --real_repo_id    REAL dataset to pull starting cylinder/cup positions
                      from (default "Screener2/AnchoredCamera_Final_20261028_141938").
                      Must stay in sync with whatever dataset your policy was
                      actually trained on. Ignored in --no_objects mode.
    --episodes        Which REAL episode(s) to use as rollout starting
                      positions, as a comma list (e.g. "0,3,7") or "all".
                      Each listed index is run exactly once, in the order
                      given — overrides --num_episodes. Leave unset to cycle
                      through REAL episodes starting at index 0,
                      --num_episodes times.
    --skip_frames     Warm-up window (see above), in sim frames at 30fps
                      (default 30 = 1s). Set to 0 to disable.
    --no_debug_images Skip saving the debug_real_ep{N}_frame0.png /
                      debug_sim_ep{N}_preskip/step000/step005/postsuccess.png
                      snapshots each episode.
    --no_objects      Skip cylinder/cup detection+placement and instead hide
                      + relocate both objects far out of the scene, so the
                      policy runs against just the robot arm (no cylinder/cup
                      rendered or physically present). Use with a background
                      texture that already shows a cylinder/cup baked into
                      the image, to isolate the robot arm's own visual
                      fidelity as a variable. Disables the success/distance
                      check (there's nothing real to measure) — every
                      episode runs the full --max_steps and is reported
                      with final distance "n/a".
    --device          Compute device for the Isaac Lab simulation itself
                      (PhysX physics + camera rendering) — e.g. "cpu", "cuda",
                      "cuda:0". The policy's own observation/action tensors
                      live on this same device too, since robot_iface is
                      constructed with device=env.unwrapped.device. Defaults
                      to "cpu", matching every prior invocation of this
                      script (this was previously hardcoded with no override
                      available). Pass --device cuda to run on GPU instead —
                      this matters most with --temporal_ensemble_coeff set,
                      since that mode re-runs the policy's full forward pass
                      every single control step instead of once per
                      n_action_steps, and doing that on CPU is the main
                      reason that mode has been slow so far.
    --headless        Suppress the viewport window.
    --n_action_steps  Override the policy's own n_action_steps (how many of
                      its predicted chunk_size-long action sequence actually
                      get queued up and executed open-loop before the model
                      is re-queried with a fresh observation) without
                      retraining. Lower values — even 1, for fully
                      closed-loop re-inference every control step — make the
                      policy re-check reality more often instead of riding
                      out a long committed block of actions decided from a
                      single, possibly-ambiguous observation (a leading
                      suspect for premature "grasp done, move to target"
                      transitions). Leave unset to use whatever
                      n_action_steps the checkpoint itself was saved with.
                      Ignored (with a printed warning) if the checkpoint has
                      temporal ensembling enabled, since LeRobot's ACTConfig
                      already forces n_action_steps=1 in that mode.
    --temporal_ensemble_coeff
                      Enable LeRobot's ACT temporal ensembling at inference
                      time: constructs an ACTTemporalEnsembler with this
                      coefficient and attaches it to the loaded policy, all
                      without retraining. Instead of hard-swapping to an
                      independent freshly-predicted action chunk every
                      n_action_steps (the mechanism behind the periodic
                      "spaz" seen at each re-inference boundary, regardless
                      of the n_action_steps value chosen), the policy is
                      queried every single step and its output is blended
                      with the still-decaying tail of previous predictions
                      via exponential weighting — removing the hard seam
                      entirely. Forces n_action_steps=1 (required by
                      LeRobot whenever ensembling is active), overriding any
                      --n_action_steps value also passed. A commonly-used
                      starting value is 0.01. Leave unset to use the
                      checkpoint's own ensembling setting.
"""

import argparse
import sys
import warnings

from isaaclab.app import AppLauncher

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Run a trained policy in closed loop in Isaac Lab.")
parser.add_argument("--task",            type=str, default="Lerobot-So101-Teleop-Cylinder-To-Target")
parser.add_argument("--policy_path",     type=str, required=True)
parser.add_argument("--num_episodes",    type=int, default=5)
parser.add_argument("--max_steps",       type=int, default=450)
parser.add_argument("--task_text",       type=str, default="Pick cylinder to target")
parser.add_argument("--success_xy_tol",  type=float, default=0.04)
parser.add_argument("--post_success_steps", type=int, default=60,
                     help="After the cylinder first comes within --success_xy_tol of "
                          "the target, keep running the policy for this many more sim "
                          "steps (default 60 = 2s at 30fps) before ending the episode, "
                          "so you can watch what the arm does next (release, retract, "
                          "etc.) instead of cutting the episode the instant the drop "
                          "happens. Set to 0 to keep the old behavior of stopping "
                          "immediately on success.")
parser.add_argument("--real_repo_id",    type=str,
                     default="Screener2/AnchoredCamera_Final_20261028_141938",
                     help="REAL dataset whose per-episode starting cylinder/cup "
                          "positions (detected from frame 0 of each episode's "
                          "overhead video) are used to place objects each rollout "
                          "episode, cycling through its episodes. Same mechanism "
                          "record_sim_episodes.py uses — must stay in sync.")
parser.add_argument("--episodes",        type=str, default="",
                     help="Which REAL episode(s) to use as rollout starting "
                          "positions, as a comma list (e.g. '0,3,7') or 'all'. "
                          "Each listed episode index is run exactly once, in the "
                          "order given — overrides --num_episodes. Leave unset "
                          "to keep the default: --num_episodes rollouts cycling "
                          "through all REAL episodes starting at index 0.")
parser.add_argument("--skip_frames",     type=int, default=30,
                     help="Before handing control to the policy, replay this "
                          "REAL episode's own first N actions (default 30 = 1s "
                          "at 30fps) so the sim arm settles from the env's "
                          "default extended reset pose into the contracted pose "
                          "real recordings actually started from — the exact "
                          "SKIP_FRAMES window record_sim_episodes.py trims out "
                          "of training data, so the policy never saw the "
                          "extended-pose transient. Set to 0 to disable and "
                          "start the policy immediately from the raw reset.")
parser.add_argument("--no_debug_images", action="store_true",
                     help="Skip saving the debug_real_ep{N}_frame0.png / "
                          "debug_sim_ep{N}_preskip/step000/step005/postsuccess.png "
                          "snapshots each episode.")
parser.add_argument("--no_objects", action="store_true",
                     help="Skip cylinder/cup detection+placement entirely and "
                          "instead hide + relocate both objects far out of the "
                          "scene, so the policy runs against just the robot arm "
                          "(no cylinder/cup rendered or physically present). "
                          "Pair with a background mat texture that already "
                          "shows a cylinder/cup baked into the image, to "
                          "isolate the robot arm's own visual fidelity as a "
                          "variable. Disables the success/distance check — "
                          "every episode runs the full --max_steps and is "
                          "reported with final distance 'n/a'.")
parser.add_argument("--n_action_steps", type=int, default=None,
                     help="Override the policy checkpoint's own n_action_steps "
                          "(the open-loop action-chunk commitment length) without "
                          "retraining — see the docstring at the top of this file. "
                          "Leave unset to use the checkpoint's own value.")
parser.add_argument("--temporal_ensemble_coeff", type=float, default=None,
                     help="Enable LeRobot's ACT temporal ensembling at inference time "
                          "(constructs an ACTTemporalEnsembler with this coefficient and "
                          "attaches it to the loaded policy) without retraining — see the "
                          "docstring at the top of this file. Forces n_action_steps=1. A "
                          "commonly-used starting value is 0.01. Leave unset to use "
                          "whatever ensembling setting the checkpoint itself was saved "
                          "with (off, for this project's checkpoints so far).")
AppLauncher.add_app_launcher_args(parser)

# Parse user flags before AppLauncher consumes sys.argv (same trick
# record_sim_episodes.py uses — AppLauncher's own parser doesn't know these
# flags, so we scrape them out of sys.argv manually first).
_policy_path    = None
_num_episodes   = 5
_max_steps      = 450
_task_text      = "Pick cylinder to target"
_success_xy_tol = 0.04
_post_success_steps = 150  # default: 5 seconds after success, 30 steps per second
_real_repo_id   = "Screener2/AnchoredCamera_Final_20261028_141938"
_episodes_arg   = ""
_skip_frames    = 30
_no_debug_images = False
_no_objects     = False
_headless       = False
_n_action_steps = None
_temporal_ensemble_coeff = None
_device         = "cpu"   # was hardcoded with no override; see --device in the docstring
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--policy_path" and _i + 1 < len(sys.argv):
        _policy_path = sys.argv[_i + 1]
    elif _a == "--num_episodes" and _i + 1 < len(sys.argv):
        _num_episodes = int(sys.argv[_i + 1])
    elif _a == "--max_steps" and _i + 1 < len(sys.argv):
        _max_steps = int(sys.argv[_i + 1])
    elif _a == "--task_text" and _i + 1 < len(sys.argv):
        _task_text = sys.argv[_i + 1]
    elif _a == "--success_xy_tol" and _i + 1 < len(sys.argv):
        _success_xy_tol = float(sys.argv[_i + 1])
    elif _a == "--post_success_steps" and _i + 1 < len(sys.argv):
        _post_success_steps = int(sys.argv[_i + 1])
    elif _a == "--real_repo_id" and _i + 1 < len(sys.argv):
        _real_repo_id = sys.argv[_i + 1]
    elif _a == "--episodes" and _i + 1 < len(sys.argv):
        _episodes_arg = sys.argv[_i + 1]
    elif _a == "--skip_frames" and _i + 1 < len(sys.argv):
        _skip_frames = int(sys.argv[_i + 1])
    elif _a == "--no_debug_images":
        _no_debug_images = True
    elif _a == "--no_objects":
        _no_objects = True
    elif _a == "--headless":
        _headless = True
    elif _a == "--n_action_steps" and _i + 1 < len(sys.argv):
        _n_action_steps = int(sys.argv[_i + 1])
    elif _a == "--temporal_ensemble_coeff" and _i + 1 < len(sys.argv):
        _temporal_ensemble_coeff = float(sys.argv[_i + 1])
    elif _a == "--device" and _i + 1 < len(sys.argv):
        _device = sys.argv[_i + 1]

if _policy_path is None:
    raise SystemExit("--policy_path is required (local checkpoint dir or HF Hub repo id)")

_kit_args = [
    "--kit_args",
    "--ext-folder /home/ted/isaac-sim/extsDeprecated "
    "--enable isaacsim.core.utils "
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
]
_launch_argv = [
    "--livestream", "2",
    "--enable_cameras",
    "--policy_path",    _policy_path,
    "--num_episodes",   str(_num_episodes),
    "--max_steps",      str(_max_steps),
    "--task_text",      _task_text,
    "--success_xy_tol", str(_success_xy_tol),
    "--post_success_steps", str(_post_success_steps),
    "--real_repo_id",   _real_repo_id,
    "--episodes",       _episodes_arg,
    "--skip_frames",    str(_skip_frames),
    "--device",         _device,
] + _kit_args
if _no_debug_images:
    _launch_argv.append("--no_debug_images")
if _no_objects:
    _launch_argv.append("--no_objects")
if _headless:
    _launch_argv.append("--headless")
if _n_action_steps is not None:
    _launch_argv += ["--n_action_steps", str(_n_action_steps)]
if _temporal_ensemble_coeff is not None:
    _launch_argv += ["--temporal_ensemble_coeff", str(_temporal_ensemble_coeff)]

args_cli = parser.parse_args(_launch_argv)
args_cli.device         = _device
args_cli.policy_path    = _policy_path
args_cli.num_episodes   = _num_episodes
args_cli.max_steps      = _max_steps
args_cli.task_text      = _task_text
args_cli.success_xy_tol = _success_xy_tol
args_cli.post_success_steps = _post_success_steps
args_cli.real_repo_id   = _real_repo_id
args_cli.episodes       = _episodes_arg
args_cli.skip_frames    = _skip_frames
args_cli.no_debug_images = _no_debug_images
args_cli.no_objects     = _no_objects
args_cli.n_action_steps = _n_action_steps
args_cli.temporal_ensemble_coeff = _temporal_ensemble_coeff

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

FPS = 30
# Observation-manager term holding live joint positions (radians) in the
# 'policy' group — same constant/assumption as the fix just added to
# record_sim_episodes.py. If your env config uses a different term name,
# update this. We print obs['policy'].keys() once at startup so you can check.
JOINT_POS_OBS_KEY = "joint_pos_obs"

# Same debug-image folder replay_episodes.py uses, so step-0/step-5 snapshots
# from a rollout land next to its debug_sim_ep{N}_step005.png for comparison.
OUT_DIR = os.path.expanduser("~/so101-sim-project")
os.makedirs(OUT_DIR, exist_ok=True)


def get_joint_pos_rad(obs: dict) -> torch.Tensor:
    pos = obs["policy"][JOINT_POS_OBS_KEY]
    if pos.ndim > 1:
        pos = pos[0]
    return pos


def check_distance(env) -> float:
    """Rough geometric success signal: XY distance between cylinder and target."""
    cyl = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
    tgt = env.unwrapped.scene["target"].data.root_pos_w[0]
    return float(torch.norm(cyl[:2] - tgt[:2]))


def get_cyl_and_target_pos(env):
    """Raw cylinder/target XYZ positions (Isaac world frame) — ground truth,
    read straight from the physics state, independent of anything rendered.
    Added 2026-11-19 alongside the per-step [STATE] console log below, to
    settle whether two runs of the same episode are actually on different
    physical trajectories by a given step or whether an apparent debug-image
    difference is just rendering noise — same console-log-diff approach that
    already proved replay_episodes.py's physics is deterministic for fixed
    actions (diff the raw numbers, no image/render comparison involved)."""
    cyl = env.unwrapped.scene["cylinder"].data.root_pos_w[0]
    tgt = env.unwrapped.scene["target"].data.root_pos_w[0]
    return cyl, tgt


def save_sim_frame(env, path_out: str):
    """Save the current overhead camera RGB frame to path_out.

    Plain snapshot — no annotations/overlays, unlike replay_episodes.py's
    annotate_and_save_sim()/_capture_and_annotate(), which draw HSV blob
    detection, an Isaac-origin marker, grid lines, and placement/cup labels
    for coordinate-calibration debugging. That calibration was already
    validated via record_sim_episodes.py; these images are just for
    checking what the policy rollout actually looks like at a given step.
    """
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


# ─────────────────────────────────────────────────────────────────────────────
# Cylinder / cup starting-position detection + placement
# Ported verbatim from record_sim_episodes.py 2026-11-13 so rollouts start from
# the SAME real-episode starting positions the policy was trained on, instead
# of the env's own randomized reset. These calibration constants (_H_REAL,
# HSV gates, offsets) MUST stay in sync with record_sim_episodes.py.
# ─────────────────────────────────────────────────────────────────────────────

_H_REAL = np.array([
    [+1.0172143528975417e-03, -1.0438413127852382e-05, +4.9999998882412910e-03],
    [+0.0000000000000000e+00, +1.0074649824954689e-03, +0.0000000000000000e+00],
    [+0.0000000000000000e+00, -3.1631727276393699e-05, +1.0000000000000000e+00],
], dtype=np.float64)

_CYL_HSV_LO = np.array(( 35,  40,  40), dtype=np.uint8)   # green cylinder
_CYL_HSV_HI = np.array(( 85, 255, 255), dtype=np.uint8)
_CUP_HSV_LO = np.array(( 15,  50,  50), dtype=np.uint8)   # yellow/orange cup
_CUP_HSV_HI = np.array(( 38, 255, 255), dtype=np.uint8)

REAL_TO_ISAAC_X_OFFSET_M = +0.32
REAL_TO_ISAAC_Y_OFFSET_M = +0.11


def pix2world_real(col: float, row: float):
    """Real-camera pixel (col, row) → world (X, Y) in metres."""
    import cv2 as _cv2_h
    pt  = np.array([[[float(col), float(row)]]], dtype=np.float32)
    out = _cv2_h.perspectiveTransform(pt, _H_REAL.astype(np.float32))
    return float(out[0, 0, 0]), float(out[0, 0, 1])


_pix2world = pix2world_real


def real_world_to_isaac(wx, wy):
    """_H_REAL world coords → Isaac world coords (Rz180 + calibration offset)."""
    return (
        float(-wx + REAL_TO_ISAAC_X_OFFSET_M),
        float( wy + REAL_TO_ISAAC_Y_OFFSET_M),
    )


def list_real_episode_indices(real_root: str) -> list[int]:
    """Sorted unique episode_index values for the REAL dataset at real_root.

    Lightweight — reads only the episode-metadata parquet, not the per-frame
    data (run_policy_in_sim.py never needs real_df beyond episode indices).
    """
    meta_pq = os.path.join(real_root, "meta", "episodes", "chunk-000", "file-000.parquet")
    df = pd.read_parquet(meta_pq)
    return sorted(df["episode_index"].unique().tolist())


def load_real_episode_actions(real_root: str, episode_idx: int, n_frames: int):
    """First n_frames 'action' rows (sorted by frame_index) for episode_idx.

    Same candidate-path / fallback-scan pattern record_sim_episodes.py and
    replay_episodes.py use to locate a REAL episode's data parquet. Used to
    replay this episode's own opening actions before handing control to the
    policy (see --skip_frames).
    """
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
    """
    Read real overhead video frame 0 for *episode_idx*, run HSV blob detection,
    apply parallax correction, and return cylinder + cup world coordinates.

    Returns (wx, wy, cup_wx, cup_wy) — cup values may be None if not found.
    Raises RuntimeError if the cylinder cannot be found.
    """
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
        _chunk_vid = os.path.join(
            real_root, "videos/observation.images.overhead/chunk-000/file-000.mp4",
        )
        if os.path.exists(_chunk_vid):
            video_path = _chunk_vid
            try:
                _meta_pq = os.path.join(
                    real_root, "meta/episodes/chunk-000/file-000.parquet"
                )
                _ep_meta = pd.read_parquet(_meta_pq)
                _row = _ep_meta[_ep_meta["episode_index"] == episode_idx]
                if not _row.empty:
                    vid_offset = float(
                        _row["videos/observation.images.overhead/from_timestamp"].iloc[0]
                    )
                    print(f"[REAL] Episode {episode_idx} start timestamp: {vid_offset:.3f}s")
                else:
                    print(f"[REAL] Warning: episode {episode_idx} not in meta parquet — using offset 0.0")
            except Exception as _te:
                print(f"[REAL] Warning: could not read episode timestamps: {_te}")

    if video_path is None:
        raise RuntimeError(f"No video found for episode {episode_idx} under {real_root}")
    print(f"[REAL] Video: {video_path}")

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
        raise RuntimeError(
            f"ffmpeg failed: ret={r.returncode} got={len(r.stdout)} expected={expected}"
        )
    frame = np.frombuffer(r.stdout, dtype=np.uint8).reshape(h, w, 3).copy()
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Debug snapshot: the exact REAL overhead frame this episode's cylinder/
    # cup coordinates were detected from (frame is already BGR — ffmpeg was
    # asked for pix_fmt bgr24 — so no color-channel swap needed before imwrite).
    if not args_cli.no_debug_images:
        cv2.imwrite(
            os.path.join(OUT_DIR, f"debug_real_ep{episode_idx:03d}_frame0.png"), frame
        )

    # ── Cylinder (green) detection ───────────────────────────────────────────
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
    px = int(M["m10"] / M["m00"])
    py = int(M["m01"] / M["m00"])
    cyl_bx, cyl_by, cyl_bw, cyl_bh = cv2.boundingRect(c)
    _dil = 4
    cyl_bx += _dil; cyl_by += _dil; cyl_bw -= 2 * _dil; cyl_bh -= 2 * _dil
    print(f"[REAL] Cylinder pixel centroid: ({px}, {py})")

    # ── Parallax correction (anchor-corner method, 1.5 cm = 14 px) ──────────
    _cyl_off_px = round(1.5 * 9.6)
    if py >= 240:
        _cyl_anchor_col, _cyl_anchor_row = cyl_bx + cyl_bw, cyl_by
        _cyl_corr_col = _cyl_anchor_col - _cyl_off_px
        _cyl_corr_row = _cyl_anchor_row + _cyl_off_px
    else:
        _cyl_anchor_col, _cyl_anchor_row = cyl_bx + cyl_bw, cyl_by + cyl_bh
        _cyl_corr_col = _cyl_anchor_col - _cyl_off_px
        _cyl_corr_row = _cyl_anchor_row - _cyl_off_px
    wx, wy = _pix2world(_cyl_corr_col, _cyl_corr_row)
    print(f"[REAL] Cylinder world: ({wx:+.4f}, {wy:.4f}) m  [parallax-corrected]")

    # ── Cup (yellow) detection in right half ─────────────────────────────────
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
                    cup_px = int(Mc["m10"] / Mc["m00"])
                    cup_py = int(Mc["m01"] / Mc["m00"])
                    cup_bx, cup_by, cup_bw, cup_bh = cv2.boundingRect(cc)
                    cup_bx += _dil; cup_by += _dil; cup_bw -= 2 * _dil; cup_bh -= 2 * _dil
                    _cup_x_off_px = round(3.0 * 9.6)  # was 4.5cm; tuned 2026-11-18
                    _cup_y_off_px = round(4.0 * 9.6)  # was 4.5cm; tuned 2026-11-18
                    if cup_py < 240:
                        _cup_anchor_col, _cup_anchor_row = cup_bx, cup_by + cup_bh
                        _cup_corr_col = _cup_anchor_col + _cup_x_off_px
                        _cup_corr_row = _cup_anchor_row - _cup_y_off_px
                    else:
                        _cup_anchor_col, _cup_anchor_row = cup_bx, cup_by
                        _cup_corr_col = _cup_anchor_col + _cup_x_off_px
                        _cup_corr_row = _cup_anchor_row + _cup_y_off_px
                    cup_wx, cup_wy = _pix2world(_cup_corr_col, _cup_corr_row)
                    print(f"[REAL] Cup world: ({cup_wx:+.4f}, {cup_wy:.4f}) m  [parallax-corrected]")
    except Exception as _cup_e:
        print(f"[REAL] Cup detection failed: {_cup_e}")

    return wx, wy, cup_wx, cup_wy


def place_cylinder_at_coords(env, wx, wy):
    """Move the SIM cylinder to real-world coords (wx, wy). PhysX + USD."""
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
        print(f"[PLACE] Cylinder → {prim_path}  Isaac=({_ix:+.4f}, {_iy:.4f}, 0.059)")
    else:
        print(f"[PLACE] WARNING: cylinder prim not found at {prim_path}")


def place_cup_at_coords(env, wx, wy):
    """Move the SIM target cup to real-world coords (wx, wy). Mirrors place_cylinder_at_coords().

    z=0.035 matches TABLE_Z. StackerCup_2.usdc's mesh origin sits at the
    cup's BASE (USD Extent confirmed minZ ≈ -0.0002, maxZ ≈ +0.0468 — a
    ~0.047m tall mesh with its origin essentially at the floor of the cup,
    not at mid-height). The old value here, 0.060, was tuned under the wrong
    assumption (by analogy with the cylinder, whose own origin IS at its
    vertical center) that the cup's origin was at mid-height too; that put
    the cup floating ~2.5cm above the mat on every placement — same bug,
    same fix as applied in replay_episodes.py's place_cup_at_coords().

    The quaternion below is also fixed to [0.0, 0.0, 0.0, 1.0] (true identity
    under the (qx,qy,qz,qw) convention write_root_link_pose_to_sim actually
    consumes) — the old [1.0, 0.0, 0.0, 0.0] was silently a 180° rotation
    about X every placement, invisible previously only because the old flat
    cup decal looked the same either way. See replay_episodes.py for the
    full writeup of both bugs.
    """
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.035)
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["target"]

    pose_t = torch.tensor([[_ix, _iy, 0.035, 0.0, 0.0, 0.0, 1.0]],
                          dtype=torch.float32, device=device)
    # (No vel_t here — see the kinematic-body note just below for why.)

    # Target ("cup") is a KINEMATIC rigid body — RigidBodyPropertiesCfg(
    # disable_gravity=True, kinematic_enabled=True) in
    # cylinder_to_target_env_cfg.py. A kinematic body's motion comes ONLY from
    # these pose writes — it has no PhysX-tracked velocity of its own to set,
    # and PxRigidDynamic::setLinearVelocity/setAngularVelocity flatly refuse to
    # run on one ("Body must be non-kinematic!", logged as a visible on-screen
    # error toast in Isaac Sim — benign, since the pose write is what actually
    # places the cup, but noisy). So every velocity write below is skipped for
    # the cup, unlike place_cylinder_at_coords() above (the cylinder is a
    # normal dynamic body, so its velocity write is real and needed there).
    physx_ok = False
    try:
        obj.write_root_link_pose_to_sim(pose_t)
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
                state[:, 3:7] = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
                # state[:, 7:] (velocity) intentionally left as whatever
                # root_state_w already held, not zeroed — same kinematic-body
                # reasoning as above; this legacy combined pose+velocity write
                # may still log the same benign warning for its velocity half.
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
        print(f"[CUP] Target → {prim_path}  Isaac=({_ix:+.4f}, {_iy:.4f}, 0.035)")
    else:
        print(f"[CUP] WARNING: target prim not found at {prim_path}")


def hide_and_relocate_object(env, obj_name: str, far_xyz=(5.0, 5.0, -5.0)):
    """Hide a scene object (the cylinder or the target cup) and move it far
    out of the robot's reach — used by --no_objects.

    Setting UsdGeom.Imageable visibility to invisible stops the object from
    RENDERING, but it's still a live PhysX rigid body sitting right where the
    env's default reset (or a leftover placement from a previous run) put
    it — the gripper could still physically bump into something it can no
    longer even see, which would corrupt the "just the arm" test. Relocating
    it far away as well removes that physical-interference risk entirely, so
    only the robot arm itself acts against whatever background image/texture
    is applied. far_xyz defaults well outside the mat/arm's workspace and
    well below the floor plane, so it can never re-enter frame even if a
    pose write is interpreted oddly by a particular PhysX backend path.

    Uses the same pose-write fallback chain and prim-path lookup pattern as
    place_cylinder_at_coords()/place_cup_at_coords() above, since this is the
    same kind of PhysX + USD operation.
    """
    from pxr import UsdGeom, Gf
    import omni.usd

    device = env.unwrapped.device
    obj    = env.unwrapped.scene[obj_name]

    pose_t = torch.tensor([[far_xyz[0], far_xyz[1], far_xyz[2], 1.0, 0.0, 0.0, 0.0]],
                          dtype=torch.float32, device=device)

    physx_ok = False
    try:
        obj.write_root_link_pose_to_sim(pose_t)
        physx_ok = True
    except Exception as _e1:
        print(f"[NO-OBJECTS] {obj_name}: write_root_link_pose_to_sim failed ({_e1})")

    if not physx_ok:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                _view = obj.root_view
            try:
                _view.set_transforms(pose_t.cpu().numpy(), indices=None)
                physx_ok = True
            except Exception:
                pos_np = pose_t[:, :3].cpu().numpy()
                rot_np = pose_t[:, 3:].cpu().numpy()
                _view.set_world_poses(positions=pos_np, orientations=rot_np, indices=None)
                physx_ok = True
        except Exception as _e2:
            print(f"[NO-OBJECTS] {obj_name}: root_view access failed ({_e2})")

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
        t_op.Set(Gf.Vec3d(*far_xyz))
        UsdGeom.Imageable(prim).MakeInvisible()
        print(f"[NO-OBJECTS] {obj_name} → hidden + relocated to {far_xyz}  ({prim_path})")
    else:
        print(f"[NO-OBJECTS] WARNING: {obj_name} prim not found at {prim_path} — "
              f"could not hide/relocate (it may still render!)")


def hide_scene_objects(env):
    """Hide + relocate both the cylinder and the target cup — see
    hide_and_relocate_object() above for why both steps are needed. Called
    once per episode (right where detection/placement would otherwise
    happen) whenever --no_objects is set. Different far_xyz per object so a
    failed pose write on one can never coincidentally land it on top of the
    other."""
    hide_and_relocate_object(env, "cylinder", far_xyz=(5.0, 5.0, -5.0))
    hide_and_relocate_object(env, "target",   far_xyz=(5.0, -5.0, -5.0))


def main():
    # ── REAL episode starting positions (cylinder/cup) ───────────────────────
    # Each rollout episode starts from the actual detected cylinder/cup
    # position of one of the REAL dataset's episodes, instead of the env's own
    # randomized reset — so the policy is evaluated under conditions matching
    # what it was trained on. (In --no_objects mode, the REAL dataset is still
    # used to pick the rollout plan / episode count and for the warm-up replay
    # below, but the detected cylinder/cup positions themselves are never
    # applied — see hide_scene_objects() instead.)
    real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args_cli.real_repo_id}")
    real_episode_indices = list_real_episode_indices(real_root)

    # --episodes selects specific REAL episode(s) to run, each exactly once,
    # in the order given (e.g. "0,3,7" or "all") — overrides --num_episodes'
    # default behavior of cycling through all REAL episodes from index 0.
    _episodes_raw = args_cli.episodes.strip()
    if _episodes_raw:
        if _episodes_raw.lower() == "all":
            rollout_plan = list(real_episode_indices)
        else:
            requested = [int(x.strip()) for x in _episodes_raw.split(",") if x.strip()]
            missing = [r for r in requested if r not in real_episode_indices]
            if missing:
                print(f"[WARN] --episodes requested {missing} not found in REAL dataset "
                      f"(available: {real_episode_indices}) — skipping those")
            rollout_plan = [r for r in requested if r in real_episode_indices]
            if not rollout_plan:
                raise SystemExit(
                    f"None of --episodes {requested} exist in the REAL dataset "
                    f"(available: {real_episode_indices})"
                )
    else:
        rollout_plan = [
            real_episode_indices[ep % len(real_episode_indices)]
            for ep in range(args_cli.num_episodes)
        ]

    print("=" * 70)
    print("  run_policy_in_sim.py — closed-loop policy rollout")
    print(f"  Task          : {args_cli.task}")
    print(f"  Policy        : {args_cli.policy_path}")
    print(f"  Episodes      : {len(rollout_plan)}  (REAL episode indices used, in order: {rollout_plan})")
    print(f"  Max steps/ep  : {args_cli.max_steps}")
    print(f"  Task text     : {args_cli.task_text!r}")
    if args_cli.no_objects:
        print(f"  --no_objects  : ENABLED — cylinder/cup will be hidden + relocated, no "
              f"success/distance check will run")
    else:
        print(f"  Success tol   : {args_cli.success_xy_tol * 100:.1f} cm")
        print(f"  Post-success  : {args_cli.post_success_steps} extra step(s)")
    print("=" * 70)
    print(f"[REAL] Dataset: {real_root}")
    print(f"[REAL] {len(real_episode_indices)} episode(s) available: {real_episode_indices}")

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
    print(f"[SIM] Cameras detected: {cameras}")

    # kind="follower" (not "leader") so the constructed robot object carries
    # camera features too — the policy's dataset schema needs both
    # observation.state AND observation.images.<cam>, and make_cfg() only
    # attaches cameras for the follower config.
    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device, port="dummy", id="eval",
        cameras=cameras, fps=FPS, kind="follower",
    )
    print("[INIT] Constructing robot interface (dummy port — no hardware connection) …")
    robot_iface.init_device()    # builds self.robot; does NOT call .connect()
    print("[INIT] Loading policy …")
    robot_iface.make_policy(args_cli.policy_path)
    print("[INIT] Policy + pre/post-processors ready.")

    # ── Action-chunk commitment override (n_action_steps / temporal ensembling) ──
    # Added 2026-12-04, per troubleshooting discussion. Confirmed directly against
    # LeRobot's own source (src/lerobot/policies/act/modeling_act.py,
    # configuration_act.py) on 2026-12-04:
    #
    #   - ACT always predicts a fixed config.chunk_size-long sequence of future
    #     actions per forward pass (ACTPolicy.predict_action_chunk()).
    #   - With temporal_ensemble_coeff left at its default (None, this
    #     checkpoint's state — see the printed [POLICY] line below),
    #     select_action() queues up exactly config.n_action_steps of those
    #     predictions and executes them open-loop; when the queue empties it
    #     calls predict_action_chunk() again for an ENTIRELY INDEPENDENT fresh
    #     chunk and just starts executing that one — nothing blends the old
    #     chunk's tail into the new chunk's head. Empirically (Ted's tests on
    #     2026-12-04) this produces a visible "spaz" / violent action right at
    #     that hand-off, at whatever interval n_action_steps is set to (seen at
    #     both n_action_steps=100 and =50); n_action_steps=1 avoids a violent
    #     spaz but can dither/stall instead, since it also strips out ACT's
    #     within-chunk temporal commitment entirely. Shorter starting distances
    #     (cylinder closer to the arm) only "work" because the whole pick
    #     finishes before the first hand-off — not because any particular
    #     n_action_steps value is actually safe.
    #   - The real fix for the hand-off seam itself is LeRobot's temporal
    #     ensembling mode: when config.temporal_ensemble_coeff is not None,
    #     select_action() instead calls predict_action_chunk() on EVERY single
    #     step and feeds the result through an ACTTemporalEnsembler, which
    #     exponentially blends each new prediction with the still-decaying
    #     tail of previous ones (weight = exp(-coeff * i) per step i within the
    #     chunk) rather than hard-swapping — this is what removes the seam.
    #     LeRobot requires n_action_steps == 1 whenever ensembling is active
    #     (validated in ACTConfig.__post_init__, which raises
    #     NotImplementedError otherwise) — but that check only runs at
    #     ACTConfig construction time, not when we mutate attributes on an
    #     already-constructed config object below, so setting both attributes
    #     directly here is safe.
    #
    # n_action_steps is read fresh out of policy.config at every
    # reset()/select_action() call, and temporal_ensemble_coeff is only
    # consulted via the same config object plus policy.temporal_ensembler
    # (which select_action() reads directly if the attribute exists) — so
    # setting these once here, before the first episode reset, is enough for
    # them to take effect for every episode this run.
    #
    # CAUTION: the import path below (lerobot.policies.act.modeling_act) is
    # current upstream LeRobot as of 2026-12-04; this project's other imports
    # (lerobot.common.control_utils) suggest an older/transitional install, so
    # a fallback to lerobot.common.policies.act.modeling_act is tried too. If
    # both fail, --temporal_ensemble_coeff is ignored with a printed warning
    # rather than crashing the run — check which path your install actually
    # uses (`python -c "import lerobot.policies.act.modeling_act"` etc.) and
    # adjust the import below if neither matches.
    _act_cfg = robot_iface.policy.config
    _chunk_size = getattr(_act_cfg, "chunk_size", None)
    _orig_n_action_steps = getattr(_act_cfg, "n_action_steps", None)
    _orig_temporal_ensemble_coeff = getattr(_act_cfg, "temporal_ensemble_coeff", None)
    print(f"[POLICY] chunk_size={_chunk_size}  n_action_steps={_orig_n_action_steps}  "
          f"temporal_ensemble_coeff={_orig_temporal_ensemble_coeff}")

    if args_cli.temporal_ensemble_coeff is not None:
        _ACTTemporalEnsembler = None
        try:
            from lerobot.policies.act.modeling_act import ACTTemporalEnsembler as _ACTTemporalEnsembler
        except ImportError:
            try:
                from lerobot.common.policies.act.modeling_act import (
                    ACTTemporalEnsembler as _ACTTemporalEnsembler,
                )
            except ImportError as _imp_e:
                print(f"[POLICY] WARNING: could not import ACTTemporalEnsembler from either "
                      f"lerobot.policies.act.modeling_act or "
                      f"lerobot.common.policies.act.modeling_act ({_imp_e}) — "
                      f"--temporal_ensemble_coeff ignored, policy settings left unchanged "
                      f"(chunk_size={_chunk_size}, n_action_steps={_orig_n_action_steps}, "
                      f"temporal_ensemble_coeff={_orig_temporal_ensemble_coeff}). Find the "
                      f"correct module path for this lerobot install and update the import "
                      f"above.")
        if _ACTTemporalEnsembler is not None:
            if args_cli.n_action_steps is not None and args_cli.n_action_steps != 1:
                print(f"[POLICY] NOTE: --n_action_steps={args_cli.n_action_steps} was also "
                      f"passed, but temporal ensembling requires n_action_steps=1 (the policy "
                      f"must be queried every step to compute the ensembled action) — forcing "
                      f"n_action_steps=1 instead.")
            robot_iface.policy.temporal_ensembler = _ACTTemporalEnsembler(
                args_cli.temporal_ensemble_coeff, _chunk_size
            )
            _act_cfg.temporal_ensemble_coeff = args_cli.temporal_ensemble_coeff
            _act_cfg.n_action_steps = 1
            print(f"[POLICY] Temporal ensembling ENABLED: temporal_ensemble_coeff "
                  f"{_orig_temporal_ensemble_coeff} → {_act_cfg.temporal_ensemble_coeff}, "
                  f"n_action_steps {_orig_n_action_steps} → 1 (takes effect on the next "
                  f"policy.reset(), called once per episode below). select_action() will now "
                  f"blend every step's freshly predicted chunk with the decaying tail of "
                  f"prior predictions instead of hard-swapping to an independent new chunk "
                  f"every n_action_steps — this is what should remove the periodic 'spaz' at "
                  f"each re-inference boundary.")
    elif args_cli.n_action_steps is not None:
        if _orig_temporal_ensemble_coeff is not None:
            print(f"[POLICY] WARNING: --n_action_steps={args_cli.n_action_steps} requested, "
                  f"but this checkpoint has temporal_ensemble_coeff="
                  f"{_orig_temporal_ensemble_coeff} (temporal ensembling enabled) — "
                  f"n_action_steps is already forced to 1 internally in this mode, "
                  f"so the override is skipped. Use --temporal_ensemble_coeff instead if "
                  f"you want to change the ensembling blend itself.")
        elif _chunk_size is not None and not (1 <= args_cli.n_action_steps <= _chunk_size):
            print(f"[POLICY] WARNING: --n_action_steps={args_cli.n_action_steps} is outside "
                  f"1..chunk_size ({_chunk_size}) — leaving n_action_steps unchanged "
                  f"({_orig_n_action_steps})")
        else:
            _act_cfg.n_action_steps = args_cli.n_action_steps
            print(f"[POLICY] n_action_steps overridden: {_orig_n_action_steps} → "
                  f"{_act_cfg.n_action_steps} (takes effect on the next policy.reset(), "
                  f"called once per episode below)")

    obs, _ = env.reset()
    for _ in range(10):
        simulation_app.update()

    # ── Cosmetic setup — camera pose / mat texture / robot recolor ───────────
    # Copied from record_sim_episodes.py so the viewport looks the same as
    # when you were recording. All best-effort / non-fatal.
    try:
        import omni.usd
        import omni.kit.viewport.utility as _vp_util
        from pxr import UsdGeom, Gf, Sdf
        stage = omni.usd.get_context().get_stage()
        _CAM_PATH = "/World/envs/env_0/CameraOverhead"

        # Remove stray debug cameras, same as replay_episodes.py's
        # configure_overhead_camera() — harmless if they don't exist.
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
            print(f"[CAM] USD camera prim set at {_CAM_PATH}")

            # ── This is the part run_policy_in_sim.py was missing ─────────────
            # Positioning the CameraOverhead prim above does nothing to what the
            # VIEWPORT actually renders through — it was still showing whatever
            # camera (e.g. the default perspective cam) was already active.
            # configure_overhead_camera() in replay_episodes.py explicitly
            # points the active viewport at CameraOverhead and matches its
            # texture resolution; port that here so the viewport you're
            # watching actually looks the same as replay_episodes.py's.
            try:
                _vp = _vp_util.get_active_viewport()
                _vp.camera_path = _CAM_PATH
                try:
                    _vp.set_texture_resolution((640, 480))
                    print("[CAM] Viewport texture resolution → 640×480")
                except Exception as _res_e:
                    print(f"[CAM] set_texture_resolution failed: {_res_e}")
                print("[CAM] Viewport → CameraOverhead")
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
        print(f"[SIM] Graphpaper mat texture applied from {_tex_path}")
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

    # ── Disable shadows cast by side_light ────────────────────────────────────
    # Added 2026-12-04: side_light (the DistantLight in cylinder_to_target_env_cfg.py
    # giving the cylinder its light-sides/dark-top look) was also casting a
    # visible shadow from the robot arm onto the cylinder — something the REAL
    # dataset doesn't show, and Ted suspected it was throwing off the ACT
    # policy's aim. Ted found the fix empirically in the Isaac Sim GUI:
    # selecting the light and unchecking "Shadow Link Include Root" (Property
    # panel → Light → Shadow Link) removes every shadow that light casts,
    # instantly, while its direct illumination (the effect we actually want)
    # is completely untouched — Light Link stays on, only Shadow Link is
    # emptied. This reproduces that exact toggle in code via Usd.CollectionAPI,
    # applied to the "shadowLink" collection UsdLux defines on light prims.
    try:
        from pxr import Usd as _Usd_shadow
        _side_light_path = "/World/envs/env_0/SideLight"
        _side_light_prim = stage.GetPrimAtPath(_side_light_path)
        if _side_light_prim.IsValid():
            _shadow_link = _Usd_shadow.CollectionAPI.Apply(_side_light_prim, "shadowLink")
            _shadow_link.CreateIncludeRootAttr().Set(False)
            print(f"[SHADOW] Disabled shadow casting for {_side_light_path} "
                  f"(shadowLink includeRoot=False)")
        else:
            print(f"[SHADOW] WARNING: no prim at {_side_light_path} — side_light shadows left on")
    except Exception as _shadow_e:
        print(f"[SHADOW] Disabling side_light shadows failed (continuing): {_shadow_e}")

    from omni.timeline import get_timeline_interface
    timeline = get_timeline_interface()
    timeline.play()

    # ── Rollout loop ──────────────────────────────────────────────────────────
    results = []
    _state_key_checked = False

    for ep, real_ep_idx in enumerate(rollout_plan):
        print(f"\n[EPISODE {ep}] Resetting … (start position ← REAL episode {real_ep_idx})")
        obs, _ = env.reset()
        for _ in range(20):
            simulation_app.update()
        clear_reset_buf(env)
        robot_iface.policy.reset()

        # ── Place cylinder/cup at this REAL episode's detected start position ──
        # (or, in --no_objects mode, hide + relocate both out of the scene
        # entirely instead — see hide_scene_objects() above.)
        # Double-place (place → step → place) clears stale TGS warm-starts from
        # the reset — same pattern record_sim_episodes.py uses.
        if args_cli.no_objects:
            hide_scene_objects(env)
            for _ in range(5):
                simulation_app.update()
        else:
            try:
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
            except Exception as _det_e:
                print(f"[DETECT] Ep {ep} (real ep {real_ep_idx}): detection/placement failed "
                      f"({_det_e}) — falling back to env's default randomized reset position")

        # Diagnostic snapshot: raw state right after placement, BEFORE the
        # warm-up below — this is the "extended arm / wrong pose" transient
        # (env's own default reset pose), kept only so you can keep an eye on
        # it; it is not what the policy will ever act on.
        if not args_cli.no_debug_images:
            save_sim_frame(env, os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_preskip.png"))

        # ── Warm-up: replay this REAL episode's own first --skip_frames actions ──
        # The sim robot resets into an extended default pose; real recordings
        # (and the SIM training data generated from them) always started from
        # a contracted "ready" pose instead — record_sim_episodes.py trims
        # exactly this many frames (SKIP_FRAMES, default 30 = 1s) off the
        # front of every training episode for the same reason. The policy
        # never saw the extended-pose transient during training, so we
        # replay it away here (physics steps, nothing evaluated) instead of
        # handing control to the policy from an out-of-distribution pose.
        if args_cli.skip_frames > 0:
            try:
                _warmup_actions = load_real_episode_actions(real_root, real_ep_idx, args_cli.skip_frames)
                for _wa in _warmup_actions:
                    _real_action_t = torch.tensor(_wa, dtype=torch.float32, device=env.unwrapped.device)
                    _sim_action_t = robot_iface.get_mapped_actions_vectorized(_real_action_t)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        obs, _, _, _, _ = env.step(_sim_action_t.unsqueeze(0))
                    simulation_app.update()
                    env.unwrapped.sim.render()
                print(f"[WARMUP] Ep {ep} (real ep {real_ep_idx}): replayed "
                      f"{len(_warmup_actions)}/{args_cli.skip_frames} real action(s) "
                      f"before engaging the policy")
            except Exception as _wu_e:
                print(f"[WARMUP] Ep {ep} (real ep {real_ep_idx}): failed ({_wu_e}) — "
                      f"policy will start from the raw post-reset pose instead")

        # Step-0 snapshot: the actual first frame the policy acts on (post
        # warm-up) — should resemble training data's own frame 0, not the
        # extended-pose transient in the _preskip.png above.
        if not args_cli.no_debug_images:
            save_sim_frame(env, os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_step000.png"))

        if not _state_key_checked:
            try:
                print(f"[STATE-CHECK] obs['policy'].keys() = {list(obs['policy'].keys())}  "
                      f"(using '{JOINT_POS_OBS_KEY}' for proprioception — verify this is "
                      f"correct before trusting the rollout)")
            except Exception as _k_e:
                print(f"[STATE-CHECK] Could not list obs['policy'].keys(): {_k_e}")
            _state_key_checked = True

        success = False
        success_step = None
        final_dist = None
        term_flag = trunc_flag = False
        post_success_remaining = None   # set once success is first detected

        for step in range(args_cli.max_steps):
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

            # Ground-truth per-step state log — added 2026-11-19, gated on
            # --no_debug_images 2026-11-19 (same flag that gates the debug
            # image saves below) so a clean/quiet run is a single flag away.
            # joint_pos_rad here is read from the fresh `obs` returned by the
            # env.step() just above, so it reflects the POST-step physical
            # state (not the pre-step observation the policy acted on). In
            # --no_objects mode, cyl/tgt positions logged here are the
            # hidden/relocated far_xyz values, not meaningful task state —
            # still printed for consistency/debugging, just not acted on.
            # Printed every step when enabled — diff two runs' saved stdout
            # for these lines directly; no image comparison needed, so this
            # can't be confounded by rendering noise the way the debug-image
            # pixel diffs can.
            if not args_cli.no_debug_images:
                _joint_post = get_joint_pos_rad(obs)
                _cyl_pos, _tgt_pos = get_cyl_and_target_pos(env)
                print(
                    f"[STATE] ep{real_ep_idx:03d} step {step + 1:3d}/{args_cli.max_steps}  "
                    f"joint=({', '.join(f'{v:+.4f}' for v in _joint_post.tolist())})  "
                    f"cyl=({_cyl_pos[0]:+.4f}, {_cyl_pos[1]:+.4f}, {_cyl_pos[2]:+.4f})  "
                    f"tgt=({_tgt_pos[0]:+.4f}, {_tgt_pos[1]:+.4f}, {_tgt_pos[2]:+.4f})"
                )

            # Step-5 snapshot — matches replay_episodes.py's "post-step-5"
            # capture (frame_idx == 4, i.e. after the 5th env.step()).
            if step == 4 and not args_cli.no_debug_images:
                save_sim_frame(env, os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_step005.png"))

            # Step-20/40/60/80 snapshots — added 2026-11-19 right after the
            # 100/200/300 checkpoints below, to bisect the step005-to-step100
            # window once that window was shown to be where two runs of the
            # same episode actually fork. Same 0-indexed convention as the
            # step005/100/200/300 checkpoints.
            if not args_cli.no_debug_images and step in (19, 39, 59, 79):
                _step_label = step + 1
                save_sim_frame(
                    env,
                    os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_step{_step_label:03d}.png"),
                )

            # Step-45/50/55 snapshots — added 2026-11-19 right after the
            # 20/40/60/80 checkpoints above, once those narrowed the fork
            # between two runs of the same episode to the step040-to-step060
            # window (both matched at step040, diverged by step060 — in the
            # commanded arm pose itself, not anything cylinder/contact
            # related). These pin down the exact step the split first
            # appears. Same 0-indexed convention as the other checkpoints.
            if not args_cli.no_debug_images and step in (44, 49, 54):
                _step_label = step + 1
                save_sim_frame(
                    env,
                    os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_step{_step_label:03d}.png"),
                )

            # Step-100/200/300 snapshots — added 2026-11-19 to localize exactly
            # where in a long rollout two runs of the same episode diverge,
            # between the early step005 checkpoint above and the
            # end-of-episode postsuccess snapshot below. step is 0-indexed,
            # so step == 99 is "after the 100th env.step()", etc. Only fires
            # if the episode is still running at that point (it may have
            # already ended via success/post_success_steps or timeout).
            if not args_cli.no_debug_images and step in (99, 199, 299):
                _step_label = step + 1
                save_sim_frame(
                    env,
                    os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_step{_step_label:03d}.png"),
                )

            # Success/distance check — skipped entirely in --no_objects mode,
            # since the cylinder has been relocated off-scene and no longer
            # reflects anything meaningful about the task. Every episode in
            # that mode simply runs for the full --max_steps.
            if not args_cli.no_objects:
                dist = check_distance(env)
                final_dist = dist

                if not success and dist <= args_cli.success_xy_tol:
                    # First time we've seen success this episode. This used to
                    # break out of the loop immediately, cutting the episode the
                    # instant the cylinder got close enough — before the policy
                    # (or the physics) had any chance to show what happens next
                    # (release, retract, settle). Now we keep running the policy
                    # for --post_success_steps more steps so you can actually see
                    # that, then stop. --post_success_steps 0 restores the old
                    # cut-immediately behavior.
                    success = True
                    success_step = step
                    _cont_msg = (f" (continuing {args_cli.post_success_steps} more step(s) to observe...)"
                                 if args_cli.post_success_steps > 0 else "")
                    print(f"  [EP {ep}] step {step}: cylinder within {dist*100:.1f}cm of target — SUCCESS{_cont_msg}")
                    post_success_remaining = args_cli.post_success_steps

                if success:
                    if post_success_remaining <= 0:
                        break
                    post_success_remaining -= 1

            if bool(term_flag) or bool(trunc_flag):
                print(f"  [EP {ep}] step {step}: env reported terminated={bool(term_flag)} "
                      f"truncated={bool(trunc_flag)} (meaning not independently verified — "
                      f"treat as informational)")
                break

            if (step + 1) % 100 == 0:
                if args_cli.no_objects:
                    print(f"    [EP {ep}] step {step + 1}/{args_cli.max_steps}  "
                          f"(--no_objects mode — distance check skipped)")
                else:
                    print(f"    [EP {ep}] step {step + 1}/{args_cli.max_steps}  dist={dist*100:.1f}cm")

        if success:
            print(f"  [EP {ep}] post-success: ran {step - success_step} more step(s) after "
                  f"first reaching the target (step {success_step}) — "
                  f"final cylinder-target distance = {final_dist * 100:.1f}cm")
            if not args_cli.no_debug_images:
                save_sim_frame(env, os.path.join(OUT_DIR, f"debug_sim_ep{real_ep_idx:03d}_postsuccess.png"))
        else:
            reason = "timeout" if step == args_cli.max_steps - 1 else "env-terminated"
            _dist_str = f"{final_dist * 100:.1f}cm" if final_dist is not None else "n/a (--no_objects)"
            print(f"  [EP {ep}] ended without success ({reason}) — "
                  f"final cylinder-target distance = {_dist_str}")

        results.append({"episode": ep, "real_episode": real_ep_idx, "success": success,
                         "final_dist_cm": final_dist * 100 if final_dist is not None else None,
                         "steps": step + 1})

    # ── Summary ───────────────────────────────────────────────────────────────
    n_success = sum(r["success"] for r in results)
    print("\n" + "=" * 70)
    print("  ROLLOUT SUMMARY")
    if args_cli.no_objects:
        print(f"  {len(results)} episode(s) run in --no_objects mode — success/distance "
              f"not evaluated (no real cylinder present)")
    else:
        print(f"  {n_success}/{len(results)} episode(s) succeeded "
              f"(cylinder within {args_cli.success_xy_tol * 100:.0f}cm of target)")
    for r in results:
        status = "SUCCESS" if r["success"] else ("n/a" if args_cli.no_objects else "fail")
        dist_str = f"{r['final_dist_cm']:.1f}cm" if r["final_dist_cm"] is not None else "n/a"
        print(f"    ep{r['episode']:02d} (real ep {r['real_episode']:02d}): {status:7s}  "
              f"steps={r['steps']:4d}  final_dist={dist_str}")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()