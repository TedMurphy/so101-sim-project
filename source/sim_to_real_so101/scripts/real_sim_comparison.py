"""real_sim_comparison.py — REAL vs SIM periodic visual comparison.

Adapted from replay_episodes.py (the coordinate-alignment debugger). That
script captures a SINGLE sim frame at one --capture_frame for checking pixel
alignment. This script has a different job: for a whole replayed episode, it
saves a REAL frame and a SIM frame EVERY N SECONDS (default 1s), so you can
flip between matched pairs and tune the SIM environment (lighting, textures,
materials, camera) until it visually matches REAL as closely as possible —
in support of making a policy trained on the REAL dataset transfer into SIM.

What's kept from replay_episodes.py (unchanged logic):
  - The _H_REAL homography (real camera pixel -> real-world metres).
  - real_world_to_isaac() (real-world metres -> Isaac world metres).
  - detect_cylinder_in_real() — used ONCE, on the episode's first frame, to
    find where to place the cylinder/cup in SIM so the scene layout matches.
  - place_cylinder_at_coords() / place_cup_at_coords() and the TGS
    warm-start fix (one physics-only step + re-placement) before replay.
  - configure_overhead_camera(), apply_graphpaper_texture(),
    apply_robot_recolor() — these are the things that actually narrow the
    visual domain gap (mat texture, robot appearance, camera pose/FOV), so
    they're kept as-is. This is what you'll be tuning.

What's REMOVED relative to replay_episodes.py (on purpose):
  - All the coordinate-debugging overlays: Isaac/world coordinate grids,
    crosshairs, projection dots, origin markers, bounding boxes. Those were
    for verifying pixel<->world alignment, not for judging visual realism,
    and they would clutter a REAL-vs-SIM comparison. If you need that
    debugging again, use the original replay_episodes.py.
  - The single --capture_frame concept. This script always walks the whole
    recorded episode and samples it at a fixed time interval instead.
  - The in-stage USD grid-line dots (_draw_isaac_grid_lines) — those render
    INTO the camera image itself (red/lime sphere dots on the mat), which
    would directly contaminate the visual comparison.

Output (written to ~/so101-sim-project/real_sim_comparison/ep{N:03d}/):
    real_ep{N:03d}_t{SS.S}s.png   — REAL frame at t seconds into the episode
    sim_ep{N:03d}_t{SS.S}s.png    — SIM frame at the same t

  Each image gets a small "REAL/SIM epN t=X.Xs" label burned into the
  top-left corner (plain text, no grid clutter) so a folder full of PNGs
  stays self-describing once you've pulled them out to compare.

t=0 is the episode's first frame (same moment detect_cylinder_in_real()
looked at). For SIM, t=0 is captured right after the FIRST env.step(), not
before — replay_episodes.py's own comments note that the camera buffer is
stale until scene.update()/env.step() has run at least once, and env.step()
is what refreshes it.

Usage:
    ./isaaclab.sh -p real_sim_comparison.py
    ./isaaclab.sh -p real_sim_comparison.py --episode 1
    ./isaaclab.sh -p real_sim_comparison.py --episode 1 --interval_sec 0.5
    ./isaaclab.sh -p real_sim_comparison.py --episode 1 --max_seconds 10

    --interval_sec   seconds between captured pairs (default 1.0)
    --max_seconds    stop sampling after this many seconds (default: whole
                      episode)
    --fps            frames/sec used to convert episode frame indices <-> time,
                      and the replay step rate fed to LeRobotSO101Interface
                      (default 30, matching the recorded dataset)

    NOTE: The SIM must be viewed through a running WebRTC streaming client.
    Launch it in a separate terminal window BEFORE starting the episode:

        ~/IsaacLab$ "/opt/Isaac Sim WebRTC Streaming Client/isaacsim-webrtc-streaming-client" &

    The client streams the Isaac Sim render to your browser; without it the
    SIM viewport is not visible even though the script runs successfully.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="REAL vs SIM periodic visual comparison.")
parser.add_argument("--task",         type=str, default="Lerobot-So101-Teleop-Cylinder-To-Target")
parser.add_argument("--real_repo_id", type=str, default="Screener2/FullGrid_20261007_095459")
parser.add_argument("--episode",      type=int, default=1)
parser.add_argument("--interval_sec", type=float, default=1.0)
parser.add_argument("--max_seconds",  type=float, default=None)
parser.add_argument("--fps",          type=float, default=30.0)
AppLauncher.add_app_launcher_args(parser)

# Read user-facing flags from the real command line, keeping required sim flags.
# Mirrors the pattern used in replay_episodes.py / replay_interactive.py.
_ep       = 1
_repo_id  = None
_interval = 1.0
_max_sec  = None
_fps      = 30.0
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--episode" and _i + 1 < len(sys.argv):
        try: _ep = int(sys.argv[_i + 1])
        except ValueError: pass
    elif _a == "--real_repo_id" and _i + 1 < len(sys.argv):
        _repo_id = sys.argv[_i + 1]
    elif _a == "--interval_sec" and _i + 1 < len(sys.argv):
        try: _interval = float(sys.argv[_i + 1])
        except ValueError: pass
    elif _a == "--max_seconds" and _i + 1 < len(sys.argv):
        try: _max_sec = float(sys.argv[_i + 1])
        except ValueError: pass
    elif _a == "--fps" and _i + 1 < len(sys.argv):
        try: _fps = float(sys.argv[_i + 1])
        except ValueError: pass

_extra = ["--real_repo_id", _repo_id] if _repo_id is not None else []
args_cli = parser.parse_args([
    "--livestream", "2", "--episode", str(_ep),
    "--enable_cameras",
    "--kit_args",
    "--ext-folder /home/ted/isaac-sim/extsDeprecated "
    "--enable isaacsim.core.utils "
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
] + _extra)
args_cli.interval_sec = _interval
args_cli.max_seconds  = _max_sec
args_cli.fps          = _fps
args_cli.device       = "cpu"

app_launcher   = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Imports that need Isaac Sim to be up first ────────────────────────────────
import gymnasium as gym
import numpy as np
import pandas as pd
import torch

import isaaclab_tasks                          # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import sim_to_real_so101.tasks                 # noqa: F401
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface
from apply_graphpaper_texture import apply_graphpaper_texture

# ── Homography: pixel <-> world coordinate transforms ─────────────────────────
# Unchanged from replay_episodes.py (recalibrated 2026-10-29, 640x480 images).
_H_REAL = np.array([
    [+1.0172143528975417e-03, -1.0438413127852382e-05, +4.9999998882412910e-03],
    [+0.0000000000000000e+00, +1.0074649824954689e-03, +0.0000000000000000e+00],
    [+0.0000000000000000e+00, -3.1631727276393699e-05, +1.0000000000000000e+00],
], dtype=np.float64)

_H_REAL_INV = np.linalg.inv(_H_REAL)


def pix2world_real(col: float, row: float):
    """Convert real-camera pixel (col, row) -> world (X, Y) in metres."""
    import cv2 as _cv2_h
    pt  = np.array([[[float(col), float(row)]]], dtype=np.float32)
    out = _cv2_h.perspectiveTransform(pt, _H_REAL.astype(np.float32))
    return float(out[0, 0, 0]), float(out[0, 0, 1])


_pix2world = pix2world_real   # alias matching replay_episodes.py

# ── Constants ─────────────────────────────────────────────────────────────────
OUT_DIR = os.path.expanduser("~/so101-sim-project/real_sim_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

CAM_PATH = "/World/envs/env_0/CameraOverhead"

# Camera parameters — single source of truth is cylinder_to_target_env_cfg.py.
try:
    from sim_to_real_so101.tasks.cylinder_to_target_env_cfg import (
        CAMERA_X              as CAM_X,
        CAMERA_Y              as CAM_Y,
        CAMERA_HEIGHT_ABOVE_TABLE as CAM_Z,
        overhead_camera       as _cam_cfg,
    )
except Exception:
    CAM_X, CAM_Y, CAM_Z = -0.025, 0.383, 0.538  # env_cfg fallback
    _cam_cfg = None

_CYL_HSV_LO = np.array(( 35,  40,  40), dtype=np.uint8)
_CYL_HSV_HI = np.array(( 85, 255, 255), dtype=np.uint8)
_CUP_HSV_LO = np.array(( 15,  50,  50), dtype=np.uint8)   # yellow cup (orange-yellow hue)
_CUP_HSV_HI = np.array(( 38, 255, 255), dtype=np.uint8)

# ── Real-world -> Isaac calibration offsets (unchanged from replay_episodes.py) ─
REAL_TO_ISAAC_X_OFFSET_M = +0.32  # adjusted by eye. increased X moves SIM left
REAL_TO_ISAAC_Y_OFFSET_M = +0.11  # adjusted by eye. increased Y moves SIM down


def real_world_to_isaac(wx, wy):
    """Convert _H_REAL world coords to Isaac world coords."""
    return (
        float(-wx + REAL_TO_ISAAC_X_OFFSET_M),
        float( wy + REAL_TO_ISAAC_Y_OFFSET_M),
    )


# ─────────────────────────────────────────────────────────────────────────────
# REAL video location + frame extraction
# ─────────────────────────────────────────────────────────────────────────────
def _locate_real_video(real_root, episode_idx):
    """Find the mp4 holding this episode and its start timestamp within it.

    Same search order as replay_episodes.py's detect_cylinder_in_real():
    per-episode mp4 first (offset 0.0), else the chunked file-000.mp4 with the
    episode's from_timestamp looked up in the meta parquet.

    Returns (video_path, vid_offset_sec, width, height).
    """
    import subprocess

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
            real_root,
            "videos/observation.images.overhead/chunk-000/file-000.mp4",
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

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", video_path],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {probe.stderr[:200]}")
    w, h = map(int, probe.stdout.strip().split(","))

    return video_path, vid_offset, w, h


def extract_real_frame(video_path, t_sec, w, h):
    """Grab exactly one raw BGR frame from video_path at t_sec seconds.

    Same ffmpeg invocation pattern as detect_cylinder_in_real(). Returns None
    (and prints why) instead of raising, since a single missed sample
    shouldn't abort the whole periodic capture.
    """
    import subprocess
    cmd = ["ffmpeg", "-ss", str(max(0.0, t_sec)), "-i", video_path,
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True)
    expected = w * h * 3
    if r.returncode != 0 or len(r.stdout) != expected:
        print(f"[REAL] extract_real_frame failed @ {t_sec:.3f}s: "
              f"ret={r.returncode} got={len(r.stdout)} expected={expected}")
        return None
    return np.frombuffer(r.stdout, dtype=np.uint8).reshape(h, w, 3).copy()


# ─────────────────────────────────────────────────────────────────────────────
# One-time REAL detection — used only to place the cylinder/cup in SIM
# ─────────────────────────────────────────────────────────────────────────────
def detect_cylinder_in_real(real_root, episode_idx):
    """Detect cylinder + cup in the episode's FIRST real frame.

    Unchanged logic from replay_episodes.py (HSV blob detect + parallax
    correction). Used once, to know where to place the objects in SIM before
    replay starts — not called again during the periodic capture loop.
    """
    import cv2

    video_path, vid_offset, w, h = _locate_real_video(real_root, episode_idx)
    print(f"[REAL] Video: {video_path}")

    frame = extract_real_frame(video_path, vid_offset, w, h)
    if frame is None:
        raise RuntimeError(f"Could not read first frame of episode {episode_idx}")

    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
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

    # ── Parallax correction: anchor corner + 9.6 px/cm offset ────────────────
    _cyl_off_px = round(1.5 * 9.6)  # 14 px
    if py >= 240:
        _cyl_anchor_col, _cyl_anchor_row = cyl_bx + cyl_bw, cyl_by          # UR
        _cyl_corr_col = _cyl_anchor_col - _cyl_off_px
        _cyl_corr_row = _cyl_anchor_row + _cyl_off_px
    else:
        _cyl_anchor_col, _cyl_anchor_row = cyl_bx + cyl_bw, cyl_by + cyl_bh  # BR
        _cyl_corr_col = _cyl_anchor_col - _cyl_off_px
        _cyl_corr_row = _cyl_anchor_row - _cyl_off_px
    wx, wy = _pix2world(_cyl_corr_col, _cyl_corr_row)
    print(f"[REAL] Cylinder world coords:   ({wx:+.4f}, {wy:.4f})  metres  [parallax-corrected]")

    # ── Detect yellow cup in the RIGHT half of the image ─────────────────────
    cup_wx, cup_wy = None, None
    try:
        right_mask_region = hsv.copy()
        right_mask_region[:, :w // 2] = 0
        cup_mask = cv2.inRange(right_mask_region, _CUP_HSV_LO, _CUP_HSV_HI)
        cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN,   k)
        cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_DILATE, k)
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
                    _cup_x_off_px = round(3.0 * 9.6)
                    _cup_y_off_px = round(4.0 * 9.6)
                    if cup_py < 240:
                        _cup_anchor_col, _cup_anchor_row = cup_bx, cup_by + cup_bh  # BL
                        _cup_corr_col = _cup_anchor_col + _cup_x_off_px
                        _cup_corr_row = _cup_anchor_row - _cup_y_off_px
                    else:
                        _cup_anchor_col, _cup_anchor_row = cup_bx, cup_by           # UL
                        _cup_corr_col = _cup_anchor_col + _cup_x_off_px
                        _cup_corr_row = _cup_anchor_row + _cup_y_off_px
                    cup_wx, cup_wy = _pix2world(_cup_corr_col, _cup_corr_row)
                    print(f"[REAL] Cup world coords:    ({cup_wx:+.4f}, {cup_wy:.4f})  metres  [parallax-corrected]")
                else:
                    print("[REAL] Cup: zero-area moment — skipping")
            else:
                print(f"[REAL] Cup: largest yellow contour too small (area={cv2.contourArea(cc):.0f}) — skipping")
        else:
            print("[REAL] Cup: no yellow contours found in right half — cup not detected")
    except Exception as _cup_e:
        print(f"[REAL] Cup detection failed: {_cup_e}")

    return wx, wy, cup_wx, cup_wy


# ─────────────────────────────────────────────────────────────────────────────
# Plain (undecorated) frame savers — just a small corner label, no overlays
# ─────────────────────────────────────────────────────────────────────────────
def _burn_label(img, text):
    import cv2
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.5, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.rectangle(img, (0, 0), (tw + 10, th + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (5, th + 6), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def save_real_frame(frame_bgr, out_path, label_text):
    import cv2
    img = frame_bgr.copy()
    _burn_label(img, label_text)
    cv2.imwrite(out_path, img)


def save_sim_frame(rgb_frame, out_path, label_text):
    import cv2
    img = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    _burn_label(img, label_text)
    cv2.imwrite(out_path, img)


# ─────────────────────────────────────────────────────────────────────────────
# SIM helpers — unchanged from replay_episodes.py
# ─────────────────────────────────────────────────────────────────────────────
def configure_overhead_camera(stage):
    import omni.kit.viewport.utility as vp_util
    from pxr import UsdGeom, Gf, Sdf
    for old in ["/World/envs/env_0/DebugSideCamera", "/World/envs/env_0/DebugPerspCamera"]:
        if stage.GetPrimAtPath(old).IsValid():
            stage.RemovePrim(Sdf.Path(old))
    cam_prim = stage.GetPrimAtPath(CAM_PATH)
    if not cam_prim.IsValid():
        print(f"[CAM] WARNING: {CAM_PATH} not found")
        return
    xf  = UsdGeom.Xformable(cam_prim)
    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
    for t in ("xformOp:translate", "xformOp:translation"):
        if t in ops:
            ops[t].Set(Gf.Vec3d(CAM_X, CAM_Y, CAM_Z)); break
    if _cam_cfg is not None:
        _rot = _cam_cfg.offset.rot   # scipy array [x, y, z, w]
        qx, qy, qz, qw = float(_rot[0]), float(_rot[1]), float(_rot[2]), float(_rot[3])
    else:
        qx, qy, qz, qw = 0.0, 0.034899, 0.999391, 0.0
    print(f"[CAM] applying rot Gf.Quatd(w={qw:.5f}, x={qx:.5f}, y={qy:.5f}, z={qz:.5f})")
    for r in ("xformOp:orient", "xformOp:orientation"):
        if r in ops:
            ops[r].Set(Gf.Quatd(qw, qx, qy, qz)); break
    if "xformOp:rotateXYZ" in ops:
        ops["xformOp:rotateXYZ"].Set(Gf.Vec3f(0.0, 0.0, 180.0))
    vp = vp_util.get_active_viewport()
    vp.camera_path = CAM_PATH
    try:
        vp.set_texture_resolution((640, 480))
        print("[CAM] Viewport texture resolution → 640×480")
    except Exception as _e:
        print(f"[CAM] set_texture_resolution failed: {_e}")
    print("[CAM] Viewport → CameraOverhead")


def place_cylinder_at_coords(env, wx, wy):
    """Move the SIM cylinder to the detected real-world coordinates.

    Unchanged from replay_episodes.py — isaac_X = -world_X, isaac_Y = world_Y,
    writes both PhysX (write_root_link_pose_to_sim, with fallbacks) and the
    USD authored xformOp:translate so RTX renders the new position.
    """
    import warnings as _w
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.059)   # rest height — avoids contact-penetration XY drift
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["cylinder"]

    with _w.catch_warnings():
        _w.simplefilter("ignore", DeprecationWarning)
        try:
            before = obj.data.root_link_pose_w[0, :3].tolist()
        except AttributeError:
            before = obj.data.root_state_w[0, :3].tolist()
    print(f"[PLACE] Cylinder before placement: Isaac=({before[0]:+.4f}, {before[1]:.4f}, {before[2]:.4f})")

    pose_t = torch.tensor([[_ix, _iy, 0.059, 1.0, 0.0, 0.0, 0.0]],
                          dtype=torch.float32, device=device)
    vel_t  = torch.zeros(1, 6, dtype=torch.float32, device=device)

    physx_ok = False
    try:
        obj.write_root_link_pose_to_sim(pose_t)
        obj.write_root_com_velocity_to_sim(vel_t)
        physx_ok = True
        print("[PLACE] write_root_link_pose_to_sim() succeeded")
    except Exception as _e1:
        print(f"[PLACE] write_root_link_pose_to_sim failed ({_e1})")

    if not physx_ok:
        try:
            with _w.catch_warnings():
                _w.simplefilter("ignore", DeprecationWarning)
                _view = obj.root_view
            try:
                _xform = pose_t.cpu().numpy()
                _view.set_transforms(_xform, indices=None)
                _view.set_velocities(vel_t.cpu().numpy(), indices=None)
                physx_ok = True
                print("[PLACE] root_view.set_transforms() succeeded")
            except Exception as _e2a:
                print(f"[PLACE] root_view.set_transforms failed ({_e2a})")
            if not physx_ok:
                try:
                    pos_np = pose_t[:, :3].cpu().numpy()
                    rot_np = pose_t[:, 3:].cpu().numpy()
                    _view.set_world_poses(positions=pos_np, orientations=rot_np,
                                         indices=None)
                    physx_ok = True
                    print("[PLACE] root_view.set_world_poses() succeeded")
                except Exception as _e2b:
                    print(f"[PLACE] root_view.set_world_poses failed ({_e2b})")
        except Exception as _e2:
            print(f"[PLACE] root_view access failed ({_e2})")

    if not physx_ok:
        try:
            with _w.catch_warnings():
                _w.simplefilter("ignore", DeprecationWarning)
                state = obj.data.root_state_w.clone()
                state[:, :3]  = torch.tensor([list(xyz)], dtype=torch.float32, device=device)
                state[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
                state[:, 7:]  = 0.0
                obj.write_root_state_to_sim(state)
            print("[PLACE] write_root_state_to_sim() legacy fallback used")
        except Exception as _e3:
            print(f"[PLACE] write_root_state_to_sim failed ({_e3})")

    stage = omni.usd.get_context().get_stage()
    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore", DeprecationWarning)
            try:
                _prim_paths = obj.root_view.prim_paths
            except AttributeError:
                _prim_paths = obj.root_physx_view.prim_paths
        leaf_path = _prim_paths[0]
        prim_path = "/".join(leaf_path.split("/")[:5])
    except Exception:
        prim_path = obj.cfg.prim_path.replace("{ENV_IDX}", "0")
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        xf = UsdGeom.Xformable(prim)
        t_op = next(
            (op for op in xf.GetOrderedXformOps()
             if op.GetOpType() == UsdGeom.XformOp.TypeTranslate),
            None,
        )
        if t_op is None:
            t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*xyz))
        print(f"[PLACE] USD translate → {prim_path}  Isaac=({_ix:+.4f}, {_iy:.4f}, 0.059)")
    else:
        print(f"[PLACE] WARNING: prim not found at {prim_path}")

    with _w.catch_warnings():
        _w.simplefilter("ignore", DeprecationWarning)
        try:
            after = obj.data.root_link_pose_w[0, :3].tolist()
        except AttributeError:
            after = obj.data.root_state_w[0, :3].tolist()
    print(f"[PLACE] Cylinder after placement:  Isaac=({after[0]:+.4f}, {after[1]:.4f}, {after[2]:.4f})")
    exp = (_ix, _iy, 0.059)
    ok  = all(abs(after[i] - exp[i]) < 0.005 for i in range(3))
    print(f"[PLACE] Position accepted by PhysX: {'YES ✓' if ok else 'NO — cylinder did NOT move, check API'}")


def place_cup_at_coords(env, wx, wy):
    """Move the SIM target cup. Unchanged from replay_episodes.py."""
    import warnings as _w
    from pxr import UsdGeom, Gf
    import omni.usd

    _ix, _iy = real_world_to_isaac(wx, wy)
    xyz    = (_ix, _iy, 0.060)
    device = env.unwrapped.device
    obj    = env.unwrapped.scene["target"]

    with _w.catch_warnings():
        _w.simplefilter("ignore", DeprecationWarning)
        try:
            before = obj.data.root_link_pose_w[0, :3].tolist()
        except AttributeError:
            before = obj.data.root_state_w[0, :3].tolist()
    print(f"[CUP] Cup before placement: Isaac=({before[0]:+.4f}, {before[1]:.4f}, {before[2]:.4f})")

    pose_t = torch.tensor([[_ix, _iy, 0.060, 1.0, 0.0, 0.0, 0.0]],
                          dtype=torch.float32, device=device)
    vel_t  = torch.zeros(1, 6, dtype=torch.float32, device=device)

    physx_ok = False
    try:
        obj.write_root_link_pose_to_sim(pose_t)
        obj.write_root_com_velocity_to_sim(vel_t)
        physx_ok = True
        print(f"[CUP] PhysX placement (4.x API) → Isaac=({_ix:+.4f}, {_iy:.4f}, 0.060)")
    except Exception as _pe:
        try:
            with _w.catch_warnings():
                _w.simplefilter("ignore", DeprecationWarning)
                state = obj.data.root_state_w.clone()
                state[:, :3]  = torch.tensor([[_ix, _iy, 0.060]], dtype=torch.float32, device=device)
                state[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
                state[:, 7:]  = 0.0
                obj.write_root_state_to_sim(state)
            physx_ok = True
            print(f"[CUP] PhysX placement (legacy API) → Isaac=({_ix:+.4f}, {_iy:.4f}, 0.060)")
        except Exception as _pe2:
            print(f"[CUP] All PhysX APIs failed: {_pe2}")

    stage = omni.usd.get_context().get_stage()
    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore", DeprecationWarning)
            try:
                leaf_path = obj.root_view.prim_paths[0]
            except AttributeError:
                leaf_path = obj.root_physx_view.prim_paths[0]
        prim_path = "/".join(leaf_path.split("/")[:5])
    except Exception:
        prim_path = obj.cfg.prim_path.replace("{ENV_IDX}", "0")
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        xf   = UsdGeom.Xformable(prim)
        t_op = next(
            (op for op in xf.GetOrderedXformOps()
             if op.GetOpType() == UsdGeom.XformOp.TypeTranslate),
            None,
        )
        if t_op is None:
            t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*xyz))
        print(f"[CUP] USD translate → {prim_path}  Isaac=({_ix:+.4f}, {_iy:.4f}, 0.060)")
    else:
        print(f"[CUP] WARNING: prim not found at {prim_path}")

    with _w.catch_warnings():
        _w.simplefilter("ignore", DeprecationWarning)
        try:
            after = obj.data.root_link_pose_w[0, :3].tolist()
        except AttributeError:
            after = obj.data.root_state_w[0, :3].tolist()
    print(f"[CUP] Cup after placement:  Isaac=({after[0]:+.4f}, {after[1]:.4f}, {after[2]:.4f})")
    exp = (_ix, _iy, 0.060)
    ok  = all(abs(after[i] - exp[i]) < 0.005 for i in range(3))
    print(f"[CUP] Position accepted by PhysX: {'YES ✓' if ok else 'NO — cup did NOT move, check API'}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    episode_idx  = args_cli.episode
    real_root    = os.path.expanduser(
        f"~/.cache/huggingface/lerobot/{args_cli.real_repo_id}"
    )
    fps          = args_cli.fps
    interval_sec = args_cli.interval_sec
    ep_out_dir   = os.path.join(OUT_DIR, f"ep{episode_idx:03d}")
    os.makedirs(ep_out_dir, exist_ok=True)

    print("=" * 60)
    print(f"  real_sim_comparison.py   episode={episode_idx}  "
          f"interval={interval_sec}s  fps={fps:.0f}")
    print("=" * 60)

    # ── STEP 1: detect cylinder/cup in the real episode-start frame ─────────
    # Used ONLY to know where to place the objects in SIM before replay.
    print("\n── REAL (one-time detection for SIM placement) ────────────────")
    wx = wy = None
    cup_wx = cup_wy = None
    try:
        wx, wy, cup_wx, cup_wy = detect_cylinder_in_real(real_root, episode_idx)
    except Exception as e:
        print(f"[ERROR] Real detection failed: {e}")
        print("[FALLBACK] Using hardcoded position: world=(-0.26, 0.31)")
        wx, wy = -0.26, 0.31
    print(f"\n[COORDS] cylinder world=({wx:+.4f}, {wy:.4f})")

    # ── STEP 2: locate the real video for periodic frame extraction ─────────
    video_path, vid_offset, real_w, real_h = _locate_real_video(real_root, episode_idx)
    print(f"[REAL] Video: {video_path}  start_offset={vid_offset:.3f}s")

    # ── STEP 3: load episode frames — handles file-000.parquet or per-episode ──
    _chunk_idx = episode_idx // 500
    _parquet_candidates = [
        f"{real_root}/data/chunk-000/file-000.parquet",
        f"{real_root}/data/chunk-{_chunk_idx:03d}/file-000.parquet",
        f"{real_root}/data/chunk-{_chunk_idx:03d}/episode_{episode_idx:06d}.parquet",
        f"{real_root}/data/chunk-000/episode_{episode_idx:06d}.parquet",
    ]
    df = None
    for _pq in _parquet_candidates:
        if os.path.exists(_pq):
            df = pd.read_parquet(_pq)
            print(f"[DATA] Loaded parquet: {_pq}  ({len(df)} rows)")
            break
    if df is None:
        import glob as _glob
        _all_pq = sorted(_glob.glob(f"{real_root}/data/**/*.parquet", recursive=True))
        if _all_pq:
            print(f"[DATA] Scanning {len(_all_pq)} parquet files for episode {episode_idx} …")
            _chunks = []
            for _pq in _all_pq:
                _tmp = pd.read_parquet(_pq)
                if episode_idx in _tmp["episode_index"].values:
                    _chunks.append(_tmp[_tmp["episode_index"] == episode_idx])
            if _chunks:
                df = pd.concat(_chunks, ignore_index=True)
                print(f"[DATA] Found episode {episode_idx} across {len(_chunks)} files")
            else:
                raise RuntimeError(
                    f"Episode {episode_idx} not found in any parquet under {real_root}/data/"
                )
        else:
            raise RuntimeError(f"No parquet files found under {real_root}/data/")
    ep_df  = df[df["episode_index"] == episode_idx].sort_values("frame_index")
    frames = list(ep_df.iterrows())
    n_frames = len(frames)
    print(f"[SIM] {n_frames} frames for episode {episode_idx}")

    # ── STEP 4: work out the sample schedule shared by REAL and SIM ─────────
    duration_sec = n_frames / fps
    if args_cli.max_seconds is not None:
        duration_sec = min(duration_sec, args_cli.max_seconds)
    n_samples    = int(duration_sec // interval_sec) + 1
    sample_times = [round(i * interval_sec, 3) for i in range(n_samples)]
    n_replay     = min(n_frames, int(round(duration_sec * fps)))
    print(f"[PLAN] episode length {n_frames/fps:.2f}s @ {fps:.0f}fps → "
          f"capturing {len(sample_times)} pairs at t={sample_times}")

    # ── STEP 5: extract REAL frames at each sample time ──────────────────────
    # Independent of the SIM replay loop below — just repeated ffmpeg seeks
    # into the same episode video.
    print("\n── REAL frames (periodic) ──────────────────────────────────────")
    real_saved = []
    for t in sample_times:
        frame = extract_real_frame(video_path, vid_offset + t, real_w, real_h)
        if frame is None:
            continue
        out_path = os.path.join(ep_out_dir, f"real_ep{episode_idx:03d}_t{t:05.1f}s.png")
        save_real_frame(frame, out_path, f"REAL ep{episode_idx} t={t:.1f}s")
        real_saved.append(out_path)
        print(f"[REAL] t={t:.1f}s → {out_path}")

    # ── STEP 6: launch SIM, place objects, replay, capturing SIM frames ─────
    print("\n── SIM ──────────────────────────────────────────────────────")
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=None, use_fabric=True
    )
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
        device=env.unwrapped.device,
        port="dummy", id="replay", cameras=cameras, fps=int(round(fps)), kind="leader",
    )

    env.reset()
    for _ in range(10):
        simulation_app.update()

    import omni.usd
    stage = omni.usd.get_context().get_stage()

    configure_overhead_camera(stage)

    # Show or hide the yellow cup depending on whether it was detected.
    try:
        from pxr import UsdGeom
        target_prim = stage.GetPrimAtPath("/World/envs/env_0/Target")
        if target_prim.IsValid():
            if cup_wx is not None:
                UsdGeom.Imageable(target_prim).MakeVisible()
                print("[SIM] Target/cup made visible — will be placed at detected position")
            else:
                UsdGeom.Imageable(target_prim).MakeInvisible()
                print("[SIM] Target/cup hidden — not detected in real image")
        else:
            print("[SIM] /World/envs/env_0/Target not found")
    except Exception as e:
        print(f"[SIM] Could not set cup visibility: {e}")

    simulation_app.update()

    # ── Apply graphpaper mat texture — this is part of what you're tuning ───
    try:
        _tex_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "graphpaper_mat.png")
        import omni.usd as _omni_usd_tex
        _tex_stage = _omni_usd_tex.get_context().get_stage()
        apply_graphpaper_texture(_tex_stage, texture_path=_tex_path)
        simulation_app.update()
        print("[SIM] Graphpaper mat texture applied")
    except Exception as _tex_e:
        import traceback as _tb
        print(f"[SIM] apply_graphpaper_texture failed: {_tex_e}")
        _tb.print_exc()

    # ── Recolour robot arm to match real SO-101 appearance — also tunable ───
    try:
        import omni.usd as _omni_usd_rc
        _rc_stage = _omni_usd_rc.get_context().get_stage()
        from apply_robot_recolor import apply_robot_recolor as _apply_recolor
        _n_recoloured = _apply_recolor(_rc_stage)
        if _n_recoloured:
            simulation_app.update()
    except Exception as _rc_e:
        import traceback as _tb_rc
        print(f"[SIM] Robot recolour failed (continuing): {_rc_e}")
        _tb_rc.print_exc()

    # ── Place cylinder (and cup) at real-detected coords, with TGS warm-start fix ─
    place_cylinder_at_coords(env, wx, wy)
    if cup_wx is not None and cup_wy is not None:
        place_cup_at_coords(env, cup_wx, cup_wy)

    # One shared physics-only step clears PhysX's stale TGS contact warm-start
    # for ALL bodies at once; then re-place both into the now-clean state.
    env.unwrapped.sim.step(render=False)

    place_cylinder_at_coords(env, wx, wy)
    if cup_wx is not None and cup_wy is not None:
        place_cup_at_coords(env, cup_wx, cup_wy)
        print(f"[CUP] Cup placed at real-world ({cup_wx:+.4f}, {cup_wy:.4f})")
    else:
        print("[CUP] Cup not detected — skipping cup placement")
    print("[FIX] TGS warm-start cleared — re-placed cylinder and cup")

    # ── Flush render pipeline so the new translate is visible before replay ──
    print("\n[SIM] Flushing render pipeline …")
    simulation_app.update()
    env.unwrapped.sim.render()
    simulation_app.update()
    env.unwrapped.sim.render()
    simulation_app.update()
    # NOTE: scene.update() is intentionally NOT called here — doing so would
    # run a full physics step with residual non-deterministic reset state,
    # causing XY drift (see replay_episodes.py). The first env.step() below
    # refreshes the camera buffer safely (it calls scene.update() internally).

    import warnings as _replay_w
    from omni.timeline import get_timeline_interface
    timeline = get_timeline_interface()
    timeline.play()

    # ── FIX: clear Isaac Lab's done/reset buffer before replay loop ─────────
    try:
        _env_unwrapped = env.unwrapped
        if hasattr(_env_unwrapped, 'reset_buf'):
            _env_unwrapped.reset_buf[:] = 0
            print("[FIX] Cleared reset_buf — env.step() will NOT auto-reset on first call")
        elif hasattr(_env_unwrapped, '_reset_buf'):
            _env_unwrapped._reset_buf[:] = 0
            print("[FIX] Cleared _reset_buf")
        elif hasattr(_env_unwrapped, 'episode_length_buf'):
            _env_unwrapped.episode_length_buf[:] = 0
            print("[FIX] Cleared episode_length_buf (fallback)")
        if hasattr(_env_unwrapped, 'termination_manager'):
            _tm = _env_unwrapped.termination_manager
            if hasattr(_tm, 'reset'):
                _tm.reset()
                print("[FIX] Reset termination_manager")
    except Exception as _rb_e:
        print(f"[FIX] reset_buf clear failed: {_rb_e}")

    sim_saved = []

    def _capture_sim(t_label):
        try:
            rgb      = env.unwrapped.scene["camera_overhead"].data.output["rgb"]
            frame_np = rgb[0].cpu().numpy().astype(np.uint8)
            if frame_np.shape[-1] == 4:
                frame_np = frame_np[..., :3]
            out_path = os.path.join(ep_out_dir, f"sim_ep{episode_idx:03d}_t{t_label:05.1f}s.png")
            save_sim_frame(frame_np, out_path, f"SIM ep{episode_idx} t={t_label:.1f}s")
            sim_saved.append(out_path)
            print(f"[SIM] t={t_label:.1f}s → {out_path}")
        except Exception as e:
            print(f"[SIM] Capture failed at t={t_label:.1f}s: {e}")

    # next_sample_idx starts at 0: sample_times[0] == 0.0, and current_t after
    # the FIRST env.step() below is already >= 0.0, so t=0 gets captured right
    # after that first step (camera buffer freshly refreshed) rather than
    # before any step (which replay_episodes.py's own comments note is stale).
    next_sample_idx = 0

    print(f"\n[SIM] Replaying {n_replay} frames, sampling every {interval_sec}s …")
    for frame_idx in range(n_replay):
        _, row = frames[frame_idx]
        real_action = torch.tensor(
            row["action"], dtype=torch.float32, device=env.unwrapped.device
        )
        sim_action = robot_iface.get_mapped_actions_vectorized(real_action)
        env.step(sim_action.unsqueeze(0))

        current_t = (frame_idx + 1) / fps
        while next_sample_idx < len(sample_times) and current_t + 1e-6 >= sample_times[next_sample_idx]:
            _capture_sim(sample_times[next_sample_idx])
            next_sample_idx += 1

    # Episode ended before covering every sample time (e.g. shorter than
    # --max_seconds or than interval_sec * n_samples) — capture the remaining
    # marks at the final state so the pair counts stay equal either way.
    while next_sample_idx < len(sample_times):
        _capture_sim(sample_times[next_sample_idx])
        next_sample_idx += 1

    print("\n── DONE ─────────────────────────────────────────────────────")
    print(f"  {len(real_saved)} REAL frame(s) + {len(sim_saved)} SIM frame(s) written under:")
    print(f"  {ep_out_dir}")

    env.close()


if __name__ == "__main__":
    main()