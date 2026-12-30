#!/usr/bin/env python3
"""
capture_3_points_closed_loop.py — do the whole thing in ONE connected
session: Nx (closed-loop move -> brief continuous hold -> capture frame+FK),
back to back, never disconnecting/going silent between them.

Why this exists: running capture_frame_and_fk.py as a separate process after
manual teleop leaves a gap (switching from teleop to a fresh python process)
during which nothing is commanding the arm, and gravity sags it — exactly
the droop real_closed_loop_move.py's own module docstring already
documents. Keeping ONE robot connection alive across all N moves+captures,
and never letting the gap between the last correction and the camera read
exceed LOOP_PAUSE_S, avoids that gap entirely.

Each target is an ABSOLUTE base_link-frame (x_cm, y_cm) position, not a
delta relative to the previous step — so the exact path is reproducible
regardless of where any earlier move actually landed.

History:
  - Round 3 (3 points): first 3 FK-ground-truth (pixel, base_link-position)
    correspondences, used to fit the rigid 2D (rotation+translation)
    transform between the grid-cm frame (fit_real_homography.py) and this
    FK module's base_link frame, and later a flat pixel<->grid-cm
    homography. 2 points is the mathematical minimum for that fit, 3 gives
    one independent point to check the fit's residual against (same idea as
    the homography's own P9 cross-check).
  - Round 4 (+2 points): diagnosing "other side of the gripper"
    extrapolation failures showed the flat-homography pipeline breaks down
    for anything not at mat height (the camera isn't overhead — height-
    dependent parallax a 2D homography can't capture). Fixing that needs a
    real camera model (solvePnP: camera pose + intrinsics relative to
    base_link), which needs correspondences spread across a WIDE range of
    viewing angles, not clustered like round 3's 3 points were (shoulder_pan
    -61 to +34deg) — hence 2 more points with the arm swung hard left/right.
  - Consolidated here into ONE 5-target run (instead of 2 separate
    round3-then-round4 runs) so all 5 points are captured in a single
    connected session, now that wrist_roll is actively held (see below) —
    round 3's original captures predate that hold, so recapturing all 5
    together gives one consistent dataset instead of mixing held and
    unheld wrist_roll data.
  - Round 6 (gripper forced to a fixed, non-closed jaw position): the
    agent needs to see the gripper's jaws in whatever state they'll
    actually be in during a real pick-and-place approach — round 3-5's
    captures left the gripper at whatever raw value it happened to power
    up at (closed in practice), so the "other side"/"grip point" pixel
    marks derived from those images describe a CLOSED gripper's geometry,
    not an approach-ready one. The jaws are a real moving joint relative
    to gripper_frame_link, so those two offset vectors do NOT carry over
    to a different jaw position unchanged — they'll need re-deriving from
    a fresh hand-marked point once an image at the new jaw position is in
    hand. Ted's call: a FULLY open gripper isn't realistic for how the
    jaws will actually look approaching an object, so this holds the jaw
    at GRIPPER_TARGET_RAW (currently 35% open, 35 out of the 0-100 raw
    range) instead — fixed for the whole run, same idea as the wrist_roll
    hold did for orientation.
  - Round 7 (+explicit Z target): targets now carry an explicit absolute
    Z (Z_TARGET_CM, base_link frame) instead of leaving Z "wherever the
    arm happened to be" at the start of each move — this both gives a
    deliberate, repeatable hover height above the mat (addressing the
    earlier Z-floor/mat-dragging concern) and means the 5-point set now
    spans genuinely different (x,y,z), not just (x,y) at ~mat height —
    useful for the eventual solvePnP calibration too, since that wants
    correspondences that aren't all coplanar.
  - Round 8 (+explicit start position): move1 kept struggling (hitting
    MAX_TOTAL_SECONDS_PER_MOVE without converging, or landing 8-9cm off
    target) across multiple runs, while moves 2-5 always converged
    cleanly. The pattern: move1 is the one move NOT chained from a nearby
    prior point -- it jumps from wherever the arm happened to be left at
    the START of the python process (an arbitrary, session-dependent
    pose, sometimes ~60cm and a large Z change away from point1) rather
    than a short hop like the others. Ted asked for a defined "neutral/
    rest" starting pose; no such pose is recorded anywhere in this
    project for the REAL arm (the sim project notes only a single joint
    datum -- shoulder_lift's real at-rest/horizontal-gripper angle is
    ~-103 deg -- not a full 5-joint pose), and the naive "all raw=0"
    midpoint configuration FKs to (39.1, 0.8, 23.5)cm -- elevated ~23cm
    above the mat and reaching ~39cm out, not an obviously compact/safe
    "resting" pose. Ted's offered alternative, grid-cm (36,15) (roughly
    mat-center), converts to base_link-cm START_POS_BASE_CM below and is
    both closer to the mat/Z_TARGET_CM height and closer to point1's
    target than the "neutral" math point -- so that's what's used. A
    dedicated "start" move now runs BEFORE move1 (same closed-loop/hold/
    capture machinery, own safety preview), so move1's starting pose is
    fixed and reproducible run to run instead of whatever the arm
    happened to be left at.
  - Round 9 (soft tilt bias toward level): Ted's diagram clarified that
    wrist_flex ("Wrist_Pitch") is one of three COUPLED joints (along with
    shoulder_lift/"Pitch" and elbow_flex) that jointly set the gripper's
    tilt as well as its reach -- unlike wrist_roll, which only spins about
    its own pointing axis and has zero effect on either. Ted asked for a
    SOFT preference toward a more level/horizontal gripper (never traded
    off against reaching the commanded position). Implemented as a
    null-space secondary objective: the 4-joint/3-position-constraint
    position-IK always has exactly one spare redundant direction at any
    pose; tilt_bias_step() nudges within just that direction (verified
    numerically to have ~zero effect on position tracking) toward
    gripper_tilt_rad()==0. Caught and fixed a real bug before shipping:
    the tilt metric initially (wrongly) assumed gripper_frame_link's local
    +X axis was the pointing direction (based on the finger-offset
    vectors' dominant +X component) -- verified instead, by perturbing
    wrist_roll alone and checking which local axis it actually spins
    about, that it's local +Z. First real run with this: tilt eased from
    -81.2deg (start) down to -45.8/-30.7/-28.8/-19.8/-13.8deg across
    moves 1-5 -- compounding nicely move to move, but several moves were
    still trending toward 0 when the plateau check ended them, i.e. a
    soft bias alone wasn't reliably reaching level even given a full
    move's worth of iterations.
  - Round 10 (tried, then reverted, a hard-level neutral waypoint; kept
    the +return-to-neutral end waypoint): Ted's read on Round 9's data --
    if the dedicated neutral/start pose itself were already level, the
    whole chained sequence would likely stay closer to level throughout.
    First attempt: a genuinely different IK (run_closed_loop_move_to_
    neutral(), since removed) that HARD-targeted tilt alongside position
    (4 equations -- x,y,z,tilt -- for the same 4 position-contributing
    joints, fully determined, no spare DOF to be "soft" with). Before
    shipping this to hardware, an offline simulation + grid search over
    every reachable joint combination at this neutral position (base_link
    radius ~17.9cm, Z=5cm) showed it CANNOT reach level at all -- best
    achievable is roughly -45 to -52deg, always with shoulder_lift pinned
    against its -100deg hard limit. A reach-distance sweep confirmed this
    is a genuine kinematic dead zone specific to this radius (level is
    comfortably reachable both closer in, ~8-12cm, and farther out,
    ~25-28cm -- which is why moves 1-5, all at 30-37cm radius, could get
    so close to level with just the soft bias). Given this, Ted chose to
    drop the hard-tilt constraint entirely and keep the neutral start/end
    waypoint on the same soft-bias machinery as moves 1-5 (preview_first_
    step/run_closed_loop_move + tilt_bias_step) -- no special-cased "hard
    level" functions remain in this file. The one change kept from this
    round is the new "end" waypoint: after move5, the arm returns to the
    same neutral target (soft-bias tilt, like everywhere else), so the
    run ends at a known, reproducible pose instead of wherever move5 left
    it.

Same safety posture as real_closed_loop_move.py: each move's FIRST step is
previewed against SAFETY_MAX_JOINT_DELTA_DEG before anything is sent, and a
single typed confirmation covers the whole sequence (not one prompt per move
— the whole point is not to leave gaps). If any move's preview trips the
safety cap, the script stops right there (sends nothing further) and
reports however many points it completed before that.
"""

import math
import sys
import time
import traceback

try:
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots import make_robot_from_config
except ImportError as _imp_e:
    print(f"[3PT] FAILED to import lerobot modules ({_imp_e}) — run this "
          f"in the same environment the earlier scripts ran in successfully.")
    sys.exit(1)

try:
    from so101_kinematics import forward_kinematics, jacobian_position, ARM_JOINT_NAMES, JOINT_LIMITS_RAD
except ImportError as _imp_e:
    print(f"[3PT] FAILED to import so101_kinematics.py ({_imp_e}) — make "
          f"sure it's in the same directory as this script.")
    sys.exit(1)

import numpy as np

PORT = "/dev/ttyACM1"
ROBOT_ID = "SO101_follower_arm"
CAMERA_INDEX = 4
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# All 5 targets, in capture order (point1..point5), chosen to spread the
# calibration set across the mat (rather than round 3's original narrower
# cluster).
#
# 2026-12-19 FINAL (after two false starts on the axis direction -- see
# fit_real_homography.py's own comment for the full history): Ted's
# explicit, final statement is origin (0,0) at the image's UPPER LEFT, X
# increasing left-to-right, Y increasing top-to-bottom. That IS
# fit_real_homography.py's original pairing, so these targets are back to
# the SAME base_link-cm values as this script's very first version of this
# 5-point set -- the intermediate run (done under the now-reverted,
# backwards convention, which had matched grid (3,3) etc. to within ~1cm
# under THAT convention) actually visited the wrong side of the mat under
# this final convention and needs to be redone:
#   point1: grid (3,3)   -> base_link-cm ( 8.67,-29.68)   radius 30.9cm
#   point2: grid (16,30) -> base_link-cm (34.26,-14.08)   radius 37.0cm
#   point3: grid (36,30) -> base_link-cm (32.28,  5.82)   radius 32.8cm
#   point4: grid (50,25) -> base_link-cm (25.93, 19.26)   radius 32.3cm
#   point5: grid (63,9)  -> base_link-cm ( 8.72, 30.62)   radius 31.8cm
# All comfortably within the arm's reach (point2 at 37.0cm is the largest,
# still well under the ~45cm max). All 5 are ABSOLUTE base_link-frame (x_cm,
# y_cm) targets; Z is now a separate explicit absolute target, Z_TARGET_CM
# below, applied to all 5 the same way (not per-point).
MOVE_TARGETS_CM = [
    (8.67,  -29.68),   # point1 — grid-cm (3,3)
    (34.26, -14.08),   # point2 — grid-cm (16,30)
    (32.28,   5.82),   # point3 — grid-cm (36,30)
    (25.93,  19.26),   # point4 — grid-cm (50,25)
    (8.72,   30.62),   # point5 — grid-cm (63,9)
]

# 2026-12-19 (Ted): "make the points include a Z level of 5 cm" -- absolute
# base_link-frame Z (NOT a delta/lift above wherever the arm starts). For
# reference, every capture so far has landed with the gripper at roughly
# Z=-1.7 to -4.1cm (mat/near-mat height), so +5cm is a real, deliberate lift
# off the mat (~7-9cm above those prior captures), not a trivial change.
Z_TARGET_CM = 5.0

# 2026-12-19 (Ted): dedicated, fixed starting position (see Round 8 history
# note above) -- grid-cm (36,15), the alternative Ted offered to a "neutral/
# rest" pose (which isn't recorded for this robot and whose naive math
# equivalent, all-raw=0, turned out to be an elevated/extended pose, not an
# obviously compact resting one). Converted to base_link-cm the same way
# MOVE_TARGETS_CM's grid-cm comments were converted (the rigid grid_cm<->
# base_link_cm transform fit from round 3's correspondences, computed
# offline, not by this script itself) -- base_link-cm (17.36, 4.34).
START_POS_GRID_CM = (36.0, 15.0)
START_POS_BASE_CM = (17.36, 4.34)

SAFETY_MAX_JOINT_DELTA_DEG = 8.0
PER_STEP_MAX_RAD = math.radians(3.0)
LOOP_PAUSE_S = 0.15
POS_TOL_M = 0.001
PLATEAU_WINDOW = 6
PLATEAU_EPS_M = 0.0003
MAX_TOTAL_SECONDS_PER_MOVE = 15.0  # raised from 8.0 -- these are bigger moves than round 2
IK_DAMPING = 0.05

# 2026-12-21 (Ted): wrist_flex ("Wrist_Pitch") isn't a free/harmless knob the
# way wrist_roll is -- wrist_roll only spins the gripper about its own
# pointing axis (zero effect on position OR tilt), but wrist_flex is one of
# three COUPLED joints (shoulder_lift/"Pitch", elbow_flex, wrist_flex) that
# all contribute to the gripper's overall tilt relative to the mat, same as
# they also help reach the commanded position. Ted wants the gripper to run
# a bit more horizontal/level on average, as a SOFT preference -- never at
# the cost of reaching the commanded (x,y,z), which stays the hard
# constraint. Mechanism: the position-IK below is 4 joints solving 3
# position constraints, so it always has exactly one spare (redundant)
# degree of freedom at every pose. TILT_BIAS_GAIN/TILT_BIAS_MAX_RAD size a
# small secondary step, computed in that redundant direction only (see
# tilt_bias_step()'s null-space projection), that nudges the pose toward
# gripper_tilt_rad()==0 (level) whenever slack is available, and does
# ~nothing when the IK is already using all 3 position DOF tightly (e.g.
# near a joint limit or a tricky reach). Set TILT_BIAS_GAIN to 0.0 to fully
# disable and recover the exact old (unbiased) behavior.
TILT_BIAS_GAIN = 0.4
TILT_GRAD_EPS_RAD = 1e-4
TILT_BIAS_MAX_RAD = 0.5 * PER_STEP_MAX_RAD

# 2026-12-19 (Ted): round 3's captures all came out at wrist_roll ~-86.6deg
# (sim convention, i.e. what's printed below) across 3 very different arm
# orientations -- never free to drift toward +90 -- strong evidence -90deg
# (not +90) is the actual intended hold point. Previously wrist_roll was just
# whatever the 5-DOF position-only IK pseudo-inverse happened to leave it at
# (a free variable, same as every other arm joint). From this round on it's
# held explicitly: position-IK below only solves the first 4 ARM_JOINT_NAMES
# (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex); wrist_roll is
# corrected toward this target separately, at the same per-step rate, same
# as how `gripper` has always been held fixed rather than left to the solver.
WRIST_ROLL_HOLD_RAD = math.radians(-90.0)
WRIST_ROLL_TOL_RAD = math.radians(0.5)

# 2026-12-19 (Ted): force the gripper to a fixed, HELD-OPEN-partway jaw
# position for this round, instead of leaving it at whatever raw value it
# happened to power up at (held fixed, unexamined, in every prior round).
# Raw gripper range is 0-100 (see lerobot_interface.py / real_closed_loop_
# move.py's own _JOINT_MIN_MAX_DEG; run_agent_in_sim.py's
# resolve_gripper_setpoints() derives OPEN/CLOSED from real teleop data as
# the MAX/MIN recorded raw gripper value respectively, so 100=open end /
# 0=closed end of that range). First attempt used the fully-open end (100)
# -- Ted's feedback: not realistic for how the jaws will actually look on a
# pick-and-place approach. Second attempt used half open (50). Ted's latest:
# 35% open (raw 35) instead.
GRIPPER_TARGET_RAW = 35.0
GRIPPER_PRE_OPEN_ITERS = 15   # ~2.25s of holding start pose while the jaw actuator moves, before any arm move starts

HOLD_ITERS = 10         # ~1.5s of continuous holding/resending after each move converges
CAPTURE_AT_ITER = 4     # grab the frame+FK partway through the hold, once things have settled a touch

_JOINT_MIN_MAX_DEG = {
    "shoulder_pan":  (-100, 100),
    "shoulder_lift": (-100, 100),
    "elbow_flex":    (-100, 100),
    "wrist_flex":    (-100, 100),
    "wrist_roll":    (-160, 160),
    "gripper":       (-10, 100),
}
_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def raw_obs_to_sim_radians(obs: dict) -> dict:
    out = {}
    for name in _ORDER:
        raw_val = obs[f"{name}.pos"]
        jmin, jmax = _JOINT_MIN_MAX_DEG[name]
        normalized = (raw_val + 100) / 200.0 if name != "gripper" else raw_val / 100.0
        out[name] = jmin + normalized * (jmax - jmin)
    out["wrist_roll"] -= 90.0
    return {k: math.radians(v) for k, v in out.items()}


def gripper_raw_to_sim_rad(raw_val: float) -> float:
    """Same gripper-specific raw<->degree mapping raw_obs_to_sim_radians/
    sim_radians_to_raw use inline, factored out so a target raw value (e.g.
    GRIPPER_TARGET_RAW) can be converted without needing a live observation."""
    jmin, jmax = _JOINT_MIN_MAX_DEG["gripper"]
    normalized = raw_val / 100.0
    return math.radians(jmin + normalized * (jmax - jmin))


def sim_radians_to_raw(sim_rad: dict) -> dict:
    out = {}
    deg = {k: math.degrees(v) for k, v in sim_rad.items()}
    deg["wrist_roll"] += 90.0
    for name in _ORDER:
        jmin, jmax = _JOINT_MIN_MAX_DEG[name]
        normalized = (deg[name] - jmin) / (jmax - jmin)
        raw_val = normalized * 200.0 - 100 if name != "gripper" else normalized * 100.0
        out[f"{name}.pos"] = raw_val
    return out


def read_arm_q(robot):
    """Fresh read (includes the camera frame too, since get_observation()
    bundles both): returns (raw_obs_dict, sim_rad dict, 5-elem q array, FK pos)."""
    obs = robot.get_observation()
    sim_rad = raw_obs_to_sim_radians(obs)
    q = np.array([sim_rad[name] for name in ARM_JOINT_NAMES])
    pos = forward_kinematics(q)[:3, 3]
    return obs, sim_rad, q, pos


def gripper_tilt_rad(q4):
    """How far the gripper's pointing direction is from horizontal/level, in
    radians (0 = level with the mat, +/-pi/2 = pointing straight up/down).
    Uses gripper_frame_link's local +Z axis as its reach/pointing direction --
    confirmed numerically (not assumed): perturbing wrist_roll by itself and
    checking which local axis the resulting rotation is about (it has to be
    the pointing axis, since per Ted's diagram wrist_roll only ever spins the
    gripper about that exact axis) comes back as local +Z, not +X. Rotated
    into the world frame by FK's own rotation matrix; wrist_roll's own value
    doesn't matter for this check since it only spins about this axis."""
    q5 = np.concatenate([q4, [WRIST_ROLL_HOLD_RAD]])
    T = forward_kinematics(q5)
    reach_dir = T[:3, 2]
    norm = np.linalg.norm(reach_dir)
    if norm < 1e-9:
        return 0.0
    return float(np.arcsin(np.clip(reach_dir[2] / norm, -1.0, 1.0)))


def tilt_bias_step(q4):
    """A small, SOFT secondary nudge toward a level/horizontal gripper
    (gripper_tilt_rad -> 0), computed entirely within the one redundant
    degree of freedom the 4-joint/3-position-constraint IK always has at a
    given pose -- so by construction it has (to first order) zero effect on
    position tracking. See the 2026-12-21 comment above TILT_BIAS_GAIN for
    why this is needed instead of just holding wrist_flex at a constant."""
    if TILT_BIAS_GAIN <= 0.0:
        return np.zeros(4)
    J = jacobian_position(np.concatenate([q4, [WRIST_ROLL_HOLD_RAD]]))[:, :4]
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (IK_DAMPING ** 2) * np.eye(3))
    N = np.eye(4) - J_pinv @ J  # null-space projector for these 4 joints

    base_tilt = gripper_tilt_rad(q4)
    grad = np.zeros(4)
    for i in range(4):
        q4_eps = q4.copy()
        q4_eps[i] += TILT_GRAD_EPS_RAD
        grad[i] = (gripper_tilt_rad(q4_eps) - base_tilt) / TILT_GRAD_EPS_RAD

    descent = -base_tilt * grad  # gradient descent on tilt**2
    secondary = N @ (TILT_BIAS_GAIN * descent)
    norm = np.linalg.norm(secondary)
    if norm > TILT_BIAS_MAX_RAD:
        secondary *= TILT_BIAS_MAX_RAD / norm
    return secondary


def preview_first_step(q0, pos0, target_pos):
    """Returns max_first_step_deg for a given ABSOLUTE target_pos (meters) —
    same preview real_closed_loop_move.py does, just factored out so it can
    run 3 times, once per move. Position-IK only drives the first 4 joints;
    wrist_roll's own (separately held) first-step correction is folded into
    the same max so the safety preview still reflects everything that will
    actually move on the first iteration. Also folds in the soft tilt-bias
    step (see tilt_bias_step()) so the preview reflects the true first-step
    motion, including the null-space nudge toward level."""
    J = jacobian_position(q0)[:, :4]
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (IK_DAMPING ** 2) * np.eye(3))
    dq0_4 = J_pinv @ (target_pos - pos0)
    dq0_4 = dq0_4 + tilt_bias_step(q0[:4])
    dq0_4 = np.clip(dq0_4, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)
    dq0_wrist = float(np.clip(WRIST_ROLL_HOLD_RAD - q0[4], -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD))
    max_abs_rad = max(float(np.max(np.abs(dq0_4))), abs(dq0_wrist))
    return float(np.degrees(max_abs_rad))


def run_closed_loop_move(robot, target_pos, gripper_sim_rad, move_label):
    """Same loop body as real_closed_loop_move.py's main(), minus the
    confirmation prompt and minus connect/disconnect — just the control
    loop itself. Returns (final_q, final_pos)."""
    start_time = time.time()
    err_window = []
    iteration = 0
    obs, sim_rad, q, pos = read_arm_q(robot)
    final_q, final_pos = q, pos
    while time.time() - start_time < MAX_TOTAL_SECONDS_PER_MOVE:
        obs, sim_rad, q, pos = read_arm_q(robot)
        final_q, final_pos = q, pos
        remaining = target_pos - pos
        err_m = float(np.linalg.norm(remaining))
        wrist_roll_err = WRIST_ROLL_HOLD_RAD - q[4]
        wrist_converged = abs(wrist_roll_err) <= WRIST_ROLL_TOL_RAD
        elapsed = time.time() - start_time
        tilt_deg = math.degrees(gripper_tilt_rad(q[:4]))
        print(f"[3PT]   {move_label} t={elapsed:.2f}s iter={iteration}: "
              f"pos={np.round(pos, 4).tolist()}  err={err_m*100:.3f}cm  "
              f"wrist_roll={math.degrees(q[4]):+.2f}deg (hold {math.degrees(WRIST_ROLL_HOLD_RAD):+.1f})  "
              f"tilt={tilt_deg:+.1f}deg (0=level, soft bias toward 0)")

        if err_m <= POS_TOL_M and wrist_converged:
            print(f"[3PT]   {move_label} converged (err={err_m*100:.3f}cm <= tol, "
                  f"wrist_roll within {math.degrees(WRIST_ROLL_TOL_RAD):.1f}deg of hold).")
            break

        err_window.append(err_m)
        if len(err_window) > PLATEAU_WINDOW:
            err_window.pop(0)
            # only treat position as "plateaued, move on" once wrist_roll has
            # also reached its hold -- otherwise a move that reaches position
            # faster than wrist_roll catches up would end before wrist_roll
            # ever gets there.
            if (err_window[0] - err_window[-1]) < PLATEAU_EPS_M and wrist_converged:
                print(f"[3PT]   {move_label} plateaued at err={err_m*100:.3f}cm — moving on.")
                break

        J = jacobian_position(q)[:, :4]
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (IK_DAMPING ** 2) * np.eye(3))
        dq4 = J_pinv @ remaining
        dq4 = dq4 + tilt_bias_step(q[:4])
        dq4 = np.clip(dq4, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)
        dq_wrist = float(np.clip(wrist_roll_err, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD))

        new_q = q.copy()
        new_q[:4] = q[:4] + dq4
        new_q[4] = q[4] + dq_wrist
        for i, name in enumerate(ARM_JOINT_NAMES):
            lo, hi = JOINT_LIMITS_RAD[name]
            new_q[i] = float(np.clip(new_q[i], lo, hi))

        new_sim_rad = {name: new_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
        new_sim_rad["gripper"] = gripper_sim_rad
        action = sim_radians_to_raw(new_sim_rad)
        robot.send_action(action)
        time.sleep(LOOP_PAUSE_S)
        iteration += 1
    else:
        print(f"[3PT]   {move_label} hit the {MAX_TOTAL_SECONDS_PER_MOVE:.0f}s hard cap "
              f"without converging/plateauing cleanly.")

    return final_q, final_pos


def hold_and_capture(robot, hold_q, gripper_sim_rad, out_path, move_label):
    """Continuously resend the converged target (never going silent) for
    HOLD_ITERS iterations; partway through, grab a fresh get_observation()
    (camera frame + joints together) and treat THAT as this point's official
    captured position+image."""
    hold_sim_rad = {name: hold_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
    hold_sim_rad["gripper"] = gripper_sim_rad
    hold_action = sim_radians_to_raw(hold_sim_rad)

    captured_pos_m = None
    captured_frame = None
    for hi in range(HOLD_ITERS):
        if hi == CAPTURE_AT_ITER:
            obs = robot.get_observation()
            sim_rad = raw_obs_to_sim_radians(obs)
            q_cap = np.array([sim_rad[n] for n in ARM_JOINT_NAMES])
            captured_pos_m = forward_kinematics(q_cap)[:3, 3]
            captured_frame = obs["overhead"]
            # 2026-12-19 (orientation diagnostic, per the round-2 lever-arm
            # finding): print wrist_roll (and the other arm joints) in
            # degrees at the EXACT moment of capture, every time, so we can
            # directly check afterward how much orientation actually varied
            # across the 3 captures this round, instead of only inferring it
            # from the fit residual like last time.
            deg = {k: math.degrees(v) for k, v in sim_rad.items()}
            tilt_deg_cap = math.degrees(gripper_tilt_rad(q_cap[:4]))
            print(f"[3PT]   {move_label} captured at hold iter {hi}: "
                  f"pos={np.round(captured_pos_m, 5).tolist()}  "
                  f"tilt={tilt_deg_cap:+.1f}deg (0=level)  "
                  f"joints(deg)={{shoulder_pan:{deg['shoulder_pan']:+.1f}, "
                  f"shoulder_lift:{deg['shoulder_lift']:+.1f}, "
                  f"elbow_flex:{deg['elbow_flex']:+.1f}, "
                  f"wrist_flex:{deg['wrist_flex']:+.1f}, "
                  f"wrist_roll:{deg['wrist_roll']:+.1f}}}")
        robot.send_action(hold_action)
        time.sleep(LOOP_PAUSE_S)

    try:
        import cv2
        ok = cv2.imwrite(out_path, cv2.cvtColor(captured_frame, cv2.COLOR_RGB2BGR))
    except ImportError:
        from PIL import Image
        Image.fromarray(captured_frame).save(out_path)
        ok = True
    if not ok:
        print(f"[3PT]   {move_label} FAILED to write {out_path}")
    else:
        print(f"[3PT]   {move_label} saved image to {out_path}")

    return captured_pos_m


def main():
    print(f"[3PT] connecting to port={PORT!r} id={ROBOT_ID!r}, camera index={CAMERA_INDEX}...")
    cfg = SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        cameras={
            "overhead": OpenCVCameraConfig(
                index_or_path=CAMERA_INDEX, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS,
            )
        },
    )
    robot = make_robot_from_config(cfg)
    robot.connect()
    print("[3PT] connected.")

    obs0, sim_rad0, q0, pos0 = read_arm_q(robot)
    print(f"[3PT] starting position (m): {pos0.tolist()}")
    print(f"[3PT] starting gripper raw value: {obs0['gripper.pos']:.1f} "
          f"(0=closed .. 100=open) — forcing to raw={GRIPPER_TARGET_RAW:.0f} "
          f"({GRIPPER_TARGET_RAW:.0f}% open) before anything else...")

    # Force the gripper to its held target and HOLD it there for a few
    # iterations before any arm move starts, so the jaw actuator has time to
    # actually get there — same "never go silent, resend every iteration"
    # posture as the rest of this script. Arm stays exactly at q0 throughout
    # (only the gripper command changes).
    gripper_sim_rad = gripper_raw_to_sim_rad(GRIPPER_TARGET_RAW)  # held fixed, for the whole rest of the script
    open_sim_rad = {name: q0[i] for i, name in enumerate(ARM_JOINT_NAMES)}
    open_sim_rad["gripper"] = gripper_sim_rad
    open_action = sim_radians_to_raw(open_sim_rad)
    for gi in range(GRIPPER_PRE_OPEN_ITERS):
        robot.send_action(open_action)
        time.sleep(LOOP_PAUSE_S)
    obs_after_open = robot.get_observation()
    print(f"[3PT] gripper raw value after {GRIPPER_PRE_OPEN_ITERS} hold iterations: "
          f"{obs_after_open['gripper.pos']:.1f} (target {GRIPPER_TARGET_RAW:.0f})")

    # Build the 5 absolute targets (meters): X,Y per-point from MOVE_TARGETS_CM,
    # Z the SAME explicit absolute height (Z_TARGET_CM) for all 5 — no longer
    # "whatever the arm's starting height happens to be."
    z_target_m = Z_TARGET_CM / 100.0
    targets_m = [np.array([tx / 100.0, ty / 100.0, z_target_m]) for tx, ty in MOVE_TARGETS_CM]
    print(f"[3PT] all 5 targets use Z={Z_TARGET_CM:+.1f}cm absolute (base_link frame)")

    # Dedicated "start" move (Round 8 — see module docstring): drive to a
    # FIXED, known position before move1 even gets previewed, instead of
    # move1 jumping from wherever the arm was left at process start. Round
    # 10 tried hard-targeting tilt=0 here too, but an offline check showed
    # this position is in a kinematic dead zone (best achievable is -45 to
    # -52deg, not 0) -- so this stays on the same position-only + soft-bias
    # functions moves 1-5 use (see module docstring, Round 10).
    start_target_m = np.array([START_POS_BASE_CM[0] / 100.0, START_POS_BASE_CM[1] / 100.0, z_target_m])
    max_deg_start = preview_first_step(q0, pos0, start_target_m)
    print(f"[3PT] start-move first-step preview: {max_deg_start:.2f}deg "
          f"(cap {SAFETY_MAX_JOINT_DELTA_DEG}deg)  target=grid{START_POS_GRID_CM}="
          f"base_link{START_POS_BASE_CM}cm, Z={Z_TARGET_CM:+.1f}cm (soft level bias)")
    if max_deg_start > SAFETY_MAX_JOINT_DELTA_DEG:
        print("[3PT] ABORTING before anything is sent — the start move alone exceeds the safety cap.")
        robot.disconnect()
        return

    # Preview move 1 from the START position (not from q0 — q0 is no longer
    # where move1 begins). This is informational only (the per-move preview
    # inside the loop below is what's actually safety-gated at that point);
    # since the start move hasn't run yet, this assumes it lands close to
    # its own target.
    max_deg_1 = preview_first_step(q0, start_target_m, targets_m[0])
    print(f"[3PT] move 1 first-step preview (from the start position): {max_deg_1:.2f}deg "
          f"(cap {SAFETY_MAX_JOINT_DELTA_DEG}deg)  target={MOVE_TARGETS_CM[0]}cm, Z={Z_TARGET_CM:+.1f}cm")

    print(f"\n[3PT] This will run a start move to grid{START_POS_GRID_CM}cm (soft level bias), "
          f"then {len(MOVE_TARGETS_CM)} moves back-to-back toward absolute targets "
          f"{MOVE_TARGETS_CM} cm (base_link XY) all at Z={Z_TARGET_CM:+.1f}cm (soft level bias "
          f"throughout), then a final return-to-neutral waypoint back at grid{START_POS_GRID_CM}cm "
          f"(soft level bias again) -- holding continuously between every one of "
          f"these (never going silent), capturing an image+FK position after each one converges/"
          f"plateaus. Each move's own first step is safety-checked just before it runs; if one "
          f"trips the cap, the script stops there and reports whatever points it got.")
    confirm = input(f"[3PT] Type exactly 'move it' to start (start + all {len(MOVE_TARGETS_CM)} + end), anything else aborts: ")
    if confirm.strip() != "move it":
        print("[3PT] Aborted by user input — nothing sent.")
        robot.disconnect()
        return

    # Run the start move itself, same closed-loop/hold/capture machinery as
    # every other point, so there's a verifiable image+FK showing where
    # "start" actually landed.
    final_q_start, final_pos_start = run_closed_loop_move(
        robot, start_target_m, gripper_sim_rad, "start")
    captured_pos_start = hold_and_capture(robot, final_q_start, gripper_sim_rad, "overhead_grip35_z5_start.png", "start")

    results = []
    if captured_pos_start is not None:
        results.append(("start", captured_pos_start, "overhead_grip35_z5_start.png"))
        cur_pos = captured_pos_start
    else:
        cur_pos = final_pos_start
    cur_q = final_q_start
    START_POINT_INDEX = 1
    for offset, target_pos in enumerate(targets_m):
        i = START_POINT_INDEX + offset
        label = f"move{i}"
        max_deg = preview_first_step(cur_q, cur_pos, target_pos)
        print(f"\n[3PT] {label}: target={MOVE_TARGETS_CM[offset]}cm  first-step preview={max_deg:.2f}deg")
        if max_deg > SAFETY_MAX_JOINT_DELTA_DEG:
            print(f"[3PT] ABORTING at {label} — exceeds the safety cap. "
                  f"{len(results)} point(s) captured so far.")
            break

        final_q, final_pos = run_closed_loop_move(robot, target_pos, gripper_sim_rad, label)
        out_path = f"overhead_grip35_z5_point{i}.png"
        captured_pos = hold_and_capture(robot, final_q, gripper_sim_rad, out_path, label)
        results.append((label, captured_pos, out_path))
        cur_pos = captured_pos if captured_pos is not None else final_pos
        cur_q = final_q
    else:
        # only runs if the for-loop completed without a safety-cap `break` --
        # i.e. all 5 moves actually ran -- same as every per-move safety
        # check elsewhere in this script.
        max_deg_end = preview_first_step(cur_q, cur_pos, start_target_m)
        print(f"\n[3PT] end (return-to-neutral): target=grid{START_POS_GRID_CM}cm  "
              f"first-step preview={max_deg_end:.2f}deg (cap {SAFETY_MAX_JOINT_DELTA_DEG}deg) "
              f"(soft level bias)")
        if max_deg_end > SAFETY_MAX_JOINT_DELTA_DEG:
            print(f"[3PT] ABORTING at end — exceeds the safety cap. "
                  f"{len(results)} point(s) captured so far.")
        else:
            final_q_end, final_pos_end = run_closed_loop_move(
                robot, start_target_m, gripper_sim_rad, "end")
            captured_pos_end = hold_and_capture(
                robot, final_q_end, gripper_sim_rad, "overhead_grip35_z5_end.png", "end")
            results.append(("end", captured_pos_end, "overhead_grip35_z5_end.png"))

    print("\n" + "=" * 60)
    print("[3PT] SUMMARY — paste this whole block back, plus all the saved images:")
    for label, pos, out_path in results:
        if pos is None:
            print(f"  {label}: capture failed")
            continue
        print(f"  {label}: image={out_path}  "
              f"base_link position (m) = ({pos[0]:+.5f}, {pos[1]:+.5f}, {pos[2]:+.5f})  "
              f"(cm) = ({pos[0]*100:+.3f}, {pos[1]*100:+.3f}, {pos[2]*100:+.3f})")
    print("=" * 60)

    robot.disconnect()
    print("[3PT] disconnected cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[3PT] FAILED with an exception:")
        traceback.print_exc()
        sys.exit(1)