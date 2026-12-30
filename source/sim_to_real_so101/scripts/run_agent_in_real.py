#!/usr/bin/env python3
"""
run_agent_in_real.py — same 7-waypoint run as
capture_3_points_closed_loop.py (start, move1-5, end), but with two changes
Ted asked for:

  1. The GRIP POINT is no longer FK. It's the real, vision-measured midpoint
     of the 3 blue dots marked on the gripper (the hinge + 2 fingertips),
     detected fresh off the overhead camera every stage and converted to
     base_link-cm. This is now what counts as "have we arrived" and what's
     shown to the decision-maker below -- see VISION PIPELINE.

  2. HOW to get from here to each target is no longer a single closed-form
     IK call straight to the final target. It's an Anthropic-API-driven
     agent loop (Claude, vision + tool-calling), mirroring run_agent_in_
     sim.py's architecture one-for-one -- see AGENT LOOP below.

WHY FK ISN'T GONE, JUST DEMOTED
------------------------------------------------------------------------------
Reaching an (x,y,z) target still requires mapping a Cartesian delta into 5
joint commands -- that's what jacobian_position()/forward_kinematics() do,
and there's no vision-based substitute for that without a depth-aware
camera model this project doesn't have. What changes is WHAT COUNTS AS
"have we arrived" and WHAT'S SHOWN TO THE DECISION-MAKER: previously both
were FK; now both are the vision-measured grip point. FK still drives every
low-level joint command underneath, exactly as before (preview_first_step/
run_closed_loop_move are untouched from capture_3_points_closed_loop.py).

VISION PIPELINE: pixel -> grid-cm -> base_link-cm
------------------------------------------------------------------------------
detect_blue_dots() thresholds the overhead frame for the same blue marker
color used throughout this project's hand-marking rounds, filters by a
plausible single-dot pixel area (15-90px, tuned against the 2026-12-21
7-image run), and -- when more than 3 candidates survive that filter (the
gripper's grey/white plastic + lighting occasionally produces 1-2 false-
positive blue-ish blobs elsewhere in frame, confirmed against that same
7-image run) -- keeps the tightest mutually-close triplet (the 3 real marks
sit close together on the gripper; false positives don't cluster with
them). Each surviving dot's pixel centroid goes through fit_real_
homography.py's exact pixel->GRID-cm homography (reproduced here so this
file has no import dependency on that script) and then through
_GRID_TO_BASE_R/_T (grid-cm -> base_link-cm, refit here via Kabsch from the
6 already-known grid<->base_link correspondences this project has
established -- START_POS_GRID_CM/BASE_CM plus the 5 MOVE_TARGETS_CM pairs;
residual <0.01cm, R/det(R)=-1 consistent with the earlier round-3 fit). The
midpoint of however many dots survive (ideally 3, sometimes fewer if the
gripper's partly out of frame -- see KNOWN LIMITATIONS) is the "grip point".

KNOWN LIMITATIONS (same honesty bar as fit_real_homography.py's own caveat)
------------------------------------------------------------------------------
  - Z is NOT vision-measured. The homography is a flat (z=0 / mat-plane)
    model; a point hovering above the mat gets misprojected by an amount
    that grows with height and viewing angle (documented at length earlier
    in this project). Rather than trust a height-dependent-wrong Z, every
    target's Z stays the same fixed, explicit Z_TARGET_CM this whole
    project has used -- only X,Y are vision-corrected.
  - When the gripper is partly or fully out of frame (confirmed to happen
    at point1/point5 in the most recent FK-only run -- a viewing-angle/
    reach-distance limitation, not a detection bug), fewer than 3 (down to
    0) dots are found. With 0, that stage has no vision position at all
    (clearly flagged in the log and in what's shown to Claude, which is
    told to move cautiously or wait rather than trust a number that
    doesn't exist); with 1-2, the midpoint of whatever's visible is used,
    also flagged with a dot count.
  - Checked directly against the 2026-12-21 FK-only run's own 7 captured
    images before writing this file: vision grip point vs. that run's FK
    position differ by roughly 1-5cm depending on pose (closest: point2 at
    1.1cm; farthest: point4 at 5.1cm). This is EXPECTED, not a bug to
    chase -- they're not measuring the same physical reference point to
    begin with (FK reports gripper_frame_link's origin; vision reports the
    midpoint of the hinge + 2 fingertip marks, a different point on the
    gripper by construction), compounded by the flat-homography height
    error above. It's the whole reason Ted asked to switch grip-point
    definitions.

AGENT LOOP -- ported from run_agent_in_sim.py (same model, same API, same
tool-calling pattern), trimmed to what this fixed-waypoint task needs
------------------------------------------------------------------------------
Only 2 tools (vs. that script's 5): no locate_object (there's no cylinder/
cup to find -- every target here is an already-known absolute (x,y) in
base_link-cm, told to the model directly), no open_gripper/close_gripper
(the jaw stays fixed at GRIPPER_TARGET_RAW the whole run, same as the
FK-only script). Just:
  move_relative(dx_cm, dy_cm) -- clamped to +/-MOVE_CLAMP_CM per axis,
    applied to the CURRENT VISION-MEASURED grip point (not FK) to get the
    next absolute target, then executed via the existing closed-loop IK
    mover exactly as before (preview_first_step safety-checked first,
    exactly as every other move in this project).
  done(believed_close) -- ends this waypoint's stage loop early, moving on
    to the next waypoint. Does not itself decide anything beyond that.
One Claude call per STAGE, not per physics/control tick -- same QUERY RATE
reasoning as run_agent_in_sim.py's own docstring (~10-50x cheaper than
re-querying every control-loop iteration, and a wrong move_relative is
corrected at the NEXT stage once its consequence is visible, same as a
person would). Up to MAX_STAGES_PER_WAYPOINT stages before forcing a
move-on regardless, so a confused agent can't stall the whole run.

REAL-HARDWARE SAFETY (unchanged bar from every other script in this project)
------------------------------------------------------------------------------
Every move_relative, however it was decided, still goes through preview_
first_step() against SAFETY_MAX_JOINT_DELTA_DEG before a single joint
command is sent -- an LLM choosing the target doesn't relax this at all. A
rejected move is reported back to the model as a tool_result (not executed,
not a crash) so it can try something smaller instead. While waiting on the
Anthropic API (typically 1-4s), a background thread keeps RESENDING the
arm's last commanded hold action every LOOP_PAUSE_S -- the real-hardware
equivalent of run_agent_in_sim.py's simulation_app.update() heartbeat
(there it kept the sim's render loop alive; here it keeps the physical
servos from going slack/drooping during the wait, same "never go silent"
posture as the rest of this project).

ONE BEHAVIORAL DIFFERENCE FROM capture_3_points_closed_loop.py: that script
aborts the WHOLE remaining run the instant one move's safety preview trips
the cap. This script does not -- a rejected move_relative is just reported
back to the agent as "not executed" for that one stage, and the waypoint's
stage loop continues (the agent can propose a smaller correction, or call
done() and move on). The per-move safety floor itself is identical; only
"what happens after a rejection" differs, intentionally, since an agent
mid-reasoning can react to that feedback in a way a fixed waypoint list
can't.

PICK-AND-PLACE MODE (2026-12-21, added per Ted: "lets make run agent in real
act like the lerobot rollout script. we want it to pick the cylinder and
place it in the cup, wherever they are. after placing the cylinder, we want
the arm to go back to neutral. if the cylinder is taken out of the cup, the
arm starts again.")
------------------------------------------------------------------------------
This is now the DEFAULT mode (--mode pick_place); the original fixed-7-
waypoint tour above is still available via --mode waypoint_tour and is
otherwise untouched by anything below.

Ported from run_agent_in_sim.py's cylinder->cup task (same tools, same
system-prompt reasoning, same lift-test grasp-verification technique), per
Ted's explicit ask to carry over "the grip confirmation, the movement to the
cup." Three assumptions I'm making here, since the control-loop-paradigm /
reference-script / success-detection questions went unanswered:
  (1) Claude keeps deciding each move step-by-step, exactly like every other
      agent loop in this project -- no separate scripted/deterministic grasp
      sequence.
  (2) run_agent_in_sim.py itself IS the "lerobot rollout script" reference --
      there's no other external script this project has that fits that
      description.
  (3) Grasp success / cylinder-removed-from-cup detection is vision-based,
      since real hardware (like sim's own agent-facing design, which
      deliberately gives the AGENT no ground truth either) has no ground
      truth to check against. The hidden GRASP-VERIFY ground-truth probe
      sim uses for ITS OWN logging/scoring has no real-hardware equivalent
      and is NOT ported -- only the agent-facing lift-test instruction is
      (sim's own system prompt was already written to match what the real
      robot would have to do).

locate_object(object, pixel_col, pixel_row) -- NEW tool, reusing the exact
  same pixel->grid-cm->base_link-cm chain already in this file (VISION
  PIPELINE above). Mirrors sim exactly: the AGENT itself picks the pixel by
  looking at the image (no separate automated cylinder/cup detector feeds
  the active task) -- that's the thing being tested.
move_relative(dx_cm, dy_cm, dz_cm) -- now 3-axis (was dx/dy only, fixed Z,
  in the waypoint tour). Z is extended with the SAME 2026-12-21 fix as x/y:
  the new target is computed from FK's own true current position, not an
  assumed/accumulated one.
open_gripper() / close_gripper() -- NEW tools. GRIPPER_OPEN_RAW/
  GRIPPER_CLOSED_RAW below are PLACEHOLDERS -- I don't know this cylinder's
  real diameter or this gripper's raw-value calibration, so these need
  real-hardware verification/adjustment before a grasp attempt is trusted,
  same iterate-from-real-data pattern as GRIPPER_TARGET_RAW/Z_TARGET_CM
  before them.
GRASP_Z_CM / CARRY_Z_CM / PLACE_Z_CM -- PLACEHOLDERS for the same reason --
  I don't have this project's real cylinder height or cup depth. Flagged
  loudly here and in the chat reply that shipped this.
Passive monitoring (cylinder removed from cup -> restart) uses a cheap
  automated HSV color-blob check (_CYLINDER_HSV_LO/HI, _CUP_HSV_LO/HI) run
  on a timer, NOT the LLM -- polling the agent every second to watch for
  removal would be slow and needlessly expensive. These colors are
  PLACEHOLDERS too (carried over from sim's green-cylinder/yellow-orange-cup
  objects) -- verify against a real frame and retune exactly like
  _BLUE_HSV_LO/HI were.

Usage:
    export ANTHROPIC_API_KEY=...   # never pass the key itself as a CLI flag
    python3 run_agent_in_real.py \\
        [--mode pick_place|waypoint_tour] \\
        [--model claude-sonnet-5-5] [--max_stages_per_waypoint 8] \\
        [--move_clamp_cm 10.0]
"""

import argparse
import base64
import math
import os
import sys
import threading
import time
import traceback
from itertools import combinations

import numpy as np
import cv2

try:
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots import make_robot_from_config
except ImportError as _imp_e:
    print(f"[VAGENT] FAILED to import lerobot modules ({_imp_e}) — run this "
          f"in the same environment the earlier scripts ran in successfully.")
    sys.exit(1)

try:
    from so101_kinematics import forward_kinematics, jacobian_position, ARM_JOINT_NAMES, JOINT_LIMITS_RAD
except ImportError as _imp_e:
    print(f"[VAGENT] FAILED to import so101_kinematics.py ({_imp_e}) — make "
          f"sure it's in the same directory as this script.")
    sys.exit(1)

try:
    import anthropic
except ImportError:
    print("[VAGENT] FAILED to import the 'anthropic' package. Install it with: "
          "pip install anthropic --break-system-packages")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# Hardware / arm constants -- identical to capture_3_points_closed_loop.py
# ─────────────────────────────────────────────────────────────────────────────
PORT = "/dev/ttyACM1"
ROBOT_ID = "SO101_follower_arm"
CAMERA_INDEX = 4
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Same 5 targets + start/end neutral position as capture_3_points_closed_
# loop.py -- see that file's own module docstring for the full history of
# how these were chosen. Reproduced here verbatim so this file has no
# import dependency on that one.
MOVE_TARGETS_CM = [
    (8.67,  -29.68),   # point1 — grid-cm (3,3)
    (34.26, -14.08),   # point2 — grid-cm (16,30)
    (32.28,   5.82),   # point3 — grid-cm (36,30)
    (25.93,  19.26),   # point4 — grid-cm (50,25)
    (8.72,   30.62),   # point5 — grid-cm (63,9)
]
Z_TARGET_CM = 5.0
# 2026-12-21: moved from grid-cm (36,15) [base_link (17.36,4.34)] to grid-cm
# (36,35) per Ted -- the old point sits right at the ~17.9cm-reach kinematic
# dead zone (repeatedly tripped the divergence guard / plateaued far off
# target across every real run so far). (36,35) is a materially different
# reach (~37.8cm vs ~17.9cm) and far from any FOV edge (~14cm from the
# nearest edge of the camera's visible area, vs. the FOV guard's 1cm
# minimum) -- a clean test of whether 'start'/'end' converge normally once
# off that specific spot.
START_POS_GRID_CM = (36.0, 35.0)
START_POS_BASE_CM = (37.26, 6.31)

# 2026-12-22 (Ted): a SEPARATE, closer-in "folded up at rest" neutral position
# for PICK-AND-PLACE mode specifically, now that the azimuth-sign bug and the
# tilt-convergence-gate stall (the two things the stretched-out START_POS_*
# above was a workaround for) are both fixed. Deliberately kept as its own set
# of constants rather than overwriting START_POS_GRID_CM/BASE_CM/Z_TARGET_CM
# above -- those three stay exactly as they were so waypoint_tour mode (its
# own move1-5 calibration and its start/end waypoints) is untouched by this.
# Values below are read directly off the robot: Ted physically posed the arm
# folded up at rest, then main() printed "starting position (m)" from the very
# first observation after connecting, before anything was commanded --
# base_link (0.13472653929614764, 0.012069641499591449, -0.011093703131701507) m
# = (13.47, 1.21, -1.11) cm. The grid-cm figure is the same point run through
# base_cm_to_grid_cm() (display only -- the actual move target is base_link-cm).
NEUTRAL_POS_GRID_CM = (33.26, 10.83)
NEUTRAL_POS_BASE_CM = (13.47, 1.21)
NEUTRAL_Z_CM = -1.11  # measured, not chosen -- this folded pose's gripper height came out a hair
                      # below the calibrated mat-surface zero, essentially resting on the mat.

SAFETY_MAX_JOINT_DELTA_DEG = 8.0
PER_STEP_MAX_RAD = math.radians(3.0)
LOOP_PAUSE_S = 0.15
POS_TOL_M = 0.001
PLATEAU_WINDOW = 6
PLATEAU_EPS_M = 0.0003
MAX_TOTAL_SECONDS_PER_MOVE = 15.0
IK_DAMPING = 0.05

# Two-stage "aim, then translate" move (2026-12-21, Ted, from the labeled SO-101
# joint diagram: "stage 1 is to get the rotation, the wrist pitch, the wrist
# roll, and the jaw hinges correct. then use the pitch and the elbow hinges
# along with the wrist pitch to move the jaw into position. then grasp") --
# used ONLY for the PRE-grasp approach to the cylinder (see
# run_closed_loop_move_staged below), not for carrying the grasped cylinder
# to the cup, which keeps the original combined run_closed_loop_move. Why:
# the combined 4-DOF solve rotates shoulder_pan (base yaw) WHILE ALSO closing
# the reach/height gap, which traces a curving, diagonal path into the
# cylinder -- rotating the base changes the gripper's x,y even if that
# wasn't the intent of a given move. Locking shoulder_pan to the target's
# azimuth FIRST, then translating with shoulder_lift+elbow_flex+wrist_flex
# only (shoulder_pan held fixed, excluded from that solve), makes the final
# approach a straight push within an already-aimed vertical plane -- exactly
# the "approach directly, don't sidle up from an angle" discipline the system
# prompt now teaches (see APPROACH_Z_CM's comment above), applied at the
# motor-control level instead of only through LLM guidance.
AIM_PAN_TOL_RAD = math.radians(1.0)
AIM_TILT_TOL_RAD = math.radians(2.0)
AIM_HEIGHT_TOL_M = 0.005  # 0.5cm -- stage 1's height target, see 2026-12-21 redesign below.
STAGE1_MAX_SECONDS = 5.0

# 2026-12-21, Ted (after seeing wrist_flex repeatedly pin against its real joint limit on
# hardware): stage 1 as first built only drove pan/tilt/wrist_roll and left shoulder_lift/
# elbow_flex completely untouched, so stage 2 had to close the ENTIRE radius gap AND height gap
# in one shot -- at an extended, low reach that meant asking wrist_flex to hold a tilt angle
# beyond what it can physically turn to. Ted's redesign: stage 1 should ALSO settle height (to
# the move's target z) BEFORE the arm extends outward at all, using the same (r, z) 2-DOF
# machinery stage 2 already has, just targeting (current r, target z) instead of (target r,
# target z) -- i.e. rise/sink in place first, perfectly aimed and level, THEN push straight out
# to the target radius with height (and tilt) already settled. This way stage 2 only ever has to
# solve a clean, nearly-planar radius extension, which is a far smaller ask of wrist_flex than
# fixing height AND radius AND tilt all at once from a bad starting point.

# 2026-12-21, Ted: two rounds of "seemed to get stuck" on real hardware traced back to the
# same underlying bug in stage 2 (translate), not just a tuning problem. First symptom: with
# NO tilt objective at all, every translate let tilt run far off level (a stage logged -2deg
# to -22deg in six iterations), handing stage 1 a huge tilt error to fix on every subsequent
# move and starving it of its whole time budget. First fix attempt: stack a down-weighted
# tilt row onto the 3-DOF [shoulder_lift, elbow_flex, wrist_flex] position Jacobian. That made
# things WORSE in a different direction (height repeatedly sinking into the mat even on moves
# that commanded a climb) -- because the real bug is structural, not a weighting problem.
#
# With shoulder_pan held fixed, x and y are NOT independently reachable by the remaining 3
# joints at all: for ANY shoulder_lift/elbow_flex/wrist_flex, the end effector stays in the
# single vertical half-plane at azimuth=shoulder_pan, so x=r*cos(pan), y=r*sin(pan) for
# whatever radius r the other joints produce -- only radius and height are real, independent
# degrees of freedom there. Solving 3 joints against a full (x,y,z) Cartesian target (as both
# the plain and tilt-augmented versions did) is therefore asking for 3 outputs from a system
# that only has 2 independently controllable directions -- a true (not just ill-conditioned)
# rank-2-in-3 singularity, and stacking a 4th tilt row on top of THAT made the damped
# least-squares solve even less predictable, not more.
#
# Correct fix: stop asking for (x,y,z) and solve for the two quantities that actually ARE
# independent given a fixed azimuth -- radius and height -- using just shoulder_lift and
# elbow_flex (a proper, well-posed 2-DOF-to-2-target system). wrist_flex is freed up entirely
# for its own job: leveling tilt, via the same single-joint Newton step stage 1 already uses
# (see _wrist_flex_tilt_correction_step), with no position responsibility and no interaction
# with the (r, z) solve at all.

# Soft tilt bias toward level -- same mechanism/values as capture_3_points_
# closed_loop.py's Round 9 (see that file for the full derivation).
# 2026-12-22 (Ted, after a return-to-neutral plateaued 9.2cm short of the actual neutral position
# while tilt swung from -5.8deg to -26.2deg mid-move): "keeping the wrist pitch horizontal is
# messing up the robot movements. let's try not keeping the wrist pitch horizontal. wrist roll
# should remain -90 degrees." Turned OFF (gain=0) at that point.
#
# 2026-12-22 (Ted, later the same day, after a run with the bias fully OFF): with NOTHING pulling
# wrist_flex toward level, tilt free-floated to -85..-90deg on ordinary aim/translate moves (not
# just the earlier dead-zone cases) -- which broke two things at once: (1) the blue marker dots
# rotate out of the overhead camera's view somewhere around there, so grip_point lost tracking
# for almost the entire run (mitigated separately by the FK-fallback substitution -- see
# using_fk_fallback -- but that's a workaround, not a fix for the root tilt drift); (2) far worse,
# the DIVERGENCE GUARD aborts any move with |tilt| > TILT_ABORT_DEG (30deg) -- every real move was
# blowing straight through that, tripping the guard almost immediately, and after
# MAX_DIVERGENCES_PER_WAYPOINT (2) trips the whole attempt gave up, well before ever reaching the
# cylinder. Full gain=0.4 was too strong (actively fought the position solve, caused the wrist_flex
# joint-limit stalls and the 9.2cm-short return-to-neutral plateau above); gain=0.0 is too weak
# (no ceiling on tilt drift at all). Ted: "let's bring back a weaker tilt bias" -- splitting the
# difference at roughly a third of the original gain, aiming to keep tilt within a band that
# neither fights the position solve into a stall nor lets it run out past the divergence guard's
# 30deg cap. This is a first guess, not a measured value -- worth checking against the next run's
# own tilt numbers and adjusting up (if tilt still blows past 30deg) or down (if stalls/joint-limit
# hits return) from here. tilt_bias_step() already short-circuits to all-zeros below when this is
# <=0, so a future return to OFF is still just this one constant. wrist_roll itself is a completely
# separate hold mechanism (WRIST_ROLL_HOLD_RAD/dq_wrist below) and is NOT affected by this -- it
# still actively holds -90deg regardless of this gain.
TILT_BIAS_GAIN = 0.15
TILT_GRAD_EPS_RAD = 1e-4
TILT_BIAS_MAX_RAD = 0.5 * PER_STEP_MAX_RAD

WRIST_ROLL_HOLD_RAD = math.radians(-90.0)
WRIST_ROLL_TOL_RAD = math.radians(0.5)

GRIPPER_TARGET_RAW = 35.0
GRIPPER_PRE_OPEN_ITERS = 15

HOLD_ITERS = 10
CAPTURE_AT_ITER = 4

_JOINT_MIN_MAX_DEG = {
    "shoulder_pan":  (-100, 100),
    "shoulder_lift": (-100, 100),
    "elbow_flex":    (-100, 100),
    "wrist_flex":    (-100, 100),
    "wrist_roll":    (-160, 160),
    "gripper":       (-10, 100),
}
_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# ─────────────────────────────────────────────────────────────────────────────
# Agent / Anthropic API constants
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL = "claude-sonnet-5-5"  # check docs.claude.com/en/docs/about-claude/models --
                                      # models are retired/renamed over time, same caveat
                                      # run_agent_in_sim.py's own docstring gives.
DEFAULT_API_KEY_ENV = "ANTHROPIC_API_KEY"
# 2026-12-21 (Ted's first real run): lowered 10.0 -> 6.0 after move1 diverged
# badly on repeated full-clamp (+/-10cm) jumps -- see DIVERGENCE GUARD below
# for the full writeup. A smaller clamp means more stages to cross the same
# distance, but each individual jump lands somewhere much less likely to be
# a kinematic surprise.
DEFAULT_MOVE_CLAMP_CM = 6.0
DEFAULT_MAX_STAGES_PER_WAYPOINT = 8

# DIVERGENCE GUARD -- added 2026-12-21 after Ted's first real run of this
# script. That run's own log is the evidence: during waypoint 'move1', three
# consecutive move_relative calls each landed FAR from their commanded delta
# (e.g. stage 1 commanded (+0.43,-10)cm but the FK position actually moved by
# roughly (+2,-8)cm AND ALSO climbed in Z from 11.5cm to 14.4cm, even though
# Z_TARGET_CM is fixed at 5cm the whole run and nothing ever asks for a Z
# change), while tilt climbed 6.4deg -> 15.5deg -> 25.2deg -> 47.3deg over
# those same three calls. By 'move2' elbow_flex was pinned at +96.3/96.4deg
# (right at its ~96.8deg hard limit), tilt had reached +60.8deg, and the FK
# position FROZE IDENTICALLY across move2/move3/move4 -- the arm was
# physically stuck and the gripper had rotated up out of the camera's view
# (0/3 dots from move2 onward), with no way to recover until Ted Ctrl-C'd.
# This is the same joint-limit dead-zone mechanism this project already
# found during the Round 10 investigation (see capture_3_points_closed_
# loop.py's own module docstring) -- except reached from an ad hoc
# agent-chosen intermediate position instead of one of the pre-validated
# fixed waypoints, with the soft tilt-bias (tuned for THOSE waypoints, not
# arbitrary agent deltas) fighting the primary position correction the whole
# way there. SAFETY_MAX_JOINT_DELTA_DEG only gates the FIRST step of any one
# move -- it says nothing about where 6-13 iterations of closed-loop
# convergence end up, which is exactly how this crept up over the course of
# 'move1' without ever tripping that check.
#
# Fix: after EVERY executed move_relative, check the resulting tilt and Z
# against fixed bounds. If either is blown out, the waypoint is diverging --
# don't let the agent keep digging in the SAME bad direction. Immediately
# command a direct (non-agent) closed-loop move back to this WAYPOINT's own
# entry position (its FK position when this waypoint's stage loop started,
# which is by definition not diverged -- either the previous waypoint's good
# end state, or the robot's own start pose), and report the recovery in the
# final SUMMARY so it's never silently hidden.
#
# 2026-12-21 UPDATE (Ted's second real run, with the guard active): it fired
# exactly as intended at 'move1' stage 1 (tilt +8.5deg, Z-drift 7.2cm) and
# recovered cleanly in under a second -- no repeat of the stuck/pointing-up
# failure. But the first version of this guard ENDED THE WAYPOINT right
# there, which meant 'move1' recovered and then simply quit with 7 of its 8
# stages unused, never getting anywhere near its real target. That same run
# showed move2/move3/move4 converging nicely (within 0.4-2.4cm) via this
# exact agent loop -- proof a single bad intermediate target doesn't mean
# the waypoint itself is unreachable. So: a single trip now recovers and
# CONTINUES the stage loop from the safe position, letting the agent use its
# remaining budget to try again (presumably more cautiously, since the
# tool_result tells it what happened). Only after MAX_DIVERGENCES_PER_
# WAYPOINT trips on the SAME waypoint do we conclude this is more likely a
# genuine kinematic dead zone (like the 'start'/'end' waypoint's own
# well-documented one) than a one-off bad move, and give up on it.
TILT_ABORT_DEG = 30.0      # even the worst dead-zone-affected waypoints in this project's
                           # FK-only runs stayed under this (worst seen: -19.6deg in the
                           # Round 10 investigation); past it, something is actively going wrong
Z_DRIFT_ABORT_CM = 6.0     # Z_TARGET_CM is fixed and never asked to change -- this many cm of
                           # drift from it means the IK is not tracking the fixed-Z target at all
MAX_DIVERGENCES_PER_WAYPOINT = 2

# 2026-12-22 (Ted, after a hardware log showed a "pp-recover" divergence-recovery move sit
# frozen at the EXACT SAME position for 7 straight iterations -- err=30.564cm, completely
# unchanged, tilt pinned at +24.3deg -- while the tool_result text still told the model it had
# "recovered back to a safe position"): a single long-distance 4-DOF Jacobian move away from an
# extreme, heavily tilted, near-max-reach pose (typically exactly the kind of pose that tripped
# the guard in the first place) can land in a joint-limit corner where every DOF's locally
# computed correction gets clipped straight back to where it already was -- real kinematic
# gridlock, not an ordinary plateau (an ordinary plateau still makes real, if incomplete,
# progress -- several cm, as seen routinely elsewhere in this file). See move_to_target_robust()
# below, which every "drive back to a known target and actually get there" call site now goes
# through instead of calling run_closed_loop_move directly and accepting whatever it plateaus at.
#
# 2026-12-22 UPDATE (Ted, after a later run's own return-to-neutral plateaued 8-20cm short,
# having made real but incomplete progress the whole way -- not the frozen-solid case above, just
# an ordinary plateau that happened to land a long way short): "have the return to neutral go back
# entirely to the neutral position" -- a single escape retry isn't always enough either. Generalized
# into a bounded multi-round retry: each round tries the direct move, and if that's not within
# tolerance yet, lifts clear first (same reasoning as the lift-first escape -- climbing is usually
# the one direction NOT blocked by whatever extended/tilted joint-limit situation is holding it
# back) before the next round's direct attempt. Keeps going until it's actually there or the round
# budget runs out, rather than accepting the first plateau as "good enough."
MOVE_TO_TARGET_MAX_ROUNDS = 4   # direct-move-then-lift-and-retry rounds move_to_target_robust will
                                # spend trying to actually reach a target before giving up and
                                # reporting honestly that it couldn't
RECOVER_OK_TOL_M = 0.03         # how close to a target counts as "actually there" when reporting
                                # back -- generous on purpose (plenty of ordinary, accepted plateaus
                                # elsewhere in this file land a couple cm short of their exact
                                # target), this is about genuinely getting back near a known
                                # position, not demanding sub-cm precision

# CLIMB STALL GUARD -- added 2026-12-21 (pick-and-place mode only) after Ted's run: "managed to pick
# up the cylinder, but then got it only half way over to the cup before the arm stopped and dropped
# the cylinder." That run's own log is the evidence, and it's NOT a cup-identification failure --
# locate_object(cup) succeeded fine, once, at stage 26, landing on (+20.99,+26.77)cm. The real
# problem starts right after: the grasp happened in an extreme, edge-of-reach spot (FK x,y around
# (14,-34)cm -- the SAME region that had been rejecting moves via the FOV guard and showing only
# 1/3 blue dots for most of the approach, i.e. right at the edge of both the robot's comfortable
# reach AND the camera's view). From there, every subsequent move_relative that asked to climb
# (dz=+6cm, repeatedly) barely moved Z at all or, worse, Z kept DROPPING: 6.94cm -> 2.45cm -> 2.05cm
# -> 0.25cm -> 0.09cm across stages 25-30, ending with the cylinder dragging on the mat, not carried
# -- the same kinematic-dead-zone symptom already documented elsewhere in this project (a joint
# limit the IK can't climb out of from this particular reach/orientation), just never caught here.
# It was never caught because the EXISTING divergence guard only checks tilt (stayed under
# TILT_ABORT_DEG=30, peaking around 18deg) and absolute Z bounds (Z_SAFE_MIN_CM/MAX_CM=-1..18) --
# and a stuck arm sitting near Z=0 is still technically "in bounds" by that check, even though in
# context (supposed to be carrying a grasped cylinder at CARRY_Z_CM=12cm) it's clearly failing. By
# the time the 30-stage cap hit, the cylinder was loose on the mat nowhere near the cup, so the
# passive monitor's very next read correctly declared "cylinder far from the cup" -- but it was
# never actually IN the cup to be "removed" from; the title of what went wrong is "got stuck and
# dropped it," not "couldn't find the cup."
#
# Fix: track whether a REQUESTED climb (dz_cm at or above CLIMB_STALL_DZ_REQUEST_CM) actually
# achieves anything close to that (actual resulting dz at or below CLIMB_STALL_ACHIEVED_MAX_CM
# counts as a stall, including an outright drop). After CLIMB_STALL_RECOVERY_STREAK of these in a
# row, treat it exactly like the existing DIVERGENCE GUARD -- recover to this attempt's entry
# position and let the agent try again with its remaining budget (same diverged_count/
# MAX_DIVERGENCES_PER_WAYPOINT cap, so repeated stalling on the SAME attempt still eventually gives
# up rather than looping forever).
CLIMB_STALL_DZ_REQUEST_CM = 2.0     # only counts as a "requested climb" above this size -- a tiny
                                    # nudge not achieving much isn't the same failure mode
CLIMB_STALL_ACHIEVED_MAX_CM = 0.5   # actual height gain at or below this (zero or negative included)
                                    # counts as "didn't climb" for a requested move past the line above
CLIMB_STALL_RECOVERY_STREAK = 2

# 2026-12-21 UPDATE #2 (same second real run): a DIFFERENT failure mode showed up at 'move2'.
# Stage 4 was an agent-chosen EXPLORATORY move (dy=+6, testing whether y responds differently
# in the positive direction after two stages of slow progress) that happened to push the
# gripper's blue dots out of the overhead camera's frame entirely (0/3 dots). That alone is
# fine and expected near the far edges of the mat (move5/end already do this legitimately) --
# but there was no way back: move_relative silently no-ops with no vision data, so the agent
# spent its remaining stages unable to do anything but call done(). Worse, because each
# waypoint starts from wherever the PREVIOUS one ended, move3/move4/move5/end then all
# inherited that exact same off-camera joint state and gave up on stage 1 without ever
# attempting a move -- 4 of 7 waypoints did nothing at all because of one bad move at move2.
#
# Fix: track consecutive no-vision stages. After VISION_LOSS_RECOVERY_STAGES in a row, recover
# back to this waypoint's own entry position (same mechanism as the divergence guard -- entry_pos
# is by definition a position this waypoint could already see from) BEFORE asking the agent to do
# anything else, so a bad exploratory move costs this waypoint some stages, not every waypoint
# after it. Only gives up (and lets the off-camera state carry forward) after
# MAX_VISION_RECOVERIES_PER_WAYPOINT recovery attempts still can't reacquire vision -- at that
# point it's more likely a genuine field-of-view limit (as already documented for move5/end's
# farthest reach) than something a recovery move can fix.
VISION_LOSS_RECOVERY_STAGES = 2
MAX_VISION_RECOVERIES_PER_WAYPOINT = 2


# ─────────────────────────────────────────────────────────────────────────────
# PICK-AND-PLACE constants -- see module docstring's PICK-AND-PLACE MODE
# section for the full rationale. Everything marked PLACEHOLDER below is a
# best-guess default, not a measured/calibrated value -- verify against real
# hardware before trusting a grasp attempt, same iterate-from-real-data
# pattern this whole project has used for every other constant here.
# ─────────────────────────────────────────────────────────────────────────────
GRIPPER_OPEN_RAW = 70.0    # PLACEHOLDER, used only if --real_repo_id is not given -- see
                           # (NOTE: whatever OPEN value is actually resolved at runtime -- this
                           # placeholder, or resolve_gripper_setpoints_real()'s data-driven one --
                           # gets clamped in main() to never exceed GRIPPER_TARGET_RAW, the gripper's
                           # default resting width, per Ted: "it really should never be more open
                           # [than] it is in our default mode." So 70 here is academic; the printed
                           # startup banner shows what's actually in effect after that clamp.)
GRIPPER_CLOSED_RAW = 12.0  # resolve_gripper_setpoints_real() below: if you point this script at a
                           # recorded real teleop dataset (the SAME one run_agent_in_sim.py's own
                           # --real_repo_id/resolve_gripper_setpoints reads), these two numbers are
                           # read directly off that episode's own recorded gripper open/close raw
                           # values instead of guessed -- exactly like Ted's earlier "data-driven,
                           # not guessed" fix for the sim script. Pass --real_repo_id/
                           # --real_episode_idx to use that instead of these placeholders.
GRIPPER_RAMP_ITERS = 30    # mirrors run_agent_in_sim.py's set_gripper(steps=30) -- ramped, not snapped
                           # (see that function's own comment on why: Jaw joint has the weakest
                           # stiffness/damping of any joint on this arm, snapping it is the likely
                           # cause of any shaking reported at grasp time).
_GRIP_OPEN_WIDEN_FACTOR = 1.15  # ported from run_agent_in_sim.py (Ted: "we want the open grip width
                                # to be a little wider than it is now, maybe 15% wider") -- applied
                                # as a fraction of the recorded OPEN-CLOSED RAW swing (CLOSED is left
                                # untouched; only how far OPEN opens changes), used by
                                # resolve_gripper_setpoints_real() below.
_GRIPPER_RAW_MAX = 100.0  # practical raw-value ceiling/floor (lerobot convention) -- widened OPEN is
_GRIPPER_RAW_MIN = 0.0    # clamped here, the real-hardware equivalent of sim's _JAW_UPPER_LIMIT_RAD.

# 2026-12-21 (Ted, watching a real run): "the close of the gripper just touches the cylinder, it is
# not gripping it firmly enough. can we increase the close grip a small bit?" Lower raw = more
# closed (0=fully closed .. 100=fully open), so "grip firmer" means subtracting a bit MORE off
# whatever CLOSED setpoint gets resolved -- applied uniformly in main() after resolution, same as
# the OPEN clamp above, so it covers BOTH the flat placeholder (GRIPPER_CLOSED_RAW=12 above) and
# resolve_gripper_setpoints_real()'s recorded-episode value (that episode's own recorded "closed"
# raw minimum may only reflect the teleoperator just touching/releasing, not squeezing firmly,
# exactly the same symptom Ted's describing here -- not just a placeholder-only problem). "A small
# bit" -> a modest fraction of the OPEN/CLOSED raw swing, not a large fixed number that could risk
# stalling/straining the jaw servo (GRIPPER_RAMP_ITERS above exists for the same stall-avoidance
# reason).
GRIP_CLOSE_TIGHTEN_RAW = 4.0

# 2026-12-21: Ted asked whether these had real equivalents in run_agent_in_sim.py we could use here.
# Two of the three do, directly: GRASP_Z_CM/PLACE_Z_CM below are now derived from that script's own
# object-placement constants (place_cylinder_at_coords uses z=0.059m for the cylinder's CENTER
# resting height, place_cup_at_coords uses z=0.035m for the cup/table base; that script's own
# comment near _CUP_RIM_TOP_M says "cylinder_to_target_env_cfg.py: TABLE_Z=0.035, TARGET_HEIGHT=0.047
# (cup is only 4.7cm tall)"). Converting those from sim's floor-relative convention to THIS file's
# mat-relative one (subtract the 0.035m table/floor height, same subtraction sim's own system prompt
# has to walk the agent through) gives real estimates instead of pure guesses:
#   cylinder center height above mat = 0.059 - 0.035 = 0.024m = 2.4cm  -> informs GRASP_Z_CM
#   cup rim top above mat            = 0.035 + 0.047 - 0.035 = 0.047m = 4.7cm -> informs PLACE_Z_CM
# This ONLY transfers if the physical cylinder/cup Ted is using on the real robot match the
# dimensions those sim assets were modeled at -- plausible for a sim-to-real project, but worth a
# 10-second ruler check against the real objects before trusting it, not something I can confirm
# from here. CARRY_Z_CM was already derived the same way in the first draft (sim's own instruction:
# "climb... to an absolute Z of 0.15m or higher", i.e. 0.15-0.035=0.115m=11.5cm mat clearance) and
# didn't change.
GRASP_Z_CM = 2.4     # ~cylinder's modeled center height above mat (converted from sim's 0.059m
                     # center-height constant) -- verify against the REAL cylinder with a ruler
CARRY_Z_CM = 12.0    # height above mat to transit at between grasp and place, well above the cup rim.
                     # 2026-12-22 (Ted, after a low carry dragged the cylinder along the mat and lost
                     # it): deliberately kept as GUIDANCE TO THE MODEL ONLY (system prompt + the
                     # per-stage height-warning text), not a hard controller-enforced floor -- Ted
                     # wants this handled by instructing the agent, not by hardcoding it into the
                     # controller. See SYSTEM_PROMPT_PICK_PLACE's carry-height paragraph.
                     #
                     # 2026-12-22 (Ted, later, after watching a real carry attempt get stopped by the
                     # divergence/climb-stall guards while the model was trying to hand-drive the
                     # crossing stage by stage via move_relative): asked for a dedicated tool
                     # ("swing_to_cup") that does the whole cylinder-to-cup crossing itself, as an
                     # actual semicircular arc around the base rather than a straight line, at a
                     # guaranteed height. THIS is the one place Ted explicitly asked for hard
                     # controller enforcement instead of prompt-only guidance (see swing_to_cup's
                     # handler in run_agent_pick_and_place, and compute_swing_waypoints_cm below) --
                     # the GUIDANCE-ONLY note above still applies to plain move_relative carries, which
                     # remain available as a fallback/fine-adjustment tool.
SWING_MIN_Z_CM = 8.0  # swing_to_cup's hard floor -- matches the "never less than 8cm" figure the
                      # system prompt has given the model all along for a manual carry, now also
                      # enforced directly by the dedicated tool: every leg of the arc, and the lift
                      # beforehand if starting below this, keeps height at or above this value.
PLACE_Z_CM = 5.5     # ~cup's modeled rim-top height above mat (converted from sim's 0.047m
                     # TARGET_HEIGHT constant) plus a little clearance -- verify against the REAL cup

# 2026-12-21 (Ted, watching a real run): "its spotting the cylinder and trying to move to it. but the
# gripper is at a level where cylinder gets knocked over as it moves into place. i think we need z to
# be up there at 8 cm, then move down to grab once the grab spot is in line with the cylinder." This
# led to a first version of APPROACH_Z_CM (initially 8, then bumped to 11 cm per a later request) with
# a "transit high, only descend once aligned" discipline -- the same one the system prompt already
# applied to the POST-grasp carry (CARRY_Z_CM) -- applied to the PRE-grasp approach too.
#
# 2026-12-21 SUPERSEDED (Ted, after watching it still knock the cylinder over): "problem is that the
# camera angle when the robot is z=8cm is too far off from the identified cylinder spot... it needs to
# approach directly towards the cylinder rather than coming next to it and then knocking it over upon
# adjustment." Root cause: the vision pipeline's pixel->grid-cm->base_link-cm chain is a FLAT (z=0)
# homography (see the module docstring's KNOWN LIMITATIONS) -- it assumes whatever it's tracking sits
# on the mat. The higher the gripper actually is above the mat, the more its TRACKED position
# (grip_point_base_link_cm) is misprojected relative to where it truly is, and that misprojection
# grows with height. So "transit high while aligning, then descend" doesn't actually fix anything --
# it just moves the error to WHEN you finally descend: alignment judged while high looks fine (vision
# says so) but is actually off, by an amount that only becomes visible once height drops and the
# misprojection shrinks, which is exactly the "knocked over upon adjustment" Ted described. Given a
# choice between (a) building a height-dependent parallax correction model so vision stays accurate at
# height, or (b) simply approaching low (where the flat-homography assumption is closest to true) and
# relying on precision/directness instead of height for safety, Ted chose (b) -- the simpler fix, with
# (a) left as a future option if staying low later proves insufficient on its own.
#
# APPROACH_Z_CM is now a LOW transit height (near GRASP_Z_CM, not CARRY_Z_CM) -- the whole pre-grasp
# approach happens close to the mat, where tracking is most trustworthy, instead of climbing up and
# sidling over. The per-stage height-warning mechanism (build_stage_user_content_pick_place's
# nav_target_xy_cm/nav_safe_height_cm/nav_label/nav_warn_above) is INVERTED for this phase to match:
# it now warns if height climbs ABOVE APPROACH_Z_CM while not yet aligned (come back down, don't drift
# high), rather than warning if it's below (its old, now-superseded meaning, which only ever applied
# to this pre-grasp phase -- the POST-grasp carry still warns on the ORIGINAL "too low" direction,
# unchanged, since staying high while carrying the already-grasped cylinder is still exactly right).
APPROACH_Z_CM = 5.0  # 2026-12-21 (Ted, after persistent real-hardware evidence): raised from 2.0 --
                     # wrist_flex was hitting its joint limit on essentially EVERY iteration of every
                     # pre-grasp approach stage at ~28-33cm reach + ~0-2cm height (tilt never actually
                     # levels, height itself stalls well short of target, translate repeatedly
                     # plateaus several cm short). Cross-checked against capture_3_points_closed_
                     # loop.py's MOVE_TARGETS_CM, which converged fine at COMPARABLE OR GREATER reach
                     # (30.9-37.8cm) -- the one material difference there was Z_TARGET_CM=5.0, not
                     # this phase's old 2.0 -- so 5.0 is the height a similar reach is already known to
                     # work at, not a blind guess. NOTE the tradeoff this reopens: APPROACH_Z_CM was
                     # brought down to 2.0 in the first place (see the big comment above) specifically
                     # to avoid the flat-homography vision pipeline's height-dependent misprojection,
                     # which was knocking the cylinder over on descent when approaching from 8-11cm.
                     # 5.0 is meaningfully lower than that 8-11cm range that caused real trouble, but
                     # isn't 0 -- watch for any return of "looked aligned while approaching, knocked
                     # the cylinder on the final descent" and report it if it reappears.
APPROACH_XY_ALIGN_TOL_CM = 3.0  # how close (x,y) to the last-located target counts as "aligned" for
                                # the height-warning check -- within this, no warning fires either way
Z_SAFE_MIN_CM = -1.0   # absolute sanity floor/ceiling for the pick-and-place DIVERGENCE GUARD below --
Z_SAFE_MAX_CM = 18.0   # Z is intentionally variable here (unlike the waypoint tour's fixed Z_TARGET_CM),
                       # so divergence is now checked against these absolute bounds, not drift from a
                       # single fixed target. 18cm gives CARRY_Z_CM=12cm a healthy margin; -1cm allows a
                       # tiny amount of real-world mat/calibration slop without false-tripping on every
                       # legitimate grasp-height descent.

DEFAULT_MAX_STAGES_PICK_PLACE = 30  # more sub-tasks than the waypoint tour (locate, approach, descend,
                                    # grasp, lift-test, locate cup, carry, descend, release, retreat) --
                                    # framed in the system prompt as a soft/nominal budget, not a hard
                                    # cutoff, per run_agent_in_sim.py's own 2026-12-16 stall-quit fix
                                    # (see SYSTEM_PROMPT_PICK_PLACE / build_stage_user_content_pick_place).

BASE_XY_CM = (0.0, 0.0)  # base_link frame origin, by definition -- used for the crossing-waypoint
                         # detour-around-the-base suggestion, ported from run_agent_in_sim.py's
                         # _compute_crossing_waypoint.
CROSSING_BASE_CLEARANCE_CM = 15.0  # ported from that script's _CROSSING_BASE_CLEARANCE_M=0.15m

# Passive-monitoring-only detection (NOT used during the active agent stage
# loop, which mirrors sim by having the AGENT pick the pixel itself via
# locate_object -- see module docstring). This is a cheap automated check,
# run on a timer between episodes, to notice when the cylinder has been
# removed from the cup so the whole cycle can restart without polling the
# LLM every second. These values are NOT placeholders -- they're
# run_agent_in_sim.py's own _CYL_HSV_LO/HI and _CUP_HSV_LO/HI, which that
# script's detect_cylinder_in_real() runs against an actual extracted FRAME
# FROM A REAL RECORDED EPISODE's video (via ffmpeg), not a sim render -- i.e.
# these were already tuned against real camera footage of these exact
# physical objects. Still worth a sanity check against a fresh frame from
# THIS camera/lighting setup if detection looks off, same as any HSV
# threshold in this file, but there's no reason to guess from scratch here.
_CYLINDER_HSV_LO = np.array((35, 40, 40), dtype=np.uint8)
_CYLINDER_HSV_HI = np.array((85, 255, 255), dtype=np.uint8)
_CUP_HSV_LO = np.array((15, 50, 50), dtype=np.uint8)
_CUP_HSV_HI = np.array((38, 255, 255), dtype=np.uint8)
_OBJ_MIN_AREA = 150
_OBJ_MAX_AREA = 20000

CYLINDER_IN_CUP_RADIUS_CM = 6.0  # ported from run_agent_in_sim.py's _CUP_RADIUS_ESTIMATE_CM=6.0
MONITOR_POLL_S = 1.0
MONITOR_DEBOUNCE_READS = 3  # require this many consecutive "gone"/"moved away" reads in a row before
                            # declaring the cylinder removed -- avoids a false restart from one noisy
                            # frame (occlusion, motion blur, a hand passing through, etc.)


# ─────────────────────────────────────────────────────────────────────────────
# Vision: pixel -> grid-cm -> base_link-cm
# ─────────────────────────────────────────────────────────────────────────────
# Reproduced from fit_real_homography.py (same 4 mat-corner correspondences,
# same exact-fit homography) rather than imported, so this file has no
# import dependency on that script either.
_IMG_W, _IMG_H = CAMERA_WIDTH, CAMERA_HEIGHT
_PIXEL_CORNERS = np.array([
    [0, 0], [_IMG_W - 1, 0], [0, _IMG_H - 1], [_IMG_W - 1, _IMG_H - 1],
], dtype=np.float32)
_WORLD_CORNERS_GRID_CM = np.array([
    [0.0, 0.0], [66.5, 0.0], [1.0, 49.0], [65.5, 49.0],
], dtype=np.float32)
_H_PIXEL_TO_GRID, _ = cv2.findHomography(_PIXEL_CORNERS, _WORLD_CORNERS_GRID_CM, method=0)


def pixel_to_grid_cm(col: float, row: float):
    pt = np.array([[[float(col), float(row)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, _H_PIXEL_TO_GRID)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


# Kabsch-fit grid-cm -> base_link-cm rigid transform, refit 2026-12-21 from
# the 6 already-established grid<->base_link correspondences in this
# project (START_POS_GRID_CM/BASE_CM + the 5 MOVE_TARGETS_CM pairs) --
# residual <0.01cm across all 6, R/det(R)=-1 consistent with the earlier
# round-3 3-point fit (R was [[-0.09871218, 0.99511603],[0.99511603,
# 0.09871218]] there; near-identical here, as expected since it's the same
# physical camera/mat/robot relationship, just refit from more points).
_GRID_TO_BASE_R = np.array([
    [-0.0986573650329967, 0.9951214620963347],
    [0.9951214620963348, 0.09865736503299646],
])
_GRID_TO_BASE_T = np.array([5.982083118656975, -32.96240052522465])


def grid_to_base_cm(xy_grid):
    return (_GRID_TO_BASE_R @ np.array(xy_grid)) + _GRID_TO_BASE_T


# HSV blue range + area band, tuned 2026-12-21 against the 7 images from
# the most recent FK-only run (start/point1-5/end) -- see KNOWN LIMITATIONS
# in the module docstring for the false-positive/out-of-frame failure modes
# this filtering handles.
_BLUE_HSV_LO = np.array((90, 60, 40), dtype=np.uint8)
_BLUE_HSV_HI = np.array((140, 255, 255), dtype=np.uint8)
_BLUE_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_DOT_MIN_AREA = 15
_DOT_MAX_AREA = 90


def detect_blue_dots(frame_rgb):
    """Returns a list of up to 3 (col, row) pixel centroids for the blue
    dots marked on the gripper (hinge + 2 fingertips). frame_rgb must be RGB
    (as returned by robot.get_observation()['overhead']). When more than 3
    candidates survive the area filter, keeps the tightest mutually-close
    triplet (max pairwise distance minimized) rather than just the 3
    largest -- the real marks cluster together; stray false positives
    (confirmed on a couple of the 2026-12-21 images, likely a lighting/
    sheen artifact elsewhere on the arm) don't."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _BLUE_HSV_LO, _BLUE_HSV_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _BLUE_MORPH_KERNEL)
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    cands = [(float(centroids[i][0]), float(centroids[i][1]))
             for i in range(1, n)
             if _DOT_MIN_AREA <= stats[i, cv2.CC_STAT_AREA] <= _DOT_MAX_AREA]
    if len(cands) <= 3:
        return cands
    best = None
    for combo in combinations(range(len(cands)), 3):
        sub = [cands[i] for i in combo]
        maxd = max(math.hypot(sub[a][0] - sub[b][0], sub[a][1] - sub[b][1])
                   for a, b in combinations(range(3), 2))
        if best is None or maxd < best[0]:
            best = (maxd, combo)
    return [cands[i] for i in best[1]]


# 2026-12-21 (Ted): "where did you place the grab point? ... instead of the middle of the triangle,
# have it be 20% from the center point and 80% distance from the end gripper points." Previously
# grip_point_base_link_cm placed it at the plain centroid of the 3 detected dots (hinge + 2
# fingertips), weighting all 3 equally (1/3 each) -- "the middle of the triangle."
#
# FIRST ATTEMPT AT THIS (now corrected): read "20% from the center point" as "20% WEIGHT on the
# center point" and implemented hinge=0.2/fingertips=0.8 -- which visually put the grab point out
# near the fingertips. Ted's follow-up ("that grab point should be closer to the robot, not further
# away") makes clear that reading was backwards: "X% FROM point P" means the result sits X% of the
# distance AWAY FROM P -- i.e. a SMALL percentage keeps you CLOSE to P. So "20% from the center
# point" means only 20% of the way away from the hinge (weight 0.8 ON the hinge), and "80% distance
# from the end gripper points" independently confirms the same thing (80% of the way away from the
# fingertips = weight only 0.2 on them). Fixed below.
GRAB_POINT_HINGE_WEIGHT = 0.8
GRAB_POINT_FINGERTIP_WEIGHT = 0.2  # split evenly between the 2 fingertip dots (0.1 each)


def _classify_hinge_and_fingertips(base_pts):
    """Given exactly 3 (x_cm, y_cm) points in BASE_LINK-cm (the hinge + 2 fingertip dots, order/
    identity unknown -- detect_blue_dots has no way to label which detected blob is which), returns
    (hinge_pt, fingertip_a_pt, fingertip_b_pt). 2026-12-21 correction (Ted): "the hinge point is the
    one closest to the robot base" -- physically true, since the hinge sits at the back of the
    gripper nearest the wrist/arm (which connects back to the base), while the 2 fingertips extend
    forward, away from the arm, toward whatever's being grasped. Distance is to BASE_XY_CM -- the
    base_link frame's own origin, i.e. the robot's mount point, (0,0) by definition. (Replaces an
    earlier "most equidistant from the other two" heuristic, which Ted's correction supersedes.)"""
    dists = [math.hypot(p[0] - BASE_XY_CM[0], p[1] - BASE_XY_CM[1]) for p in base_pts]
    hinge_i = int(np.argmin(dists))
    others = [i for i in range(3) if i != hinge_i]
    return base_pts[hinge_i], base_pts[others[0]], base_pts[others[1]]


def _classify_hinge_and_fingertip_pair(base_pts):
    """2-point counterpart to _classify_hinge_and_fingertips, for when only 2 of the gripper's 3
    blue dots are detected this frame (one occluded/out of frame -- common; 2026-12-21's own
    real-run log shows a "(2/3 dots)" stage). 2026-12-21 (Ted: "the grab point still seems to be
    too far away. are you sure you've implemented the 20%/80% grab point") -- it turned out the
    weighted blend below was ONLY ever applied in the len==3 case; with 2 dots, grip_point_base_
    link_cm fell all the way back to a plain 50/50 average, silently discarding the 80/20 weighting
    exactly on the frames where it mattered. Same 'closest to base_link origin' rule as the 3-point
    version: whichever of the 2 points is nearer BASE_XY_CM is the hinge-like one, the other is
    the remaining fingertip. Less certain than the 3-point case (no third point to contrast
    against -- if the undetected dot was actually the hinge, both visible points are fingertips and
    this will wrongly treat one of them as the hinge), but still a strictly better estimate than
    ignoring the hinge/fingertip distinction altogether."""
    d0 = math.hypot(base_pts[0][0] - BASE_XY_CM[0], base_pts[0][1] - BASE_XY_CM[1])
    d1 = math.hypot(base_pts[1][0] - BASE_XY_CM[0], base_pts[1][1] - BASE_XY_CM[1])
    return (base_pts[0], base_pts[1]) if d0 <= d1 else (base_pts[1], base_pts[0])


def grip_point_base_link_cm(frame_rgb):
    """Returns (x_cm, y_cm, n_dots_found) -- the vision-measured grip point,
    or (None, None, 0) if no dots at all were detected this frame. With all 3
    dots visible, this is the GRAB_POINT_HINGE_WEIGHT/GRAB_POINT_FINGERTIP_
    WEIGHT blend above (hinge identified via _classify_hinge_and_fingertips,
    operating in base_link-cm so "closest to the robot base" is a direct
    distance-to-origin check); with exactly 2 dots visible, the SAME weighted
    blend is applied between whichever of the 2 is closer to the base
    (treated as hinge-like) and the other (treated as the remaining
    fingertip) -- see _classify_hinge_and_fingertip_pair. Only with a single
    dot visible is there truly nothing to weight against, so that case (and
    0 dots) still returns the plain value/average as before."""
    dots = detect_blue_dots(frame_rgb)
    if not dots:
        return None, None, 0
    grid_pts = [pixel_to_grid_cm(c, r) for c, r in dots]
    base_pts = [tuple(grid_to_base_cm(gp)) for gp in grid_pts]
    if len(base_pts) == 3:
        hinge, fa, fb = _classify_hinge_and_fingertips(base_pts)
        fingertip_mid = np.mean([fa, fb], axis=0)
        base_mid = GRAB_POINT_HINGE_WEIGHT * np.array(hinge) + GRAB_POINT_FINGERTIP_WEIGHT * fingertip_mid
    elif len(base_pts) == 2:
        hinge, fingertip = _classify_hinge_and_fingertip_pair(base_pts)
        base_mid = GRAB_POINT_HINGE_WEIGHT * np.array(hinge) + GRAB_POINT_FINGERTIP_WEIGHT * np.array(fingertip)
    else:
        base_mid = np.mean(base_pts, axis=0)
    return float(base_mid[0]), float(base_mid[1]), len(base_pts)


def pixel_to_base_link_cm(col: float, row: float):
    """Single-point version of the same pixel -> grid-cm -> base_link-cm chain
    used for the gripper's blue dots, generalized to any pixel -- used by
    locate_object (PICK-AND-PLACE MODE) to convert the AGENT's own pixel pick
    for the cylinder/cup into a base_link-cm position."""
    grid_xy = pixel_to_grid_cm(col, row)
    base_xy = grid_to_base_cm(grid_xy)
    return float(base_xy[0]), float(base_xy[1])


def detect_color_blob_pixel(frame_rgb, hsv_lo, hsv_hi, min_area=_OBJ_MIN_AREA, max_area=_OBJ_MAX_AREA):
    """Returns the (col, row) pixel centroid of the LARGEST blob in [hsv_lo,
    hsv_hi] surviving the area filter, or None if nothing qualifies. Same
    HSV-threshold + morphological-open approach as detect_blue_dots above,
    generalized to a single biggest object instead of a 3-dot cluster --
    used ONLY for the passive monitoring check (see PICK-AND-PLACE MODE in
    the module docstring), never for the active agent loop (which uses the
    agent's own pixel pick via locate_object, mirroring run_agent_in_sim.py)."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_lo, hsv_hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _BLUE_MORPH_KERNEL)
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area and (best is None or area > best[0]):
            best = (area, float(centroids[i][0]), float(centroids[i][1]))
    if best is None:
        return None
    return best[1], best[2]


# 2026-12-22 (Ted): every frame actually SENT to Claude in pick-and-place mode gets dropped here,
# one file per stage, so Ted can open the exact image the model was reasoning about -- independent
# of whether that stage happened to call locate_object (save_marked_frame below only fires then,
# and only shows the picked pixel, not the full frame as the model received it).
SENT_TO_CLAUDE_DIR = os.path.expanduser("~/so101-sim-project/sent_to_claude")


def save_sent_frame(frame_rgb, attempt_num: int, stage: int, gripper_is_open: bool):
    """Saves the raw frame (no annotation) exactly as it was sent to Claude this stage, to
    SENT_TO_CLAUDE_DIR/attempt{N:02d}_stage{M:02d}_{open|closed}.png. Best-effort -- a failure here
    should never abort a pick-and-place attempt, so callers should wrap this in try/except."""
    os.makedirs(SENT_TO_CLAUDE_DIR, exist_ok=True)
    gripper_tag = "open" if gripper_is_open else "closed"
    out_path = os.path.join(SENT_TO_CLAUDE_DIR,
                             f"attempt{attempt_num:02d}_stage{stage + 1:02d}_{gripper_tag}.png")
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(out_path, bgr)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {out_path}")
    return out_path


def save_marked_frame(frame_rgb, pixel_col: float, pixel_row: float, out_path: str, label: str = ""):
    """Saves frame_rgb with a crosshair drawn at (pixel_col, pixel_row) -- lets
    Ted check (from the saved image) that a locate_object pixel pick actually
    landed on the object it claimed to, same debugging aid run_agent_in_sim.py
    uses for the same tool."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR).copy()
    c, r = int(round(pixel_col)), int(round(pixel_row))
    cv2.drawMarker(bgr, (c, r), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=2)
    if label:
        cv2.putText(bgr, label, (max(c - 20, 0), max(r - 16, 0)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)
    ok = cv2.imwrite(out_path, bgr)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {out_path}")


def compute_crossing_waypoint_cm(start_xy_cm, target_xy_cm, base_xy_cm=BASE_XY_CM,
                                  clearance_cm: float = CROSSING_BASE_CLEARANCE_CM):
    """Ported from run_agent_in_sim.py's _compute_crossing_waypoint (same
    math, cm/2D here instead of m/3D there). If the straight line from
    start_xy_cm to target_xy_cm would pass within clearance_cm of base_xy_cm
    (the robot's own base -- an awkward region where several joints tend to
    hit their limits at once, per that script's own 2026-12-17 finding),
    returns a single intermediate (x_cm, y_cm) waypoint that routes around
    it, biased toward larger y (away from the robot's own working side).
    Returns None if the direct line already clears base_xy_cm by
    >= clearance_cm (no detour needed)."""
    _s = np.array(start_xy_cm, dtype=float)
    _t = np.array(target_xy_cm, dtype=float)
    _b = np.array(base_xy_cm, dtype=float)
    _seg = _t - _s
    _seg_len2 = float(_seg @ _seg)
    if _seg_len2 < 1e-9:
        return None
    _proj_t = float(((_b - _s) @ _seg) / _seg_len2)
    _proj_t = max(0.0, min(1.0, _proj_t))
    _closest = _s + _proj_t * _seg
    _dist = float(np.linalg.norm(_closest - _b))
    if _dist >= clearance_cm:
        return None
    _perp = np.array([-_seg[1], _seg[0]])
    _perp_norm = float(np.linalg.norm(_perp))
    if _perp_norm < 1e-9:
        return None
    _perp = _perp / _perp_norm
    if _perp[1] < 0:  # always detour toward larger y, never toward the robot
        _perp = -_perp
    _waypoint = _closest + _perp * (clearance_cm - _dist + 5.0)  # +5cm extra margin past clearance
    return float(_waypoint[0]), float(_waypoint[1])


SWING_MIN_BULGE_CM = 8.0  # 2026-12-22 (Ted): "swing over to the cup... not over the robot, but a
                          # semicircular swing." Unlike compute_crossing_waypoint_cm above (which
                          # only kicks in defensively when the straight line gets too close to the
                          # base), swing_to_cup always wants a visibly curved path -- so this is a
                          # FLOOR on how far the path bulges away from the straight line even when
                          # the straight line would already clear the base by more than
                          # CROSSING_BASE_CLEARANCE_CM on its own.


def compute_swing_waypoints_cm(start_xy_cm, target_xy_cm, base_xy_cm=BASE_XY_CM,
                                clearance_cm: float = CROSSING_BASE_CLEARANCE_CM,
                                min_bulge_cm: float = SWING_MIN_BULGE_CM, n_waypoints: int = 2):
    """Returns a list of n_waypoints intermediate (x_cm, y_cm) points tracing a smooth curved path
    (a quadratic Bezier, start -> control -> target) from start_xy_cm to target_xy_cm, bulging away
    from base_xy_cm -- for swing_to_cup's semicircular carry-to-cup crossing. Always curves (unlike
    compute_crossing_waypoint_cm, which returns None/no detour for an already-clear straight line):
    the bulge is at least min_bulge_cm, and larger still if the straight line would otherwise pass
    within clearance_cm of the base (same projection-onto-segment math as compute_crossing_waypoint_
    cm, reused here rather than duplicated with different logic). Direction is always biased toward
    larger y, i.e. away from the robot's own working side, same convention as
    compute_crossing_waypoint_cm, so the two never contradict each other."""
    _s = np.array(start_xy_cm, dtype=float)
    _t = np.array(target_xy_cm, dtype=float)
    _b = np.array(base_xy_cm, dtype=float)
    _seg = _t - _s
    _seg_len = float(np.linalg.norm(_seg))
    if _seg_len < 1e-6:
        return []
    _proj_t = float(((_b - _s) @ _seg) / (_seg_len ** 2))
    _proj_t = max(0.0, min(1.0, _proj_t))
    _closest = _s + _proj_t * _seg
    _dist_to_base = float(np.linalg.norm(_closest - _b))
    _bulge_cm = max(min_bulge_cm, clearance_cm - _dist_to_base + 5.0)
    _perp = np.array([-_seg[1], _seg[0]]) / _seg_len
    if _perp[1] < 0:  # same "never toward the robot" convention as compute_crossing_waypoint_cm
        _perp = -_perp
    _mid = (_s + _t) / 2.0
    _control = _mid + _perp * _bulge_cm
    _waypoints = []
    for _i in range(1, n_waypoints + 1):
        _tt = _i / (n_waypoints + 1)
        _pt = (1 - _tt) ** 2 * _s + 2 * _tt * (1 - _tt) * _control + _tt ** 2 * _t
        _waypoints.append((float(_pt[0]), float(_pt[1])))
    return _waypoints


# ─────────────────────────────────────────────────────────────────────────────
# Predictive FOV guard: base_link-cm -> grid-cm -> pixel (the vision chain,
# run BACKWARDS, before a move is ever executed)
# ─────────────────────────────────────────────────────────────────────────────
# 2026-12-21 (Ted: "do not allow the LLM to send the arm to a point where the
# three dots are not visible"). Everything else this project has against
# losing the gripper's blue dots -- the divergence guard, vision-loss
# recovery -- is REACTIVE: it notices the dots are already gone and cleans
# up. This is PREVENTIVE. The forward vision chain above (pixel -> grid-cm
# via a homography -> base_link-cm via a rigid rotation+translation) is
# invertible end to end, since a homography inverts to a homography and
# _GRID_TO_BASE_R is orthogonal (R^-1 == R.T, no matrix inversion needed). So
# for any candidate move_relative target we can predict where it would land
# in the camera image BEFORE committing to it, and simply refuse the move
# if that's too close to the edge.
#
# 2026-12-21 UPDATE: originally this margin was specified in PIXELS
# (FOV_MARGIN_PX = 80.0px, checked against the predicted pixel). Per Ted,
# the margin is now specified directly in PHYSICAL centimeters instead --
# a real-world unit that means the same thing regardless of where in the
# (perspective-distorted) image a point falls, rather than a pixel count
# whose actual cm-equivalent varies across the frame. To do that, the
# camera's visible area is expressed as a quadrilateral in GRID-CM space
# (_FOV_GRID_POLY below -- literally the image's 4 corners, run backwards
# through the same pixel->grid homography used everywhere else in this
# file) and the check becomes a real point-to-polygon distance in cm:
# reject the move unless the candidate target is both inside that
# quadrilateral AND at least FOV_MARGIN_CM away from every one of its edges.
#
# FOV_MARGIN_CM is deliberately not "just barely inside" -- two sources of
# slop this still has to absorb: (1) the SAME flat (Z=0) homography
# approximation already flagged in this file's module docstring, applied
# here to a grip point that's actually ~5cm above the mat, so the predicted
# position is approximate, not exact; (2) the grip point is the MIDPOINT of
# 3 physically separated dots (hinge + 2 fingertips), not a single point, so
# the centroid can be safely inside the margin while one individual dot is
# already at the true frame edge.
_H_GRID_TO_PIXEL, _ = cv2.findHomography(_WORLD_CORNERS_GRID_CM, _PIXEL_CORNERS, method=0)
FOV_MARGIN_CM = 1.0

# The camera image's 4 corners (TL, TR, BR, BL -- a valid cyclic polygon
# order), expressed in grid-cm via the exact same correspondences as
# _H_PIXEL_TO_GRID/_H_GRID_TO_PIXEL above -- i.e. this traces out the
# camera's true visible area in grid-cm space, perspective distortion and
# all, not an axis-aligned approximation of it.
_FOV_GRID_POLY = [
    tuple(_WORLD_CORNERS_GRID_CM[0]),  # top-left     (pixel (0,0))
    tuple(_WORLD_CORNERS_GRID_CM[1]),  # top-right    (pixel (W-1,0))
    tuple(_WORLD_CORNERS_GRID_CM[3]),  # bottom-right (pixel (W-1,H-1))
    tuple(_WORLD_CORNERS_GRID_CM[2]),  # bottom-left  (pixel (0,H-1))
]


def grid_to_pixel(x_grid_cm: float, y_grid_cm: float):
    pt = np.array([[[float(x_grid_cm), float(y_grid_cm)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, _H_GRID_TO_PIXEL)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def base_cm_to_grid_cm(xy_base_cm):
    """Inverse of grid_to_base_cm(). _GRID_TO_BASE_R is orthogonal
    (det(R) = -1), so its inverse is just its transpose."""
    return _GRID_TO_BASE_R.T @ (np.array(xy_base_cm) - _GRID_TO_BASE_T)


def predicted_pixel_for_base_cm(x_base_cm: float, y_base_cm: float):
    """Predicts where a base_link-cm point would appear in the overhead
    camera image, by running the vision chain backwards. Approximate --
    see the module comment above. Used only for human-readable logging
    now; target_in_camera_fov()'s actual accept/reject decision is made
    in grid-cm, not pixels."""
    grid_xy = base_cm_to_grid_cm((x_base_cm, y_base_cm))
    return grid_to_pixel(grid_xy[0], grid_xy[1])


def _point_in_polygon(pt, poly) -> bool:
    """Standard ray-casting point-in-polygon test."""
    x, y = pt
    inside = False
    n = len(poly)
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _dist_point_to_segment(pt, a, b) -> float:
    p, a, b = np.array(pt, dtype=float), np.array(a, dtype=float), np.array(b, dtype=float)
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0.0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    closest = a + t * ab
    return float(np.linalg.norm(p - closest))


def _dist_to_polygon_boundary(pt, poly) -> float:
    n = len(poly)
    return min(_dist_point_to_segment(pt, poly[i], poly[(i + 1) % n]) for i in range(n))


def dist_to_fov_edge_cm(x_base_cm: float, y_base_cm: float) -> float:
    """Distance, in real grid-cm, from this base_link-cm point to the
    nearest edge of the camera's visible area -- POSITIVE if inside that
    area, NEGATIVE if already outside it (distance to boundary either
    way, signed by inside/outside)."""
    grid_xy = base_cm_to_grid_cm((x_base_cm, y_base_cm))
    d = _dist_to_polygon_boundary(grid_xy, _FOV_GRID_POLY)
    return d if _point_in_polygon(grid_xy, _FOV_GRID_POLY) else -d


def target_in_camera_fov(x_base_cm: float, y_base_cm: float) -> bool:
    """True if a move to this base_link-cm point is predicted to stay at
    least FOV_MARGIN_CM inside the camera's visible area (see that
    constant's comment above)."""
    return dist_to_fov_edge_cm(x_base_cm, y_base_cm) >= FOV_MARGIN_CM


def frame_to_base64_png(frame_rgb):
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ─────────────────────────────────────────────────────────────────────────────
# Joint <-> raw conversions, FK/IK helpers -- identical to capture_3_points_
# closed_loop.py (the "motor model"; unchanged by this file's vision/agent
# additions -- see WHY FK ISN'T GONE, JUST DEMOTED in the module docstring).
# ─────────────────────────────────────────────────────────────────────────────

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
    obs = robot.get_observation()
    sim_rad = raw_obs_to_sim_radians(obs)
    q = np.array([sim_rad[name] for name in ARM_JOINT_NAMES])
    pos = forward_kinematics(q)[:3, 3]
    return obs, sim_rad, q, pos


def gripper_tilt_rad(q4):
    q5 = np.concatenate([q4, [WRIST_ROLL_HOLD_RAD]])
    T = forward_kinematics(q5)
    reach_dir = T[:3, 2]
    norm = np.linalg.norm(reach_dir)
    if norm < 1e-9:
        return 0.0
    return float(np.arcsin(np.clip(reach_dir[2] / norm, -1.0, 1.0)))


def tilt_bias_step(q4):
    if TILT_BIAS_GAIN <= 0.0:
        return np.zeros(4)
    J = jacobian_position(np.concatenate([q4, [WRIST_ROLL_HOLD_RAD]]))[:, :4]
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (IK_DAMPING ** 2) * np.eye(3))
    N = np.eye(4) - J_pinv @ J

    base_tilt = gripper_tilt_rad(q4)
    grad = np.zeros(4)
    for i in range(4):
        q4_eps = q4.copy()
        q4_eps[i] += TILT_GRAD_EPS_RAD
        grad[i] = (gripper_tilt_rad(q4_eps) - base_tilt) / TILT_GRAD_EPS_RAD

    descent = -base_tilt * grad
    secondary = N @ (TILT_BIAS_GAIN * descent)
    norm = np.linalg.norm(secondary)
    if norm > TILT_BIAS_MAX_RAD:
        secondary *= TILT_BIAS_MAX_RAD / norm
    return secondary


def preview_first_step(q0, pos0, target_pos):
    J = jacobian_position(q0)[:, :4]
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (IK_DAMPING ** 2) * np.eye(3))
    dq0_4 = J_pinv @ (target_pos - pos0)
    dq0_4 = dq0_4 + tilt_bias_step(q0[:4])
    dq0_4 = np.clip(dq0_4, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)
    dq0_wrist = float(np.clip(WRIST_ROLL_HOLD_RAD - q0[4], -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD))
    max_abs_rad = max(float(np.max(np.abs(dq0_4))), abs(dq0_wrist))
    return float(np.degrees(max_abs_rad))


def run_closed_loop_move(robot, target_pos, gripper_sim_rad, move_label):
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
        _tilt_label = ("soft bias toward 0" if TILT_BIAS_GAIN > 0.0
                       else "bias OFF, informational only")
        print(f"[VAGENT]     {move_label} t={elapsed:.2f}s iter={iteration}: "
              f"pos={np.round(pos, 4).tolist()}  err={err_m*100:.3f}cm  "
              f"wrist_roll={math.degrees(q[4]):+.2f}deg (hold {math.degrees(WRIST_ROLL_HOLD_RAD):+.1f})  "
              f"tilt={tilt_deg:+.1f}deg (0=level, {_tilt_label})")

        if err_m <= POS_TOL_M and wrist_converged:
            print(f"[VAGENT]     {move_label} converged (err={err_m*100:.3f}cm <= tol, "
                  f"wrist_roll within {math.degrees(WRIST_ROLL_TOL_RAD):.1f}deg of hold).")
            break

        err_window.append(err_m)
        if len(err_window) > PLATEAU_WINDOW:
            err_window.pop(0)
            if (err_window[0] - err_window[-1]) < PLATEAU_EPS_M and wrist_converged:
                print(f"[VAGENT]     {move_label} plateaued at err={err_m*100:.3f}cm — moving on.")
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
        print(f"[VAGENT]     {move_label} hit the {MAX_TOTAL_SECONDS_PER_MOVE:.0f}s hard cap "
              f"without converging/plateauing cleanly.")

    return final_q, final_pos


def move_to_target_robust(robot, target_pos, gripper_sim_rad, pos_before, target_label="a safe position",
                           suggest_return_to_neutral=True, max_rounds: int = MOVE_TO_TARGET_MAX_ROUNDS):
    """Generic 'drive to a known target position and actually get there' move -- every divergence-
    guard recovery (move_relative's DIVERGENCE GUARD and CLIMB STALL GUARD, swing_to_cup's
    pre-swing and per-leg guards, via recover_to_entry_pos() below) and every return-to-neutral
    move (main()'s own unconditional post-attempt return, and the return_to_neutral TOOL's
    model-initiated bail-out) goes through this instead of calling run_closed_loop_move directly
    and accepting whatever it plateaus at. See MOVE_TO_TARGET_MAX_ROUNDS's comment above for the
    two separate hardware failures this was built around: a long-distance move from an extreme,
    tilted pose can land in a joint-limit corner where a single attempt makes zero progress at
    all, OR it can make real but incomplete progress and settle into an ordinary plateau a long
    way short -- either way the old code called it "safe"/"back at neutral" regardless.

    Runs up to max_rounds rounds: each tries the direct move to target_pos, and if that's not
    within RECOVER_OK_TOL_M yet, lifts clear first (climbing is usually the one direction NOT
    blocked by whatever extended/tilted joint-limit situation is holding it back) before the next
    round's direct attempt. Stops as soon as a round actually gets there; otherwise keeps trying
    until the round budget runs out, then reports back honestly rather than claiming success.

    Returns (cur_q, cur_pos, reached_ok, status_phrase) -- status_phrase is worded to drop
    straight into a tool_result_text/log sentence describing what actually happened."""
    cur_pos = pos_before
    cur_q = None
    err_m = float(np.linalg.norm(target_pos - cur_pos))
    for round_i in range(max_rounds):
        start_err_m = float(np.linalg.norm(target_pos - cur_pos))
        cur_q, cur_pos = run_closed_loop_move(robot, target_pos, gripper_sim_rad, "pp-recover")
        err_m = float(np.linalg.norm(target_pos - cur_pos))
        if err_m <= RECOVER_OK_TOL_M:
            return cur_q, cur_pos, True, f"back at {target_label}"
        if round_i < max_rounds - 1:
            progress_m = start_err_m - err_m
            print(f"[VAGENT] pp-recover: round {round_i + 1}/{max_rounds} toward {target_label} "
                  f"left {err_m * 100:.1f}cm remaining (made {progress_m * 100:+.1f}cm of "
                  f"progress this round) -- lifting clear and trying again.")
            lift_target = cur_pos.copy()
            lift_target[2] = max(cur_pos[2], CARRY_Z_CM / 100.0)
            cur_q, cur_pos = run_closed_loop_move(robot, lift_target, gripper_sim_rad, "pp-recover-lift")
    status_phrase = f"still about {err_m * 100:.1f}cm from {target_label} after {max_rounds} attempts"
    if suggest_return_to_neutral:
        status_phrase += (" -- treat the arm's current position as NOT fully safe, and consider "
                           "return_to_neutral if this keeps happening")
    return cur_q, cur_pos, False, status_phrase


def recover_to_entry_pos(robot, entry_pos, gripper_sim_rad, pos_before_recovery):
    """Thin wrapper over move_to_target_robust for the divergence-guard recovery call sites
    (move_relative's two guards, swing_to_cup's two guards)."""
    return move_to_target_robust(robot, entry_pos, gripper_sim_rad, pos_before_recovery,
                                  target_label="a safe position")


def _wrap_to_pi(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def _wrist_flex_tilt_correction_step(q4) -> float:
    """One wrist_flex-only (q4[3]) step nudging gripper_tilt_rad(q4) toward level (0), holding
    shoulder_pan/shoulder_lift/elbow_flex (q4[0:3]) fixed. Used by both stages of
    run_closed_loop_move_staged as the ONE place wrist_flex gets adjusted for tilt -- never
    entangled with a position Jacobian (see that function's big comment above for why mixing
    the two caused real problems).

    2026-12-22 (Ted): "keeping the wrist pitch horizontal is messing up the robot movements.
    lets try not keeping the wrist pitch horizontal" -- then, after a run with it fully off let
    tilt drift to -85..-90deg and trip the divergence guard on almost every move, "lets bring
    back a weaker tilt bias" (see TILT_BIAS_GAIN's own comment for the full story).

    2026-12-22 UPDATE (Ted, after a hardware log showed elbow_flex then wrist_flex itself
    repeatedly pinned against their own joint limits mid-approach): this used to be a full
    clipped NEWTON step every iteration (-tilt_now/tilt_grad) -- i.e. it demanded exactly 0deg
    tilt, as hard as it could ask for it, on every single iteration, regardless of what that
    cost the (r, z) reach solve. At a long reach / low height, asking the gripper to stay
    dead level eats into the same joint travel the arm needs for reach -- wrist_flex (and,
    indirectly, the demand on shoulder_lift/elbow_flex to compensate for wrist_flex not
    contributing to reach) got squeezed into their limits sooner than they would if tilt were
    allowed to drift a bit. Ted: "try shifting to tilt_bias_step rather than the demanding
    _wrist_flex_tilt_correction_step." Can't literally call tilt_bias_step() here -- that
    function solves for a 4-joint (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex) null-space
    direction of the FULL position Jacobian, which would reach into shoulder_pan (held fixed
    all of stage 2, and separately driven in stage 1) and shoulder_lift/elbow_flex (solved
    purely by the (r, z) Jacobian here, with zero tilt responsibility by design -- see the big
    comment above this function for why that separation was the whole fix last time). Re-adding
    a second, competing correction onto those joints would reopen exactly the entanglement that
    redesign existed to close.
    Instead: same MATH tilt_bias_step uses -- a TILT_BIAS_GAIN-scaled gradient-descent step on
    tilt^2 (descent = -tilt_now * tilt_grad, not a Newton step that snaps to exactly 0), clipped
    to the same TILT_BIAS_MAX_RAD bound -- just applied to this one joint alone instead of
    projected across four. This keeps the "wrist_flex alone, no position entanglement" property
    intact while making the tilt demand itself gentle: small corrections when tilt is already
    close to level, tapering off instead of fighting the reach solve for a full per-step
    correction every single iteration. Same TILT_BIAS_GAIN<=0 switch that disables
    run_closed_loop_move's tilt_bias_step also disables this (falls back to holding wherever
    wrist_flex already is -- new_q[3] = q[3] + 0 at both call sites below). wrist_roll
    (dq_wrist_roll, right next to this at both call sites) is a completely separate mechanism and
    keeps holding -90deg regardless, per Ted's explicit "wrist roll should remain -90 degrees.\""""
    if TILT_BIAS_GAIN <= 0.0:
        return 0.0
    tilt_now = gripper_tilt_rad(q4)
    q4_eps = q4.copy()
    q4_eps[3] += TILT_GRAD_EPS_RAD
    tilt_grad = (gripper_tilt_rad(q4_eps) - tilt_now) / TILT_GRAD_EPS_RAD
    descent = -tilt_now * tilt_grad
    step = TILT_BIAS_GAIN * descent
    return float(np.clip(step, -TILT_BIAS_MAX_RAD, TILT_BIAS_MAX_RAD))


def run_closed_loop_move_staged(robot, target_pos, gripper_closed_raw, gripper_open_raw, move_label):
    """Two-stage "aim, then translate" version of run_closed_loop_move -- see
    the AIM_PAN_TOL_RAD/STAGE1_MAX_SECONDS comment above for why this exists
    and when to use it (PRE-grasp cylinder approach only). Same return shape
    (final_q, final_pos) as run_closed_loop_move, so callers can use either --
    unlike that function, this one does NOT take a single gripper_sim_rad to hold
    fixed throughout: per Ted (2026-12-21), the jaw itself should move with the
    two stages -- CLOSED (gripper_closed_raw) through stage 1 while the arm is
    still just rotating/settling height, then OPEN (gripper_open_raw) from the
    very start of stage 2 onward, ready to receive the cylinder by the time the
    straight-in push reaches it. Both are raw setpoints (not sim_rad) -- this
    function converts them itself via gripper_raw_to_sim_rad. The caller's own
    gripper_sim_rad bookkeeping should be updated to gripper_open_raw after this
    returns, since that's the jaw state this function always leaves the real
    gripper in.

    STAGE 1 (aim + settle height): drives the end effector's true azimuth (atan2(pos[1], pos[0]),
    measured from the real FK position, not read off shoulder_pan directly) toward the azimuth of
    target_pos -- atan2(target_pos[1], target_pos[0]). 2026-12-22 (Ted, "stays in the middle" bug
    report): this stage used to assume shoulder_pan's own angle IS the azimuth 1:1 ("direct angle
    target, not a Jacobian solve") and drove new_q[0] = q[0] + (target_azimuth - q[0]) directly.
    That assumption is false on the real arm -- shoulder_pan's URDF origin applies a 180deg flip
    before its own rotation, so d(azimuth)/d(shoulder_pan) is NEGATIVE on real hardware (confirmed
    both by forward_kinematics() directly and by real logs showing the measured shoulder_pan
    reading come back with the opposite sign from atan2(gripper_y, gripper_x), to within a
    fraction of a degree, every time). Driving q[0] straight to target_azimuth therefore aimed the
    gripper at roughly the WRONG azimuth every stage -- it "converged" cleanly (that loop doesn't
    care about correctness, it just forces q[0] to a number) while the real gripper barely moved
    in y at all. Fixed: derive d(azimuth)/d(shoulder_pan) from the Jacobian every iteration
    (damped, same style as the (r,z) solve below) instead of assuming it's +1, and close the loop
    on the actually-measured azimuth. AT THE SAME TIME, shoulder_lift/elbow_flex are driven (via
    the same (r, z) 2-DOF Jacobian stage 2 uses)
    toward (current radius, target_pos's z) -- i.e. rise or sink to the move's target height
    WITHOUT extending outward yet (radius is held at whatever it was when stage 1 started, not
    the move's target radius -- that's stage 2's job). wrist_flex still gets a best-effort
    leveling correction every iteration, anticipating that same-iteration (r, z) move (see stage
    2's big comment on why the feedforward matters) -- but (2026-12-22, Ted) tilt is NOT a
    convergence requirement: it was always a proxy for "approach correctly," not the actual goal,
    and gating on it meant stages routinely burned their whole STAGE1_MAX_SECONDS budget whenever
    wrist_flex couldn't quite reach level, even once pan/height/wrist_roll were already fine.
    wrist_roll keeps converging toward WRIST_ROLL_HOLD_RAD throughout, same proportional term as
    the combined solver, and -- like wrist_roll -- is just continuously corrected, never gated on.
    The point: get rotation + target height (+ wrist_roll, + best-effort level tilt) correct
    FIRST, while the arm is still at its current reach, so stage 2 only has to push straight out
    to the target radius from an already-aimed, already-right-height starting point.

    STAGE 2 (translate): with shoulder_pan now at the aimed angle and held fixed (it never
    moves again this call), solves for RADIUS and HEIGHT only -- target_r =
    hypot(target_pos[0], target_pos[1]), target_z = target_pos[2] -- using a proper 2-DOF
    Jacobian over [shoulder_lift, elbow_flex] (dr/dq derived from dx/dq, dy/dq via the chain
    rule on r=hypot(x,y)). wrist_flex is NOT part of this Jacobian at all -- it's driven
    separately, every iteration, by the same single-joint tilt correction stage 1 uses (see
    _wrist_flex_tilt_correction_step), with zero entanglement with the position solve. See
    the big comment above this function for why (r, z) replaces (x, y, z) here: with
    shoulder_pan fixed, x and y aren't independently reachable anyway, so solving for them
    directly was asking 3 joints for 3 outputs from a system with only 2 real independent
    directions -- a true singularity that caused repeated height excursions on real hardware.
    Same per-step clamp, convergence/plateau/timeout structure as the combined solver.
    wrist_roll keeps holding throughout; gripper_sim_rad is never touched by this function
    (same convention as run_closed_loop_move -- the jaw is the caller's business, set before
    and held fixed through both stages here)."""
    obs, sim_rad, q, pos = read_arm_q(robot)
    final_q, final_pos = q, pos

    gripper_closed_sim_rad = gripper_raw_to_sim_rad(gripper_closed_raw)
    gripper_open_sim_rad = gripper_raw_to_sim_rad(gripper_open_raw)

    # ---- Stage 1: aim (shoulder_pan to target azimuth) + settle height (shoulder_lift/
    # elbow_flex to target z, radius HELD at whatever it is right now) + level tilt (wrist_flex)
    # -- gripper held CLOSED throughout (see docstring) -- see the docstring above and the big
    # 2026-12-21 comment above this function. ----
    target_azimuth_rad = math.atan2(target_pos[1], target_pos[0])
    target_z = target_pos[2]
    hold_r = math.hypot(pos[0], pos[1])  # radius snapshot -- stage 1 does NOT extend outward
    stage1_start = time.time()
    iteration = 0
    while time.time() - stage1_start < STAGE1_MAX_SECONDS:
        obs, sim_rad, q, pos = read_arm_q(robot)
        final_q, final_pos = q, pos
        cur_azimuth = math.atan2(pos[1], pos[0])
        pan_err = _wrap_to_pi(target_azimuth_rad - cur_azimuth)  # true azimuth error, not q[0]-based
        tilt_now = gripper_tilt_rad(q[:4])
        wrist_roll_err = WRIST_ROLL_HOLD_RAD - q[4]
        cur_r = math.hypot(pos[0], pos[1])
        height_err = target_z - pos[2]
        pan_converged = abs(pan_err) <= AIM_PAN_TOL_RAD
        # 2026-12-22 (Ted): tilt is NOT part of the convergence gate any more -- it was a proxy
        # for "approach correctly," not the actual goal (approach direction + z height are what
        # matter for the grasp). wrist_flex still gets a best-effort leveling correction every
        # iteration below (same as wrist_roll always has -- continuously corrected, never gated
        # on), but the stage no longer waits out its whole timeout just because wrist_flex can't
        # quite reach level -- that was the real cause of these stages burning their full 5s even
        # when pan/height/wrist_roll were already fine within a second. tilt_now/AIM_TILT_TOL_RAD
        # are kept only for the diagnostic print below.
        tilt_converged = abs(tilt_now) <= AIM_TILT_TOL_RAD  # diagnostic only -- NOT in the gate
        wrist_converged = abs(wrist_roll_err) <= WRIST_ROLL_TOL_RAD
        height_converged = abs(height_err) <= AIM_HEIGHT_TOL_M
        elapsed = time.time() - stage1_start
        print(f"[VAGENT]     {move_label}-aim t={elapsed:.2f}s iter={iteration}: "
              f"azimuth={math.degrees(cur_azimuth):+.2f}deg (target {math.degrees(target_azimuth_rad):+.2f}, "
              f"err {math.degrees(pan_err):+.2f})  [shoulder_pan q0={math.degrees(q[0]):+.2f}deg]  "
              f"tilt={math.degrees(tilt_now):+.1f}deg "
              f"(not gated -- informational only)  "
              f"z={pos[2]*100:+.2f}cm (target {target_z*100:+.2f}, tol {AIM_HEIGHT_TOL_M*100:.1f})")

        if pan_converged and wrist_converged and height_converged:
            print(f"[VAGENT]     {move_label}-aim converged (pan within "
                  f"{math.degrees(AIM_PAN_TOL_RAD):.1f}deg, height within "
                  f"{AIM_HEIGHT_TOL_M*100:.1f}cm, wrist_roll within "
                  f"{math.degrees(WRIST_ROLL_TOL_RAD):.1f}deg; tilt={math.degrees(tilt_now):+.1f}deg, "
                  f"not required).")
            break

        # Full 5-joint position Jacobian, computed once and sliced below for both the pan/azimuth
        # correction (column 0) and the (r, z) correction (columns 1, 2). 2026-12-22 fix: pan used
        # to be driven as new_q[0] = q[0] + pan_err, assuming d(azimuth)/d(shoulder_pan) = +1. On
        # the real arm it's negative (see docstring above) -- derive it from the Jacobian instead
        # of assuming it, same damped-least-squares style as the (r,z) solve just below.
        J_full = jacobian_position(q)  # (3,5): d(x,y,z)/d(all 5 arm joints)
        dxdy_dq0 = J_full[:2, 0]  # (dx/d(shoulder_pan), dy/d(shoulder_pan))
        az_denom = max(pos[0] ** 2 + pos[1] ** 2, 1e-10)
        d_az_dq0 = (pos[0] * dxdy_dq0[1] - pos[1] * dxdy_dq0[0]) / az_denom  # d(atan2(y,x))/dq0
        dq_pan_raw = (d_az_dq0 * pan_err) / (d_az_dq0 ** 2 + IK_DAMPING ** 2)  # scalar damped solve
        dq_pan = float(np.clip(dq_pan_raw, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD))

        # (r, z) 2-DOF Jacobian over [shoulder_lift, elbow_flex], same derivation as stage 2's --
        # target is (hold_r, target_z): rise/sink in place, don't extend outward yet.
        J_xy_z = J_full[:, 1:3]  # (3,2): d(x,y,z)/d(shoulder_lift, elbow_flex)
        r_safe = max(cur_r, 1e-6)
        dr_dq = (pos[0] * J_xy_z[0, :] + pos[1] * J_xy_z[1, :]) / r_safe
        dz_dq = J_xy_z[2, :]
        J_rz = np.vstack([dr_dq, dz_dq])  # (2,2)
        remaining_rz = np.array([hold_r - cur_r, height_err])
        J_pinv_rz = J_rz.T @ np.linalg.inv(J_rz @ J_rz.T + (IK_DAMPING ** 2) * np.eye(2))
        dq2 = np.clip(J_pinv_rz @ remaining_rz, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)

        # Same feedforward as stage 2: anticipate this iteration's (r, z) move before computing
        # wrist_flex's tilt correction, so it cancels where tilt is ABOUT to be, not where it was
        # a step ago (see stage 2's big comment for the full reasoning).
        q4_anticipated = q[:4].copy()
        q4_anticipated[1] += dq2[0]
        q4_anticipated[2] += dq2[1]
        dq_wrist_flex = _wrist_flex_tilt_correction_step(q4_anticipated)
        dq_wrist_roll = float(np.clip(wrist_roll_err, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD))

        new_q = q.copy()
        new_q[0] = q[0] + dq_pan
        new_q[1] = q[1] + dq2[0]
        new_q[2] = q[2] + dq2[1]
        new_q[3] = q[3] + dq_wrist_flex
        new_q[4] = q[4] + dq_wrist_roll
        clamped_names = []
        for i, name in enumerate(ARM_JOINT_NAMES):
            lo, hi = JOINT_LIMITS_RAD[name]
            requested = new_q[i]
            new_q[i] = float(np.clip(new_q[i], lo, hi))
            if abs(new_q[i] - requested) > 1e-6:
                clamped_names.append(name)
        if clamped_names:
            print(f"[VAGENT]     {move_label}-aim: hit joint limit(s) on "
                  f"{', '.join(clamped_names)} -- cannot move further this direction.")

        new_sim_rad = {name: new_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
        new_sim_rad["gripper"] = gripper_closed_sim_rad
        robot.send_action(sim_radians_to_raw(new_sim_rad))
        time.sleep(LOOP_PAUSE_S)
        iteration += 1
    else:
        print(f"[VAGENT]     {move_label}-aim hit the {STAGE1_MAX_SECONDS:.0f}s stage cap "
              f"without converging cleanly -- proceeding to translate anyway.")

    # ---- Stage 2: translate (radius + height via shoulder_lift/elbow_flex only; wrist_flex
    # handles tilt on its own, separately; shoulder_pan fixed) -- gripper opens to
    # gripper_open_raw starting right here, per Ted (2026-12-21) -- see the big comment above
    # this function for why (r, z) replaces a flawed (x, y, z) formulation here. ----
    print(f"[VAGENT]     {move_label}: opening gripper (closed -> {gripper_open_raw:.1f} raw) "
          f"for the straight-in push.")
    target_r = math.hypot(target_pos[0], target_pos[1])
    target_z = target_pos[2]
    start_time = time.time()
    err_window = []
    iteration = 0
    while time.time() - start_time < MAX_TOTAL_SECONDS_PER_MOVE:
        obs, sim_rad, q, pos = read_arm_q(robot)
        final_q, final_pos = q, pos
        remaining = target_pos - pos
        err_m = float(np.linalg.norm(remaining))  # still the true 3D error, for logging/exit
        cur_r = math.hypot(pos[0], pos[1])
        wrist_roll_err = WRIST_ROLL_HOLD_RAD - q[4]
        wrist_converged = abs(wrist_roll_err) <= WRIST_ROLL_TOL_RAD
        elapsed = time.time() - start_time
        tilt_deg = math.degrees(gripper_tilt_rad(q[:4]))
        print(f"[VAGENT]     {move_label}-translate t={elapsed:.2f}s iter={iteration}: "
              f"pos={np.round(pos, 4).tolist()}  err={err_m*100:.3f}cm  "
              f"r={cur_r*100:.2f}cm(target {target_r*100:.2f})  "
              f"pan(held)={math.degrees(q[0]):+.2f}deg  tilt={tilt_deg:+.1f}deg")

        if err_m <= POS_TOL_M and wrist_converged:
            print(f"[VAGENT]     {move_label}-translate converged (err={err_m*100:.3f}cm <= tol, "
                  f"wrist_roll within {math.degrees(WRIST_ROLL_TOL_RAD):.1f}deg of hold).")
            break

        err_window.append(err_m)
        if len(err_window) > PLATEAU_WINDOW:
            err_window.pop(0)
            if (err_window[0] - err_window[-1]) < PLATEAU_EPS_M and wrist_converged:
                print(f"[VAGENT]     {move_label}-translate plateaued at err={err_m*100:.3f}cm — "
                      f"moving on.")
                break

        # (r, z) Jacobian over [shoulder_lift, elbow_flex] only -- derive dr/dq from dx/dq,
        # dy/dq via the chain rule on r = hypot(x, y): dr = (x*dx + y*dy) / r.
        J_xy_z = jacobian_position(q)[:, 1:3]  # (3,2): d(x,y,z)/d(shoulder_lift, elbow_flex)
        r_safe = max(cur_r, 1e-6)
        dr_dq = (pos[0] * J_xy_z[0, :] + pos[1] * J_xy_z[1, :]) / r_safe
        dz_dq = J_xy_z[2, :]
        J_rz = np.vstack([dr_dq, dz_dq])  # (2,2)
        remaining_rz = np.array([target_r - cur_r, target_z - pos[2]])
        J_pinv_rz = J_rz.T @ np.linalg.inv(J_rz @ J_rz.T + (IK_DAMPING ** 2) * np.eye(2))
        dq2 = np.clip(J_pinv_rz @ remaining_rz, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)

        # Feedforward: shoulder_lift/elbow_flex are about to move by dq2 THIS iteration, and
        # since both contribute directly to gripper pitch, that shifts tilt before wrist_flex's
        # own correction would otherwise react to it (next iteration). Evaluate the tilt
        # correction at the POST-dq2 joint angles, not the stale pre-dq2 ones, so wrist_flex
        # cancels where tilt is ABOUT to be, not where it was a step ago. Without this, wrist_flex
        # (one joint, capped at PER_STEP_MAX_RAD/iter) is structurally unable to keep up with
        # shoulder_lift+elbow_flex (two joints, each also capped at PER_STEP_MAX_RAD/iter, both
        # pushing tilt the same direction) during any translate big enough to saturate both --
        # which is exactly what let tilt balloon during long real-hardware translates and, after
        # enough of that, run wrist_flex into its own limit so stage 1 could no longer correct it
        # at all on later stages.
        q4_anticipated = q[:4].copy()
        q4_anticipated[1] += dq2[0]
        q4_anticipated[2] += dq2[1]
        dq_wrist_flex = _wrist_flex_tilt_correction_step(q4_anticipated)
        dq_wrist_roll = float(np.clip(wrist_roll_err, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD))

        new_q = q.copy()
        new_q[1] = q[1] + dq2[0]
        new_q[2] = q[2] + dq2[1]
        new_q[3] = q[3] + dq_wrist_flex
        # new_q[0] (shoulder_pan) intentionally left untouched -- that's the whole point of stage 2.
        new_q[4] = q[4] + dq_wrist_roll
        clamped_names = []
        for i, name in enumerate(ARM_JOINT_NAMES):
            lo, hi = JOINT_LIMITS_RAD[name]
            requested = new_q[i]
            new_q[i] = float(np.clip(new_q[i], lo, hi))
            if abs(new_q[i] - requested) > 1e-6:
                clamped_names.append(name)
        if clamped_names:
            print(f"[VAGENT]     {move_label}-translate: hit joint limit(s) on "
                  f"{', '.join(clamped_names)} -- cannot move further this direction.")

        new_sim_rad = {name: new_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
        new_sim_rad["gripper"] = gripper_open_sim_rad
        robot.send_action(sim_radians_to_raw(new_sim_rad))
        time.sleep(LOOP_PAUSE_S)
        iteration += 1
    else:
        print(f"[VAGENT]     {move_label}-translate hit the {MAX_TOTAL_SECONDS_PER_MOVE:.0f}s hard "
              f"cap without converging/plateauing cleanly.")

    return final_q, final_pos


def hold_and_capture(robot, hold_q, gripper_sim_rad, out_path, move_label):
    """Same as capture_3_points_closed_loop.py's hold_and_capture, PLUS: also
    runs the vision grip-point detector on the exact same captured frame, so
    the final SUMMARY can report FK position AND the vision-measured grip
    point side by side for every waypoint. Returns (captured_pos_m,
    vision_xy_cm, n_dots)."""
    hold_sim_rad = {name: hold_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
    hold_sim_rad["gripper"] = gripper_sim_rad
    hold_action = sim_radians_to_raw(hold_sim_rad)

    captured_pos_m = None
    captured_frame = None
    vision_xy_cm = (None, None)
    n_dots = 0
    for hi in range(HOLD_ITERS):
        if hi == CAPTURE_AT_ITER:
            obs = robot.get_observation()
            sim_rad = raw_obs_to_sim_radians(obs)
            q_cap = np.array([sim_rad[n] for n in ARM_JOINT_NAMES])
            captured_pos_m = forward_kinematics(q_cap)[:3, 3]
            captured_frame = obs["overhead"]
            vx, vy, n_dots = grip_point_base_link_cm(captured_frame)
            vision_xy_cm = (vx, vy)
            deg = {k: math.degrees(v) for k, v in sim_rad.items()}
            tilt_deg_cap = math.degrees(gripper_tilt_rad(q_cap[:4]))
            vision_str = "n/a (0 dots)" if vx is None else f"({vx:+.2f},{vy:+.2f})cm ({n_dots}/3 dots)"
            print(f"[VAGENT]   {move_label} captured at hold iter {hi}: "
                  f"FK pos={np.round(captured_pos_m, 5).tolist()}  vision grip pt={vision_str}  "
                  f"tilt={tilt_deg_cap:+.1f}deg (0=level)  "
                  f"joints(deg)={{shoulder_pan:{deg['shoulder_pan']:+.1f}, "
                  f"shoulder_lift:{deg['shoulder_lift']:+.1f}, "
                  f"elbow_flex:{deg['elbow_flex']:+.1f}, "
                  f"wrist_flex:{deg['wrist_flex']:+.1f}, "
                  f"wrist_roll:{deg['wrist_roll']:+.1f}}}")
        robot.send_action(hold_action)
        time.sleep(LOOP_PAUSE_S)

    ok = cv2.imwrite(out_path, cv2.cvtColor(captured_frame, cv2.COLOR_RGB2BGR))
    if not ok:
        print(f"[VAGENT]   {move_label} FAILED to write {out_path}")
    else:
        print(f"[VAGENT]   {move_label} saved image to {out_path}")

    return captured_pos_m, vision_xy_cm, n_dots


# ─────────────────────────────────────────────────────────────────────────────
# Agent loop
# ─────────────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "move_relative",
        "description": "Move the gripper by this much in the robot's base_link frame, in "
                        "centimeters, measured from the CURRENT grip point you were just given "
                        "(the real, vision-measured midpoint of the gripper's 3 blue marker dots "
                        "-- not a simulated or estimated position). Clamped to a per-axis maximum "
                        "per call -- see the stage message for the current clamp value.",
        "input_schema": {
            "type": "object",
            "properties": {
                "dx_cm": {"type": "number", "description": "Base_link-frame X delta, centimeters."},
                "dy_cm": {"type": "number", "description": "Base_link-frame Y delta, centimeters."},
            },
            "required": ["dx_cm", "dy_cm"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "done",
        "description": "Call this when you believe the grip point has reached the target (within "
                        "a centimeter or two), or you want to stop trying for this waypoint. Does "
                        "not itself end the whole run -- just this waypoint's stage loop, moving "
                        "on to the next one.",
        "input_schema": {
            "type": "object",
            "properties": {
                "believed_close": {"type": "boolean",
                                    "description": "Your own best guess at whether you reached the target."},
            },
            "required": ["believed_close"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

SYSTEM_PROMPT = """You are controlling a real SO-101 robot arm with a gripper, viewed from a fixed \
overhead camera looking down at a 1cm-grid paper mat. The gripper has 3 small blue marker dots \
painted on it (the hinge, and the two fingertips) -- a vision system detects these dots in each \
image and reports their midpoint as the "grip point": a REAL, physically measured position in the \
robot's base_link frame (centimeters), not a simulated or estimated one. Your job each waypoint is \
to move that grip point to a given absolute target (x_cm, y_cm) by calling move_relative with a \
(dx_cm, dy_cm) correction, as many times as it takes, then call done() once you believe you're \
close enough (within a centimeter or two is fine). The numeric grip point and target are both \
given to you directly in the same (x_cm, y_cm) base_link frame every stage, so "target minus \
current" tells you the needed (dx_cm, dy_cm) directly -- you do not need to work out image pixel \
directions yourself. Still look at the image each stage as a sanity check against the numbers (is \
the gripper roughly where you'd expect given the stated grip point, does the correction you're \
about to make look like it points the right way across the mat): the numbers are measured ground \
truth and should be trusted over your own visual read if the two ever conflict, but a large \
unexplained conflict between what the image shows and what the numbers say is worth a cautious, \
smaller move rather than a large confident one. If the grip point could not be measured this stage \
(0 of the 3 dots detected -- the gripper is likely out of frame or occluded), do not guess a \
position; either make a small, cautious move back toward the center of the visible mat, or wait by \
making no move and calling done(believed_close=false) if you're genuinely stuck. A move_relative \
call will be REJECTED outright (not executed, you'll be told why) if it is predicted to push the \
grip point too close to the edge of -- or outside -- the camera's view: you cannot command the arm \
to a point where the 3 dots would stop being visible, even as an intermediate step toward a target \
that's otherwise reachable. If you get this rejection, don't just repeat the same move -- try a \
smaller step, a different direction, or a path that curves back through the visible part of the mat. \
Write one short sentence of reasoning (what you observe, what you've decided, in concrete numbers) \
before every tool call."""


# ─────────────────────────────────────────────────────────────────────────────
# PICK-AND-PLACE tools + system prompt -- ported from run_agent_in_sim.py's
# cylinder->cup task (see module docstring's PICK-AND-PLACE MODE section for
# what changed vs. that sim version and why).
# ─────────────────────────────────────────────────────────────────────────────
PICK_PLACE_TOOLS = [
    {
        "name": "locate_object",
        "description": "Convert a pixel location you've identified in the CURRENT overhead camera "
                        "image into a base_link-frame (x_cm, y_cm) position. This assumes the pixel "
                        "lies flat on the mat -- pick the CENTER of the object's visible shape (its "
                        "centroid), not an edge, since the center is the position you actually need to "
                        "reach, not wherever the object's edge happens to be; see the system prompt for "
                        "why. This is a vision-based estimate from YOUR pixel read, not ground truth "
                        "(there is no ground truth for the cylinder or cup on this real robot), so call "
                        "it again if you're unsure or after a move that changed what's in view.",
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
        "description": "Move the gripper by this much in the robot's base_link frame, in "
                        "centimeters, measured from your CURRENT position (forward-kinematics, exact "
                        "-- given to you every stage). Clamped to a per-axis maximum per call -- see "
                        "the stage message for the current clamp value. A move predicted to push the "
                        "gripper too close to/outside the camera's view will be REJECTED outright.",
        "input_schema": {
            "type": "object",
            "properties": {
                "dx_cm": {"type": "number", "description": "Base_link-frame X delta, centimeters."},
                "dy_cm": {"type": "number", "description": "Base_link-frame Y delta, centimeters."},
                "dz_cm": {"type": "number", "description": "Height delta, centimeters, positive = up "
                                                            "(height is measured directly above the "
                                                            "mat surface -- see the stage message)."},
            },
            "required": ["dx_cm", "dy_cm", "dz_cm"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "swing_to_cup",
        "description": "Carries an already-grasped cylinder across to directly above the "
                        f"last-located cup position in one controller-driven move: a smooth curved "
                        f"path that swings around the robot's own base rather than cutting straight "
                        f"over it, held at or above {SWING_MIN_Z_CM:.0f}cm (it will lift first if "
                        f"you're currently lower than that) for the entire crossing. Use this instead "
                        f"of several move_relative calls for the carry-to-cup crossing -- the arc "
                        f"shape and height floor are handled for you, which is more reliable than "
                        f"hand-driving dx/dy/dz deltas across that distance. Requires the gripper to "
                        f"be CLOSED (holding the cylinder) and locate_object(cup) to have been called "
                        f"at least once already this attempt. Ends up positioned above the cup, not "
                        f"on top of it -- you'll still need to re-check alignment with locate_object "
                        f"and descend/open_gripper yourself afterward. If a safety guard trips partway "
                        f"across, it recovers to a safe position and tells you so in the result rather "
                        f"than silently continuing.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "open_gripper",
        "description": "Open the gripper to this run's calibrated OPEN position.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "close_gripper",
        "description": "Close the gripper to this run's calibrated CLOSED position.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "done",
        "description": "Call this when you believe the task is complete (cylinder placed in the cup "
                        "and you've retreated clear of it) or you want to stop trying this attempt. "
                        "This does not itself determine success -- whether it worked is judged "
                        "separately after you call this.",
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
    {
        "name": "return_to_neutral",
        "description": "Immediately and safely drives the arm straight back to the fixed, known-safe "
                        "neutral/rest position using the robot's own closed-loop controller (the same "
                        "move used at startup and between attempts), then ends this attempt as a "
                        "failure -- you do not need to call done afterward. Call this instead of "
                        "move_relative whenever you are stuck, lost, uncertain where you actually are, "
                        "or worried a further move could knock over or collide with the cylinder, the "
                        "cup, or the mat edge -- it is always a safer choice than guessing with another "
                        "move_relative. You don't need to open the gripper first; it moves back exactly "
                        "as it currently is (open or closed).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
]

SYSTEM_PROMPT_PICK_PLACE = f"""You are controlling a real SO-101 robot arm with a gripper, viewed \
from a fixed overhead camera looking down at a 1cm-grid paper mat, to pick up a cylinder and place \
it inside a cup. The cylinder is expected to be GREEN and the cup YELLOW/ORANGE, but trust your own \
eyes over that description if the image clearly shows otherwise -- the robot arm and gripper \
themselves are white/grey/dark, not either of those colors.

Each stage you are shown the current overhead camera image, your gripper's exact base_link-frame \
position in centimeters (x_cm, y_cm, z_cm -- from forward kinematics, this part is exact, not an \
estimate), and, separately, a vision-measured "grip point" (the real midpoint of 3 blue marker dots \
on the gripper itself, closer to where the jaws actually meet an object than the forward-kinematics \
point is -- useful for fine alignment right before closing the gripper). If none of the 3 dots can be \
seen this stage (out of frame or occluded), you'll instead be given the forward-kinematics position \
again as a stand-in for the grip point, clearly labeled as a fallback -- it's exact, just not quite \
the same point (the wrist/gripper frame rather than the jaw contact point), and move_relative still \
works normally when this fallback is in effect; you don't need to stop and wait for the dots to \
reappear before moving again. Z here is centimeters directly above the MAT SURFACE -- not an absolute \
floor height with anything to subtract, unlike some other setups you may have seen described.

You are NOT given the cylinder's or cup's position directly -- there is no ground truth for either \
on this real robot. locate_object's pixel-to-position conversion assumes the pixel you give it is \
sitting FLAT ON THE MAT (zero height) -- it has no way to know when a pixel is actually showing the \
TOP of an object that sits a little above the mat instead. When you pick a pixel for locate_object, \
use the CENTER of the object's visible shape -- its centroid, the middle of the whole outline -- not \
an edge. The position you actually need to reach is the object's center, not wherever its edge \
happens to be: picking an edge pixel instead gives you an estimate that is still short of where you \
need to end up by roughly the object's own radius, every single time, which is itself a real source \
of the short grasps and short carries you've been stopping at -- separate from, and stacking on top \
of, anything else going on. Picking the center does reintroduce a smaller bias from this camera not \
being mounted dead-center over the whole mat (the visually apparent center shows a little more of a \
taller object's raised top than of where it actually touches the mat) -- but that's a much smaller \
error, generally under a cm, than the multi-cm-to-several-cm shortfall from aiming at an edge instead \
of the center you actually need. This is a rough estimate either way, not an exact one: call \
locate_object again and re-center as you get close rather than trusting one distant estimate, and \
once you're within a stage or two of grasping, trust your own tracked position getting closer over \
the exact locate_object number. After the arm has moved, it may be closer to (or overlapping) one of \
the objects in the image than before; look carefully and pick a pixel that's actually the right color \
for the object you're locating, not a pixel on the arm/gripper itself.

A reasonable grasp height is around {GRASP_Z_CM:.1f}cm above the mat (adjust from what you actually \
see -- this is a starting estimate, not a guarantee for this specific cylinder) and a reasonable \
release height over the cup is around {PLACE_Z_CM:.1f}cm above the mat.

Once you've grasped the cylinder and confirmed it with the lift-test below: call locate_object(cup) \
if you haven't already this attempt, then call swing_to_cup. That one tool call carries the cylinder \
all the way across to directly above the cup for you -- it lifts first if needed, swings around the \
robot's own base on a curved path instead of cutting straight across it, and holds at or above \
{SWING_MIN_Z_CM:.0f}cm (around {CARRY_Z_CM:.1f}cm target) for the entire crossing. Use it instead of \
hand-driving the crossing yourself with several move_relative calls: a carry below {SWING_MIN_Z_CM:.0f}cm \
drags the cylinder along the mat instead of clearing it, and a straight line near the robot's own base \
(base_link (0, 0), roughly the middle of the mat) forces several joints toward their limits at once and \
can stall the arm mid-crossing with the cylinder still in the jaws -- both have actually happened before, \
and swing_to_cup exists specifically so you don't have to manage either one by hand. It leaves you \
positioned above the cup, not on top of it -- re-check alignment with locate_object(cup) afterward \
before descending, the same as you would after any other move. If swing_to_cup reports that a safety \
guard tripped partway across, it has already recovered to a safe position -- check the image and your \
position before deciding whether to retry it, try a smaller move_relative instead, or call \
return_to_neutral. Plain move_relative is still there for small corrections (nudging your final position \
over the cup, retreating after release, and so on) -- swing_to_cup is specifically for the one \
cylinder-to-cup crossing itself.

BEFORE you've grasped anything, approaching the cylinder works the OPPOSITE way: stay LOW, around \
{APPROACH_Z_CM:.1f}cm above the mat, for the WHOLE approach -- do not climb up and sidle over before \
descending. Here's why: the camera's view of a pixel's real-world position assumes whatever you're \
looking at is sitting flat on the mat. The higher the gripper actually is above the mat, the more \
that assumption is wrong, so the higher you fly during the approach, the less you can trust your own \
tracked position relative to the cylinder -- "looks aligned" while high can quietly be off by several \
cm, which only becomes visible once you finally descend, and that's exactly how the cylinder ends up \
knocked over or shoved out of place: not from arriving low, but from correcting a misalignment you \
couldn't actually see while you were high. Staying low the whole time keeps what you're seeing \
trustworthy throughout, instead of accurate-looking from up high and wrong by the time you get low \
enough to check. So: approach directly -- re-run locate_object on the cylinder often (every stage or \
two, not just once at the start) as you get closer, and each move_relative should point straight at \
its most recent estimated position, closing both the x and y gap together rather than sidling up from \
one side and correcting the other axis separately at the end. A move that curves in from an angle and \
needs a final sideways correction right next to the cylinder is the failure mode to avoid -- converge \
on it directly instead. You'll also be shown an explicit height warning if you climb too high while \
not yet aligned (the opposite direction from the POST-grasp carry warning above) -- but don't wait \
for that warning to appear before you start watching your own height; check it every stage, the same \
way you check your x,y position.

After you call close_gripper, do NOT judge whether the grasp worked from the camera image alone. The \
overhead camera looks straight down, so a cylinder held firmly between the jaws can still show its \
color near/under the gripper after closing -- that is NOT reliable evidence you missed it, and \
closing on the cylinder successfully is common even when it still looks "visible" from this angle. \
Never call open_gripper as your very next action right after close_gripper based on the image alone \
-- that throws away a grasp that very likely succeeded. Instead, always verify by lifting first: \
call move_relative with a small positive dz_cm only (e.g. +3 to +5cm, dx=dy=0) and look at the next \
image. If the cylinder moved up with the gripper (it has left its old spot on the table, shrunk, or \
disappeared from view because it's now behind/under the gripper), the grasp succeeded -- keep it \
closed and proceed to carry it to the cup. Only if the cylinder is still sitting in its old spot on \
the table, unmoved, after that lift, should you conclude the grasp missed and call open_gripper to \
retry. IMPORTANT exception: if the cylinder was already close to the CENTER of the image right before \
you closed the gripper (near where the overhead camera looks straight down), a pure vertical lift \
there barely shifts its PIXEL position at all -- centered objects don't move sideways in frame when \
they rise straight toward a camera looking straight down at them, they mainly look BIGGER/closer \
instead. In that situation, "same pixel position as before" is NOT evidence of a miss -- judge success \
by whether the cylinder looks noticeably larger/closer and still sits between the jaws. Only read \
"unchanged position AND unchanged size" as a miss. This lift-test is the one reliable way to tell a \
successful grasp from a miss on this robot -- there is no ground-truth check behind the scenes here, \
unlike in simulation, so trust it over any visual impression formed before lifting. Your very next \
action after a lift-test move_relative must be preceded by a reasoning sentence that explicitly says \
whether the cylinder visibly moved up with the gripper or is still sitting on the table -- before you \
decide anything else. If you genuinely cannot tell from the image, treat it as a miss and call \
open_gripper to retry rather than assuming success and moving on.

Your goal before closing the gripper is to place the grip point ON the cylinder, not just somewhere \
close to it -- "close to it" and "on it" are not the same thing, and a position that's still clearly \
a couple cm short is not something to grasp through and hope for the best. Each stage (while the \
gripper is still open) you're shown your remaining distance in x,y to your last located cylinder \
position -- treat that number literally: if it's more than about 1cm, you are not there yet, full \
stop, regardless of how things look in the picture. That number is also only as good as your last \
locate_object call on the cylinder -- if that was more than a stage or two ago, re-run it for a FRESH \
reading before you trust the distance, rather than assuming a few-stages-old estimate still holds \
and closing on the strength of it. Only close the gripper once a RECENT check (this stage or the one \
before) actually shows you within about 1cm, not "probably close enough by now." That said, don't \
dither forever once you genuinely are there: a confirmed, FRESH within-1cm reading at or near grasp \
height means commit and close rather than making yet another small corrective move_relative -- \
lingering at grasp height while repeatedly re-centering lets your height drift further than you \
intend as a side effect, which is its own way to bump or topple the cylinder before you ever call \
close_gripper.

A move_relative call will be REJECTED outright (not executed, you'll be told why) if it is predicted \
to push the gripper too close to the edge of -- or outside -- the camera's view. If you get this \
rejection, don't just repeat the same move -- try a smaller step, a different direction, or a path \
that curves back through the visible part of the mat.

If you ever lose track of where you actually are, can't tell what a camera view shows, keep getting \
moves rejected or guarded, or you're simply not confident the next move is safe -- call \
return_to_neutral instead of taking another guess with move_relative. It drives straight back to a \
fixed, known-safe rest position and ends the attempt cleanly on its own; that is always a better \
outcome than pushing through uncertainty and risking a collision with the cylinder, the cup, or the \
mat itself. There's no penalty beyond the attempt not succeeding -- a new attempt starts right after.

Before every tool call, first write ONE short sentence (two at most) stating what you observe and \
what you've decided to do about it, in plain concrete terms -- for example: "I see the cylinder is \
about 6cm right and 3cm toward me from the gripper, so I'll move (6, -3, 0) cm to get above it." or \
"The gripper is now directly over the cylinder at grasp height, so I'll close the gripper." Always \
state the actual numbers you're acting on, not just a vague description. Then make EXACTLY ONE TOOL \
CALL. Never respond with text only and no tool call, and never more than one tool call. A typical \
successful sequence looks like: locate_object(cylinder), move above it, locate_object(cylinder) \
again to confirm/refine as you get close, descend to grasp height, close_gripper, do the small \
lift-test described above to confirm the grasp before trusting it, then locate_object(cup) and \
swing_to_cup to cross the workspace, locate_object(cup) again to re-check alignment, move above the \
cup, THEN descend, open_gripper, retreat upward, done. Take small, deliberate moves -- you'll see the \
result and can correct next stage. A stage with no tool call ends the attempt as a failure."""


def build_stage_user_content(frame_rgb, grip_xy_cm, n_dots, target_xy_cm, stage, max_stages,
                              label, move_clamp_cm):
    png_b64 = frame_to_base64_png(frame_rgb)
    img_h, img_w = frame_rgb.shape[:2]
    gx, gy = grip_xy_cm
    tx, ty = target_xy_cm
    if gx is None:
        grip_text = ("Grip point: COULD NOT BE MEASURED this frame (0 of the gripper's 3 blue "
                      "dots detected -- it's likely out of camera frame or occluded this frame). "
                      "No numeric position is available this stage.")
        err_text = f"Target: ({tx:+.2f}, {ty:+.2f}) cm\n"
    else:
        err_cm = math.hypot(tx - gx, ty - gy)
        grip_text = (f"Grip point (vision-measured, {n_dots}/3 marker dots detected): "
                     f"({gx:+.2f}, {gy:+.2f}) cm")
        err_text = f"Target: ({tx:+.2f}, {ty:+.2f}) cm  |  remaining distance: {err_cm:.2f} cm\n"
    state_text = (
        f"Waypoint {label!r} -- stage {stage + 1}/{max_stages} (nominal budget -- call done() once "
        f"you believe you're close enough, don't feel forced to use every stage).\n"
        f"{grip_text}\n"
        f"{err_text}"
        f"move_relative is clamped to +/-{move_clamp_cm:.1f}cm per axis this run.\n"
        f"Image size: {img_w}x{img_h} px.\n"
        "Respond with exactly one tool call now (move_relative or done)."
    )
    return [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
        {"type": "text", "text": state_text},
    ]


def build_stage_user_content_pick_place(frame_rgb, fk_xy_cm, fk_z_cm, grip_xy_cm, n_dots,
                                         gripper_is_open, stage, max_stages,
                                         nav_target_xy_cm=None, nav_safe_height_cm=None, nav_label="",
                                         nav_warn_above=False, using_fk_fallback=False):
    """PICK-AND-PLACE MODE version of build_stage_user_content -- see module
    docstring. Shows FK position (exact, used for move execution) AND the
    vision-measured grip point (closer to the real jaw contact point, useful
    for fine alignment) side by side, rather than just one or the other.

    nav_target_xy_cm/nav_safe_height_cm/nav_label/nav_warn_above: when the
    caller passes these (nav_target_xy_cm = the last-located position of
    whatever's being approached, cylinder or cup), this computes and inserts
    an explicit, per-stage HEIGHT WARNING whenever height is on the wrong
    side of nav_safe_height_cm while still more than
    APPROACH_XY_ALIGN_TOL_CM away in x,y -- reinforcing the system prompt's
    height-discipline instructions every single stage instead of relying on
    the agent to remember them from the start of the conversation.
    nav_warn_above picks which side is wrong: False (the POST-grasp carry
    case, nav_safe_height_cm=CARRY_Z_CM) warns if height is BELOW it --
    the original 2026-12-21 meaning (Ted: "the gripper is at a level where
    cylinder gets knocked over..."). True (the PRE-grasp approach case,
    nav_safe_height_cm=APPROACH_Z_CM) warns if height is ABOVE it instead --
    added after that first fix turned out to make things worse by flying
    high during approach, where the flat-homography vision pipeline is
    least accurate (Ted: "the camera angle when the robot is z=8cm is too
    far off from the identified cylinder spot... it needs to approach
    directly towards the cylinder"). Approaching low is now the point, so
    the warning direction had to flip for this phase specifically.

    using_fk_fallback: 2026-12-22 (Ted, after a run where losing all 3 blue dots for several
    stages in a row left the agent unable to move at all until it gave up): when the caller
    couldn't detect any of the gripper's 3 blue marker dots this frame (n_dots==0), it substitutes
    the FK (forward-kinematics) x,y for grip_xy_cm rather than passing None, so this text should
    say plainly that's what happened instead of claiming a real vision measurement."""
    png_b64 = frame_to_base64_png(frame_rgb)
    img_h, img_w = frame_rgb.shape[:2]
    fx, fy = fk_xy_cm
    gx, gy = grip_xy_cm
    if using_fk_fallback:
        grip_text = (
            f"Vision grip point: COULD NOT BE MEASURED this frame (0/3 blue marker dots detected "
            f"-- likely out of camera frame or occluded this frame). Falling back to the "
            f"forward-kinematics (FK) position as an approximate stand-in: ({gx:+.2f}, {gy:+.2f}) "
            f"cm -- this is exact, not a vision estimate, but it's the wrist/gripper-frame "
            f"position, not the real jaw contact point, so expect it to be off by a little "
            f"compared to a real dot reading.")
    else:
        grip_text = (
            f"Vision grip point ({n_dots}/3 marker dots detected, closer to the real jaw "
            f"contact point than the FK position below): ({gx:+.2f}, {gy:+.2f}) cm")

    height_warning = ""
    nav_text = ""
    if nav_target_xy_cm is not None and nav_safe_height_cm is not None:
        nx, ny = nav_target_xy_cm
        xy_dist = math.hypot(fx - nx, fy - ny)
        # 2026-12-22 (Ted): this used to only ever surface as part of the height-warning block below,
        # which only fires when height is on the wrong side AND still far away -- most stages, neither
        # condition holds, so the model had no CURRENT number for "how far am I from the cylinder/cup"
        # and had to recall + manually re-derive it from a possibly stage-old locate_object result (or
        # just eyeball the picture instead, which is what led to a grasp attempt ~2.5cm short in x
        # with the reasoning text never mentioning x at all). Now stated plainly every stage while a
        # target is known, regardless of height, so "place the grip point ON it, not just near it" (see
        # system prompt) has a real, current number to check against instead of a stale one or a guess.
        nav_text = (
            f"Last located {nav_label}: ({nx:+.2f}, {ny:+.2f}) cm -- your current position is "
            f"{xy_dist:.2f}cm away from it in x,y. This is only as fresh as your last locate_object "
            f"call on {nav_label} -- if that was more than a stage or two ago, re-run it before trusting "
            f"this number, rather than assuming it still holds.\n")
        wrong_side = (fk_z_cm > nav_safe_height_cm) if nav_warn_above else (fk_z_cm < nav_safe_height_cm)
        if wrong_side and xy_dist > APPROACH_XY_ALIGN_TOL_CM:
            if nav_warn_above:
                height_warning = (
                    f"\n*** HEIGHT WARNING: you're at {fk_z_cm:+.1f}cm but still {xy_dist:.1f}cm away "
                    f"in x,y from {nav_label} -- that's ABOVE the {nav_safe_height_cm:.1f}cm low "
                    f"approach height while you're not yet aligned. Your tracked position is LESS "
                    f"trustworthy up here (camera parallax grows with height) -- come back down "
                    f"(negative dz) and approach directly at {nav_label}'s current located position "
                    f"rather than correcting from up high. ***\n")
            else:
                height_warning = (
                    f"\n*** HEIGHT WARNING: you're at {fk_z_cm:+.1f}cm but still {xy_dist:.1f}cm away "
                    f"in x,y from {nav_label} -- that's BELOW the {nav_safe_height_cm:.1f}cm safe "
                    f"approach height while you're not yet aligned. Raise height (positive dz) before "
                    f"continuing to close the x,y gap, or you risk dragging in sideways and knocking "
                    f"{nav_label} over instead of arriving from above. ***\n")

    state_text = (
        # 2026-12-16 fix ported from run_agent_in_sim.py (Ted caught the agent quitting a stage
        # or two before max_stages, reading the budget as a hard wall): tell it the truth -- the
        # budget is nominal and extends while it's still making progress, removing the reason to
        # quit early.
        f"Stage {stage + 1} (nominal budget: {max_stages} stages -- this is NOT a hard cutoff: as "
        f"long as you're actively making progress -- approaching, carrying a grasped cylinder, "
        f"positioning over the cup -- the attempt keeps running past {max_stages}, so don't quit "
        f"or call done early just because the count is close to {max_stages}; only stop before "
        f"finishing if you're genuinely stuck, not because of the stage count alone).\n"
        f"Gripper position (forward kinematics, exact -- not an estimate): "
        f"({fx:+.2f}, {fy:+.2f}, {fk_z_cm:+.2f}) cm  [x, y, height-above-mat]\n"
        f"{grip_text}\n"
        f"Gripper is currently: {'OPEN' if gripper_is_open else 'CLOSED'}\n"
        f"{nav_text}"
        f"{height_warning}"
        f"Image size: {img_w}x{img_h} px, column 0..{img_w - 1} left-to-right, "
        f"row 0..{img_h - 1} top-to-bottom.\n"
        "There is no ground-truth cylinder/cup position -- the distance above (if shown) is only as "
        "good as your last locate_object call on it; call locate_object again whenever that's gone "
        "stale or you don't have one yet, using a pixel you read off the image above.\n"
        "Respond with exactly one tool call now (locate_object, move_relative, swing_to_cup, "
        "open_gripper, close_gripper, done, or return_to_neutral)."
    )
    return [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
        {"type": "text", "text": state_text},
    ]


def call_claude_with_heartbeat(client, model, messages, hold_action, robot,
                                tools=None, system_prompt=None):
    """Calls the Anthropic API in a background thread while the MAIN thread
    keeps RESENDING the arm's last commanded hold action every LOOP_PAUSE_S
    -- the real-hardware equivalent of run_agent_in_sim.py's simulation_app.
    update() heartbeat (there: keep the render loop alive during the wait;
    here: keep the physical servos from going slack/drooping during it).
    tools/system_prompt default to the waypoint-tour TOOLS/SYSTEM_PROMPT for
    backward compatibility; pass PICK_PLACE_TOOLS/SYSTEM_PROMPT_PICK_PLACE
    for pick-and-place mode."""
    if tools is None:
        tools = TOOLS
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT
    result = {}

    def _worker():
        try:
            result["response"] = client.messages.create(
                model=model, max_tokens=1024, system=system_prompt,
                tools=tools, tool_choice={"type": "auto"}, messages=messages,
            )
        except Exception as e:
            result["error"] = e

    t0 = time.time()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    while th.is_alive():
        robot.send_action(hold_action)
        th.join(timeout=LOOP_PAUSE_S)
    elapsed = time.time() - t0
    if "error" in result:
        raise result["error"]
    return result["response"], elapsed


def run_agent_to_waypoint(client, model, robot, label, target_xy_cm, gripper_sim_rad,
                           cur_q, cur_pos, max_stages_per_waypoint, move_clamp_cm):
    """Agent-driven stage loop for ONE waypoint. Returns (cur_q, cur_pos, diverged,
    vision_recovered) -- cur_pos is still FK (used as the next waypoint's Jacobian
    linearization point and safety-preview baseline, same role FK has always had;
    see WHY FK ISN'T GONE, JUST DEMOTED in the module docstring). diverged is True
    if the DIVERGENCE GUARD fired and this waypoint was cut short with a recovery
    move back to its own entry position -- see that constant's comment above for
    the real run that made this necessary. vision_recovered is True if the vision-
    loss recovery fired (see VISION_LOSS_RECOVERY_STAGES above) -- i.e. the gripper
    went out of camera frame for multiple consecutive stages and had to be
    walked back to this waypoint's entry position to reacquire the blue dots."""
    messages = []
    entry_q, entry_pos = cur_q.copy(), cur_pos.copy()
    diverged = False
    divergence_count = 0
    vision_recovered = False
    vision_loss_streak = 0
    vision_recovery_count = 0
    for stage in range(max_stages_per_waypoint):
        obs = robot.get_observation()
        frame_rgb = obs["overhead"]
        gx, gy, n_dots = grip_point_base_link_cm(frame_rgb)

        if gx is None:
            vision_loss_streak += 1
        else:
            vision_loss_streak = 0

        if vision_loss_streak >= VISION_LOSS_RECOVERY_STAGES:
            vision_recovered = True
            vision_recovery_count += 1
            print(f"[VAGENT] {label} stage {stage + 1}: VISION LOST for "
                  f"{vision_loss_streak} consecutive stages — recovering to this "
                  f"waypoint's entry position {np.round(entry_pos, 4).tolist()} "
                  f"({vision_recovery_count}/{MAX_VISION_RECOVERIES_PER_WAYPOINT}) "
                  f"before continuing")
            cur_q, cur_pos = run_closed_loop_move(
                robot, entry_pos, gripper_sim_rad, f"{label}-vision-recover")
            vision_loss_streak = 0
            if vision_recovery_count >= MAX_VISION_RECOVERIES_PER_WAYPOINT:
                print(f"[VAGENT] {label}: vision could not be recovered after "
                      f"{MAX_VISION_RECOVERIES_PER_WAYPOINT} attempt(s) — this looks like a "
                      f"genuine field-of-view limit (like move5/end's farthest reach), not a "
                      f"one-off bad move. Giving up on this waypoint from a known-vision-good "
                      f"position instead of leaving the arm stuck off-camera for every "
                      f"waypoint after this one.")
                break
            # re-measure vision at the recovered position before asking Claude again
            obs = robot.get_observation()
            frame_rgb = obs["overhead"]
            gx, gy, n_dots = grip_point_base_link_cm(frame_rgb)

        user_content = build_stage_user_content(
            frame_rgb, (gx, gy), n_dots, target_xy_cm, stage, max_stages_per_waypoint,
            label, move_clamp_cm)
        messages.append({"role": "user", "content": user_content})

        hold_sim_rad = {name: cur_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
        hold_sim_rad["gripper"] = gripper_sim_rad
        hold_action = sim_radians_to_raw(hold_sim_rad)

        grip_str = "n/a" if gx is None else f"({gx:+.2f},{gy:+.2f})cm"
        print(f"[VAGENT] {label} stage {stage + 1}/{max_stages_per_waypoint}: "
              f"grip_point={grip_str} ({n_dots}/3 dots)  waiting on Claude ({model})...")
        try:
            response, api_elapsed = call_claude_with_heartbeat(client, model, messages, hold_action, robot)
            print(f"[VAGENT] {label} stage {stage + 1}: Claude responded in {api_elapsed:.2f}s")
        except Exception as api_e:
            print(f"[VAGENT] {label} stage {stage + 1}: Anthropic API call failed ({api_e}) — "
                  f"moving on to the next waypoint")
            break

        text_block = next((b for b in response.content if b.type == "text" and b.text.strip()), None)
        if text_block is not None:
            print(f"[VAGENT-REASONING] {label} stage {stage + 1}: {text_block.text.strip()}")

        tool_use = next((b for b in response.content if b.type == "tool_use"), None)
        if tool_use is None:
            print(f"[VAGENT] {label} stage {stage + 1}: model returned no tool_use block — moving on")
            break

        messages.append({"role": "assistant", "content": response.content})
        name, tin = tool_use.name, tool_use.input
        tool_result_text = "ok"
        stop_waypoint = False

        if name == "move_relative":
            if gx is None:
                tool_result_text = ("Grip point could not be measured this stage (0 dots detected) "
                                     "— move not executed. Try again next stage, or move cautiously "
                                     "toward the frame center first.")
                print(f"[VAGENT] {label} stage {stage + 1}: move_relative requested but no vision "
                      f"position available — skipping this move")
            else:
                dx_cm = float(np.clip(tin.get("dx_cm", 0.0), -move_clamp_cm, move_clamp_cm))
                dy_cm = float(np.clip(tin.get("dy_cm", 0.0), -move_clamp_cm, move_clamp_cm))

                # 2026-12-21 fix -- Ted caught this from a real run: 'start' stage 1 was told
                # move_relative(dx=+6, dy=-6), but FK's own true position only moved by
                # (+4.98, -1.10)cm. That wasn't a broken command -- the OLD line here computed
                # the move target as (vision_current + delta), i.e. (gx + dx_cm, gy + dy_cm).
                # But vision's "current" reading was already off from the robot's own true FK
                # position by (-0.66, +4.83)cm *before this move even started*
                # (gx,gy=(16.19,24.06) vs true cur_pos=(16.85,19.23)cm) -- a standing vision/FK
                # registration gap, most likely monocular parallax from tracking the 3 dots at
                # gripper height (Z_TARGET_CM above the mat) rather than mat level (z=0), which
                # the vision pixel->grid->base_link homography assumes. Handing that biased
                # target to the FK controller meant it only had to travel
                # (target - true_current), which silently ate most of the intended 6cm -- the
                # robot genuinely reached the target it was given, but that target was never
                # actually 6cm away from where the robot truly was. Fix: drive the robot by
                # adding the requested delta to its OWN true current position (cur_pos, FK),
                # not to the (possibly biased) vision reading of that position. The FOV guard
                # below still needs the VISION-frame prediction of where this move would land on
                # camera, since predicted_pixel_for_base_cm/dist_to_fov_edge_cm invert the vision
                # calibration -- so that check keeps using the vision-frame point separately.
                fk_x_cm, fk_y_cm = cur_pos[0] * 100.0, cur_pos[1] * 100.0
                new_target_cm = (fk_x_cm + dx_cm, fk_y_cm + dy_cm)
                vision_target_cm = (gx + dx_cm, gy + dy_cm)

                if not target_in_camera_fov(*vision_target_cm):
                    # HARD FOV GUARD (2026-12-21, per Ted: "do not allow the LLM to send the
                    # arm to a point where the three dots are not visible"). Unlike the
                    # divergence guard and vision-loss recovery above -- both REACTIVE, cleaning
                    # up after the gripper already went somewhere bad -- this is PREVENTIVE: the
                    # vision chain (pixel -> grid-cm -> base_link-cm) is invertible, so we predict
                    # where this candidate target would land in the camera's visible area (in real
                    # cm, not pixels -- see FOV_MARGIN_CM's comment above) and refuse the move
                    # outright if that's too close to the edge. This uses vision_target_cm (not
                    # the FK-frame new_target_cm above), since the pixel-inversion math is
                    # calibrated against the vision pipeline's own frame.
                    edge_dist_cm = dist_to_fov_edge_cm(*vision_target_cm)
                    pred_col, pred_row = predicted_pixel_for_base_cm(*vision_target_cm)
                    tool_result_text = (
                        f"Move REJECTED -- target ({vision_target_cm[0]:+.2f},{vision_target_cm[1]:+.2f})cm "
                        f"is predicted to be only {edge_dist_cm:+.2f}cm from the edge of the camera's "
                        f"visible area (need >= {FOV_MARGIN_CM:.1f}cm; predicted pixel "
                        f"({pred_col:.0f},{pred_row:.0f}) of {_IMG_W}x{_IMG_H}) -- not executed. Pick "
                        f"a smaller move, or a different direction, that keeps the grip point away "
                        f"from the mat's edge.")
                    print(f"[VAGENT] {label} stage {stage + 1}: move REJECTED — predicted target is "
                          f"only {edge_dist_cm:+.2f}cm from the camera's FOV edge (need "
                          f">= {FOV_MARGIN_CM:.1f}cm; pixel ({pred_col:.0f},{pred_row:.0f}) of "
                          f"{_IMG_W}x{_IMG_H}) — not executed")
                else:
                    new_target_m = np.array([new_target_cm[0] / 100.0, new_target_cm[1] / 100.0,
                                              Z_TARGET_CM / 100.0])
                    max_deg = preview_first_step(cur_q, cur_pos, new_target_m)
                    print(f"[VAGENT] {label} stage {stage + 1}: move_relative(dx={dx_cm:+.2f}cm, "
                          f"dy={dy_cm:+.2f}cm) -> new target base_link ({new_target_cm[0]:+.2f},"
                          f"{new_target_cm[1]:+.2f})cm  first-step preview={max_deg:.2f}deg "
                          f"(cap {SAFETY_MAX_JOINT_DELTA_DEG}deg)")
                    if max_deg > SAFETY_MAX_JOINT_DELTA_DEG:
                        tool_result_text = ("Move REJECTED by the real-hardware safety preview (exceeds "
                                             "the per-step joint-delta cap) — not executed. Try a smaller "
                                             "correction.")
                        print(f"[VAGENT] {label} stage {stage + 1}: move REJECTED by safety preview "
                              f"— not executed")
                    else:
                        cur_q, cur_pos = run_closed_loop_move(
                            robot, new_target_m, gripper_sim_rad, f"{label}-s{stage + 1}")
                        tilt_deg_now = math.degrees(gripper_tilt_rad(cur_q[:4]))
                        z_drift_cm_now = abs(cur_pos[2] * 100.0 - Z_TARGET_CM)
                        if abs(tilt_deg_now) > TILT_ABORT_DEG or z_drift_cm_now > Z_DRIFT_ABORT_CM:
                            diverged = True
                            divergence_count += 1
                            print(f"[VAGENT] {label} stage {stage + 1}: DIVERGENCE GUARD TRIPPED "
                                  f"({divergence_count}/{MAX_DIVERGENCES_PER_WAYPOINT}) — "
                                  f"tilt={tilt_deg_now:+.1f}deg (cap +/-{TILT_ABORT_DEG:.0f}) "
                                  f"Z-drift={z_drift_cm_now:.1f}cm (cap {Z_DRIFT_ABORT_CM:.0f}) — "
                                  f"recovering to this waypoint's entry position "
                                  f"{np.round(entry_pos, 4).tolist()}")
                            cur_q, cur_pos = run_closed_loop_move(
                                robot, entry_pos, gripper_sim_rad, f"{label}-recover")
                            if divergence_count >= MAX_DIVERGENCES_PER_WAYPOINT:
                                # 2026-12-21 (Ted's second real run): the FIRST version of this guard
                                # always ended the waypoint right here after one recovery -- which
                                # worked (no more runaway), but meant 'move1' never got to actually try
                                # reaching its real target: it recovered, then simply quit with 7 of its
                                # 8 stages unused. A single divergence is often just one bad intermediate
                                # target, not proof the waypoint itself is unreachable (move2/move3/move4
                                # in that same run converged fine via this exact agent loop) -- so now a
                                # single trip recovers and CONTINUES, giving the agent its remaining
                                # budget to try again from a known-safe position. Only after repeated
                                # divergence from the SAME waypoint (this many times) do we conclude the
                                # target itself is likely in a kinematic dead zone (like the 'start'/'end'
                                # waypoint's own well-documented one) and stop pushing on it.
                                print(f"[VAGENT] {label}: hit {MAX_DIVERGENCES_PER_WAYPOINT} divergences "
                                      f"on this one waypoint — this position is likely a kinematic dead "
                                      f"zone, not a one-off bad move. Giving up on this waypoint rather "
                                      f"than cycling through more of the same.")
                                tool_result_text = ("Move executed but tripped the divergence guard again "
                                                     "-- recovered back to a safe position, but this "
                                                     "waypoint has diverged too many times now and is "
                                                     "ending.")
                                messages.append({"role": "user", "content": [
                                    {"type": "tool_result", "tool_use_id": tool_use.id, "content": tool_result_text}
                                ]})
                                break
                            tool_result_text = ("Move executed but tripped the divergence guard (tilt or "
                                                 "height went far out of bounds) -- recovered back to a "
                                                 "safe position (this waypoint's own starting position). "
                                                 "Try a smaller, more cautious correction this time.")
                        else:
                            tool_result_text = f"Moved. New FK position (m): {np.round(cur_pos, 4).tolist()}."
        elif name == "done":
            print(f"[VAGENT] {label} stage {stage + 1}: done(believed_close={tin.get('believed_close')})")
            tool_result_text = "Waypoint ended."
            stop_waypoint = True
        else:
            tool_result_text = f"Unknown tool {name!r} — ignored."

        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_use.id, "content": tool_result_text}
        ]})

        if stop_waypoint:
            break
    else:
        print(f"[VAGENT] {label}: hit the {max_stages_per_waypoint}-stage cap without a done() "
              f"call — moving on regardless")

    return cur_q, cur_pos, diverged, vision_recovered


def _gripper_hold_action(cur_q, gripper_sim_rad):
    hold_sim_rad = {name: cur_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
    hold_sim_rad["gripper"] = gripper_sim_rad
    return sim_radians_to_raw(hold_sim_rad)


def set_gripper_real(robot, cur_q, gripper_target_raw: float, steps: int = GRIPPER_RAMP_ITERS):
    """Real-hardware equivalent of run_agent_in_sim.py's set_gripper(): ramps
    the commanded gripper raw value linearly across `steps` sends instead of
    jumping straight to the target on the first one, while holding the arm
    joints at cur_q (no IK -- nothing moves in x/y/z). Ported directly from
    that function's own reasoning: snapping the jaw open<->closed instantly
    is the likely cause of shaking/oscillation at grasp time there; the same
    physical risk applies here. Returns the new gripper_sim_rad (radians)."""
    obs = robot.get_observation()
    start_raw = float(obs["gripper.pos"])
    for i in range(steps):
        frac = (i + 1) / steps
        raw_now = start_raw + frac * (gripper_target_raw - start_raw)
        gripper_sim_rad_now = gripper_raw_to_sim_rad(raw_now)
        robot.send_action(_gripper_hold_action(cur_q, gripper_sim_rad_now))
        time.sleep(LOOP_PAUSE_S)
    return gripper_raw_to_sim_rad(gripper_target_raw)


def list_real_episode_indices(real_root: str):
    """Ported near-verbatim from run_agent_in_sim.py's function of the same name."""
    import pandas as pd
    meta_pq = os.path.join(real_root, "meta", "episodes", "chunk-000", "file-000.parquet")
    df = pd.read_parquet(meta_pq)
    return sorted(df["episode_index"].unique().tolist())


def load_real_episode_actions(real_root: str, episode_idx: int, n_frames: int = 1_000_000):
    """Ported near-verbatim from run_agent_in_sim.py's function of the same name
    -- reads this REAL recorded teleop episode's own per-frame 'action' column
    (raw real units -- the SAME scale as this file's obs['gripper.pos']) out of
    its LeRobot-format parquet dataset."""
    import pandas as pd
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


def resolve_gripper_setpoints_real(real_root: str, episode_idx: int):
    """REAL-hardware equivalent of run_agent_in_sim.py's resolve_gripper_
    setpoints() -- same idea (derive OPEN/CLOSED from this episode's own
    recorded teleop data instead of guessing), but simpler: this file already
    works entirely in RAW units (same scale as obs['gripper.pos']), so unlike
    the sim version there's no real->sim-radian conversion step to run the
    recorded values through -- just take the min/max of the recorded gripper
    action channel directly. Returns (open_raw, closed_raw)."""
    acts = load_real_episode_actions(real_root, episode_idx)
    arr = np.array(acts, dtype=np.float32)  # (N, 6) raw real-unit actions
    gripper_raw = arr[:, 5]  # index 5 = gripper -- same joint-order convention as _ORDER above
                             # and as run_agent_in_sim.py's own ACTION_JOINT_NAMES
    open_recorded = float(np.max(gripper_raw))
    closed_raw = float(np.min(gripper_raw))
    # Same 15% open-widening Ted asked for in sim, applied as a fraction of the recorded raw swing
    # (CLOSED untouched) -- see _GRIP_OPEN_WIDEN_FACTOR's comment above.
    open_raw = closed_raw + _GRIP_OPEN_WIDEN_FACTOR * (open_recorded - closed_raw)
    if open_raw > _GRIPPER_RAW_MAX:
        print(f"[VAGENT] widened OPEN ({open_raw:.1f} raw) exceeds the practical raw ceiling "
              f"({_GRIPPER_RAW_MAX:.0f}) — clamping to it.")
        open_raw = _GRIPPER_RAW_MAX
    closed_raw = float(np.clip(closed_raw, _GRIPPER_RAW_MIN, _GRIPPER_RAW_MAX))
    print(f"[VAGENT] gripper setpoints resolved from episode {episode_idx} of {real_root!r}: "
          f"OPEN={open_raw:.1f} raw  CLOSED={closed_raw:.1f} raw (recorded min/max were "
          f"{closed_raw:.1f}/{open_recorded:.1f} raw; OPEN widened "
          f"{(_GRIP_OPEN_WIDEN_FACTOR - 1) * 100:.0f}%)")
    return open_raw, closed_raw


def run_agent_pick_and_place(client, model, robot, cur_q, cur_pos, gripper_sim_rad,
                              gripper_is_open, max_stages, move_clamp_cm,
                              gripper_open_raw=GRIPPER_OPEN_RAW, gripper_closed_raw=GRIPPER_CLOSED_RAW,
                              move_clamp_cm_approach=None, attempt_num=1):
    """Agent-driven pick-and-place attempt -- PICK-AND-PLACE MODE, see module
    docstring. Returns (cur_q, cur_pos, gripper_sim_rad, gripper_is_open,
    believed_success, last_cup_xy_cm) -- last_cup_xy_cm is the most recent
    locate_object(cup) result this attempt (None if the agent never called
    it), handed to the caller so it knows where to watch for the cylinder
    being removed afterward. Reuses the exact same DIVERGENCE GUARD / VISION-
    LOSS RECOVERY / predictive FOV guard machinery as run_agent_to_waypoint
    above, with the Z check widened to an absolute sane range (Z_SAFE_MIN_CM/
    Z_SAFE_MAX_CM) since Z is intentionally variable here, not fixed. Also
    adds a CLIMB STALL GUARD (see its own comment above) that the plain
    tilt/Z-bounds divergence check can miss: a position that's stuck near
    Z=0 and can't climb is still "in bounds" by that check alone.

    move_clamp_cm_approach (2026-12-21, Ted): optional separate, larger per-axis
    move_relative clamp used ONLY while gripper_is_open (the pre-grasp approach,
    which goes through the two-stage aim/translate mover). None (default) means
    "use move_clamp_cm for everything" -- unchanged behavior. The post-grasp
    carry-to-cup phase (gripper closed, the original combined-mover path) always
    uses move_clamp_cm regardless -- see --move_clamp_cm_approach's own help text
    for why that one is deliberately left alone.

    attempt_num (2026-12-22, Ted): which pick-and-place attempt this is (1-based, matching the
    "pick-and-place attempt #N" banner main() already prints), used only to name the per-stage
    debug images saved to SENT_TO_CLAUDE_DIR -- see save_sent_frame."""
    if move_clamp_cm_approach is None:
        move_clamp_cm_approach = move_clamp_cm
    messages = []
    entry_pos = cur_pos.copy()
    last_cup_xy_cm = None
    last_cylinder_xy_cm = None
    believed_success = False
    diverged_count = 0
    climb_stall_streak = 0
    vision_loss_streak = 0
    vision_recovery_count = 0

    for stage in range(max_stages):
        obs = robot.get_observation()
        frame_rgb = obs["overhead"]
        gx, gy, n_dots = grip_point_base_link_cm(frame_rgb)

        if gx is None:
            vision_loss_streak += 1
        else:
            vision_loss_streak = 0

        if vision_loss_streak >= VISION_LOSS_RECOVERY_STAGES:
            vision_recovery_count += 1
            print(f"[VAGENT] pick-place stage {stage + 1}: VISION LOST for "
                  f"{vision_loss_streak} consecutive stages — recovering to this attempt's "
                  f"entry position {np.round(entry_pos, 4).tolist()} "
                  f"({vision_recovery_count}/{MAX_VISION_RECOVERIES_PER_WAYPOINT}) before continuing")
            cur_q, cur_pos = run_closed_loop_move(robot, entry_pos, gripper_sim_rad, "pp-vision-recover")
            vision_loss_streak = 0
            if vision_recovery_count >= MAX_VISION_RECOVERIES_PER_WAYPOINT:
                print(f"[VAGENT] pick-place: vision could not be recovered after "
                      f"{MAX_VISION_RECOVERIES_PER_WAYPOINT} attempt(s) — giving up on this "
                      f"attempt from a known-vision-good position.")
                break
            obs = robot.get_observation()
            frame_rgb = obs["overhead"]
            gx, gy, n_dots = grip_point_base_link_cm(frame_rgb)

        fk_xy_cm = (float(cur_pos[0] * 100.0), float(cur_pos[1] * 100.0))
        fk_z_cm = float(cur_pos[2] * 100.0)

        # 2026-12-22 (Ted, after a run where losing all 3 blue dots for several stages in a row
        # made move_relative refuse every single move until the attempt gave up and returned to
        # neutral): "it should use the fk point as the grip point if no blue dots are available"
        # -- when 0 dots are detected this stage (raw_n_dots==0), fall back to the FK (forward-
        # kinematics) x,y as the grip point estimate instead of leaving it unusable. FK isn't
        # exactly the same point as the real vision-measured grip point (it's the wrist/gripper-
        # frame position, not the weighted hinge/fingertip blend -- see grip_point_base_link_cm's
        # docstring), but it's always available, it's exact (not a vision estimate at all, so no
        # parallax/calibration error), and it's a far better fallback than blocking every
        # move_relative call until the dots happen to reappear. raw_n_dots keeps the ORIGINAL
        # detected count for display/logging -- only gx/gy themselves get the FK substitution, so
        # "0/3 dots" is still reported truthfully to both the log and the model even while this
        # fallback is in effect.
        raw_n_dots = n_dots
        using_fk_fallback = gx is None
        if using_fk_fallback:
            gx, gy = fk_xy_cm

        # Height-warning context (see APPROACH_Z_CM's comment and build_stage_user_content_pick_
        # place's docstring): gripper OPEN -> still approaching the cylinder, watch against the
        # last-located cylinder position at the LOW APPROACH_Z_CM (warn if too HIGH -- nav_warn_
        # above=True); gripper CLOSED -> carrying toward the cup, watch against the last-located cup
        # position at CARRY_Z_CM (warn if too LOW, the original direction -- nav_warn_above=False).
        # Either target can be None if locate_object hasn't been called yet this attempt -- no
        # warning fires until it has.
        if not gripper_is_open:
            nav_target_xy_cm, nav_safe_height_cm, nav_label, nav_warn_above = (
                last_cup_xy_cm, CARRY_Z_CM, "the cup", False)
        else:
            nav_target_xy_cm, nav_safe_height_cm, nav_label, nav_warn_above = (
                last_cylinder_xy_cm, APPROACH_Z_CM, "the cylinder", True)

        user_content = build_stage_user_content_pick_place(
            frame_rgb, fk_xy_cm, fk_z_cm, (gx, gy), raw_n_dots, gripper_is_open, stage, max_stages,
            nav_target_xy_cm=nav_target_xy_cm, nav_safe_height_cm=nav_safe_height_cm,
            nav_label=nav_label, nav_warn_above=nav_warn_above, using_fk_fallback=using_fk_fallback)
        messages.append({"role": "user", "content": user_content})
        try:
            _sent_path = save_sent_frame(frame_rgb, attempt_num, stage, gripper_is_open)
            print(f"[VAGENT] pick-place stage {stage + 1}: saved sent-to-Claude frame -> {_sent_path}")
        except Exception as _sent_e:
            print(f"[VAGENT] pick-place stage {stage + 1}: FAILED to save sent-to-Claude image "
                  f"({_sent_e})")

        hold_action = _gripper_hold_action(cur_q, gripper_sim_rad)
        grip_str = f"({gx:+.2f},{gy:+.2f})cm" + (" [FK fallback]" if using_fk_fallback else "")
        print(f"[VAGENT] pick-place stage {stage + 1}/{max_stages}: FK=({fk_xy_cm[0]:+.2f},"
              f"{fk_xy_cm[1]:+.2f},{fk_z_cm:+.2f})cm  grip_point={grip_str} ({raw_n_dots}/3 dots)  "
              f"gripper={'OPEN' if gripper_is_open else 'CLOSED'}  waiting on Claude ({model})...")
        try:
            response, api_elapsed = call_claude_with_heartbeat(
                client, model, messages, hold_action, robot,
                tools=PICK_PLACE_TOOLS, system_prompt=SYSTEM_PROMPT_PICK_PLACE)
            print(f"[VAGENT] pick-place stage {stage + 1}: Claude responded in {api_elapsed:.2f}s")
        except Exception as api_e:
            print(f"[VAGENT] pick-place stage {stage + 1}: Anthropic API call failed ({api_e}) — "
                  f"ending this attempt")
            break

        text_block = next((b for b in response.content if b.type == "text" and b.text.strip()), None)
        if text_block is not None:
            print(f"[VAGENT-REASONING] pick-place stage {stage + 1}: {text_block.text.strip()}")

        tool_use = next((b for b in response.content if b.type == "tool_use"), None)
        if tool_use is None:
            print(f"[VAGENT] pick-place stage {stage + 1}: model returned no tool_use block — "
                  f"ending this attempt as a failure")
            break

        messages.append({"role": "assistant", "content": response.content})
        name, tin = tool_use.name, tool_use.input
        tool_result_text = "ok"
        stop_attempt = False

        if name == "locate_object":
            _obj = tin.get("object")
            try:
                _col, _row = float(tin.get("pixel_col", 0.0)), float(tin.get("pixel_row", 0.0))
                _wx, _wy = pixel_to_base_link_cm(_col, _row)
                tool_result_text = (
                    f"Estimated position of the {_obj}: ({_wx:+.2f}, {_wy:+.2f}) cm. This is a "
                    f"vision-based ESTIMATE from the pixel you gave, not ground truth.")
                print(f"[VAGENT] pick-place stage {stage + 1}: locate_object({_obj}, "
                      f"pixel={_col:.0f},{_row:.0f}) -> base_link=({_wx:+.2f},{_wy:+.2f})cm")
                if _obj == "cylinder":
                    last_cylinder_xy_cm = (_wx, _wy)
                else:
                    last_cup_xy_cm = (_wx, _wy)
                    _wp = compute_crossing_waypoint_cm(fk_xy_cm, (_wx, _wy))
                    if _wp is not None:
                        tool_result_text += (
                            f" Heads up: a direct line from your current position to the cup would "
                            f"pass close to the robot's own base (around base_link "
                            f"{BASE_XY_CM}cm) -- that tends to force several joints to their limits "
                            f"at once and the gripper's orientation can swing. Consider routing "
                            f"through approximately ({_wp[0]:+.2f}, {_wp[1]:+.2f}) cm first, then "
                            f"continuing to the cup from there, instead of a straight line.")
                        print(f"[VAGENT] pick-place stage {stage + 1}: direct path to cup passes "
                              f"within {CROSSING_BASE_CLEARANCE_CM:.0f}cm of base — suggested "
                              f"detour waypoint ({_wp[0]:+.2f},{_wp[1]:+.2f})cm")
                try:
                    _loc_path = f"locate_object_pp_stage{stage:02d}_{_obj}.png"
                    save_marked_frame(frame_rgb, _col, _row, _loc_path, label=_obj)
                except Exception as _img_e:
                    print(f"[VAGENT] pick-place stage {stage + 1}: FAILED to save marked image "
                          f"({_img_e})")
            except Exception as _loc_e:
                tool_result_text = f"locate_object failed: {_loc_e}"
                print(f"[VAGENT] pick-place stage {stage + 1}: locate_object failed ({_loc_e})")

        elif name == "move_relative":
            # 2026-12-22 (Ted, after a run where losing all 3 blue dots for several stages in a
            # row made every move_relative call get refused until the attempt gave up): this used
            # to reject the move outright whenever gx was None (0 dots detected). It no longer
            # can be None here -- the fallback substitution right after fk_xy_cm/fk_z_cm are
            # computed above (using_fk_fallback) already replaced gx/gy with the FK x,y in that
            # case, so the move always proceeds; vision_target_cm below then just reduces to
            # (new_x_cm, new_y_cm) when the fallback is in effect, since gx,gy==fk_xy_cm then.
            #
            # Pre-grasp (gripper open) gets its own, possibly-larger clamp -- see
            # --move_clamp_cm_approach's help text (2026-12-21, Ted) for why it's safe to
            # separate these: the post-grasp carry-to-cup path below still always uses
            # move_clamp_cm, unchanged.
            effective_clamp_cm = move_clamp_cm_approach if gripper_is_open else move_clamp_cm
            dx_cm = float(np.clip(tin.get("dx_cm", 0.0), -effective_clamp_cm, effective_clamp_cm))
            dy_cm = float(np.clip(tin.get("dy_cm", 0.0), -effective_clamp_cm, effective_clamp_cm))
            dz_cm = float(np.clip(tin.get("dz_cm", 0.0), -effective_clamp_cm, effective_clamp_cm))

            # Same 2026-12-21 fix as run_agent_to_waypoint's move_relative handling (see that
            # function for the full writeup), extended to all 3 axes here: the real move target
            # is always FK's own true current position plus the requested delta, never a vision
            # reading or an accumulated/assumed one. The FOV guard below still needs the
            # VISION-frame (x,y) prediction, since that math inverts the vision pipeline's own
            # calibration -- z doesn't enter the FOV (image-plane) check at all.
            new_x_cm = fk_xy_cm[0] + dx_cm
            new_y_cm = fk_xy_cm[1] + dy_cm
            new_z_cm = float(np.clip(fk_z_cm + dz_cm, Z_SAFE_MIN_CM, Z_SAFE_MAX_CM))
            vision_target_cm = (gx + dx_cm, gy + dy_cm)

            if not target_in_camera_fov(*vision_target_cm):
                edge_dist_cm = dist_to_fov_edge_cm(*vision_target_cm)
                pred_col, pred_row = predicted_pixel_for_base_cm(*vision_target_cm)
                tool_result_text = (
                    f"Move REJECTED -- target ({vision_target_cm[0]:+.2f},{vision_target_cm[1]:+.2f})cm "
                    f"is predicted to be only {edge_dist_cm:+.2f}cm from the edge of the camera's "
                    f"visible area (need >= {FOV_MARGIN_CM:.1f}cm; predicted pixel "
                    f"({pred_col:.0f},{pred_row:.0f}) of {_IMG_W}x{_IMG_H}) -- not executed. Pick "
                    f"a smaller move, or a different direction, that keeps the grip point away "
                    f"from the mat's edge.")
                print(f"[VAGENT] pick-place stage {stage + 1}: move REJECTED — predicted target "
                      f"is only {edge_dist_cm:+.2f}cm from the camera's FOV edge — not executed")
            else:
                new_target_m = np.array([new_x_cm / 100.0, new_y_cm / 100.0, new_z_cm / 100.0])
                max_deg = preview_first_step(cur_q, cur_pos, new_target_m)
                print(f"[VAGENT] pick-place stage {stage + 1}: move_relative(dx={dx_cm:+.2f}, "
                      f"dy={dy_cm:+.2f}, dz={dz_cm:+.2f})cm -> new target base_link "
                      f"({new_x_cm:+.2f},{new_y_cm:+.2f},{new_z_cm:+.2f})cm  first-step "
                      f"preview={max_deg:.2f}deg (cap {SAFETY_MAX_JOINT_DELTA_DEG}deg)")
                if max_deg > SAFETY_MAX_JOINT_DELTA_DEG:
                    tool_result_text = ("Move REJECTED by the real-hardware safety preview "
                                         "(exceeds the per-step joint-delta cap) — not executed. "
                                         "Try a smaller correction.")
                    print(f"[VAGENT] pick-place stage {stage + 1}: move REJECTED by safety "
                          f"preview — not executed")
                else:
                    # PRE-grasp (gripper still open, approaching the cylinder): use the
                    # two-stage aim-then-translate mover (see run_closed_loop_move_staged's
                    # docstring and the AIM_PAN_TOL_RAD/STAGE1_MAX_SECONDS comment) so the
                    # final approach is a straight push in an already-aimed plane instead of
                    # a diagonal/curving move. POST-grasp (carrying to the cup) keeps the
                    # original combined solve -- that risk (dragging the grasped cylinder
                    # into the cup rim) isn't the same pre-grasp parallax/knock-over problem
                    # this two-stage mover was built for.
                    if gripper_is_open:
                        cur_q, cur_pos = run_closed_loop_move_staged(
                            robot, new_target_m, gripper_closed_raw, gripper_open_raw,
                            f"pp-s{stage + 1}")
                        # run_closed_loop_move_staged always leaves the real gripper OPEN
                        # (stage 2's whole point, per Ted 2026-12-21) -- keep this variable in
                        # sync so hold_action/recovery moves elsewhere hold the right jaw state.
                        gripper_sim_rad = gripper_raw_to_sim_rad(gripper_open_raw)
                    else:
                        cur_q, cur_pos = run_closed_loop_move(
                            robot, new_target_m, gripper_sim_rad, f"pp-s{stage + 1}")
                    tilt_deg_now = math.degrees(gripper_tilt_rad(cur_q[:4]))
                    z_now_cm = cur_pos[2] * 100.0
                    achieved_dz_cm = z_now_cm - fk_z_cm
                    stalled_climb = (dz_cm >= CLIMB_STALL_DZ_REQUEST_CM
                                      and achieved_dz_cm <= CLIMB_STALL_ACHIEVED_MAX_CM)
                    if stalled_climb:
                        climb_stall_streak += 1
                    else:
                        climb_stall_streak = 0
                    # 2026-12-22 (Ted, after a hardware log showed the softer wrist_flex tilt
                    # correction -- see _wrist_flex_tilt_correction_step's own history above -- let
                    # tilt wander to -45..-82deg during perfectly ordinary approach moves, tripping
                    # this guard almost every stage and ending every attempt after just 3-4 stages,
                    # before the arm ever got near the cylinder -- previous runs never needed this
                    # guard to fire at all during the pre-grasp approach): "try removing the
                    # divergence guard." Removed the tilt/z-out-of-bounds trip entirely from this
                    # move_relative path -- tilt_deg_now/z_now_cm are still computed just above
                    # (z_now_cm feeds achieved_dz_cm, which the CLIMB STALL GUARD below still
                    # needs), but nothing here acts on them anymore; the move is simply accepted
                    # and reported like any other, however far tilt/height have drifted. The CLIMB
                    # STALL GUARD right below (an unrelated failure mode -- requested climbs
                    # achieving ~nothing) is untouched. NOT removed from the general single-
                    # waypoint mover (run_agent_to_waypoint, around line 2412) or swing_to_cup's two
                    # guards -- neither was implicated in the log that prompted this, and Ted didn't
                    # ask about those; say so if this needs to go further than just here.
                    if climb_stall_streak >= CLIMB_STALL_RECOVERY_STREAK:
                        # CLIMB STALL GUARD -- see its own comment above (added after Ted's
                        # "got it only half way over to the cup before the arm stopped and
                        # dropped the cylinder" run): tilt/Z stayed within the existing
                        # DIVERGENCE GUARD's bounds, but repeated requested climbs kept
                        # achieving ~nothing (or an actual drop) -- a kinematic dead zone this
                        # position can't climb out of, same failure that run's own log shows
                        # happening right after the grasp.
                        diverged_count += 1
                        print(f"[VAGENT] pick-place stage {stage + 1}: CLIMB STALL GUARD "
                              f"TRIPPED ({diverged_count}/{MAX_DIVERGENCES_PER_WAYPOINT}) — "
                              f"requested dz={dz_cm:+.1f}cm but only achieved "
                              f"{achieved_dz_cm:+.1f}cm for {climb_stall_streak} move(s) in a "
                              f"row (this position looks unable to climb in Z) — recovering to "
                              f"this attempt's entry position {np.round(entry_pos, 4).tolist()}")
                        cur_q, cur_pos, recovered_ok, recover_phrase = recover_to_entry_pos(
                            robot, entry_pos, gripper_sim_rad, cur_pos)
                        climb_stall_streak = 0
                        if diverged_count >= MAX_DIVERGENCES_PER_WAYPOINT:
                            print(f"[VAGENT] pick-place: hit {MAX_DIVERGENCES_PER_WAYPOINT} "
                                  f"divergences on this attempt — ending it rather than cycling "
                                  f"through more of the same.")
                            tool_result_text = (f"Move executed but repeated climb stalls tripped "
                                                 f"the guard again -- {recover_phrase}, but this "
                                                 f"attempt has diverged too many times now and is "
                                                 f"ending.")
                            messages.append({"role": "user", "content": [
                                {"type": "tool_result", "tool_use_id": tool_use.id,
                                 "content": tool_result_text}
                            ]})
                            break
                        tool_result_text = (
                            f"Moved, but requested climbs have repeatedly failed to raise height "
                            f"here (requested dz={dz_cm:+.1f}cm, achieved {achieved_dz_cm:+.1f}cm) "
                            f"-- {recover_phrase}. This spot may be a kinematic dead zone that "
                            f"can't climb in Z; try approaching/grasping from a less extreme "
                            f"position if this keeps happening.")
                    else:
                        if stalled_climb:
                            tool_result_text = (
                                f"Moved. New position (cm): ({cur_pos[0]*100:+.2f}, "
                                f"{cur_pos[1]*100:+.2f}, {cur_pos[2]*100:+.2f}). Note: you asked "
                                f"for dz={dz_cm:+.1f}cm but height only changed by "
                                f"{achieved_dz_cm:+.1f}cm -- this position may not support "
                                f"climbing further; consider a horizontal move first.")
                        else:
                            tool_result_text = (f"Moved. New position (cm): "
                                                 f"({cur_pos[0]*100:+.2f}, {cur_pos[1]*100:+.2f}, "
                                                 f"{cur_pos[2]*100:+.2f}).")

        elif name == "swing_to_cup":
            # 2026-12-22 (Ted, after a carry attempt got repeatedly stopped by the divergence/
            # climb-stall guards while the model hand-drove the crossing stage by stage): "could the
            # llm be asked to make that happen? maybe an entire new tool called 'swing to cup'?" --
            # this is that tool. Unlike move_relative (an arbitrary agent-chosen delta, checked only
            # after the fact), this drives a controller-PLANNED multi-waypoint path: lift if needed,
            # then a curved (never-straight-over-the-base) arc at a guaranteed height, ending above
            # the cup. The model still owns everything around it (deciding when to grasp, locating
            # the cup, fine alignment, descending, releasing) -- this tool owns only the one
            # kinematically-fiddly crossing in between.
            if last_cup_xy_cm is None:
                tool_result_text = ("No cup position known yet -- call locate_object(cup) first so "
                                     "there's a target to swing to, then call swing_to_cup again.")
                print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() requested with no cup "
                      f"location known yet -- not executed")
            elif gripper_is_open:
                tool_result_text = ("swing_to_cup is for carrying an already-grasped cylinder "
                                     "across to the cup -- the gripper is currently OPEN, so "
                                     "there's nothing to carry. Grasp the cylinder (close_gripper) "
                                     "first.")
                print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() requested with "
                      f"gripper OPEN -- not executed")
            else:
                cur_z_cm = float(cur_pos[2] * 100.0)
                if cur_z_cm < CARRY_Z_CM:
                    print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() -- lifting from "
                          f"{cur_z_cm:+.1f}cm to {CARRY_Z_CM:.1f}cm before swinging.")
                    lift_target_m = np.array([cur_pos[0], cur_pos[1], CARRY_Z_CM / 100.0])
                    cur_q, cur_pos = run_closed_loop_move(
                        robot, lift_target_m, gripper_sim_rad, "pp-swing-lift")

                # 2026-12-22 (Ted, after a hardware log showed this exact lift plateau 4.3cm
                # short of CARRY_Z_CM with tilt already climbing to +25.5deg -- then leg 1
                # immediately fell BELOW SWING_MIN_Z_CM instead of holding height, most likely
                # dropping the cylinder in the process): check the SAME divergence conditions
                # right after the lift too, not just after each arc leg -- a stalled, badly
                # tilted lift has no business proceeding into a multi-leg arc at all.
                tilt_deg_now = math.degrees(gripper_tilt_rad(cur_q[:4]))
                z_now_cm = cur_pos[2] * 100.0
                if (abs(tilt_deg_now) > TILT_ABORT_DEG or z_now_cm < Z_SAFE_MIN_CM
                        or z_now_cm > Z_SAFE_MAX_CM or z_now_cm < SWING_MIN_Z_CM):
                    diverged_count += 1
                    print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() pre-swing lift "
                          f"DIVERGENCE GUARD TRIPPED ({diverged_count}/"
                          f"{MAX_DIVERGENCES_PER_WAYPOINT}) — tilt={tilt_deg_now:+.1f}deg "
                          f"(cap +/-{TILT_ABORT_DEG:.0f}) z={z_now_cm:+.1f}cm (safe range "
                          f"{Z_SAFE_MIN_CM:.0f}..{Z_SAFE_MAX_CM:.0f}, swing floor "
                          f"{SWING_MIN_Z_CM:.0f}) — not even attempting the arc — recovering to "
                          f"this attempt's entry position {np.round(entry_pos, 4).tolist()}")
                    cur_q, cur_pos, recovered_ok, recover_phrase = recover_to_entry_pos(
                        robot, entry_pos, gripper_sim_rad, cur_pos)
                    if diverged_count >= MAX_DIVERGENCES_PER_WAYPOINT:
                        print(f"[VAGENT] pick-place: hit {MAX_DIVERGENCES_PER_WAYPOINT} "
                              f"divergences on this attempt — ending it rather than cycling "
                              f"through more of the same.")
                        tool_result_text = (
                            f"swing_to_cup's own pre-swing lift tripped the divergence guard -- "
                            f"{recover_phrase}, but this attempt has diverged too many times now "
                            f"and is ending.")
                        messages.append({"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": tool_use.id,
                             "content": tool_result_text}
                        ]})
                        break
                    tool_result_text = (
                        f"swing_to_cup couldn't safely reach carry height before swinging (tilt "
                        f"or height went out of bounds) -- {recover_phrase}. The grasp may or "
                        f"may not still be intact -- check the image before deciding whether to "
                        f"retry swing_to_cup, try a smaller move_relative, or call "
                        f"return_to_neutral.")
                else:
                    # 2026-12-22 (Ted): hold whatever height the lift actually achieved (clamped
                    # to the hard floor), not CARRY_Z_CM again regardless -- forcing every arc
                    # leg to re-target CARRY_Z_CM even when the lift only got partway there means
                    # each leg tries to climb AND translate at once, exactly the "don't climb
                    # while translating" situation the system prompt warns the model about; the
                    # tool itself shouldn't do that either. If the lift undershot (but still
                    # cleared the hard floor, per the check above), swing at the lower height it
                    # actually reached instead of re-fighting for CARRY_Z_CM mid-arc.
                    swing_z_cm = max(z_now_cm, SWING_MIN_Z_CM)
                    swing_z_m = swing_z_cm / 100.0
                    start_xy_cm = (float(cur_pos[0] * 100.0), float(cur_pos[1] * 100.0))
                    arc_waypoints = compute_swing_waypoints_cm(start_xy_cm, last_cup_xy_cm)
                    leg_targets = arc_waypoints + [last_cup_xy_cm]
                    short_note = (f" (short of the {CARRY_Z_CM:.0f}cm target -- the lift "
                                  f"stalled there, see above)" if swing_z_cm < CARRY_Z_CM - 0.5
                                  else "")
                    print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() -- arcing from "
                          f"({start_xy_cm[0]:+.2f},{start_xy_cm[1]:+.2f}) to cup "
                          f"({last_cup_xy_cm[0]:+.2f},{last_cup_xy_cm[1]:+.2f}) via "
                          f"{len(arc_waypoints)} waypoint(s), holding {swing_z_cm:.1f}cm"
                          f"{short_note} throughout.")
                    swing_guard_tripped = False
                    attempt_ending = False
                    for leg_i, (wx, wy) in enumerate(leg_targets):
                        leg_target_m = np.array([wx / 100.0, wy / 100.0, swing_z_m])
                        cur_q, cur_pos = run_closed_loop_move(
                            robot, leg_target_m, gripper_sim_rad, f"pp-swing-leg{leg_i + 1}")
                        tilt_deg_now = math.degrees(gripper_tilt_rad(cur_q[:4]))
                        z_now_cm = cur_pos[2] * 100.0
                        if (abs(tilt_deg_now) > TILT_ABORT_DEG or z_now_cm < Z_SAFE_MIN_CM
                                or z_now_cm > Z_SAFE_MAX_CM or z_now_cm < SWING_MIN_Z_CM):
                            diverged_count += 1
                            print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() leg "
                                  f"{leg_i + 1}/{len(leg_targets)} DIVERGENCE GUARD TRIPPED "
                                  f"({diverged_count}/{MAX_DIVERGENCES_PER_WAYPOINT}) — "
                                  f"tilt={tilt_deg_now:+.1f}deg (cap +/-{TILT_ABORT_DEG:.0f}) "
                                  f"z={z_now_cm:+.1f}cm (safe range {Z_SAFE_MIN_CM:.0f}.."
                                  f"{Z_SAFE_MAX_CM:.0f}, swing floor {SWING_MIN_Z_CM:.0f}) — "
                                  f"recovering to this attempt's entry position "
                                  f"{np.round(entry_pos, 4).tolist()}")
                            cur_q, cur_pos, recovered_ok, recover_phrase = recover_to_entry_pos(
                                robot, entry_pos, gripper_sim_rad, cur_pos)
                            swing_guard_tripped = True
                            if diverged_count >= MAX_DIVERGENCES_PER_WAYPOINT:
                                print(f"[VAGENT] pick-place: hit {MAX_DIVERGENCES_PER_WAYPOINT} "
                                      f"divergences on this attempt — ending it rather than "
                                      f"cycling through more of the same.")
                                tool_result_text = (
                                    f"swing_to_cup tripped the divergence guard partway across "
                                    f"-- {recover_phrase}, but this attempt has diverged too many "
                                    f"times now and is ending.")
                                attempt_ending = True
                            else:
                                tool_result_text = (
                                    f"swing_to_cup tripped the divergence guard on leg "
                                    f"{leg_i + 1} of {len(leg_targets)} (tilt or height went out "
                                    f"of bounds) -- {recover_phrase}. The grasp may or may not "
                                    f"still be intact -- check the image before deciding whether "
                                    f"to retry swing_to_cup, try a smaller move_relative, or "
                                    f"call return_to_neutral.")
                            break
                    if not swing_guard_tripped:
                        print(f"[VAGENT] pick-place stage {stage + 1}: swing_to_cup() reached "
                              f"above the cup at ({cur_pos[0]*100:+.2f},{cur_pos[1]*100:+.2f},"
                              f"{cur_pos[2]*100:+.2f})cm.")
                        tool_result_text = (
                            f"Swung across to above the cup via a {len(arc_waypoints)}-point "
                            f"arc, staying at {swing_z_cm:.1f}cm the whole way (never below "
                            f"{SWING_MIN_Z_CM:.0f}cm). New position (cm): ({cur_pos[0]*100:+.2f}, "
                            f"{cur_pos[1]*100:+.2f}, {cur_pos[2]*100:+.2f}) -- roughly above the "
                            f"last-located cup position ({last_cup_xy_cm[0]:+.2f}, "
                            f"{last_cup_xy_cm[1]:+.2f}). Re-check alignment with "
                            f"locate_object(cup) before descending.")
                    if attempt_ending:
                        messages.append({"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": tool_use.id,
                             "content": tool_result_text}
                        ]})
                        break

        elif name in ("open_gripper", "close_gripper"):
            target_raw = gripper_open_raw if name == "open_gripper" else gripper_closed_raw
            gripper_sim_rad = set_gripper_real(robot, cur_q, target_raw)
            gripper_is_open = (name == "open_gripper")
            tool_result_text = f"Gripper now {'OPEN' if gripper_is_open else 'CLOSED'}."
            print(f"[VAGENT] pick-place stage {stage + 1}: {name}()")

        elif name == "done":
            believed_success = bool(tin.get("believed_success", False))
            print(f"[VAGENT] pick-place stage {stage + 1}: done(believed_success={believed_success})")
            tool_result_text = "Attempt ended."
            stop_attempt = True

        elif name == "return_to_neutral":
            # 2026-12-22 (Ted): "have a tool that returns the arm to this neutral position, so that
            # if the llm wants to give up, tell it to move the arm back to neutral position rather
            # than crashing" -- a voluntary, model-initiated bail-out, distinct from done (which
            # just stops wherever the arm currently is and leaves the actual return-to-neutral move
            # to main()'s own unconditional post-attempt one). This drives there immediately, from
            # inside the attempt, using the same NEUTRAL_POS_BASE_CM/NEUTRAL_Z_CM main() uses.
            # Harmless that main() will do its own return-to-neutral right after this attempt ends
            # too -- that second move just converges instantly since we're already there.
            print(f"[VAGENT] pick-place stage {stage + 1}: return_to_neutral() -- giving up on this "
                  f"attempt, driving straight back to the fixed neutral position now.")
            neutral_target_m = np.array([NEUTRAL_POS_BASE_CM[0] / 100.0, NEUTRAL_POS_BASE_CM[1] / 100.0,
                                          NEUTRAL_Z_CM / 100.0])
            # 2026-12-22 (Ted): "have the return to neutral go back entirely to the neutral
            # position" -- goes through move_to_target_robust (lifting clear and retrying across
            # several rounds if needed) instead of a single plain move, same as main()'s own
            # post-attempt return below.
            cur_q, cur_pos, reached_neutral, neutral_status = move_to_target_robust(
                robot, neutral_target_m, gripper_sim_rad, cur_pos, target_label="the neutral position",
                suggest_return_to_neutral=False)
            believed_success = False
            tool_result_text = f"{neutral_status.capitalize()}. Attempt ended."
            stop_attempt = True
        else:
            tool_result_text = f"Unknown tool {name!r} — ignored."

        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_use.id, "content": tool_result_text}
        ]})

        if stop_attempt:
            break
    else:
        print(f"[VAGENT] pick-place: hit the {max_stages}-stage cap without a done() call — "
              f"ending this attempt regardless")

    return cur_q, cur_pos, gripper_sim_rad, gripper_is_open, believed_success, last_cup_xy_cm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                         help="Anthropic model id to drive the agent.")
    parser.add_argument("--api_key_env", type=str, default=DEFAULT_API_KEY_ENV,
                         help="Env var holding the Anthropic API key. The key itself is never "
                              "taken as a CLI flag — export it in your shell before running.")
    parser.add_argument("--max_stages_per_waypoint", type=int, default=DEFAULT_MAX_STAGES_PER_WAYPOINT,
                         help="Max agent decision-calls per waypoint before forcing a move-on.")
    parser.add_argument("--move_clamp_cm", type=float, default=DEFAULT_MOVE_CLAMP_CM,
                         help="Max |dx_cm|,|dy_cm| the agent may request in one move_relative call. "
                              "In pick_place mode this governs ONLY the post-grasp carry-to-cup phase "
                              "(gripper closed) -- see --move_clamp_cm_approach for the pre-grasp phase.")
    parser.add_argument("--move_clamp_cm_approach", type=float, default=None,
                         help="pick_place mode only: separate, larger per-axis move_relative clamp for "
                              "the PRE-grasp approach phase (gripper still open), so a single move can "
                              "close most/all of the distance to the cylinder -- including the full "
                              "pan -- instead of creeping in --move_clamp_cm-sized steps. Defaults to "
                              "--move_clamp_cm itself (i.e. no change) if omitted. 2026-12-21 (Ted, "
                              "wanting to see shoulder_pan complete its full swing toward the cylinder "
                              "in one move instead of stopping partway through a multi-stage walk): "
                              "deliberately NOT applied to the carry-to-cup phase, which still uses the "
                              "original combined 4-DOF solver -- that's the exact solver/clamp "
                              "combination (clamp=10) that diverged badly on Ted's first real run (see "
                              "DEFAULT_MOVE_CLAMP_CM's comment) and was lowered to 6 to fix; the new "
                              "two-stage aim/translate mover used pre-grasp doesn't share that failure "
                              "mode (pan is tracked directly, not entangled in a position Jacobian), so "
                              "it's reasonable to raise this one independently, but treat it as a "
                              "diagnostic/one-off knob, not a proven-safe permanent default.")
    parser.add_argument("--mode", type=str, choices=["pick_place", "waypoint_tour"], default="pick_place",
                         help="pick_place (default): locate+pick up the cylinder, place it in the "
                              "cup, return to neutral, then watch for it being removed and restart. "
                              "waypoint_tour: the original fixed 7-waypoint diagnostic run.")
    parser.add_argument("--max_stages_pick_place", type=int, default=DEFAULT_MAX_STAGES_PICK_PLACE,
                         help="Max agent decision-calls per pick-and-place attempt before forcing an end.")
    parser.add_argument("--real_repo_id", type=str, default=None,
                         help="Path to a recorded real teleop dataset (LeRobot format -- the SAME "
                              "one run_agent_in_sim.py's --real_repo_id/resolve_gripper_setpoints "
                              "reads) to derive GRIPPER_OPEN_RAW/GRIPPER_CLOSED_RAW from, instead of "
                              "the placeholder constants. Omit to use the placeholders.")
    parser.add_argument("--real_episode_idx", type=int, default=0,
                         help="Episode index within --real_repo_id to read gripper open/closed "
                              "from (ignored if --real_repo_id is not given).")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(f"[VAGENT] FAILED: ${args.api_key_env} is not set. Export your Anthropic API key "
              f"in this shell before running.")
        sys.exit(1)
    client = anthropic.Anthropic(api_key=api_key)

    print(f"[VAGENT] connecting to port={PORT!r} id={ROBOT_ID!r}, camera index={CAMERA_INDEX}...")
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
    print("[VAGENT] connected.")

    # Resolved here, BEFORE the initial gripper-forcing step below, so that step (and the
    # neutral move right after it) can target the real CLOSED setpoint instead of a separate,
    # partial-open placeholder. Moved up from its old spot further down (still only meaningfully
    # used by pick-and-place mode below; harmless to resolve unconditionally for waypoint_tour
    # too, which never reads these two variables).
    gripper_open_raw, gripper_closed_raw = GRIPPER_OPEN_RAW, GRIPPER_CLOSED_RAW
    gripper_setpoint_source = "PLACEHOLDER constants (not yet verified against real hardware)"
    if args.real_repo_id:
        try:
            gripper_open_raw, gripper_closed_raw = resolve_gripper_setpoints_real(
                args.real_repo_id, args.real_episode_idx)
            gripper_setpoint_source = f"episode {args.real_episode_idx} of {args.real_repo_id!r}"
        except Exception as _gs_e:
            print(f"[VAGENT] FAILED to resolve gripper setpoints from --real_repo_id ({_gs_e}) — "
                  f"falling back to the placeholder constants (OPEN={GRIPPER_OPEN_RAW:.0f}, "
                  f"CLOSED={GRIPPER_CLOSED_RAW:.0f}).")

    # 2026-12-21 (Ted, watching a real run): "i noticed that the gripper gaped open at one point -
    # it really should never be more open [than] it is in our default mode." The "default mode"
    # value is GRIPPER_TARGET_RAW=35 -- the widest Ted wants the jaws to ever gape, open_gripper()
    # included. Without this, open_gripper() targets GRIPPER_OPEN_RAW, which was 70 (a rough
    # placeholder guess, nearly double 35) and can also come out above 35 from
    # resolve_gripper_setpoints_real()'s real-episode-derived value, widened a further 15% on top
    # (_GRIP_OPEN_WIDEN_FACTOR) -- either way, jaws visibly gaping open wider than the default
    # resting width increase the odds of clipping the cylinder or cup on approach, same concern as
    # the height-sag fix above. So whatever OPEN setpoint got resolved above (from either source),
    # never let it exceed the default-mode width:
    if gripper_open_raw > GRIPPER_TARGET_RAW:
        print(f"[VAGENT] gripper OPEN setpoint {gripper_open_raw:.1f} exceeds the default-mode width "
              f"GRIPPER_TARGET_RAW={GRIPPER_TARGET_RAW:.0f} -- clamping down to {GRIPPER_TARGET_RAW:.0f} "
              f"(jaws should never gape wider than their default resting position).")
        gripper_open_raw = GRIPPER_TARGET_RAW

    # 2026-12-21 (Ted): "the close of the gripper just touches the cylinder, it is not gripping it
    # firmly enough. can we increase the close grip a small bit?" -- see GRIP_CLOSE_TIGHTEN_RAW's
    # own comment above. Applied here, after resolution, so it covers the placeholder and the
    # data-driven --real_repo_id path alike.
    if GRIP_CLOSE_TIGHTEN_RAW > 0:
        _old_closed_raw = gripper_closed_raw
        gripper_closed_raw = float(np.clip(gripper_closed_raw - GRIP_CLOSE_TIGHTEN_RAW,
                                            _GRIPPER_RAW_MIN, _GRIPPER_RAW_MAX))
        print(f"[VAGENT] tightening gripper CLOSED setpoint from {_old_closed_raw:.1f} to "
              f"{gripper_closed_raw:.1f} raw (GRIP_CLOSE_TIGHTEN_RAW={GRIP_CLOSE_TIGHTEN_RAW:.1f}) "
              f"for a firmer grasp on the cylinder.")

    obs0, sim_rad0, q0, pos0 = read_arm_q(robot)
    print(f"[VAGENT] starting position (m): {pos0.tolist()}")

    # 2026-12-22 (Ted): "the gripper should be closed to start" -- this used to always force to
    # GRIPPER_TARGET_RAW (35, a partial-open hold value) right after connecting, regardless of
    # mode. Pick-and-place mode (the default) now forces CLOSED instead, using the real resolved
    # gripper_closed_raw from just above, and holds closed through the neutral move right after
    # this. waypoint_tour mode (no grasping at all) is untouched -- still GRIPPER_TARGET_RAW.
    startup_gripper_target_raw = GRIPPER_TARGET_RAW if args.mode == "waypoint_tour" else gripper_closed_raw
    startup_gripper_label = "default-mode hold" if args.mode == "waypoint_tour" else "CLOSED"
    print(f"[VAGENT] starting gripper raw value: {obs0['gripper.pos']:.1f} "
          f"(0=closed .. 100=open) — forcing to raw={startup_gripper_target_raw:.1f} "
          f"({startup_gripper_label}) before anything else...")

    gripper_sim_rad = gripper_raw_to_sim_rad(startup_gripper_target_raw)
    open_sim_rad = {name: q0[i] for i, name in enumerate(ARM_JOINT_NAMES)}
    open_sim_rad["gripper"] = gripper_sim_rad
    open_action = sim_radians_to_raw(open_sim_rad)
    for gi in range(GRIPPER_PRE_OPEN_ITERS):
        robot.send_action(open_action)
        time.sleep(LOOP_PAUSE_S)
    obs_after_open = robot.get_observation()
    print(f"[VAGENT] gripper raw value after {GRIPPER_PRE_OPEN_ITERS} hold iterations: "
          f"{obs_after_open['gripper.pos']:.1f} (target {startup_gripper_target_raw:.1f})")

    # 2026-12-22 (Ted): "i want the arm to start out folded up at rest at the origin" -- the old
    # stretched-out START_POS_GRID_CM/BASE_CM/Z_TARGET_CM (~37.8cm reach) was a workaround for
    # wrist_flex problems Ted considers resolved now (the azimuth-sign fix + tilt-gating fix
    # above). pick-and-place mode (the default) now targets the closer-in NEUTRAL_POS_*/NEUTRAL_Z_CM
    # instead -- see those constants' own comment for exactly how they were measured. waypoint_tour
    # mode is untouched: it keeps START_POS_GRID_CM/BASE_CM/Z_TARGET_CM exactly as before, since its
    # own move1-5 calibration and start/end waypoints all assume that position/height.
    if args.mode == "waypoint_tour":
        neutral_grid_cm, neutral_base_cm, neutral_z_cm = START_POS_GRID_CM, START_POS_BASE_CM, Z_TARGET_CM
    else:
        neutral_grid_cm, neutral_base_cm, neutral_z_cm = NEUTRAL_POS_GRID_CM, NEUTRAL_POS_BASE_CM, NEUTRAL_Z_CM
    z_target_m = neutral_z_cm / 100.0
    start_target_m = np.array([neutral_base_cm[0] / 100.0, neutral_base_cm[1] / 100.0, z_target_m])

    max_deg_start = preview_first_step(q0, pos0, start_target_m)
    print(f"[VAGENT] start-move first-step preview: {max_deg_start:.2f}deg "
          f"(cap {SAFETY_MAX_JOINT_DELTA_DEG}deg)  target=grid{neutral_grid_cm}="
          f"base_link{neutral_base_cm}cm, Z={neutral_z_cm:+.1f}cm")
    if max_deg_start > SAFETY_MAX_JOINT_DELTA_DEG:
        print("[VAGENT] ABORTING before anything is sent — the start move alone exceeds the safety cap.")
        robot.disconnect()
        return

    if args.mode == "waypoint_tour":
        print(f"\n[VAGENT] WAYPOINT TOUR MODE: running the SAME 7-waypoint sequence as "
              f"capture_3_points_closed_loop.py (start, move1-5, end), each waypoint driven by "
              f"{args.model} via the Anthropic API, using the vision-measured grip point (midpoint "
              f"of the gripper's 3 blue dots) -- not FK -- as both the convergence signal and what's "
              f"shown to the model. Up to {args.max_stages_per_waypoint} Claude stage(s) per "
              f"waypoint, move_relative clamped to +/-{args.move_clamp_cm:.1f}cm/axis; every "
              f"resulting move still goes through the same real-hardware safety preview as "
              f"capture_3_points_closed_loop.py.")
        confirm = input("[VAGENT] Type exactly 'move it' to start, anything else aborts: ")
        if confirm.strip() != "move it":
            print("[VAGENT] Aborted by user input — nothing sent.")
            robot.disconnect()
            return

        waypoints = ([("start", START_POS_BASE_CM)]
                     + [(f"move{i + 1}", MOVE_TARGETS_CM[i]) for i in range(len(MOVE_TARGETS_CM))]
                     + [("end", START_POS_BASE_CM)])

        cur_q, cur_pos = q0, pos0
        results = []
        for label, target_xy_cm in waypoints:
            print(f"\n[VAGENT] ==== waypoint {label!r}: target base_link {target_xy_cm}cm, "
                  f"Z={Z_TARGET_CM:+.1f}cm ====")
            cur_q, cur_pos, diverged, vision_recovered = run_agent_to_waypoint(
                client, args.model, robot, label, target_xy_cm, gripper_sim_rad,
                cur_q, cur_pos, args.max_stages_per_waypoint, args.move_clamp_cm)
            out_path = f"vision_agent_grip35_z5_{label}.png"
            captured_pos, vision_xy, n_dots = hold_and_capture(robot, cur_q, gripper_sim_rad, out_path, label)
            if captured_pos is not None:
                cur_pos = captured_pos
            results.append((label, cur_pos, vision_xy, n_dots, out_path, diverged, vision_recovered))

        print("\n" + "=" * 60)
        print("[VAGENT] SUMMARY — paste this whole block back, plus all the saved images:")
        for label, pos, vision_xy, n_dots, out_path, diverged, vision_recovered in results:
            vx, vy = vision_xy
            vision_str = "n/a (0 dots)" if vx is None else f"({vx:+.2f}, {vy:+.2f})cm ({n_dots}/3 dots)"
            diverged_str = "  [DIVERGENCE GUARD TRIPPED — recovered to entry position, see log above]" if diverged else ""
            vision_str_flag = "  [VISION LOST — recovered to entry position, see log above]" if vision_recovered else ""
            print(f"  {label}: image={out_path}  "
                  f"FK base_link position (cm) = ({pos[0]*100:+.3f}, {pos[1]*100:+.3f}, {pos[2]*100:+.3f})  "
                  f"vision grip point (cm) = {vision_str}{diverged_str}{vision_str_flag}")
        print("=" * 60)

        robot.disconnect()
        print("[VAGENT] disconnected cleanly.")
        return

    # ---- PICK-AND-PLACE MODE (default) ----------------------------------------
    # gripper_open_raw/gripper_closed_raw were already resolved (and gripper_setpoint_source set)
    # right after connecting, above -- needed that early so the initial gripper-forcing step and
    # the first neutral move could target the real CLOSED setpoint. Nothing to redo here.

    _move_clamp_approach_eff = (args.move_clamp_cm if args.move_clamp_cm_approach is None
                                 else args.move_clamp_cm_approach)
    print(f"\n[VAGENT] PICK-AND-PLACE MODE: {args.model} will locate the cylinder and cup via vision "
          f"(wherever they are on the mat), pick up the cylinder, place it in the cup, then return to "
          f"this neutral position. Once there, it watches (automated color check, not the LLM) for "
          f"the cylinder to be removed from the cup and restarts automatically when that happens -- "
          f"Ctrl-C to stop. Up to {args.max_stages_pick_place} Claude stage(s) per attempt, "
          f"move_relative clamped to +/-{args.move_clamp_cm:.1f}cm/axis post-grasp (carry to cup) / "
          f"+/-{_move_clamp_approach_eff:.1f}cm/axis pre-grasp (approach).\n"
          f"  Gripper OPEN/CLOSED raw setpoints: {gripper_open_raw:.1f}/{gripper_closed_raw:.1f} "
          f"(source: {gripper_setpoint_source})\n"
          f"  *** Still-estimated (not directly measured) constants -- see this file's own comments "
          f"for how each was derived, worth a quick ruler check against the real objects:\n"
          f"      GRASP_Z_CM={GRASP_Z_CM:.1f}  APPROACH_Z_CM={APPROACH_Z_CM:.1f}  "
          f"PLACE_Z_CM={PLACE_Z_CM:.1f}  CARRY_Z_CM={CARRY_Z_CM:.1f}\n"
          f"      cylinder/cup HSV color thresholds used ONLY for the passive removal-monitoring "
          f"check (the active task uses the agent's own pixel picks, not these) ***")
    confirm = input("[VAGENT] Type exactly 'move it' to start, anything else aborts: ")
    if confirm.strip() != "move it":
        print("[VAGENT] Aborted by user input — nothing sent.")
        robot.disconnect()
        return

    cur_q, cur_pos = run_closed_loop_move(robot, start_target_m, gripper_sim_rad, "neutral")
    gripper_is_open = False  # 2026-12-22: the startup forcing step above now actually closes the
                             # gripper (gripper_closed_raw) before this move, and holds it closed
                             # through the move -- so False reflects physical reality now, rather
                             # than the old True placeholder from when startup forced a partial-open
                             # hold value that was neither a calibrated OPEN nor CLOSED state.

    attempt_num = 0
    try:
        while True:
            attempt_num += 1
            print(f"\n[VAGENT] ==== pick-and-place attempt #{attempt_num} ====")
            cur_q, cur_pos, gripper_sim_rad, gripper_is_open, believed_success, last_cup_xy_cm = \
                run_agent_pick_and_place(client, args.model, robot, cur_q, cur_pos, gripper_sim_rad,
                                          gripper_is_open, args.max_stages_pick_place, args.move_clamp_cm,
                                          gripper_open_raw=gripper_open_raw,
                                          gripper_closed_raw=gripper_closed_raw,
                                          move_clamp_cm_approach=args.move_clamp_cm_approach,
                                          attempt_num=attempt_num)
            print(f"[VAGENT] attempt #{attempt_num} ended (believed_success={believed_success}) — "
                  f"returning to neutral...")
            # 2026-12-22 (Ted, after logs showed this plateau 8-20cm short more than once): go
            # through move_to_target_robust instead of a single plain run_closed_loop_move call,
            # so this actually gets back to neutral (lifting clear and retrying as needed) instead
            # of quietly settling for wherever the first plateau lands.
            cur_q, cur_pos, reached_neutral, neutral_status = move_to_target_robust(
                robot, start_target_m, gripper_sim_rad, cur_pos, target_label="the neutral position",
                suggest_return_to_neutral=False)
            print(f"[VAGENT] return-to-neutral: {neutral_status}.")

            if last_cup_xy_cm is None:
                print("[VAGENT] the cup was never located this attempt, so there's nothing to watch "
                      f"for removal -- pausing {MONITOR_POLL_S * 5:.0f}s then starting a new attempt.")
                time.sleep(MONITOR_POLL_S * 5)
                continue

            print(f"[VAGENT] monitoring cup area (base_link {last_cup_xy_cm[0]:+.2f},"
                  f"{last_cup_xy_cm[1]:+.2f}cm) — watching for the cylinder to be removed "
                  f"(automated color check every {MONITOR_POLL_S:.1f}s, debounced over "
                  f"{MONITOR_DEBOUNCE_READS} reads)...")
            gone_streak = 0
            while True:
                time.sleep(MONITOR_POLL_S)
                obs = robot.get_observation()
                frame = obs["overhead"]
                cyl_pixel = detect_color_blob_pixel(frame, _CYLINDER_HSV_LO, _CYLINDER_HSV_HI)
                if cyl_pixel is None:
                    gone_streak += 1
                    reading = "no cylinder-colored blob detected"
                else:
                    cx_cm, cy_cm = pixel_to_base_link_cm(*cyl_pixel)
                    dist_cm = math.hypot(cx_cm - last_cup_xy_cm[0], cy_cm - last_cup_xy_cm[1])
                    if dist_cm <= CYLINDER_IN_CUP_RADIUS_CM:
                        gone_streak = 0
                        reading = f"cylinder still near the cup (dist={dist_cm:.1f}cm)"
                    else:
                        gone_streak += 1
                        reading = f"cylinder detected {dist_cm:.1f}cm from the cup (moved away)"
                if gone_streak == 1 or gone_streak >= MONITOR_DEBOUNCE_READS:
                    print(f"[VAGENT] monitor: {reading}  (gone_streak={gone_streak}/{MONITOR_DEBOUNCE_READS})")
                if gone_streak >= MONITOR_DEBOUNCE_READS:
                    print("[VAGENT] cylinder appears to have been removed from the cup — "
                          "starting a new pick-and-place attempt.")
                    break
    except KeyboardInterrupt:
        print("\n[VAGENT] KeyboardInterrupt — stopping and disconnecting.")

    robot.disconnect()
    print("[VAGENT] disconnected cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[VAGENT] FAILED with an exception:")
        traceback.print_exc()
        sys.exit(1)