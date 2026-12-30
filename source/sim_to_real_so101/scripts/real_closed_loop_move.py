#!/usr/bin/env python3
"""
real_closed_loop_move.py — Stage 3: a genuine closed loop for the real arm,
instead of real_ik_test_move.py's precomputed open-loop trajectory.

Why this exists (from real_ik_test_move.py's results): a single
send_action() settles short under gravity load (classic proportional-
control steady-state droop); a precomputed trajectory reaches the target
but then sags once commands stop (apparent servo-bus watchdog/torque
behavior — staying silent even briefly let the arm droop further); and
continuously re-sending the SAME unchanged target holds the sag in place
but never closes the remaining gap, because an unchanging goal gives a
simple position controller nothing new to correct toward.

This script instead loops: read the arm's ACTUAL current joint state,
compute the REMAINING Cartesian error from there (not from wherever the
plan originally assumed it would be), solve one small corrective IK step
from that real state, send it, pause briefly, and repeat — continuously,
never going quiet — until converged, plateaued, or a hard time limit. This
is the same re-linearize-from-current-state idea run_agent_in_sim.py's
move_ee_by_delta() uses, now closing the loop against real servo feedback
instead of simulated state.

Same safety posture as real_ik_test_move.py: one typed confirmation before
anything is sent, a hard per-step joint-delta cap, and now also a hard
overall time cap so a non-converging loop can't run indefinitely.
"""

import math
import sys
import time
import traceback

try:
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.robots import make_robot_from_config
except ImportError as _imp_e:
    print(f"[CL-MOVE] FAILED to import lerobot modules ({_imp_e}) — run this "
          f"in the same environment the earlier scripts ran in successfully.")
    sys.exit(1)

try:
    from so101_kinematics import forward_kinematics, jacobian_position, ARM_JOINT_NAMES, JOINT_LIMITS_RAD
except ImportError as _imp_e:
    print(f"[CL-MOVE] FAILED to import so101_kinematics.py ({_imp_e}) — make "
          f"sure it's in the same directory as this script.")
    sys.exit(1)

import numpy as np

PORT = "/dev/ttyACM1"
ROBOT_ID = "SO101_follower_arm"

TEST_DELTA_M = (0.0, 0.0, 0.03)  # same 3cm-up test as real_ik_test_move.py

SAFETY_MAX_JOINT_DELTA_DEG = 8.0   # abort entirely (send nothing) if the FIRST step alone needs more than this
PER_STEP_MAX_RAD = math.radians(3.0)  # cap on any SINGLE loop iteration's commanded joint change
LOOP_PAUSE_S = 0.15                # real servos need real time to respond between corrections
POS_TOL_M = 0.001                  # 1mm -- converged
PLATEAU_WINDOW = 6
PLATEAU_EPS_M = 0.0003             # <0.3mm improvement over the window = plateaued
MAX_TOTAL_SECONDS = 8.0            # hard overall time cap regardless of convergence
IK_DAMPING = 0.05                  # matches so101_ik.py / run_agent_in_sim.py's setup_ik()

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
    """Fresh read: returns (raw_obs_dict, 5-element arm joint angle array, FK position)."""
    obs = robot.get_observation()
    sim_rad = raw_obs_to_sim_radians(obs)
    q = np.array([sim_rad[name] for name in ARM_JOINT_NAMES])
    pos = forward_kinematics(q)[:3, 3]
    return obs, sim_rad, q, pos


def main():
    print(f"[CL-MOVE] connecting to port={PORT!r} id={ROBOT_ID!r}, no camera...")
    cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID)
    robot = make_robot_from_config(cfg)
    robot.connect()
    print("[CL-MOVE] connected.")

    obs0, sim_rad0, q0, pos0 = read_arm_q(robot)
    target_pos = pos0 + np.array(TEST_DELTA_M)

    print("[CL-MOVE] current real joint readings (raw):")
    for name in _ORDER:
        print(f"[CL-MOVE]   {name}.pos = {obs0[name + '.pos']}")
    print(f"[CL-MOVE] current position (m): {pos0.tolist()}")
    print(f"[CL-MOVE] target position  (m): {target_pos.tolist()}  "
          f"(delta {TEST_DELTA_M})")

    # Preview the FIRST step only, for the safety gate / confirmation prompt —
    # the actual loop below recomputes this fresh every iteration from real
    # feedback, this is just to show what the opening move looks like.
    J = jacobian_position(q0)
    lam2 = IK_DAMPING ** 2
    J_pinv = J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(3))
    dq0 = J_pinv @ (target_pos - pos0)
    dq0 = np.clip(dq0, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)
    max_first_step_deg = float(np.degrees(np.max(np.abs(dq0))))
    print(f"[CL-MOVE] first-step preview: largest single-joint change would be "
          f"{max_first_step_deg:.2f}deg (capped at {math.degrees(PER_STEP_MAX_RAD):.1f}deg/step "
          f"by PER_STEP_MAX_RAD; the loop will take multiple such steps, re-aiming "
          f"from real feedback each time, not one big jump)")
    if max_first_step_deg > SAFETY_MAX_JOINT_DELTA_DEG:
        print(f"[CL-MOVE] ABORTING — first step alone exceeds SAFETY_MAX_JOINT_DELTA_DEG "
              f"({SAFETY_MAX_JOINT_DELTA_DEG}deg). Nothing sent.")
        robot.disconnect()
        return

    print(f"\n[CL-MOVE] This will run a closed loop (re-reading real position, "
          f"re-solving, re-sending, every ~{LOOP_PAUSE_S*1000:.0f}ms) toward "
          f"{TEST_DELTA_M} meters of gripper motion, for up to {MAX_TOTAL_SECONDS:.0f}s, "
          f"never going silent in between.")
    confirm = input("[CL-MOVE] Type exactly 'move it' to start, anything else aborts: ")
    if confirm.strip() != "move it":
        print("[CL-MOVE] Aborted by user input — nothing sent.")
        robot.disconnect()
        return

    print("[CL-MOVE] starting closed loop...")
    start_time = time.time()
    err_window = []
    last_q = q0
    iteration = 0
    final_pos = pos0
    while time.time() - start_time < MAX_TOTAL_SECONDS:
        obs, sim_rad, q, pos = read_arm_q(robot)
        final_pos = pos
        remaining = target_pos - pos
        err_m = float(np.linalg.norm(remaining))
        elapsed = time.time() - start_time
        print(f"[CL-MOVE]   t={elapsed:.2f}s iter={iteration}: pos={np.round(pos,4).tolist()}  "
              f"err={err_m*100:.3f}cm")

        if err_m <= POS_TOL_M:
            print(f"[CL-MOVE] converged (err={err_m*100:.3f}cm <= tol).")
            break

        err_window.append(err_m)
        if len(err_window) > PLATEAU_WINDOW:
            err_window.pop(0)
            if (err_window[0] - err_window[-1]) < PLATEAU_EPS_M:
                print(f"[CL-MOVE] plateaued (less than {PLATEAU_EPS_M*1000:.2f}mm improvement "
                      f"over last {PLATEAU_WINDOW} iterations) at err={err_m*100:.3f}cm — "
                      f"stopping rather than continuing to push against whatever's limiting this.")
                break

        J = jacobian_position(q)
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (IK_DAMPING ** 2) * np.eye(3))
        dq = J_pinv @ remaining
        dq = np.clip(dq, -PER_STEP_MAX_RAD, PER_STEP_MAX_RAD)
        new_q = q + dq
        for i, name in enumerate(ARM_JOINT_NAMES):
            lo, hi = JOINT_LIMITS_RAD[name]
            new_q[i] = float(np.clip(new_q[i], lo, hi))

        new_sim_rad = {name: new_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
        new_sim_rad["gripper"] = sim_rad["gripper"]  # leave gripper exactly as it is, every iteration
        action = sim_radians_to_raw(new_sim_rad)
        robot.send_action(action)
        time.sleep(LOOP_PAUSE_S)
        last_q = new_q
        iteration += 1
    else:
        print(f"[CL-MOVE] hit the {MAX_TOTAL_SECONDS:.0f}s hard time cap without converging or "
              f"plateauing cleanly — stopping anyway.")

    print(f"\n[CL-MOVE] final position (m): {final_pos.tolist()}")
    print(f"[CL-MOVE] target position  (m): {target_pos.tolist()}")
    final_err_cm = float(np.linalg.norm(final_pos - target_pos)) * 100
    achieved_cm = float(np.linalg.norm(final_pos - pos0)) * 100
    print(f"[CL-MOVE] net gripper displacement achieved: {achieved_cm:.2f}cm "
          f"(requested {np.linalg.norm(TEST_DELTA_M)*100:.2f}cm)  "
          f"remaining error: {final_err_cm:.2f}cm  ({iteration} iteration(s))")

    robot.disconnect()
    print("[CL-MOVE] disconnected cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[CL-MOVE] FAILED with an exception:")
        traceback.print_exc()
        sys.exit(1)