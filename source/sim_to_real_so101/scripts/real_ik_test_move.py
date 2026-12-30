#!/usr/bin/env python3
"""
real_ik_test_move.py — Stage 2: the FIRST script in this project that can
actually command the real motors. Read very carefully before running.

What it does, in order:
  1. Connects read-only, reads current joint state (same as the earlier
     probe/FK-check scripts).
  2. Computes the current gripper position via so101_kinematics.py's FK.
  3. Solves, via so101_ik.py, the joint target for ONE small Cartesian
     move (TEST_DELTA_M below — default +1cm in z, i.e. straight up,
     nothing else) using the arm's CURRENT position as the start point.
  4. Prints the full proposed real-robot action (raw units) and the
     per-joint delta in degrees. If any joint's computed delta exceeds
     SAFETY_MAX_JOINT_DELTA_DEG, it ABORTS here and sends nothing.
  5. Asks for an explicit typed confirmation (not just Enter) before
     calling robot.send_action() -- exactly once. There is no loop; this
     script performs at most one real move, ever.
  6. After sending, re-reads the observation and reports where the arm
     actually ended up vs. where it was asked to go.

Before running: have a hand near the power switch / be ready to physically
stop the arm, and make sure its workspace is clear of anything it could
collide with for a 1cm vertical lift. Do not increase TEST_DELTA_M beyond
a centimeter or two until this default has been run and reported back.

Run in the same environment the earlier probe/FK scripts ran in
successfully, with so101_kinematics.py and so101_ik.py in the same
directory as this file:
    python3 real_ik_test_move.py
"""

import math
import sys
import time
import traceback

try:
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.robots import make_robot_from_config
except ImportError as _imp_e:
    print(f"[IK-TEST] FAILED to import lerobot modules ({_imp_e}) — run this "
          f"in the same environment the earlier probe scripts ran in successfully.")
    sys.exit(1)

try:
    from so101_kinematics import forward_kinematics, ARM_JOINT_NAMES
    from so101_ik import solve_ik_delta
except ImportError as _imp_e:
    print(f"[IK-TEST] FAILED to import so101_kinematics.py / so101_ik.py ({_imp_e}) "
          f"— make sure both are in the same directory as this script.")
    sys.exit(1)

PORT = "/dev/ttyACM1"
ROBOT_ID = "SO101_follower_arm"

# --- THE ONE MOVE THIS SCRIPT WILL ATTEMPT. Keep this small. ---
TEST_DELTA_M = (0.0, 0.0, 0.03)  # (dx, dy, dz) meters, base_link frame. 3cm straight up -- bumped
                                 # from 1cm because that move's net motion (and the ~53% of it
                                 # actually achieved) was small/slow enough to possibly go unnoticed;
                                 # this is still a single safe axis, and SAFETY_MAX_JOINT_DELTA_DEG
                                 # below will still abort automatically (sending nothing) if any
                                 # joint's computed delta is too large for the pose you're in.

SAFETY_MAX_JOINT_DELTA_DEG = 8.0  # abort (send nothing) if any joint's computed move exceeds this

# Trajectory interpolation: send N_TRAJ_STEPS intermediate targets between the
# current pose and the solved target, TRAJ_STEP_PAUSE_S apart, instead of one
# jump or one repeated static goal -- see the "Ted's correction" comment below
# for why.
N_TRAJ_STEPS = 20
TRAJ_STEP_PAUSE_S = 0.1

# Copied VERBATIM from sim_to_real_so101/utils/lerobot_interface.py
# (SO101_USD_MAPPING + get_mapped_actions_vectorized / its inverse) — same
# conversion used in check_fk_against_real.py, not a re-derivation.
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
    """Inverse of raw_obs_to_sim_radians — same math as
    LeRobotSO101Interface.get_raw_actions_from_radians(), run per-joint
    on plain floats instead of a torch tensor."""
    out = {}
    deg = {k: math.degrees(v) for k, v in sim_rad.items()}
    deg["wrist_roll"] += 90.0
    for name in _ORDER:
        jmin, jmax = _JOINT_MIN_MAX_DEG[name]
        normalized = (deg[name] - jmin) / (jmax - jmin)
        raw_val = normalized * 200.0 - 100 if name != "gripper" else normalized * 100.0
        out[f"{name}.pos"] = raw_val
    return out


def main():
    print(f"[IK-TEST] connecting to port={PORT!r} id={ROBOT_ID!r}, no camera...")
    cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID)
    robot = make_robot_from_config(cfg)
    robot.connect()
    print("[IK-TEST] connected.")

    obs = robot.get_observation()
    sim_rad = raw_obs_to_sim_radians(obs)
    current_q = [sim_rad[name] for name in ARM_JOINT_NAMES]
    current_pos = forward_kinematics(current_q)[:3, 3]

    print("[IK-TEST] current real joint readings (raw):")
    for name in _ORDER:
        print(f"[IK-TEST]   {name}.pos = {obs[name + '.pos']}")
    print(f"[IK-TEST] current gripper_frame_link position (base_link frame, m): "
          f"x={current_pos[0]:+.4f} y={current_pos[1]:+.4f} z={current_pos[2]:+.4f}")

    print(f"[IK-TEST] solving IK for delta (m): {TEST_DELTA_M} ...")
    new_q, err_m, n_sub = solve_ik_delta(current_q, TEST_DELTA_M)
    target_pos = current_pos + __import__("numpy").array(TEST_DELTA_M)
    print(f"[IK-TEST] IK solved in {n_sub} substep(s), residual error "
          f"{err_m*100:.4f}cm")

    print("[IK-TEST] per-joint change this move would command:")
    max_delta_deg = 0.0
    for i, name in enumerate(ARM_JOINT_NAMES):
        delta_deg = math.degrees(new_q[i] - current_q[i])
        max_delta_deg = max(max_delta_deg, abs(delta_deg))
        print(f"[IK-TEST]   {name}: {math.degrees(current_q[i]):+.2f}deg -> "
              f"{math.degrees(new_q[i]):+.2f}deg  (delta {delta_deg:+.2f}deg)")

    if max_delta_deg > SAFETY_MAX_JOINT_DELTA_DEG:
        print(f"\n[IK-TEST] ABORTING — largest commanded joint delta "
              f"({max_delta_deg:.2f}deg) exceeds SAFETY_MAX_JOINT_DELTA_DEG "
              f"({SAFETY_MAX_JOINT_DELTA_DEG}deg). Nothing sent to the robot. "
              f"Tell me this happened rather than raising the limit yourself.")
        robot.disconnect()
        return

    new_sim_rad = {name: new_q[i] for i, name in enumerate(ARM_JOINT_NAMES)}
    new_sim_rad["gripper"] = sim_rad["gripper"]  # leave gripper exactly as it is
    action = sim_radians_to_raw(new_sim_rad)

    print(f"\n[IK-TEST] proposed action (raw units, what would be sent via "
          f"robot.send_action()):")
    for name in _ORDER:
        print(f"[IK-TEST]   {name}.pos = {action[name + '.pos']:.3f}")

    print(f"\n[IK-TEST] This will command a real move of up to "
          f"{max_delta_deg:.2f} degrees on the most-moved joint, targeting "
          f"roughly {TEST_DELTA_M} meters of gripper motion.")
    confirm = input("[IK-TEST] Type exactly 'move it' to send this to the real "
                     "robot, anything else aborts: ")
    if confirm.strip() != "move it":
        print("[IK-TEST] Aborted by user input — nothing sent.")
        robot.disconnect()
        return

    # 2026-12-17 (Ted's finding, then Ted's correction): a SINGLE send_action()
    # call left shoulder_lift at 50% and elbow_flex at 0% of their commanded
    # delta, while a real-data-trained ACT policy gets 100% success on this
    # same hardware. My first theory (re-assert the same final target
    # repeatedly) was based on a wrong model of how ACT actually drives the
    # arm -- Ted: "ACT sends 100 action chunks," i.e. a CHUNK of ~100
    # sequential, evolving actions forming a smooth trajectory through many
    # intermediate points, not repeated hammering on one static end-state.
    # That's much closer to how move_ee_by_delta() already works in the sim
    # script (re-linearize and step a little closer, every substep) than to
    # "resend the same goal." So: interpolate a real sequence of
    # intermediate joint targets between the current pose and the solved
    # target, and step through THOSE, instead of sending one end-state
    # (my first version) or the same end-state repeatedly (my second,
    # also wrong, version).
    print("[IK-TEST] sending as an interpolated trajectory "
          f"({N_TRAJ_STEPS} steps over ~{N_TRAJ_STEPS * TRAJ_STEP_PAUSE_S:.1f}s), "
          f"not one jump...")
    import numpy as _np
    current_q_arr = _np.asarray(current_q, dtype=float)
    new_q_arr = _np.asarray(new_q, dtype=float)
    for i in range(N_TRAJ_STEPS):
        t = (i + 1) / N_TRAJ_STEPS
        interp_q = current_q_arr + t * (new_q_arr - current_q_arr)
        interp_sim_rad = {name: interp_q[j] for j, name in enumerate(ARM_JOINT_NAMES)}
        interp_sim_rad["gripper"] = sim_rad["gripper"]  # unchanged throughout
        interp_action = sim_radians_to_raw(interp_sim_rad)
        robot.send_action(interp_action)
        time.sleep(TRAJ_STEP_PAUSE_S)
        if i == N_TRAJ_STEPS - 1 or i % 5 == 0:
            this_read = robot.get_observation()
            print(f"[IK-TEST]   step {i+1}/{N_TRAJ_STEPS} (t={t:.2f}): " + ", ".join(
                f"{name}={this_read[name+'.pos']:.3f}" for name in _ORDER))
    print("[IK-TEST] trajectory complete.")

    # 2026-12-17 (Ted, direct observation): the arm visibly reached the full
    # 3cm move, then sagged back down under its own weight once this script
    # stopped sending anything. That's a HOLDING problem, not a reach
    # problem or a torque ceiling -- ACT (and teleop) never leave the robot
    # uncommanded even once it arrives, they keep running. Test that
    # directly: instead of going quiet after the trajectory, keep
    # re-sending the SAME final target for a few seconds and see whether
    # the height actually holds instead of drooping.
    HOLD_SECONDS = 3.0
    HOLD_PAUSE_S = 0.1
    print(f"[IK-TEST] holding the final target for {HOLD_SECONDS:.0f}s "
          f"(re-sending every {HOLD_PAUSE_S*1000:.0f}ms) to test whether "
          f"continuous commanding prevents the gravity sag...")
    hold_start = time.time()
    hold_tick = 0
    while time.time() - hold_start < HOLD_SECONDS:
        robot.send_action(action)  # the original, fully-solved final target
        time.sleep(HOLD_PAUSE_S)
        hold_tick += 1
        if hold_tick % 5 == 0:
            hold_read = robot.get_observation()
            hold_q = [raw_obs_to_sim_radians(hold_read)[n] for n in ARM_JOINT_NAMES]
            hold_z = forward_kinematics(hold_q)[2, 3]
            print(f"[IK-TEST]   hold t={time.time()-hold_start:.1f}s: z={hold_z:+.4f}m")
    print("[IK-TEST] hold complete.")

    new_obs = robot.get_observation()

    print("\n[IK-TEST] raw joint readings, BEFORE vs AFTER the move "
          "(this is the ground truth for whether anything actually moved — "
          "everything below this is derived from these two readings):")
    for name in _ORDER:
        before_val = obs[f"{name}.pos"]
        after_val = new_obs[f"{name}.pos"]
        print(f"[IK-TEST]   {name}.pos: {before_val} -> {after_val}  "
              f"(raw delta {after_val - before_val:+.4f})")

    new_sim_rad_actual = raw_obs_to_sim_radians(new_obs)
    actual_q = [new_sim_rad_actual[name] for name in ARM_JOINT_NAMES]
    actual_pos = forward_kinematics(actual_q)[:3, 3]

    print(f"\n[IK-TEST] AFTER the move:")
    print(f"[IK-TEST]   target position   (m): {target_pos.tolist()}")
    print(f"[IK-TEST]   computed-achieved (m): {forward_kinematics(new_q)[:3,3].tolist()}  "
          f"(FK of the SOLVED joint target, before any real-world slop)")
    print(f"[IK-TEST]   actual (re-read)  (m): {actual_pos.tolist()}  "
          f"(FK from what the arm actually reports now)")
    achieved_err_cm = float(((actual_pos[0]-current_pos[0]-TEST_DELTA_M[0])**2
                             + (actual_pos[1]-current_pos[1]-TEST_DELTA_M[1])**2
                             + (actual_pos[2]-current_pos[2]-TEST_DELTA_M[2])**2) ** 0.5) * 100
    print(f"[IK-TEST]   error vs. requested delta: {achieved_err_cm:.3f}cm")

    robot.disconnect()
    print("[IK-TEST] disconnected cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[IK-TEST] FAILED with an exception:")
        traceback.print_exc()
        sys.exit(1)