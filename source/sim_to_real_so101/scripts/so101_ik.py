#!/usr/bin/env python3
"""
so101_ik.py — position-only differential IK for the real SO-101, built on
top of so101_kinematics.py's FK/Jacobian.

Iterative substep solve (solve_ik_to_target / solve_ik_delta), matching
run_agent_in_sim.py's move_ee_by_delta() approach: re-linearize the
Jacobian every substep and keep stepping until converged or plateaued,
rather than trusting one linearized step from the start pose. An earlier
version of this file used a single DLS step; its own self-test caught
~1cm worst-case error at a 2cm-delta scale (expected — single-step error
grows with delta size and near singularities, which is exactly why sim
never relied on one step either) and that version is not what's here now.

Damping (lambda=0.05) matches run_agent_in_sim.py's setup_ik() ik_params=
{"lambda_val": 0.05} — the fixed value Isaac Lab's own
DifferentialIKController uses for the PRIMARY position solve in this
project. NOT yet ported: the adaptive near-singularity damping ramp in
move_ee_by_delta() — re-reading that code directly showed that ramp is
applied to a separate pseudo-inverse used only for the orientation
null-space projector (the secondary tilt-holding task), not to the
primary position solve itself, which uses this one fixed lambda
unconditionally. So that's not a missing piece relative to sim's position
accuracy; it would only matter once orientation holding gets added here
too, which this module does not do yet (position-only, same as sim's
command_type="position").

Also not yet ported: sim's per-substep joint-velocity-based rate limit
(move_ee_by_delta() clamps the commanded delta to 50% of
joint_vel_limits * env_step_dt per substep, to avoid commanding jumps
the real actuator can't physically track in one control cycle). This
module has a simpler flat per-substep step-size cap instead
(MAX_STEP_RAD below) — adequate for the small, conservative test moves
Stage 2 is for, but worth replacing with the velocity-aware version
before larger/faster real moves are attempted.
"""

import numpy as np

from so101_kinematics import forward_kinematics, jacobian_position, ARM_JOINT_NAMES, JOINT_LIMITS_RAD

_DEFAULT_LAMBDA = 0.05
MAX_STEP_RAD = 0.05       # flat per-substep joint-step cap (~2.9deg) -- see module docstring
POS_TOL_M = 0.0005        # 0.5mm -- converged
PLATEAU_WINDOW = 8
PLATEAU_EPS_M = 0.00005   # 0.05mm improvement or less over the window = plateaued
MAX_SUBSTEPS = 60


def _one_dls_step(current_q, remaining_delta_xyz_m, damping=_DEFAULT_LAMBDA):
    J = jacobian_position(current_q)  # (3, 5)
    lam2 = damping ** 2
    J_pinv = J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(3))
    return J_pinv @ remaining_delta_xyz_m  # (5,), raw dq suggestion


def solve_ik_delta(current_q, target_delta_xyz_m, damping: float = _DEFAULT_LAMBDA,
                    clamp_to_limits: bool = True, trace: bool = False):
    """current_q: length-5 sequence, radians, sim convention (ARM_JOINT_NAMES
    order). target_delta_xyz_m: length-3 (dx, dy, dz), meters, base_link
    frame, relative to the CURRENT (pre-move) position.

    Iterates: at each substep, recompute the Jacobian at the CURRENT
    (updated) joint angles, solve for the step toward whatever position
    error REMAINS (not the original full delta), clamp that step to
    MAX_STEP_RAD per joint and to each joint's own limits, and repeat until
    the position error is under POS_TOL_M or improvement plateaus.

    Returns (new_q, final_err_m, substeps_used).
    """
    q = np.asarray(current_q, dtype=np.float64).copy()
    delta = np.asarray(target_delta_xyz_m, dtype=np.float64)
    start_pos = forward_kinematics(q)[:3, 3]
    target_pos = start_pos + delta

    err_window = []
    final_err_m = float("inf")
    substeps_used = 0

    for sub in range(MAX_SUBSTEPS):
        cur_pos = forward_kinematics(q)[:3, 3]
        remaining = target_pos - cur_pos
        final_err_m = float(np.linalg.norm(remaining))
        substeps_used = sub
        if trace:
            print(f"[IK]   substep {sub}: err={final_err_m*100:.3f}cm  q(deg)="
                  f"{np.round(np.degrees(q), 2).tolist()}")
        if final_err_m <= POS_TOL_M:
            break

        err_window.append(final_err_m)
        if len(err_window) > PLATEAU_WINDOW:
            err_window.pop(0)
            if (err_window[0] - err_window[-1]) < PLATEAU_EPS_M:
                if trace:
                    print(f"[IK]   plateaued after {sub} substep(s) at err={final_err_m*100:.3f}cm")
                break

        dq = _one_dls_step(q, remaining, damping=damping)
        dq = np.clip(dq, -MAX_STEP_RAD, MAX_STEP_RAD)
        q = q + dq
        if clamp_to_limits:
            for i, name in enumerate(ARM_JOINT_NAMES):
                lo, hi = JOINT_LIMITS_RAD[name]
                q[i] = float(np.clip(q[i], lo, hi))

    return q, final_err_m, substeps_used


def _self_test():
    rng = np.random.default_rng(1)
    print("[IK-SELF-TEST] pure math, no hardware -- iterative solve, random small-delta reach tests:")
    worst_err_cm = 0.0
    for trial in range(10):
        q0 = np.array([
            rng.uniform(*JOINT_LIMITS_RAD["shoulder_pan"]) * 0.6,
            rng.uniform(*JOINT_LIMITS_RAD["shoulder_lift"]) * 0.6,
            rng.uniform(*JOINT_LIMITS_RAD["elbow_flex"]) * 0.6,
            rng.uniform(*JOINT_LIMITS_RAD["wrist_flex"]) * 0.6,
            rng.uniform(*JOINT_LIMITS_RAD["wrist_roll"]) * 0.6,
        ])
        delta = rng.uniform(-0.03, 0.03, size=3)  # up to 3cm/axis -- a bit larger than a typical move_relative call
        q1, err_m, n_sub = solve_ik_delta(q0, delta)
        p0 = forward_kinematics(q0)[:3, 3]
        p1 = forward_kinematics(q1)[:3, 3]
        achieved = p1 - p0
        err_cm = float(np.linalg.norm(achieved - delta)) * 100
        worst_err_cm = max(worst_err_cm, err_cm)
        print(f"[IK-SELF-TEST]   trial {trial}: requested(cm)={np.round(delta*100,2).tolist()}  "
              f"achieved(cm)={np.round(achieved*100,2).tolist()}  error={err_cm:.4f}cm  "
              f"substeps={n_sub}")
    verdict = ("PASS -- sub-mm error even at 3cm-scale deltas" if worst_err_cm < 0.1 else
               "still higher than expected -- investigate before trusting this near real hardware")
    print(f"\n[IK-SELF-TEST] worst-case error across trials: {worst_err_cm:.4f}cm ({verdict})")


if __name__ == "__main__":
    _self_test()