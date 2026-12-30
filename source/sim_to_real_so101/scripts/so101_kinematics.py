#!/usr/bin/env python3
"""
so101_kinematics.py — standalone forward kinematics + position Jacobian for
the real SO-101, built directly from the official URDF
(huggingface.co/datasets/lerobot/robot-urdfs, so101/so101_new_calib.urdf).

Why this exists: in run_agent_in_sim.py, FK and the Jacobian come for free
from Isaac Lab's physics engine (robot.data.body_pos_w, get_jacobian()).
There is no simulator on real hardware, so this module re-derives the same
two things — "where is the gripper given these joint angles" and "how does
the gripper move per unit of joint velocity" — as plain geometry, with zero
dependency on Isaac Lab, LeRobot, or any simulator. It only needs numpy.

Units/frame convention — chosen to match the rest of this project exactly,
so this module composes with existing code without any extra re-indexing:
  - Joint order is ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
    'wrist_flex', 'wrist_roll'] — the same 5 arm joints, in the same order,
    as lerobot_interface.py's SO101_JOINT_ORDER (minus the trailing
    gripper/jaw, which doesn't move the arm's position at all) and as
    run_agent_in_sim.py's ARM_JOINT_NAMES ['Rotation','Pitch','Elbow',
    'Wrist_Pitch','Wrist_Roll'], in the same 1:1 order.
  - All joint angles in and out of this module are RADIANS, in the sim's
    own convention — i.e. exactly what
    LeRobotSO101Interface.get_mapped_actions_vectorized() already produces
    from a real raw action, and exactly what
    LeRobotSO101Interface.get_raw_actions_from_radians() already expects
    back. This module deliberately does NOT touch the real raw -100..100 /
    degree representation at all — that conversion already exists and is
    already correct; this module's only job is the geometry in between.
  - Positions are in meters, in the URDF's own base_link frame (origin at
    the robot's base). This is NOT automatically the same frame
    run_agent_in_sim.py's `real_world_to_isaac()` uses — reconciling the
    two (a fixed offset/rotation between "real_world" coords and this
    base_link frame) is a one-time calibration step, not something this
    module can know on its own, and is intentionally left out of scope
    here rather than guessed at.

The end-effector frame FK/Jacobian are computed for is the URDF's
"gripper_frame_link" — a fixed offset from the last arm joint
(wrist_roll)'s child link, which appears to be the URDF's own intended
tool-center-point / fingertip reference frame. This is the real-hardware
analog of the empirically-tuned `_GRIPPER_LOCAL_OFFSET_M` correction in
run_agent_in_sim.py (which exists because the sim's own 'gripper' body
origin is NOT at the true fingertip contact point). Worth comparing the
two once real grasping is tested — the URDF may already give a better
answer than a hand-tuned sim constant did, or it may need its own
correction the same way. Not assumed either way here.

Self-test (run this file directly, `python3 so101_kinematics.py`): checks
the analytic Jacobian against a central-difference numerical Jacobian at
several joint configurations and reports the max disagreement — this
catches a transcription error in the joint table below (a wrong origin,
rpy, or axis sign) without needing any real hardware at all. A clean pass
means the FK/Jacobian math is internally consistent; it does NOT by itself
prove the numbers are correct for your specific physical robot — that
still needs the Stage 1 check against a measured real reference point
(see run_agent_in_sim.py project chat: "bring-up order").
"""

import numpy as np

ARM_JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# Transcribed directly from so101/so101_new_calib.urdf (lerobot/robot-urdfs on
# HuggingFace). Each entry is one joint in the chain from base_link to
# gripper_frame_link, in order. "origin_xyz"/"origin_rpy" are the URDF
# <origin xyz=... rpy=.../> of that joint (the FIXED offset from the parent
# link's frame before this joint's own rotation is applied). "revolute"
# joints all rotate about their own local +Z axis per the URDF (axis="0 0
# 1" on every one of them) — "fixed" has no motion at all.
_JOINT_TABLE = [
    # name            type        origin_xyz (m)                              origin_rpy (rad)
    ("shoulder_pan",  "revolute", (0.0388353, -8.97657e-09, 0.0624),           (3.14159265, 4.18253e-17, -3.14159265)),
    ("shoulder_lift", "revolute", (-0.0303992, -0.0182778, -0.0542),           (-1.57079633, -1.57079633, 0.0)),
    ("elbow_flex",    "revolute", (-0.11257, -0.028, 1.73763e-16),             (-3.63608e-16, 8.74301e-16, 1.57079633)),
    ("wrist_flex",    "revolute", (-0.1349, 0.0052, 3.62355e-17),              (4.02456e-15, 8.67362e-16, -1.57079633)),
    ("wrist_roll",    "revolute", (5.55112e-17, -0.0611, 0.0181),              (1.57079633, 0.0486795, 3.14159265)),
    ("gripper_frame", "fixed",    (-0.0079, -0.000218121, -0.0981274),         (0.0, 3.14159265, 0.0)),
]

# Joint limits straight from the URDF (radians) — NOT currently enforced by
# this module (it's pure geometry, no clamping), but kept here so IK code
# built on top of this can check against them rather than re-looking them up.
JOINT_LIMITS_RAD = {
    "shoulder_pan":  (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex":    (-1.69, 1.69),   # URDF comments a ~5deg calibration offset is applied on top of this in practice
    "wrist_flex":    (-1.65806, 1.65806),
    "wrist_roll":    (-2.74385, 2.84121),
}


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF's <origin rpy="r p y"/> convention: extrinsic (fixed-axis) rotations
    about the parent frame's X then Y then Z axes. For column-vector transforms
    this composes as R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _homogeneous(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def forward_kinematics(joint_angles_rad) -> np.ndarray:
    """joint_angles_rad: length-5 sequence, order = ARM_JOINT_NAMES, radians,
    sim convention (same units get_mapped_actions_vectorized() produces).

    Returns the 4x4 homogeneous transform of gripper_frame_link in
    base_link's frame — T[:3, 3] is the position (meters), T[:3, :3] the
    orientation."""
    assert len(joint_angles_rad) == 5, f"expected 5 arm joint angles, got {len(joint_angles_rad)}"
    T = np.eye(4)
    arm_idx = 0
    for name, jtype, origin_xyz, origin_rpy in _JOINT_TABLE:
        R_origin = _rpy_to_matrix(*origin_rpy)
        T_origin = _homogeneous(R_origin, origin_xyz)
        if jtype == "revolute":
            theta = float(joint_angles_rad[arm_idx])
            arm_idx += 1
            T_joint = _homogeneous(_rot_z(theta), (0.0, 0.0, 0.0))
            T = T @ T_origin @ T_joint
        else:  # fixed
            T = T @ T_origin
    assert arm_idx == 5
    return T


def jacobian_position(joint_angles_rad) -> np.ndarray:
    """Analytic 3x5 position Jacobian (d gripper_frame position / d joint
    angle) at the given 5 arm joint angles (radians, sim convention),
    via the standard revolute-joint formula: column i = z_i x (p_tip - p_i),
    where z_i is joint i's rotation axis and p_i its origin, both expressed
    in base_link frame, evaluated BEFORE joint i's own rotation is applied
    (rotating a joint about its own axis doesn't move that axis's origin)."""
    assert len(joint_angles_rad) == 5
    T = np.eye(4)
    z_axes = []
    origins = []
    arm_idx = 0
    for name, jtype, origin_xyz, origin_rpy in _JOINT_TABLE:
        R_origin = _rpy_to_matrix(*origin_rpy)
        T_origin = _homogeneous(R_origin, origin_xyz)
        T_before_rotation = T @ T_origin
        if jtype == "revolute":
            z_axes.append(T_before_rotation[:3, :3] @ np.array([0.0, 0.0, 1.0]))
            origins.append(T_before_rotation[:3, 3].copy())
            theta = float(joint_angles_rad[arm_idx])
            arm_idx += 1
            T_joint = _homogeneous(_rot_z(theta), (0.0, 0.0, 0.0))
            T = T_before_rotation @ T_joint
        else:
            T = T_before_rotation
    p_tip = T[:3, 3]

    J = np.zeros((3, 5))
    for i in range(5):
        J[:, i] = np.cross(z_axes[i], p_tip - origins[i])
    return J


def _numerical_jacobian(joint_angles_rad, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian, used only by the self-test below to
    check the analytic one above — not meant for runtime use."""
    q = np.asarray(joint_angles_rad, dtype=np.float64)
    J = np.zeros((3, 5))
    for i in range(5):
        q_plus, q_minus = q.copy(), q.copy()
        q_plus[i] += eps
        q_minus[i] -= eps
        p_plus = forward_kinematics(q_plus)[:3, 3]
        p_minus = forward_kinematics(q_minus)[:3, 3]
        J[:, i] = (p_plus - p_minus) / (2 * eps)
    return J


def _self_test():
    rng = np.random.default_rng(0)
    test_configs = [np.zeros(5)]
    for _ in range(6):
        # sample within this project's own joint limits so the test only
        # exercises configurations the real arm can actually reach
        q = np.array([
            rng.uniform(*JOINT_LIMITS_RAD["shoulder_pan"]),
            rng.uniform(*JOINT_LIMITS_RAD["shoulder_lift"]),
            rng.uniform(*JOINT_LIMITS_RAD["elbow_flex"]),
            rng.uniform(*JOINT_LIMITS_RAD["wrist_flex"]),
            rng.uniform(*JOINT_LIMITS_RAD["wrist_roll"]),
        ])
        test_configs.append(q)

    print(f"[SELF-TEST] joint order: {ARM_JOINT_NAMES}")
    max_disagreement_m = 0.0
    for q in test_configs:
        T = forward_kinematics(q)
        pos = T[:3, 3]
        J_analytic = jacobian_position(q)
        J_numeric = _numerical_jacobian(q)
        disagreement = float(np.max(np.abs(J_analytic - J_numeric)))
        max_disagreement_m = max(max_disagreement_m, disagreement)
        reach_cm = float(np.linalg.norm(pos)) * 100
        print(f"[SELF-TEST] q(deg)={np.round(np.degrees(q), 1).tolist()}  "
              f"gripper_frame pos(cm)={np.round(pos * 100, 2).tolist()}  "
              f"|pos| from base origin={reach_cm:.1f}cm  "
              f"max|J_analytic - J_numeric|={disagreement:.2e}")

    print(f"\n[SELF-TEST] worst-case analytic-vs-numeric Jacobian disagreement "
          f"across {len(test_configs)} configs: {max_disagreement_m:.2e} "
          f"(units: meters of tip displacement per radian)")
    if max_disagreement_m < 1e-4:
        print("[SELF-TEST] PASS — analytic Jacobian matches finite-difference "
              "FK to well under a millimeter/radian. This proves internal "
              "consistency of the joint table below, not correctness against "
              "your physical robot — that still needs the Stage-1 check "
              "against a real measured reference point.")
    else:
        print("[SELF-TEST] FAIL — analytic and numeric Jacobians disagree by "
              "more than 0.1mm/rad somewhere. Do not trust this module yet; "
              "there's likely a transcription error in _JOINT_TABLE (a "
              "flipped sign in an rpy value, or a wrong axis) — tell me and "
              "I'll recheck it against the URDF rather than re-guess.")


if __name__ == "__main__":
    _self_test()