# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import numpy as np
from scipy.spatial.transform import Rotation as _R

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.sensors import TiledCameraCfg
def euler_angles_to_quat(euler_angles, degrees=False, extrinsic=False):
    """Scipy drop-in for isaacsim.core.utils.rotations.euler_angles_to_quat."""
    import numpy as _np
    angles = _np.radians(euler_angles) if degrees else _np.asarray(euler_angles, dtype=float)
    order = 'xyz' if extrinsic else 'XYZ'   # uppercase = intrinsic in scipy
    q = _R.from_euler(order, angles).as_quat()   # returns [x, y, z, w]
    return _np.array([q[3], q[0], q[1], q[2]])   # convert to [w, x, y, z]
from isaaclab.envs.mdp import reset_root_state_uniform, reset_joints_by_offset, image

from sim_to_real_so101 import assets

from .so101_env_cfg import (
    LerobotSo101BaseSceneCfg,
    ObservationsCfg,
    SO101TeleopEnvCfg,
)

assets_path = os.path.dirname(os.path.abspath(assets.__file__))

CAMERA_HEIGHT_ABOVE_TABLE = 0.53     # was 0.538
CAMERA_Y= 0.37     # distance from back to front (was 0.40)
CAMERA_X= -0.005     # distance from middle (was -0.01)
CAMERA_FOV_DEG = 67.0   # was 69.0
CAMERA_APERTURE_MM = 28.0
CAMERA_FOCAL_LENGTH_MM = CAMERA_APERTURE_MM / (2 * np.tan(np.deg2rad(CAMERA_FOV_DEG / 2)))

# ── Camera tilt controls ──────────────────────────────────────────────────────
#   Both values are INCREMENTAL degrees added on top of the baseline quaternion.
#   At 0 / 0 the image is identical to the original working camera view.
#
#   TILT_X_DEG : forward/back pitch — positive tilts camera top toward robot
#                increases the bottom-to-top size ratio; negative reverses it
#   TILT_Y_DEG : left/right roll   — positive tilts mat clockwise in image
#
#   Start at 0, 0 to confirm you get the original image, then nudge from there.
TILT_X_DEG = -1.5   # was 2.0 (was -4.0)
TILT_Y_DEG = 0.0   # was -1.0

# BEFORE (broken):
#_BASE_ROT_XYZW = np.array([0.0273, 0.0693, 0.9971, 0.0156])
# Straight down — pure Rz(180°), no pitch or roll
_BASE_ROT_XYZW = np.array([0.0, 0.0, 1.0, 0.0])  # same Rz(180°), but now interpreted in world frame

# AFTER (working):
#_BASE_ROT_XYZW = np.array([0.0273, 0.0693, 0.9971, 0.0156])

def _cam_rot(tilt_x_deg, tilt_y_deg):
    """Apply incremental X/Y tilt on top of the baseline quaternion."""
    r_base  = _R.from_quat(_BASE_ROT_XYZW)
    r_delta = _R.from_euler('XY', [tilt_x_deg, tilt_y_deg], degrees=True)
    r_total = r_delta * r_base   # intrinsic: delta applied in base frame
    q = r_total.as_quat()        # scipy → [x, y, z, w]
    return np.array([q[0], q[1], q[2], q[3]])
# ─────────────────────────────────────────────────────────────────────────────

# ── Side light (directional) ──────────────────────────────────────────────────
# Added 2026-12-04, per Ted: "running the REAL policy in SIM just barely misses
# the green cylinder... I think it is because of the light sides (in REAL
# dataset) vs dark sides (when running in SIM)." The pure overhead DomeLightCfg
# below lights the cylinder almost uniformly from every direction (ambient-
# only), so the only thing making the cylinder's "sides" (its near-silhouette
# edges, as seen by the straight-down overhead camera) read brighter than its
# "top" was ambient occlusion / Fresnel grazing reflectance off the cylinder's
# visual_material (see the roughness comment below) — not nearly as strong an
# effect as genuine raking light from one side, which is presumably how the
# REAL capture rig was actually lit. Since the ACT policy is trained on REAL
# footage where the cylinder's sides read noticeably lighter, under the old
# SIM lighting it's reaching for where that brighter edge "should" be and
# slightly overshooting/undershooting the duller SIM cylinder — matching the
# "just barely misses" symptom.
#
# DistantLightCfg == a directional "sun" light (parallel rays, no falloff with
# distance) — the simplest way to add one dominant off-axis light source.
#
# UPDATE 2026-12-04: rather than hand-tuning azimuth/elevation from scratch,
# Ted dragged the raw Cylinder.usd + a ground plane into a FRESH Isaac Sim
# stage (no env config involved at all) and got exactly the look we want —
# top darker, sides lighter — for free, from Isaac Sim's own auto-created
# /Environment/defaultLight. Its Property panel confirmed it's a DistantLight
# with:
#   Orient (xformOp, Euler XYZ, degrees) = (0.0, 45.0, 90.0)
#   Intensity = 3000.0      Exposure = 1.5      Angle = 1.0
#   Normalize Power = on    Enable Color Temperature = off    Color = white
# So instead of guessing, this just reproduces THOSE exact values. Isaac
# Sim's Property-panel "Orient" is the same Euler-XYZ-degrees convention
# `euler_angles_to_quat()` above was already written to match (it's the scipy
# drop-in for isaacsim.core.utils.rotations.euler_angles_to_quat) — so
# SIDE_LIGHT_ROT_EULER_XYZ_DEG can be fed straight into it with no re-deriving
# of axes/signs.
#
# If this ever needs re-tuning (different real dataset, different rig), the
# fastest way is the same trick: drag the bare asset into a scratch Isaac Sim
# stage, eyeball/adjust the default light (or add a new one) until it looks
# right, then read these same four fields back out of the Property panel.
#
# UPDATE 2026-12-04 (again): Ted could see this light in the Isaac Sim
# perspective viewport but no shadow was showing up, and asked to flip it to
# come from the opposite side as a troubleshooting step. A USD DistantLight
# shines along its local -Z axis; with X=0 here, a vector already sitting
# exactly on the Z axis is invariant under the Z-component of this rotation
# (Rz(anything)·(0,0,-1) = (0,0,-1) always), so the Z=90 term above has NO
# effect on the actual ray direction — only the Y term (the downward tilt)
# does. That means negating Y (45 → -45) is exactly a 180° swing of the
# light around the vertical (world Z) axis: same downward tilt angle, but
# now arriving from the opposite horizontal side (was shining from the
# cylinder-zone (+X) side across toward the target/cup zone; now shines from
# the target/cup (-X) side back across toward the cylinder zone). If this
# doesn't bring the shadow into view either, the cause is probably not the
# light's direction at all (see the render-settings / shadow-toggle note
# further up) — flip it back to +45.0 once that's confirmed.
SIDE_LIGHT_ROT_EULER_XYZ_DEG = (0.0, -45.0, 90.0)
SIDE_LIGHT_INTENSITY = 2000.0
SIDE_LIGHT_EXPOSURE  = 1.5
SIDE_LIGHT_ANGLE_DEG  = 1.0
# ─────────────────────────────────────────────────────────────────────────────

TABLE_Z = 0.035  # table surface Z for object spawning

CYLINDER_HEIGHT = 0.06
TARGET_HEIGHT = 0.047  # real cup measured: 8.7cm dia x 4.7cm tall

# Object zone centres in Isaac Lab world frame (FK vs detection, 10 episodes).
ZONE_HALF_SIZE  = 0.040  # ±4 cm randomisation radius

CYLINDER_ZONE_CENTER = ( 0.220,  0.210, TABLE_Z + CYLINDER_HEIGHT / 2)  # green, left half
TARGET_ZONE_CENTER   = (-0.260,  0.175, 0.200)  # yellow, right half

overhead_camera = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/CameraOverhead",
    update_period=0.0,
    height=480,
    width=640,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        projection_type="pinhole",
        f_stop=100,
        focal_length=CAMERA_FOCAL_LENGTH_MM,   # ← was 21
        horizontal_aperture=CAMERA_APERTURE_MM,
        focus_distance=CAMERA_HEIGHT_ABOVE_TABLE,
    ),
    offset=TiledCameraCfg.OffsetCfg(
        #pos=(-0.035, 0.211, 0.61),   # Isaac coords: X=-world_X, Z=0.032+0.610
        pos=(CAMERA_X, CAMERA_Y, CAMERA_HEIGHT_ABOVE_TABLE),   # center camera over new mat depth and camera height
        rot=_cam_rot(TILT_X_DEG, TILT_Y_DEG),
        convention="world",    # was "opengl"
    ),
)


@configclass
class CylinderToTargetSceneCfg(LerobotSo101BaseSceneCfg):

    ground_plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(color=(0.25, 0.25, 0.25)),
    )
    dome_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=500.0, color=(1.0, 1.0, 1.0)),
    )
    # See the SIDE_LIGHT_* constants above for why this was added and where
    # these exact numbers came from — short version: the dome light alone
    # left the cylinder's sides too dark relative to the REAL dataset's
    # lighting, which was throwing off the ACT policy's aim; these values are
    # copied directly from Isaac Sim's own auto-created defaultLight, which
    # Ted confirmed (dragging the bare cylinder mesh into a scratch stage)
    # gives exactly the desired dark-top/light-sides look.
    side_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/SideLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=SIDE_LIGHT_INTENSITY,
            exposure=SIDE_LIGHT_EXPOSURE,
            color=(1.0, 1.0, 1.0),
            angle=SIDE_LIGHT_ANGLE_DEG,
            # Matches the reference light's "Normalize Power" = on.
            normalize=True,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            rot=euler_angles_to_quat(SIDE_LIGHT_ROT_EULER_XYZ_DEG, degrees=True),
        ),
    )

    mat = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Mat",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/mat.usda",
            scale=(1.0, 1.0, 1.0),   # real mat: 0.80 x 0.70
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.95), roughness=0.4),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            # Old (76cm × 42cm): centre = X=(-0.415+0.345)/2=-0.035, Y=(0+0.42)/2=0.21
            pos=(-0.035, 0.21, 0.032),
            # New (80cm × 70cm): Y centre = 0+0.70/2 = 0.35 — adjust this
            #pos=(-0.035, 0.35, 0.032),  # ← Y changes from 0.21 → 0.35
            rot=np.array([0.0, 0.0, 1.0, 0.0]),  # Rz(180 deg) XYZW: wide 76cm end near robot
        ),
    )

    camera_overhead = overhead_camera

    cylinder: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cylinder",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/Cylinder.usd",
            scale=(1.0, 1.0, 2.0),  # 3cm dia x 6cm tall
            # Material-only (no new/repositioned lights) attempt at the REAL
            # cylinder's dark-top/light-sides look, per Ted's request. The
            # mechanism is Fresnel reflectance: dielectric materials (metallic=0,
            # as this one already is) reflect more light at grazing viewing
            # angles than head-on, REGARDLESS of where any light is positioned.
            # Looking at the lying cylinder from directly overhead, the "top"
            # (ridge of the curve) is viewed near head-on, while the "sides"
            # (near the silhouette edges) are viewed at a steep grazing angle --
            # so a sufficiently glossy surface should show a brighter, whiter
            # highlight at the edges even under flat/ambient-only lighting,
            # while the top stays close to the plain diffuse color.
            #
            # diffuseColor copied EXACTLY from the live PreviewSurface Ted
            # checked in the GUI (R=0.02721, G=0.15172, B=0.04782) -- do not
            # touch this without re-checking the source, since any override
            # here replaces the whole material, not just roughness.
            # roughness dropped from the original 0.5 to 0.1 (glossier -> a
            # sharper, more visible grazing-angle highlight instead of one
            # blended into the diffuse shading). metallic left at 0.0 (already
            # the original value) so the highlight stays a neutral/whitish
            # color rather than tinted green -- matching the REAL cylinder's
            # sides reading as lighter AND less saturated, not just "brighter
            # green" (consistent with earlier HSV sampling: real side
            # Sat=171.3 vs real cap Sat=242.7).
            #
            # This is a starting guess for roughness, not a measurement --
            # check with real_sim_comparison.py and nudge lower (glossier,
            # stronger/sharper highlight) or higher (softer, more diffuse)
            # from here. Isaac Lab's PreviewSurfaceCfg likely exposes more
            # fields (metallic, ior, specular_color, clearcoat...) matching
            # UsdPreviewSurface -- only diffuse_color/roughness are used here
            # since those are the two already confirmed working (see the
            # `mat` asset above); verify exact field names before adding more.
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.02721, 0.15172, 0.04782),
                roughness=0.5,  # set from 0.02 to 0.5
                                 # was 0.1: sides got only a LITTLE lighter, top still brighter overall --
                                 # the top's brightness under pure dome lighting is coming mostly from
                                 # ambient occlusion (the highest point of a convex object on a flat
                                 # surface "sees" more of the sky hemisphere than the base/sides do,
                                 # independent of any specular/Fresnel effect), so 0.1 wasn't a strong
                                 # enough highlight to out-compete that baseline AO advantage. Pushing
                                 # much glossier to see if a stronger highlight can flip the ordering
                                 # outright -- if 0.02 still isn't enough, roughness alone (on a single
                                 # uniform material, no lights) may not be able to fully overcome AO, and
                                 # it may be worth reconsidering a small amount of directional/positioned
                                 # light alongside this rather than material-only.
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(CYLINDER_ZONE_CENTER[0], CYLINDER_ZONE_CENTER[1], CYLINDER_ZONE_CENTER[2])
        ),
    )

    target: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.UsdFileCfg(
            # StackerCup_2.usdc is the rebuilt cup mesh: in Blender, the old
            # two-level parent/child scale split (Stacking Cups 0.964/0.964/0.681
            # x Stacking Cup 12 1.006/1.006/1.044) was flattened via Clear
            # Parent Keep Transform, then baked into the raw mesh data via
            # Apply > Visual Geometry to Mesh (also baking the unapplied
            # Subsurf/Auto Smooth modifiers) followed by Apply > All
            # Transforms. The re-exported mesh is now already real-world sized
            # (0.087m dia x 0.047m tall) with Scale=(1,1,1), so no compensating
            # scale is needed here anymore. This export also genuinely renders
            # hollow (confirmed by opening the raw file directly in Isaac Sim
            # and orbiting it) — the old StackerCups.usdc rendered as a solid
            # cylinder with no cavity once spawned through Isaac Lab's
            # scene/env pipeline, which this replaces. Physics (Rigid Body +
            # Colliders Preset, Convex Decomposition approximation) was
            # re-applied directly on this file (not a scratch/reference
            # stage) after the geometry fix.
            usd_path=f"{assets_path}/usd/StackerCup_2.usdc",
            scale=(1.0, 1.0, 1.0),  # mesh is already real-world sized; see note above
            # kinematic_enabled=True added alongside the orientation fix: the
            # Target's position/orientation is ALWAYS fully overridden by
            # place_cup_at_coords()'s explicit pose writes every placement —
            # it's never meant to physically settle under gravity/contact.
            # As a plain dynamic body (gravity merely disabled), it was still
            # subject to collision response forces, and once the cup was
            # correctly right-side-up its THIN RIM EDGE became what touches
            # the ground via the SDF-mesh collider — a much less stable
            # contact case than the old flat-base-down contact, which let a
            # bad penetration estimate launch it into the air. Kinematic
            # bodies are immune to incoming forces/impulses entirely (they
            # only move via explicit writes, which write_root_link_pose_to_sim
            # fully supports), matching how `mat` above is already configured
            # for the same reason.
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.001),
            # True now that this is a real mesh, not a flat decal — lets PhysX
            # actually resolve contact with the gripper/cylinder instead of
            # passing through. Flip back to False if that turns out to cause
            # more placement trouble than it solves.
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=TARGET_ZONE_CENTER),
    )


@configclass
class CylinderToTargetEventCfg:

    reset_robot_position = EventTerm(
        func=reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"],
            ),
            "position_range": (0, 0),
            "velocity_range": (0, 0),
        },
    )

    reset_cylinder_position = EventTerm(
        func=reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-ZONE_HALF_SIZE, ZONE_HALF_SIZE), "y": (-ZONE_HALF_SIZE, ZONE_HALF_SIZE), "yaw": (-np.pi, np.pi)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cylinder"),
        },
    )

    # REMOVED 2026-12-04: this used to randomize the cup's pose on every
    # env.reset() via Isaac Lab's built-in reset_root_state_uniform(), same as
    # reset_cylinder_position above. But Target ("cup") is a KINEMATIC rigid
    # body (RigidBodyPropertiesCfg(kinematic_enabled=True) above), and
    # reset_root_state_uniform() unconditionally also writes a (here, zero,
    # since velocity_range={}) velocity to the body as part of its reset —
    # which PhysX refuses on a kinematic actor with "PxRigidDynamic::
    # setLinearVelocity/setAngularVelocity: Body must be non-kinematic!".
    # That's exactly the error pair Ted saw logged on every single
    # env.reset() (both the very first one in main(), BEFORE
    # place_cup_at_coords() is ever called, and every per-episode reset
    # after it) — not anything in place_cup_at_coords() itself (that was
    # already fixed separately by dropping ITS OWN velocity write).
    #
    # This event's pose randomization was already a complete no-op for every
    # driver script that uses this task (replay_episodes.py,
    # record_sim_episodes.py, run_policy_in_sim.py): every one of them calls
    # place_cup_at_coords() immediately after each reset, which unconditionally
    # overwrites the cup's position/orientation again anyway — so whatever
    # this event randomized it to was always about to be thrown away. Simplest
    # fix is to just not run it at all, rather than reimplement a kinematic-
    # safe version of reset_root_state_uniform for an event with no observable
    # effect. If some OTHER script ever uses this task WITHOUT an explicit
    # place_cup_at_coords()-style override and actually needs the cup's start
    # pose randomized by the EventManager itself, this will need to come back
    # as a custom event function that skips the velocity write for kinematic
    # bodies instead of deleting it outright.


@configclass
class CylinderToTargetObservationsCfg(ObservationsCfg):

    @configclass
    class VisualCfg(ObsGroup):
        rgb_overhead = ObsTerm(
            func=image,
            params={"sensor_cfg": SceneEntityCfg("camera_overhead"), "data_type": "rgb", "normalize": False},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    visual: VisualCfg = VisualCfg()


@configclass
class CylinderToTargetEnvCfg(SO101TeleopEnvCfg):

    scene: CylinderToTargetSceneCfg = CylinderToTargetSceneCfg()
    events: CylinderToTargetEventCfg = CylinderToTargetEventCfg()
    observations: CylinderToTargetObservationsCfg = CylinderToTargetObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # With num_envs=1 there is no memory/perf benefit to replicating via
        # the cloner. Also historically the safer setting: the clone/instancing
        # path was the prime suspect for a bug where only the FIRST mesh of a
        # multi-mesh referenced asset (the old Cup.usd's Exterior+Top) rendered
        # once spawned into the live scene, even though the raw file rendered
        # fine standalone in Isaac Sim. Current Cup/target assets are single-
        # mesh, but leaving this off since there's no cost to it at num_envs=1.
        self.scene.replicate_physics = False
        self.sim.render.enable_translucency = True
        self.sim.render.carb_settings = {
            "rtx.reflections.enabled": True,
            "rtx.translucency.reflectAtAllBounce": True,
            "rtx.translucency.sampleRoughness": True,
            "rtx.translucency.reflectionThroughputThreshold": 0.05,
            "rtx.translucency.maxRefractionBounces": 5,
            "rtx.raytracing.fractionalCutoutOpacity": True,
        }