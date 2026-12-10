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

# TEMP DIAGNOSTIC — print exactly which Cup.usd this specific process run is
# about to reference, and its hash, so there is zero doubt about whether a
# stale cached module/path is in play. Remove once the render bug is found.
import hashlib as _hashlib
_cup_path = f"{assets_path}/usd/Cup.usd"
try:
    with open(_cup_path, "rb") as _f:
        _cup_hash = _hashlib.sha256(_f.read()).hexdigest()
    print(f"[DIAG] Target will reference: {_cup_path}")
    print(f"[DIAG] Target Cup.usd sha256: {_cup_hash}")
except Exception as _e:
    print(f"[DIAG] Could not hash {_cup_path}: {_e}")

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

TABLE_Z = 0.035  # table surface Z for object spawning

CYLINDER_HEIGHT = 0.06
TARGET_HEIGHT = 0.050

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

# ── Lighting ───────────────────────────────────────────────────────────────
# History: started with a single DomeLightCfg (uniform, no position/direction
# -> can't reproduce a real positioned lamp's shading). Tried a SphereLightCfg,
# then a CylinderLightCfg stand-in for "a long rectangular florescent light up
# on the ceiling" (Isaac Lab has no RectLightCfg). Both struggled to beat the
# dome's ambient fill and still produced a bright-top/dark-sides look opposite
# of the real cylinder (bright edges/dark top) no matter how far off-vertical
# they were pushed.
#
# Turning point: Ted tuned lighting live in the Isaac Sim GUI (editing
# Cylinder.usd directly) and found that a DistantLightCfg -- a true
# directional "sun" light, no position, only an angle -- tilted to roughly
# -75 degrees off straight-down (i.e. a steep, grazing angle, not overhead)
# at intensity=20000, exposure=9 reproduces the real cylinder's dark-top /
# bright-edge look. That's consistent with what a near-overhead light can
# never do: a light coming in at a shallow/grazing angle lights up the curved
# rim (as seen from the overhead camera) while the flat top catches it more
# obliquely, instead of the reverse.
#
# Below: ONE DistantLightCfg, same 20000/9 values Ted validated in the GUI,
# oriented via scipy's as_quat() (XYZW) for a -75 degree tilt about local X,
# matching the GUI "Orient X=-75, Y=0, Z=0" screenshot. (First attempt used
# euler_angles_to_quat()'s WXYZ output here and it was misread as XYZW by
# whatever spawns this light -- see the bug note by OVERHEAD_LAMP_ROT below.)
# A DistantLight has no real position (it's an infinite/directional source),
# so OVERHEAD_LAMP_POS below is cosmetic only -- only `rot` has optical
# effect. Per Ted's explicit instruction, shadows are left ON for now (no
# shadowLink/includeRoot changes yet) specifically so the cast shadow stays
# visible in real_sim_comparison.py output -- that shadow's direction is what
# tells you whether this orientation is actually landing "behind the robot"
# (negative Y, per this project's Isaac-Y=0-at-robot-edge convention) or
# needs to be flipped/adjusted. Once position reads correctly, next steps are
# (a) decide if a second DistantLight is needed, (b) disable the shadowLink
# per the GUI's Shadow Link -> Include Root checkbox, done in code via
# `Usd.CollectionAPI.Get(prim, "shadowLink").GetIncludeRootAttr().Set(False)`
# on the spawned prim.
DOME_LIGHT_INTENSITY = 800.0   # unchanged from the last diagnostic pass -- revisit once the
                               # DistantLight's position/angle is confirmed correct

OVERHEAD_LAMP_POS       = (CAMERA_X, -0.90, 2.2)   # cosmetic only for a DistantLight -- see note above

# BUG FOUND (2026-12-02): euler_angles_to_quat() returns WXYZ (Isaac Lab's
# documented convention), but whatever actually spawns this light reads the
# array as XYZW instead -- so the WXYZ array got misread as XYZW, producing
# a bogus rotation. Confirmed by checking the live prim's Orient field in the
# Isaac Sim GUI after spawning: it showed X=180, Y=0, Z=75 instead of the
# intended X=-75, Y=0, Z=0 -- a 180-degree-flip-plus-75-degree-twist, nowhere
# close to a clean -75 about X, which explains why cranking Intensity/Exposure
# live in the GUI produced no visible change (the light was barely grazing
# the scene, not pointed at it).
#
# Fix: build the quaternion directly in XYZW via scipy's native as_quat(),
# matching this file's OTHER working rotations (mat, camera) instead of going
# through euler_angles_to_quat()'s WXYZ conversion.
#
# Confirmed with -75 about X working, Ted reported two things to fix:
#   1. The light was shining from IN FRONT of the robot, not behind. Working
#      out the geometry: with no other rotation, tilting by angle theta about
#      local X sends the default straight-down beam direction (0,0,-1) to
#      (0, -sin(theta), -cos(theta)) -- at theta=-75 that's mostly +Y travel,
#      meaning the light source itself sits on the +Y side. This project's
#      convention is Y=0 at the robot/near edge and increasing Y further INTO
#      the workspace -- so +Y is the far/front side, exactly the "wrong side"
#      Ted flagged. Flipping the sign (positive angle instead of negative)
#      flips which side the source sits on, putting it behind the robot
#      (-Y) instead.
#   2. -75 is close to 90 (fully horizontal/grazing) -- Ted wants it higher
#      /less horizontal. Reducing the magnitude moves it back toward
#      straight-down (more overhead) while keeping enough tilt to preserve
#      the rim-brightening effect that fixed the original top/sides problem.
# +55 (instead of -75) addresses both: positive sign -> behind the robot,
# smaller magnitude -> noticeably less horizontal. This is a starting guess
# for the new angle, not a measurement -- confirm by eye and adjust the "55"
# up (steeper/more horizontal, stronger rim effect) or down (more overhead)
# from there.
OVERHEAD_LAMP_ROT       = _R.from_euler('XYZ', [55, 0, 0], degrees=True).as_quat()  # XYZW -- +55 deg
                                                                                     # tilt about local X
OVERHEAD_LAMP_INTENSITY = 2000.0    # was 20000.0 -- brought down per Ted's request
OVERHEAD_LAMP_EXPOSURE  = 0.0        # was 9.0 -- exposure multiplies intensity by 2^exposure, so 9 meant
                                      # an extra x512 on top of intensity (2000 x 512 = 1,024,000), which
                                      # washed everything out to white. 0.0 -> 2^0=1 -> no extra multiplier,
                                      # just the raw 2000 intensity value. The old 9 was tuned together with
                                      # the earlier intensity=20000 and the broken (wrong-direction) rotation;
                                      # neither of those apply anymore, so it no longer makes sense to keep.


@configclass
class CylinderToTargetSceneCfg(LerobotSo101BaseSceneCfg):

    ground_plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(color=(0.25, 0.25, 0.25)),
    )
    dome_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=DOME_LIGHT_INTENSITY, color=(1.0, 1.0, 1.0)),
    )

    overhead_lamp = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/OverheadLamp",
        spawn=sim_utils.DistantLightCfg(
            intensity=OVERHEAD_LAMP_INTENSITY,
            exposure=OVERHEAD_LAMP_EXPOSURE,
            color=(1.0, 1.0, 1.0),
            # Shadows intentionally left ON (default) -- Ted wants the cast
            # shadow visible in real_sim_comparison.py output to confirm this
            # orientation is actually landing "behind the robot" correctly,
            # before anyone touches shadowLink/includeRoot to turn it off.
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=OVERHEAD_LAMP_POS,   # cosmetic only for a DistantLight
            rot=OVERHEAD_LAMP_ROT,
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
            # Cup.usd replaces the old flat TargetCircle.usd disc with an
            # actual hollow cup mesh (open top, visible rim + interior) —
            # see make_cup.py for how it was generated. It's already
            # authored at real-world size (9cm outer dia x 5cm tall, in
            # meters) so, unlike TargetCircle.usd, it needs NO scale hack:
            # the old scale=(1.0, 1.0, 50.0) here was only ever compensating
            # for TargetCircle.usd's degenerate flat geometry.
            usd_path=f"{assets_path}/usd/Cup.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.001),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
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

    reset_target_position = EventTerm(
        func=reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-ZONE_HALF_SIZE, ZONE_HALF_SIZE), "y": (-ZONE_HALF_SIZE, ZONE_HALF_SIZE)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("target"),
        },
    )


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
        # the cloner, and the clone/instancing path is the prime suspect for
        # why only the FIRST mesh of a multi-mesh referenced asset (Cup.usd's
        # Exterior+Top) renders once spawned into the live scene — confirmed
        # the raw Cup.usd file itself renders both meshes perfectly when
        # opened directly in Isaac Sim, outside Isaac Lab's env/scene setup.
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