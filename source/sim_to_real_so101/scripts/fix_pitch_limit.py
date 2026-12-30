"""fix_pitch_limit.py — Widen the Pitch (shoulder) joint's LOWER limit
directly in the SO-101 USD asset, the same way fix_elbow_wristpitch_limits.py
already did for Elbow and Wrist_Pitch.

Confirmed root cause (scan_real_joint_ranges.py, scanning all 15 episodes /
8459 frames of Screener2/AllWhiteRobot_Sim): Pitch's real recorded range is
-106.02 deg (episode 2) to 60.75 deg (episode 3), but this sim's current
USD joint limit for Pitch is -100.00 deg to 100.00 deg. Only the LOWER
bound is a problem - every episode's "centered, at rest, horizontal
gripper" starting pose needs Pitch at roughly -103 to -106 deg, which gets
silently clamped to -100 deg every single time this sim replays the real
recorded warm-up actions (see run_agent_in_sim.py's [WARMUP-CLIP]
diagnostic). That one stuck joint is what was causing the constant
near-singular manipulability readings and the gripper drifting toward
vertical instead of the horizontal orientation used throughout this
project's real teleop/policy work - NOT an IK/orientation-math bug.

The upper bound (currently +100 deg) is untouched: the real data's max
observed Pitch value across the whole dataset is only +60.75 deg, nowhere
close to that limit.

New lower limit chosen: -110 deg (matching the +/-110 deg already used for
the Rotation joint on this same robot), giving about 4 deg of margin beyond
the worst case actually observed (-106.02 deg) without inventing an
arbitrary number.

Usage:
    ./isaaclab.sh -p fix_pitch_limit.py              # dry run
    ./isaaclab.sh -p fix_pitch_limit.py --apply       # writes it

Close Isaac Sim / make sure nothing else has this USD file open before
running with --apply, to avoid a file-lock conflict.
"""

import argparse
import os
import shutil
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--usd-path", type=str, default=None,
                     help="Override the USD path (defaults to the SO-ARM101 asset path from so101.py)")
parser.add_argument("--new-lower", type=float, default=-110.0,
                     help="New lower limit for Pitch, in degrees (default -110.0)")
parser.add_argument("--apply", action="store_true",
                     help="Actually write the fix (default is dry-run / report only)")
args = parser.parse_args()

DEFAULT_USD = os.path.expanduser(
    "~/so101-sim-project/source/sim_to_real_so101/assets/usd/SO-ARM101-USD.usd"
)
usd_path = args.usd_path or DEFAULT_USD

if not os.path.exists(usd_path):
    print(f"[ERROR] USD file not found at: {usd_path}")
    print("        Pass the correct path with --usd-path /full/path/to/SO-ARM101-USD.usd")
    sys.exit(1)

from pxr import Usd, UsdPhysics  # noqa: E402  (needs the Kit/USD python env - run via ./isaaclab.sh -p)

TARGETS = {
    # prim name : (new_lower_or_None, new_upper_or_None)
    "Pitch": (args.new_lower, None),
}

print(f"[INFO] Opening stage: {usd_path}\n")
stage = Usd.Stage.Open(usd_path)
if stage is None:
    print("[ERROR] Usd.Stage.Open returned None - couldn't open this file.")
    sys.exit(1)

found = {}
for prim in stage.Traverse():
    name = prim.GetName()
    if name not in TARGETS:
        continue
    is_revolute_joint = prim.IsA(UsdPhysics.RevoluteJoint) or prim.HasAPI(UsdPhysics.RevoluteJointAPI)
    if is_revolute_joint:
        lower_attr = prim.GetAttribute("physics:lowerLimit")
        upper_attr = prim.GetAttribute("physics:upperLimit")
        lower_val = lower_attr.Get() if lower_attr and lower_attr.IsValid() else None
        upper_val = upper_attr.Get() if upper_attr and upper_attr.IsValid() else None
        found[name] = {
            "prim_path": str(prim.GetPath()),
            "lower": lower_val,
            "upper": upper_val,
            "lower_attr": lower_attr,
            "upper_attr": upper_attr,
        }

if not found:
    print("[WARN] Didn't find any prim named Pitch with RevoluteJoint physics on it.")
    print("       Dumping every prim path containing 'Pitch' instead, so we can see")
    print("       what's actually there and adjust the script:")
    for prim in stage.Traverse():
        if "Pitch" in prim.GetName():
            print(f"    {prim.GetPath()}   type={prim.GetTypeName()}   applied_schemas={prim.GetAppliedSchemas()}")
    sys.exit(1)

print(f"{'joint':14s}  {'prim path':45s}  {'current lower':>14s}  {'current upper':>14s}  {'-> new lower':>12s}  {'-> new upper':>12s}")
for name, info in found.items():
    new_lower, new_upper = TARGETS[name]
    nl_str = f"{new_lower:.1f}" if new_lower is not None else "(unchanged)"
    nu_str = f"{new_upper:.1f}" if new_upper is not None else "(unchanged)"
    print(f"{name:14s}  {info['prim_path']:45s}  {str(info['lower']):>14s}  {str(info['upper']):>14s}  {nl_str:>12s}  {nu_str:>12s}")

if not args.apply:
    print("\n[DRY RUN] Nothing was written. Re-run with --apply to make the change above.")
    sys.exit(0)

backup_path = f"{usd_path}.bak_{time.strftime('%Y%m%d_%H%M%S')}"
shutil.copy2(usd_path, backup_path)
print(f"\n[INFO] Backed up original to: {backup_path}")

for name, info in found.items():
    new_lower, new_upper = TARGETS[name]
    if new_lower is not None and info["lower_attr"] and info["lower_attr"].IsValid():
        info["lower_attr"].Set(new_lower)
        print(f"[SET] {name}: lowerLimit -> {new_lower}")
    if new_upper is not None and info["upper_attr"] and info["upper_attr"].IsValid():
        info["upper_attr"].Set(new_upper)
        print(f"[SET] {name}: upperLimit -> {new_upper}")

stage.GetRootLayer().Save()
print(f"\n[DONE] Saved changes to: {usd_path}")
print("       Re-run ./isaaclab.sh -p print_sim_joint_limits.py to confirm the new limits took effect.")