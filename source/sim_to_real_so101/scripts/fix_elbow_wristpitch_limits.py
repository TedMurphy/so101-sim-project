"""fix_elbow_wristpitch_limits.py — Widen the Elbow and Wrist_Pitch joint
limits directly in the SO-101 USD asset, to match what lerobot_interface.py's
SO101_USD_MAPPING table has been promising all along.

Confirmed root cause (from print_sim_joint_limits.py + Isaac Lab's own
startup "Simulation Joint Information" table): the live articulation's
PhysX joint limits are:

    Elbow:        -100.00 deg  to   90.00 deg   (should be  -100 to 100)
    Wrist_Pitch:   -95.00 deg  to   95.00 deg   (should be  -100 to 100)

and so101.py's ArticulationCfg has no joint-limit override anywhere - these
numbers come straight from the USD asset at
sim_to_real_so101/assets/usd/SO-ARM101-USD.usd. USD's RevoluteJoint schema
stores physics:lowerLimit / physics:upperLimit in DEGREES, which lines up
exactly with the clean round numbers above (not radians - those would print
as something like 1.5708, not 90.0).

This script:
  1. Opens that USD stage (no Isaac Sim app launch needed - just the USD
     Python API, which the same ./isaaclab.sh -p interpreter provides).
  2. Finds every RevoluteJoint-like prim named "Elbow" or "Wrist_Pitch"
     anywhere in the composed stage and prints its CURRENT
     physics:lowerLimit / physics:upperLimit.
  3. By default (no --apply) it STOPS there - a dry run, so you can see
     exactly what it found before anything is written.
  4. With --apply, it makes a timestamped backup of the .usd file next to
     the original, sets Elbow's upperLimit to 100 and Wrist_Pitch's
     lowerLimit/upperLimit to -100/100, and saves the stage.

Usage:
    ./isaaclab.sh -p fix_elbow_wristpitch_limits.py              # dry run
    ./isaaclab.sh -p fix_elbow_wristpitch_limits.py --apply       # writes it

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
    "Elbow":       (None, 100.0),
    "Wrist_Pitch": (-100.0, 100.0),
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
        joint = UsdPhysics.RevoluteJoint(prim) if prim.IsA(UsdPhysics.RevoluteJoint) else UsdPhysics.RevoluteJointAPI(prim)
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
    print("[WARN] Didn't find any prim named Elbow/Wrist_Pitch with RevoluteJoint physics on it.")
    print("       Dumping every prim path containing 'Elbow' or 'Wrist_Pitch' instead, so we can see")
    print("       what's actually there and adjust the script:")
    for prim in stage.Traverse():
        if "Elbow" in prim.GetName() or "Wrist_Pitch" in prim.GetName():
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