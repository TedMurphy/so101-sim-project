#!/usr/bin/env python3
"""
Probe which lerobot-internal imports used by lerobot_interface.py /
run_policy_in_sim.py still resolve against the currently installed lerobot
package, after the v0.4.2 -> v0.5.2 jump.

Run with the SAME python that will actually run the target script -
no Isaac Sim app launch needed, this just imports the package directly:

    /home/ted/IsaacLab/_isaac_sim/python.sh check_lerobot_imports.py

Each entry is an import statement copied verbatim from the two project
files. We try each in isolation and report OK or the exact error, so we
see the whole picture in one pass instead of one crash at a time.
"""

CHECKS = [
    ("SO101LeaderConfig (old path)", "from lerobot.teleoperators.so101_leader import SO101LeaderConfig"),
    ("SO101FollowerConfig (old path)", "from lerobot.robots.so101_follower import SO101FollowerConfig"),
    ("OpenCVCameraConfig", "from lerobot.cameras.opencv import OpenCVCameraConfig"),
    ("PreTrainedConfig", "from lerobot.configs.policies import PreTrainedConfig"),
    ("make_policy/make_pre_post_processors", "from lerobot.policies.factory import make_policy, make_pre_post_processors"),
    ("make_robot_from_config", "from lerobot.robots import make_robot_from_config"),
    ("make_default_processors", "from lerobot.processor import make_default_processors"),
    ("datasets.pipeline_features (module)", "import lerobot.datasets.pipeline_features as m"),
    ("build_dataset_frame/combine_feature_dicts", "from lerobot.datasets.utils import build_dataset_frame, combine_feature_dicts"),
    ("OBS_STR", "from lerobot.utils.constants import OBS_STR"),
    ("predict_action", "from lerobot.utils.control_utils import predict_action"),
    ("get_safe_torch_device", "from lerobot.utils.utils import get_safe_torch_device"),
    ("make_robot_action", "from lerobot.policies.utils import make_robot_action"),
    ("init_rerun/log_rerun_data", "from lerobot.utils.visualization_utils import init_rerun, log_rerun_data"),
]

# Candidate NEW locations for the two renamed SO-101 config classes, so we
# find the right replacement name(s) in the same run instead of a follow-up.
PROBES = [
    "import lerobot.teleoperators.so_leader.config_so_leader as m; print(sorted(n for n in dir(m) if not n.startswith('_')))",
    "import lerobot.teleoperators.so_leader.so_leader as m; print(sorted(n for n in dir(m) if not n.startswith('_')))",
    "import lerobot.teleoperators.so_leader as m; print(sorted(n for n in dir(m) if not n.startswith('_')))",
    "import lerobot.robots.so_follower.config_so_follower as m; print(sorted(n for n in dir(m) if not n.startswith('_')))",
    "import lerobot.robots.so_follower.so_follower as m; print(sorted(n for n in dir(m) if not n.startswith('_')))",
    "import lerobot.robots.so_follower as m; print(sorted(n for n in dir(m) if not n.startswith('_')))",
]

print(f"{'STATUS':<6} CHECK")
print("-" * 70)
failures = []
for desc, stmt in CHECKS:
    try:
        exec(stmt, {})
        print(f"{'OK':<6} {desc}")
    except Exception as e:
        print(f"{'FAIL':<6} {desc}  ->  {type(e).__name__}: {e}")
        failures.append((desc, stmt, e))

print()
print(f"{len(failures)} of {len(CHECKS)} imports broke under the new lerobot version.")

print()
print("=" * 70)
print("Contents of the new so_leader / so_follower modules (for renaming):")
print("=" * 70)
for stmt in PROBES:
    print(f"\n>>> {stmt}")
    try:
        exec(stmt, {})
    except Exception as e:
        print(f"    {type(e).__name__}: {e}")