import os
import numpy as np
import pandas as pd

real_root = os.path.expanduser(
    "~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_141938"
)
sim_root = os.path.expanduser(
    "~/.cache/huggingface/lerobot/Screener2/AnchoredCamera_20261028_sim"
)

real_df = pd.read_parquet(f"{real_root}/data/chunk-000/file-000.parquet")
sim_df  = pd.read_parquet(f"{sim_root}/data/chunk-000/file-000.parquet")

EPISODE = 8
real_ep = real_df[real_df["episode_index"] == EPISODE].sort_values("frame_index").reset_index(drop=True)
sim_ep  = sim_df[sim_df["episode_index"] == EPISODE].sort_values("frame_index").reset_index(drop=True)

SKIP = 30  # SKIP_FRAMES in record_sim_episodes.py
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]

# Corrected: the HF viewer's timestamp is plain decimal seconds, not seconds:frames.
# SIM 8:41 -> t=8.41s -> frame round(8.41*30) = 252
# REAL 9:41 -> t=9.41s -> frame round(9.41*30) = 282 = 252 + SKIP, consistent with the k<->k+30 pairing
# Independently confirmed: scan_ep8_motion.py found an "arm frozen, gripper active" window
# at SIM k=242..252 (t=8.07s..8.40s), which k=252 falls right at the end of.
K_CENTER = 252

for k in range(K_CENTER - 5, K_CENTER + 6):
    if k < 0 or k >= len(sim_ep) or (k + SKIP) >= len(real_ep):
        continue
    real_row = real_ep.iloc[k + SKIP]
    sim_row  = sim_ep.iloc[k]
    real_action = np.array(real_row["action"])
    sim_action  = np.array(sim_row["action"])
    real_state  = np.array(real_row["observation.state"])
    sim_state   = np.array(sim_row["observation.state"])
    match = np.allclose(real_action, sim_action, atol=1e-2)
    print(f"\n--- SIM k={k} (t={k/30:.2f}s)  <->  REAL row {k+SKIP} (t={(k+SKIP)/30:.2f}s) "
          f"  action_match={match} ---")
    for j, name in enumerate(JOINTS):
        print(f"  {name:16s}  action REAL/SIM = {real_action[j]:+7.2f} / {sim_action[j]:+7.2f}"
              f"   |   state REAL/SIM = {real_state[j]:+7.2f} / {sim_state[j]:+7.2f}")