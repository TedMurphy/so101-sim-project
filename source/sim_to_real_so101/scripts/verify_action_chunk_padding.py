#!/usr/bin/env python3
"""
verify_action_chunk_padding.py
================================
verify_lerobot_shuffled_boundaries.py proved LeRobotDataset returns the
EXACT correct single-frame IMAGE at every tested position (interior and
boundary) in AnchoredCamera_real_shuffled_control -- diff=0.000 everywhere.
Video-backend seek/decode is cleared as a cause of the shuffled dataset's
training failure.

What that check did NOT probe: ACT's ACTION target isn't single-frame, it's
a chunk_size=100 window of FUTURE actions. Episode lengths here (~350-550
frames) mean the last ~100 frames of every episode -- a meaningful fraction
of the whole episode -- query an action window that runs past the episode's
true end. LeRobotDataset is supposed to PAD that window (repeat the last
real action, mark the padded steps with an is-pad mask) rather than reading
into the next episode's rows in the flat data parquet.

This is one of the only remaining order-sensitive candidates precisely
because a padding bug produces individually-correct-looking rows -- each
row's OWN stored action is still exactly its own source value, which is why
verify_duplicate_integrity.py's and check_row_timestamp.py's per-row checks
never caught anything -- while still silently returning WRONG action
targets for near-boundary training queries, by pulling in whatever
physically comes next in storage. For REAL/SIM/rebuild_real_control, "next
in storage" is always the next episode of the SAME recording session
(similar enough to be low-impact even if leaked). For the shuffled dataset,
"next in storage" is a RANDOM, unrelated episode -- if this leaks, the
model would be trained, near the end of every single episode, on completely
incongruous action targets, which fits the observed arm-moves-to-a-fixed-
wrong-location symptom and the elevated train/l1_loss noise far better than
anything checked so far.

This script pulls, for the LAST real frame of every episode in
AnchoredCamera_real_shuffled_control, the FULL action chunk LeRobotDataset
actually returns at that query position, and checks each padded step
against two hypotheses:
  (a) CORRECT padding: the value equals this episode's own last real action
      (repeated).
  (b) LEAK: the value matches whatever is physically next in the flat data
      parquet at that position (i.e., the next, unrelated, shuffled
      episode's early action rows).

Usage (same env as training):
    python3 verify_action_chunk_padding.py
    python3 verify_action_chunk_padding.py --seed 42
    python3 verify_action_chunk_padding.py --n_show 10   # chunk steps to print per episode
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_augmented_datasets as cad  # noqa: E402

SHUFFLED_REPO = f"{cad.HF_OWNER}/AnchoredCamera_real_shuffled_control"
MATCH_TOL = 1e-4   # action values are floats copied straight from source parquet rows;
                    # a genuine match should be ~exact, not just "close"


def recompute_shuffled_plan(seed: int):
    rng = random.Random(seed)
    ep_plan = [("real", i) for i in range(15)]
    rng.shuffle(ep_plan)
    return ep_plan


def as_numpy(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def find_pad_key(sample_keys):
    for k in sample_keys:
        if "is_pad" in k.lower() and "action" in k.lower():
            return k
    for k in sample_keys:
        if "is_pad" in k.lower():
            return k
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42,
                     help="must match the --seed used by rebuild_real_shuffled_control.py")
    ap.add_argument("--n_show", type=int, default=8, help="chunk steps to print per episode")
    ap.add_argument("--chunk_size", type=int, default=100,
                     help="must match --policy.chunk_size used at training time (ACT default: 100)")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    # ep_plan is only used below to LABEL output with the original real
    # episode index for readability -- it does NOT drive any boundary math.
    ep_plan = recompute_shuffled_plan(args.seed)
    orig_of_new = {new_idx: orig for new_idx, (_src, orig) in enumerate(ep_plan)}

    # Without delta_timestamps, LeRobotDataset.__getitem__ returns only the
    # SINGLE current-timestep action (shape [action_dim]) -- no chunking, no
    # padding, no action_is_pad mask. Passing delta_timestamps for "action"
    # is exactly what lerobot-train does internally for an ACT policy (built
    # from --policy.chunk_size): it's what actually turns on the chunk_size-
    # wide future-action window and its boundary padding/mask. Without this,
    # the earlier run of this script was comparing individual action-vector
    # components against each other, not sequential timesteps -- meaningless.
    delta_timestamps = {
        "action": [i / args.fps for i in range(args.chunk_size)],
    }
    print(f"[LOAD] LeRobotDataset({SHUFFLED_REPO!r}, delta_timestamps=action chunk_size={args.chunk_size}) ...")
    ds = LeRobotDataset(SHUFFLED_REPO, delta_timestamps=delta_timestamps)
    print(f"[LOAD] {len(ds)} frames loaded")

    sh_path = cad.ensure_local(SHUFFLED_REPO)
    raw_df = pd.read_parquet(sh_path / "data" / "chunk-000" / "file-000.parquet")
    if "index" not in raw_df.columns:
        sys.exit("data parquet has no 'index' column -- cannot map global positions directly.")
    data_df = raw_df.set_index("index", drop=False)

    def row_action(global_idx: int):
        if global_idx not in data_df.index:
            return None
        return np.asarray(data_df.loc[global_idx, "action"], dtype=np.float64)

    # Ground-truth per-episode boundaries, read directly from the REBUILT
    # dataset's own data rows -- NOT assumed from REAL's source metadata and
    # NOT recomputed by summing declared episode lengths. An earlier version
    # of this script did the latter and got it wrong (every episode except
    # one showed is_pad=True already at k=0, the query frame itself, which
    # is only possible if the assumed episode-end position was already past
    # where the rebuilt dataset's episode actually ends). Grouping the
    # dataset's own rows by episode_index sidesteps that entirely.
    bounds = []  # (new_idx, start, length)
    for ep in sorted(raw_df["episode_index"].unique()):
        sub = raw_df[raw_df["episode_index"] == ep]
        start = int(sub["index"].min())
        end = int(sub["index"].max())
        n = end - start + 1
        if n != len(sub):
            print(f"[WARN] episode {ep}: non-contiguous 'index' values "
                  f"(min={start}, max={end}, n_rows={len(sub)}, expected n={n}) — "
                  f"boundary math below may be unreliable for this episode.")
        bounds.append((int(ep), start, n))
    total = sum(n for _, _, n in bounds)
    print(f"[BOUNDS] {len(bounds)} episodes, {total} total frames (from rebuilt dataset's own rows)")

    sample0 = ds[0]
    print(f"\nsample() keys: {list(sample0.keys())}")
    pad_key = find_pad_key(sample0.keys())
    print(f"Detected pad-mask key: {pad_key!r}")
    if pad_key is None:
        print("[WARN] No *_is_pad key found even with delta_timestamps set — the per-step "
              "is_pad fallback below (k>=1) is NOT reliable this time (a real, non-padded "
              "future step would be wrongly treated as padding). Treat 'is_pad' column in "
              "the output with caution if this warning fired; diff_vs_own_last/diff_vs_next "
              "values themselves are still meaningful regardless.")
    action_key = "action"
    if action_key not in sample0:
        for k in sample0.keys():
            if k == "action" or k.startswith("action"):
                action_key = k
                break
    chunk0 = as_numpy(sample0[action_key])
    print(f"'{action_key}' shape at idx 0: {chunk0.shape}  (expect [chunk_size, action_dim] or similar)")

    print(f"\n{'='*70}")
    print("ACTION CHUNK PADDING CHECK — last real frame of each episode")
    print(f"{'='*70}")

    n_correct_pad = 0
    n_leak = 0
    n_ambiguous = 0
    n_checked = 0

    for new_idx, start, n in bounds:
        orig = orig_of_new.get(new_idx, "?")
        q = start + n - 1  # last real frame of this episode
        sample = ds[q]
        chunk = as_numpy(sample[action_key])   # [chunk_size, action_dim]
        pad_mask = as_numpy(sample[pad_key]).astype(bool) if pad_key else None

        own_last_action = row_action(q)
        print(f"\n--- ep{new_idx:02d} (real ep{orig}), last real frame global={q}, episode length={n} ---")
        if own_last_action is None:
            print("  [WARN] could not read own last action from data parquet, skipping")
            continue

        n_steps = chunk.shape[0]
        for k in range(min(args.n_show, n_steps)):
            chunk_val = chunk[k]
            is_pad = bool(pad_mask[k]) if pad_mask is not None else (k >= 1)  # k=0 is always real (the query frame itself)
            leak_global = q + k
            leak_val = row_action(leak_global)  # whatever physically sits at this position in storage

            diff_correct = float(np.abs(chunk_val - own_last_action).max())
            diff_leak = (float(np.abs(chunk_val - leak_val).max())
                         if (leak_val is not None and k >= 1) else None)

            if k == 0:
                tag = "(real, query frame itself)"
            elif is_pad:
                n_checked += 1
                if diff_correct < MATCH_TOL:
                    tag = "CORRECT PAD (matches own last action)"
                    n_correct_pad += 1
                elif diff_leak is not None and diff_leak < MATCH_TOL:
                    tag = "*** LEAK — matches NEXT episode's physical row ***"
                    n_leak += 1
                else:
                    tag = "AMBIGUOUS (matches neither cleanly)"
                    n_ambiguous += 1
            else:
                tag = "(flagged as real, not padding — unexpected this far into the chunk)"

            print(f"  k={k:3d}  is_pad={is_pad!s:5}  diff_vs_own_last={diff_correct:10.6f}  "
                  f"diff_vs_next_physical_row={('%.6f' % diff_leak) if diff_leak is not None else '   n/a   '}  {tag}")

    print(f"\n{'='*70}")
    print(f"Padded steps checked: {n_checked}")
    print(f"  Correctly padded (repeat of own last action): {n_correct_pad}")
    print(f"  LEAK (matches next physical episode's rows):  {n_leak}")
    print(f"  Ambiguous:                                    {n_ambiguous}")
    print(f"{'='*70}")
    if n_leak > 0:
        print("\n✗ CONFIRMED: action-chunk padding leaks into the next physically-adjacent")
        print("  episode's real action rows instead of repeat-padding at the episode")
        print("  boundary. In the shuffled dataset this injects a RANDOM, unrelated")
        print("  episode's actions as training targets for every near-boundary frame —")
        print("  which fully explains training on fine-looking loss curves alongside a")
        print("  policy that moves toward a fixed wrong location at deployment.")
    elif n_correct_pad == n_checked and n_checked > 0:
        print("\n✓ Action-chunk padding is correct at every checked position — this is NOT")
        print("  the cause either. The remaining difference between the shuffled and")
        print("  unshuffled datasets must be something else (e.g. normalization/stats,")
        print("  or an effect specific to LeRobot's sampler/shuffling of episode order")
        print("  during training itself, rather than anything in __getitem__).")
    else:
        print("\n? Mixed/ambiguous result — see per-episode detail above.")


if __name__ == "__main__":
    main()