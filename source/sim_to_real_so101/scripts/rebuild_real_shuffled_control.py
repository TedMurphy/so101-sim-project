#!/usr/bin/env python3
"""
rebuild_real_shuffled_control.py
=================================
Second control experiment, isolating the one remaining variable after
rebuild_real_control.py's result.

What we know so far:
  - REAL, SIM: natively recorded (single-generation encode, episodes stored
    in original recording order) -> SUCCEED on the real robot.
  - double_real (15 REAL episodes duplicated to 30, shuffled) and combo
    (15 REAL + 15 SIM, zero duplicate content, shuffled) -> both FAIL in the
    same category of way, with the same abnormal train/l1_loss noise
    signature, despite having nothing in common content-wise (one is pure
    duplication, the other has zero duplication).
  - rebuild_real_control.py (REAL's own 15 episodes, our decode+re-encode
    pipeline, NO shuffle, NO duplication) -> SUCCEEDS just as well as
    original REAL. This exonerates the second-generation AV1 re-encode step:
    it's present in double_real/combo/this-script alike, yet only the
    shuffled ones fail.

That leaves exactly one variable shared by every failing dataset and absent
from every succeeding one: episodes were passed through rng.shuffle(ep_plan)
before being written into the continuous output video, so unrelated
episodes' content ends up physically adjacent in the shared video stream.
Nothing in training *should* care about physical storage order (sampling is
already randomized by episode_index at the dataloader level) -- which is
exactly why this is worth isolating directly rather than assuming.

This script holds content and episode count fixed at exactly what
rebuild_real_control.py already proved succeeds (REAL's own 15 distinct
episodes, no duplication, no SIM mixing) and changes ONLY the order: episodes
are shuffled with a real random.Random before being written, the same
mechanism build_dataset() uses for double_real/combo.

  - If this FAILS the same way double_real/combo did: shuffling alone,
    with zero duplication and zero domain-mixing, is sufficient to break
    training. That's strong evidence the bug lives in how episode
    boundaries are handled (in our build script's per-episode frame/action
    bookkeeping, or in LeRobot's own action-chunk padding/windowing logic)
    when the "next" physical content in the video is an unrelated episode
    rather than the natural next episode of the same recording session.
  - If this SUCCEEDS: shuffling alone isn't sufficient, and the failure
    requires some other factor (e.g. duplication-combined-with-shuffling,
    or domain-mixing-combined-with-shuffling, or simply episode COUNT/video
    length) -- pointing to a different next test (e.g. 30 duplicated-but-
    UNshuffled episodes, to isolate count/boundary-density from order).

Usage:
    python3 rebuild_real_shuffled_control.py                  # build + upload
    python3 rebuild_real_shuffled_control.py --dry-run         # build locally only
    python3 rebuild_real_shuffled_control.py --no-cache        # force re-download REAL
    python3 rebuild_real_shuffled_control.py --seed 7           # different shuffle order
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_augmented_datasets as cad  # noqa: E402

TARGET = {
    "repo_id":  f"{cad.HF_OWNER}/AnchoredCamera_real_shuffled_control",
    "episodes": [("real", i) for i in range(15)],   # 15 total, NO duplication
    "task":     "Green cylinder to yellow bucket",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Build locally, skip HF upload")
    ap.add_argument("--out-dir", default=str(Path.home() / "augmented_datasets"))
    ap.add_argument("--no-cache", action="store_true", help="Force re-download REAL source")
    ap.add_argument("--seed", type=int, default=42,
                     help="shuffle seed (default 42, same convention as double_real/combo)")
    args = ap.parse_args()

    print(f"\n{'='*70}")
    print("  rebuild_real_shuffled_control.py — rebuild REAL via our pipeline,")
    print("  WITH shuffle, NO duplication (isolates episode-order alone)")
    print(f"{'='*70}")

    real_path = cad.ensure_local(cad.REAL_REPO, force=args.no_cache)
    real_info, real_eps = cad.load_source(real_path)
    print(f"  REAL: {len(real_eps)} episodes, {real_info.get('total_frames', '?')} frames, "
          f"{real_info.get('fps', '?')} fps")
    sources = {"real": (real_path, real_info, real_eps)}

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Real shuffle this time -- the only change versus rebuild_real_control.py.
    rng = random.Random(args.seed)

    out_dir = cad.build_dataset(TARGET, sources, out_root,
                                 dry_run=args.dry_run, seed=args.seed, rng=rng)

    print(f"\nBuilt at: {out_dir}")
    if not args.dry_run:
        print(f"Hub: https://huggingface.co/datasets/{TARGET['repo_id']}")


if __name__ == "__main__":
    main()