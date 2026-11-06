#!/usr/bin/env python3
"""
rebuild_real_control.py
========================
Control experiment: rebuilds the REAL dataset through OUR OWN pipeline
(decode_episode_frames + ContinuousVideoWriter, imported straight from
create_augmented_datasets.py) with NO shuffling and NO duplication — just
REAL's own 15 episodes, in their original order, run through the exact same
decode-then-re-encode process used to build double_real/double_sim/combo.

Why this test: double_real (duplicate content) and combo (15 REAL + 15 SIM,
zero duplicate content) both fail on the real robot in the same category of
way, while REAL and SIM (natively recorded — a single, one-generation AV1
encode, never decoded back and re-encoded) both succeed. That rules out
"duplicate episodes" as the cause — it's something shared by every dataset
this rebuild pipeline produces, regardless of content.

The leading remaining suspect: a SECOND-GENERATION encode. Every augmented
dataset's video is built by decoding an already-AV1-encoded source video back
to raw frames and re-encoding those to AV1 a second time (ContinuousVideoWriter).
A second encode can introduce its own compression-artifact character (subtle
blocking/ringing patterns layered on top of the first generation's) that a
vision backbone can partially learn to key on — invisibly, since the artifacts
are present consistently in training data, so loss still looks fine — but
which isn't present in live, single-generation camera frames at deployment
time. That would explain totally normal-looking training curves alongside a
policy that's effectively keying on pipeline artifacts rather than genuine
scene content for part of its behavior.

This script isolates exactly that variable: rebuild REAL with NO shuffle and
NO duplication, so the ONLY thing that differs from the original, successful
REAL dataset is the decode-then-re-encode step itself.

  - If the resulting policy performs like the original REAL (>50% success,
    genuinely tracks the cylinder), the rebuild/re-encode process is
    exonerated, and shuffling/reordering becomes the next suspect.
  - If it fails the same way double_real/combo did, that's strong evidence
    the second-generation encode itself is the root cause common to all
    three augmented datasets.

Usage:
    python3 rebuild_real_control.py                  # build + upload
    python3 rebuild_real_control.py --dry-run         # build locally only
    python3 rebuild_real_control.py --no-cache        # force re-download REAL
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_augmented_datasets as cad  # noqa: E402

TARGET = {
    "repo_id":  f"{cad.HF_OWNER}/AnchoredCamera_real_rebuilt_control",
    "episodes": [("real", i) for i in range(15)],   # 15 total, ORIGINAL order, no duplication
    "task":     "Green cylinder to yellow bucket",
}


class NoShuffle:
    """Stub RNG whose .shuffle() is a no-op — build_dataset()'s only use of
    its `rng` argument is `rng.shuffle(ep_plan)`. Using this instead of a real
    random.Random leaves ep_plan in exactly the order TARGET['episodes']
    declares it (ep0..ep14, in that order), which is the whole point of this
    control: isolate the re-encode step from any reordering effect."""

    def shuffle(self, lst):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Build locally, skip HF upload")
    ap.add_argument("--out-dir", default=str(Path.home() / "augmented_datasets"))
    ap.add_argument("--no-cache", action="store_true", help="Force re-download REAL source")
    args = ap.parse_args()

    print(f"\n{'='*70}")
    print("  rebuild_real_control.py — rebuild REAL via our pipeline,")
    print("  with NO shuffle and NO duplication (isolates the re-encode step)")
    print(f"{'='*70}")

    real_path = cad.ensure_local(cad.REAL_REPO, force=args.no_cache)
    real_info, real_eps = cad.load_source(real_path)
    print(f"  REAL: {len(real_eps)} episodes, {real_info.get('total_frames', '?')} frames, "
          f"{real_info.get('fps', '?')} fps")
    sources = {"real": (real_path, real_info, real_eps)}

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    out_dir = cad.build_dataset(TARGET, sources, out_root,
                                 dry_run=args.dry_run, seed=0, rng=NoShuffle())

    print(f"\nBuilt at: {out_dir}")
    if not args.dry_run:
        print(f"Hub: https://huggingface.co/datasets/{TARGET['repo_id']}")


if __name__ == "__main__":
    main()