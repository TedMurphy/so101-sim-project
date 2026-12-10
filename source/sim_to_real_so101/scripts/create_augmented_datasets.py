#!/usr/bin/env python3
"""
create_augmented_datasets.py
============================
Builds 3 augmented LeRobot v3.0 datasets from two source datasets:
# "FullGrid" changed to "AnchoredCamera" throughout.  may need to change again, depending on what datasets you are using
# 10/29/2026
# 2026-11-12: source/target repo_ids updated to the "Final" datasets
# (AnchoredCamera_Final_20261028_141938 / AnchoredCamera_Final_20261028_sim)
# and the Final_* output names.

  1. Final_DoubleSim   : 15 SIM episodes  × 2 → 30, shuffled
  2. Final_DoubleReal  : 15 REAL episodes × 2 → 30, shuffled
  3. Final_ComboRealSim : 15 SIM + 15 REAL → 30, shuffled

For each new dataset:
  - Shuffles/duplicates episodes with a fixed seed (printed to stdout)
  - Extracts per-episode video clips from the source chunk video via ffmpeg
  - Re-concatenates clips in the new order
  - Rewrites data parquets (episode_index, frame_index columns updated)
  - Rewrites meta/episodes.parquet and meta/info.json
  - Uploads the finished dataset to HuggingFace Hub

Usage:
    conda activate lerobot
    python3 create_augmented_datasets.py                  # build all three
    python3 create_augmented_datasets.py --target real    # double-real only
    python3 create_augmented_datasets.py --target sim     # double-sim only
    python3 create_augmented_datasets.py --target combo   # combined only

    --target    Which dataset to build: real | sim | combo | all (default: all)
    --dry-run   Build datasets locally, skip HF upload
    --seed N    Random seed for episode ordering (default: 42)
    --no-cache  Force re-download source datasets

Requirements: pandas, pyarrow, huggingface_hub, ffmpeg (system binary)
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download, HfApi


def with_retries(fn, *, tries: int = 5, base_delay: float = 5.0, what: str = "operation"):
    """
    Call fn() with exponential-backoff retries.

    The HF Hub API occasionally hangs or read-times-out on create_repo /
    upload_folder (seen as httpx.ReadTimeout / httpcore.ReadTimeout) — this is
    a transient network/server hiccup, not a problem with the data we built.
    Retrying almost always succeeds on the 2nd or 3rd attempt.
    """
    last_exc = None
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt == tries:
                break
            delay = base_delay * (2 ** (attempt - 1))
            print(f"  [RETRY] {what} failed (attempt {attempt}/{tries}): {e!r}")
            print(f"  [RETRY] Retrying in {delay:.0f}s …")
            time.sleep(delay)
    raise RuntimeError(f"{what} failed after {tries} attempts") from last_exc

# ── Configuration ──────────────────────────────────────────────────────────────
HF_OWNER   = "Screener2"
SIM_REPO   = f"{HF_OWNER}/AnchoredCamera_Final_20261028_sim"
REAL_REPO  = f"{HF_OWNER}/AnchoredCamera_Final_20261028_141938"
CACHE_DIR  = Path.home() / ".cache" / "huggingface" / "lerobot"
VIDEO_CAM  = "observation.images.overhead"
VIDEO_TS_COL = f"videos/{VIDEO_CAM}/from_timestamp"
FRAME_W, FRAME_H = 640, 480   # overhead camera resolution (matches cylinder_to_target_env_cfg.py)

TARGETS = [
    {
        "repo_id":    f"{HF_OWNER}/Final_DoubleSim",
        "episodes":   [("sim", i) for i in range(15)] * 2,   # 30 total, shuffled
        "task":       "Green cylinder to yellow bucket (sim)",
    },
    {
        "repo_id":    f"{HF_OWNER}/Final_DoubleReal",
        "episodes":   [("real", i) for i in range(15)] * 2,  # 30 total, shuffled
        "task":       "Green cylinder to yellow bucket",
    },
    {
        "repo_id":    f"{HF_OWNER}/Final_ComboRealSim",
        "episodes":   [("sim",  i) for i in range(15)]        # 30 total, shuffled
                    + [("real", i) for i in range(15)],
        "task":       "Green cylinder to yellow bucket",
    },
]

# ── Helpers ────────────────────────────────────────────────────────────────────

def ensure_local(repo_id: str, force: bool = False) -> Path:
    """Download dataset from HF Hub to cache if not already present."""
    local = CACHE_DIR / repo_id.replace("/", "/")
    if local.exists() and not force:
        print(f"[CACHE] Using cached {repo_id} at {local}")
        return local
    print(f"[HF] Downloading {repo_id} …")
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local),
        local_dir_use_symlinks=False,
    )
    return Path(path)


def load_source(local_path: Path):
    """
    Load meta/info.json and the episodes parquet for a source dataset.

    LeRobot v3 stores episode metadata at:
        meta/episodes/chunk-000/file-000.parquet
    (NOT meta/episodes.parquet — that path doesn't exist in these datasets.)
    """
    meta_dir = local_path / "meta"

    # ── info.json ─────────────────────────────────────────────────────────────
    info_path = meta_dir / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}

    # ── episodes parquet — search in priority order ───────────────────────────
    eps_candidates = [
        meta_dir / "episodes" / "chunk-000" / "file-000.parquet",  # actual v3 path
        meta_dir / "episodes.parquet",                              # flat fallback
    ] + sorted(meta_dir.glob("episodes/**/*.parquet"))              # any other layout

    eps_path = next((p for p in eps_candidates if p.exists()), None)
    if eps_path is None:
        # Print what we actually have so we can diagnose
        print(f"\n[DIAG] Could not find episodes parquet. Layout under {meta_dir}:")
        for p in sorted(meta_dir.rglob("*")):
            print(f"  {p.relative_to(meta_dir)}")
        raise FileNotFoundError(f"No episodes parquet found under {meta_dir}")

    print(f"  [META] Episodes: {eps_path.relative_to(local_path)}")
    eps_df = pd.read_parquet(str(eps_path))
    return info, eps_df


def load_all_episode_data(local_path: Path, episode_idx: int) -> pd.DataFrame:
    """
    Load frame rows for a single episode from the data parquets.

    LeRobot v3 typically stores ALL episodes in one file:
        data/chunk-000/file-000.parquet
    but may also store per-episode files.  We mirror the search order
    used in replay_episodes.py.
    """
    chunk_idx = episode_idx // 500
    candidates = [
        local_path / "data" / "chunk-000" / "file-000.parquet",
        local_path / "data" / f"chunk-{chunk_idx:03d}" / "file-000.parquet",
        local_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet",
        local_path / "data" / "chunk-000" / f"episode_{episode_idx:06d}.parquet",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_parquet(str(p))
            ep_df = df[df["episode_index"] == episode_idx].sort_values("frame_index")
            if not ep_df.empty:
                return ep_df.reset_index(drop=True)
    # Last resort: scan all parquets
    all_pq = sorted((local_path / "data").rglob("*.parquet"))
    for p in all_pq:
        df = pd.read_parquet(str(p))
        if episode_idx in df["episode_index"].values:
            return df[df["episode_index"] == episode_idx].sort_values("frame_index").reset_index(drop=True)
    raise RuntimeError(f"Episode {episode_idx} not found in any parquet under {local_path}/data/")


# data_parquet_path removed — use load_all_episode_data() instead, which
# handles the actual v3 layout (data/chunk-000/file-000.parquet with all episodes).


def video_path(local_path: Path, chunk: int = 0) -> Path:
    return local_path / "videos" / VIDEO_CAM / f"chunk-{chunk:03d}" / "file-000.mp4"


def get_video_duration(video_file: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", str(video_file)],
        capture_output=True, text=True, check=True
    )
    return float(json.loads(result.stdout)["format"]["duration"])


# ── Video pipeline: direct-decode + single continuous encode ──────────────────
#
# 2026-11-02: extract_clip()+concatenate_clips() (seek+re-encode each episode to
# its own H.264 clip, then stitch with the ffmpeg concat demuxer) is RETIRED.
# verify_video_alignment.py proved it was silently dropping exactly one frame
# per episode: every augmented dataset's video came out exactly
# len(episodes) frames short of its declared total_frames, with the
# from_timestamp/actual-frame drift growing perfectly linearly
# (ep0 → 1.00 frame, ep1 → 2.00, … ep29 → 30.00). The per-clip sanity check in
# the old extract_clip() path (get_video_duration() → round(duration*fps))
# didn't catch it because it compares container *duration*, not actual decoded
# frame count — a clip (or the concat-demuxer seam joining two clips) can come
# out one frame short while still reporting a duration that rounds to the
# "right" number. (A synthetic repro of the exact mechanism — most likely
# libx264 B-frame/lookahead behavior on a short, exact-frame-count clip, or a
# concat-demuxer timestamp-continuity fixup at the splice — did not reproduce
# cleanly at small scale; the bug is empirically confirmed on the real
# datasets via verify_video_alignment.py, not independently re-derived here.)
# This is almost certainly why every policy trained on a
# double_real/double_sim/combo_real_sim dataset failed on the real robot while
# REAL/SIM (built the old way, by record_sim_episodes.py's AV1VideoWriter —
# one continuous encode, no splice) worked fine: images and actions were
# progressively misaligned by a growing frame offset.
#
# The fix mirrors record_sim_episodes.py's AV1VideoWriter exactly: there is no
# splice. Frames are decoded directly from each source episode's video and
# piped straight into ONE ongoing ffmpeg encode for the whole output dataset,
# in the new (shuffled/duplicated) episode order. Our own Python frame counter
# is the single source of truth for how many frames were written — matching
# exactly what the metadata math below assumes — instead of trusting a
# re-encoded intermediate file's reported duration.

def decode_episode_frames(src_video: Path, start: float, n_frames: int,
                           width: int = FRAME_W, height: int = FRAME_H) -> list[np.ndarray]:
    """
    Decode exactly n_frames raw RGB24 frames from src_video starting at `start`
    seconds, returning a list of (height, width, 3) uint8 numpy arrays.

    Uses the same fast-seek + -frames:v (frame count, not duration) approach
    extract_clip() used — this part was never the bug — but decodes straight
    to raw video instead of re-encoding to an intermediate H.264 clip, which is
    what silently dropped a frame (see module comment above).
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.6f}",              # fast seek before -i
        "-i", str(src_video),
        "-frames:v", str(n_frames),         # exact frame count, NOT -t duration
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-vcodec", "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height * 3
    frames: list[np.ndarray] = []
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy())
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg decode failed on {src_video} @ start={start:.3f}s:\n{stderr.decode()[:1000]}"
        )
    if len(frames) != n_frames:
        raise RuntimeError(
            f"decode_episode_frames: expected exactly {n_frames} frames from "
            f"{src_video} @ start={start:.3f}s, decoded {len(frames)} instead. "
            f"The source episode may be shorter than claimed, or the start "
            f"timestamp is wrong — this must be fixed, not silently tolerated "
            f"(that's exactly how the old pipeline's drift bug went unnoticed)."
        )
    return frames


class ContinuousVideoWriter:
    """
    Pipe numpy RGB24 frames into ONE ongoing ffmpeg AV1 encode for an entire
    output dataset's chunk-000/file-000.mp4 — i.e. record_sim_episodes.py's
    AV1VideoWriter, reused here so augmented datasets are built the same
    proven way the original REAL/SIM datasets are, with no clip splicing.
    """

    def __init__(self, path: Path, fps: int = 30, width: int = FRAME_W, height: int = FRAME_H):
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v",     "libsvtav1",
            "-crf",     "30",
            "-g",       "2",
            "-preset",  "12",
            "-pix_fmt", "yuv420p",
            str(path),
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        self._path = path
        self._n = 0

    def write(self, frame_rgb: np.ndarray):
        assert frame_rgb.dtype == np.uint8
        assert frame_rgb.shape == (FRAME_H, FRAME_W, 3), f"Unexpected shape {frame_rgb.shape}"
        self._proc.stdin.write(frame_rgb.tobytes())
        self._n += 1

    def close(self) -> bool:
        _, stderr = self._proc.communicate()
        rc = self._proc.returncode
        if rc != 0:
            print(f"[FFMPEG] ERROR (rc={rc}) encoding {self._path}:\n{stderr.decode()}")
        else:
            print(f"[VIDEO] {self._n} frames → {self._path}")
        return rc == 0


# reindex_data_parquet removed — reindexing is now done inline in build_dataset()
# using load_all_episode_data() which handles the actual v3 single-file layout.


def normalize_array_dtypes(df: pd.DataFrame, target_dtype=None) -> pd.DataFrame:
    """
    Normalize object columns that contain numpy arrays (e.g. action, observation)
    so they all use the same float dtype.  SIM datasets use float32; REAL datasets
    use float64.  Mixing them causes pyarrow to raise ArrowInvalid on concat.

    If target_dtype is None, the first non-None array value in each column decides
    the dtype (float32 wins over float64 if present, for storage efficiency).
    """
    import numpy as np
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            continue
        # Check if this column holds numpy arrays
        sample = next((v for v in df[col] if v is not None), None)
        if not isinstance(sample, np.ndarray):
            continue
        # Determine target dtype: prefer float32 for compactness
        dtype = target_dtype or np.float32
        df[col] = df[col].apply(
            lambda v: v.astype(dtype) if isinstance(v, np.ndarray) else v
        )
    return df


# ── Main builder ───────────────────────────────────────────────────────────────

def build_dataset(
    target: dict,
    sources: dict,          # {"sim": (local_path, info, eps_df), "real": ...}
    out_root: Path,
    dry_run: bool = False,
    seed: int = 42,
    rng: random.Random = None,
):
    repo_id = target["repo_id"]
    ep_plan = list(target["episodes"])   # [(source_key, orig_ep_idx), ...]

    # Shuffle with provided RNG (each dataset gets its own shuffled order)
    rng.shuffle(ep_plan)

    print(f"\n{'='*70}")
    print(f"  Building: {repo_id}")
    print(f"  Episodes ({len(ep_plan)} total):")
    for new_idx, (src_key, orig_idx) in enumerate(ep_plan):
        print(f"    ep{new_idx:02d} ← {src_key} ep{orig_idx:02d}")
    print(f"{'='*70}")

    out_dir = out_root / repo_id.replace("/", "__")
    if out_dir.exists():
        print(f"[OUT] Removing existing {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # Grab FPS from first source (both sources must have same FPS)
    first_info = sources[ep_plan[0][0]][1]
    fps = first_info["fps"]

    # ── Per-episode: decode video frames straight into one continuous encode,
    #    and copy/reindex data parquets ──────────────────────────────────────
    out_vid = out_dir / "videos" / VIDEO_CAM / "chunk-000" / "file-000.mp4"
    writer = ContinuousVideoWriter(out_vid, fps=fps)

    data_tables       = []    # pyarrow Tables, one per new episode
    new_ep_rows       = []    # rows for meta/episodes.parquet
    cumulative_frames = 0     # integer frame counter — drives all timestamps
    global_frame_idx  = 0     # running global frame counter

    for new_idx, (src_key, orig_idx) in enumerate(ep_plan):
        src_path, src_info, src_eps = sources[src_key]

        # Lookup this episode's metadata from source episodes parquet
        src_row = src_eps[src_eps["episode_index"] == orig_idx].iloc[0]
        n_frames  = int(src_row["length"])
        vid_start = float(src_row[VIDEO_TS_COL]) if VIDEO_TS_COL in src_eps.columns else (orig_idx * n_frames / fps)
        duration  = n_frames / fps

        # Decode exactly n_frames frames from the source episode and pipe them
        # straight into the single continuous output encode — no intermediate
        # re-encoded clip, no concat demuxer, no splice (see module comment
        # above decode_episode_frames()/ContinuousVideoWriter for why).
        src_vid = video_path(src_path)
        print(f"  [VIDEO] ep{new_idx:02d} ← {src_key} ep{orig_idx:02d}  "
              f"start={vid_start:.3f}s  frames={n_frames}  dur≈{duration:.3f}s")
        decoded_frames = decode_episode_frames(src_vid, vid_start, n_frames)
        for frame in decoded_frames:
            writer.write(frame)

        # Load and reindex frame data for this episode
        ep_df = load_all_episode_data(src_path, orig_idx)
        ep_df = normalize_array_dtypes(ep_df)   # unify float32/float64 across sim+real
        actual_n_frames = len(ep_df)
        if actual_n_frames != n_frames:
            print(f"  [WARN] ep{new_idx:02d}: parquet length={n_frames} but "
                  f"actual data rows={actual_n_frames} — using actual row count")
            n_frames = actual_n_frames
        ep_df["episode_index"] = new_idx
        ep_df["frame_index"]   = range(len(ep_df))
        if "index" in ep_df.columns:
            ep_df["index"] = range(global_frame_idx, global_frame_idx + len(ep_df))
        data_tables.append(ep_df)

        # Build episodes parquet row.
        # Derive timestamps from the INTEGER frame counter so they match the
        # concat demuxer's integer-timebase arithmetic exactly (no float drift).
        #
        # The HF viewer loops an episode by checking currentTime >= to_timestamp
        # on every 'timeupdate' event, which fires every ~250 ms.  This means the
        # player can overshoot to_timestamp by up to 250 ms before the loop fires.
        #
        # Setting to_ts = last frame PTS (n_frames-1)/fps means:
        #   • Episodes 0-28: timeupdate fires ~250 ms AFTER to_ts, by which time
        #     the next episode's frames are already playing → visible flash.
        #   • Episode 29: video reaches EOF before the next timeupdate fires →
        #     episode just stops instead of looping.
        #
        # Fix: pull to_ts back by TO_TS_VIEWER_BUFFER frames so the loop always
        # fires while the current episode is still on-screen.
        # The buffer must be > 250 ms × fps = 7.5 frames; we use 9 (= 300 ms).
        # This only affects the viewer; training data is completely unaffected.
        TO_TS_VIEWER_BUFFER = 9   # frames (~300 ms at 30 fps); covers 250 ms timeupdate
        TO_TS_COL = VIDEO_TS_COL.replace("/from_timestamp", "/to_timestamp")
        from_ts = cumulative_frames / fps
        to_ts   = (cumulative_frames + max(0, n_frames - 1 - TO_TS_VIEWER_BUFFER)) / fps

        # 2026-11-05: ROOT CAUSE of every shuffled/reordered dataset's training
        # failure (double_real, combo, rebuild_real_shuffled_control) while
        # rebuild_real_control (unshuffled) succeeded despite going through this
        # exact same code path. dataset_from_index/dataset_to_index are the
        # GLOBAL flat-dataset frame-index boundaries LeRobot's own
        # EpisodeAwareSampler (lerobot/datasets/sampler.py) uses to map a
        # logical sample position to an actual frame index, and that
        # __getitem__'s action-chunk padding logic uses to decide where an
        # episode's real data ends. These were NOT in skip_cols, so they fell
        # through the generic "copy any extra columns from source" loop below
        # and were copied VERBATIM from each episode's ORIGINAL row in the
        # SOURCE dataset's own episodes table -- i.e. each episode kept its
        # OLD position from wherever it used to live (REAL's own native
        # layout, or whichever prior augmented dataset src_eps came from),
        # not its NEW position in THIS rebuild's video/data layout.
        #
        # When ep_plan preserves source order (NoShuffle, or any identity
        # permutation), new_idx == orig_idx for every episode, so the stale
        # copied values happen to still be correct -- this is exactly why
        # rebuild_real_control worked. The moment episodes get reordered
        # (double_real's and combo's rng.shuffle(), rebuild_real_shuffled_
        # control), every episode's sampler boundary silently points at an
        # unrelated range of the REBUILT video/data (verified directly via
        # verify_sampler_boundaries.py: new ep00 <- real ep08 reported
        # dataset_from_index=3924, which is real ep08's OWN original
        # unshuffled position -- not 0, new ep00's true position here).
        # EpisodeAwareSampler then samples from a scrambled, overlapping set
        # of global positions relative to what it intends per logical
        # episode, and near-boundary queries get a nonsensical, often-already-
        # "past the end" padding decision -- while each individual ds[idx]
        # call still returns byte-correct, internally-consistent content for
        # whatever index actually gets queried, which is exactly why every
        # earlier per-row/per-frame correctness check in this investigation
        # came back clean despite training being fundamentally broken.
        #
        # Fix: compute these directly from the frame counter, exactly as
        # from_ts/to_ts are, instead of letting them fall through to the
        # generic copy loop.
        dataset_from_index = cumulative_frames
        dataset_to_index   = cumulative_frames + n_frames

        # Same class of bug, lower current risk: these describe which
        # chunk/file a row's data/video/meta physically lives in. Our
        # pipeline always writes everything into a single chunk-000/file-000
        # (for data, for this camera's video, and for meta/episodes itself),
        # so forcing 0 here is always correct for what THIS script produces,
        # regardless of what chunk/file the source happened to report for
        # its own (possibly differently-laid-out) dataset. Left as a plain
        # "copy from source" column, this would be silently correct today
        # (REAL/SIM are small, single-chunk datasets) but just as fragile as
        # dataset_from_index/dataset_to_index were.
        chunk_file_cols = {
            "data/chunk_index": 0, "data/file_index": 0,
            f"videos/{VIDEO_CAM}/chunk_index": 0, f"videos/{VIDEO_CAM}/file_index": 0,
            "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0,
        }

        ep_row = {
            "episode_index":      new_idx,
            "length":             n_frames,
            VIDEO_TS_COL:         from_ts,
            TO_TS_COL:            to_ts,
            "dataset_from_index": dataset_from_index,
            "dataset_to_index":   dataset_to_index,
            **chunk_file_cols,
        }
        # Copy any extra columns from source EXCEPT the ones we explicitly
        # recompute above (timestamps, the sampler's own index bounds, and
        # the chunk/file location columns).
        skip_cols = {"episode_index", "length", VIDEO_TS_COL, TO_TS_COL,
                     "dataset_from_index", "dataset_to_index", *chunk_file_cols.keys()}
        for col in src_eps.columns:
            if col not in skip_cols:
                ep_row[col] = src_row[col]
        new_ep_rows.append(ep_row)

        cumulative_frames += n_frames
        global_frame_idx += n_frames

    # ── Finish the continuous video encode ─────────────────────────────────────
    ok = writer.close()
    if not ok:
        raise RuntimeError(f"Video encode failed for {out_vid} — see ffmpeg stderr above.")
    if writer._n != global_frame_idx:
        raise RuntimeError(
            f"Encoded {writer._n} frames but metadata expects {global_frame_idx} — "
            f"this should be impossible (every decoded frame is written exactly "
            f"once); stopping rather than shipping a silently misaligned dataset."
        )

    # ── Write data parquets — single file-000.parquet matching v3 layout ────
    data_dir = out_dir / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    all_frames = pd.concat(data_tables, ignore_index=True)
    out_parquet = data_dir / "file-000.parquet"
    all_frames.to_parquet(str(out_parquet), index=False, compression="snappy")
    print(f"  [DATA] Wrote data/chunk-000/file-000.parquet  ({len(all_frames)} rows)")

    # ── Write meta/episodes/chunk-000/file-000.parquet  (actual v3 layout) ──
    meta_dir      = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    eps_chunk_dir = meta_dir / "episodes" / "chunk-000"
    eps_chunk_dir.mkdir(parents=True)
    eps_out = pd.DataFrame(new_ep_rows)
    # Drop stats/ columns — they can have incompatible schemas when mixing SIM and
    # REAL sources (one stores lists, the other scalars), causing PyArrow errors.
    # These columns are viewer metadata only; training is unaffected.
    stats_cols = [c for c in eps_out.columns if c.startswith("stats/")]
    if stats_cols:
        eps_out = eps_out.drop(columns=stats_cols)
        print(f"  [META] Dropped {len(stats_cols)} stats/ columns (schema mismatch across sources)")
    # Ensure column order: episode_index first, then VIDEO_TS_COL, then length, rest
    col_order = ["episode_index", VIDEO_TS_COL, "length"] + \
        [c for c in eps_out.columns if c not in ("episode_index", VIDEO_TS_COL, "length")]
    eps_out = eps_out[[c for c in col_order if c in eps_out.columns]]
    eps_out.to_parquet(eps_chunk_dir / "file-000.parquet", index=False)
    print(f"  [META] meta/episodes/chunk-000/file-000.parquet  ({len(eps_out)} episodes)")

    # ── Write meta/info.json ──────────────────────────────────────────────────
    ref_info = sources[ep_plan[0][0]][1]
    new_info = dict(ref_info)
    new_info["total_episodes"]  = len(ep_plan)
    new_info["total_frames"]    = global_frame_idx
    new_info["total_chunks"]    = 1
    new_info["chunks_size"]     = 1000
    new_info["splits"]          = {"train": f"0:{len(ep_plan)}"}
    new_info["dataset_type"]    = "LeRobotDataset"
    # Force the declared codec to match what ContinuousVideoWriter actually
    # encoded with (libsvtav1/AV1). The old pipeline left this copied verbatim
    # from the source's info.json while silently re-encoding to H.264 via
    # extract_clip() — a latent codec/content mismatch independent of the
    # frame-drift bug, fixed here defensively now that we touch this code.
    _codec_fixed = False
    for key, feat in new_info.get("features", {}).items():
        if key.startswith("observation.images") and isinstance(feat, dict) and "info" in feat:
            if isinstance(feat["info"], dict) and "video.codec" in feat["info"]:
                feat["info"]["video.codec"] = "av1"
                _codec_fixed = True
    if not _codec_fixed:
        print(f"  [META] NOTE: could not find features[*].info['video.codec'] to "
              f"verify/fix in info.json — check manually that the declared codec "
              f"matches AV1 (what ContinuousVideoWriter actually encodes).")
    if "tasks" in new_info:
        new_info["tasks"] = {str(k): target["task"] for k in new_info["tasks"]}
    (meta_dir / "info.json").write_text(json.dumps(new_info, indent=2))
    print(f"  [META] info.json  total_frames={global_frame_idx}")

    # Copy over any other meta files from the reference source (stats, tasks, etc.)
    ref_meta = sources[ep_plan[0][0]][0] / "meta"
    for src_file in ref_meta.rglob("*"):
        if src_file.is_file() and src_file.name not in ("info.json",):
            # Skip the episodes parquet — we wrote our own above
            if "episodes" in src_file.parts:
                continue
            rel = src_file.relative_to(ref_meta)
            dst = meta_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_file, dst)

    print(f"\n  ✓ Dataset built at {out_dir}")

    # ── Upload to HuggingFace ─────────────────────────────────────────────────
    if not dry_run:
        upload_to_hf(repo_id, out_dir)
    else:
        print(f"  [DRY RUN] Skipping upload for {repo_id}")

    return out_dir


def upload_to_hf(repo_id: str, out_dir: Path):
    """
    Delete + recreate the HF dataset repo and upload out_dir's contents.

    Each Hub call is wrapped in with_retries() — create_repo/upload_folder
    occasionally hang and read-time-out (httpx.ReadTimeout) on a slow or
    flaky connection (a VPN in the path is a common cause). A local build
    that already succeeded (out_dir exists and is complete) should not be
    thrown away just because the upload step hiccuped — rerun with
    --upload-only to retry just this part without rebuilding.
    """
    print(f"  [HF] Uploading {repo_id} …")
    api = HfApi()
    # Delete and recreate the repo so the upload is never skipped due to
    # "no files have been modified" — the HF SDK compares file hashes and
    # silently skips commits when bytes are identical to the previous version.
    # A fresh repo guarantees the new parquet/video always lands.
    try:
        with_retries(
            lambda: api.delete_repo(repo_id=repo_id, repo_type="dataset", missing_ok=True),
            what=f"delete_repo({repo_id})",
        )
        print(f"  [HF] Deleted existing repo, recreating fresh …")
    except Exception as e:
        print(f"  [HF] delete_repo failed, continuing anyway: {e!r}")
    with_retries(
        lambda: api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True),
        what=f"create_repo({repo_id})",
    )
    with_retries(
        lambda: api.upload_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="dataset",
        ),
        what=f"upload_folder({repo_id})",
        tries=5,
        base_delay=10.0,
    )
    print(f"  [HF] ✓ Uploaded → https://huggingface.co/datasets/{repo_id}")

    # ── Create the codebase-version branch ────────────────────────────────────
    # lerobot-train (and the hub viewer) resolve a dataset's revision by
    # looking for a branch named after meta/info.json's "codebase_version"
    # (e.g. "v3.0") — this is what LeRobotDataset's own push_to_hub() creates
    # automatically when you record a dataset normally. Because this script
    # pushes with a plain HfApi().upload_folder() (only "main" is ever
    # created), a dataset built here has no such branch, which makes
    # lerobot-train's get_safe_version() fail to find a compatible revision.
    # Creating it here from the commit we just pushed fixes that.
    info_path = out_dir / "meta" / "info.json"
    version_branch = None
    if info_path.exists():
        try:
            version_branch = json.loads(info_path.read_text()).get("codebase_version")
        except Exception as e:
            print(f"  [HF] Could not read codebase_version from {info_path}: {e!r}")
    if version_branch:
        with_retries(
            lambda: api.create_branch(
                repo_id=repo_id, branch=version_branch, repo_type="dataset", exist_ok=True
            ),
            what=f"create_branch({repo_id}, {version_branch})",
        )
        print(f"  [HF] Created/updated version branch '{version_branch}'")
    else:
        print(f"  [HF] WARNING: no codebase_version found in {info_path} — "
              f"skipping version-branch creation; lerobot-train may fail to "
              f"resolve a revision for this dataset.")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build augmented LeRobot v3.0 datasets.")
    parser.add_argument("--dry-run",  action="store_true", help="Build locally, skip HF upload")
    parser.add_argument("--seed",     type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--no-cache", action="store_true", help="Force re-download source datasets")
    parser.add_argument("--out-dir",  type=str, default=str(Path.home() / "augmented_datasets"),
                        help="Directory for built datasets (default: ~/augmented_datasets)")
    parser.add_argument("--target",   type=str, default="all",
                        choices=["all", "real", "sim", "combo"],
                        help="Which dataset to build: real | sim | combo | all (default: all)")
    parser.add_argument("--upload-only", action="store_true",
                        help="Skip rebuilding — just (re)upload the already-built "
                             "folder(s) under --out-dir for the selected --target. "
                             "Use this to retry after an upload-step failure "
                             "(e.g. a Hub API timeout) without redoing the ffmpeg work.")
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"  create_augmented_datasets.py  (seed={args.seed})")
    print(f"{'='*70}")

    # ── Filter targets by --target flag ──────────────────────────────────────
    target_map = {"real": 1, "sim": 0, "combo": 2}   # index into TARGETS list
    if args.target == "all":
        selected = list(enumerate(TARGETS))
    else:
        idx = target_map[args.target]
        selected = [(idx, TARGETS[idx])]

    # ── --upload-only: skip straight to uploading already-built folders ───────
    if args.upload_only:
        if args.dry_run:
            raise SystemExit("--upload-only and --dry-run are mutually exclusive")
        out_root = Path(args.out_dir)
        for _, target in selected:
            repo_id = target["repo_id"]
            out_dir = out_root / repo_id.replace("/", "__")
            if not out_dir.exists():
                raise SystemExit(
                    f"--upload-only: no built dataset found at {out_dir}\n"
                    "Run without --upload-only first to build it."
                )
            upload_to_hf(repo_id, out_dir)
            print(f"    hub:   https://huggingface.co/datasets/{repo_id}")
        print(f"\n{'='*70}")
        print("  Upload-only run complete!")
        print(f"{'='*70}\n")
        return

    # ── Determine which sources are actually needed ───────────────────────────
    needed_sources = set()
    for _, target in selected:
        for src_key, _ in target["episodes"]:
            needed_sources.add(src_key)

    # ── Load only the needed source datasets ──────────────────────────────────
    print("\n[SOURCES] Ensuring source datasets are available …")
    sources = {}
    if "sim" in needed_sources:
        sim_path = ensure_local(SIM_REPO, force=args.no_cache)
        sim_info, sim_eps = load_source(sim_path)
        sources["sim"] = (sim_path, sim_info, sim_eps)
        print(f"  SIM : {len(sim_eps)} episodes, {sim_info.get('total_frames','?')} frames, "
              f"{sim_info.get('fps','?')} fps")
    if "real" in needed_sources:
        real_path = ensure_local(REAL_REPO, force=args.no_cache)
        real_info, real_eps = load_source(real_path)
        sources["real"] = (real_path, real_info, real_eps)
        print(f"  REAL: {len(real_eps)} episodes, {real_info.get('total_frames','?')} frames, "
              f"{real_info.get('fps','?')} fps")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Each target gets its own RNG so their shuffles are independent but
    # reproducible from the same seed.
    results = []
    for i, target in selected:
        rng = random.Random(args.seed + i)   # seed+0, seed+1, seed+2
        out_dir = build_dataset(target, sources, out_root,
                                dry_run=args.dry_run, seed=args.seed, rng=rng)
        results.append((target["repo_id"], out_dir))

    print(f"\n{'='*70}")
    print("  All datasets complete!")
    print(f"{'='*70}")
    for repo_id, out_dir in results:
        print(f"  {repo_id}")
        print(f"    local: {out_dir}")
        if not args.dry_run:
            print(f"    hub:   https://huggingface.co/datasets/{repo_id}")
    print()


if __name__ == "__main__":
    main()