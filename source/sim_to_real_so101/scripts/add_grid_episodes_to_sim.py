#!/usr/bin/env python3
"""
add_grid_episodes_to_sim.py
============================
Reads the existing Final_Sim dataset as a BASE (untouched, never deleted or
reuploaded) and the curated episodes from the cylinder-grid harvest runs
(create_new_episodes_with_cylinder_coords.py's "newspots_1/_resume,
newspots_2, newspots_3" output datasets), and writes out a NEW dataset,
Final_Sim_Augmented = Final_Sim's own episodes + the specified additions.

Final_Sim itself is read-only here -- this never deletes or reuploads it.
Only Final_Sim_Augmented (a brand-new repo) is created/overwritten.

This is NOT create_augmented_datasets.py's "build a shuffled 2x/combo
variant from two fixed 15-episode sources" pattern -- it's a straight
append: Final_Sim's own existing episodes keep their original order and
indices 0..N-1, and the new episodes are appended after them in a fixed,
un-shuffled order (no reason to shuffle a one-time curated addition; re-
shuffling for training augmentation, if wanted, stays create_augmented_
datasets.py's job and can run AFTER this script, reading Final_Sim_Augmented
as its SIM source).

Reuses create_augmented_datasets.py's proven video pipeline verbatim
(decode straight into one continuous ffmpeg encode -- no clip splicing,
which is what silently dropped a frame per episode in the old pipeline --
see that script's module comment above decode_episode_frames()) and its
from_ts/to_ts + dataset_from_index/dataset_to_index fixes (recomputed from
the integer frame counter, never copied stale from a source row).

Usage:
    conda activate lerobot
    python3 add_grid_episodes_to_sim.py              # build + upload Final_Sim_Augmented
    python3 add_grid_episodes_to_sim.py --dry-run    # build locally only
    python3 add_grid_episodes_to_sim.py --list       # just print the plan, do nothing
    python3 add_grid_episodes_to_sim.py --no-cache    # force re-download all sources

Requirements: pandas, pyarrow, huggingface_hub, ffmpeg (system binary)
"""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download, HfApi

# ── Configuration ────────────────────────────────────────────────────────────
HF_OWNER    = "Screener2"
BASE_REPO   = f"{HF_OWNER}/AnchoredCamera_Final_20261028_sim"   # "Final_Sim" — read-only, never modified
OUTPUT_REPO = f"{HF_OWNER}/Final_Sim_Augmented"                 # new dataset this script creates/updates

SOURCE_REPOS = {
    "cup1":        f"{HF_OWNER}/AnchoredCamera_Final_20261028_newspots_1",
    "cup1_resume": f"{HF_OWNER}/AnchoredCamera_Final_20261028_newspots_1_resume_20261122_170843",
    "cup2":        f"{HF_OWNER}/AnchoredCamera_Final_20261028_newspots_2",
    "cup3":        f"{HF_OWNER}/AnchoredCamera_Final_20261028_newspots_3",
}

CACHE_DIR    = Path.home() / ".cache" / "huggingface" / "lerobot"
VIDEO_CAM    = "observation.images.overhead"
VIDEO_TS_COL = f"videos/{VIDEO_CAM}/from_timestamp"
FRAME_W, FRAME_H = 640, 480   # overhead camera resolution (matches cylinder_to_target_env_cfg.py)

# ── The curated set: the 12 episodes Ted selected (out of the 15 grid spots
#    circled on the mat photo on 2026-11-23), cross-referenced against
#    harvest_episode_mapping.xlsx. Each tuple is (source_key,
#    episode_index_IN_THAT_SOURCE_REPO, note). cup1 entries for spots before
#    CYLINDER_JUNCTIONS index 66 come from the "cup1" (pre-crash) dataset;
#    index 66+ (world y >= 0.19 here) come from "cup1_resume" -- same Start/
#    Resume split the spreadsheet uses.
# ─────────────────────────────────────────────────────────────────────────────
NEW_EPISODES = [
    ("cup1",        16,  "spot 23  (0.0300,0.1000)"),
    ("cup3",        15,  "spot 23  (0.0300,0.1000)"),
    ("cup2",        13,  "spot 24  (0.0300,0.1100)"),
    ("cup1_resume", 36,  "spot 218 (0.1200,0.2000)"),
    ("cup2",        58,  "spot 218 (0.1200,0.2000)"),
    ("cup3",        65,  "spot 218 (0.1200,0.2000)"),
    ("cup2",        103, "spot 338 (0.1700,0.2600)"),
    ("cup3",        109, "spot 338 (0.1700,0.2600)"),
    ("cup1_resume", 95,  "spot 340 (0.1700,0.2800)"),
    ("cup2",        149, "spot 422 (0.2100,0.3300)"),
    ("cup1_resume", 148, "spot 436 (0.2200,0.3100)"),
    ("cup3",        161, "spot 437 (0.2200,0.3200)"),
]
# NOTE: edit NEW_EPISODES above (or splice in more tuples) to change which
# episodes get appended -- e.g. to add more of the other successful grid
# spots later in a second pass, same script, just a longer list.


def with_retries(fn, *, tries: int = 5, base_delay: float = 5.0, what: str = "operation"):
    """Call fn() with exponential-backoff retries (HF Hub hiccups)."""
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


def ensure_local(repo_id: str, force: bool = False) -> Path:
    local = CACHE_DIR / repo_id
    if local.exists() and not force:
        print(f"[CACHE] Using cached {repo_id} at {local}")
        return local
    print(f"[HF] Downloading {repo_id} …")
    path = snapshot_download(
        repo_id=repo_id, repo_type="dataset",
        local_dir=str(local), local_dir_use_symlinks=False,
    )
    return Path(path)


def load_source(local_path: Path):
    """Load meta/info.json and the episodes parquet for a source dataset."""
    meta_dir = local_path / "meta"
    info_path = meta_dir / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    eps_candidates = [
        meta_dir / "episodes" / "chunk-000" / "file-000.parquet",
        meta_dir / "episodes.parquet",
    ] + sorted(meta_dir.glob("episodes/**/*.parquet"))
    eps_path = next((p for p in eps_candidates if p.exists()), None)
    if eps_path is None:
        print(f"\n[DIAG] Could not find episodes parquet. Layout under {meta_dir}:")
        for p in sorted(meta_dir.rglob("*")):
            print(f"  {p.relative_to(meta_dir)}")
        raise FileNotFoundError(f"No episodes parquet found under {meta_dir}")
    print(f"  [META] Episodes: {eps_path.relative_to(local_path)}")
    eps_df = pd.read_parquet(str(eps_path))
    return info, eps_df


def load_all_episode_data(local_path: Path, episode_idx: int,
                           chunk: int | None = None, file: int | None = None) -> pd.DataFrame:
    """Load an episode's frame rows. These harvest datasets can be split
    across MULTIPLE data files (e.g. cup2's data/chunk-000/ has file-000
    through file-004.parquet) -- a large dataset is not guaranteed to be a
    single file-000.parquet. Pass chunk/file from the episode's own
    data/chunk_index + data/file_index row values to go straight to the
    right file; without them this falls back to guessing file-000, then
    scanning every parquet under data/ (correct, just much slower)."""
    candidates = []
    if chunk is not None and file is not None:
        candidates.append(local_path / "data" / f"chunk-{chunk:03d}" / f"file-{file:03d}.parquet")
    chunk_idx = episode_idx // 500
    candidates += [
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
    all_pq = sorted((local_path / "data").rglob("*.parquet"))
    for p in all_pq:
        df = pd.read_parquet(str(p))
        if episode_idx in df["episode_index"].values:
            return df[df["episode_index"] == episode_idx].sort_values("frame_index").reset_index(drop=True)
    raise RuntimeError(f"Episode {episode_idx} not found in any parquet under {local_path}/data/")


def video_path(local_path: Path, chunk: int = 0, file: int = 0) -> Path:
    """Large harvest datasets split their video across multiple physical
    files (e.g. cup2's video dir has file-000.mp4 through file-004.mp4),
    NOT always a single file-000.mp4 -- chunk/file must come from the
    episode's own videos/{cam}/chunk_index + videos/{cam}/file_index row
    values, or this silently points at the wrong physical file and decodes
    unrelated content (confirmed: cup2 ep149 actually lives in file-002.mp4;
    reading file-000.mp4 at its from_timestamp grabbed a different episode's
    frames entirely)."""
    return local_path / "videos" / VIDEO_CAM / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"


def decode_episode_frames(src_video: Path, start: float, n_frames: int,
                           width: int = FRAME_W, height: int = FRAME_H) -> list[np.ndarray]:
    """Decode exactly n_frames raw RGB24 frames starting at `start` seconds."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.6f}",
        "-i", str(src_video),
        "-frames:v", str(n_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-vcodec", "rawvideo",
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
        raise RuntimeError(f"ffmpeg decode failed on {src_video} @ start={start:.3f}s:\n{stderr.decode()[:1000]}")
    if len(frames) != n_frames:
        raise RuntimeError(
            f"decode_episode_frames: expected exactly {n_frames} frames from "
            f"{src_video} @ start={start:.3f}s, decoded {len(frames)} instead."
        )
    return frames


class ContinuousVideoWriter:
    """One ongoing ffmpeg AV1 encode for the whole output dataset's video --
    no clip splicing (see decode_episode_frames()/module docstring)."""

    def __init__(self, path: Path, fps: int = 30, width: int = FRAME_W, height: int = FRAME_H):
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", "libsvtav1", "-crf", "30", "-g", "2", "-preset", "12",
            "-pix_fmt", "yuv420p",
            str(path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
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


def normalize_array_dtypes(df: pd.DataFrame, target_dtype=None) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            continue
        sample = next((v for v in df[col] if v is not None), None)
        if not isinstance(sample, np.ndarray):
            continue
        dtype = target_dtype or np.float32
        df[col] = df[col].apply(lambda v: v.astype(dtype) if isinstance(v, np.ndarray) else v)
    return df


def upload_to_hf(repo_id: str, out_dir: Path):
    """Delete + recreate the HF dataset repo and upload out_dir's contents.
    Called only with OUTPUT_REPO (Final_Sim_Augmented) -- BASE_REPO
    (Final_Sim) is only ever read, never deleted or reuploaded here. If
    Final_Sim_Augmented already exists from a prior run, this replaces it
    wholesale with the freshly-built version."""
    print(f"  [HF] Uploading {repo_id} …")
    api = HfApi()
    try:
        with_retries(lambda: api.delete_repo(repo_id=repo_id, repo_type="dataset", missing_ok=True),
                     what=f"delete_repo({repo_id})")
        print(f"  [HF] Deleted existing repo, recreating fresh …")
    except Exception as e:
        print(f"  [HF] delete_repo failed, continuing anyway: {e!r}")
    with_retries(lambda: api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True),
                 what=f"create_repo({repo_id})")
    with_retries(
        lambda: api.upload_folder(folder_path=str(out_dir), repo_id=repo_id, repo_type="dataset"),
        what=f"upload_folder({repo_id})", tries=5, base_delay=10.0,
    )
    print(f"  [HF] ✓ Uploaded → https://huggingface.co/datasets/{repo_id}")

    info_path = out_dir / "meta" / "info.json"
    version_branch = None
    if info_path.exists():
        try:
            version_branch = json.loads(info_path.read_text()).get("codebase_version")
        except Exception as e:
            print(f"  [HF] Could not read codebase_version from {info_path}: {e!r}")
    if version_branch:
        with_retries(
            lambda: api.create_branch(repo_id=repo_id, branch=version_branch, repo_type="dataset", exist_ok=True),
            what=f"create_branch({repo_id}, {version_branch})",
        )
        print(f"  [HF] Created/updated version branch '{version_branch}'")


def build(out_root: Path, dry_run: bool, no_cache: bool):
    print(f"\n{'='*70}\n  add_grid_episodes_to_sim.py\n{'='*70}")

    # ── Load the BASE (Final_Sim, read-only) and every needed harvest source ─
    print("\n[SOURCES] Ensuring all datasets are available …")
    target_path = ensure_local(BASE_REPO, force=no_cache)
    target_info, target_eps = load_source(target_path)
    print(f"  BASE ({BASE_REPO}): {len(target_eps)} existing episodes, "
          f"{target_info.get('total_frames', '?')} frames, {target_info.get('fps', '?')} fps")

    needed_keys = sorted({src for src, _, _ in NEW_EPISODES})
    sources = {"__target__": (target_path, target_info, target_eps)}
    for key in needed_keys:
        repo_id = SOURCE_REPOS[key]
        path = ensure_local(repo_id, force=no_cache)
        info, eps = load_source(path)
        sources[key] = (path, info, eps)
        print(f"  {key:12s} ({repo_id}): {len(eps)} episodes, "
              f"{info.get('total_frames', '?')} frames, {info.get('fps', '?')} fps")

    # ── Sanity-check every requested episode actually exists before touching
    #    any video/encode work (fail fast, not 30 episodes into the encode) ──
    for src_key, orig_idx, note in NEW_EPISODES:
        eps_df = sources[src_key][2]
        if orig_idx not in set(eps_df["episode_index"]):
            raise SystemExit(f"{note}: episode {orig_idx} not found in {SOURCE_REPOS[src_key]} "
                              f"(has {len(eps_df)} episodes, indices "
                              f"{eps_df['episode_index'].min()}..{eps_df['episode_index'].max()})")

    fps = target_info["fps"]
    for key in needed_keys:
        src_fps = sources[key][1].get("fps")
        if src_fps != fps:
            print(f"  [WARN] {key} fps={src_fps} != target fps={fps} — frame timing will be off "
                  f"for episodes pulled from this source unless this is expected.")

    ep_plan = [("__target__", i) for i in range(len(target_eps))] + \
              [(src, idx) for src, idx, _ in NEW_EPISODES]

    print(f"\n[PLAN] {len(target_eps)} existing + {len(NEW_EPISODES)} new = {len(ep_plan)} total episodes")
    for new_idx, (src_key, orig_idx) in enumerate(ep_plan):
        if src_key == "__target__":
            continue
        note = next(n for s, i, n in NEW_EPISODES if s == src_key and i == orig_idx)
        print(f"    ep{new_idx:03d} ← {src_key} ep{orig_idx:03d}   ({note})")

    out_dir = out_root / OUTPUT_REPO.replace("/", "__")
    if out_dir.exists():
        print(f"[OUT] Removing existing {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    out_vid = out_dir / "videos" / VIDEO_CAM / "chunk-000" / "file-000.mp4"
    writer = ContinuousVideoWriter(out_vid, fps=fps)

    data_tables: list[pd.DataFrame] = []
    new_ep_rows: list[dict] = []
    cumulative_frames = 0
    global_frame_idx = 0

    for new_idx, (src_key, orig_idx) in enumerate(ep_plan):
        src_path, src_info, src_eps = sources[src_key]
        src_row = src_eps[src_eps["episode_index"] == orig_idx].iloc[0]
        n_frames = int(src_row["length"])
        vid_start = float(src_row[VIDEO_TS_COL]) if VIDEO_TS_COL in src_eps.columns else (orig_idx * n_frames / fps)
        duration = n_frames / fps

        # Large source datasets split their video (and data) across multiple
        # physical files -- always read the episode's OWN chunk_index/
        # file_index rather than assuming file-000 (confirmed bug: cup2
        # ep149 actually lives in file-002.mp4; from_timestamp is relative
        # to THAT file, not a global offset across files).
        vid_chunk = int(src_row.get(f"videos/{VIDEO_CAM}/chunk_index", 0))
        vid_file = int(src_row.get(f"videos/{VIDEO_CAM}/file_index", 0))
        data_chunk = int(src_row.get("data/chunk_index", 0))
        data_file = int(src_row.get("data/file_index", 0))

        src_vid = video_path(src_path, chunk=vid_chunk, file=vid_file)
        print(f"  [VIDEO] ep{new_idx:03d} ← {src_key} ep{orig_idx:03d}  "
              f"start={vid_start:.3f}s  frames={n_frames}  dur≈{duration:.3f}s  "
              f"(video chunk={vid_chunk} file={vid_file}, data chunk={data_chunk} file={data_file})")
        decoded_frames = decode_episode_frames(src_vid, vid_start, n_frames)
        for frame in decoded_frames:
            writer.write(frame)

        ep_df = load_all_episode_data(src_path, orig_idx, chunk=data_chunk, file=data_file)
        ep_df = normalize_array_dtypes(ep_df)
        actual_n_frames = len(ep_df)
        if actual_n_frames != n_frames:
            print(f"  [WARN] ep{new_idx:03d}: parquet length={n_frames} but actual data "
                  f"rows={actual_n_frames} — using actual row count")
            n_frames = actual_n_frames
        ep_df["episode_index"] = new_idx
        ep_df["frame_index"] = range(len(ep_df))
        if "index" in ep_df.columns:
            ep_df["index"] = range(global_frame_idx, global_frame_idx + len(ep_df))
        data_tables.append(ep_df)

        # 2026-11-24: set to 0 per Ted's explicit preference for full, un-
        # shortened episodes (was 9 -- ~0.3s at 30fps -- in create_augmented_
        # datasets.py, to make the HF web viewer's auto-loop fire before the
        # next episode's frames start playing instead of flashing into them
        # or, on the last episode, freezing at EOF instead of looping). This
        # never touched actual video/data -- only the declared to_timestamp
        # used purely for the viewer's loop point -- so setting it back to 0
        # costs nothing but that cosmetic loop-boundary flash/freeze; no
        # frames are gained or lost in the underlying file either way.
        TO_TS_VIEWER_BUFFER = 0
        TO_TS_COL = VIDEO_TS_COL.replace("/from_timestamp", "/to_timestamp")
        from_ts = cumulative_frames / fps
        to_ts = (cumulative_frames + max(0, n_frames - 1 - TO_TS_VIEWER_BUFFER)) / fps
        dataset_from_index = cumulative_frames
        dataset_to_index = cumulative_frames + n_frames

        chunk_file_cols = {
            "data/chunk_index": 0, "data/file_index": 0,
            f"videos/{VIDEO_CAM}/chunk_index": 0, f"videos/{VIDEO_CAM}/file_index": 0,
            "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0,
        }
        ep_row = {
            "episode_index": new_idx, "length": n_frames,
            VIDEO_TS_COL: from_ts, TO_TS_COL: to_ts,
            "dataset_from_index": dataset_from_index, "dataset_to_index": dataset_to_index,
            **chunk_file_cols,
        }
        skip_cols = {"episode_index", "length", VIDEO_TS_COL, TO_TS_COL,
                     "dataset_from_index", "dataset_to_index", *chunk_file_cols.keys()}
        for col in src_eps.columns:
            if col not in skip_cols:
                ep_row[col] = src_row[col]
        new_ep_rows.append(ep_row)

        cumulative_frames += n_frames
        global_frame_idx += n_frames

    ok = writer.close()
    if not ok:
        raise RuntimeError(f"Video encode failed for {out_vid} — see ffmpeg stderr above.")
    if writer._n != global_frame_idx:
        raise RuntimeError(f"Encoded {writer._n} frames but metadata expects {global_frame_idx}.")

    data_dir = out_dir / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    all_frames = pd.concat(data_tables, ignore_index=True)
    all_frames.to_parquet(str(data_dir / "file-000.parquet"), index=False, compression="snappy")
    print(f"  [DATA] Wrote data/chunk-000/file-000.parquet  ({len(all_frames)} rows)")

    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    eps_chunk_dir = meta_dir / "episodes" / "chunk-000"
    eps_chunk_dir.mkdir(parents=True)
    eps_out = pd.DataFrame(new_ep_rows)
    stats_cols = [c for c in eps_out.columns if c.startswith("stats/")]
    if stats_cols:
        eps_out = eps_out.drop(columns=stats_cols)
        print(f"  [META] Dropped {len(stats_cols)} stats/ columns (schema mismatch across sources)")
    col_order = ["episode_index", VIDEO_TS_COL, "length"] + \
        [c for c in eps_out.columns if c not in ("episode_index", VIDEO_TS_COL, "length")]
    eps_out = eps_out[[c for c in col_order if c in eps_out.columns]]
    eps_out.to_parquet(eps_chunk_dir / "file-000.parquet", index=False)
    print(f"  [META] meta/episodes/chunk-000/file-000.parquet  ({len(eps_out)} episodes)")

    new_info = dict(target_info)
    new_info["total_episodes"] = len(ep_plan)
    new_info["total_frames"] = global_frame_idx
    new_info["total_chunks"] = 1
    new_info["chunks_size"] = 1000
    new_info["splits"] = {"train": f"0:{len(ep_plan)}"}
    new_info["dataset_type"] = "LeRobotDataset"
    _codec_fixed = False
    for key, feat in new_info.get("features", {}).items():
        if key.startswith("observation.images") and isinstance(feat, dict) and "info" in feat:
            if isinstance(feat["info"], dict) and "video.codec" in feat["info"]:
                feat["info"]["video.codec"] = "av1"
                _codec_fixed = True
    if not _codec_fixed:
        print(f"  [META] NOTE: could not find features[*].info['video.codec'] to verify/fix — "
              f"check manually that the declared codec matches AV1.")
    # Task string(s) are left exactly as Final_Sim already had them — this is
    # still the same cylinder-to-bucket sim task, just more spots, so unlike
    # create_augmented_datasets.py's TARGETS (which relabel the task per new
    # dataset) there is nothing to override here.
    (meta_dir / "info.json").write_text(json.dumps(new_info, indent=2))
    print(f"  [META] info.json  total_episodes={len(ep_plan)}  total_frames={global_frame_idx}")

    ref_meta = target_path / "meta"
    for src_file in ref_meta.rglob("*"):
        if src_file.is_file() and src_file.name not in ("info.json",):
            if "episodes" in src_file.parts:
                continue
            rel = src_file.relative_to(ref_meta)
            dst = meta_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_file, dst)

    print(f"\n  ✓ {OUTPUT_REPO} built at {out_dir}  "
          f"({len(target_eps)} from {BASE_REPO} + {len(ep_plan) - len(target_eps)} new = {len(ep_plan)} episodes)")

    if not dry_run:
        upload_to_hf(OUTPUT_REPO, out_dir)
    else:
        print(f"  [DRY RUN] Skipping upload for {OUTPUT_REPO}")

    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="Build Final_Sim_Augmented = Final_Sim (read-only base) + curated grid-harvest episodes.")
    parser.add_argument("--dry-run", action="store_true", help="Build locally, skip HF upload")
    parser.add_argument("--no-cache", action="store_true", help="Force re-download all source datasets")
    parser.add_argument("--list", action="store_true", help="Just print the planned additions and exit")
    parser.add_argument("--out-dir", type=str, default=str(Path.home() / "augmented_datasets"),
                         help="Directory for the built dataset (default: ~/augmented_datasets)")
    args = parser.parse_args()

    if args.list:
        print(f"Base (read-only):  {BASE_REPO}")
        print(f"Output (new):      {OUTPUT_REPO}")
        print(f"Appending {len(NEW_EPISODES)} episodes on top of the base dataset's own:")
        for src, idx, note in NEW_EPISODES:
            print(f"  {src:12s} ep{idx:03d}   {note}")
        return

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = build(out_root, dry_run=args.dry_run, no_cache=args.no_cache)

    print(f"\n{'='*70}\n  Done!\n{'='*70}")
    print(f"  {OUTPUT_REPO}  (base {BASE_REPO} untouched)")
    print(f"    local: {out_dir}")
    if not args.dry_run:
        print(f"    hub:   https://huggingface.co/datasets/{OUTPUT_REPO}")
    print()


if __name__ == "__main__":
    main()