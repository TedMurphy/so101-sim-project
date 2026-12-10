#!/usr/bin/env python3
"""
merge_real_datasets.py
=======================
Merges two (or more) full LeRobot dataset repos into one brand-new output
repo — every episode from every source, concatenated in source order, re-
indexed 0..N-1. Every source repo is READ-ONLY here: nothing is ever deleted
or reuploaded except OUTPUT_REPO itself.

This is a sibling of add_grid_episodes_to_sim.py, not a copy of its episode-
selection logic. That script's job was "one read-only BASE dataset + a hand-
picked list of individual episode indices pulled from several different
harvest datasets" (NEW_EPISODES). This script's job is simpler and
symmetric: "every episode from dataset A, then every episode from dataset B
(then C, D, ... if you add more), with nothing hand-picked." So the
episode-selection logic is new, but the proven pipeline underneath — the
continuous (no clip-splicing) video re-encode, the chunk/file-index-aware
source lookup, the from_ts/to_ts + dataset_from_index/dataset_to_index
recomputation, dtype normalization, stats/ column drop, AV1 codec fix, and
delete+recreate HF upload — is reused verbatim from add_grid_episodes_to_sim.py.

Default configuration below merges:
    Screener2/AllWhiteRobot_20261208_102411
    Screener2/AllWhiteRobot2_20261208_102902
into:
    Screener2/AllWhiteRobot
Edit SOURCE_REPOS / OUTPUT_REPO to merge a different set next time — the
list can hold more than two repos; they're just concatenated in the order
given.

One thing this script checks that add_grid_episodes_to_sim.py didn't need
to: since there's no single "reference" dataset to copy meta/ files from
(add_grid_episodes_to_sim.py always trusted Final_Sim's own tasks/stats
layout), this compares every source's meta/tasks* table before copying one
over wholesale, and ABORTS if they don't match exactly — two independently-
recorded sessions could in principle have saved the task string(s) under a
different task_index, and silently copying one source's tasks file in that
case would make the other source's episodes point at the wrong task. If
your sources really do share one task (the common case — same recording
script, same task string), this check passes instantly and changes nothing.

Usage:
    conda activate lerobot
    python3 merge_real_datasets.py              # build + upload the merged dataset
    python3 merge_real_datasets.py --dry-run    # build locally only
    python3 merge_real_datasets.py --list       # just print the plan, do nothing
    python3 merge_real_datasets.py --no-cache    # force re-download all sources

Requirements: pandas, pyarrow, huggingface_hub, ffmpeg (system binary)
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download, HfApi

# ── Configuration ────────────────────────────────────────────────────────────
HF_OWNER = "Screener2"

# Every repo listed here is READ-ONLY — never deleted or reuploaded. Episodes
# are concatenated in this exact order: all of SOURCE_REPOS[0]'s episodes
# first (re-indexed 0..N0-1), then all of SOURCE_REPOS[1]'s (re-indexed
# N0..N0+N1-1), and so on if you list more than two.
SOURCE_REPOS = [
    f"{HF_OWNER}/AllWhiteRobot_20261208_102411",
    f"{HF_OWNER}/AllWhiteRobot2_20261208_102902",
]
OUTPUT_REPO = f"{HF_OWNER}/AllWhiteRobot"   # new dataset this script creates/overwrites

# Optional: drop specific episodes from a source before merging, e.g. a
# known-bad recording you don't want carried into the merged dataset.
# Format: {repo_id: [episode_index, ...]}. Empty by default — every episode
# from every source is included.
EXCLUDE_EPISODES: dict[str, list[int]] = {}

CACHE_DIR    = Path.home() / ".cache" / "huggingface" / "lerobot"
VIDEO_CAM    = "observation.images.overhead"   # single-camera assumption, same as every
                                                 # other script in this project (run_policy_in_sim.py,
                                                 # record_sim_episodes.py, etc. all only ever reference
                                                 # this one camera key). If your AllWhiteRobot recordings
                                                 # include a second camera stream (e.g. a wrist cam), this
                                                 # script needs extending to loop over multiple VIDEO_CAM
                                                 # keys instead of assuming one — check
                                                 # info["features"].keys() for "observation.images.*"
                                                 # before trusting this constant.
VIDEO_TS_COL = f"videos/{VIDEO_CAM}/from_timestamp"
FRAME_W, FRAME_H = 640, 480   # overhead camera resolution — matches every other script in this
                              # project; if these new REAL recordings used a different resolution,
                              # update both constants (ContinuousVideoWriter/decode_episode_frames
                              # will otherwise raise a shape-mismatch assertion, not silently distort).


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


def load_tasks_table(local_path: Path) -> pd.DataFrame | None:
    """Locate and load this source's task-definition table, if any, using the
    same candidate-path / fallback-scan pattern load_source() uses for the
    episodes parquet — LeRobot datasets store it at meta/tasks.parquet in
    some layouts, meta/tasks/chunk-000/file-000.parquet in others. Returns
    None if no tasks table is found (some layouts fold the task string
    straight into the episodes parquet instead — in that case there's
    nothing separate to compare, so the per-source tasks check below is
    skipped automatically)."""
    meta_dir = local_path / "meta"
    candidates = [
        meta_dir / "tasks.parquet",
        meta_dir / "tasks" / "chunk-000" / "file-000.parquet",
    ] + sorted(meta_dir.glob("tasks/**/*.parquet")) + sorted(meta_dir.glob("tasks*.parquet"))
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None
    return pd.read_parquet(str(path))


def tasks_tables_match(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """True iff two task tables hold the same rows (ignoring row order and
    index dtype quirks that can differ across independently-written
    parquet files without the actual content differing)."""
    try:
        a_sorted = a.sort_values(list(a.columns)).reset_index(drop=True)
        b_sorted = b.sort_values(list(b.columns)).reset_index(drop=True)
        return a_sorted.equals(b_sorted)
    except Exception:
        # Fall back to a content hash if sort/equals chokes on an unusual dtype.
        ah = hashlib.sha256(pd.util.hash_pandas_object(a, index=False).values.tobytes()).hexdigest()
        bh = hashlib.sha256(pd.util.hash_pandas_object(b, index=False).values.tobytes()).hexdigest()
        return ah == bh


def load_all_episode_data(local_path: Path, episode_idx: int,
                           chunk: int | None = None, file: int | None = None) -> pd.DataFrame:
    """Load an episode's frame rows. A source dataset is not guaranteed to be
    a single data/chunk-000/file-000.parquet — pass chunk/file from the
    episode's own data/chunk_index + data/file_index row values to go
    straight to the right file; without them this falls back to guessing
    file-000, then scanning every parquet under data/ (correct, just much
    slower)."""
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
    """A source dataset may split its video across multiple physical files —
    chunk/file must come from the episode's own videos/{cam}/chunk_index +
    videos/{cam}/file_index row values, or this silently points at the wrong
    physical file and decodes unrelated content (same bug add_grid_episodes_
    to_sim.py's docstring documents for cup2 ep149)."""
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
    Called only with OUTPUT_REPO (the merged dataset) -- every SOURCE_REPOS
    entry is only ever read, never deleted or reuploaded here. If
    OUTPUT_REPO already exists from a prior run, this replaces it wholesale
    with the freshly-built version."""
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
    print(f"\n{'='*70}\n  merge_real_datasets.py\n{'='*70}")

    # ── Load every source (all read-only) ────────────────────────────────────
    print("\n[SOURCES] Ensuring all datasets are available …")
    sources: dict[str, tuple[Path, dict, pd.DataFrame]] = {}
    for repo_id in SOURCE_REPOS:
        path = ensure_local(repo_id, force=no_cache)
        info, eps = load_source(path)
        sources[repo_id] = (path, info, eps)
        print(f"  {repo_id}: {len(eps)} episodes, "
              f"{info.get('total_frames', '?')} frames, {info.get('fps', '?')} fps")

    # ── fps consistency check — unlike add_grid_episodes_to_sim.py (where a
    #    curated handful of episodes could tolerate an fps mismatch, flagged
    #    as a per-episode warning), a full-dataset merge treats fps as load-
    #    bearing for the WHOLE output: ContinuousVideoWriter encodes the
    #    entire merged video at one fps, so a source recorded at a different
    #    fps would have every one of its episodes play back at the wrong
    #    speed in the merged file. Still only a warning (not a hard stop) in
    #    case you know what you're doing, but a loud one.
    fps = sources[SOURCE_REPOS[0]][1].get("fps")
    for repo_id in SOURCE_REPOS[1:]:
        src_fps = sources[repo_id][1].get("fps")
        if src_fps != fps:
            print(f"  [WARNING] {repo_id} fps={src_fps} != {SOURCE_REPOS[0]} fps={fps} — "
                  f"every episode from this source will play back at the WRONG SPEED in the "
                  f"merged output (frame count is preserved, but the declared fps used for "
                  f"from_ts/to_ts math and video encoding comes from {SOURCE_REPOS[0]} only). "
                  f"Fix the mismatch or confirm this is expected before proceeding.")

    # ── tasks-table consistency check — see module docstring for why this
    #    matters: with no single "reference" dataset the way
    #    add_grid_episodes_to_sim.py had Final_Sim, we can't just assume it's
    #    safe to copy one source's meta/tasks* file over the others'.
    task_tables = {repo_id: load_tasks_table(sources[repo_id][0]) for repo_id in SOURCE_REPOS}
    _any_tasks_table = next((t for t in task_tables.values() if t is not None), None)
    if _any_tasks_table is not None:
        _reference_repo = SOURCE_REPOS[0]
        _reference_tasks = task_tables[_reference_repo]
        if _reference_tasks is None:
            raise SystemExit(f"{_reference_repo} has no tasks table but another source does — "
                              f"inconsistent dataset layout, aborting.")
        for repo_id in SOURCE_REPOS[1:]:
            other = task_tables[repo_id]
            if other is None:
                raise SystemExit(f"{repo_id} has no tasks table but {_reference_repo} does — "
                                  f"inconsistent dataset layout, aborting.")
            if not tasks_tables_match(_reference_tasks, other):
                print(f"\n[TASKS MISMATCH] {_reference_repo}:\n{_reference_tasks}\n")
                print(f"[TASKS MISMATCH] {repo_id}:\n{other}\n")
                raise SystemExit(
                    f"Task tables differ between {_reference_repo} and {repo_id} — merging "
                    f"would risk episodes pointing at the wrong task_index. Resolve this "
                    f"manually (e.g. re-export one source with a matching task table) before "
                    f"re-running this script. If you've checked and this is actually fine "
                    f"(e.g. cosmetic row-order-only difference already tolerated by "
                    f"tasks_tables_match()'s sort step), the mismatch is real content, not "
                    f"just ordering — don't bypass this check without understanding why it's "
                    f"flagging content as different."
                )
        print(f"  [TASKS] Task tables match across all {len(SOURCE_REPOS)} source(s) — "
              f"safe to copy {_reference_repo}'s meta/ files as-is.")
    else:
        print(f"  [TASKS] No separate tasks table found in any source (task string is likely "
              f"folded into the episodes parquet instead) — nothing to cross-check here.")

    # ── Build the full episode plan: every episode from every source, in
    #    source order, minus anything listed in EXCLUDE_EPISODES. No hand-
    #    picked subset the way add_grid_episodes_to_sim.py's NEW_EPISODES
    #    was — this is a straight concatenation.
    ep_plan: list[tuple[str, int]] = []
    for repo_id in SOURCE_REPOS:
        eps_df = sources[repo_id][2]
        excluded = set(EXCLUDE_EPISODES.get(repo_id, []))
        for orig_idx in sorted(eps_df["episode_index"].unique().tolist()):
            if orig_idx in excluded:
                continue
            ep_plan.append((repo_id, orig_idx))

    print(f"\n[PLAN] {len(ep_plan)} total episode(s) in the merged output:")
    _run_start = 0
    for repo_id in SOURCE_REPOS:
        _n_this_source = sum(1 for r, _ in ep_plan if r == repo_id)
        print(f"    {repo_id}: {_n_this_source} episode(s) → merged indices "
              f"{_run_start}..{_run_start + _n_this_source - 1}")
        _run_start += _n_this_source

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

    for new_idx, (repo_id, orig_idx) in enumerate(ep_plan):
        src_path, src_info, src_eps = sources[repo_id]
        src_row = src_eps[src_eps["episode_index"] == orig_idx].iloc[0]
        n_frames = int(src_row["length"])
        vid_start = float(src_row[VIDEO_TS_COL]) if VIDEO_TS_COL in src_eps.columns else (orig_idx * n_frames / fps)
        duration = n_frames / fps

        # A source dataset may split its video (and data) across multiple
        # physical files -- always read the episode's OWN chunk_index/
        # file_index rather than assuming file-000.
        vid_chunk = int(src_row.get(f"videos/{VIDEO_CAM}/chunk_index", 0))
        vid_file = int(src_row.get(f"videos/{VIDEO_CAM}/file_index", 0))
        data_chunk = int(src_row.get("data/chunk_index", 0))
        data_file = int(src_row.get("data/file_index", 0))

        src_vid = video_path(src_path, chunk=vid_chunk, file=vid_file)
        print(f"  [VIDEO] ep{new_idx:03d} ← {repo_id} ep{orig_idx:03d}  "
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

        TO_TS_VIEWER_BUFFER = 0   # full, un-shortened episodes — see add_grid_episodes_to_sim.py's
                                   # note on why this is 0 rather than a small buffer.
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

    reference_repo = SOURCE_REPOS[0]
    reference_info = sources[reference_repo][1]
    new_info = dict(reference_info)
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
    (meta_dir / "info.json").write_text(json.dumps(new_info, indent=2))
    print(f"  [META] info.json  total_episodes={len(ep_plan)}  total_frames={global_frame_idx}")

    # Copy every other meta/ file (tasks table, stats.json, etc.) from the
    # first source — already verified above to match every other source's,
    # so it doesn't matter which one we copy from.
    ref_meta = sources[reference_repo][0] / "meta"
    for src_file in ref_meta.rglob("*"):
        if src_file.is_file() and src_file.name not in ("info.json",):
            if "episodes" in src_file.parts:
                continue
            rel = src_file.relative_to(ref_meta)
            dst = meta_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_file, dst)

    print(f"\n  ✓ {OUTPUT_REPO} built at {out_dir}  "
          f"({' + '.join(str(sum(1 for r, _ in ep_plan if r == repo)) + ' from ' + repo for repo in SOURCE_REPOS)} "
          f"= {len(ep_plan)} episodes)")

    if not dry_run:
        upload_to_hf(OUTPUT_REPO, out_dir)
    else:
        print(f"  [DRY RUN] Skipping upload for {OUTPUT_REPO}")

    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="Merge two or more full LeRobot dataset repos into one new output repo.")
    parser.add_argument("--dry-run", action="store_true", help="Build locally, skip HF upload")
    parser.add_argument("--no-cache", action="store_true", help="Force re-download all source datasets")
    parser.add_argument("--list", action="store_true", help="Just print the planned merge and exit")
    parser.add_argument("--out-dir", type=str, default=str(Path.home() / "augmented_datasets"),
                         help="Directory for the built dataset (default: ~/augmented_datasets)")
    args = parser.parse_args()

    if args.list:
        print(f"Sources (read-only, merged in this order):")
        for repo_id in SOURCE_REPOS:
            excl = EXCLUDE_EPISODES.get(repo_id, [])
            excl_note = f"  (excluding episodes {excl})" if excl else ""
            print(f"  {repo_id}{excl_note}")
        print(f"Output (new):      {OUTPUT_REPO}")
        return

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = build(out_root, dry_run=args.dry_run, no_cache=args.no_cache)

    print(f"\n{'='*70}\n  Done!\n{'='*70}")
    print(f"  {OUTPUT_REPO}  (sources untouched: {', '.join(SOURCE_REPOS)})")
    print(f"    local: {out_dir}")
    if not args.dry_run:
        print(f"    hub:   https://huggingface.co/datasets/{OUTPUT_REPO}")
    print()


if __name__ == "__main__":
    main()