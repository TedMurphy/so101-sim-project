#!/usr/bin/env python3
"""
verify_new_episode_starts.py
=============================
Diagnoses "the new episodes are missing their beginning" by decoding each
NEW_EPISODES entry's first frame TWO different ways from the same source
video and comparing them:

  1. FAST   -- exactly what add_grid_episodes_to_sim.py's
     decode_episode_frames() does: `-ss <t> -i <video>` (seek in the
     demuxer BEFORE opening the input -- fast, but can be inaccurate
     depending on keyframe placement/decoder).
  2. HYBRID -- `-ss <t-2s> -i <video> -ss <+2s> ...` (coarse seek before
     the input to get close cheaply, then a second, fine -ss AFTER the
     input, which forces ffmpeg to decode-and-discard the few frames in
     between to land on the EXACT target timestamp). This is the
     standard "fast + accurate" pattern and serves as ground truth here.

If FAST and HYBRID agree (frames pixel-identical or very close), the seek
itself is fine and the missing-beginning symptom is coming from somewhere
else (e.g. the source episode's own from_timestamp metadata). If they
disagree, FAST is landing at the wrong spot in the source video -- that's
the bug, and the fix is to switch add_grid_episodes_to_sim.py's
decode_episode_frames() to the HYBRID method for these source videos.

Also saves a side-by-side first-frame PNG per checked episode so the
difference (if any) can be seen directly, and prints the AV1 keyframe
timestamps ffprobe finds right around the target, as extra context on
whether sparse keyframes are the cause.

Usage:
    python3 verify_new_episode_starts.py              # check every entry
    python3 verify_new_episode_starts.py --limit 3    # just the first 3 (faster)

Run this from the same machine/conda env as add_grid_episodes_to_sim.py
(it imports that file directly, and reuses its already-downloaded HF
cache -- no new downloads needed). Paste the full printed output back,
plus the saved PNGs if anything looks off.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

import add_grid_episodes_to_sim as base  # same directory


def ffprobe_keyframes_near(video: Path, target: float, window: float = 3.0):
    """Print AV1 keyframe (pict_type=I) timestamps within `window` seconds
    of `target`, for context on keyframe spacing around the seek point.
    Uses -of json + tries both pts_time/pkt_pts_time field names, since
    which one ffprobe emits (or whether it emits timing at all per-frame)
    varies by ffmpeg version."""
    import json as _json
    start = max(0.0, target - window)
    cmd = [
        "ffprobe", "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "frame=pts_time,pkt_pts_time,pict_type",
        "-of", "json",
        "-read_intervals", f"{start}%+{window*2}",
        str(video),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
        frames = _json.loads(out).get("frames", [])
    except Exception as e:
        print(f"      [ffprobe failed: {e!r}]")
        return
    rows = []
    for f in frames:
        t = f.get("pts_time", f.get("pkt_pts_time"))
        pict = f.get("pict_type", "?")
        if t is None:
            continue
        rows.append((float(t), pict))
    keyframes = [r for r in rows if r[1] == "I"]
    print(f"      ffprobe frames in [{start:.3f}, {start+window*2:.3f}]s "
          f"({len(rows)} total, {len(keyframes)} keyframes):")
    for t, pict in rows[:40]:
        marker = "  <-- target" if abs(t - target) < (1 / 30) else ""
        print(f"        t={t:.6f}  pict_type={pict}{marker}")


def decode_one_frame_fast(video: Path, t: float, w: int, h: int) -> np.ndarray:
    cmd = ["ffmpeg", "-y", "-ss", f"{t:.6f}", "-i", str(video),
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-vcodec", "rawvideo", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < w * h * 3:
        raise RuntimeError(f"FAST decode failed @ {t:.3f}s: rc={proc.returncode} "
                            f"stderr_tail={proc.stderr[-500:].decode(errors='replace')}")
    return np.frombuffer(proc.stdout[:w*h*3], dtype=np.uint8).reshape(h, w, 3)


def decode_one_frame_hybrid(video: Path, t: float, w: int, h: int, pre_roll: float = 2.0) -> np.ndarray:
    pre = max(0.0, t - pre_roll)
    fine = t - pre
    cmd = ["ffmpeg", "-y", "-ss", f"{pre:.6f}", "-i", str(video), "-ss", f"{fine:.6f}",
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-vcodec", "rawvideo", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < w * h * 3:
        raise RuntimeError(f"HYBRID decode failed @ {t:.3f}s (pre={pre:.3f}): rc={proc.returncode} "
                            f"stderr_tail={proc.stderr[-500:].decode(errors='replace')}")
    return np.frombuffer(proc.stdout[:w*h*3], dtype=np.uint8).reshape(h, w, 3)


def save_side_by_side(fast: np.ndarray, hybrid: np.ndarray, diff: np.ndarray, out_path: Path):
    from PIL import Image
    h, w, _ = fast.shape
    canvas = np.zeros((h, w * 3 + 20, 3), dtype=np.uint8)
    canvas[:, :w] = fast
    canvas[:, w+10:2*w+10] = hybrid
    diff_vis = np.clip(diff.astype(np.int32) * 3, 0, 255).astype(np.uint8)
    canvas[:, 2*w+20:3*w+20] = diff_vis
    Image.fromarray(canvas).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Only check the first N entries")
    ap.add_argument("--out-dir", type=str, default=str(Path.home() / "episode_start_check"))
    ap.add_argument("--mismatch-threshold", type=float, default=8.0,
                    help="Mean abs pixel diff (0-255 scale) above which FAST vs HYBRID is flagged MISMATCH")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = base.NEW_EPISODES if args.limit is None else base.NEW_EPISODES[:args.limit]

    print(f"\n{'='*70}\n  verify_new_episode_starts.py  ({len(entries)} entries)\n{'='*70}")

    # Load each needed source's episode metadata once (reuses local HF cache).
    needed_keys = sorted({src for src, _, _ in entries})
    sources = {}
    for key in needed_keys:
        repo_id = base.SOURCE_REPOS[key]
        path = base.ensure_local(repo_id, force=False)
        info, eps = base.load_source(path)
        sources[key] = (path, info, eps)

    n_mismatch = 0
    for i, (src_key, orig_idx, note) in enumerate(entries):
        src_path, src_info, src_eps = sources[src_key]
        src_row = src_eps[src_eps["episode_index"] == orig_idx].iloc[0]
        n_frames = int(src_row["length"])
        vid_start = float(src_row[base.VIDEO_TS_COL])
        video = base.video_path(src_path)

        print(f"\n[{i}] {src_key} ep{orig_idx:03d}  {note}")
        print(f"    video: {video}")
        print(f"    from_timestamp={vid_start:.6f}s  length={n_frames} frames  "
              f"(episode spans [{vid_start:.3f}, {vid_start + n_frames/src_info['fps']:.3f}]s)")

        ffprobe_keyframes_near(video, vid_start)

        try:
            fast = decode_one_frame_fast(video, vid_start, base.FRAME_W, base.FRAME_H)
            hybrid = decode_one_frame_hybrid(video, vid_start, base.FRAME_W, base.FRAME_H)
        except Exception as e:
            print(f"    [ERROR] {e}")
            continue

        diff = np.abs(fast.astype(np.int32) - hybrid.astype(np.int32))
        mean_diff = float(diff.mean())
        verdict = "MISMATCH" if mean_diff > args.mismatch_threshold else "match"
        if verdict == "MISMATCH":
            n_mismatch += 1
        print(f"    FAST vs HYBRID first-frame mean abs diff: {mean_diff:.2f}  -> {verdict}")

        safe_note = note.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "_")
        png_path = out_dir / f"ep{i:02d}_{src_key}_{orig_idx}_{safe_note}.png"
        save_side_by_side(fast, hybrid, diff, png_path)
        print(f"    saved comparison PNG (FAST | HYBRID | diffx3): {png_path}")

    print(f"\n{'='*70}")
    print(f"  Done. {n_mismatch}/{len(entries)} entries MISMATCH (FAST seek landed at the wrong frame).")
    print(f"  PNGs saved under: {out_dir}")
    print(f"{'='*70}\n")
    if n_mismatch:
        print("If entries show MISMATCH: the fix is switching decode_episode_frames() in "
              "add_grid_episodes_to_sim.py (and create_augmented_datasets.py, which uses the "
              "same function) to the HYBRID coarse-seek-before/fine-seek-after pattern used in "
              "decode_one_frame_hybrid() above, then rebuilding Final_Sim_Augmented.")
    else:
        print("All checked entries match -- the FAST seek is landing correctly. The missing-"
              "beginning symptom must be coming from somewhere else (e.g. what from_timestamp "
              "itself says for these episodes, or how the HF viewer is presenting them) -- "
              "paste this full output back and we'll keep digging.")


if __name__ == "__main__":
    main()