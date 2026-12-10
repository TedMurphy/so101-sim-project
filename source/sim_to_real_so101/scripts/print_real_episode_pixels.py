#!/usr/bin/env python3
"""print_real_episode_pixels.py — Report the detected cylinder/cup pixel
coordinates for REAL dataset episodes, as a reference for picking new
placement spots by hand.

This does NOT launch Isaac Lab / Isaac Sim — it only needs ffmpeg/ffprobe,
OpenCV and pandas, so it runs fast as plain python (no sim startup cost).

For each requested episode, it reads frame 0 of the episode's overhead
video, runs the exact same HSV-blob detection + parallax correction as
detect_cylinder_in_real() in record_sim_episodes.py / replay_episodes.py /
run_policy_in_sim.py (must stay in sync with those — this is a read-only
reporting copy of that logic, not a new implementation), and prints, for
both the cylinder and the cup:

  - centroid      : raw HSV-blob centroid pixel (before any correction)
  - anchor        : the bounding-box corner used as the parallax-correction
                    anchor (before the pixel offset is added)
  - corrected px  : anchor + offset — THIS is the pixel actually fed into
                    pix2world_real() to get the real-world placement coord.
                    This is "the edge in pixels" to use as a guide: it's
                    exactly the pixel value create_new_episodes.py's
                    --spots argument expects for 'cylCol,cylRow,cupCol,cupRow'.
  - real-world (m): the resulting (X, Y) in the _H_REAL frame

Usage:
    python3 print_real_episode_pixels.py \\
        --real_repo_id Screener2/AnchoredCamera_Final_20261028_141938 \\
        --episodes 0-14

    --real_repo_id   REAL dataset to read (default
                     "Screener2/AnchoredCamera_Final_20261028_141938").
    --episodes       Episode indices: "0-14", "0,3,7", or "all" (default
                     "0-14").
    --csv            Optional path to also write a CSV of the results.
"""

import argparse
import os
import subprocess

import cv2
import numpy as np
import pandas as pd

# ── Same constants as detect_cylinder_in_real() (2026-11-18 tuning) ─────────
_H_REAL = np.array([
    [+1.0172143528975417e-03, -1.0438413127852382e-05, +4.9999998882412910e-03],
    [+0.0000000000000000e+00, +1.0074649824954689e-03, +0.0000000000000000e+00],
    [+0.0000000000000000e+00, -3.1631727276393699e-05, +1.0000000000000000e+00],
], dtype=np.float64)

_CYL_HSV_LO = np.array(( 35,  40,  40), dtype=np.uint8)   # green cylinder
_CYL_HSV_HI = np.array(( 85, 255, 255), dtype=np.uint8)
_CUP_HSV_LO = np.array(( 15,  50,  50), dtype=np.uint8)   # yellow/orange cup
_CUP_HSV_HI = np.array(( 38, 255, 255), dtype=np.uint8)

_CYL_OFF_PX   = round(1.5 * 9.6)
_CUP_X_OFF_PX = round(3.0 * 9.6)  # was 4.5cm; tuned 2026-11-18
_CUP_Y_OFF_PX = round(4.0 * 9.6)  # was 4.5cm; tuned 2026-11-18
_DIL = 4


def pix2world_real(col: float, row: float):
    pt  = np.array([[[float(col), float(row)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, _H_REAL.astype(np.float32))
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def parse_episodes(spec: str, available: list) -> list:
    spec = spec.strip().lower()
    if spec == "all":
        return available
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    missing = [e for e in out if e not in available]
    if missing:
        print(f"[WARN] episodes {missing} not found in dataset (available: {available}) — skipping")
    return [e for e in out if e in available]


def get_video_frame0(real_root: str, episode_idx: int):
    """Mirrors detect_cylinder_in_real()'s video-location + frame-0-read logic."""
    video_path = None
    vid_offset = 0.0
    for pat in [
        f"videos/observation.images.overhead/chunk-000/episode_{episode_idx:06d}.mp4",
        f"videos/observation.images.overhead/chunk-{episode_idx // 500:03d}/episode_{episode_idx:06d}.mp4",
    ]:
        p = os.path.join(real_root, pat)
        if os.path.exists(p):
            video_path = p
            break

    if video_path is None:
        chunk_vid = os.path.join(real_root, "videos/observation.images.overhead/chunk-000/file-000.mp4")
        if os.path.exists(chunk_vid):
            video_path = chunk_vid
            try:
                meta_pq = os.path.join(real_root, "meta/episodes/chunk-000/file-000.parquet")
                ep_meta = pd.read_parquet(meta_pq)
                row = ep_meta[ep_meta["episode_index"] == episode_idx]
                if not row.empty:
                    vid_offset = float(row["videos/observation.images.overhead/from_timestamp"].iloc[0])
            except Exception as e:
                print(f"[WARN] could not read episode timestamp for ep {episode_idx}: {e}")

    if video_path is None:
        raise RuntimeError(f"No video found for episode {episode_idx} under {real_root}")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", video_path],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {probe.stderr[:200]}")
    w, h = map(int, probe.stdout.strip().split(","))

    cmd = ["ffmpeg", "-ss", str(vid_offset), "-i", video_path,
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True)
    expected = w * h * 3
    if r.returncode != 0 or len(r.stdout) != expected:
        raise RuntimeError(f"ffmpeg failed: ret={r.returncode} got={len(r.stdout)} expected={expected}")
    frame = np.frombuffer(r.stdout, dtype=np.uint8).reshape(h, w, 3).copy()
    return frame, w, h


def detect(real_root: str, episode_idx: int) -> dict:
    frame, w, h = get_video_frame0(real_root, episode_idx)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    result = {"episode": episode_idx}

    # ── Cylinder ──────────────────────────────────────────────────────────
    mask = cv2.inRange(hsv, _CYL_HSV_LO, _CYL_HSV_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,   k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) >= 50:
            M = cv2.moments(c)
            if M["m00"] != 0:
                px, py = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                bx, by, bw, bh = cv2.boundingRect(c)
                bx += _DIL; by += _DIL; bw -= 2 * _DIL; bh -= 2 * _DIL
                if py >= 240:
                    a_col, a_row = bx + bw, by
                    c_col, c_row = a_col - _CYL_OFF_PX, a_row + _CYL_OFF_PX
                else:
                    a_col, a_row = bx + bw, by + bh
                    c_col, c_row = a_col - _CYL_OFF_PX, a_row - _CYL_OFF_PX
                wx, wy = pix2world_real(c_col, c_row)
                result.update({
                    "cyl_centroid": (px, py), "cyl_anchor": (a_col, a_row),
                    "cyl_corrected_px": (c_col, c_row), "cyl_world_m": (round(wx, 4), round(wy, 4)),
                })
    if "cyl_centroid" not in result:
        result.update({"cyl_centroid": None, "cyl_anchor": None, "cyl_corrected_px": None, "cyl_world_m": None})

    # ── Cup (right half of frame) ─────────────────────────────────────────
    right_hsv = hsv.copy()
    right_hsv[:, :w // 2] = 0
    cup_mask = cv2.inRange(right_hsv, _CUP_HSV_LO, _CUP_HSV_HI)
    cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN,   k)
    cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_DILATE, k)
    cup_contours, _ = cv2.findContours(cup_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cup_contours:
        cc = max(cup_contours, key=cv2.contourArea)
        if cv2.contourArea(cc) >= 50:
            Mc = cv2.moments(cc)
            if Mc["m00"] != 0:
                cup_px, cup_py = int(Mc["m10"] / Mc["m00"]), int(Mc["m01"] / Mc["m00"])
                cbx, cby, cbw, cbh = cv2.boundingRect(cc)
                cbx += _DIL; cby += _DIL; cbw -= 2 * _DIL; cbh -= 2 * _DIL
                if cup_py < 240:
                    a_col, a_row = cbx, cby + cbh
                    c_col, c_row = a_col + _CUP_X_OFF_PX, a_row - _CUP_Y_OFF_PX
                else:
                    a_col, a_row = cbx, cby
                    c_col, c_row = a_col + _CUP_X_OFF_PX, a_row + _CUP_Y_OFF_PX
                wx, wy = pix2world_real(c_col, c_row)
                result.update({
                    "cup_centroid": (cup_px, cup_py), "cup_anchor": (a_col, a_row),
                    "cup_corrected_px": (c_col, c_row), "cup_world_m": (round(wx, 4), round(wy, 4)),
                })
    if "cup_centroid" not in result:
        result.update({"cup_centroid": None, "cup_anchor": None, "cup_corrected_px": None, "cup_world_m": None})

    return result


def main():
    parser = argparse.ArgumentParser(description="Report detected cylinder/cup pixel coords for REAL episodes.")
    parser.add_argument("--real_repo_id", type=str, default="Screener2/AnchoredCamera_Final_20261028_141938")
    parser.add_argument("--episodes",     type=str, default="0-14")
    parser.add_argument("--csv",          type=str, default="")
    args = parser.parse_args()

    real_root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{args.real_repo_id}")
    meta_pq = os.path.join(real_root, "meta", "episodes", "chunk-000", "file-000.parquet")
    ep_meta = pd.read_parquet(meta_pq)
    available = sorted(ep_meta["episode_index"].unique().tolist())

    episodes = parse_episodes(args.episodes, available)
    print(f"[INFO] Dataset: {real_root}")
    print(f"[INFO] Reporting {len(episodes)} episode(s): {episodes}\n")

    rows = []
    for ep in episodes:
        try:
            r = detect(real_root, ep)
        except Exception as e:
            print(f"  ep {ep:02d}: FAILED ({e})")
            continue
        rows.append(r)
        cyl_str = (f"centroid={r['cyl_centroid']}  anchor={r['cyl_anchor']}  "
                   f"corrected_px={r['cyl_corrected_px']}  world={r['cyl_world_m']}m"
                   if r["cyl_centroid"] else "NOT DETECTED")
        cup_str = (f"centroid={r['cup_centroid']}  anchor={r['cup_anchor']}  "
                   f"corrected_px={r['cup_corrected_px']}  world={r['cup_world_m']}m"
                   if r["cup_centroid"] else "NOT DETECTED")
        print(f"  ep {ep:02d}")
        print(f"      cylinder: {cyl_str}")
        print(f"      cup     : {cup_str}")

    if args.csv:
        flat = []
        for r in rows:
            flat.append({
                "episode": r["episode"],
                "cyl_centroid_col": r["cyl_centroid"][0] if r["cyl_centroid"] else None,
                "cyl_centroid_row": r["cyl_centroid"][1] if r["cyl_centroid"] else None,
                "cyl_anchor_col": r["cyl_anchor"][0] if r["cyl_anchor"] else None,
                "cyl_anchor_row": r["cyl_anchor"][1] if r["cyl_anchor"] else None,
                "cyl_corrected_col": r["cyl_corrected_px"][0] if r["cyl_corrected_px"] else None,
                "cyl_corrected_row": r["cyl_corrected_px"][1] if r["cyl_corrected_px"] else None,
                "cyl_world_x_m": r["cyl_world_m"][0] if r["cyl_world_m"] else None,
                "cyl_world_y_m": r["cyl_world_m"][1] if r["cyl_world_m"] else None,
                "cup_centroid_col": r["cup_centroid"][0] if r["cup_centroid"] else None,
                "cup_centroid_row": r["cup_centroid"][1] if r["cup_centroid"] else None,
                "cup_anchor_col": r["cup_anchor"][0] if r["cup_anchor"] else None,
                "cup_anchor_row": r["cup_anchor"][1] if r["cup_anchor"] else None,
                "cup_corrected_col": r["cup_corrected_px"][0] if r["cup_corrected_px"] else None,
                "cup_corrected_row": r["cup_corrected_px"][1] if r["cup_corrected_px"] else None,
                "cup_world_x_m": r["cup_world_m"][0] if r["cup_world_m"] else None,
                "cup_world_y_m": r["cup_world_m"][1] if r["cup_world_m"] else None,
            })
        pd.DataFrame(flat).to_csv(args.csv, index=False)
        print(f"\n[CSV] Written → {args.csv}")


if __name__ == "__main__":
    main()