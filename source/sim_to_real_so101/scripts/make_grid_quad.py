#!/usr/bin/env python3
"""
make_grid_quad.py
------------------
Recreate the "real environment" reference grid: a 1cm-square graph-paper
background with the mat/camera-footprint quadrilateral overlaid on top.

Reverse-engineered from Ted's reference image (pixel-measured):
  - Canvas: 2400 x 2100 px  =  80cm x 70cm physical area
  - Scale:  30 px / cm
  - Minor gridlines: every 1cm, 1px wide, color (170,190,205)
  - Major gridlines: every 10cm, 2px wide, color (50,65,80)
  - Background outside the quad: cream  (245,243,235)
  - Background inside the quad:  near-white (253,252,251)
  - Quad outline: orange (220,110,20), ~4px wide

Coordinate convention used here: (0,0) cm = top-left corner of the canvas,
x increases to the right, y increases downward -- plain image/top-left
convention.

Usage:
    python3 make_grid_quad.py --out out.png
    python3 make_grid_quad.py --quad "10.5,10 75.0,10 76.0,59 10.0,59"
"""
from __future__ import annotations
import argparse
from PIL import Image, ImageDraw

# ── Reverse-engineered constants ───────────────────────────────────────────
PX_PER_CM = 30
CANVAS_W_CM = 80.0
CANVAS_H_CM = 70.0
MINOR_STEP_CM = 1
MAJOR_STEP_CM = 10

COLOR_BG_OUTSIDE = (245, 243, 235)
COLOR_BG_INSIDE = (253, 252, 251)
COLOR_MINOR = (170, 190, 205)
COLOR_MAJOR = (50, 65, 80)
COLOR_QUAD = (220, 110, 20)
MINOR_WIDTH = 1
MAJOR_WIDTH = 2
QUAD_WIDTH = 4

# Default quad corners (cm, top-left-origin): top-left, top-right,
# bottom-right, bottom-left.
DEFAULT_QUAD_CM = [
    (10.5, 10.0),
    (75.0, 10.0),
    (76.0, 59.0),
    (10.0, 59.0),
]


def cm_to_px(pt_cm):
    x_cm, y_cm = pt_cm
    return (x_cm * PX_PER_CM, y_cm * PX_PER_CM)


def render(quad_cm, out_path, canvas_w_cm=CANVAS_W_CM, canvas_h_cm=CANVAS_H_CM):
    w_px = round(canvas_w_cm * PX_PER_CM)
    h_px = round(canvas_h_cm * PX_PER_CM)

    img = Image.new("RGB", (w_px, h_px), COLOR_BG_OUTSIDE)
    draw = ImageDraw.Draw(img)

    # 1. Shade the inside of the quad near-white, before drawing gridlines
    quad_px = [cm_to_px(p) for p in quad_cm]
    draw.polygon(quad_px, fill=COLOR_BG_INSIDE)

    # 2. Minor gridlines (skip positions that coincide with a major line)
    n_minor_x = int(round(canvas_w_cm / MINOR_STEP_CM))
    n_minor_y = int(round(canvas_h_cm / MINOR_STEP_CM))
    for i in range(n_minor_x + 1):
        x_cm = i * MINOR_STEP_CM
        if x_cm % MAJOR_STEP_CM == 0:
            continue
        x_px = x_cm * PX_PER_CM
        draw.line([(x_px, 0), (x_px, h_px)], fill=COLOR_MINOR, width=MINOR_WIDTH)
    for j in range(n_minor_y + 1):
        y_cm = j * MINOR_STEP_CM
        if y_cm % MAJOR_STEP_CM == 0:
            continue
        y_px = y_cm * PX_PER_CM
        draw.line([(0, y_px), (w_px, y_px)], fill=COLOR_MINOR, width=MINOR_WIDTH)

    # 3. Major gridlines (every 10cm), drawn on top of minor lines
    n_major_x = int(round(canvas_w_cm / MAJOR_STEP_CM))
    n_major_y = int(round(canvas_h_cm / MAJOR_STEP_CM))
    for i in range(n_major_x + 1):
        x_px = i * MAJOR_STEP_CM * PX_PER_CM
        draw.line([(x_px, 0), (x_px, h_px)], fill=COLOR_MAJOR, width=MAJOR_WIDTH)
    for j in range(n_major_y + 1):
        y_px = j * MAJOR_STEP_CM * PX_PER_CM
        draw.line([(0, y_px), (w_px, y_px)], fill=COLOR_MAJOR, width=MAJOR_WIDTH)

    # 4. Orange quad outline on top of everything
    closed = quad_px + [quad_px[0]]
    draw.line(closed, fill=COLOR_QUAD, width=QUAD_WIDTH, joint="curve")

    img.save(out_path)
    print(f"Saved {out_path}  ({w_px}x{h_px}px, {canvas_w_cm}x{canvas_h_cm}cm, {PX_PER_CM}px/cm)")


def parse_quad(s):
    pts = []
    for pair in s.split():
        x_str, y_str = pair.split(",")
        pts.append((float(x_str), float(y_str)))
    if len(pts) != 4:
        raise argparse.ArgumentTypeError("quad needs exactly 4 x,y pairs")
    return pts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="grid_quad.png")
    ap.add_argument("--quad", type=parse_quad, default=None,
                     help='4 corner points in cm, top-left-origin, '
                          'as "x1,y1 x2,y2 x3,y3 x4,y4" (TL TR BR BL order)')
    ap.add_argument("--canvas_w_cm", type=float, default=CANVAS_W_CM)
    ap.add_argument("--canvas_h_cm", type=float, default=CANVAS_H_CM)
    args = ap.parse_args()

    quad = args.quad if args.quad is not None else DEFAULT_QUAD_CM
    render(quad, args.out, args.canvas_w_cm, args.canvas_h_cm)