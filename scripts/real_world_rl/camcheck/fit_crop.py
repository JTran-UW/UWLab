# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit a real camera's crop window ('scale,cx,cy' = real px per sim px, center) so the gripper silhouette in the real
frames matches a sim render at the same joints (camera rigidly mounted on the gripper: the gripper is pose-invariant).

    python fit_crop.py --sim <render npz> --cam wrist_camera --frames <png ...> [--sim_res 64] [--init 7.1875,322.3,230.8]

Silhouette = dark pixels (gripper) after per-image Otsu, compared at 128 px; coarse-to-fine grid over scale / cx / cy.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

N = 128


def crop_resize(img, crop, size):
    """Same as the deploy crop: windows past the frame replicate the edge rows / columns."""
    x0, y0, x1, y1 = crop
    h, w = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def window_crop(scale, cx, cy, sim_res=64):
    half = sim_res / 2 * scale
    return tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))


def dark(img):
    """Gripper pixels: dark (per-image Otsu) and not green (peg / hole)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    i = img.astype(int)
    green = (i[..., 1] > i[..., 0] + 12) & (i[..., 1] > i[..., 2] - 5)
    return (g < t) & ~green


ROI = None  # (y0, y1, x0, x1) fractions of the sim image: compare only there (rigid gripper body)


def iou(a, b):
    if ROI is not None:
        y0, y1, x0, x1 = (int(round(f * N)) for f in ROI)
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    return (a & b).sum() / max((a | b).sum(), 1)


def fit(frames, sim_masks, init, sim_res, fix_scale=False):
    best = (init, -1.0)
    steps = [(0.12, 12.0, 4), (0.04, 4.0, 4), (0.012, 1.0, 4)]
    for ds, dc, k in steps:
        s0, cx0, cy0 = best[0]
        for s in ([s0] if fix_scale else s0 + ds * np.arange(-k, k + 1)):
            for cx in cx0 + dc * np.arange(-k, k + 1):
                for cy in cy0 + dc * np.arange(-k, k + 1):
                    crop = window_crop(s, cx, cy, sim_res)
                    v = np.mean([iou(dark(crop_resize(f, crop, N)), m) for f in frames for m in sim_masks])
                    if v > best[1]:
                        best = ((s, cx, cy), v)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", required=True)
    p.add_argument("--cam", default="wrist_camera")
    p.add_argument("--frames", nargs="+", required=True)
    p.add_argument("--sim_res", type=int, default=64, help="policy resolution the window scale refers to")
    p.add_argument("--init", default="7.1875,322.3,230.8")
    p.add_argument("--overlay", default="")
    p.add_argument("--roi", default="", help="y0,y1,x0,x1 fractions of the sim image (rigid gripper body)")
    p.add_argument("--fix_scale", action="store_true")
    a = p.parse_args()
    global ROI
    ROI = tuple(float(x) for x in a.roi.split(",")) if a.roi else None
    sim = np.load(a.sim)[a.cam]
    sim_masks = [dark(cv2.resize(s, (N, N), interpolation=cv2.INTER_AREA)) for s in sim]
    frames = [cv2.imread(f)[..., ::-1] for f in a.frames]
    init = tuple(float(x) for x in a.init.split(","))
    base = np.mean([iou(dark(crop_resize(f, window_crop(*init, a.sim_res), N)), m) for f in frames for m in sim_masks])
    (s, cx, cy), v = fit(frames, sim_masks, init, a.sim_res, a.fix_scale)
    print(f"[fit] {len(frames)} frames: default window {init} -> IoU {base:.3f}; best scale {s:.4f} cx {cx:.1f} cy {cy:.1f} "
          f"-> IoU {v:.3f}; crop {window_crop(s, cx, cy, a.sim_res)}")
    print(f"[fit] wrist_window: \"{s:.4f},{cx:.1f},{cy:.1f}\"")
    if a.overlay:
        rows = []
        for f in frames[:3]:
            cells = []
            for w in (init, (s, cx, cy)):
                r = crop_resize(f, window_crop(*w, a.sim_res), 256)
                m = cv2.resize(sim[0], (256, 256), interpolation=cv2.INTER_AREA)
                ov = np.zeros_like(r)
                ov[..., 0] = cv2.resize(dark(r).astype(np.uint8) * 255, (256, 256))
                ov[..., 1] = cv2.resize(dark(m).astype(np.uint8) * 255, (256, 256))
                cells += [r, ((r.astype(int) + m.astype(int)) // 2).astype(np.uint8), ov, np.full((256, 4, 3), 255, np.uint8)]
            rows.append(np.concatenate(cells, 1))
        cv2.imwrite(a.overlay, np.concatenate(rows, 0)[..., ::-1])


if __name__ == "__main__":
    main()
