# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Videos of a labeled dataset with every frame annotated by the per-frame VLM judgment (annotate_frames.py output).

    python make_frame_videos.py --data <dataset dir> --frames <annotate_frames out dir> --out <dir> [--fps 5]

Writes <out>/ep_XXX.mp4 per episode and <out>/all_episodes.mp4 (every episode in order, full resolution).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import textwrap

import cv2
import imageio.v2 as imageio
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, GREY, WHITE, YELLOW = (60, 200, 80), (230, 60, 60), (120, 120, 120), (240, 240, 240), (255, 220, 0)
S = 448


def put(img, text, xy, scale=0.55, color=WHITE, thick=1):
    cv2.putText(img, text, xy, FONT, scale, color, thick, cv2.LINE_AA)


def timeline(frames, k, first_vlm, w, h=48):
    img = np.full((h, w, 3), 25, np.uint8)
    n = len(frames)
    x = lambda i: int(90 + i * (w - 100) / max(n - 1, 1))  # noqa: E731
    put(img, "sim GT", (8, 17), 0.45, GREY)
    has_vlm = any(r["vlm"] is not None for r in frames)
    if has_vlm:
        put(img, "VLM frame", (8, 38), 0.45, GREY)
    for i, r in enumerate(frames):
        x0, x1 = x(i), max(x(i) + 1, x(i + 1) if i + 1 < n else x(i) + 4)
        img[6:20, x0:x1] = GREEN if r["gt"] else (70, 70, 70)
        if has_vlm:
            img[27:41, x0:x1] = GREY if r["vlm"] is None else (GREEN if r["vlm"] else (70, 70, 70))
    if first_vlm is not None and first_vlm >= 0:
        i = min(range(n), key=lambda j: abs(frames[j]["step"] - first_vlm))
        cv2.line(img, (x(i), 0), (x(i), h - 1), YELLOW, 1)
    cv2.line(img, (x(k), 0), (x(k), h - 1), WHITE, 2)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--frames", default="", help="annotate_frames.py output; empty = simulator ground truth only")
    p.add_argument("--episodes", type=int, default=0, help="with no --frames: first N episodes of --data")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--all_steps", action="store_true",
                   help="one frame per step recorded in --data (e.g. a stride-1 re-render of the same episodes); the VLM "
                        "answer is held from the latest annotated step <= t")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    every = imageio.get_writer(os.path.join(a.out, "all_episodes.mp4"), fps=a.fps, codec="libx264", quality=7,
                               macro_block_size=8)
    summary = []
    if a.frames:
        docs = [json.load(open(jf)) for jf in sorted(glob.glob(os.path.join(a.frames, "ep_*.json")))]
    else:
        docs = []
        for ed in sorted(glob.glob(os.path.join(a.data, "ep_*")))[: a.episodes or None]:
            meta = json.load(open(os.path.join(ed, "meta.json")))
            docs.append({"episode": os.path.basename(ed), "frame_accuracy": float("nan"), "episode_judge": None,
                         "meta": {k: meta[k] for k in ("gt_success_any", "gt_first_success_step")},
                         "frames": [{"step": t, "gt": bool(meta["gt_aligned"][t]) if t < len(meta["gt_aligned"]) else None,
                                     "vlm": None, "reason": ""} for t in meta["frame_steps"]]})
    for d in docs:
        name, m, fr = d["episode"], d["meta"], d["frames"]
        if a.all_steps:
            meta = json.load(open(os.path.join(a.data, name, "meta.json")))
            ann = {r["step"]: r for r in fr}
            rows, last = [], None
            for t in meta["frame_steps"]:
                last = ann.get(t, last)
                rows.append({"step": t, "gt": bool(meta["gt_aligned"][t]) if t < len(meta["gt_aligned"]) else None,
                             "vlm": None if last is None else last["vlm"],
                             "reason": "" if last is None else last["reason"],
                             "vlm_step": None if last is None else last["step"]})
            fr = rows
        ej = d.get("episode_judge") or {}
        gt_txt = f"SUCCESS, first seated step {m['gt_first_success_step']}" if m["gt_success_any"] else "FAIL (never seated)"
        ej_ok = bool(ej.get("inserted_at_any_point")) == bool(m["gt_success_any"])
        ej_txt = (f"SUCCESS from step {ej.get('first_inserted_step')}" if ej.get("inserted_at_any_point") else "FAIL") \
            if ej else "not run"
        vlm_on = bool(a.frames)
        writer = imageio.get_writer(os.path.join(a.out, f"{name}.mp4"), fps=a.fps, codec="libx264", quality=7,
                                    macro_block_size=8)
        for k, r in enumerate(fr):
            t = r["step"]
            side = cv2.cvtColor(cv2.imread(os.path.join(a.data, name, f"side_{t:03d}.jpg")), cv2.COLOR_BGR2RGB)
            wrist = cv2.cvtColor(cv2.imread(os.path.join(a.data, name, f"wrist_{t:03d}.jpg")), cv2.COLOR_BGR2RGB)
            cams = np.concatenate([cv2.resize(side, (S, S)), cv2.resize(wrist, (S, S))], axis=1)
            head = np.full((128, 2 * S, 3), 18, np.uint8)
            if vlm_on:
                put(head, f"{name}   sim GT: {gt_txt}   |   VLM episode judge: {ej_txt}", (10, 22), 0.5,
                    GREEN if ej_ok else RED)
                put(head, f"episode frame accuracy {d['frame_accuracy']:.2f}", (2 * S - 240, 116), 0.5, GREY)
            else:
                put(head, f"{name}   sim GT: {gt_txt}   |   {a.fps:g} fps = every policy step (10 Hz)", (10, 22), 0.5,
                    GREEN if m["gt_success_any"] else RED)
            agree = r["vlm"] is not None and r["vlm"] == r["gt"]
            put(head, f"step {t:3d}", (10, 58), 0.8, WHITE, 2)
            put(head, f"sim: {'SEATED' if r['gt'] else 'not seated'}", (150, 58), 0.8, GREEN if r["gt"] else GREY, 2)
            if vlm_on:
                vtxt = "?" if r["vlm"] is None else ("SEATED" if r["vlm"] else "not seated")
                put(head, f"VLM: {vtxt}", (430, 58), 0.8, GREEN if r["vlm"] else GREY, 2)
                put(head, "AGREE" if agree else "DISAGREE", (730, 58), 0.8, GREEN if agree else RED, 2)
            held = r.get("vlm_step") is not None and r["vlm_step"] != t
            reason = f"VLM (from step {r['vlm_step']}): {r['reason']}" if held else f"VLM: {r['reason']}"
            for i, line in enumerate(textwrap.wrap(reason, 80)[:2] if vlm_on else []):
                put(head, line, (10, 90 + 24 * i), 0.5, (210, 210, 210))
            img = np.concatenate([head, cams, timeline(fr, k, ej.get("first_inserted_step"), 2 * S)], axis=0)
            writer.append_data(img)
            every.append_data(img)
        writer.close()
        summary.append(f"{name}: sim {'S' if m['gt_success_any'] else 'F'}@{m['gt_first_success_step']}  episode judge "
                       f"{'S' if ej.get('inserted_at_any_point') else 'F'}@{ej.get('first_inserted_step')}  frame acc "
                       f"{d['frame_accuracy']:.2f}")
        print(f"[videos] {summary[-1]}", flush=True)
    every.close()
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
