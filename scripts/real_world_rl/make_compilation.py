# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""All episodes of a real-robot session in recording order (kept and discarded), both cameras side by side at full
resolution, sped up, with a banner: episode, kept index, policy version, SUCCESS / FAIL (operator label) or DISCARDED.

    python make_compilation.py --session <session dir> [--speed 4] [--out <mp4>]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GREEN, RED, GREY = (40, 200, 60), (230, 50, 50), (150, 150, 150)


def episodes(session: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(session, "episodes", "ep_*.npz"))):
        idx = int(os.path.basename(f)[3:9])
        ep = protocol.read_episode(session, idx)
        T = ep["action"].shape[0]
        lab = protocol.read_label(session, idx, T) if protocol.ready(session, idx) else None
        n = int(lab["success"].sum()) if lab is not None else int(np.sum(ep.get("info_operator_success", 0)))
        rows.append({"real_id": int(ep["ep_real_episode_id"]), "kept": idx, "policy": int(ep["policy_version"]),
                     "success_steps": n, "end": str(ep["end_reason"]), "T": T})
    path = os.path.join(session, "discarded.jsonl")
    for line in open(path) if os.path.exists(path) else []:
        d = json.loads(line)
        rows.append({"real_id": int(d["real_episode_id"]), "kept": None, "policy": int(d["policy_version"]),
                     "success_steps": None, "end": d.get("end_reason", ""), "T": d.get("steps")})
    return sorted(rows, key=lambda r: r["real_id"])


def banner(w: int, r: dict, n_kept: int, n_succ: int, speed: int) -> np.ndarray:
    img = np.zeros((70, w, 3), np.uint8)
    if r["kept"] is None:
        verdict, color = "DISCARDED", GREY
        what = f"episode {r['real_id']} | policy v{r['policy']} | {r['end']} {r['T']} steps"
    else:
        ok = r["success_steps"] > 0
        verdict, color = ("SUCCESS" if ok else "FAIL"), (GREEN if ok else RED)
        what = (f"episode {r['real_id']} | kept #{r['kept']} | policy v{r['policy']} | {r['end']} {r['T']} steps"
                + (f" | {r['success_steps']} success-labeled" if ok else ""))
    img[:, :8] = color
    cv2.putText(img, verdict, (20, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3, cv2.LINE_AA)
    cv2.putText(img, what, (260, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    rate = f"{n_succ}/{n_kept} kept episodes succeeded so far" + (f" ({100 * n_succ / n_kept:.0f}%)" if n_kept else "")
    cv2.putText(img, f"{rate}   |   {speed}x speed", (260, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
                cv2.LINE_AA)
    return img


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True)
    p.add_argument("--videos", default="", help="default: <actor.env.output_dir>/real_env/videos from the config")
    p.add_argument("--speed", type=int, default=4)
    p.add_argument("--out", default="")
    a = p.parse_args()
    cfg = yaml.safe_load(open(os.path.join(a.session, "config.yaml")))
    vdir = a.videos or os.path.join(REPO, cfg["actor"]["env"]["output_dir"], "real_env", "videos")
    rows = episodes(a.session)
    out = a.out or os.path.join(a.session, f"compilation_{a.speed}x.mp4")
    writer = imageio.get_writer(out, fps=30, codec="libx264", quality=7, macro_block_size=8)
    n_kept = n_succ = n_frames = 0
    t0, missing, index = time.time(), [], []
    for i, r in enumerate(rows):
        cams = [os.path.join(vdir, str(r["real_id"]), f"{c}.mp4") for c in (0, 1)]
        if not all(os.path.exists(c) for c in cams):
            missing.append(r["real_id"])
            continue
        if r["kept"] is not None:
            n_kept += 1
            n_succ += r["success_steps"] > 0
        readers = [imageio.get_reader(c) for c in cams]
        head = None
        start = n_frames / 30.0
        for k, frames in enumerate(zip(*readers)):
            if k % a.speed:
                continue
            row = np.concatenate([np.asarray(f)[..., :3] for f in frames], axis=1)
            if head is None:
                head = banner(row.shape[1], r, n_kept, n_succ, a.speed)
            writer.append_data(np.concatenate([head, row], axis=0))
            n_frames += 1
        for rd in readers:
            rd.close()
        verdict = "DISCARDED" if r["kept"] is None else ("SUCCESS" if r["success_steps"] > 0 else "FAIL")
        index.append(f"{int(start // 60)}:{start % 60:04.1f}  episode {r['real_id']:4d}  "
                     f"{'kept #' + str(r['kept']) if r['kept'] is not None else '':9s} policy v{r['policy']:<4d} {verdict}")
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f"[compile] {i + 1}/{len(rows)} episodes ({time.time() - t0:.0f} s)", flush=True)
    writer.close()
    with open(os.path.splitext(out)[0] + "_index.txt", "w") as f:
        f.write("\n".join(index) + "\n")
    print(f"[compile] {len(rows) - len(missing)} episodes ({n_kept} kept, {n_succ} success) -> {out}"
          + (f"; no video for real ids {missing}" if missing else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
