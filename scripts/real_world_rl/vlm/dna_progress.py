# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""D&A (github.com/memmelma/dna) per-frame task progress on make_label_dataset.py episodes, next to the simulator's
seated flag. Frames are the side | wrist tiles the VLM labeler uses, sampled evenly over the episode.

    python dna_progress.py --dna_path ~/research/ext/dna --data <dataset dir> --out <dir>
        [--model Qwen/Qwen3-VL-8B-Instruct] [--method dna] [--n_frames 16] [--episodes 8]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from labelers.vlm import dataset_frames, tile  # noqa: E402

TASK = ("insert the green peg into the matching hole of the green receptacle block on the table (each frame shows an "
        "external side camera on the left and the robot's wrist camera on the right)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dna_path", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--method", default="dna")
    p.add_argument("--thinking", default="MEDIUM")
    p.add_argument("--n_frames", type=int, default=16)
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--tile", type=int, default=448)
    p.add_argument("--task", default=TASK)
    a = p.parse_args()
    sys.path.insert(0, os.path.expanduser(a.dna_path))
    from dna import DNA

    os.makedirs(a.out, exist_ok=True)
    dna = DNA(model=a.model, method=a.method, thinking=a.thinking, verbose=1)
    for d in sorted(glob.glob(os.path.join(a.data, "ep_*")))[: a.episodes or None]:
        name = os.path.basename(d)
        path = os.path.join(a.out, f"{name}.json")
        if os.path.exists(path):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        fr = dataset_frames(d)
        idx = sorted(set(np.linspace(0, len(fr.steps) - 1, a.n_frames).round().astype(int).tolist()))
        frames = np.stack([np.asarray(tile(*fr.get(k), fr.steps[k], a.tile)) for k in idx])
        t0 = time.time()
        progress = np.asarray(dna.compute_progress(frames, a.task, video_name=name), dtype=float)
        steps = [fr.steps[k] for k in idx]
        rec = {"episode": name, "steps": steps, "progress": progress.tolist(),
               "gt_seated": [bool(meta["gt_aligned"][t]) if t < len(meta["gt_aligned"]) else None for t in steps],
               "gt_success_any": meta["gt_success_any"], "gt_first_success_step": meta["gt_first_success_step"],
               "model": a.model, "method": a.method, "thinking": a.thinking, "task": a.task,
               "seconds": time.time() - t0}
        json.dump(rec, open(path, "w"), indent=1)
        print(f"[dna] {name}: gt first seated {meta['gt_first_success_step']} | progress "
              f"{' '.join(f'{x:.2f}' for x in progress)} ({rec['seconds']:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
