# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-frame VLM judgments on a make_label_dataset.py dataset: every recorded frame is asked on its own whether the peg
is seated, next to the simulator ground truth; the episode-level judge (VLMLabeler) also runs once per episode.

    python annotate_frames.py --data <dataset dir> --out <dir> [--model_id Qwen/Qwen3-VL-8B-Instruct]
        [--references ep_000:158:seated,ep_033:158:not_seated --ref_data <dataset dir>] [--limit N]

Writes <out>/ep_XXX.json: frames [{step, gt, vlm, reason}], episode judge, timing. Reruns skip finished episodes.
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
from labelers.vlm import SYSTEM, LocalVLM, VLMLabeler, dataset_frames, tile  # noqa: E402
from eval_vlm_labeler import load_references  # noqa: E402

FRAME_SYSTEM = SYSTEM.replace(
    "You see timesteps of one episode in order.", "You see ONE timestep of an episode.").replace(
    "An episode SUCCEEDS at a timestep when", "The timestep counts as SEATED when")
FRAME_QUESTION = ('Is the peg seated in the hole at this timestep? Answer with only a JSON object, no other text: '
                  '{"reason": "<one short sentence on what you see>", "seated": true|false}')


def parse_frame(text: str) -> dict:
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                out, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(out, dict) and isinstance(out.get("seated"), bool):
                return {"seated": out["seated"], "reason": str(out.get("reason", ""))}
    raise ValueError(f"no valid frame answer in {text[-300:]!r}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model_id", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tile", type=int, default=448)
    p.add_argument("--references", default="")
    p.add_argument("--ref_data", default="", help="dataset holding the reference episodes (default: --data)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no_episode_judge", action="store_true")
    p.add_argument("--shard", default="0/1", help="i/n: this worker takes episodes i, i+n, i+2n, ...")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    refs, _ = load_references(a.ref_data or a.data, a.references, a.tile)
    vlm = LocalVLM(a.model_id, device=a.device, max_new_tokens=160)
    i, n = (int(x) for x in a.shard.split("/"))
    eps = sorted(glob.glob(os.path.join(a.data, "ep_*")))[: a.limit or None][i::n]
    for d in eps:
        name = os.path.basename(d)
        path = os.path.join(a.out, f"{name}.json")
        if os.path.exists(path):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        fr = dataset_frames(d)
        t0 = time.time()
        rows = []
        for k, step in enumerate(fr.steps):
            side, wrist = fr.get(k)
            content = []
            for img, cap in refs:
                content += [{"type": "text", "text": cap}, {"type": "image", "image": img}]
            content += [{"type": "text", "text": f"The timestep to judge (step {step}):"},
                        {"type": "image", "image": tile(side, wrist, step, a.tile)}, {"type": "text", "text": FRAME_QUESTION}]
            text, _ = vlm.generate(FRAME_SYSTEM, content)
            try:
                ans = parse_frame(text)
            except ValueError:
                ans = {"seated": None, "reason": f"unparseable: {text[:200]}"}
            gt = bool(meta["gt_aligned"][step]) if step < len(meta["gt_aligned"]) else None
            rows.append({"step": step, "gt": gt, "vlm": ans["seated"], "reason": ans["reason"]})
        t_frames = time.time() - t0
        episode = None
        if not a.no_episode_judge:
            lab = VLMLabeler(vlm=vlm, references=refs)
            episode = lab.judge(fr)
        ok = [r for r in rows if r["vlm"] is not None and r["gt"] is not None]
        acc = float(np.mean([r["vlm"] == r["gt"] for r in ok])) if ok else float("nan")
        json.dump({"episode": name, "meta": {k: meta[k] for k in ("reset_type", "gt_success_any", "gt_first_success_step",
                                                                 "gt_success_at_end", "terminated_step")},
                   "frames": rows, "episode_judge": episode, "frame_accuracy": acc, "seconds_frames": t_frames,
                   "model_id": a.model_id, "references": a.references}, open(path, "w"), indent=1)
        n_gt = sum(bool(r["gt"]) for r in ok)
        print(f"[frames] {name}: {len(rows)} frames in {t_frames:.0f} s, frame accuracy {acc:.3f} (gt seated {n_gt}, "
              f"vlm seated {sum(bool(r['vlm']) for r in ok)}); episode judge "
              f"{'S' if episode and episode['inserted_at_any_point'] else 'F'}@{episode['first_inserted_step'] if episode else '-'} "
              f"vs gt {'S' if meta['gt_success_any'] else 'F'}@{meta['gt_first_success_step']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
