# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score the VLM episode labeler against simulator ground truth (make_label_dataset.py output).

    python eval_vlm_labeler.py --data <dataset dir> --out <results dir> [--model_id Qwen/Qwen3.5-9B] [--limit N] [--dry_run]

Per episode it writes <out>/ep_XXX.json (VLM answer + ground truth); reruns skip finished episodes. Summary: success
(peg seated at any point) accuracy / precision / recall / confusion, first-success-step error, end-state accuracy,
tokens and seconds per episode.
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
from labelers.vlm import LocalVLM, VLMLabeler, dataset_frames, tile  # noqa: E402

CAPTIONS = {"seated": "REFERENCE - peg SEATED in the hole (success):",
            "not_seated": "REFERENCE - peg NOT seated (resting on top of / beside the hole; failure):"}


def load_references(data: str, spec: str, size: int) -> tuple[list, set]:
    """'ep_000:158:seated,ep_033:158:not_seated' -> [(tile, caption)], {episodes to leave out of the score}."""
    refs, used = [], set()
    for item in filter(None, spec.split(",")):
        ep, step, kind = item.split(":")
        f = dataset_frames(os.path.join(data, ep))
        k = f.steps.index(int(step))
        side, wrist = f.get(k)
        refs.append((tile(side, wrist, int(step), size), CAPTIONS[kind]))
        used.add(ep)
    return refs, used


def summarize(rows: list) -> str:
    gt = np.array([r["gt_success_any"] for r in rows])
    pr = np.array([r["vlm"]["inserted_at_any_point"] for r in rows])
    tp, tn = int((gt & pr).sum()), int((~gt & ~pr).sum())
    fp, fn = int((~gt & pr).sum()), int((gt & ~pr).sum())
    acc = (tp + tn) / len(rows)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    both = [r for r in rows if r["gt_success_any"] and r["vlm"]["inserted_at_any_point"]]
    err = np.array([r["vlm"]["first_inserted_step"] - r["gt_first_success_step"] for r in both])
    end_acc = np.mean([r["vlm"]["inserted_at_end"] == r["gt_success_at_end"] for r in rows])
    tin = sum(r["usage"]["input_tokens"] for r in rows)
    tout = sum(r["usage"]["output_tokens"] for r in rows)
    sec = sum(r["usage"]["seconds"] for r in rows)
    retries = sum(r["usage"]["retries"] for r in rows)
    lines = [f"{len(rows)} episodes ({int(gt.sum())} succeeded, {int((~gt).sum())} failed in sim)",
             f"success at any point: accuracy {acc:.3f}, precision {prec:.3f}, recall {rec:.3f}  "
             f"[TP {tp} FN {fn} FP {fp} TN {tn}]",
             f"success at end: accuracy {end_acc:.3f}"]
    if len(err):
        lines.append(f"first success step (VLM - sim, n={len(err)}): median {np.median(err):+.0f}, "
                     f"|err| median {np.median(np.abs(err)):.0f}, |err| <= 4 steps {np.mean(np.abs(err) <= 4):.2f}, "
                     f"max |err| {np.abs(err).max():.0f}")
    lines.append(f"tokens in {tin} out {tout}; generation {sec / len(rows):.1f} s/episode; {retries} unparseable replies "
                 f"retried")
    wrong = [f"{r['episode']} (sim {'success' if r['gt_success_any'] else 'fail'}, {r['reset_type']})"
             for r in rows if r["gt_success_any"] != r["vlm"]["inserted_at_any_point"]]
    if wrong:
        lines.append("misclassified: " + ", ".join(wrong))
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model_id", default="Qwen/Qwen3.5-9B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--enable_thinking", action="store_true")
    p.add_argument("--max_new_tokens", type=int, default=1024, help="Raise (e.g. 8192) with --enable_thinking.")
    p.add_argument("--n_frames", type=int, default=12)
    p.add_argument("--no_refine", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry_run", action="store_true", help="Write the request images instead of running the model.")
    p.add_argument("--references", default="", help="e.g. ep_000:158:seated,ep_033:158:not_seated (left out of the score)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    refs, ref_eps = load_references(a.data, a.references, 448)
    eps = [d for d in sorted(glob.glob(os.path.join(a.data, "ep_*"))) if os.path.basename(d) not in ref_eps]
    eps = eps[: a.limit or None]
    vlm = None if a.dry_run else LocalVLM(a.model_id, device=a.device, max_new_tokens=a.max_new_tokens,
                                          enable_thinking=a.enable_thinking)
    rows = []
    for d in eps:
        name = os.path.basename(d)
        path = os.path.join(a.out, f"{name}.json")
        if os.path.exists(path):
            rows.append(json.load(open(path)))
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        lab = VLMLabeler(vlm=vlm, n_frames=a.n_frames, refine=not a.no_refine, references=refs,
                         dry_run_dir=os.path.join(a.out, name) if a.dry_run else None)
        t0 = time.time()
        out = lab.judge(dataset_frames(d))
        row = {"episode": name, "reset_type": meta["reset_type"], "gt_success_any": meta["gt_success_any"],
               "gt_first_success_step": meta["gt_first_success_step"], "gt_success_at_end": meta["gt_success_at_end"],
               "vlm": out, "usage": lab.usage, "seconds": time.time() - t0, "model_id": a.model_id,
               "enable_thinking": a.enable_thinking, "raw": lab.raw}
        if not a.dry_run:
            json.dump(row, open(path, "w"), indent=1)
        rows.append(row)
        print(f"[vlm] {name}: sim {'S' if meta['gt_success_any'] else 'F'}@{meta['gt_first_success_step']} "
              f"vlm {'S' if out['inserted_at_any_point'] else 'F'}@{out['first_inserted_step']} "
              f"({out['confidence']}, {row['seconds']:.0f} s)", flush=True)
    if not a.dry_run:
        s = summarize(rows)
        print(s)
        open(os.path.join(a.out, "summary.txt"), "w").write(s + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
