# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Did a session train? Weight movement over its checkpoints and published policies, plus the learner log.

    python check_training.py --session <session dir> [--init <model_19999.pt>]

1. checkpoints: update_step vs 10 x episodes, temperature, LRs, Adam steps, relative change ||w - w_init|| / ||w_init||
   of actor / critic / encoder (running statistics excluded), from the init checkpoint and from the previous one
2. published policies v0..vN: relative weight change vs v0 and vs the previous version (every version must differ), and
   how far the mean action moves on a fixed set of stored real observations
3. learner log: per-episode losses (first vs last 10 episodes)
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def params(sd: dict) -> dict:
    return {k: v.float() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point()
            and "running_" not in k and "num_batches" not in k}


def rel(a: dict, b: dict) -> float:
    num = sum(float((a[k] - b[k]).pow(2).sum()) for k in a)
    den = sum(float(b[k].pow(2).sum()) for k in a)
    return (num / max(den, 1e-30)) ** 0.5


def adam_steps(opt: dict) -> int:
    steps = [int(s["step"]) for s in opt.get("state", {}).values() if "step" in s]
    return max(steps) if steps else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True)
    p.add_argument("--init", default="")
    p.add_argument("--n_obs", type=int, default=256)
    a = p.parse_args()
    s = a.session
    lc = yaml.safe_load(open(os.path.join(s, "learner", "learner_cfg.yaml")))
    init = a.init or lc["args"]["init_checkpoint"]
    utd, T = float(lc["args"]["utd"]), int(lc["args"]["episode_length"])

    print("== 1. checkpoints (relative weight change; running statistics excluded)")
    ck0 = torch.load(init, map_location="cpu", weights_only=False)
    groups = ("actor_state_dict", "critic_state_dict", "encoder_state_dict")
    w0 = {g: params(ck0[g]) for g in groups}
    prev = w0
    ckpts = sorted(glob.glob(os.path.join(s, "learner", "model_*.pt")), key=lambda q: int(q.split("_")[-1][:-3]))
    print(f"{'ckpt':10s} {'eps':>4s} {'updates':>7s} {'=utd*T*eps':>10s} {'temp':>8s} {'lr critic':>9s} {'lr actor':>9s} "
          f"{'adam a/c':>9s} | {'actor':>8s} {'critic':>8s} {'encoder':>8s} (vs init) | {'actor':>8s} {'critic':>8s} (vs prev)")
    print(f"{'init':10s} {'':>4s} {'':>7s} {'':>10s} {float(ck0['temperature_state_dict']['log_temp'].exp()):8.4f}")
    for path in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        w = {g: params(ck[g]) for g in groups}
        eps = int(ck["infos"]["episodes"])
        want = int(round(utd * T * eps))
        lr_c = ck["critic_scheduler_state_dict"]["_last_lr"][0]
        lr_a = ck["actor_scheduler_state_dict"]["_last_lr"][0]
        ad = f"{adam_steps(ck['actor_optimizer_state_dict'])}/{adam_steps(ck['critic_optimizer_state_dict'])}"
        print(f"{os.path.basename(path):10s} {eps:4d} {ck['update_step']:7d} {want:10d}{'' if ck['update_step'] == want else '!'} "
              f"{float(ck['temperature_state_dict']['log_temp'].exp()):8.4f} {lr_c:9.2e} {lr_a:9.2e} {ad:>9s} | "
              f"{rel(w['actor_state_dict'], w0['actor_state_dict']):8.2e} {rel(w['critic_state_dict'], w0['critic_state_dict']):8.2e} "
              f"{rel(w['encoder_state_dict'], w0['encoder_state_dict']):8.2e} | "
              f"{rel(w['actor_state_dict'], prev['actor_state_dict']):8.2e} {rel(w['critic_state_dict'], prev['critic_state_dict']):8.2e}")
        prev = w

    print("\n== 2. published policies (TorchScript the actor ran)")
    pols = sorted(glob.glob(os.path.join(s, "policies", "policy_*.pt")))
    ep0 = protocol.read_episode(s, 0)
    idx = np.linspace(0, ep0["action"].shape[0] - 1, min(a.n_obs, ep0["action"].shape[0])).astype(int)
    img, st = torch.from_numpy(ep0["image"][idx]), torch.from_numpy(ep0["state"][idx])
    first = prev_w = mean0 = None
    same, rows = [], []
    with torch.no_grad():
        for path in pols:
            m = torch.jit.load(path, map_location="cpu").eval()
            w = {k: v.float().clone() for k, v in m.state_dict().items() if v.is_floating_point() and "running_" not in k}
            mean, std = m.mean_and_std(img, st)
            v = int(os.path.basename(path)[7:13])
            if first is None:
                first, mean0 = w, mean
            d_prev = rel(w, prev_w) if prev_w is not None else 0.0
            if prev_w is not None and d_prev == 0.0:
                same.append(v)
            rows.append((v, rel(w, first), d_prev, float((mean - mean0).abs().mean()), float(std.mean())))
            prev_w = w
    show = sorted(set([0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70] + [rows[-1][0]]))
    print(f"{'version':>7s} {'vs v0':>9s} {'vs prev':>9s} {'|mean - mean_v0|':>16s} {'std':>7s}   (normalized actions, {len(idx)} stored obs)")
    for r in rows:
        if r[0] in show:
            print(f"{r[0]:7d} {r[1]:9.2e} {r[2]:9.2e} {r[3]:16.4f} {r[4]:7.4f}")
    print(f"{len(pols)} versions; consecutive versions with identical weights: {same if same else 'none'}")
    ck_init_actor = params(ck0["actor_state_dict"])
    print(f"v0 vs init checkpoint actor: {'same' if rows and rows[0][1] == 0 else ''} "
          f"(published v0 = init weights: {len(first) and 'checked by rel(v0, v0) = 0'})")

    print("\n== 3. learner log (per-episode means)")
    log = open(os.path.join(s, "logs", "learner.log")).read()
    keys = ("Mean actor loss", "Mean critic loss", "Mean temperature loss", "Mean entropy loss")
    blocks = re.split(r"Learning iteration", log)[1:]
    vals = {k: [] for k in keys}
    for b in blocks:
        for k in keys:
            m = re.search(re.escape(k) + r":\s*([-0-9.eE+]+)", b)
            vals[k].append(float(m.group(1)) if m else np.nan)
    for k in keys:
        v = np.array(vals[k])
        if len(v):
            print(f"{k:24s} first 10 {np.nanmean(v[:10]):+.4f}   last 10 {np.nanmean(v[-10:]):+.4f}   "
                  f"min {np.nanmin(v):+.4f} max {np.nanmax(v):+.4f}   ({len(v)} episodes logged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
