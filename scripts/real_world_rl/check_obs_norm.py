# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How far real observations sit from the policy's training statistics.

Z-scores of the actor's embedder input ([image embed | state embed]) under the embedder BatchNorm running stats (the
policy's effective normalizer), for recorded real rollouts vs the sim parity rollout; plus raw-state z-scores vs sim.

    python check_obs_norm.py --agent_yaml <params/agent.yaml> --checkpoint <model.pt> --sim parity_rollout.npz
        --real <ep1/rollout.npz> [<ep2/rollout.npz> ...] [--live]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learner import Learner  # noqa: E402

from uwlab_rl.flashsac.export import _plain  # noqa: E402

STATE_NAMES = [f"prev_a{i}" for i in range(7)] + [f"q{i}" for i in range(6)] + ["ee_x", "ee_y", "ee_z", "ee_rx", "ee_ry", "ee_rz"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent_yaml", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim", required=True)
    p.add_argument("--real", nargs="+", required=True)
    p.add_argument("--live", action="store_true", help="live weights instead of EMA")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with open(a.agent_yaml) as f:
        cfg = yaml.unsafe_load(f)
    ac = cfg["algorithm"]
    ac.pop("image_aug", None)
    ac.update(learning_rate_decay_steps=1000, expert_buffer_path="", replay_buffer_size=1024, use_compile=False,
              aux_group="")
    cfg["logger"] = "tensorboard"
    z = np.load(a.sim)
    sim_img = z["image"].reshape(-1, *z["image"].shape[2:])
    sim_st = z["state"].reshape(-1, z["state"].shape[-1])
    with tempfile.TemporaryDirectory() as root:
        learner = Learner(root, cfg, None, device="cpu", image_shape=tuple(sim_img.shape[1:]), state_dim=sim_st.shape[1])
        learner.load_init(a.checkpoint)
    alg = learner.alg
    enc = _plain(alg.encoder if a.live else alg.ema_encoder).eval()
    actor = _plain(alg.actor if a.live else alg.ema_actor).eval()
    bn = actor.embedder.norm
    mu, sd = bn.running_mean.cpu(), (bn.running_var.cpu() + bn.eps).sqrt()
    n_img = enc.image_fc.weight.shape[0] if hasattr(enc.image_fc, "weight") else enc.image_fc.w.weight.shape[0]
    print(f"[norm] {'live' if a.live else 'EMA'} weights; embedder BN over {mu.numel()} dims = image {n_img} | state "
          f"{mu.numel() - n_img}", flush=True)

    def zs(img, st):
        with torch.no_grad():
            f = torch.cat([enc(torch.from_numpy(img[i:i + 64]).float(), torch.from_numpy(st[i:i + 64]).float())
                           for i in range(0, len(img), 64)])
        return ((f - mu) / sd).abs().numpy()

    def report(name, img, st):
        zz = zs(img, st)
        zi, zt = zz[:, :n_img], zz[:, n_img:]
        print(f"[norm] {name:22s} n {len(img):5d} | image-embed |z| mean {zi.mean():5.2f} p99 {np.percentile(zi, 99):6.2f} "
              f"max {zi.max():7.2f} | state-embed |z| mean {zt.mean():5.2f} p99 {np.percentile(zt, 99):6.2f} max {zt.max():7.2f}",
              flush=True)

    report("sim parity (reference)", sim_img, sim_st)
    real_img, real_st = [], []
    for path in a.real:
        r = np.load(path)
        real_img.append(r["image"])
        real_st.append(r["state"])
        report(f"real {os.path.basename(os.path.dirname(path))}", r["image"], r["state"])
    real_img, real_st = np.concatenate(real_img), np.concatenate(real_st)
    report("real (all)", real_img, real_st)
    report("real img + sim-like st", real_img, sim_st[np.random.default_rng(0).integers(0, len(sim_st), len(real_img))])
    report("sim img + real state", sim_img[np.random.default_rng(0).integers(0, len(sim_img), len(real_st))], real_st)

    m, s = sim_st.mean(0), sim_st.std(0) + 1e-6
    zr = (real_st - m) / s
    print("[norm] raw state vs sim parity states (z = (real - sim mean) / sim std):", flush=True)
    for i, n in enumerate(STATE_NAMES):
        print(f"   {n:6s} sim {m[i]:7.3f} +- {s[i]:6.3f} | real mean {real_st[:, i].mean():7.3f} range "
              f"[{real_st[:, i].min():7.3f}, {real_st[:, i].max():7.3f}] | |z| mean {np.abs(zr[:, i]).mean():5.2f} "
              f"max {np.abs(zr[:, i]).max():5.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
