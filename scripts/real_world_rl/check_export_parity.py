# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parity of the learner's published TorchScript (live actor + encoder) vs the original modules, on recorded obs.

Loads <checkpoint> into a Learner built from <agent_yaml> exactly like learner.py --init_checkpoint, then compares the
deterministic env action of (a) the original live modules on GPU, (b) build_stochastic_policy on CPU at batch 1 (as the
actor runs it), (c) the original EMA modules if present. Optionally checks an exported policy_ts.pt against the
parity_rollout.npz actions it was recorded with.

    python check_export_parity.py --agent_yaml <params/agent.yaml> --checkpoint <model.pt> --rollout parity_rollout.npz
        [--export policy_ts.pt]
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learner import Learner  # noqa: E402

from uwlab_rl.flashsac.export import ExportedPolicy, _plain, build_stochastic_policy  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent_yaml", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--rollout", required=True)
    p.add_argument("--export", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tol", type=float, default=1e-3)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with open(a.agent_yaml) as f:
        cfg = yaml.unsafe_load(f)
    alg_cfg = cfg["algorithm"]
    alg_cfg["learning_rate_decay_steps"] = 1000
    alg_cfg["expert_buffer_path"] = ""
    alg_cfg["replay_buffer_size"] = 1024
    alg_cfg["use_compile"] = False
    alg_cfg.pop("image_aug", None)  # newer-tree key (false = off); this FlashSAC has no such argument
    alg_cfg["aux_group"] = ""  # real obs carry no aux group (as recipe_1env.yaml)
    cfg["logger"] = "tensorboard"
    z = np.load(a.rollout)
    image = torch.from_numpy(z["image"].reshape(-1, *z["image"].shape[2:]))
    state = torch.from_numpy(z["state"].reshape(-1, z["state"].shape[-1]))
    print(f"[parity] {image.shape[0]} recorded obs, image {tuple(image.shape[1:])}, state {state.shape[1]}", flush=True)

    with tempfile.TemporaryDirectory() as root:
        learner = Learner(root, cfg, None, device=a.device, image_shape=tuple(image.shape[1:]), state_dim=state.shape[1])
        learner.load_init(a.checkpoint)
        alg = learner.alg
        print(f"[parity] loaded {a.checkpoint}; policy_ema {alg.policy_ema}, ema actor {alg.ema_actor is not None}",
              flush=True)
        ts = learner.policy()

        def original(encoder, actor, device=a.device):
            m = copy.deepcopy(ExportedPolicy(_plain(encoder), _plain(actor))).to(device).eval()
            with torch.no_grad():
                return torch.cat([m(image[i:i + 64].to(device), state[i:i + 64].to(device)).cpu()
                                  for i in range(0, len(image), 64)])

        live = original(alg.encoder, alg.actor)
        with torch.no_grad():
            ts_out = torch.cat([ts(image[i:i + 1], state[i:i + 1]) for i in range(len(image))])
        live_cpu = original(alg.encoder, alg.actor, "cpu")
        rows = [("live: published TorchScript (CPU, batch 1) vs original (CPU)", (ts_out - live_cpu).abs().max().item()),
                ("live: published TorchScript (CPU, batch 1) vs original (GPU, fp32)", (ts_out - live).abs().max().item())]
        if alg.ema_actor is not None:
            ema = original(alg.ema_encoder, alg.ema_actor)
            rec = torch.from_numpy(z["action_env"].reshape(-1, live.shape[1]))
            rows.append(("ema: original (GPU) vs recorded action_env", (ema - rec).abs().max().item()))
            rows.append(("live vs ema (weights differ; for scale)", (live - ema).abs().max().item()))
        if a.export:
            ex = torch.jit.load(a.export).eval()
            with torch.no_grad():
                ex_out = torch.cat([ex(image[i:i + 64], state[i:i + 64]) for i in range(0, len(image), 64)])
            rec = torch.from_numpy(z["action_env"].reshape(-1, ex_out.shape[1]))
            rows.append((f"export {os.path.basename(a.export)} (CPU) vs recorded action_env", (ex_out - rec).abs().max().item()))
    scale = float(np.abs(z["action_env"]).max())
    for name, err in rows:
        print(f"[parity] {name}: max |diff| {err:.3e} env units", flush=True)
    print(f"[parity] (|recorded action| max {scale:.2f})", flush=True)
    ok = rows[0][1] < a.tol
    print(f"[parity] live publish {'PASS' if ok else 'FAIL'} (tol {a.tol:g})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
