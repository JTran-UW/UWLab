# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exploration-family feasibility screen: the envs are split into --groups equal groups; group 0 runs the deterministic
FlashSACRGB policy tanh(mean), group g > 0 runs tanh(mean + delta_g(s)) with one fixed perturbation per group:
  bias:     delta = mag * d_g                     (d_g random unit vector in the 7-D pre-tanh action space)
  bias_xyz: delta = mag * d_g                     (d_g random unit vector on the 3 translation dims)
  lowrank:  delta = mag * u_g * (v_g . f~(s))     (u_g unit action direction, v_g unit feature direction, f~ = encoder
                                                    features standardized on the first observation batch)
Directions are seeded by (family, direction index), so batches with different --dir_start are disjoint and reproducible.
Success accounting as eval_success.py (an env's episode counts once it terminates)."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Per-group success under fixed policy perturbations.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="Output .json.")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--rounds", type=int, default=8)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--groups", type=int, default=8)
parser.add_argument("--family", choices=["bias", "bias_xyz", "lowrank"], required=True)
parser.add_argument("--mag", type=float, required=True)
parser.add_argument("--dir_start", type=int, default=0)
parser.add_argument("--calib", type=str, default="", help="lowrank: replay_latest.pt of base-policy episodes (feature stats).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import json
import math
import os
import time

import gymnasium as gym
import torch

from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper
from rsl_rl_flashsac.runners import OffPolicyRunner

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.flashsac import make_flashsac_env
from uwlab_rl.flashsac.rgb import _PixelPolicy
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    assert args_cli.num_envs % args_cli.groups == 0
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.algorithm.expert_buffer_path = ""
    agent_cfg.algorithm.replay_buffer_size = 4 * args_cli.num_envs
    agent_cfg.algorithm.buffer_min_length = args_cli.num_envs
    if os.environ.get("UWLAB_NOMINAL_VISUALS", "0") == "1":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vlm"))
        from nominal_visuals import nominal_visuals

        for line in nominal_visuals(env_cfg):
            print(f"[explore_screen] nominal visuals: {line}")
    env = make_flashsac_env(
        gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions, agent_cfg.action_bound,
        agent_cfg.action_bound_scale,
    )
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
    alg = runner.alg
    dev = alg.device
    G, n = args_cli.groups, args_cli.num_envs
    per = n // G
    group = torch.arange(n, device=dev) // per
    A = env.num_actions
    feat_dim = alg.encoder.out_dim
    U = torch.zeros(G, A, device=dev)
    V = torch.zeros(G, feat_dim, device=dev)
    fam_seed = {"bias": 1, "bias_xyz": 2, "lowrank": 3}[args_cli.family]
    dir_ids = [None] + [args_cli.dir_start + g - 1 for g in range(1, G)]
    for g in range(1, G):
        gen = torch.Generator().manual_seed(1000 * fam_seed + dir_ids[g])
        u = torch.randn(A, generator=gen)
        if args_cli.family == "bias_xyz":
            u[3:] = 0.0
        U[g] = (u / u.norm()).to(dev)
        v = torch.randn(feat_dim, generator=gen)
        V[g] = (v / v.norm()).to(dev)
    stats = {}
    if args_cli.family == "lowrank":
        assert args_cli.calib, "lowrank needs --calib (base-policy replay) for feature statistics"
        rb = torch.load(args_cli.calib, map_location="cpu", weights_only=False, mmap=True)
        N = int(rb["num_in_buffer"])
        idx = torch.randperm(N, generator=torch.Generator().manual_seed(0))[:4096].sort().values
        img, st = rb["observation"][alg.image_group][idx], rb["observation"][alg.state_group][idx]
        with torch.no_grad():
            fc = torch.cat([alg.encoder(img[i:i + 256].to(dev).float(), st[i:i + 256].to(dev).float())
                            for i in range(0, len(idx), 256)])
        stats["mu"], stats["sd"] = fc.mean(0), fc.std(0).clamp(min=1e-6)
        stats["psd"] = (((fc - stats["mu"]) / stats["sd"]) @ V.T).std(0).clamp(min=1e-6)  # (G,) per-direction scale
        print(f"[explore_screen] lowrank calibration on {len(idx)} replay states; projection std "
              f"{[round(float(x), 2) for x in stats['psd'][1:]]}", flush=True)

    def policy(o):
        f = alg._encode(o, alg.encoder)
        mean, _ = alg.actor.get_mean_and_std(f, training=False)
        if args_cli.family == "lowrank":
            proj = (((f - stats["mu"]) / stats["sd"]) * V[group]).sum(-1) / stats["psd"][group]  # unit std on replay
            delta = args_cli.mag * U[group] * proj.unsqueeze(-1)
        else:
            delta = args_cli.mag * U[group]
        return torch.tanh(mean + delta)

    base = env.unwrapped
    cmd = base.command_manager.get_term("task_command")
    horizon = int(base.max_episode_length)
    obs = env.get_observations()
    succ = torch.zeros(n, dtype=torch.bool, device=dev)
    wins = torch.zeros(G, device=dev)
    eps = torch.zeros(G, device=dev)
    t_start = time.time()
    with torch.no_grad():
        for _ in range(args_cli.rounds * horizon):
            obs, _, dones, _ = env.step(policy(obs))
            term = dones.bool()
            succ |= cmd.orientation_aligned & cmd.position_aligned & ~term
            if term.any():
                eps.index_add_(0, group[term], torch.ones(int(term.sum()), device=dev))
                wins.index_add_(0, group[term], succ[term].float())
                succ[term] = False
    rate_sps = args_cli.rounds * horizon * n / (time.time() - t_start)
    res = []
    for g in range(G):
        k, m = float(wins[g]), int(eps[g])
        p = k / m if m else float("nan")
        res.append({"group": g, "dir": dir_ids[g], "success": p, "n": m, "ci95": 1.96 * math.sqrt(p * (1 - p) / m) if m else None,
                    "u": U[g].tolist()})
    out = {"family": args_cli.family, "mag": args_cli.mag, "dir_start": args_cli.dir_start, "hydra": hydra_args,
           "groups": res, "steps_per_s": rate_sps}
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    json.dump(out, open(args_cli.out, "w"), indent=1)
    for r in res:
        print(f"[explore_screen] {args_cli.family} mag {args_cli.mag} group {r['group']} dir {r['dir']}: "
              f"{r['success']:.3f} (n={r['n']})", flush=True)
    print(f"[explore_screen] steps/s={rate_sps:.0f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
