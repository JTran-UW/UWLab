# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic success rate of an rsl_rl FlashSAC checkpoint: every completed episode over ``--rounds`` x horizon
steps, per reset type. An env that terminates on a step is auto-reset inside ``env.step``, so its alignment on that step
belongs to the next episode and is not counted."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Success rate of an rsl_rl FlashSAC checkpoint.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="Output .json.")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--rounds", type=int, default=8)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--stochastic", action="store_true", help="Sample actions (FlashSACActor only) instead of the mean.")
parser.add_argument("--per_state", action="store_true", help="Also report success per reset state (dataset index).")
parser.add_argument("--noise", choices=["mean", "iid", "zeta"], default=None,
                    help="FlashSACRGB rollout actions as in training: tanh(mean), tanh(mean + std * eps) with fresh eps every "
                    "step (on-policy mode), or with eps repeated for zeta-distributed lengths (the SAC act()).")
parser.add_argument("--use_ema", action="store_true", help="Evaluate the checkpoint's EMA policy (FlashSACRGB policy_ema).")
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
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.algorithm.expert_buffer_path = ""
    agent_cfg.algorithm.replay_buffer_size = 4 * args_cli.num_envs
    agent_cfg.algorithm.buffer_min_length = args_cli.num_envs
    if os.environ.get("UWLAB_NOMINAL_VISUALS", "0") == "1":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "real_world_rl", "vlm"))
        from nominal_visuals import nominal_visuals

        for line in nominal_visuals(env_cfg):
            print(f"[eval_success] nominal visuals: {line}")
        if os.environ.get("UWLAB_VISUAL_GAP"):
            from nominal_visuals import apply_visual_gap

            for line in apply_visual_gap(env_cfg, os.environ["UWLAB_VISUAL_GAP"]):
                print(f"[eval_success] visual gap: {line}")
    env = make_flashsac_env(
        gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions, agent_cfg.action_bound,
        agent_cfg.action_bound_scale,
    )
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
    if args_cli.use_ema:
        ckpt = torch.load(args_cli.checkpoint, map_location=agent_cfg.device, weights_only=False)
        runner.alg.actor.load_state_dict(ckpt["ema_actor_state_dict"])
        runner.alg.encoder.load_state_dict(ckpt["ema_encoder_state_dict"])
        print("[eval_success] evaluating the EMA policy", flush=True)
    actor = runner.alg.get_policy().eval()
    env_units = isinstance(actor, _PixelPolicy)

    assert not (args_cli.stochastic and env_units), "--stochastic is implemented for FlashSACActor policies only"

    def policy(o):
        a = actor(o, stochastic_output=True) if args_cli.stochastic else actor(o)
        return (a - env.action_bias) / env.action_scale if env_units else a

    if args_cli.noise is not None:
        from rsl_rl_flashsac.utils.noise import sample_integer_from_cdf

        alg = runner.alg
        state = {"eps": None, "n": 1, "count": 0}

        def policy(o):  # noqa: F811
            mean, std = alg.actor.get_mean_and_std(alg._encode(o, alg.actor_encoder), training=False)
            if args_cli.noise == "mean":
                return torch.tanh(mean)
            if args_cli.noise == "iid" or state["eps"] is None or state["count"] >= state["n"]:
                state["eps"] = torch.randn_like(mean)
                state["n"] = sample_integer_from_cdf(alg._zeta_cdf) if args_cli.noise == "zeta" else 1
                state["count"] = 0
            state["count"] += 1
            return torch.tanh(mean + std * state["eps"])

        print(f"[eval_success] rollout noise: {args_cli.noise} (zeta cdf {alg._zeta_cdf.tolist()[:4]}...)", flush=True)

    base = env.unwrapped
    cmd = base.command_manager.get_term("task_command")
    reset_term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    names = [rt.replace("Object", "").replace("EEGrasped", "") for rt in
             base.event_manager.get_term_cfg("reset_from_reset_states").params["reset_types"]]
    horizon = int(base.max_episode_length)
    obs = env.get_observations()
    task_cur = reset_term.task_id.clone()
    state_cur = reset_term.state_id.clone()
    done_state = []
    succ = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    done_task, done_succ = [], []
    t_start = time.time()
    with torch.no_grad():
        for _ in range(args_cli.rounds * horizon):
            obs, _, dones, _ = env.step(policy(obs))
            term = dones.bool()
            succ |= cmd.orientation_aligned & cmd.position_aligned & ~term
            if term.any():
                done_task.append(task_cur[term].clone())
                done_succ.append(succ[term].clone())
                done_state.append(state_cur[term].clone())
                succ[term] = False
                task_cur[term] = reset_term.task_id[term]
                state_cur[term] = reset_term.state_id[term]
    monitor = getattr(reset_term, "success_monitor", None)
    if monitor is not None:
        print(f"[eval_success] training-metric success monitor (last {monitor.monitored_history_len} per reset type): "
              f"{[round(float(r), 3) for r in monitor.get_success_rate()]}", flush=True)
    rate_sps = args_cli.rounds * horizon * base.num_envs / (time.time() - t_start)
    print(f"[eval_success] rollout steps/s={rate_sps:.0f}", flush=True)
    tasks, wins = torch.cat(done_task).cpu(), torch.cat(done_succ).float().cpu()

    def rate(mask):
        n = int(mask.sum())
        p = float(wins[mask].mean()) if n else float("nan")
        return {"success": p, "n": n, "ci95": 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")}

    result = {"checkpoint": args_cli.checkpoint, "task": args_cli.task, "hydra": hydra_args, "stochastic": args_cli.stochastic,
              "noise": args_cli.noise,
              "use_ema": args_cli.use_ema,
              "overall": rate(torch.ones_like(wins, dtype=torch.bool)),
              "per_reset": {names[k]: rate(tasks == k) for k in range(len(names))}}
    if args_cli.per_state:
        states = torch.cat(done_state).cpu()
        src = reset_term.state_source_index.cpu()
        result["per_state"] = {f"{names[int(reset_term.state_type[g])]}:{int(src[g])}": rate(states == g)
                               for g in states.unique().tolist()}
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    json.dump(result, open(args_cli.out, "w"), indent=1)
    o = result["overall"]
    print(f"[eval_success] overall {o['success']:.3f} +- {o['ci95']:.3f} over {o['n']} episodes", flush=True)
    for k, v in result["per_reset"].items():
        print(f"[eval_success]   {k}: {v['success']:.3f} (n={v['n']})", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
