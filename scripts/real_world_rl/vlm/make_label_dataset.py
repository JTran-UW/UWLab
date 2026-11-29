# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim episodes with ground-truth success for testing episode labelers (VLM): one 160-step episode per env of an rsl_rl
FlashSAC checkpoint, with high-resolution copies of the policy cameras (same mount and field of view as the real crops).

Writes <out>/ep_XXX/{side,wrist}_TTT.jpg every --stride steps and <out>/ep_XXX/meta.json with the per-step ground truth
(peg position and orientation aligned with the hole, the task's success check). The episode's last step is not recorded:
after it the env has auto-reset, so its frames and state belong to the next episode.

    python make_label_dataset.py --task <vision task> --checkpoint <model.pt> --out <dir> [--num_envs 48] [hydra overrides]
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=48)
parser.add_argument("--res", type=int, default=448, help="Side length of the labeling cameras.")
parser.add_argument("--stride", type=int, default=2, help="Record every k-th step.")
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of the mean (training-like).")
parser.add_argument("--no_visual_rand", action="store_true",
                    help="Nominal real2sim look: matched appearance at range midpoints (no jitter, recolouring, textures, "
                         "sensor noise), renderer exposure 0, camera-pose jitter and interval re-draws off.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import json
import os

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper
from rsl_rl_flashsac.runners import OffPolicyRunner

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.flashsac import make_flashsac_env
from uwlab_rl.flashsac.rgb import _PixelPolicy
from uwlab_tasks.utils.hydra import hydra_task_config

from nominal_visuals import CAMS, nominal_visuals  # noqa: E402


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    if args_cli.no_visual_rand:
        for line in nominal_visuals(env_cfg):
            print(f"[label_dataset] nominal visuals: {line}", flush=True)
    for name in CAMS:
        cam = getattr(env_cfg.scene, name)
        setattr(env_cfg.scene, f"{name}_label", cam.replace(prim_path=cam.prim_path + "_label", width=args_cli.res,
                                                            height=args_cli.res))
    agent_cfg.algorithm.expert_buffer_path = ""
    agent_cfg.algorithm.replay_buffer_size = 4 * args_cli.num_envs
    agent_cfg.algorithm.buffer_min_length = args_cli.num_envs
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
    actor = runner.alg.get_policy().eval()
    env_units = isinstance(actor, _PixelPolicy)
    assert not (args_cli.stochastic and env_units), "--stochastic needs a FlashSACActor policy"

    def policy(o):
        a = actor(o, stochastic_output=True) if args_cli.stochastic else actor(o)
        return (a - env.action_bias) / env.action_scale if env_units else a

    base = env.unwrapped
    cmd = base.command_manager.get_term("task_command")
    reset_term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    names = [rt.replace("Object", "").replace("EEGrasped", "") for rt in
             base.event_manager.get_term_cfg("reset_from_reset_states").params["reset_types"]]
    task_id = reset_term.task_id.clone().cpu().numpy()
    sensors = [base.scene.sensors[f"{n}_label"] for n in CAMS]
    horizon, n = int(base.max_episode_length), base.num_envs
    os.makedirs(args_cli.out, exist_ok=True)
    aligned = np.zeros((horizon, n), dtype=bool)
    alive = np.ones(n, dtype=bool)
    term_step = np.full(n, -1)
    frames_steps = []
    obs = env.get_observations()
    with torch.no_grad():
        for t in range(horizon):
            obs, _, dones, _ = env.step(policy(obs))
            if t == horizon - 1:
                break  # post-reset state
            term = dones.bool().cpu().numpy()
            term_step[term & alive] = t
            alive &= ~term
            aligned[t] = (cmd.orientation_aligned & cmd.position_aligned).cpu().numpy() & alive
            if t % args_cli.stride == 0:
                frames_steps.append(t)
                for name, s in zip(("side", "wrist"), sensors):
                    rgb = s.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
                    for i in range(n):
                        d = os.path.join(args_cli.out, f"ep_{i:03d}")
                        os.makedirs(d, exist_ok=True)
                        Image.fromarray(rgb[i]).save(os.path.join(d, f"{name}_{t:03d}.jpg"), quality=92)
    T = horizon - 1
    for i in range(n):
        succ = aligned[:T, i]
        first = int(np.argmax(succ)) if succ.any() else None
        meta = {"task": args_cli.task, "checkpoint": args_cli.checkpoint, "hydra": hydra_args, "env": i,
                "reset_type": names[int(task_id[i])], "steps": T, "frame_steps": frames_steps,
                "gt_aligned": succ.astype(int).tolist(), "gt_success_any": bool(succ.any()),
                "gt_first_success_step": first, "gt_success_at_end": bool(succ[-1]), "terminated_step": int(term_step[i]),
                "stochastic": args_cli.stochastic, "no_visual_rand": args_cli.no_visual_rand}
        json.dump(meta, open(os.path.join(args_cli.out, f"ep_{i:03d}", "meta.json"), "w"))
    s_any = aligned[:T].any(0)
    print(f"[label_dataset] {n} episodes: success_any {s_any.mean():.3f}, success_at_end {aligned[T - 1].mean():.3f}, "
          f"terminated {(~alive).mean():.3f} -> {args_cli.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
