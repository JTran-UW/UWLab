# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Roll out a FlashSAC RGB checkpoint (one episode per env) and compute the frozen-source (SGFT) backup target of every
transition with the checkpoint itself as the source: E[y_t] = r_t + gamma^N (1 - term_t) (E[Z_src(s', a')] - alpha log pi).

The frozen critic runs in training-mode BN, so all transitions of all envs (up to the episode's last step, whose next obs
is post-reset) are evaluated as ONE batch, like a training mini-batch. Writes <out>/rollout.npz (targets, rewards, seated,
terminations per env and step) and <out>/ep_XXX/{side,wrist}_TTT.jpg (high-res copies of the policy cameras).

    bash run_sif31.sh scripts/real_world_rl/sgft/backup_target_rollout.py --task <vision task> --checkpoint <model.pt>
        --out <dir> [--num_envs 16] [--backup frozen_soft] [--no_visual_rand] [hydra overrides]
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True)
parser.add_argument("--agent", default="flashsac_cfg_entry_point")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--res", type=int, default=448)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--backup", default="frozen_soft", choices=["frozen_soft", "frozen_hard"])
parser.add_argument("--reduce", default="min", choices=["min", "mean"])
parser.add_argument("--n_steps", type=int, default=1, help="N of the target (transitions here are 1-step: keep 1)")
parser.add_argument("--no_visual_rand", action="store_true")
parser.add_argument("--stochastic", action="store_true", help="act with FlashSAC exploration (alg.act) instead of the mean")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from rsl_rl_flashsac.runners import OffPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
import uwlab_tasks  # noqa: F401, E402
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_rl.flashsac.rgb import _PixelPolicy  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vlm"))
from nominal_visuals import CAMS, nominal_visuals  # noqa: E402


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    if args_cli.no_visual_rand:
        for line in nominal_visuals(env_cfg):
            print(f"[backup_target] nominal visuals: {line}", flush=True)
    for name in CAMS:
        cam = getattr(env_cfg.scene, name)
        setattr(env_cfg.scene, f"{name}_label", cam.replace(prim_path=cam.prim_path + "_label", width=args_cli.res,
                                                            height=args_cli.res))
    agent_cfg.algorithm.expert_buffer_path = ""
    agent_cfg.algorithm.replay_buffer_size = 4 * args_cli.num_envs
    agent_cfg.algorithm.buffer_min_length = args_cli.num_envs
    agent_cfg.algorithm.critic_backup = args_cli.backup
    agent_cfg.algorithm.critic_backup_reduce = args_cli.reduce
    agent_cfg.algorithm.n_steps = args_cli.n_steps
    assert args_cli.n_steps == 1, "the recorded transitions are 1-step"
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
    alg = runner.alg
    actor = alg.get_policy().eval()
    assert isinstance(actor, _PixelPolicy)

    base = env.unwrapped
    cmd = base.command_manager.get_term("task_command")
    sensors = [base.scene.sensors[f"{n}_label"] for n in CAMS]
    horizon, n = int(base.max_episode_length), base.num_envs
    T = horizon - 1  # the last step's next obs is the auto-reset obs
    groups = (alg.image_group, alg.state_group)
    obs_buf = {g: [] for g in groups}
    act_buf, rew_buf, term_buf, seated = [], [], [], np.zeros((T, n), dtype=bool)
    alive = np.ones(n, dtype=bool)
    obs = env.get_observations()
    os.makedirs(args_cli.out, exist_ok=True)
    with torch.no_grad():
        for t in range(horizon):
            a = alg.act(obs) if args_cli.stochastic else (actor(obs) - env.action_bias) / env.action_scale
            for g in groups:
                obs_buf[g].append(obs[g].clone())
            nxt, rew, dones, extras = env.step(a)
            if t == T:
                break
            timeouts = extras.get("time_outs", torch.zeros_like(dones)).bool()
            term = dones.bool() & ~timeouts
            act_buf.append(a.clone())
            rew_buf.append(rew.reshape(-1).clone())
            term_buf.append(term.reshape(-1).float())
            alive &= ~dones.bool().cpu().numpy()
            seated[t] = (cmd.orientation_aligned & cmd.position_aligned).cpu().numpy() & alive
            for name, s in zip(("side", "wrist"), sensors):
                rgb = s.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
                for i in range(n):
                    d = os.path.join(args_cli.out, f"ep_{i:03d}")
                    os.makedirs(d, exist_ok=True)
                    Image.fromarray(rgb[i]).save(os.path.join(d, f"{name}_{t:03d}.jpg"), quality=92)
            obs = nxt
        for g in groups:
            obs_buf[g].append(obs[g].clone())  # obs after step T-1 = next obs of the last kept transition

        # one batch over every (env, step) transition: rows ordered step-major
        cur = TensorDict({g: torch.cat(obs_buf[g][:T]) for g in groups}, batch_size=[T * n])
        nxt = TensorDict({g: torch.cat(obs_buf[g][1:T + 1]) for g in groups}, batch_size=[T * n])
        actions = torch.cat(act_buf)
        rewards = torch.cat(rew_buf)
        terminated = torch.cat(term_buf)
        alg.freeze_backup_source()
        both = torch.cat([cur, nxt], dim=0)
        feat, next_feat = alg._encode(both, alg._backup_src["encoder"]).chunk(2, dim=0)
        lp, entropy, _ = alg._frozen_next(feat, next_feat, actions)
        gamma_n = alg.gamma ** alg.n_steps
        probs = alg._compute_td_target(lp, rewards, terminated, entropy, gamma_n, alg.critic.num_bins,
                                       alg.critic.min_v, alg.critic.max_v)
        bins = torch.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins, device=probs.device)
        target = (probs * bins).sum(-1)
        v_next = (lp.exp() * bins).sum(-1)
    shape = (T, n)
    np.savez(os.path.join(args_cli.out, "rollout.npz"), target=target.reshape(shape).cpu().numpy(),
             v_next=v_next.reshape(shape).cpu().numpy(), entropy=entropy.reshape(shape).cpu().numpy(),
             reward=rewards.reshape(shape).cpu().numpy(), terminated=terminated.reshape(shape).cpu().numpy(),
             seated=seated, gamma_n=gamma_n, n_steps=alg.n_steps, alpha=float(alg._backup_src["alpha"]),
             backup=args_cli.backup, reduce=args_cli.reduce, checkpoint=args_cli.checkpoint, task=args_cli.task,
             stochastic=args_cli.stochastic, hydra=" ".join(hydra_args))
    succ = seated.any(0)
    print(f"[backup_target] {n} episodes ({int(succ.sum())} seated), {T} transitions each, n_steps {alg.n_steps}, "
          f"gamma^n {gamma_n:.4f}, alpha {float(alg._backup_src['alpha']):.5f}; target range "
          f"{float(target.min()):.2f}..{float(target.max()):.2f} -> {args_cli.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
