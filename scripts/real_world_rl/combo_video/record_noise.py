# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Roll out a FlashSAC RGB checkpoint, one episode per env, and save high-res copies of the side / wrist policy cameras
(<out>/ep_XXX/{side,wrist}_TTT.jpg) plus per-step seated flags (<out>/rollout.npz).  --stochastic acts with the training
exploration (alg.act); default is the deterministic mean.

    python record.py --task <vision task> --checkpoint <model.pt> --out <dir> [--num_envs 24] [--stochastic] [hydra overrides]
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
parser.add_argument("--num_envs", type=int, default=24)
parser.add_argument("--res", type=int, default=448)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--noisy_rounds", type=int, default=3)
parser.add_argument("--det_rounds", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from rsl_rl_flashsac.runners import OffPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import uwlab_tasks  # noqa: E402, F401
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vlm"))
from nominal_visuals import nominal_visuals  # noqa: E402

CAMS = ("side_camera", "wrist_camera")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    for line in nominal_visuals(env_cfg):
        print(f"[rollout_rec] nominal visuals: {line}", flush=True)
    agent_cfg.algorithm.expert_buffer_path = ""
    agent_cfg.algorithm.replay_buffer_size = 4 * args_cli.num_envs
    agent_cfg.algorithm.buffer_min_length = args_cli.num_envs
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
    alg = runner.alg
    actor = alg.get_policy().eval()
    base = env.unwrapped
    cmd = base.command_manager.get_term("task_command")
    horizon, n = int(base.max_episode_length), base.num_envs
    hid, rounds = {}, []
    alg.actor.post_norm.register_forward_hook(lambda m, i, o: hid.__setitem__("h", o))
    pose = lambda nm: torch.as_tensor(getattr(base.scene[nm].data.root_pose_w, "torch", base.scene[nm].data.root_pose_w))  # noqa: E731
    obs = env.get_observations()
    rt = base.event_manager.get_term_cfg("reset_from_reset_states").func
    print("[rec] state ids", sorted(set(rt.state_id.tolist())), "horizon", horizon, flush=True)
    for r in range(args_cli.noisy_rounds + args_cli.det_rounds):
        noisy = r < args_cli.noisy_rounds
        log = {k: [] for k in ("vs", "f", "h", "mean", "std", "eps", "a", "peg", "hole", "ok", "done")}
        alive = torch.ones(n, dtype=torch.bool, device=base.device)
        left = torch.zeros(n, dtype=torch.long, device=base.device)
        eps = torch.zeros(n, 7, device=base.device)
        with torch.no_grad():
            for t in range(horizon):
                f = alg._encode(obs, alg.encoder)
                mu, sd = alg.actor.get_mean_and_std(f, training=False)
                new = left <= 0  # fresh noise and hold length per env
                eps = torch.where(new[:, None], torch.randn_like(eps), eps)
                left = torch.where(new, 1 + (torch.rand(n, 1, device=base.device) >= alg._zeta_cdf[None]).sum(1).clamp(max=len(alg._zeta_cdf) - 1), left) - 1
                e = eps if noisy else torch.zeros_like(eps)
                a = torch.tanh(mu + sd * e)
                for k, v in (("f", f.half()), ("h", hid["h"].half()), ("mean", mu), ("std", sd), ("eps", e), ("a", a), ("vs", obs["vision_state"]),
                             ("peg", torch.cat([pose("insertive_object")[:, :3] - base.scene.env_origins, pose("insertive_object")[:, 3:]], 1)),
                             ("hole", torch.cat([pose("receptive_object")[:, :3] - base.scene.env_origins, pose("receptive_object")[:, 3:]], 1))):
                    log[k].append(v.detach().clone())
                obs, _, dones, _ = env.step(a)
                ok = cmd.orientation_aligned & cmd.position_aligned & alive & ~dones.bool()
                alive &= ~dones.bool()
                log["ok"].append(ok.clone()); log["done"].append(dones.bool().clone())
        out = {k: torch.stack(v, 1).cpu().numpy() for k, v in log.items()}
        rounds.append(out)
        print(f"[rec] round {r} noisy={noisy} success(ever seated) {int(out['ok'].any(1).sum())}/{n}, seated in last 5 steps {int(out['ok'][:, -6:-1].any(1).sum())}/{n}, lifted {int((out['peg'][:, :, 2].max(1) > 0.05).sum())}/{n}, early dones {int(out['done'][:, :-1].any(1).sum())}, all done at end {bool(out['done'][:, -1].all())}", flush=True)
    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    np.savez_compressed(args_cli.out, noisy=np.repeat(np.arange(len(rounds)) < args_cli.noisy_rounds, n), **{k: np.concatenate([r[k] for r in rounds]) for k in rounds[0]})
    print("[rec] saved", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
