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
parser.add_argument("--stochastic", action="store_true")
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
        print(f"[combo_video] nominal visuals: {line}", flush=True)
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
    alg = runner.alg
    actor = alg.get_policy().eval()
    base = env.unwrapped
    cmd = base.command_manager.get_term("task_command")
    sensors = [base.scene.sensors[f"{n}_label"] for n in CAMS]
    horizon, n = int(base.max_episode_length), base.num_envs
    T = horizon - 1
    seated = np.zeros((T, n), dtype=bool)
    alive = np.ones(n, dtype=bool)
    obs = env.get_observations()
    os.makedirs(args_cli.out, exist_ok=True)
    with torch.no_grad():
        for t in range(T):
            a = alg.act(obs) if args_cli.stochastic else (actor(obs) - env.action_bias) / env.action_scale
            obs, rew, dones, extras = env.step(a)
            alive &= ~dones.bool().cpu().numpy()
            seated[t] = (cmd.orientation_aligned & cmd.position_aligned).cpu().numpy() & alive
            for name, s in zip(("side", "wrist"), sensors):
                rgb = s.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
                for i in range(n):
                    d = os.path.join(args_cli.out, f"ep_{i:03d}")
                    os.makedirs(d, exist_ok=True)
                    Image.fromarray(rgb[i]).save(os.path.join(d, f"{name}_{t:03d}.jpg"), quality=90)
    np.savez(os.path.join(args_cli.out, "rollout.npz"), seated=seated, alive=alive)
    succ = seated.any(0)
    print(f"[combo_video] {n} episodes, success {int(succ.sum())}/{n}; first seated step per success "
          f"{[int(np.argmax(seated[:, i])) for i in np.where(succ)[0]]}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
