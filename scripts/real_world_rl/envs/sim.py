# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab backend: the training task (1 env) wrapped exactly as train.py wraps it (make_flashsac_env).

Episodes end by the task's own time_out / terminations; the true final obs comes from the wrapper's
``extras["time_outs_obs"]`` (cached before the auto-reset). info carries the oracle labels (the env's reward,
which Isaac Lab already scales by step_dt, and the progress_context success flag) and the executed env action.
"""

from __future__ import annotations

import argparse

import numpy as np

from .base import RLEnv, StepResult


class SimEnv(RLEnv):
    def __init__(self, task: str, overrides: list | tuple = (), agent_entry: str = "flashsac_cfg_entry_point",
                 device: str = "cuda:0", seed: int = 0, visualizer: str = "none"):
        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        if not any("--enable_cameras" in a.option_strings for a in parser._actions):
            parser.add_argument("--enable_cameras", action="store_true", default=False)
        args = parser.parse_args(["--visualizer", visualizer, "--device", device])
        args.enable_cameras = True
        self._app = AppLauncher(args).app

        import gymnasium as gym
        import torch

        import isaaclab_tasks  # noqa: F401
        import uwlab_tasks  # noqa: F401
        from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper
        from uwlab_rl.flashsac import make_flashsac_env
        from uwlab_tasks.utils.hydra import hydra_task_compose

        self.torch = torch

        @hydra_task_compose(task, agent_entry, list(overrides))
        def compose(env_cfg, agent_cfg):
            return env_cfg, agent_cfg

        env_cfg, agent_cfg = compose()
        env_cfg.scene.num_envs = 1
        env_cfg.seed = seed
        self.env = make_flashsac_env(gym.make(task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                                     agent_cfg.action_bound, agent_cfg.action_bound_scale)
        self.base = self.env.unwrapped
        self.device = self.base.device
        alg = agent_cfg.algorithm
        self.img_g, self.st_g = alg.image_group, alg.state_group
        obs = self.env.get_observations()
        self.image_shape = tuple(obs[self.img_g].shape[1:])
        self.state_dim = int(obs[self.st_g].shape[-1])
        self.action_dim = int(self.env.num_actions)
        self.max_steps = int(self.base.max_episode_length)
        self.action_scale = self.env.action_scale.detach().cpu().numpy()
        self.action_bias = self.env.action_bias.detach().cpu().numpy()
        self._progress = self.base.reward_manager.get_term_cfg("progress_context").func
        robot = self.base.scene["robot"]
        self._robot, self._arm_ids = robot, robot.find_joints(["shoulder.*", "elbow.*", "wrist.*"])[0]
        self._next_obs = None
        # record the env-unit action as the action manager receives it (an auto-reset zeroes action_manager.action)
        am, process = self.base.action_manager, self.base.action_manager.process_action
        self._executed = None

        def capture(action):
            self._executed = action[0].detach().cpu().numpy().copy()
            return process(action)

        am.process_action = capture

    def _np(self, td) -> dict:
        image = td[self.img_g][0].detach().cpu()
        u8 = image.round().clamp(0, 255).to(self.torch.uint8)
        assert self.torch.equal(u8.float(), image.float()), "image obs is not integral 0..255"
        return {"image": u8.numpy(), "state": td[self.st_g][0].detach().cpu().float().numpy()}

    def reset(self) -> dict:
        # after a done the wrapper has already auto-reset: continue from that obs (as training does)
        if self._next_obs is not None:
            obs, self._next_obs = self._next_obs, None
            return obs
        out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return self._np(obs)

    def step(self, action: np.ndarray) -> StepResult:
        a = self.torch.as_tensor(np.asarray(action, dtype=np.float32), device=self.device).view(1, -1)
        obs, rew, dones, extras = self.env.step(a)
        jv = self._robot.data.joint_vel
        jv = jv.torch if hasattr(jv, "torch") else jv
        info = {"oracle_reward": float(rew[0]), "oracle_success": bool(self._progress.success[0]),
                "action_env": self._executed, "qd": jv[0, self._arm_ids].detach().cpu().numpy().astype(np.float64)}
        if not bool(dones[0]):
            return StepResult(self._np(obs), False, None, info)
        timeout = bool(extras["time_outs"][0])
        self._next_obs = self._np(obs)  # post-reset obs = next episode's first obs
        return StepResult(self._np(extras["time_outs_obs"]), True, "timeout" if timeout else "terminated", info)

    def close(self) -> None:
        self.env.close()
        self._app.close()
