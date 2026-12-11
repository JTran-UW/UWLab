# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2021-2026, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, Holiday Robotics
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from RSL-RL Project (BSD-3-Clause license),
# with modifications by Holiday Robotics (BSD-3-Clause license).

from __future__ import annotations

import inspect
import os
import time
import torch

from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_symmetry_config
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import check_nan
from rsl_rl.utils.logger import Logger
from rsl_rl_flashsac.algorithms import FlashSAC
from rsl_rl_flashsac.utils import resolve_callable


class OffPolicyRunner(OnPolicyRunner):
    """Off-policy runner for training with FlashSAC.

    Inherits checkpointing, policy export, and multi-GPU setup from the upstream
    :class:`rsl_rl.runners.OnPolicyRunner`; overrides construction (to resolve FlashSAC
    classes) and the learning loop (off-policy update cadence and windowed logging).
    """

    alg: FlashSAC
    """The FlashSAC algorithm."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the runner, algorithm, and logging stack."""
        self.env = env
        self.cfg = train_cfg
        self.device = device

        # Setup multi-GPU training if enabled
        self._configure_multi_gpu()

        # Query observations from the environment for algorithm construction
        obs = self.env.get_observations()

        # Resolve the symmetry augmentation config (injects the env under symmetry_cfg["env"])
        # before algorithm construction, matching the official rsl_rl PPO/OnPolicyRunner pattern.
        self.cfg["algorithm"] = resolve_symmetry_config(self.cfg["algorithm"], self.env)

        # Create the algorithm (classes resolved from rsl_rl_flashsac first, then rsl_rl)
        alg_class: type[FlashSAC] = resolve_callable(self.cfg["algorithm"]["class_name"])  # type: ignore
        self.alg = alg_class.construct_algorithm(obs, self.env, self.cfg, self.device)

        # Create the logger; extras_episode_window needs a patched rsl_rl Logger (stock rsl_rl logs per iteration)
        logger_kwargs = {}
        if "extras_episode_window" in inspect.signature(Logger.__init__).parameters:
            logger_kwargs["extras_episode_window"] = self.cfg.get("extras_episode_window", self.env.num_envs)
        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=self.env.cfg,
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
            # one env step per iteration: average episode extras over the last num_envs finished episodes
            **logger_kwargs,
        )

        self.current_learning_iteration = 0
        self.start_training = self.cfg.get("start_training", 0)
        self.log_interval = self.cfg.get("log_interval", 20)
        # Training wall-clock bookkeeping (persisted into checkpoints for time-axis eval curves)
        self._wall_time_offset = 0.0
        self._learn_start_time: float | None = None
        self.loaded_wall_time: float | None = None

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run the learning loop for the specified number of iterations."""
        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.alg.train_mode()

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Initialize the logging writer
        self.logger.init_logging_writer()

        self._learn_start_time = time.time()

        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations

        # A non-positive save_interval derives ~10 checkpoints per run (9 periodic + final)
        save_interval = self.cfg["save_interval"]
        if save_interval <= 0:
            save_interval = max(1, num_learning_iterations // 10)

        # Off-policy iterations are short (typically one env step); logging is windowed
        # over `log_interval` iterations to keep console output and writer traffic sane.
        window_collect_time = 0.0
        window_learn_time = 0.0
        window_iters = 0

        for it in range(start_it, total_it):
            start = time.time()
            # Rollout under no_grad (NOT inference_mode: the compiled actor forward uses CUDA
            # graphs, and inference-mode tensors interacting with the CUDA-graph memory pool
            # corrupt its liveness bookkeeping — the official FlashSAC also samples under no_grad)
            with torch.no_grad():
                for _ in range(self.cfg["num_steps_per_env"]):
                    warm = self.alg.can_start_training() or not self.cfg.get("random_warmup", True)
                    actions = self.alg.act(obs) if warm else self.alg.act_random(obs)
                    next_obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    if self.cfg.get("check_for_nan", True):
                        check_nan(next_obs, rewards, dones)
                    next_obs, rewards, dones = (
                        next_obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )
                    self.alg.process_env_step(next_obs, rewards, dones, extras)
                    self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards=None)
                    obs = next_obs

                stop = time.time()
                collect_time = stop - start
                start = stop

            # Update policy (the algorithm additionally gates on the replay buffer warm-up)
            loss_dict = self.alg.update() if it >= self.start_training else {}

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            window_collect_time += collect_time
            window_learn_time += learn_time
            window_iters += 1

            dump_path = os.environ.get("FLASHSAC_DUMP_REPLAY")
            if dump_path and it - start_it + 1 == int(os.environ.get("FLASHSAC_DUMP_ITERS", "60")):
                self._dump_replay(dump_path)
                return

            # Log information
            if (it % self.log_interval == 0) or (it == total_it - 1):
                # Pass per-iteration averages so the logger's FPS stays correct...
                avg_collect = window_collect_time / window_iters
                avg_learn = window_learn_time / window_iters
                self.logger.log(
                    it=it,
                    start_it=start_it,
                    total_it=total_it,
                    collect_time=avg_collect,
                    learn_time=avg_learn,
                    loss_dict=loss_dict,
                    learning_rate=self.alg.actor_learning_rate,
                    action_std=self.alg.get_policy().output_std,
                    rnd_weight=None,
                )
                # ...and correct the logger's running totals for the skipped iterations
                # (logger.log() accumulates one iteration's steps/time per call).
                if self.logger.writer is not None:
                    collection_size = self.cfg["num_steps_per_env"] * self.env.num_envs * self.gpu_world_size
                    self.logger.tot_timesteps += collection_size * (window_iters - 1)
                    self.logger.tot_time += (window_collect_time + window_learn_time) - (avg_collect + avg_learn)
                    self.logger.writer.add_scalar("Policy/temperature", self.alg.alpha, it)
                    # Cumulative environment steps (all envs, all ranks) — usable as an
                    # alternative x-axis for sample-efficiency curves in W&B.
                    self.logger.writer.add_scalar("Train/env_steps", self.logger.tot_timesteps, it)
                    self.logger.writer.add_scalar("Train/wall_time", self._elapsed_wall_time(), it)
                window_collect_time = 0.0
                window_learn_time = 0.0
                window_iters = 0

            # Save model
            if self.logger.writer is not None and it % save_interval == 0 and (it != 0 or save_interval == 1):
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

        # Save the final model after training and stop the logging writer
        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))  # type: ignore
            self.logger.stop_logging_writer()

    def export_history_encoder_to_jit(self, path: str, filename: str = "history_encoder.pt") -> None:
        """Export the policy's history encoder (Estimator variant) as a TorchScript file."""
        policy = self.alg.get_policy()
        if not hasattr(policy, "history_encoder_as_jit"):
            raise AttributeError(f"{type(policy).__name__} has no history encoder; nothing to export.")
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        jit_module = policy.history_encoder_as_jit().to("cpu")  # type: ignore[operator]
        scripted = torch.jit.script(jit_module)
        scripted.save(os.path.join(path, filename))

    def _elapsed_wall_time(self) -> float:
        """Cumulative training wall-clock seconds (across resumes)."""
        running = time.time() - self._learn_start_time if self._learn_start_time is not None else 0.0
        return self._wall_time_offset + running

    def _dump_replay(self, path: str, num_envs: int = 16) -> None:
        """Save image groups exactly as stored in the replay buffer (env-major time series) plus one training mini-batch."""
        rb, ne = self.alg.replay_buffer, self.env.num_envs
        steps = min(rb._num_in_buffer, rb._max_length) // ne
        # FLASHSAC_DUMP_ENV_IDS="0,20,1": dump these envs instead of the first num_envs
        ids_env = os.environ.get("FLASHSAC_DUMP_ENV_IDS")
        env_ids = [int(i) for i in ids_env.split(",")] if ids_env else list(range(num_envs))
        series = lambda v: v[: steps * ne].view(steps, ne, *v.shape[1:])[:, env_ids].clone().cpu()
        img_keys = [k for k, v in rb._observations.items() if v.dim() >= 4]
        batch = self.alg._sample_batch()
        n_exp = getattr(self.alg, "num_expert", 0) if getattr(self.alg, "expert_buffer", None) is not None else 0
        extra = {"action": series(rb._actions)}
        if os.environ.get("FLASHSAC_DUMP_POLICY"):
            # live policy's pre-tanh mean / std on every dumped state (eager actor, as in act())
            from tensordict import TensorDict

            alg = self.alg
            rows = (torch.arange(steps)[:, None] * ne + torch.tensor(env_ids)[None]).flatten()
            with torch.no_grad():
                td = TensorDict(
                    {k: v[rows.to(v.device)].to(alg.device) for k, v in rb._observations.items()},
                    batch_size=[rows.numel()],
                )
                if hasattr(alg, "_encode"):
                    td = alg._feature_td(alg._encode(td, alg.encoder))
                mean, std = alg.actor.get_mean_and_std(alg.actor.flatten_obs(td), training=False)
            extra["policy_mean"] = mean.view(steps, len(env_ids), -1).cpu()
            extra["policy_std"] = std.view(steps, len(env_ids), -1).cpu()
        torch.save(
            {
                **extra,
                "obs": {k: series(rb._observations[k]) for k in img_keys},
                "reward": series(rb._rewards),
                "terminated": series(rb._terminateds),
                "truncated": series(rb._truncateds),
                "dtype": str(rb._obs_storage_dtype),
                "num_envs": ne,
                "steps": steps,
                "start_idx": rb._current_idx,
                "env_ids": env_ids,
                "n_step": rb._n_step,
                "batch": {k: batch["observation"][k][:64].cpu() for k in img_keys},
                "batch_expert": (
                    {k: batch["observation"][k][-min(n_exp, 64) :].cpu() for k in img_keys} if n_exp else {}
                ),
            },
            path,
        )
        print(f"[dump_replay] {steps} steps x envs {env_ids} of {img_keys} ({rb._obs_storage_dtype}) -> {path}")

    def save(self, path: str, infos: dict | None = None) -> None:
        """Save the models and training state, including the elapsed training wall time."""
        saved_dict = self.alg.save()
        saved_dict["iter"] = self.current_learning_iteration
        saved_dict["infos"] = infos
        saved_dict["wall_time"] = self._elapsed_wall_time()
        torch.save(saved_dict, path)
        self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        """Load the models and training state, restoring the wall-time offset when present."""
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]
        self.loaded_wall_time = loaded_dict.get("wall_time")
        if self.loaded_wall_time is not None:
            self._wall_time_offset = self.loaded_wall_time
        return loaded_dict["infos"]
