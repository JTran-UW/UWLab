# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic stand-in environment for testing the actor / labeler / learner plumbing without Isaac or a robot."""

from __future__ import annotations

import numpy as np

from .base import RLEnv, StepResult


class FakeEnv(RLEnv):
    """Random uint8 images / float states; episodes end by time-out, or by termination with ``terminate_prob``.
    Records oracle_reward / oracle_success like the sim backend (success after a random step)."""

    def __init__(self, image_shape=(6, 64, 64), state_dim: int = 19, action_dim: int = 7, max_steps: int = 40,
                 terminate_prob: float = 0.01, seed: int = 0, step_delay: float = 0.0):
        self.image_shape, self.state_dim, self.action_dim = tuple(image_shape), state_dim, action_dim
        self.max_steps, self.terminate_prob, self.step_delay = max_steps, terminate_prob, step_delay
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.success_from = 0

    def _obs(self) -> dict:
        return {"image": self.rng.integers(0, 256, size=self.image_shape, dtype=np.uint8),
                "state": self.rng.standard_normal(self.state_dim).astype(np.float32)}

    def reset(self) -> dict:
        self.t = 0
        self.success_from = int(self.rng.integers(self.max_steps // 2, 2 * self.max_steps))
        return self._obs()

    def step(self, action: np.ndarray) -> StepResult:
        assert action.shape == (self.action_dim,) and np.all(np.abs(action) <= 1.0), action
        if self.step_delay:
            import time

            time.sleep(self.step_delay)
        self.t += 1
        success = self.t >= self.success_from
        info = {"oracle_reward": 0.1 * float(success) - 1e-3 * float(np.square(action).sum()),
                "oracle_success": bool(success)}
        if self.rng.random() < self.terminate_prob:
            return StepResult(self._obs(), True, "terminated", info)
        if self.t >= self.max_steps:
            return StepResult(self._obs(), True, "timeout", info)
        return StepResult(self._obs(), False, None, info)
