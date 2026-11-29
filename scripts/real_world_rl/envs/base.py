# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor-side environment interface (numpy only; Python 3.9+), implemented by the sim and real backends."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class StepResult(NamedTuple):
    obs: dict
    """{"image": uint8 (C, H, W), "state": float32 (S,)}; at done the TRUE final obs of the episode."""
    done: bool
    end_reason: str | None
    """At done: "timeout" (max steps; bootstrapped), "terminated" (safety; not bootstrapped) or "aborted"."""
    info: dict
    """Per-step scalars / arrays recorded into the episode file (e.g. oracle_reward, action_env)."""


class RLEnv:
    """One environment driven by the actor with normalized [-1, 1] actions (the replay-buffer action)."""

    image_shape: tuple
    state_dim: int
    action_dim: int
    max_steps: int

    def reset(self) -> dict:
        raise NotImplementedError

    def step(self, action: np.ndarray) -> StepResult:
        raise NotImplementedError

    def episode_info(self) -> dict:
        """Episode-level scalars recorded as ep_<key> (e.g. the real backend's reset pose / operator label)."""
        return {}

    def close(self) -> None:
        pass


def make_env(cfg: dict) -> RLEnv:
    """Build the backend named by ``cfg["type"]``; each backend imports its stack (Isaac, robot) only here."""
    kind = cfg["type"]
    params = {k: v for k, v in cfg.items() if k != "type"}
    if kind == "sim":
        from .sim import SimEnv

        return SimEnv(**params)
    if kind == "fake":
        from .fake import FakeEnv

        return FakeEnv(**params)
    if kind == "real":
        from .real import RealUR5eEnv

        return RealUR5eEnv(**params)
    raise ValueError(f"unknown env type {kind!r}")
