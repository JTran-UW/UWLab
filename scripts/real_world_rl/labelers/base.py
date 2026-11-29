# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Labeler interface: an episode dict (protocol.read_episode) -> per-step reward and success."""

from __future__ import annotations

import numpy as np


class Labeler:
    def label(self, ep: dict) -> tuple[np.ndarray, np.ndarray]:
        """Returns (reward float32 (T,), success uint8 (T,))."""
        raise NotImplementedError


class OracleLabeler(Labeler):
    """Simulator ground truth recorded by the sim backend: the env's own reward (Isaac Lab sums weight x term x
    step_dt) and the progress_context success flag."""

    def label(self, ep: dict) -> tuple[np.ndarray, np.ndarray]:
        assert "info_oracle_reward" in ep, "episode has no oracle labels (not from the sim backend)"
        return ep["info_oracle_reward"].astype(np.float32), ep["info_oracle_success"].astype(np.uint8)


class OperatorLabeler(Labeler):
    """The operator's live success toggle recorded by the real backend (space bar): success where it was on,
    reward = success x success_reward (the sim's success term, weight x step_dt) + optional penalties."""

    def __init__(self, success_reward: float = 0.1, penalty_fn=None, penalties: bool = False):
        if penalties:
            from .penalties import sim_penalties

            penalty_fn = sim_penalties
        self.success_reward, self.penalty_fn = success_reward, penalty_fn

    def label(self, ep: dict) -> tuple[np.ndarray, np.ndarray]:
        assert "info_operator_success" in ep, "episode has no operator labels (not from the real backend)"
        success = ep["info_operator_success"].astype(np.uint8)
        reward = success.astype(np.float32) * self.success_reward
        if self.penalty_fn is not None:
            reward = reward + self.penalty_fn(ep).astype(np.float32)
        return reward, success


def make_labeler(cfg: dict) -> Labeler:
    kind = cfg["type"]
    params = {k: v for k, v in cfg.items() if k not in ("type", "runtime", "gpu", "env_vars", "poll", "idle_timeout")}
    if kind == "oracle":
        return OracleLabeler()
    if kind == "operator":
        return OperatorLabeler(**params)
    if kind == "vlm":
        from .vlm import VLMLabeler, protocol_frames

        return VLMLabeler(frames_fn=protocol_frames, **params)
    raise ValueError(f"unknown labeler type {kind!r}")
