# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TorchScript export of a FlashSAC-RGB policy: deterministic (deployment) and stochastic (real-world RL actor)."""

from __future__ import annotations

import copy
from typing import Tuple

import torch
from torch import nn


def _plain(m: nn.Module) -> nn.Module:
    return getattr(m, "_orig_mod", m)


class ExportedPolicy(nn.Module):
    """(image uint8 [B, C, H, W], state float [B, S]) -> deterministic action in env units: tanh(mean) * scale + bias."""

    def __init__(self, encoder: nn.Module, actor: nn.Module):
        super().__init__()
        self.encoder, self.actor = encoder, actor

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.actor.get_mean_and_std(self.encoder(image.float(), state.float()), training=False)
        return torch.tanh(mean) * self.actor.action_scale + self.actor.action_bias


class _MeanStd(nn.Module):
    def __init__(self, encoder: nn.Module, actor: nn.Module):
        super().__init__()
        self.encoder, self.actor = encoder, actor

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.actor.get_mean_and_std(self.encoder(image.float(), state.float()), training=False)


class StochasticPolicy(nn.Module):
    """``forward``: the deterministic env action (same as :class:`ExportedPolicy`). ``act``: ``FlashSAC.act``'s
    exploration (one Gaussian noise vector held for a zeta-distributed number of steps, same RNG calls in the same
    order), returning (normalized [-1, 1] action as stored in the replay buffer, env action)."""

    def __init__(self, mean_std: nn.Module, action_scale: torch.Tensor, action_bias: torch.Tensor, zeta_cdf: torch.Tensor):
        super().__init__()
        self.mean_std = mean_std
        self.register_buffer("action_scale", action_scale.detach().clone())
        self.register_buffer("action_bias", action_bias.detach().clone())
        self.register_buffer("zeta_cdf", zeta_cdf.detach().clone())
        self.register_buffer("cached_noise", torch.zeros(0, device=zeta_cdf.device))
        self.register_buffer("repeat_n", torch.ones((), dtype=torch.long, device=zeta_cdf.device))
        self.register_buffer("repeat_count", torch.zeros((), dtype=torch.long, device=zeta_cdf.device))

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.mean_std(image, state)
        return torch.tanh(mean) * self.action_scale + self.action_bias

    @torch.jit.export
    def mean_and_std(self, image: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mean_std(image, state)

    @torch.jit.export
    def act(self, image: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.mean_std(image, state)
        if self.cached_noise.shape != mean.shape or bool(self.repeat_count >= self.repeat_n):
            self.cached_noise = torch.randn_like(mean)
            u = torch.rand([], device=self.zeta_cdf.device)
            self.repeat_n = torch.argmax((u < self.zeta_cdf).to(torch.int32)) + 1
            self.repeat_count = torch.zeros_like(self.repeat_count)
        self.repeat_count = self.repeat_count + 1
        action = torch.tanh(mean + std * self.cached_noise)
        return action, action * self.action_scale + self.action_bias

    @torch.jit.export
    def to_env(self, action: torch.Tensor) -> torch.Tensor:
        return action * self.action_scale + self.action_bias


def build_stochastic_policy(alg, image: torch.Tensor, state: torch.Tensor, device: str = "cpu") -> torch.jit.ScriptModule:
    """Script a :class:`StochasticPolicy` from a FlashSACRGB algorithm's current live actor + encoder (copied to
    ``device``; the algorithm is not modified). ``image`` / ``state`` are example inputs for tracing."""
    encoder = copy.deepcopy(_plain(alg.encoder)).to(device).eval().requires_grad_(False)
    actor = copy.deepcopy(_plain(alg.actor)).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        mean_std = torch.jit.trace(_MeanStd(encoder, actor), (image.to(device), state.to(device)), check_trace=False)
    policy = StochasticPolicy(mean_std, actor.action_scale, actor.action_bias, alg._zeta_cdf.to(device))
    return torch.jit.script(policy.eval())
