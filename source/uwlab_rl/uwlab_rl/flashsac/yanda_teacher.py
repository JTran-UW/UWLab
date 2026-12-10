# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen FlashSAC BC actor (``bc_actor.pt``: ``{"kwargs", "state_dict"}``) as an expert for expert envs / BC labels.

The network classes are copied from yandaboa/UWLab-patrick-private (branch diversity @ e7ee1cd6,
``uwlab_rl/flash_sac/{layer,network}.py``) so the checkpoint loads unchanged. Env action = clamp(squash(u), -1, 1) *
``action_bounds`` (his ``FlashSACEnvWrapper``); the input normalizer lives inside the actor.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# hasteacher/state_bc_dart/fullcov's env action bounds (its run config ``env.action_bounds``)
HASTEACHER_ACTION_BOUNDS = (20.0, 30.0, 50.0, 20.0, 20.0, 20.0, 15.0)


def squash_action(x: torch.Tensor, squash: str, erf_scale: float) -> torch.Tensor:
    return torch.erf(erf_scale * x) if squash == "erf" else torch.tanh(x)


class UnitLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x):
        return self.w(x)


class UnitBatchNorm(nn.Module):
    def __init__(self, input_dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("running_mean", torch.zeros(input_dim))
        self.register_buffer("running_var", torch.ones(input_dim))
        self.momentum, self.eps = momentum, eps

    def forward(self, x, training: bool):
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )


class RunningInputNorm(UnitBatchNorm):
    def __init__(self, input_dim: int, clip: float = 10.0):
        super().__init__(input_dim)
        self.clip = clip
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x, training: bool):
        assert not training, "frozen teacher"
        y = (x - self.running_mean) * torch.rsqrt(self.running_var + self.eps)
        return y.clamp(-self.clip, self.clip) * self.weight + self.bias


class UnitRMSNorm(nn.Module):
    def __init__(self, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight, eps=self.eps)


class FlashSACEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, input_norm: str = "batch"):
        super().__init__()
        self.norm = UnitBatchNorm(input_dim) if input_norm == "batch" else RunningInputNorm(input_dim)
        self.w = UnitLinear(input_dim, hidden_dim)

    def forward(self, x, training: bool):
        return self.w(self.norm(x, training=training))


class FlashSACBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm1 = UnitBatchNorm(hidden_dim * expansion)
        self.norm2 = UnitBatchNorm(hidden_dim)

    def forward(self, x, training: bool):
        h = F.relu(self.norm1(self.w1(x), training=training))
        return F.relu(self.norm2(self.w2(h), training=training)) + x


class FullCovPolicyHead(nn.Module):
    """``FullCovNormalTanhPolicy``: L = diag(std) (I + off_diag_scale * strict lower), Sigma = L L^T."""

    def __init__(
        self,
        hidden_dim,
        action_dim,
        log_std_min=-10.0,
        log_std_max=2.0,
        squash="tanh",
        erf_scale=1.0 / math.sqrt(2.0),
        off_diag_scale=0.3,
    ):
        super().__init__()
        self.mean_w, self.mean_bias = UnitLinear(hidden_dim, action_dim), nn.Parameter(torch.zeros(action_dim))
        self.std_w, self.std_bias = UnitLinear(hidden_dim, action_dim), nn.Parameter(torch.zeros(action_dim))
        num_off = action_dim * (action_dim - 1) // 2
        self.off_w, self.off_bias = UnitLinear(hidden_dim, num_off), nn.Parameter(torch.zeros(num_off))
        rows, cols = torch.tril_indices(action_dim, action_dim, offset=-1)
        scatter = torch.zeros(num_off, action_dim * action_dim)
        scatter[torch.arange(num_off), rows * action_dim + cols] = 1.0
        self.register_buffer("strict_lower_map", scatter)
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.squash_type, self.erf_scale, self.off_diag_scale, self.action_dim = (
            squash,
            erf_scale,
            off_diag_scale,
            action_dim,
        )

    def mean_and_scale_tril(self, x):
        mean = F.linear(x, self.mean_w.w.weight, self.mean_bias)
        raw_log_std = F.linear(x, self.std_w.w.weight, self.std_bias)
        std = torch.exp(self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (1 + torch.tanh(raw_log_std)))
        off = self.off_diag_scale * F.linear(x, self.off_w.w.weight, self.off_bias)
        strict = (off @ self.strict_lower_map.to(off.dtype)).unflatten(-1, (self.action_dim, self.action_dim))
        return mean, torch.diag_embed(std) + std.unsqueeze(-1) * strict


class FlashSACBCActor(nn.Module):
    def __init__(
        self,
        num_blocks,
        input_dim,
        hidden_dim,
        action_dim,
        log_std_min,
        log_std_max,
        block_type="flashsac",
        swiglu_alpha_init=0.1,
        squash="tanh",
        erf_scale=1.0 / math.sqrt(2.0),
        input_norm="batch",
        full_cov=False,
    ):
        super().__init__()
        assert block_type == "flashsac" and full_cov, "only the flashsac-block full-covariance teacher is ported"
        self.embedder = FlashSACEmbedder(input_dim, hidden_dim, input_norm)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = FullCovPolicyHead(hidden_dim, action_dim, log_std_min, log_std_max, squash, erf_scale)

    def mean_and_scale_tril(self, obs):
        x = self.embedder(obs, False)
        for block in self.encoder:
            x = block(x, False)
        return self.predictor.mean_and_scale_tril(self.post_norm(x))


def is_flashsac_bc_checkpoint(path: str) -> bool:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return (
        isinstance(ckpt, dict) and set(ckpt) == {"kwargs", "state_dict"} and "embedder.w.w.weight" in ckpt["state_dict"]
    )


class FlashSACBCTeacher:
    """Expert-policy interface of ``DemoMixing`` / ``FlashSACRGB``: ``__call__(obs) -> env-unit deterministic action``
    and ``teacher_u(obs, scale, bias, floor) -> [mean_u | std_u]`` (the BC target in the student's pre-tanh space)."""

    def __init__(
        self, path: str, obs_group: str, device: str, action_bounds=HASTEACHER_ACTION_BOUNDS, num_samples: int = 64
    ):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.net = FlashSACBCActor(**ckpt["kwargs"]).to(device).eval().requires_grad_(False)
        self.net.load_state_dict(ckpt["state_dict"], strict=True)
        self.obs_group, self.num_samples = obs_group, int(num_samples)
        self.bounds = torch.as_tensor(list(action_bounds), dtype=torch.float32, device=device)
        self.head = self.net.predictor
        self.input_dim = ckpt["kwargs"]["input_dim"]

    def _obs(self, obs) -> torch.Tensor:
        x = obs[self.obs_group] if not isinstance(obs, torch.Tensor) else obs
        assert (
            x.shape[-1] == self.input_dim
        ), f"teacher expects {self.input_dim}-d '{self.obs_group}', got {tuple(x.shape)}"
        x = x.float()
        if not getattr(self, "_z_logged", False) and x.shape[0] >= 16:
            self._z_logged = True
            norm = self.net.embedder.norm
            z = ((x - norm.running_mean) * torch.rsqrt(norm.running_var + norm.eps)).abs()
            blocks = {
                "peg_in_hole": 120,
                "prev_actions": 35,
                "joint_pos": 60,
                "ee_pose": 30,
                "peg_in_wrist": 120,
                "hole_in_wrist": 30,
            }
            out, i = [], 0
            for name, n in blocks.items():
                out.append(f"{name} mean|z| {float(z[:, i:i + n].mean()):.2f} max {float(z[:, i:i + n].max()):.1f}")
                i += n
            print("[teacher] obs vs teacher normalizer: " + "; ".join(out), flush=True)
        return x

    @torch.no_grad()
    def __call__(self, obs) -> torch.Tensor:
        mean, _ = self.net.mean_and_scale_tril(self._obs(obs))
        return squash_action(mean, self.head.squash_type, self.head.erf_scale).clamp(-1.0, 1.0) * self.bounds

    @torch.no_grad()
    def teacher_u(self, obs, scale: torch.Tensor, bias: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
        """mean_u = atanh(student-normalized deterministic action); std_u = per-dim std of atanh(student-normalized
        samples) of the full-covariance teacher (Monte Carlo); std floored and capped at 1 as for the PPO experts."""
        mean, tril = self.net.mean_and_scale_tril(self._obs(obs))

        def to_u(z):
            env = squash_action(z, self.head.squash_type, self.head.erf_scale).clamp(-1.0, 1.0) * self.bounds
            return torch.atanh(((env - bias) / scale).clamp(-0.995, 0.995))

        eps = torch.randn(self.num_samples, *mean.shape, device=mean.device)
        samples_u = to_u(mean.unsqueeze(0) + (tril.unsqueeze(0) @ eps.unsqueeze(-1)).squeeze(-1))
        std = samples_u.std(dim=0)
        return torch.cat([to_u(mean), torch.maximum(std, floor.to(std.device)).clamp_max(1.0)], dim=-1)
