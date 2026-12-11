# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pixel FlashSAC on Holiday-Robot rsl_rl_flashsac, following ManiSkill ``flashsac_rgb.py``.

A shared CNN + state encoder feeds Holiday's FlashSAC actor / critic with a flat feature. The encoder is trained only by
the critic loss (online features with gradient for (s, s')); the actor and the next-action sample see detached online
features; the target critic sees an EMA target encoder. Images are stored in the replay buffer as 0..255 floats.
"""

from __future__ import annotations

import copy
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from isaaclab.utils import configclass
from rsl_rl.utils import resolve_obs_groups
from rsl_rl_flashsac.models import FlashSACActor, FlashSACCritic
from rsl_rl_flashsac.modules.flash_sac_layers import EnsembleUnitBatchNorm, UnitBatchNorm
from rsl_rl_flashsac.utils import resolve_callable

from .demo_mixing import FlashSACDemo, FlashSACDemoAlgorithmCfg
from .storage import PerGroupDtypeMemoryEfficientBuffer, PerGroupDtypeTorchUniformBuffer, parse_storage_dtypes

FEATURE_GROUP = "feature"


class UnitConv2d(nn.Conv2d):
    """Conv2d whose filters are renormalized to unit norm (per output channel) by ``normalize_parameters``."""

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        w = self.weight.view(self.out_channels, -1)
        w.div_(w.norm(dim=1, keepdim=True).clamp_min(1e-8))


class UnitLinear(nn.Linear):
    """Linear whose rows are renormalized to unit norm by ``normalize_parameters``."""

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.weight.div_(self.weight.norm(dim=1, keepdim=True).clamp_min(1e-8))


class PixelStateEncoder(nn.Module):
    """ManiSkill FlashSAC-RGB encoder: 4x (3x3 conv + ReLU + maxpool) -> 1x1 conv + ReLU -> unit linear to
    ``image_embed_dim``; state -> unit linear to ``state_embed_dim``; output = concat (no activation).
    ``num_cameras`` > 1 splits the stacked image channels into one conv stack per camera (flattened outputs concatenated);
    ``width`` multiplies every conv's channel count."""

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        state_dim: int,
        image_embed_dim: int,
        state_embed_dim: int,
        num_cameras: int = 1,
        width: float = 1.0,
    ):
        super().__init__()
        c, h, w = image_shape
        assert c % num_cameras == 0, f"{c} image channels do not split into {num_cameras} cameras"
        self.num_cameras = num_cameras

        def conv_stack(cin: int) -> nn.Sequential:
            layers: list[nn.Module] = []
            for i, cout in enumerate(max(1, round(c * width)) for c in (16, 32, 64, 64)):
                pool = max(h // 32, 1) if i == 0 else 2
                layers += [UnitConv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(pool)]
                cin = cout
            return nn.Sequential(*layers, UnitConv2d(cin, max(1, round(64 * width)), 1), nn.ReLU(), nn.Flatten())

        if num_cameras == 1:
            self.conv = conv_stack(c)
        else:
            self.convs = nn.ModuleList(conv_stack(c // num_cameras) for _ in range(num_cameras))
        with torch.no_grad():
            flat = self._conv(torch.zeros(1, c, h, w)).shape[-1]
        self.image_fc = UnitLinear(flat, image_embed_dim, bias=False)
        self.state_fc = UnitLinear(state_dim, state_embed_dim, bias=False)
        self.out_dim = image_embed_dim + state_embed_dim
        self.normalize_parameters()

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()

    def _conv(self, image: torch.Tensor) -> torch.Tensor:
        if self.num_cameras == 1:
            return self.conv(image)
        return torch.cat([conv(x) for conv, x in zip(self.convs, image.chunk(self.num_cameras, dim=1))], dim=-1)

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.image_fc(self._conv(image / 255.0)), self.state_fc(state)], dim=-1)


class MAPHead(nn.Module):
    """Multihead attention pooling over one camera's frozen patch tokens: ``num_queries`` learnable queries cross-attend
    to the projected tokens (+ learned position embeddings), then a residual MLP; output (B, num_queries * dim)."""

    def __init__(self, num_tokens: int, token_dim: int, dim: int, num_queries: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        assert dim % num_heads == 0, f"map_dim {dim} does not split into {num_heads} heads"
        self.num_heads = num_heads
        self.norm_in = nn.LayerNorm(token_dim)
        self.proj = nn.Linear(token_dim, dim)
        self.pos = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.norm_in(tokens)) + self.pos
        k, v = self.kv(x).chunk(2, dim=-1)
        q = self.q(self.queries).expand(tokens.shape[0], -1, -1)
        heads = lambda t: t.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        y = self.out(F.scaled_dot_product_attention(heads(q), heads(k), heads(v)).transpose(1, 2).flatten(2))
        return self.norm_out(y + self.mlp(self.norm_mlp(y))).flatten(1)


class MAPStateEncoder(nn.Module):
    """Frozen-feature encoder: input (B, num_cameras * T, D) patch tokens (camera-major) -> one ``MAPHead`` per camera
    -> unit linear to ``image_embed_dim``; state -> unit linear to ``state_embed_dim``; output = concat."""

    def __init__(
        self,
        token_shape: tuple[int, int],
        state_dim: int,
        image_embed_dim: int,
        state_embed_dim: int,
        num_cameras: int = 1,
        num_queries: int = 8,
        dim: int = 128,
        num_heads: int = 4,
    ):
        super().__init__()
        n, d = token_shape
        assert n % num_cameras == 0, f"{n} tokens do not split into {num_cameras} cameras"
        self.num_cameras = num_cameras
        self.heads = nn.ModuleList(
            MAPHead(n // num_cameras, d, dim, num_queries, num_heads) for _ in range(num_cameras)
        )
        self.image_fc = UnitLinear(num_cameras * num_queries * dim, image_embed_dim, bias=False)
        self.state_fc = UnitLinear(state_dim, state_embed_dim, bias=False)
        self.out_dim = image_embed_dim + state_embed_dim
        self.normalize_parameters()

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()

    def forward(self, tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([h(t) for h, t in zip(self.heads, tokens.chunk(self.num_cameras, dim=1))], dim=-1)
        return torch.cat([self.image_fc(pooled), self.state_fc(state)], dim=-1)


def load_timm_dino(model_dir: str):
    """A timm DINOv3 model from a folder named after its pretrained tag, holding ``model.safetensors``."""
    import sys

    timm_dir = os.environ.get("UWLAB_TIMM_DIR", "/workspace/uwlab/_timm")
    if os.path.isdir(timm_dir) and timm_dir not in sys.path:
        sys.path.insert(0, timm_dir)
    import timm

    arch = os.path.basename(model_dir.rstrip("/")).split(".")[0]
    return timm.create_model(
        arch,
        pretrained=True,
        num_classes=0,
        pretrained_cfg_overlay=dict(file=os.path.join(model_dir, "model.safetensors")),
    )


def dino_head_tokens(model: nn.Module, x: torch.Tensor, split_block: int) -> torch.Tensor:
    """Tokens (prefix + patches) after the first ``split_block`` blocks of a timm Eva / DINOv3 model."""
    x = model.patch_embed(x)
    x, rope = model._pos_embed(x)
    x = model.norm_pre(x)
    for blk in model.blocks[:split_block]:
        x = blk(x, rope=rope)
    return x


class DinoTailMAPEncoder(nn.Module):
    """Trainable tail of a DINOv3 ViT on cached head tokens: input (B, num_cameras * (P + g * g), D) from
    ``dino_head_tokens`` (camera-major); blocks ``split_block:`` + final norm (pretrained, ``backbone_parameters``)
    per camera, then one ``MAPHead`` per camera over the patch tokens -> unit linear to ``image_embed_dim``; state ->
    unit linear to ``state_embed_dim``; output = concat."""

    def __init__(
        self,
        token_shape: tuple[int, int],
        state_dim: int,
        image_embed_dim: int,
        state_embed_dim: int,
        model_dir: str,
        split_block: int = 10,
        num_cameras: int = 2,
        num_queries: int = 8,
        dim: int = 128,
        num_heads: int = 4,
    ):
        super().__init__()
        model = load_timm_dino(model_dir).eval()
        n, d = token_shape
        self.num_cameras, self.prefix = num_cameras, model.num_prefix_tokens
        per_cam = n // num_cameras
        grid = int(round((per_cam - self.prefix) ** 0.5))
        assert (
            n % num_cameras == 0 and grid * grid + self.prefix == per_cam
        ), f"{n} tokens do not fit {num_cameras} cameras"
        with torch.no_grad():  # eval-mode rotary embedding (no training-time jitter) for the fixed patch grid
            rope = model.rope.get_embed(shape=(grid, grid)) if model.rope is not None else None
        self.register_buffer("rope", rope.detach().clone() if rope is not None else None)
        self.tail = nn.ModuleList(model.blocks[split_block:])
        self.norm = model.norm
        del model
        self.heads = nn.ModuleList(MAPHead(grid * grid, d, dim, num_queries, num_heads) for _ in range(num_cameras))
        self.image_fc = UnitLinear(num_cameras * num_queries * dim, image_embed_dim, bias=False)
        self.state_fc = UnitLinear(state_dim, state_embed_dim, bias=False)
        self.out_dim = image_embed_dim + state_embed_dim
        self.normalize_parameters()

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.tail.parameters()) + list(self.norm.parameters())

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()

    def tail_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, cams * (P + T), D) head tokens -> (cams * B, T, D) final patch tokens (camera-major batch)."""
        x = torch.cat(tokens.chunk(self.num_cameras, dim=1), dim=0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):
            for blk in self.tail:
                x = blk(x, rope=self.rope)
            x = self.norm(x)
        return x[:, self.prefix :].float()

    def forward(self, tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        patches = self.tail_tokens(tokens.float()).chunk(self.num_cameras, dim=0)
        pooled = torch.cat([h(t) for h, t in zip(self.heads, patches)], dim=-1)
        return torch.cat([self.image_fc(pooled), self.state_fc(state)], dim=-1)


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm with fixed (pretrained) running statistics; the affine scale / shift stay trainable."""

    def __init__(self, bn: nn.BatchNorm2d):
        super().__init__()
        self.eps = bn.eps
        self.register_buffer("running_mean", bn.running_mean.detach().clone())
        self.register_buffer("running_var", bn.running_var.detach().clone())
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        shift = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1).to(x.dtype) + shift.view(1, -1, 1, 1).to(x.dtype)


def _freeze_batchnorm(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child))
        else:
            _freeze_batchnorm(child)


class ResNetStateEncoder(nn.Module):
    """One torchvision ResNet-18 per camera (ImageNet weights from ``weights_path``, BatchNorm statistics frozen,
    bf16 autocast) on the 0..255 channel-stacked cameras -> unit linear to ``image_embed_dim``; state -> unit linear
    to ``state_embed_dim``; output = concat. ``backbone_parameters`` are the ResNet weights (own LR scale);
    ``freeze_backbone`` keeps them fixed (no gradients) and trains only the projections."""

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        state_dim: int,
        image_embed_dim: int,
        state_embed_dim: int,
        num_cameras: int = 2,
        weights_path: str = "",
        freeze_backbone: bool = False,
    ):
        super().__init__()
        from torchvision.models import resnet18

        assert weights_path or not freeze_backbone, "a frozen ResNet needs pretrained weights (encoder_weights)"
        assert image_shape[0] == 3 * num_cameras, f"{image_shape[0]} channels are not {num_cameras} RGB cameras"
        self.num_cameras = num_cameras
        trunks = []
        for _ in range(num_cameras):
            net = resnet18(weights=None)
            if weights_path:
                net.load_state_dict(torch.load(weights_path, map_location="cpu"))
            net.fc = nn.Identity()
            _freeze_batchnorm(net)
            trunks.append(net)  # default layout: multi-GPU all-reduce flattens grads with .view(-1)
        self.trunks = nn.ModuleList(trunks)
        self.freeze_backbone = freeze_backbone
        self.trunks.requires_grad_(not freeze_backbone)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.image_fc = UnitLinear(512 * num_cameras, image_embed_dim, bias=False)
        self.state_fc = UnitLinear(state_dim, state_embed_dim, bias=False)
        self.out_dim = image_embed_dim + state_embed_dim
        self.normalize_parameters()

    def backbone_parameters(self) -> list[nn.Parameter]:
        return [] if self.freeze_backbone else list(self.trunks.parameters())

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        cams = (image / 255.0).chunk(self.num_cameras, dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
            feats = [t((c - self.mean) / self.std) for t, c in zip(self.trunks, cams)]
        return torch.cat([self.image_fc(torch.cat(feats, dim=-1).float()), self.state_fc(state)], dim=-1)


class StateOnlyEncoder(nn.Module):
    """Debug bypass: feature = the raw state input (no CNN, no projection, no parameters)."""

    def __init__(self, state_dim: int):
        super().__init__()
        self.out_dim = state_dim

    def normalize_parameters(self) -> None:
        pass

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return state


class OmniResetImageAug(nn.Module):
    """OmniReset sim2real distillation's training-time image randomization (diffusion_policy
    ``train_mlp_sim2real_image_with_aux_loss``): ColorJitter(0.1, 0.1, 0.1, 0.05) -> GaussianBlur(5, sigma 0.1-2.0) ->
    RandomGrayscale(0.05) -> Gaussian noise (std 0.01), per 3-channel camera, one random draw per call (as torchvision
    applies them to a batch tensor). Input / output in 0-255."""

    def __init__(self):
        super().__init__()
        import torchvision.transforms as T

        self.tf = T.Compose(
            [T.ColorJitter(0.1, 0.1, 0.1, 0.05), T.GaussianBlur(5, (0.1, 2.0)), T.RandomGrayscale(0.05)]
        )

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        cams = [self.tf(cam) for cam in (image.float() / 255.0).split(3, dim=1)]
        return torch.cat([cam + 0.01 * torch.randn_like(cam) for cam in cams], dim=1) * 255.0


class OmniResetImageAugV2(nn.Module):
    """``OmniResetImageAug`` with per-sample draws and a resolution-scaled blur (default 3x3, sigma 0.1-0.6 ~ the
    224 px k5 / sigma 0.1-2.0 blur at 64 px). Every image gets its own jitter / blur / grayscale draw (one random op
    order per call, as torchvision); with ``paired`` the batch is [obs; next_obs] and both halves share each draw.
    Vectorized: no per-image loop. Input / output in 0-255."""

    def __init__(
        self,
        blur_kernel: int = 3,
        blur_sigma: tuple[float, float] = (0.1, 0.6),
        jitter=(0.1, 0.1, 0.1, 0.05),
        grayscale_p: float = 0.05,
        noise_std: float = 0.01,
    ):
        super().__init__()
        self.k, self.sigma, self.jitter = blur_kernel, blur_sigma, jitter
        self.grayscale_p, self.noise_std = grayscale_p, noise_std

    @staticmethod
    def _gray(x: torch.Tensor) -> torch.Tensor:
        return (0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)

    def _cam(self, x: torch.Tensor, n: int, reps: int) -> torch.Tensor:
        from torchvision.transforms._functional_tensor import _hsv2rgb, _rgb2hsv

        dev = x.device

        def u(lo, hi):
            return (torch.rand(n, device=dev) * (hi - lo) + lo).repeat(reps).reshape(-1, 1, 1, 1)

        b, c, s, h = self.jitter
        for op in torch.randperm(4).tolist():
            if op == 0:
                x = (x * u(1 - b, 1 + b)).clamp(0, 1)
            elif op == 1:
                f = u(1 - c, 1 + c)
                x = (x * f + self._gray(x).mean(dim=(2, 3), keepdim=True) * (1 - f)).clamp(0, 1)
            elif op == 2:
                f = u(1 - s, 1 + s)
                x = (x * f + self._gray(x) * (1 - f)).clamp(0, 1)
            else:
                hsv = _rgb2hsv(x)
                hsv[:, :1] = (hsv[:, :1] + u(-h, h)) % 1.0
                x = _hsv2rgb(hsv)
        # per-image Gaussian blur: one grouped conv, reflect padding (as torchvision)
        r = self.k // 2
        t = torch.arange(-r, r + 1, device=dev, dtype=x.dtype)
        sig = u(*self.sigma).reshape(-1, 1)
        k1 = torch.exp(-0.5 * (t / sig) ** 2)
        k1 = k1 / k1.sum(dim=1, keepdim=True)
        k2 = (k1[:, :, None] * k1[:, None, :]).repeat_interleave(3, dim=0).unsqueeze(1)
        N, C, H, W = x.shape
        x = torch.nn.functional.pad(x, (r, r, r, r), mode="reflect").reshape(1, N * C, H + 2 * r, W + 2 * r)
        x = torch.nn.functional.conv2d(x, k2, groups=N * C).reshape(N, C, H, W)
        g = (torch.rand(n, device=dev) < self.grayscale_p).repeat(reps).reshape(-1, 1, 1, 1)
        return torch.where(g, self._gray(x).expand_as(x), x)

    @torch.no_grad()
    def forward(self, image: torch.Tensor, paired: bool = False) -> torch.Tensor:
        n = image.shape[0] // 2 if paired else image.shape[0]
        reps = 2 if paired else 1
        cams = [self._cam(cam, n, reps) for cam in (image.float() / 255.0).split(3, dim=1)]
        return torch.cat([cam + self.noise_std * torch.randn_like(cam) for cam in cams], dim=1) * 255.0


BC_GROUP = "expert_action"
"""Replay obs group holding the state expert's action for the stored observation (``expert_bc_weight`` > 0)."""


class UnitLayerNorm(nn.Module):
    """LayerNorm with (Ensemble)UnitBatchNorm's interface and parameter re-normalization; no running statistics."""

    def __init__(self, bn: nn.Module):
        super().__init__()
        self.weight = nn.Parameter(torch.ones_like(bn.weight))
        self.bias = nn.Parameter(torch.zeros_like(bn.bias))
        self.eps = bn.eps

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        x = (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, correction=0, keepdim=True) + self.eps)
        w, b = (
            (self.weight.unsqueeze(1), self.bias.unsqueeze(1)) if self.weight.dim() == 2 else (self.weight, self.bias)
        )
        return x * w + b

    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        factor = math.sqrt(scale.shape[-1]) * torch.rsqrt(
            torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True) + 1e-8
        )
        self.weight.data.copy_(scale * factor)
        self.bias.data.copy_(bias * factor)


def use_layer_norm(module: nn.Module) -> int:
    """Replace every (Ensemble)UnitBatchNorm under ``module`` by a UnitLayerNorm; returns the number replaced."""
    n = 0
    for name, child in module.named_children():
        if isinstance(child, (UnitBatchNorm, EnsembleUnitBatchNorm)):
            setattr(module, name, UnitLayerNorm(child))
            n += 1
        else:
            n += use_layer_norm(child)
    return n


class FlashSACRGB(FlashSACDemo):
    """FlashSAC (+ optional expert mixing) on pixel + state observations through a critic-trained shared encoder."""

    def __init__(
        self,
        *args,
        encoder: PixelStateEncoder,
        image_group: str = "image",
        state_group: str = "state",
        encoder_ema: float = 0.05,
        image_embed_dim: int = 256,
        state_embed_dim: int = 64,
        encoder_type: str = "pixel",
        encoder_num_cameras: int = 1,
        encoder_width: float = 1.0,
        encoder_lr_scale: float = 1.0,
        aux_group: str = "",
        aux_head: str = "linear",
        aux_hidden_dim: int = 256,
        aux_weight: float = 1.0,
        aux_encoder: str = "critic",
        aux_dim: int = 0,
        policy_ema: float = 0.0,
        image_aug: bool = False,
        image_aug_version: int = 1,
        image_aug_blur_sigma_max: float = 0.6,
        expert_bc_weight: float = 0.0,
        expert_bc_on_mean: bool = False,
        actor_eval_bn: bool = False,
        actor_q_warmup: int = 0,
        actor_q_ramp: int = 0,
        expert_bc_gate_zero: float = 0.0,
        expert_bc_gate_start: int = 0,
        critic_pick_every: int = 0,
        critic_pick_n: int = 16,
        critic_pick_temp: float = 0.0,
        critic_pick_fresh: bool = False,
        critic_pick_frozen_steps: int = 0,
        target_pick_n: int = 0,
        target_pick_temp: float = 1.0,
        backup_pick: bool = False,
        backup_src_target: bool = False,
        actor_q_encoder: bool = False,
        expert_bc_loss: str = "mse",
        expert_bc_sigma_weight: float = 1.0,
        actor_lr_scale: float = 1.0,
        actor_freeze_bn_stats: bool = False,
        actor_critic_norm: str = "batch",
        actor_encoder: str = "shared",
        actor_learning_rate: float = -1.0,
        temperature_learning_rate: float = -1.0,
        num_eval_envs: int = 0,
        actor_bn: str = "update",
        critic_bn: str = "update",
        awac_ref_period: int = 0,
        critic_backup: str = "learned",
        critic_backup_reduce: str = "min",
        backup_mix_w0: float = 1.0,
        backup_mix_w_end: float = 0.0,
        backup_mix_anneal_updates: int = 0,
        backup_mix_guard_margin: float = 0.0,
        actor_delay_updates: int = 0,
        expert_bc_std_floor: tuple = (0.05, 0.03, 0.035, 0.06, 0.05, 0.035, 0.33),
        critic_entropy_backup: bool = True,
        expert_bc_weight_final: float = -1.0,
        expert_bc_anneal_start: int = 0,
        expert_bc_anneal_iterations: int = 0,
        expert_bc_gate_every: int = 0,
        expert_bc_gate_low: float = 0.70,
        expert_bc_gate_high: float = 0.76,
        expert_bc_gate_down: float = 0.85,
        expert_bc_gate_up: float = 1.5,
        expert_bc_weight_min: float = 0.01,
        expert_bc_gate_key: str = "Curriculum/reset_event_log/Metrics/policy_env_end_of_episode_success_rate",
        expert_bc_encoder: bool = False,
        caps_temporal_weight: float = 0.0,
        lr_schedule_reset_on_load: bool = False,
        explorer_env_every: int = 0,
        explorer_resync_every: int = 500,
        lr_schedule_per_update: bool = False,
        replay_audit_every: int = 0,
        replay_audit_envs: str = "0,1",
        replay_audit_steps: int = 160,
        replay_audit_batch: int = 64,
        map_queries: int = 8,
        map_dim: int = 128,
        map_heads: int = 4,
        encoder_weights: str = "",
        encoder_backbone_lr_scale: float = 0.1,
        dino_split_block: int = 10,
        **kwargs,
    ):
        del (
            state_embed_dim,
            encoder_num_cameras,
            encoder_width,
            map_queries,
            map_dim,
            map_heads,
            encoder_weights,
        )  # used by construct_algorithm
        del dino_split_block
        self.token_input = encoder_type in ("map", "dino_tail")
        assert not (self.token_input and image_aug), "map encoder: augment images in the env, before the frozen encoder"
        super().__init__(*args, **kwargs)
        # -- ported from UWLab-real-world-rl (1-env finetune recipe) --
        self.num_eval_envs = num_eval_envs  # the last K envs act deterministically and are never stored
        # actor_bn / critic_bn = "frozen": BatchNorm always uses its running statistics and never updates them.
        # With actor_critic_norm=layer there is no BatchNorm (no running statistics): both are no-ops.
        assert actor_bn in ("update", "frozen"), actor_bn
        assert critic_bn in ("update", "frozen"), critic_bn
        self.actor_bn, self.critic_bn = actor_bn, critic_bn
        self._frozen_bn_layers = 0
        if actor_bn == "frozen":
            for m in self.actor.modules():
                if isinstance(m, UnitBatchNorm):
                    m.frozen_stats = True
                    self._frozen_bn_layers += 1
        if critic_bn == "frozen":
            for m in self.critic.modules():  # online + target critic
                if isinstance(m, EnsembleUnitBatchNorm):
                    m.frozen_stats = True
                    self._frozen_bn_layers += 1
        # per-network peak LRs on the shared warmup-cosine shape (negative = learning_rate_peak)
        assert actor_lr_scale == 1.0 or actor_learning_rate < 0.0, "use actor_lr_scale or actor_learning_rate, not both"
        peak = self.critic_optimizer.param_groups[0]["initial_lr"]
        for lr, optimizer, scheduler in (
            (actor_learning_rate, self.actor_optimizer, self.actor_scheduler),
            (temperature_learning_rate, self.temperature_optimizer, self.temperature_scheduler),
        ):
            if lr >= 0.0:
                self._rescale_lr(optimizer, scheduler, lr / peak)
        self._requested_lrs = {"actor": actor_learning_rate, "temperature": temperature_learning_rate}
        self.encoder = encoder.to(self.device)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.image_group, self.state_group = image_group, state_group
        self.expert_bc_weight, self._bc_target, self._bc_loss_sum = float(expert_bc_weight), None, 0.0
        self.expert_bc_on_mean, self.critic_entropy_backup = bool(expert_bc_on_mean), bool(critic_entropy_backup)
        self.actor_eval_bn = bool(actor_eval_bn)
        self.actor_q_warmup, self.actor_q_ramp = int(actor_q_warmup), int(actor_q_ramp)
        self.bc_gate_zero = float(expert_bc_gate_zero)
        self.bc_gate_start = int(expert_bc_gate_start)
        self.critic_pick_every, self.critic_pick_n, self._pick_ids = int(critic_pick_every), int(critic_pick_n), None
        # pick-based acting / targets (Yanda's critawac recipe): softmax over per-state standardized Q at a temperature
        self.critic_pick_temp, self.critic_pick_fresh = float(critic_pick_temp), bool(critic_pick_fresh)
        self.critic_pick_frozen_steps, self._env_steps = int(critic_pick_frozen_steps), 0
        self.target_pick_n, self.target_pick_temp = int(target_pick_n), float(target_pick_temp)
        self.backup_pick, self.backup_src_target = bool(backup_pick), bool(backup_src_target)
        self._target_cand = None
        assert (
            not self.backup_pick or self.target_pick_n > 0
        ), "backup_pick re-scores the target pick's candidates: set target_pick_n"
        self._holdout_arms = self._store_ids = None
        assert expert_bc_loss in ("mse", "weighted_l2", "weighted_mse"), expert_bc_loss
        self.expert_bc_loss, self._bc_std_floor = expert_bc_loss, torch.tensor(
            list(expert_bc_std_floor), dtype=torch.float32
        )
        self._bc_mu_sum = self._bc_sigma_sum = 0.0
        self.caps_temporal_weight, self._caps_sum = float(caps_temporal_weight), 0.0
        self.lr_schedule_reset_on_load = bool(lr_schedule_reset_on_load)
        self._pick_noise = None
        self.expert_bc_sigma_weight = expert_bc_sigma_weight
        self.actor_freeze_bn_stats = actor_freeze_bn_stats
        assert not actor_freeze_bn_stats or actor_eval_bn, "actor_freeze_bn_stats needs actor_eval_bn"
        if actor_lr_scale != 1.0:
            base = self.critic_scheduler.lr_lambdas[0]
            self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.actor_optimizer, lr_lambda=lambda s: base(s) * actor_lr_scale
            )
        assert expert_bc_loss == "mse" or not (
            expert_bc_on_mean or actor_q_encoder
        ), "weighted_l2 has its own mean/std terms"
        self.actor_q_encoder = bool(actor_q_encoder)
        assert not actor_q_encoder or (
            actor_eval_bn and expert_bc_on_mean and expert_bc_encoder
        ), "actor_q_encoder builds on the fixed BC path"
        # expert_bc_weight gates label storage; the loss uses _bc_weight_now (linear anneal, iterations of this process)
        self._bc_weight_now = self.expert_bc_weight
        self.expert_bc_weight_final = (
            self.expert_bc_weight if expert_bc_weight_final < 0 else float(expert_bc_weight_final)
        )
        self.expert_bc_anneal_start, self.expert_bc_anneal_iterations = int(expert_bc_anneal_start), int(
            expert_bc_anneal_iterations
        )
        # success-gated BC: every gate_every iterations, lower the weight while success > high, raise it when < low
        self.bc_gate_every, self.bc_gate_key = int(expert_bc_gate_every), expert_bc_gate_key
        self.bc_gate_band, self.bc_gate_steps = (float(expert_bc_gate_low), float(expert_bc_gate_high)), (
            float(expert_bc_gate_down),
            float(expert_bc_gate_up),
        )
        self.bc_weight_min, self._bc_gate_value, self._bc_gate_last = float(expert_bc_weight_min), None, float("nan")
        assert not (
            self.bc_gate_every > 0 and self.expert_bc_anneal_iterations > 0
        ), "use either the BC anneal or the BC gate"
        self.expert_bc_encoder, self._bc_feature, self._bc_encoder_grads = bool(expert_bc_encoder), None, None
        self.lr_schedule_per_update = bool(lr_schedule_per_update)
        self.encoder_ema = encoder_ema
        self.encoder_optimizer = self.encoder_scheduler = None
        if encoder_lr_scale == 0.0:
            self.encoder.requires_grad_(False)
        elif any(True for _ in self.encoder.parameters()):
            base_lr = encoder_lr_scale * self.critic_optimizer.param_groups[0]["initial_lr"]
            backbone = self.encoder.backbone_parameters() if hasattr(self.encoder, "backbone_parameters") else []
            ids = {id(p) for p in backbone}
            groups = [{"params": [p for p in self.encoder.parameters() if id(p) not in ids], "lr": base_lr}]
            if backbone:  # pretrained backbone at a lower LR than the new projection layers
                groups.append({"params": backbone, "lr": base_lr * encoder_backbone_lr_scale})
            self.encoder_optimizer = torch.optim.Adam(groups)
            # same LR schedule as the critic (stepped once per critic update)
            self.encoder_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.encoder_optimizer, lr_lambda=self.critic_scheduler.lr_lambdas[0]
            )
        assert not self.use_amp, "FlashSACRGB keeps fp32 (use_amp=False)"
        # auxiliary state prediction: a head on the image embedding regresses the (running-normalized) aux_group obs
        self.aux_group, self.aux_weight, self.image_embed_dim = aux_group, aux_weight, image_embed_dim
        assert aux_encoder in ("critic", "actor", "both"), aux_encoder
        assert aux_encoder == "critic" or (
            aux_group and actor_encoder == "trained"
        ), "aux_encoder=actor|both needs aux_group and actor_encoder=trained"
        self.aux_encoder, self._aux_actor_target = aux_encoder, None
        self.aux_head = self.aux_optimizer = None
        if aux_group:
            assert aux_head in ("linear", "mlp"), f"aux_head must be 'linear' or 'mlp', got {aux_head!r}"
            self.aux_head = (
                nn.Linear(image_embed_dim, aux_dim)
                if aux_head == "linear"
                else nn.Sequential(
                    nn.Linear(image_embed_dim, aux_hidden_dim), nn.ReLU(), nn.Linear(aux_hidden_dim, aux_dim)
                )
            ).to(self.device)
            self.aux_optimizer = torch.optim.Adam(
                self.aux_head.parameters(), lr=self.critic_optimizer.param_groups[0]["initial_lr"]
            )
            self.aux_mean = torch.zeros(aux_dim, device=self.device)
            self.aux_m2 = torch.zeros(aux_dim, device=self.device)
            self.aux_count = torch.zeros((), device=self.device)
        # actor-encoder aux: the critic head itself ("actor") or a second head ("both", the critic keeps its own)
        self._actor_aux_head, self._actor_aux_opt = (
            (self.aux_head, self.aux_optimizer) if aux_encoder == "actor" else (None, None)
        )
        if aux_encoder == "both":
            self._actor_aux_head = copy.deepcopy(self.aux_head)
            self._actor_aux_opt = torch.optim.Adam(
                self._actor_aux_head.parameters(), lr=self.critic_optimizer.param_groups[0]["initial_lr"]
            )
        self._aux_actor_loss_sum, self._aux_stats_ready = 0.0, False
        # EMA copy of the policy (actor + encoder, incl. BatchNorm stats), updated after every gradient update
        self.policy_ema = policy_ema
        actor_encoder = "trained" if actor_encoder == "actor" else actor_encoder  # UWLab-real-world-rl name
        assert actor_encoder in ("shared", "frozen", "trained"), actor_encoder
        self.actor_encoder_mode = actor_encoder
        self.actor_encoder = None
        self.actor_encoder_optimizer = None
        if actor_encoder != "shared":
            self.actor_encoder = copy.deepcopy(self.encoder)
            if actor_encoder == "frozen" or self.encoder_optimizer is None:
                self.actor_encoder.requires_grad_(False)
            else:
                ids = {
                    id(p)
                    for p in (
                        self.actor_encoder.backbone_parameters()
                        if hasattr(self.actor_encoder, "backbone_parameters")
                        else []
                    )
                }
                groups = [{
                    "params": [p for p in self.actor_encoder.parameters() if id(p) not in ids],
                    "lr": self.encoder_optimizer.param_groups[0]["lr"],
                }]
                if ids:
                    groups.append({
                        "params": [p for p in self.actor_encoder.parameters() if id(p) in ids],
                        "lr": self.encoder_optimizer.param_groups[1]["lr"],
                    })
                self.actor_encoder_optimizer = torch.optim.Adam(groups)
        # explorer: a second actor head (no BC) acting in every explorer_env_every-th free env, reset to the actor periodically
        self.explorer = self.explorer_optimizer = self.explorer_env_ids = None
        self.explorer_env_every, self.explorer_resync_every = int(explorer_env_every), int(explorer_resync_every)
        self._explorer_sums = {"loss": 0.0, "drift": 0.0, "n": 0}
        if self.explorer_env_every > 0:
            self.explorer = copy.deepcopy(self.actor)
            self.explorer_optimizer = torch.optim.Adam(
                self.explorer.parameters(), lr=self.actor_optimizer.param_groups[0]["lr"]
            )
        # reference-policy AWAC: advantages Q^{pi_ref} - V^{pi_ref}; pi_ref (a frozen actor copy refreshed every
        # awac_ref_period updates) is also the critic's bootstrap policy
        self.awac_ref_period = awac_ref_period
        self._ref_actor = self._ref_encoder = None
        self._ref_ready = False
        if awac_ref_period > 0:
            assert self.actor_update in ("awac", "best_of_n", "softq") and actor_encoder == "frozen", (
                "awac_ref_period: awac / best_of_n / softq + a separate frozen actor encoder (the trained-encoder actor"
                " update is the peer's own path)"
            )
            self._ref_actor = copy.deepcopy(self.actor).requires_grad_(False)
            self.awac_baseline_actor = self._ref_actor
        # frozen-source critic backup (UWLab-real-world-rl): mix the TD target with the first-update checkpoint's
        assert critic_backup in ("learned", "mix"), f"unknown critic_backup {critic_backup!r}"
        assert critic_backup_reduce in ("min", "mean"), f"unknown critic_backup_reduce {critic_backup_reduce!r}"
        self.critic_backup, self.critic_backup_reduce = critic_backup, critic_backup_reduce
        self.backup_mix = (backup_mix_w0, backup_mix_w_end, backup_mix_anneal_updates)
        self.backup_mix_guard_margin = backup_mix_guard_margin
        self.actor_delay_updates = actor_delay_updates
        self._backup_src: dict | None = None
        self._stat_sums: dict[str, float] = {}
        self.ema_actor = self.ema_encoder = None
        if policy_ema > 0.0:
            self.ema_actor = copy.deepcopy(self.actor).requires_grad_(False)
            self.ema_encoder = copy.deepcopy(self.policy_encoder).requires_grad_(False)
        self.image_aug = None
        self.image_aug_paired = image_aug_version == 2
        if image_aug:
            self.image_aug = (
                OmniResetImageAugV2(blur_sigma=(0.1, image_aug_blur_sigma_max))
                if image_aug_version == 2
                else OmniResetImageAug()
            )
        self.replay_audit_every, self.replay_audit_steps, self.replay_audit_batch = (
            replay_audit_every,
            replay_audit_steps,
            replay_audit_batch,
        )
        self.replay_audit_envs = [int(e) for e in str(replay_audit_envs).split(",") if e != ""]
        self.replay_audit_dir = ""  # set by train.py (<log_dir>/replay_audit)
        self._audit_calls = 0
        self._audit_num_envs = 0

    # -- replay audit ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _replay_audit(self, both: TensorDict, actions, rewards, terminated) -> None:
        """Save (1) the first ``replay_audit_batch`` update samples exactly as fed to the encoder (post-augmentation) and
        (2) the latest ``replay_audit_steps`` stored replay frames of ``replay_audit_envs``, in time order."""
        rb, k = self.replay_buffer, self.replay_audit_batch
        n = both.batch_size[0] // 2
        out = {
            "update_call": self._audit_calls,
            "update_step": self.update_step,
            "image_group": self.image_group,
            "batch_obs_image": both[self.image_group][:k].detach().cpu(),
            "batch_next_image": both[self.image_group][n : n + k].detach().cpu(),
            "batch_state": both[self.state_group][:k].detach().cpu(),
            "batch_action": actions[:k].detach().cpu(),
            "batch_reward": rewards[:k].detach().cpu(),
            "batch_terminated": terminated[:k].detach().cpu(),
        }
        ne = self._audit_num_envs
        steps = min(self.replay_audit_steps, rb._num_in_buffer // max(ne, 1))
        if steps > 0 and ne > 0:
            base = (rb._current_idx - torch.arange(steps, 0, -1, device=rb._device) * ne) % rb._max_length
            series = {}
            for e in self.replay_audit_envs:
                idx = (base + e) % rb._max_length
                series[e] = {
                    "image": rb._observations[self.image_group][idx].cpu(),
                    "reward": rb._rewards[idx].cpu(),
                    "terminated": rb._terminateds[idx].cpu(),
                    "truncated": rb._truncateds[idx].cpu(),
                    "expert_env": bool(self.expert_env_ids is not None and (self.expert_env_ids == e).any()),
                }
            out["series"] = series
        os.makedirs(self.replay_audit_dir, exist_ok=True)
        path = os.path.join(self.replay_audit_dir, f"audit_call{self._audit_calls:06d}.pt")
        torch.save(out, path)
        print(f"[replay_audit] wrote {path} (batch {k}, {steps} steps x envs {self.replay_audit_envs})", flush=True)

    # -- features --------------------------------------------------------------------------------------------------
    @staticmethod
    def _rescale_lr(
        optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LambdaLR, scale: float
    ) -> None:
        """Multiply an optimizer's base LR by ``scale``; its LambdaLR keeps the same lambda (lr = base_lr * lambda)."""
        for group in optimizer.param_groups:
            group["initial_lr"] *= scale
            group["lr"] *= scale
        scheduler.base_lrs = [lr * scale for lr in scheduler.base_lrs]
        scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]

    @property
    def policy_encoder(self) -> nn.Module:
        """The encoder the actor reads (the critic's unless ``actor_encoder`` is separate)."""
        return self.actor_encoder if self.actor_encoder is not None else self.encoder

    def _encode(self, obs: TensorDict, encoder: nn.Module) -> torch.Tensor:
        return encoder(obs[self.image_group].float(), obs[self.state_group].float())

    def _feature_td(self, feature: torch.Tensor) -> TensorDict:
        return TensorDict({FEATURE_GROUP: feature}, batch_size=[feature.shape[0]])

    # -- rollout ---------------------------------------------------------------------------------------------------
    def act(self, obs: TensorDict) -> torch.Tensor:
        with torch.no_grad():
            feature = self._encode(obs, self.encoder)
            actor_feature = feature if self.actor_encoder is None else self._encode(obs, self.actor_encoder)
        actions = super().act(self._feature_td(actor_feature))
        if self.critic_pick_every > 0:
            actions = self._pick_by_critic(feature, actions, actor_feature, obs)
        if self.explorer_env_ids is not None:
            with torch.no_grad():
                ids = self.explorer_env_ids
                m, s = self.explorer.get_mean_and_std(actor_feature[ids], training=False)
                noise = (
                    self._cached_noise[ids]
                    if self._cached_noise is not None and self._cached_noise.shape[0] == actions.shape[0]
                    else torch.randn_like(m)
                )
                actions = actions.clone()
                actions[ids] = torch.tanh(m + s * noise).to(actions.dtype)
                self._last_actions = actions
        self._env_steps += 1
        # the features carry no expert obs group, so the expert envs are applied here, on the raw obs
        actions = self._apply_expert_envs(obs, actions)
        actions = self._eval_rows_deterministic(actor_feature, actions)
        self._last_obs = self._with_expert_label(obs)  # the replay buffer stores raw pixels + state
        return actions

    def set_explorer_envs(self, num_envs: int) -> torch.Tensor | None:
        """Explorer envs: every ``explorer_env_every``-th env that is neither an expert nor a holdout env (offset 1, so
        never a best-of-N env for even ``critic_pick_every``)."""
        if self.explorer is None:
            return None
        free = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        if self.expert_env_ids is not None:
            free[self.expert_env_ids] = False
        if self._holdout_arms is not None:
            free &= self._holdout_arms < 0
        self.explorer_env_ids = free.nonzero().flatten()[1 :: self.explorer_env_every]
        return self.explorer_env_ids

    @torch.no_grad()
    def _maybe_resync_explorer(self) -> None:
        if (
            self.explorer is not None
            and self.explorer_resync_every > 0
            and (self._audit_calls - 1) % self.explorer_resync_every == 0
        ):
            self.explorer.load_state_dict(self.actor.state_dict())
            self.explorer_optimizer.state.clear()

    def _update_explorer(self, obs: torch.Tensor, next_obs: torch.Tensor, critic_obs: torch.Tensor) -> None:
        """SAC actor step for the explorer head (Q + entropy, shared temperature, no BC), on detached actor features."""
        with torch.autocast(device_type=self._device_type, dtype=torch.float16, enabled=self.use_amp):
            a_all, lp_all = self.explorer.sample_action_logp(torch.cat([obs, next_obs], dim=0), training=True)
            a, lp = a_all[: obs.shape[0]], lp_all[: obs.shape[0]]
            self.critic.critic.requires_grad_(False)
            qs, _ = self._critic_eval(critic_obs, a, training=False)
            self.critic.critic.requires_grad_(True)
            loss = (lp * self.temperature().detach() - torch.minimum(qs[0], qs[1])).mean()
        self.explorer_optimizer.zero_grad(set_to_none=True)
        loss.float().backward()
        if self.is_multi_gpu:
            self.reduce_parameters(list(self.explorer.parameters()))
        self.explorer_optimizer.step()
        with torch.no_grad():
            drift = (
                (
                    torch.tanh(self.explorer.get_mean_and_std(obs, training=False)[0])
                    - torch.tanh(self.actor.get_mean_and_std(obs, training=False)[0])
                )
                .abs()
                .mean()
            )
        self._explorer_sums["loss"] += loss.item()
        self._explorer_sums["drift"] += drift.item()
        self._explorer_sums["n"] += 1

    @torch.no_grad()
    def _eval_rows_deterministic(self, feature: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Eval envs (the last num_eval_envs rows) act with tanh(mean) of the current policy."""
        self._n_train = feature.shape[0] - self.num_eval_envs
        if self.num_eval_envs > 0:
            assert self._n_train >= 1, "num_eval_envs must leave at least one training env"
            mean, _ = self.actor.get_mean_and_std(feature[self._n_train :], training=False)
            actions = actions.clone()
            actions[self._n_train :] = torch.tanh(mean)
        return actions

    def set_holdout_arms(self, arms: torch.Tensor) -> None:
        """Eval-only envs (``arms`` >= 0: 0 plain sample, 1 best of N, 2 worst of N by the critic): never stored in replay."""
        assert self.critic_pick_every > 0, "holdout arms need critic_pick_every > 0"
        self._holdout_arms = arms.to(self.device)
        self._store_ids = (self._holdout_arms < 0).nonzero().flatten()

    @staticmethod
    def _pick_index(q: torch.Tensor, temp: float) -> torch.Tensor:
        """(K, B) candidate Qs -> (B,) picked index: argmax when temp == 0, else a draw from softmax(z / temp) with
        z = Q standardized over the K candidates (unbiased std, clamped >= 1e-6), as vision_ft.best_of_n_index."""
        if temp <= 0.0:
            return q.argmax(0)
        z = (q - q.mean(0, keepdim=True)) / q.std(0, keepdim=True).clamp(min=1e-6)
        return torch.multinomial(torch.softmax(z.float().t() / temp, dim=1), 1)[:, 0]

    @torch.no_grad()
    def _pick_by_critic(
        self,
        feature: torch.Tensor,
        actions: torch.Tensor,
        actor_feature: torch.Tensor | None = None,
        obs: TensorDict | None = None,
    ) -> torch.Tensor:
        """Every ``critic_pick_every``-th non-expert env (1 = all) acts with the best of ``critic_pick_n`` policy samples under
        the min of the two critics; holdout envs by their arm."""
        if self._pick_ids is None:
            free = torch.ones(actions.shape[0], dtype=torch.bool, device=actions.device)
            if self.expert_env_ids is not None:
                free[self.expert_env_ids] = False
            arms = self._holdout_arms if self._holdout_arms is not None else torch.full_like(free, -1, dtype=torch.long)
            train = (free & (arms < 0)).nonzero().flatten()[self.critic_pick_every // 2 :: self.critic_pick_every]
            held = (arms >= 0).nonzero().flatten()
            self._pick_ids = torch.cat([train, held])
            self._pick_mode = torch.cat([torch.ones_like(train), arms[held]])  # 0 plain, 1 best, 2 worst
        f, n = feature[self._pick_ids], self.critic_pick_n
        fa = f if actor_feature is None else actor_feature[self._pick_ids]
        mean, std = self.actor.get_mean_and_std(fa, training=False)
        # candidate 0 rides the base exploration noise; the others are redrawn only when it is (same repeat length)
        if self.critic_pick_fresh:
            self._pick_noise = torch.randn(n, *mean.shape, device=mean.device)
        else:
            if (
                self._pick_noise is None
                or self._pick_noise.shape[:2] != (n, mean.shape[0])
                or self._noise_repeat_count == 1
            ):
                self._pick_noise = torch.randn(n, *mean.shape, device=mean.device)
            self._pick_noise[0] = self._cached_noise[self._pick_ids]
        cand = torch.tanh(mean + std * self._pick_noise)
        if self._env_steps < self.critic_pick_frozen_steps:
            # the frozen source critic (and its encoder) picks during the first critic_pick_frozen_steps env steps
            if self._backup_src is None:
                self.freeze_backup_source()
            with torch.no_grad():
                fs = self._encode(obs, self._backup_src["encoder"])[self._pick_ids]
                qs, _ = self._backup_src["critic"](fs.repeat(n, 1), cand.flatten(0, 1), False)
            q = torch.minimum(qs[0], qs[1]).view(n, -1)
        else:
            q = torch.minimum(*self.critic.evaluate(f.repeat(n, 1), cand.flatten(0, 1), training=False)[0]).view(n, -1)
        best = self._pick_index(q, self.critic_pick_temp)
        pick = torch.where(
            self._pick_mode == 1,
            best,
            torch.where(self._pick_mode == 2, q.argmin(0), torch.zeros_like(self._pick_mode)),
        )
        actions = actions.clone()
        actions[self._pick_ids] = cand[pick, torch.arange(q.shape[1], device=q.device)].to(actions.dtype)
        self._last_actions = actions
        return actions

    def act_random(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act_random(obs)
        self._last_obs = self._with_expert_label(obs)
        return actions

    def _with_expert_label(self, obs: TensorDict) -> TensorDict:
        """``obs`` plus the BC target of ``expert_bc_weight`` for every env: the state expert's action (policy space), or
        for ``expert_bc_loss weighted_l2`` its Gaussian in the actor's pre-squash space, [mean_u | std_u]."""
        if self.expert_bc_weight <= 0.0:
            return obs
        assert self.expert_policy is not None, "expert_bc_weight needs expert_policy_checkpoint (expert envs)"
        from .expert_envs import to_policy_space

        with torch.no_grad():
            if self.expert_bc_loss != "mse":
                label = self._teacher_u(obs.select(self.expert_obs_group))
            else:
                label = to_policy_space(
                    self.expert_policy(obs.select(self.expert_obs_group)),
                    self.expert_action_scale,
                    self.expert_action_bias,
                )
        out = obs.copy()
        out[BC_GROUP] = label.float()
        return out

    def _teacher_u(self, expert_obs: TensorDict) -> torch.Tensor:
        """The expert's (heteroscedastic Gaussian, env units) action distribution in the actor's pre-tanh space:
        mean_u = atanh(normalized mean), std_u = normalized std / (1 - mean^2) (first order), floored per dim."""
        pol = self.expert_policy
        if hasattr(pol, "teacher_u"):
            return pol.teacher_u(expert_obs, self.expert_action_scale, self.expert_action_bias, self._bc_std_floor)
        pol.distribution.update(pol.mlp(pol.get_latent(expert_obs)))
        m = ((pol.output_mean - self.expert_action_bias) / self.expert_action_scale).clamp(-0.995, 0.995)
        std = pol.output_std / self.expert_action_scale / (1.0 - m * m)
        floor = self._bc_std_floor.to(std.device)
        if not getattr(self, "_teacher_logged", False):
            self._teacher_logged = True
            print(
                f"[bc] teacher std_u median per dim {[round(float(v), 4) for v in std.median(0).values]}, below floor"
                f" {[round(float(v), 2) for v in (std < floor).float().mean(0)]}, above 1.0"
                f" {[round(float(v), 2) for v in (std > 1.0).float().mean(0)]}, |mean| at clamp per dim"
                f" {[round(float(v), 2) for v in (m.abs() >= 0.995).float().mean(0)]}, all"
                f" {float((m.abs() >= 0.995).float().mean()):.3f}",
                flush=True,
            )
        # a saturated mean (|m| -> 1) blows the first-order std up; 1.0 pre-squash is already near-uniform
        return torch.cat([torch.atanh(m), torch.maximum(std, floor).clamp_max(1.0)], dim=-1)

    def _bc_gate_step(self) -> None:
        """Every ``bc_gate_every`` update calls: rank-mean of the latest gate metric, then scale the BC weight by
        ``down`` above the band or ``up`` below it, within [weight_min, expert_bc_weight]."""
        if self._audit_calls <= self.bc_gate_start or self._audit_calls % self.bc_gate_every != 0:
            return
        have = self._bc_gate_value is not None
        value = torch.tensor([self._bc_gate_value if have else 0.0, float(have)], device=self.device)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)
        if value[1] < (self.gpu_world_size if self.is_multi_gpu else 1):
            return  # wait until every rank has a reading
        s, (low, high), (down, up) = float(value[0] / value[1]), self.bc_gate_band, self.bc_gate_steps
        self._bc_gate_last = s
        if s > high:
            self._bc_weight_now = max(self._bc_weight_now * down, self.bc_weight_min)
            if self._bc_weight_now <= self.bc_gate_zero:
                self._bc_weight_now = 0.0
        elif s < low:
            self._bc_weight_now = min(max(self._bc_weight_now, self.bc_gate_zero) * up, self.expert_bc_weight)

    def process_env_step(self, next_obs: TensorDict, rew: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        if self.bc_gate_every > 0 and self.bc_gate_key in extras.get("log", {}):
            self._bc_gate_value = float(extras["log"][self.bc_gate_key])
        # substitute the pre-reset observation of timed-out envs here: the base class broadcasts the mask as
        # mask[:, None], which only fits flat observation groups
        if "time_outs" in extras and "time_outs_obs" in extras:
            mask = extras["time_outs"].reshape(-1).bool().to(next_obs.device)
            final = extras["time_outs_obs"]
            next_obs = TensorDict(
                {
                    k: torch.where(mask.view(-1, *[1] * (v.ndim - 1)), final[k].to(v.device), v)
                    for k, v in next_obs.items()
                },
                batch_size=next_obs.batch_size,
            )
            extras = {k: v for k, v in extras.items() if k != "time_outs_obs"}
        next_obs = self._with_expert_label(next_obs)
        if self.num_eval_envs > 0:
            assert self._store_ids is None, "num_eval_envs and holdout arms are exclusive"
            n = self._n_train
            next_obs, rew, dones = next_obs[:n], rew[:n], dones[:n]
            extras = {k: v[:n] if k == "time_outs" else v for k, v in extras.items()}
            self._last_obs = self._last_obs[:n]
            self._last_actions = self._last_actions[:n]
        if self._store_ids is not None:
            ids = self._store_ids
            next_obs, rew, dones = next_obs[ids], rew.reshape(-1)[ids], dones.reshape(-1)[ids]
            self._last_obs, self._last_actions = self._last_obs[ids], self._last_actions[ids]
            extras = {**extras, "time_outs": extras["time_outs"].reshape(-1)[ids]} if "time_outs" in extras else extras
        super().process_env_step(next_obs, rew, dones, extras)

    # -- learning --------------------------------------------------------------------------------------------------
    def update(self) -> dict:
        if not self.replay_buffer.can_sample():
            return {}
        if self.needs_source and self._backup_src is None:
            self.freeze_backup_source()
        check_every = int(os.environ.get("FLASHSAC_RGB_RANK_CHECK", "0")) if self.is_multi_gpu else 0
        self._rgb_check_calls = getattr(self, "_rgb_check_calls", 0) + 1
        if check_every and self._rgb_check_calls == 1:
            self._rgb_rank_check("before_first_update")
        sums = {"actor": 0.0, "critic": 0.0, "temperature": 0.0, "entropy": 0.0, "aux": 0.0}
        num_actor_updates = 0
        gamma_n = self.gamma**self.n_steps
        num_updates = self.num_learning_epochs * self.num_mini_batches
        self._audit_calls += 1
        self._maybe_resync_explorer()
        if self.expert_bc_weight > 0.0 and self.bc_gate_every > 0:
            self._bc_gate_step()
        elif self.expert_bc_weight > 0.0:
            k = self._audit_calls - 1 - self.expert_bc_anneal_start
            frac = (
                0.0
                if k < 0
                else min(k / self.expert_bc_anneal_iterations, 1.0) if self.expert_bc_anneal_iterations > 0 else 1.0
            )
            self._bc_weight_now = self.expert_bc_weight + frac * (self.expert_bc_weight_final - self.expert_bc_weight)
        audit_now = (
            self.replay_audit_every > 0
            and self.replay_audit_dir
            and self.gpu_global_rank == 0
            and self._audit_calls % self.replay_audit_every == 0
            and not self.token_input
        )
        for _ in range(num_updates):
            with torch.no_grad():
                if self._ref_actor is not None and (
                    not self._ref_ready or self.update_step % self.awac_ref_period == 0
                ):
                    self._ref_actor.load_state_dict(self.actor.state_dict())
                    self._ref_ready = True
            batch = self._sample_batch()
            obs = batch["observation"].to(self.device)
            next_obs = batch["next_observation"].to(self.device)
            actions = batch["action"].to(self.device)
            rewards = batch["reward"].to(self.device)
            terminated = batch["terminated"].to(self.device)
            if self.reward_normalizer is not None:
                rewards = self.reward_normalizer.normalize_rewards(rewards)

            both = torch.cat([obs, next_obs], dim=0)
            if self.image_aug is not None:
                aug_kw = {"paired": True} if self.image_aug_paired else {}
                both[self.image_group] = self.image_aug(both[self.image_group], **aug_kw)
            if audit_now:
                self._replay_audit(both, actions, rewards, terminated)
                audit_now = False
            online_all = self._encode(both, self.encoder)
            with torch.no_grad():
                target_all = self._encode(both, self.target_encoder)
            feat, next_feat = online_all.detach().chunk(2, dim=0)
            actor_feat = actor_next_feat = None
            if self.actor_encoder is not None:
                with torch.no_grad():
                    actor_next_feat = self._encode(both[feat.shape[0] :], self.actor_encoder)

            if self.update_step % self.actor_update_period == 0 and self.update_step >= self.actor_delay_updates:
                self._bc_target = obs[BC_GROUP].float() if self._bc_weight_now > 0.0 else None
                # separate encoder pass for the BC term (compiled backward cannot retain the critic's encoder graph)
                if self.actor_encoder is None:
                    self._bc_feature = (
                        both[: feat.shape[0]]
                        if self.actor_q_encoder or (self._bc_target is not None and self.expert_bc_encoder)
                        else None
                    )
                    gc_now = bool(os.environ.get("UWLAB_GRADCHECK")) and self._audit_calls % 25 == 1
                    if gc_now:
                        enc = [p for p in self.encoder.parameters() if p.requires_grad]
                        before = [None if p.grad is None else p.grad.detach().clone() for p in enc]
                    actor_loss, entropy = self._update_actor(feat, next_feat, feat, actions)
                    if gc_now:
                        live = sum(
                            float((p.grad - (0 if b is None else b)).norm())
                            for p, b in zip(enc, before)
                            if p.grad is not None
                        )
                        stash = getattr(self, "_bc_encoder_grads", None)
                        bc = 0.0 if stash is None else sum(float(g.norm()) for g in stash if g is not None)
                        act = sum(float(p.grad.norm()) for p in self.actor.parameters() if p.grad is not None)
                        print(
                            f"[gradcheck] call {self._audit_calls} bc_w {self._bc_weight_now:.3f} | encoder grad before"
                            f" actor step {sum(float(b.norm()) for b in before if b is not None):.3e}, added by actor"
                            f" step {live:.3e} | stashed BC encoder grad {bc:.3e} | actor grad {act:.3e}",
                            flush=True,
                        )
                else:
                    self._bc_feature = None
                    with torch.set_grad_enabled(self.actor_encoder_optimizer is not None):
                        actor_feat = self._encode(both[: feat.shape[0]], self.actor_encoder)
                    # "both": wait until the critic update has filled the shared target statistics (empty stats blow the loss up)
                    use_aux = self.aux_encoder == "actor" or (self.aux_encoder == "both" and self._aux_stats_ready)
                    self._aux_actor_target = obs[self.aux_group].float() if use_aux else None
                    actor_loss, entropy = self._update_actor(actor_feat, actor_next_feat, feat, actions)
                    self._aux_actor_target = None
                sums["actor"] += actor_loss.item()
                sums["temperature"] += self._update_temperature(entropy).item()
                sums["entropy"] += entropy.item()
                num_actor_updates += 1
                if self.explorer is not None:
                    self._update_explorer(
                        (feat if actor_feat is None else actor_feat).detach(),
                        (next_feat if actor_next_feat is None else actor_next_feat).detach(),
                        feat,
                    )
            elif self.lr_schedule_per_update:
                # actor/temperature schedules advance on every update, so they decay with the critic and encoder
                self.actor_scheduler.step()
                self.temperature_scheduler.step()

            aux_target = (
                obs[self.aux_group].float() if self.aux_group and self.aux_encoder in ("critic", "both") else None
            )
            backup_feats = None
            if self._backup_src is not None:
                with torch.no_grad():
                    backup_feats = self._encode(both, self._backup_src["encoder"]).chunk(2, dim=0)
                    if "actor_encoder" in self._backup_src:  # the source actor acts on its own encoder's features
                        backup_feats = (*backup_feats, self._encode(next_obs, self._backup_src["actor_encoder"]))
            sums["critic"] += self._update_critic_rgb(
                online_all,
                target_all,
                next_feat if actor_next_feat is None else actor_next_feat,
                actions,
                rewards,
                terminated,
                gamma_n,
                aux_target,
                backup_feats=backup_feats,
            ).item()
            with torch.no_grad():
                self._ema_update()
                if self.encoder_optimizer is not None:
                    torch._foreach_lerp_(
                        list(self.target_encoder.parameters()), list(self.encoder.parameters()), self.encoder_ema
                    )
                if self.ema_actor is not None:
                    self._policy_ema_update()
            self.update_step += 1
        losses = {
            "actor": sums["actor"] / max(num_actor_updates, 1),
            "critic": sums["critic"] / num_updates,
            "temperature": sums["temperature"] / max(num_actor_updates, 1),
            "entropy": sums["entropy"] / max(num_actor_updates, 1),
        }
        losses.update(self.pop_actor_stats())
        for k, v in self._stat_sums.items():
            losses[k] = v / num_updates
        self._stat_sums = {}
        if self.aux_group:
            losses["aux_state"] = getattr(self, "_aux_loss_sum", 0.0) / num_updates
            self._aux_loss_sum = 0.0
        if self.aux_encoder in ("actor", "both"):
            losses["aux_state_actor"] = self._aux_actor_loss_sum / max(num_actor_updates, 1)
            self._aux_actor_loss_sum = 0.0
        losses["lr_actor"] = self.actor_optimizer.param_groups[0]["lr"]
        losses["lr_critic"] = self.critic_optimizer.param_groups[0]["lr"]
        losses["alpha"], losses["q_weight"] = self.alpha, self._q_weight()
        if self.explorer is not None and self._explorer_sums["n"] > 0:
            n_e = self._explorer_sums["n"]
            losses["explorer_actor"], losses["explorer_drift"] = (
                self._explorer_sums["loss"] / n_e,
                self._explorer_sums["drift"] / n_e,
            )
            self._explorer_sums = {"loss": 0.0, "drift": 0.0, "n": 0}
        if self.caps_temporal_weight > 0.0:
            losses["caps_temporal"] = self._caps_sum / max(num_actor_updates, 1)
            self._caps_sum = 0.0
        if self.expert_bc_weight > 0.0:
            losses["expert_bc_weight"] = self._bc_weight_now
            if self.bc_gate_every > 0:
                losses["expert_bc_gate_success"] = self._bc_gate_last
            losses["expert_bc"] = self._bc_loss_sum / max(num_actor_updates, 1)
            self._bc_loss_sum = 0.0
            if self.expert_bc_loss != "mse":
                losses["expert_bc_mu"] = self._bc_mu_sum / max(num_actor_updates, 1)
                losses["expert_bc_sigma"] = self._bc_sigma_sum / max(num_actor_updates, 1)
                self._bc_mu_sum = self._bc_sigma_sum = 0.0
        if self.is_multi_gpu:
            self._sync_running_stats()
        if check_every and self._rgb_check_calls % check_every == 0:
            self._rgb_rank_check(f"after_update_call_{self._rgb_check_calls}")
        if self.expert_buffer is not None:
            losses["expert_ratio"] = self.num_expert / self.replay_buffer._sample_batch_size
        return losses

    def _update_actor(self, actor_obs, actor_next_obs, critic_obs, actions_batch):
        """The base actor update plus ``expert_bc_weight`` x MSE between the sampled action and the state expert's
        action for the same observation (``self._bc_target``); unchanged without a target."""
        if (
            self._bc_target is None
            and not self.actor_eval_bn
            and self.actor_encoder_optimizer is None
            and self.caps_temporal_weight <= 0.0
        ):
            return super()._update_actor(actor_obs, actor_next_obs, critic_obs, actions_batch)
        with torch.autocast(device_type=self._device_type, dtype=torch.float16, enabled=self.use_amp):
            if self.actor_eval_bn:
                # every actor term uses the deployed (running-statistics) policy; the statistics track the update batch
                if not self.actor_freeze_bn_stats:
                    with torch.no_grad():
                        self.actor.get_mean_and_std(torch.cat([actor_obs, actor_next_obs], dim=0), training=True)
                grad_obs = self._encode(self._bc_feature, self.encoder) if self.actor_q_encoder else actor_obs
                actions, log_probs = self._actor_sample(grad_obs, training=False)
            else:
                actions_all, log_probs_all = self._actor_sample(
                    torch.cat([actor_obs, actor_next_obs], dim=0), training=True
                )
                actions = torch.chunk(actions_all, 2, dim=0)[0]
                log_probs = torch.chunk(log_probs_all, 2, dim=0)[0]
            self.critic.critic.requires_grad_(False)
            qs, _ = self._critic_eval(critic_obs, actions, training=False)
            q = torch.minimum(qs[0], qs[1])
            self.critic.critic.requires_grad_(True)
            actor_loss = (log_probs * self.temperature().detach() - self._q_weight() * q).mean()
            if self.actor_bc_alpha > 0:
                actor_loss = (
                    actor_loss
                    + self.actor_bc_alpha * torch.abs(q).mean().detach() * ((actions - actions_batch) ** 2).mean()
                )
            if self._bc_target is None:
                bc_loss = torch.zeros((), device=self.device)
            elif self.expert_bc_loss != "mse":
                # rsl_rl DistillationDAggerWeighted (DEXTRAH-style): teacher-std-weighted L2 norm on the mean + L2 norm on
                # the std, pre-squash, in the same BatchNorm mode as the SAC term
                n = actor_obs.shape[0]
                bc_feat = actor_obs if self._bc_feature is None else self._encode(self._bc_feature, self.encoder)
                if self.actor_eval_bn:
                    s_mu, s_sig = self.actor.get_mean_and_std(bc_feat, training=False)
                else:
                    norms = [m for m in self.actor.modules() if hasattr(m, "momentum") and hasattr(m, "running_mean")]
                    saved = [m.momentum for m in norms]
                    for m in norms:
                        m.momentum = 0.0
                    s_mu, s_sig = self.actor.get_mean_and_std(
                        torch.cat([bc_feat, actor_next_obs], dim=0), training=True
                    )
                    for m, v in zip(norms, saved):
                        m.momentum = v
                t_mu, t_sig = self._bc_target.chunk(2, dim=-1)
                sq = ((s_mu[:n].float() - t_mu) ** 2 / t_sig.clamp_min(1e-6) ** 2).sum(-1)
                mu_loss = sq.mean() if self.expert_bc_loss == "weighted_mse" else torch.sqrt(sq + 1e-12).mean()
                sigma_loss = torch.norm(s_sig[:n].float() - t_sig, p=2, dim=-1).mean()
                bc_loss = mu_loss + self.expert_bc_sigma_weight * sigma_loss
                self._bc_mu_sum += mu_loss.item()
                self._bc_sigma_sum += sigma_loss.item()
            elif self.expert_bc_on_mean:
                # tanh(mean) of the deployed policy: a sampled-action loss would shrink the std
                bc_feat = (
                    grad_obs
                    if self.actor_q_encoder
                    else actor_obs if self._bc_feature is None else self._encode(self._bc_feature, self.encoder)
                )
                bc_loss = (
                    (torch.tanh(self.actor.get_mean_and_std(bc_feat, training=False)[0]).float() - self._bc_target) ** 2
                ).mean()
            elif self._bc_feature is not None:
                bc_actions, _ = self._actor_sample(self._encode(self._bc_feature, self.encoder), training=False)
                bc_loss = ((bc_actions.float() - self._bc_target) ** 2).mean()
            else:
                bc_loss = ((actions.float() - self._bc_target) ** 2).mean()
            actor_loss = actor_loss + self._bc_weight_now * bc_loss
            if self.caps_temporal_weight > 0.0:
                # CAPS temporal smoothness of the deployed mean (arm dims) between obs and its n-step successor
                mu_s = torch.tanh(self.actor.get_mean_and_std(actor_obs, training=False)[0].float())
                mu_n = torch.tanh(self.actor.get_mean_and_std(actor_next_obs, training=False)[0].float())
                caps = ((mu_n - mu_s)[:, :6] ** 2).sum(-1).mean()
                actor_loss = actor_loss + self.caps_temporal_weight * caps
                self._caps_sum += caps.item()
            if self._aux_actor_target is not None:
                # state prediction from the actor encoder's image embedding: trains the actor encoder (+ aux head)
                t = self._aux_actor_target
                if self.aux_encoder == "actor":
                    t = self._aux_normalize(t)
                else:  # the critic update owns the running statistics
                    t = (t - self.aux_mean) / (self.aux_m2 / self.aux_count.clamp_min(1.0)).sqrt().clamp_min(1e-4)
                aux_loss = F.mse_loss(self._actor_aux_head(actor_obs[:, : self.image_embed_dim].float()), t)
                actor_loss = actor_loss + self.aux_weight * aux_loss
                self._aux_actor_loss_sum += aux_loss.item()
            entropy = -log_probs.mean()
        self._bc_loss_sum += bc_loss.item()
        self.actor_optimizer.zero_grad(set_to_none=True)
        if self.actor_encoder_optimizer is not None:
            self.actor_encoder_optimizer.zero_grad(set_to_none=True)
        aux_actor = self._aux_actor_target is not None
        if aux_actor:
            assert not self.use_amp, "actor-encoder aux does not support use_amp"
            self._actor_aux_opt.zero_grad(set_to_none=True)
        encoder_params = list(self.encoder.parameters()) if self._bc_feature is not None else []
        for p in encoder_params:
            p.grad = None
        if self.use_amp:
            assert not encoder_params, "expert_bc_encoder does not support use_amp"
            self.grad_scaler.scale(actor_loss).backward()
            if self.is_multi_gpu:
                self.reduce_parameters(self.actor_parameters)
            self.grad_scaler.unscale_(self.actor_optimizer)
            self.grad_scaler.step(self.actor_optimizer)
            self.grad_scaler.update()
        else:
            actor_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters(self.actor_parameters)
                if self.actor_encoder_optimizer is not None:
                    self.reduce_parameters(list(self.actor_encoder.parameters()))
                if aux_actor:
                    self.reduce_parameters(list(self._actor_aux_head.parameters()))
            self.actor_optimizer.step()
            if self.actor_encoder_optimizer is not None:
                self.actor_encoder_optimizer.step()
            if aux_actor:
                self._actor_aux_opt.step()
                self._actor_aux_opt.zero_grad(set_to_none=True)
        if encoder_params:
            # BC encoder gradient joins the critic + aux gradient in this update's single encoder step
            self._bc_encoder_grads = [None if p.grad is None else p.grad.detach().clone() for p in encoder_params]
            for p in encoder_params:
                p.grad = None
        self._bc_feature = None
        self.actor_scheduler.step()
        with torch.no_grad():
            self._actor_normalize()
        return actor_loss.detach(), entropy.detach()

    def _q_weight(self) -> float:
        """Q term weight of the actor loss: 0 for ``actor_q_warmup`` update calls, then a ``actor_q_ramp`` linear ramp to 1."""
        k = self._audit_calls - 1 - self.actor_q_warmup
        if k < 0:
            return 0.0
        return min((k + 1) / self.actor_q_ramp, 1.0) if self.actor_q_ramp > 0 else 1.0

    def _critic_side_parameters(self) -> list[torch.nn.Parameter]:
        """Parameters stepped from the critic loss (+ aux loss): critic, trainable encoder, aux head."""
        params = list(self.critic_parameters)
        if self.encoder_optimizer is not None:
            params += list(self.encoder.parameters())
        if self.aux_head is not None:
            params += list(self.aux_head.parameters())
        return params

    def _rgb_modules(self) -> list[nn.Module]:
        mods = [self.encoder, self.target_encoder] + ([self.actor_encoder] if self.actor_encoder is not None else [])
        mods += [m for m in (self.aux_head, self.ema_actor, self.ema_encoder) if m is not None]
        return mods

    @torch.no_grad()
    def _broadcast_rgb_state(self) -> None:
        """Rank 0's encoder, target encoder, aux head (+ aux normalizer) and policy-EMA copies to every rank."""
        tensors = [t for m in self._rgb_modules() for t in list(m.parameters()) + list(m.buffers())]
        if self.aux_head is not None:
            tensors += [self.aux_mean, self.aux_m2, self.aux_count]
        if not tensors:
            return
        flat = torch.cat([t.reshape(-1).to(torch.float64) for t in tensors])
        torch.distributed.broadcast(flat, src=0)
        offset = 0
        for t in tensors:
            t.copy_(flat[offset : offset + t.numel()].view_as(t).to(t.dtype))
            offset += t.numel()

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        self._broadcast_rgb_state()

    @torch.no_grad()
    def _sync_running_stats(self) -> None:
        super()._sync_running_stats()
        if self.aux_head is not None:
            stats = torch.cat([self.aux_mean, self.aux_m2, self.aux_count.reshape(1)])
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
            stats /= self.gpu_world_size
            n = self.aux_mean.numel()
            self.aux_mean.copy_(stats[:n])
            self.aux_m2.copy_(stats[n : 2 * n])
            self.aux_count.copy_(stats[2 * n])
        self._broadcast_rgb_state()

    @torch.no_grad()
    def _rgb_rank_check(self, tag: str) -> None:
        """Diagnostic (FLASHSAC_RGB_RANK_CHECK=K, multi-GPU): per module, max |w - w_rank0| and ||w - w_rank0|| / ||w_rank0||,
        then on rank 0's mini-batch the encoder-feature cosine, |Q - Q_rank0| and |a - a_rank0| of this rank's networks.
        """
        dist = torch.distributed
        mods = {
            "actor": self.actor,
            "temperature": self.temperature,
            "critic": self.critic.critic,
            "critic_target": self.critic.critic_target,
            "encoder": self.encoder,
            "target_encoder": self.target_encoder,
        }
        if self.actor_encoder is not None:
            mods["actor_encoder"] = self.actor_encoder
        if self.aux_head is not None:
            mods["aux_head"] = self.aux_head
        groups = {k: list(m.parameters()) for k, m in mods.items()}
        groups["bn_running_stats"] = self._running_stat_buffers()
        parts = []
        for name, tensors in groups.items():
            if not tensors:
                continue
            flat = torch.cat([t.reshape(-1).float() for t in tensors])
            ref = flat.clone()
            dist.broadcast(ref, src=0)
            parts.append(
                f"{name}={float((flat - ref).abs().max()):.3e}/{float((flat - ref).norm() / ref.norm().clamp_min(1e-12)):.3e}"
            )
        batch = self._sample_batch()
        n = 256
        img = batch["observation"][self.image_group][:n].to(self.device).float().contiguous()
        st = batch["observation"][self.state_group][:n].to(self.device).float().contiguous()
        act = batch["action"][:n].to(self.device).float().contiguous()
        for t in (img, st, act):
            dist.broadcast(t, src=0)
        feat = self.encoder(img, st)
        q = self.critic.evaluate(feat, act, training=False)[0].mean(0)
        a = torch.tanh(self.actor.get_mean_and_std(self.actor.flatten_obs(self._feature_td(feat)), training=False)[0])
        ref_feat, ref_q, ref_a = feat.clone(), q.clone(), a.clone()
        for t in (ref_feat, ref_q, ref_a):
            dist.broadcast(t, src=0)
        cos = float(F.cosine_similarity(feat, ref_feat, dim=-1).mean())
        print(
            f"[rgb_rank_check] rank {self.gpu_global_rank} {tag} update_step {self.update_step} | max|dw|/rel_L2: "
            + " ".join(parts)
            + f" | same-batch: feat_cos {cos:.4f} |dQ| {float((q - ref_q).abs().mean()):.4e} (|Q|"
            f" {float(ref_q.abs().mean()):.3f})"
            + f" |da| {float((a - ref_a).abs().mean()):.4e}",
            flush=True,
        )

    @torch.no_grad()
    def _policy_ema_update(self) -> None:
        for ema, live in ((self.ema_actor, self.actor), (self.ema_encoder, self.policy_encoder)):
            torch._foreach_lerp_(list(ema.parameters()), list(live.parameters()), self.policy_ema)
            for e, b in zip(ema.buffers(), live.buffers()):
                if e.is_floating_point():
                    e.lerp_(b, self.policy_ema)
                else:
                    e.copy_(b)

    @torch.no_grad()
    def _aux_normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize aux targets by running (Welford, all batches seen) mean / std, updated with this batch."""
        n = x.shape[0]
        mean, var = x.mean(0), x.var(0, unbiased=False)
        total = self.aux_count + n
        delta = mean - self.aux_mean
        self.aux_mean += delta * n / total
        self.aux_m2 += var * n + delta.square() * self.aux_count * n / total
        self.aux_count = total
        return (x - self.aux_mean) / (self.aux_m2 / self.aux_count).sqrt().clamp_min(1e-4)

    def _update_critic_rgb(
        self,
        online_all: torch.Tensor,
        target_all: torch.Tensor,
        actor_next_obs: torch.Tensor,
        actions_batch: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        gamma_n: float,
        aux_target: torch.Tensor | None = None,
        backup_feats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Holiday ``_update_critic`` with the target critic on target-encoder features and the online critic on online
        (gradient-carrying) features; the critic loss (plus ``aux_weight`` x the aux state-prediction loss) also steps
        the encoder."""
        with torch.no_grad():
            if self.target_pick_n > 0:
                # next action = the target critic's pick among target_pick_n live-actor samples; no entropy term
                k, b = self.target_pick_n, actor_next_obs.shape[0]
                m, sd = self.actor.get_mean_and_std(actor_next_obs, training=False)
                cand = torch.tanh(m.unsqueeze(0) + sd.unsqueeze(0) * torch.randn(k, *m.shape, device=m.device))
                qs_c, _ = self._critic_eval_target(target_all[b:].repeat(k, 1), cand.flatten(0, 1), training=False)
                q_c = torch.minimum(qs_c[0], qs_c[1]).float().view(k, b)
                next_actions = cand[
                    self._pick_index(q_c, self.target_pick_temp), torch.arange(b, device=m.device)
                ].clone()
                self._target_cand = cand
                next_actor_entropy = torch.zeros(b, device=m.device)
            else:
                sampler = self._ref_actor.sample_action_logp if self._ref_actor is not None else self._actor_sample
                next_actions, next_log_probs = sampler(
                    actor_next_obs, training=False
                )  # pi_ref: evaluate the fixed policy
                next_actions, next_log_probs = next_actions.clone(), next_log_probs.clone()
                next_actor_entropy = self.temperature() * next_log_probs * float(self.critic_entropy_backup)
            act_all = torch.cat([actions_batch, next_actions], dim=0)
            qs_all, q_infos_all = self._critic_eval_target(target_all, act_all, training=True)
            next_qs = qs_all.chunk(2, dim=1)[1]
            next_q_log_probs = q_infos_all["log_prob"].chunk(2, dim=1)[1]
            next_q_log_probs = self._select_min_q(next_qs, next_q_log_probs)
            target_probs = self._compute_td_target(
                next_q_log_probs,
                rewards,
                terminated,
                next_actor_entropy,
                gamma_n,
                self.critic.num_bins,
                self.critic.min_v,
                self.critic.max_v,
            )
            if self.critic_backup == "mix":
                # TD target = w T(frozen source) + (1 - w) T(learned); w = schedule, raised by the guard while the
                # learned targets sit below the source's (UWLab-real-world-rl)
                if self.backup_pick:
                    f_lp, f_ent = self._frozen_next_pick(
                        backup_feats[0], backup_feats[1], actions_batch, self._target_cand
                    )
                else:
                    f_lp, f_ent, _ = self._frozen_next(
                        backup_feats[0],
                        backup_feats[1],
                        actions_batch,
                        backup_feats[2] if len(backup_feats) > 2 else None,
                    )
                frozen_probs = self._compute_td_target(
                    f_lp,
                    rewards,
                    terminated,
                    f_ent,
                    gamma_n,
                    self.critic.num_bins,
                    self.critic.min_v,
                    self.critic.max_v,
                )
                w = self._schedule(self.backup_mix)
                if self.backup_mix_guard_margin > 0.0:
                    bins = torch.linspace(
                        self.critic.min_v, self.critic.max_v, self.critic.num_bins, device=frozen_probs.device
                    )
                    gap = float(((frozen_probs - target_probs) * bins).sum(-1).mean())
                    w = max(w, min(1.0, max(0.0, gap / self.backup_mix_guard_margin)))
                    self._stat("backup_gap", torch.tensor(gap))
                target_probs = w * frozen_probs + (1.0 - w) * target_probs
                self._stat("backup_w", torch.tensor(w))
            self._last_td_target = target_probs
        _, pred_q_infos = self.critic.evaluate(online_all, act_all, training=True)
        pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]
        critic_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean()
        loss = critic_loss
        if aux_target is not None:
            self._aux_stats_ready = True
            image_embed = online_all[: aux_target.shape[0], : self.image_embed_dim]
            aux_loss = F.mse_loss(self.aux_head(image_embed), self._aux_normalize(aux_target))
            loss = critic_loss + self.aux_weight * aux_loss
            self._aux_loss_sum = getattr(self, "_aux_loss_sum", 0.0) + aux_loss.item()
            self.aux_optimizer.zero_grad(set_to_none=True)

        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self._bc_encoder_grads is not None:
            if os.environ.get("FLASHSAC_BC_DEBUG") and self.update_step % 200 == 0:
                norm = lambda gs: float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None)))
                print(
                    f"[bc_encoder] step {self.update_step} grad norm bc {norm(self._bc_encoder_grads):.4g} "
                    f"critic+aux {norm([p.grad for p in self.encoder.parameters()]):.4g}",
                    flush=True,
                )
            for p, g in zip(self.encoder.parameters(), self._bc_encoder_grads):
                if g is not None:
                    p.grad = g if p.grad is None else p.grad + g
            self._bc_encoder_grads = None
        if self.is_multi_gpu:
            self.reduce_parameters(self._critic_side_parameters())
        self.critic_optimizer.step()
        self.critic_scheduler.step()
        if aux_target is not None:
            self.aux_optimizer.step()
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.step()
            self.encoder_scheduler.step()
        with torch.no_grad():
            self._critic_normalize()
            self.encoder.normalize_parameters()
        return critic_loss.detach()

    # -- frozen backup source (UWLab-real-world-rl: bootstrap from the frozen first-update checkpoint) ---------------
    def freeze_backup_source(self) -> None:
        """Freeze copies of the current encoder, actor, online critic and temperature as the backup source."""
        src = {
            "encoder": copy.deepcopy(self.target_encoder if self.backup_src_target else self.encoder),
            "actor": copy.deepcopy(self.actor),
            "critic": copy.deepcopy(self.critic.critic_target if self.backup_src_target else self.critic.critic),
        }
        if self.actor_encoder is not None:
            src["actor_encoder"] = copy.deepcopy(self.actor_encoder)
        for m in src.values():
            m.requires_grad_(False).eval()
        for m in list(src["critic"].modules()) + list(src["actor"].modules()):
            if hasattr(m, "running_mean") and hasattr(m, "momentum"):
                m.momentum = 0.0  # batch statistics like the live critic, running statistics never change
        src["alpha"] = self.temperature().detach().clone().reshape(())
        self._backup_src = src
        print(
            f"[FlashSACRGB] critic_backup={self.critic_backup} ({self.critic_backup_reduce} over critics): froze the "
            f"backup source (alpha {float(src['alpha']):.5f}) at update_step {self.update_step}",
            flush=True,
        )

    @torch.no_grad()
    def _frozen_next(
        self,
        feat: torch.Tensor,
        next_feat: torch.Tensor,
        actions_batch: torch.Tensor,
        actor_next_feat: torch.Tensor | None = None,
    ):
        """Next-state categorical log-probs (B, bins), entropy term (B,) and actions from the frozen source; the critic
        sees (s, a) and (s', a') in one training-mode forward, like the live target critic."""
        src = self._backup_src
        actions, log_probs = src["actor"].sample_action_logp(
            next_feat if actor_next_feat is None else actor_next_feat, training=False
        )
        entropy = src["alpha"] * log_probs
        qs_all, info = src["critic"](torch.cat([feat, next_feat]), torch.cat([actions_batch, actions]), True)
        lp = self._reduce_src(qs_all.chunk(2, dim=1)[1], info["log_prob"].chunk(2, dim=1)[1])
        return lp, entropy, actions

    @torch.no_grad()
    def _frozen_next_pick(
        self, feat: torch.Tensor, next_feat: torch.Tensor, actions_batch: torch.Tensor, cand: torch.Tensor
    ):
        """The frozen source critic re-scores the target pick's candidates (K, B, A) on its own features and draws its own
        pick (target_pick_temp); returns next-state categorical log-probs (B, bins) and a zero entropy term."""
        src = self._backup_src
        k, b = cand.shape[0], cand.shape[1]
        qs_c, _ = src["critic"](next_feat.repeat(k, 1), cand.flatten(0, 1), False)
        q_c = torch.minimum(qs_c[0], qs_c[1]).float().view(k, b)
        actions = cand[self._pick_index(q_c, self.target_pick_temp), torch.arange(b, device=cand.device)]
        qs_all, info = src["critic"](torch.cat([feat, next_feat]), torch.cat([actions_batch, actions]), True)
        lp = self._reduce_src(qs_all.chunk(2, dim=1)[1], info["log_prob"].chunk(2, dim=1)[1])
        return lp, torch.zeros(b, device=cand.device)

    def _reduce_src(self, qs: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
        if self.critic_backup_reduce == "min":
            return self._select_min_q(qs, lp)
        return torch.logsumexp(lp, dim=0) - math.log(lp.shape[0])

    @property
    def needs_source(self) -> bool:
        return self.critic_backup != "learned"

    def _schedule(self, sched: tuple) -> float:
        start, end, n = sched
        return start if n <= 0 else start + (end - start) * min(1.0, self.update_step / n)

    def _stat(self, key: str, value: torch.Tensor) -> None:
        self._stat_sums[key] = self._stat_sums.get(key, 0.0) + float(value)

    def train_mode(self) -> None:
        super().train_mode()
        self.encoder.train()
        if self.actor_encoder is not None:
            self.actor_encoder.train()
        if self.aux_head is not None:
            self.aux_head.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.encoder.eval()
        if self.actor_encoder is not None:
            self.actor_encoder.eval()

    def save(self) -> dict:
        saved = super().save()
        saved["encoder_state_dict"] = self.encoder.state_dict()
        if self.aux_head is not None:
            saved["aux_head_state_dict"] = self.aux_head.state_dict()
            saved["aux_optimizer_state_dict"] = self.aux_optimizer.state_dict()
        if self.aux_encoder == "both":
            saved["actor_aux_head_state_dict"] = self._actor_aux_head.state_dict()
            saved["actor_aux_optimizer_state_dict"] = self._actor_aux_opt.state_dict()
            saved["aux_normalizer"] = {"mean": self.aux_mean, "m2": self.aux_m2, "count": self.aux_count}
        saved["target_encoder_state_dict"] = self.target_encoder.state_dict()
        if self.actor_encoder is not None:
            saved["actor_encoder_state_dict"] = self.actor_encoder.state_dict()
            if self.actor_encoder_optimizer is not None:
                saved["actor_encoder_optimizer_state_dict"] = self.actor_encoder_optimizer.state_dict()
        saved["expert_bc_weight_now"] = self._bc_weight_now
        if self._ref_actor is not None and self._ref_ready:
            saved["awac_ref_actor"] = self._ref_actor.state_dict()
        if self._backup_src is not None:
            saved["backup_source"] = {
                k: v.state_dict() if isinstance(v, nn.Module) else v for k, v in self._backup_src.items()
            }
        if self.ema_actor is not None:
            saved["ema_actor_state_dict"] = self.ema_actor.state_dict()
            saved["ema_encoder_state_dict"] = self.ema_encoder.state_dict()
        if self.encoder_optimizer is not None:
            saved["encoder_optimizer_state_dict"] = self.encoder_optimizer.state_dict()
            saved["encoder_scheduler_state_dict"] = self.encoder_scheduler.state_dict()
        if self.explorer is not None:
            saved["explorer_state_dict"] = self.explorer.state_dict()
            saved["explorer_optimizer_state_dict"] = self.explorer_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.encoder.load_state_dict(loaded_dict["encoder_state_dict"], strict=strict)
        self.target_encoder.load_state_dict(loaded_dict["target_encoder_state_dict"], strict=strict)
        if self.actor_encoder is not None:
            # a shared-encoder checkpoint starts the actor's encoder as a copy of the loaded one
            self.actor_encoder.load_state_dict(
                loaded_dict.get("actor_encoder_state_dict", loaded_dict["encoder_state_dict"]), strict=strict
            )
            if self.actor_encoder_optimizer is not None and "actor_encoder_optimizer_state_dict" in loaded_dict:
                self.actor_encoder_optimizer.load_state_dict(loaded_dict["actor_encoder_optimizer_state_dict"])
        if self.encoder_optimizer is not None and (load_cfg is None or load_cfg.get("optimizer", True)):
            self.encoder_optimizer.load_state_dict(loaded_dict["encoder_optimizer_state_dict"])
            self.encoder_scheduler.load_state_dict(loaded_dict["encoder_scheduler_state_dict"])
        if self.aux_head is not None and "aux_head_state_dict" in loaded_dict:
            self.aux_head.load_state_dict(loaded_dict["aux_head_state_dict"], strict=strict)
            norm = loaded_dict["aux_normalizer"]
            self.aux_mean, self.aux_m2, self.aux_count = (norm[k].to(self.device) for k in ("mean", "m2", "count"))
            if load_cfg is None or load_cfg.get("optimizer", True):
                self.aux_optimizer.load_state_dict(loaded_dict["aux_optimizer_state_dict"])
        if self.aux_encoder == "both" and "actor_aux_head_state_dict" in loaded_dict:
            self._actor_aux_head.load_state_dict(loaded_dict["actor_aux_head_state_dict"], strict=strict)
            self._actor_aux_opt.load_state_dict(loaded_dict["actor_aux_optimizer_state_dict"])
        result = super().load(loaded_dict, load_cfg, strict)
        if self.explorer is not None:
            # a checkpoint without an explorer starts it as a copy of the loaded actor
            self.explorer.load_state_dict(loaded_dict.get("explorer_state_dict", self.actor.state_dict()))
            if "explorer_optimizer_state_dict" in loaded_dict:
                self.explorer_optimizer.load_state_dict(loaded_dict["explorer_optimizer_state_dict"])
        if self.lr_schedule_reset_on_load:
            # resumed finetune: run this config's LR schedule from step 0 (optimizer moments stay loaded)
            for sch in (
                self.actor_scheduler,
                self.critic_scheduler,
                self.temperature_scheduler,
                self.encoder_scheduler,
            ):
                if sch is not None:
                    sch.last_epoch = -1
                    sch.step()
        if load_cfg is None or load_cfg.get("optimizer", True):
            # loaded optimizer / scheduler states carry their own base LRs
            for name, scheduler in (("actor", self.actor_scheduler), ("temperature", self.temperature_scheduler)):
                lr = self._requested_lrs[name]
                if lr >= 0.0 and abs(scheduler.base_lrs[0] - lr) > 1e-12:
                    print(
                        f"[FlashSACRGB] WARNING: loaded {name} optimizer base LR {scheduler.base_lrs[0]:g} overrides "
                        f"{name}_learning_rate={lr:g} (use reset_optimizers to apply it)"
                    )
        if self._ref_actor is not None and "awac_ref_actor" in loaded_dict:
            self._ref_actor.load_state_dict(loaded_dict["awac_ref_actor"])
            self._ref_ready = True
        if self.needs_source and "backup_source" in loaded_dict:
            saved = loaded_dict["backup_source"]
            self.freeze_backup_source()
            for k in ("encoder", "actor", "critic", "actor_encoder"):
                if k in self._backup_src and k in saved:
                    self._backup_src[k].load_state_dict(saved[k], strict=strict)
            self._backup_src["alpha"] = saved["alpha"].to(self.device).reshape(())
            print(
                f"[FlashSACRGB] restored the saved backup source (alpha {float(self._backup_src['alpha']):.5f})",
                flush=True,
            )
        if self.bc_gate_every > 0 and "expert_bc_weight_now" in loaded_dict:
            self._bc_weight_now = min(float(loaded_dict["expert_bc_weight_now"]), self.expert_bc_weight)
        if self.ema_actor is not None:
            # resume the saved average, else start it from the loaded weights
            self.ema_actor.load_state_dict(loaded_dict.get("ema_actor_state_dict", self.actor.state_dict()))
            self.ema_encoder.load_state_dict(
                loaded_dict.get("ema_encoder_state_dict", self.policy_encoder.state_dict())
            )
        return result

    def get_policy(self) -> nn.Module:
        return _PixelPolicy(self)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> FlashSACRGB:
        alg_cfg = cfg["algorithm"]
        alg_class = resolve_callable(alg_cfg.pop("class_name"))
        cfg["actor"].pop("class_name", None)
        cfg["critic"].pop("class_name", None)
        image_group, state_group = alg_cfg.get("image_group", "image"), alg_cfg.get("state_group", "state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        alg_cfg.setdefault("rnd_cfg", None)

        if alg_cfg.get("encoder_type", "pixel") == "state":
            encoder = StateOnlyEncoder(obs[state_group].shape[-1]).to(device)
        elif alg_cfg.get("encoder_type") == "resnet18":
            encoder = ResNetStateEncoder(
                tuple(obs[image_group].shape[1:]),
                obs[state_group].shape[-1],
                alg_cfg.get("image_embed_dim", 256),
                alg_cfg.get("state_embed_dim", 64),
                num_cameras=alg_cfg.get("encoder_num_cameras", 2),
                weights_path=alg_cfg.get("encoder_weights", ""),
                freeze_backbone=alg_cfg.get("encoder_backbone_lr_scale", 0.1) == 0.0,
            ).to(device)
        elif alg_cfg.get("encoder_type") == "dino_tail":
            encoder = DinoTailMAPEncoder(
                tuple(obs[image_group].shape[1:]),
                obs[state_group].shape[-1],
                alg_cfg.get("image_embed_dim", 256),
                alg_cfg.get("state_embed_dim", 64),
                model_dir=alg_cfg["encoder_weights"],
                split_block=alg_cfg.get("dino_split_block", 10),
                num_cameras=alg_cfg.get("encoder_num_cameras", 2),
                num_queries=alg_cfg.get("map_queries", 8),
                dim=alg_cfg.get("map_dim", 128),
                num_heads=alg_cfg.get("map_heads", 4),
            ).to(device)
        elif alg_cfg.get("encoder_type") == "map":
            encoder = MAPStateEncoder(
                tuple(obs[image_group].shape[1:]),
                obs[state_group].shape[-1],
                alg_cfg.get("image_embed_dim", 256),
                alg_cfg.get("state_embed_dim", 64),
                num_cameras=alg_cfg.get("encoder_num_cameras", 1),
                num_queries=alg_cfg.get("map_queries", 8),
                dim=alg_cfg.get("map_dim", 128),
                num_heads=alg_cfg.get("map_heads", 4),
            ).to(device)
        else:
            encoder = PixelStateEncoder(
                tuple(obs[image_group].shape[1:]),
                obs[state_group].shape[-1],
                alg_cfg.get("image_embed_dim", 256),
                alg_cfg.get("state_embed_dim", 64),
                num_cameras=alg_cfg.get("encoder_num_cameras", 1),
                width=alg_cfg.get("encoder_width", 1),
            ).to(device)
        feature_obs = TensorDict(
            {FEATURE_GROUP: torch.zeros(obs.batch_size[0], encoder.out_dim)}, batch_size=obs.batch_size
        )
        feature_groups = {"actor": [FEATURE_GROUP], "critic": [FEATURE_GROUP]}
        actor = FlashSACActor(feature_obs, feature_groups, "actor", env.num_actions, **cfg["actor"]).to(device)
        actor.set_action_scaling(env.action_bias.to(device), env.action_scale.to(device))
        critic = FlashSACCritic(
            feature_obs, feature_groups, "critic", 1, num_actions=env.num_actions, **cfg["critic"]
        ).to(device)
        if alg_cfg.get("actor_critic_norm", "batch") == "layer":
            n_swapped = use_layer_norm(actor) + use_layer_norm(critic)
            critic.init_target_networks()
            print(
                f"[norm] LayerNorm in place of {n_swapped} BatchNorm layers (actor, critic, target critic)", flush=True
            )

        buffer_class = (
            PerGroupDtypeMemoryEfficientBuffer
            if alg_cfg.get("buffer_optimize_memory_usage", True)
            else PerGroupDtypeTorchUniformBuffer
        )
        obs_dtype = alg_cfg.get("buffer_obs_dtype")
        store_groups = {image_group, state_group} | ({alg_cfg["aux_group"]} if alg_cfg.get("aux_group") else set())
        if alg_cfg.get("expert_bc_weight", 0.0) > 0.0:
            obs = obs.copy()
            dims = env.num_actions * (2 if alg_cfg.get("expert_bc_loss", "mse") != "mse" else 1)
            obs[BC_GROUP] = torch.zeros(obs.batch_size[0], dims, device=obs.device)
            store_groups.add(BC_GROUP)
        replay_buffer = buffer_class(
            obs=obs,
            num_actions=env.num_actions,
            n_step=alg_cfg.get("n_steps", 1),
            gamma=alg_cfg.get("gamma", 0.99),
            max_length=alg_cfg.get("replay_buffer_size", 1_000_000),
            min_length=alg_cfg.get("buffer_min_length", 10_000),
            sample_batch_size=alg_cfg.get("mini_batch_size", 1024),
            device=alg_cfg.get("buffer_device") or device,
            obs_storage_dtype=parse_storage_dtypes(obs_dtype),
            store_groups=sorted(store_groups),
        )
        if alg_cfg.get("aux_group"):
            alg_cfg["aux_dim"] = obs[alg_cfg["aux_group"]].shape[-1]
        if alg_cfg.get("learning_rate_decay_steps") is None:
            alg_cfg["learning_rate_decay_steps"] = (
                int(cfg["max_iterations"]) * alg_cfg.get("num_learning_epochs", 1) * alg_cfg.get("num_mini_batches", 1)
            )
        return alg_class(
            actor, critic, replay_buffer, encoder=encoder, device=device, **alg_cfg, multi_gpu_cfg=cfg.get("multi_gpu")
        )


class _PixelPolicy(nn.Module):
    """Deterministic policy on raw (image, state) observations, for evaluation."""

    def __init__(self, alg: FlashSACRGB):
        super().__init__()
        self.alg = alg

    @property
    def output_std(self) -> torch.Tensor:
        return self.alg.actor.output_std

    def forward(self, obs: TensorDict) -> torch.Tensor:
        feature = self.alg._encode(obs, self.alg.policy_encoder)
        mean, _ = self.alg.actor.get_mean_and_std(feature, training=False)
        return torch.tanh(mean) * self.alg.actor.action_scale + self.alg.actor.action_bias


@configclass
class FlashSACRGBAlgorithmCfg(FlashSACDemoAlgorithmCfg):
    class_name: str = "uwlab_rl.flashsac:FlashSACRGB"
    image_group: str = "image"
    state_group: str = "state"
    image_embed_dim: int = 256
    state_embed_dim: int = 64
    encoder_ema: float = 0.05
    encoder_type: str = "pixel"
    """"pixel" (CNN + state projection), "resnet18" (one ResNet-18 per camera, see ``encoder_weights``), "dino_tail"
    (last DINOv3 blocks + MAP on cached block tokens, see ``dino_split_block``), "map" (attention
    pooling over frozen patch tokens in ``image_group``, shape
    (num_cameras * T, D); ``encoder_num_cameras`` heads) or "state" (debug bypass: the raw state input is the feature)."""
    map_queries: int = 8
    """map encoder: learnable queries per camera."""
    map_dim: int = 128
    """map encoder: attention width (tokens are projected from D to this)."""
    map_heads: int = 4
    encoder_weights: str = ""
    """resnet18 encoder: torchvision state dict to start from (e.g. ImageNet resnet18-f37072fd.pth; "" = random init)."""
    encoder_backbone_lr_scale: float = 0.1
    """LR of a pretrained encoder backbone (resnet18 trunks, dino_tail blocks) relative to the encoder LR; 0 freezes the
    resnet18 trunks."""
    dino_split_block: int = 10
    """dino_tail encoder: blocks before this index run frozen in the env (cached tokens); the rest train here.
    ``encoder_weights`` is the DINOv3 model folder (as the env's ``dino_block_tokens`` term)."""
    encoder_num_cameras: int = 1
    """1 = one CNN over the channel-stacked cameras; N = a separate CNN per camera (channels split into N equal groups)."""
    encoder_width: float = 1.0
    """Channel multiplier for every conv layer (1 = 16/32/64/64 + 64; channels are rounded, so fractions work)."""
    encoder_lr_scale: float = 1.0
    """Encoder LR relative to the critic's; 0 freezes the encoder."""
    aux_group: str = ""
    """Obs group of privileged state targets for an auxiliary state-prediction loss on the image embedding ("" = off).
    The group is stored in the replay buffer (and must be in the expert buffer) but is never an actor / critic input."""
    aux_head: str = "linear"
    """Aux head: "linear", or "mlp" (two linear layers with ``aux_hidden_dim`` ReLU units)."""
    aux_hidden_dim: int = 256
    aux_weight: float = 1.0
    aux_encoder: str = "critic"
    """Which encoder the aux state-prediction loss trains: "critic" (in the critic update) or "actor" (the separate
    actor encoder, in the actor update; needs actor_encoder=trained)."""
    """Weight of the aux MSE (on running-normalized targets) added to the critic loss; it also trains the encoder."""
    expert_bc_weight: float = 0.0
    expert_bc_weight_final: float = -1.0
    """BC weight at the end of a linear anneal from ``expert_bc_weight`` (negative = constant). Labels are still stored."""
    expert_bc_anneal_start: int = 0
    """update() calls of this process (iterations once training starts) before the anneal starts; resume-safe."""
    expert_bc_anneal_iterations: int = 0
    expert_bc_gate_every: int = 0
    """Success-gated BC (0 = off): every N iterations, multiply the BC weight by ``expert_bc_gate_down`` while the
    rank-mean ``expert_bc_gate_key`` metric is above ``expert_bc_gate_high`` and by ``expert_bc_gate_up`` when it is below
    ``expert_bc_gate_low``, within [``expert_bc_weight_min``, ``expert_bc_weight``]. The weight is checkpointed."""
    expert_bc_gate_low: float = 0.70
    expert_bc_gate_high: float = 0.76
    expert_bc_gate_down: float = 0.85
    expert_bc_gate_up: float = 1.5
    expert_bc_weight_min: float = 0.01
    expert_bc_gate_key: str = "Curriculum/reset_event_log/Metrics/policy_env_end_of_episode_success_rate"
    """Length of the linear anneal in iterations (0 = jump to the final weight at the start)."""
    """Weight of a behaviour-cloning MSE added to the actor loss: sampled action vs the state expert's action for the
    same observation, on every replayed transition (needs ``expert_policy_checkpoint``; 0 = off)."""
    expert_bc_on_mean: bool = False
    """BC on the deployed policy's tanh(mean) instead of a sampled action (which shrinks the std)."""
    actor_eval_bn: bool = False
    """SAC actor + entropy terms use running BatchNorm statistics (updated by a no-grad pass), like the deployed policy."""
    critic_pick_every: int = 0
    """Act with the critic's best of ``critic_pick_n`` policy samples in every k-th non-expert env (0 = off; 2, 4, 8, 16)."""
    critic_pick_n: int = 16
    critic_pick_temp: float = 0.0
    """Acting pick: 0 = argmax; > 0 = draw from softmax over per-state standardized Q at this temperature."""
    critic_pick_fresh: bool = False
    """Acting pick: fresh critic_pick_n samples every step (no candidate riding the exploration noise)."""
    critic_pick_frozen_steps: int = 0
    """The frozen backup-source critic + encoder make the acting pick for the first N env steps."""
    target_pick_n: int = 0
    """TD target next action = the target critic's pick among N live-actor samples (0 = actor sample); no entropy term."""
    target_pick_temp: float = 1.0
    backup_pick: bool = False
    """critic_backup=mix: the frozen source re-scores the target pick's candidates with its own pick (no entropy)."""
    backup_src_target: bool = False
    """Freeze the backup source from the target critic + target encoder (instead of the online ones)."""
    actor_q_encoder: bool = False
    expert_bc_loss: str = "mse"
    """"mse", "weighted_mse" (teacher-std-weighted squared error on the mean) or "weighted_l2": teacher-std-weighted L2 norm on the mean + L2 norm on the std, pre-squash (DEXTRAH-style,
    as rsl_rl DistillationDAggerWeighted); needs an expert with a Gaussian output distribution."""
    expert_bc_std_floor: tuple = (0.05, 0.03, 0.035, 0.06, 0.05, 0.035, 0.33)
    expert_bc_sigma_weight: float = 1.0
    actor_lr_scale: float = 1.0
    actor_freeze_bn_stats: bool = False
    actor_critic_norm: str = "batch"
    actor_encoder: str = "shared"
    num_eval_envs: int = 0
    actor_bn: str = "update"
    critic_bn: str = "update"
    awac_ref_period: int = 0
    critic_backup: str = "learned"
    critic_backup_reduce: str = "min"
    backup_mix_w0: float = 1.0
    backup_mix_w_end: float = 0.0
    backup_mix_anneal_updates: int = 0
    backup_mix_guard_margin: float = 0.0
    actor_delay_updates: int = 0
    actor_learning_rate: float = -1.0
    temperature_learning_rate: float = -1.0
    """"shared" (one encoder; the actor reads its detached features), or a separate actor encoder, copied from the
    critic's at construction / load: "frozen" (never trained) or "trained" (by the actor's whole loss: BC + Q + entropy).
    With a separate encoder BC never reaches the critic's encoder."""
    """"batch" (FlashSAC) or "layer": LayerNorm in place of every BatchNorm of the actor and the critics."""
    """With ``actor_eval_bn``: never update the actor's BatchNorm running statistics (keep the checkpoint's)."""
    """Actor learning rate relative to the critic's (the temperature keeps the critic's)."""
    """Weight of the std term of ``weighted_l2`` (0 = the entropy controller alone sets the policy std)."""
    """The whole actor loss (-Q + entropy + BC) trains the encoder through the actor's input (False: only BC does). The
    critic's own features stay detached in the actor loss."""
    expert_bc_gate_start: int = 0
    """Update calls (since start / resume) before the success gate acts (e.g. the critic warm-up)."""
    expert_bc_gate_zero: float = 0.0
    """Success gate: a weight lowered to this value or below becomes exactly 0 (and restarts from it on a drop)."""
    actor_q_warmup: int = 0
    """Update calls (since start / resume) with the Q term of the actor loss off: the critic learns first."""
    actor_q_ramp: int = 0
    """Update calls over which the Q term then ramps from 0 to 1."""
    critic_entropy_backup: bool = True
    """Entropy term in the critic target (False: plain returns, as RLPD)."""
    expert_bc_encoder: bool = False
    explorer_env_every: int = 0
    """Explorer envs: every N-th free (non-expert, non-holdout) env acts with a second actor head trained by the SAC loss
    alone (no BC), reset to the actor every ``explorer_resync_every`` update calls; its data enters the shared replay."""
    explorer_resync_every: int = 500
    """Update calls (one per iteration) between explorer re-syncs to the deployed actor."""
    lr_schedule_reset_on_load: bool = False
    """After loading a checkpoint, restart the actor / critic / temperature / encoder LR schedules at step 0."""
    caps_temporal_weight: float = 0.0
    """CAPS temporal smoothness: weight x ||tanh mu(s') - tanh mu(s)||^2 (arm dims, s' = the n-step next obs) in the actor loss."""
    lr_schedule_per_update: bool = False
    """Advance the actor and temperature LR schedules on every update (not only on actor updates every
    ``actor_update_period``), so all networks follow the same schedule."""
    """BC term also trains the image encoder: a separate encoder + eval-mode actor pass on the update batch, whose
    encoder gradient is added to the critic + aux gradient of the same update (the SAC actor term stays detached)."""
    replay_audit_every: int = 0
    """Every N update() calls, rank 0 saves update-batch images (as fed to the encoder) + stored replay episodes (0 = off)."""
    replay_audit_envs: str = "0,1"
    replay_audit_steps: int = 160
    replay_audit_batch: int = 64
    image_aug: bool = False
    """Apply the OmniReset distillation image randomization (``OmniResetImageAug``) to the sampled update batches."""
    image_aug_version: int = 1
    """1 = OmniReset as-is (one draw per batch, k5 / sigma 0.1-2.0 blur); 2 = per-sample draws, k3 blur (``OmniResetImageAugV2``)."""
    image_aug_blur_sigma_max: float = 0.6
    """v2 only: blur sigma upper bound (lower bound 0.1)."""
    policy_ema: float = 0.0
    """Rate of an EMA copy of the policy (actor + encoder, incl. BatchNorm stats) updated after every gradient update and
    saved as ``ema_actor_state_dict`` / ``ema_encoder_state_dict`` (0 = off). A frozen snapshot of the live policy can
    be much worse than the continually updated one; the average is the policy to evaluate / deploy."""
