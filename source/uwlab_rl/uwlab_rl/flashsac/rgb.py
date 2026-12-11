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
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from isaaclab.utils import configclass
from rsl_rl.utils import resolve_obs_groups
from rsl_rl_flashsac.models import FlashSACActor, FlashSACCritic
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

        def heads(t):
            return t.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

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


class FlashSACRGB(FlashSACDemo):
    """FlashSAC (+ optional expert mixing) on pixel + state observations through a critic-trained shared encoder."""

    def __init__(
        self,
        *args,
        encoder: nn.Module,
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
        aux_dim: int = 0,
        image_aug: bool = False,
        expert_bc_weight: float = 0.0,
        expert_bc_loss: str = "mse",
        expert_bc_sigma_weight: float = 1.0,
        expert_bc_std_floor: tuple = (0.05, 0.03, 0.035, 0.06, 0.05, 0.035, 0.33),
        map_queries: int = 8,
        map_dim: int = 128,
        map_heads: int = 4,
        encoder_weights: str = "",
        encoder_backbone_lr_scale: float = 0.1,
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
        self.token_input = encoder_type == "map"
        assert not (self.token_input and image_aug), "map encoder: augment images in the env, before the frozen encoder"
        super().__init__(*args, **kwargs)
        self.encoder = encoder.to(self.device)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.image_group, self.state_group = image_group, state_group
        self.expert_bc_weight, self._bc_target, self._bc_loss_sum = float(expert_bc_weight), None, 0.0
        assert expert_bc_loss in ("mse", "weighted_l2"), expert_bc_loss
        self.expert_bc_loss, self._bc_std_floor = expert_bc_loss, torch.tensor(
            list(expert_bc_std_floor), dtype=torch.float32
        )
        self._bc_mu_sum = self._bc_sigma_sum = 0.0
        self.expert_bc_sigma_weight = expert_bc_sigma_weight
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
        self.aux_head = self.aux_optimizer = None
        self._aux_loss_sum = 0.0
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
        self.image_aug = OmniResetImageAug() if image_aug else None

    # -- features --------------------------------------------------------------------------------------------------
    @property
    def policy_encoder(self) -> nn.Module:
        """The encoder the actor reads (shared with the critic)."""
        return self.encoder

    def _encode(self, obs: TensorDict, encoder: nn.Module) -> torch.Tensor:
        return encoder(obs[self.image_group].float(), obs[self.state_group].float())

    def _feature_td(self, feature: torch.Tensor) -> TensorDict:
        return TensorDict({FEATURE_GROUP: feature}, batch_size=[feature.shape[0]])

    # -- rollout ---------------------------------------------------------------------------------------------------
    def act(self, obs: TensorDict) -> torch.Tensor:
        with torch.no_grad():
            feature = self._encode(obs, self.encoder)
        actions = super().act(self._feature_td(feature))
        # the features carry no expert obs group, so the expert envs are applied here, on the raw obs
        actions = self._apply_expert_envs(obs, actions)
        self._last_obs = self._with_expert_label(obs)  # the replay buffer stores raw pixels + state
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

    def process_env_step(self, next_obs: TensorDict, rew: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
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
        super().process_env_step(self._with_expert_label(next_obs), rew, dones, extras)

    # -- learning --------------------------------------------------------------------------------------------------
    def update(self) -> dict:
        if not self.replay_buffer.can_sample():
            return {}
        sums = {"actor": 0.0, "critic": 0.0, "temperature": 0.0, "entropy": 0.0}
        num_actor_updates = 0
        gamma_n = self.gamma**self.n_steps
        num_updates = self.num_learning_epochs * self.num_mini_batches
        for _ in range(num_updates):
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
                both[self.image_group] = self.image_aug(both[self.image_group])
            online_all = self._encode(both, self.encoder)
            with torch.no_grad():
                target_all = self._encode(both, self.target_encoder)
            feat, next_feat = online_all.detach().chunk(2, dim=0)

            if self.update_step % self.actor_update_period == 0:
                self._bc_target = obs[BC_GROUP].float() if self.expert_bc_weight > 0.0 else None
                actor_loss, entropy = self._update_actor(feat, next_feat, feat, actions)
                sums["actor"] += actor_loss.item()
                sums["temperature"] += self._update_temperature(entropy).item()
                sums["entropy"] += entropy.item()
                num_actor_updates += 1

            aux_target = obs[self.aux_group].float() if self.aux_group else None
            sums["critic"] += self._update_critic_rgb(
                online_all, target_all, next_feat, actions, rewards, terminated, gamma_n, aux_target
            ).item()
            with torch.no_grad():
                self._ema_update()
                if self.encoder_optimizer is not None:
                    torch._foreach_lerp_(
                        list(self.target_encoder.parameters()), list(self.encoder.parameters()), self.encoder_ema
                    )
            self.update_step += 1
        losses = {
            "actor": sums["actor"] / max(num_actor_updates, 1),
            "critic": sums["critic"] / num_updates,
            "temperature": sums["temperature"] / max(num_actor_updates, 1),
            "entropy": sums["entropy"] / max(num_actor_updates, 1),
        }
        losses.update(self.pop_actor_stats())
        if self.aux_group:
            losses["aux_state"] = self._aux_loss_sum / num_updates
            self._aux_loss_sum = 0.0
        losses["lr_actor"] = self.actor_optimizer.param_groups[0]["lr"]
        losses["lr_critic"] = self.critic_optimizer.param_groups[0]["lr"]
        losses["alpha"] = self.alpha
        if self.expert_bc_weight > 0.0:
            losses["expert_bc_weight"] = self.expert_bc_weight
            losses["expert_bc"] = self._bc_loss_sum / max(num_actor_updates, 1)
            self._bc_loss_sum = 0.0
            if self.expert_bc_loss != "mse":
                losses["expert_bc_mu"] = self._bc_mu_sum / max(num_actor_updates, 1)
                losses["expert_bc_sigma"] = self._bc_sigma_sum / max(num_actor_updates, 1)
                self._bc_mu_sum = self._bc_sigma_sum = 0.0
        if self.is_multi_gpu:
            self._sync_running_stats()
        if self.expert_buffer is not None:
            losses["expert_ratio"] = self.num_expert / self.replay_buffer._sample_batch_size
        return losses

    def _update_actor(self, actor_obs, actor_next_obs, critic_obs, actions_batch):
        """The base actor update plus ``expert_bc_weight`` x the BC loss against the state expert's label for the same
        observation (``self._bc_target``); unchanged without a target."""
        if self._bc_target is None:
            return super()._update_actor(actor_obs, actor_next_obs, critic_obs, actions_batch)
        actions_all, log_probs_all = self._actor_sample(torch.cat([actor_obs, actor_next_obs], dim=0), training=True)
        actions = torch.chunk(actions_all, 2, dim=0)[0]
        log_probs = torch.chunk(log_probs_all, 2, dim=0)[0]
        self.critic.critic.requires_grad_(False)
        qs, _ = self._critic_eval(critic_obs, actions, training=False)
        q = torch.minimum(qs[0], qs[1])
        self.critic.critic.requires_grad_(True)
        actor_loss = (log_probs * self.temperature().detach() - q).mean()
        if self.actor_bc_alpha > 0:
            actor_loss = (
                actor_loss
                + self.actor_bc_alpha * torch.abs(q).mean().detach() * ((actions - actions_batch) ** 2).mean()
            )
        if self.expert_bc_loss == "weighted_l2":
            # rsl_rl DistillationDAggerWeighted (DEXTRAH-style): teacher-std-weighted L2 norm on the mean + L2 norm on
            # the std, pre-squash, in the same BatchNorm mode as the SAC term (without moving the running statistics)
            n = actor_obs.shape[0]
            norms = [m for m in self.actor.modules() if hasattr(m, "momentum") and hasattr(m, "running_mean")]
            saved = [m.momentum for m in norms]
            for m in norms:
                m.momentum = 0.0
            s_mu, s_sig = self.actor.get_mean_and_std(torch.cat([actor_obs, actor_next_obs], dim=0), training=True)
            for m, v in zip(norms, saved):
                m.momentum = v
            t_mu, t_sig = self._bc_target.chunk(2, dim=-1)
            sq = ((s_mu[:n].float() - t_mu) ** 2 / t_sig.clamp_min(1e-6) ** 2).sum(-1)
            mu_loss = torch.sqrt(sq + 1e-12).mean()
            sigma_loss = torch.norm(s_sig[:n].float() - t_sig, p=2, dim=-1).mean()
            bc_loss = mu_loss + self.expert_bc_sigma_weight * sigma_loss
            self._bc_mu_sum += mu_loss.item()
            self._bc_sigma_sum += sigma_loss.item()
        else:
            bc_loss = ((actions.float() - self._bc_target) ** 2).mean()
        actor_loss = actor_loss + self.expert_bc_weight * bc_loss
        entropy = -log_probs.mean()
        self._bc_loss_sum += bc_loss.item()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters(self.actor_parameters)
        self.actor_optimizer.step()
        self.actor_scheduler.step()
        with torch.no_grad():
            self._actor_normalize()
        return actor_loss.detach(), entropy.detach()

    def _critic_side_parameters(self) -> list[torch.nn.Parameter]:
        """Parameters stepped from the critic loss (+ aux loss): critic, trainable encoder, aux head."""
        params = list(self.critic_parameters)
        if self.encoder_optimizer is not None:
            params += list(self.encoder.parameters())
        if self.aux_head is not None:
            params += list(self.aux_head.parameters())
        return params

    def _rgb_modules(self) -> list[nn.Module]:
        return [self.encoder, self.target_encoder] + ([self.aux_head] if self.aux_head is not None else [])

    @torch.no_grad()
    def _broadcast_rgb_state(self) -> None:
        """Rank 0's encoder, target encoder and aux head (+ aux normalizer) to every rank."""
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
    ) -> torch.Tensor:
        """Holiday ``_update_critic`` with the target critic on target-encoder features and the online critic on online
        (gradient-carrying) features; the critic loss (plus ``aux_weight`` x the aux state-prediction loss) also steps
        the encoder."""
        with torch.no_grad():
            next_actions, next_log_probs = self._actor_sample(actor_next_obs, training=False)
            next_actions, next_log_probs = next_actions.clone(), next_log_probs.clone()
            next_actor_entropy = self.temperature() * next_log_probs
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
        _, pred_q_infos = self.critic.evaluate(online_all, act_all, training=True)
        pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]
        critic_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean()
        loss = critic_loss
        if aux_target is not None:
            image_embed = online_all[: aux_target.shape[0], : self.image_embed_dim]
            aux_loss = F.mse_loss(self.aux_head(image_embed), self._aux_normalize(aux_target))
            loss = critic_loss + self.aux_weight * aux_loss
            self._aux_loss_sum += aux_loss.item()
            self.aux_optimizer.zero_grad(set_to_none=True)

        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad(set_to_none=True)
        loss.backward()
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

    def train_mode(self) -> None:
        super().train_mode()
        self.encoder.train()
        if self.aux_head is not None:
            self.aux_head.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.encoder.eval()

    def save(self) -> dict:
        saved = super().save()
        saved["encoder_state_dict"] = self.encoder.state_dict()
        if self.aux_head is not None:
            saved["aux_head_state_dict"] = self.aux_head.state_dict()
            saved["aux_optimizer_state_dict"] = self.aux_optimizer.state_dict()
            saved["aux_normalizer"] = {"mean": self.aux_mean, "m2": self.aux_m2, "count": self.aux_count}
        saved["target_encoder_state_dict"] = self.target_encoder.state_dict()
        if self.encoder_optimizer is not None:
            saved["encoder_optimizer_state_dict"] = self.encoder_optimizer.state_dict()
            saved["encoder_scheduler_state_dict"] = self.encoder_scheduler.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.encoder.load_state_dict(loaded_dict["encoder_state_dict"], strict=strict)
        self.target_encoder.load_state_dict(loaded_dict["target_encoder_state_dict"], strict=strict)
        if self.encoder_optimizer is not None and (load_cfg is None or load_cfg.get("optimizer", True)):
            self.encoder_optimizer.load_state_dict(loaded_dict["encoder_optimizer_state_dict"])
            self.encoder_scheduler.load_state_dict(loaded_dict["encoder_scheduler_state_dict"])
        if self.aux_head is not None and "aux_head_state_dict" in loaded_dict:
            self.aux_head.load_state_dict(loaded_dict["aux_head_state_dict"], strict=strict)
            norm = loaded_dict["aux_normalizer"]
            self.aux_mean, self.aux_m2, self.aux_count = (norm[k].to(self.device) for k in ("mean", "m2", "count"))
            if load_cfg is None or load_cfg.get("optimizer", True):
                self.aux_optimizer.load_state_dict(loaded_dict["aux_optimizer_state_dict"])
        return super().load(loaded_dict, load_cfg, strict)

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

        encoder_type = alg_cfg.get("encoder_type", "pixel")
        if encoder_type == "resnet18":
            encoder = ResNetStateEncoder(
                tuple(obs[image_group].shape[1:]),
                obs[state_group].shape[-1],
                alg_cfg.get("image_embed_dim", 256),
                alg_cfg.get("state_embed_dim", 64),
                num_cameras=alg_cfg.get("encoder_num_cameras", 2),
                weights_path=alg_cfg.get("encoder_weights", ""),
                freeze_backbone=alg_cfg.get("encoder_backbone_lr_scale", 0.1) == 0.0,
            ).to(device)
        elif encoder_type == "map":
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
            assert encoder_type == "pixel", f"unknown encoder_type {encoder_type!r}"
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
        feature = self.alg._encode(obs, self.alg.encoder)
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
    """"pixel" (CNN + state projection), "resnet18" (one ResNet-18 per camera, see ``encoder_weights``) or "map"
    (attention pooling over frozen patch tokens in ``image_group``, shape (num_cameras * T, D); ``encoder_num_cameras``
    heads)."""
    map_queries: int = 8
    """map encoder: learnable queries per camera."""
    map_dim: int = 128
    """map encoder: attention width (tokens are projected from D to this)."""
    map_heads: int = 4
    encoder_weights: str = ""
    """resnet18 encoder: torchvision state dict to start from (e.g. ImageNet resnet18-f37072fd.pth; "" = random init)."""
    encoder_backbone_lr_scale: float = 0.1
    """LR of a pretrained encoder backbone (resnet18 trunks) relative to the encoder LR; 0 freezes the trunks."""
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
    """Weight of the aux MSE (on running-normalized targets) added to the critic loss; it also trains the encoder."""
    expert_bc_weight: float = 0.0
    """Weight of a behaviour-cloning loss added to the actor loss against the state expert's label for the same
    observation, on every replayed transition (needs ``expert_policy_checkpoint``; 0 = off)."""
    expert_bc_loss: str = "mse"
    """"mse" (sampled action vs the expert's action) or "weighted_l2": teacher-std-weighted L2 norm on the mean + L2
    norm on the std, pre-squash (DEXTRAH-style, as rsl_rl DistillationDAggerWeighted); needs an expert with a Gaussian
    output distribution."""
    expert_bc_std_floor: tuple = (0.05, 0.03, 0.035, 0.06, 0.05, 0.035, 0.33)
    """weighted_l2: per-dim floor of the teacher's pre-squash std."""
    expert_bc_sigma_weight: float = 1.0
    """Weight of the std term of ``weighted_l2`` (0 = the entropy controller alone sets the policy std)."""
    image_aug: bool = False
    """Apply the OmniReset distillation image randomization (``OmniResetImageAug``) to the sampled update batches."""
