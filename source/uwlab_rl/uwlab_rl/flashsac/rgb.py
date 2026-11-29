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
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from isaaclab.utils import configclass
from rsl_rl.utils import resolve_obs_groups
from rsl_rl_flashsac.models import FlashSACActor, FlashSACCritic
from rsl_rl_flashsac.modules.flash_sac_layers import EnsembleUnitBatchNorm, UnitBatchNorm, safe_tanh_log_det_jacobian
from rsl_rl_flashsac.utils import resolve_callable

from .demo_mixing import FlashSACDemo, FlashSACDemoAlgorithmCfg
from . import qprop
from .trust import ResidualTrust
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


class StateOnlyEncoder(nn.Module):
    """Debug bypass: feature = the raw state input (no CNN, no projection, no parameters)."""

    def __init__(self, state_dim: int):
        super().__init__()
        self.out_dim = state_dim

    def normalize_parameters(self) -> None:
        pass

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return state


class AdvantageHead(nn.Module):
    """g(h, eps), zero-initialized output; A = g - E_eps[g] is centered under the policy by construction."""

    def __init__(self, hidden_dim: int, num_actions: int, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_dim + num_actions, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, eps: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """A(s, a) for h (B, H), eps (B, A); ``samples`` (K, B, A) are standard-normal policy actions."""
        g = self.net(torch.cat([h, eps], dim=-1)).squeeze(-1)
        hk = h.unsqueeze(0).expand(samples.shape[0], -1, -1)
        return g - self.net(torch.cat([hk, samples], dim=-1)).squeeze(-1).mean(0)


def random_shift(images: torch.Tensor, pad: int, num_cameras: int) -> torch.Tensor:
    """Per-sample, per-camera random integer translation by up to ``pad`` pixels (edge padding)."""
    b, c, h, w = images.shape
    n = c // num_cameras
    x = F.pad(images.float().reshape(b * num_cameras, n, h, w), (pad,) * 4, mode="replicate")
    dy, dx = (torch.randint(0, 2 * pad + 1, (b * num_cameras,), device=images.device) for _ in range(2))
    rows = (dy[:, None] + torch.arange(h, device=images.device))[:, None, :, None].expand(-1, n, -1, x.shape[-1])
    x = x.gather(2, rows)
    cols = (dx[:, None] + torch.arange(w, device=images.device))[:, None, None, :].expand(-1, n, h, -1)
    return x.gather(3, cols).reshape(b, c, h, w)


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
        aux_dim: int = 0,
        aux_expert_only: bool = False,
        policy_ema: float = 0.0,
        actor_learning_rate: float = -1.0,
        temperature_learning_rate: float = -1.0,
        critic_backup: str = "learned",
        critic_backup_reduce: str = "min",
        backup_mix_w0: float = 1.0,
        backup_mix_w_end: float = 0.0,
        backup_mix_anneal_updates: int = 0,
        anchor_coef: float = 0.0,
        anchor_coef_end: float = 0.0,
        anchor_anneal_updates: int = 0,
        trust_proxy: str = "none",
        trust_samples: int = 8,
        actor_delay_updates: int = 0,
        backup_mix_guard_margin: float = 0.0,
        onpolicy: bool = False,
        onpolicy_batch_iters: int = 1,
        onpolicy_epochs: int = 4,
        onpolicy_minibatches: int = 1,
        onpolicy_clip: float = 0.2,
        onpolicy_kl_coef: float = 0.0,
        onpolicy_target_kl: float = 0.0,
        onpolicy_lambda: float = 1.0,
        onpolicy_critic_target: str = "return",
        onpolicy_critic_lambda: float = 0.95,
        onpolicy_critic_steps: int = 32,
        onpolicy_critic_expert: int = 0,
        onpolicy_v: str = "mean_action",
        onpolicy_v_samples: int = 4,
        onpolicy_bn: str = "running",
        onpolicy_eta: str = "conservative",
        onpolicy_eta_scope: str = "batch",
        onpolicy_entropy_coef: float = 0.0,
        onpolicy_normalize: bool = True,
        onpolicy_actor: str = "pg",
        awr_beta: float = 1.0,
        awr_max_weight: float = 20.0,
        awr_encoder: str = "actor_value",
        awr_value_lr: float = 1e-4,
        awr_std_floor: float = 0.0,
        awr_adv_norm: str = "batch",
        num_eval_envs: int = 0,
        pbrs_coef: float = 0.0,
        backup_mix_trust: str = "schedule",
        trust_tol: float = 0.02,
        trust_prior_std: float = 0.005,
        trust_forget: float = 0.9995,
        trust_center: bool = False,
        actor_kl_coef: float = 0.0,
        actor_bn: str = "update",
        critic_bn: str = "update",
        actor_encoder: str = "shared",
        awac_ref_period: int = 0,
        awac_v_ema: float = 0.0,
        critic_image_shift: int = 0,
        split_adv: bool = False,
        split_adv_lr: float = 3e-4,
        split_adv_samples: int = 32,
        critic_min_v: float = 0.0,
        critic_entropy: bool = True,
        onestep: bool = False,
        onestep_ens: int = 5,
        onestep_kappa: float = 0.0,
        onestep_gate: str = "clip",
        onestep_bootstrap: bool = True,
        onestep_prior_scale: float = 0.0,
        onestep_warmup_episodes: int = 0,
        **kwargs,
    ):
        del state_embed_dim, encoder_type, encoder_num_cameras, encoder_width  # consumed by construct_algorithm
        assert critic_backup in ("learned", "frozen_soft", "frozen_hard", "mix"), f"unknown critic_backup {critic_backup!r}"
        assert critic_backup_reduce in ("min", "mean"), f"unknown critic_backup_reduce {critic_backup_reduce!r}"
        assert trust_proxy in ("none", "entropy", "action_var"), f"unknown trust_proxy {trust_proxy!r}"
        self.critic_backup, self.critic_backup_reduce = critic_backup, critic_backup_reduce
        self.backup_mix = (backup_mix_w0, backup_mix_w_end, backup_mix_anneal_updates)
        self.anchor = (anchor_coef, anchor_coef_end, anchor_anneal_updates)
        self.trust_proxy, self.trust_samples = trust_proxy, trust_samples
        self.actor_delay_updates = actor_delay_updates
        self.backup_mix_guard_margin = backup_mix_guard_margin
        self._stat_sums: dict[str, float] = {}
        self._backup_src: dict | None = None
        assert onpolicy_critic_target in ("return", "td"), f"unknown onpolicy_critic_target {onpolicy_critic_target!r}"
        assert onpolicy_v in ("mean_action", "sample"), f"unknown onpolicy_v {onpolicy_v!r}"
        assert onpolicy_bn in ("running", "batch"), f"unknown onpolicy_bn {onpolicy_bn!r}"
        assert onpolicy_eta in ("none", "full", "conservative", "aggressive", "adaptive"), onpolicy_eta
        assert onpolicy_eta_scope in ("batch", "sample"), onpolicy_eta_scope
        assert not onpolicy or critic_backup == "learned", "onpolicy trains Q_online on its own targets"
        self.onpolicy = onpolicy
        self.op = dict(
            batch_iters=onpolicy_batch_iters, epochs=onpolicy_epochs, minibatches=onpolicy_minibatches,
            clip=onpolicy_clip, kl_coef=onpolicy_kl_coef, target_kl=onpolicy_target_kl, lam=onpolicy_lambda,
            critic_target=onpolicy_critic_target, critic_lam=onpolicy_critic_lambda, critic_steps=onpolicy_critic_steps,
            critic_expert=onpolicy_critic_expert, v=onpolicy_v, v_samples=onpolicy_v_samples, bn=onpolicy_bn,
            eta=onpolicy_eta, eta_scope=onpolicy_eta_scope, entropy_coef=onpolicy_entropy_coef,
            normalize=onpolicy_normalize, actor=onpolicy_actor, awr_beta=awr_beta, awr_max_weight=awr_max_weight,
            awr_encoder=awr_encoder, awr_value_lr=awr_value_lr, awr_std_floor=awr_std_floor, awr_adv_norm=awr_adv_norm,
        )
        assert awr_adv_norm in ("batch", "running", "none"), awr_adv_norm
        self._awr_adv_std: torch.Tensor | None = None
        self.num_eval_envs = num_eval_envs  # the last K envs act deterministically and are never stored
        self._n_train: int | None = None  # running (EMA) advantage std for awr_adv_norm=running
        assert onpolicy_actor in ("pg", "awr"), onpolicy_actor
        assert awr_encoder in ("frozen", "actor", "actor_value"), awr_encoder
        self._awr_dv: nn.Module | None = None
        self._awr_dv_opt = None
        self._op_chunks: list[list[dict]] = []
        self._op_steps: list[dict] = []
        self._op_pending: dict | None = None
        self.pbrs_coef = pbrs_coef
        assert backup_mix_trust in ("schedule", "bayes"), backup_mix_trust
        assert backup_mix_trust == "schedule" or critic_backup == "mix" or anchor_coef > 0.0, \
            "backup_mix_trust=bayes gates critic_backup=mix and/or the anchor"
        self.backup_mix_trust = backup_mix_trust
        self._rtrust_cfg = dict(tol=trust_tol, prior_std=trust_prior_std, forget=trust_forget)
        self._rtrust: ResidualTrust | None = None
        self.trust_center = trust_center
        self.actor_kl_coef = actor_kl_coef
        self._src_actor_feat: torch.Tensor | None = None
        self._delta_src = None  # running mean of the residual on expert (source-domain) rows
        assert not aux_expert_only or aux_group, "aux_expert_only needs an aux_group"
        if aux_expert_only:
            kwargs["expert_extra_groups"] = (aux_group,)
        super().__init__(*args, **kwargs)
        assert not aux_expert_only or self.expert_buffer is not None, "aux_expert_only needs an expert buffer"
        if actor_kl_coef > 0.0:
            self.actor_reg = self._kl_to_source
        assert actor_bn in ("update", "frozen"), actor_bn
        self.actor_bn = actor_bn
        if actor_bn == "frozen":
            for m in self.actor.modules():
                if isinstance(m, UnitBatchNorm):
                    m.frozen_stats = True
        assert critic_bn in ("update", "frozen"), critic_bn
        self.critic_bn = critic_bn
        if critic_bn == "frozen":
            for m in self.critic.modules():  # online + target critic; the frozen source copy inherits the flag
                if isinstance(m, EnsembleUnitBatchNorm):
                    m.frozen_stats = True
        # per-network peak LRs on the shared warmup-cosine shape (negative = learning_rate_peak)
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
        self.encoder_ema = encoder_ema
        self.encoder_optimizer = self.encoder_scheduler = None
        if encoder_lr_scale == 0.0:
            self.encoder.requires_grad_(False)
        elif any(True for _ in self.encoder.parameters()):
            self.encoder_optimizer = torch.optim.Adam(
                self.encoder.parameters(), lr=encoder_lr_scale * self.critic_optimizer.param_groups[0]["initial_lr"]
            )
            # same LR schedule as the critic (stepped once per critic update)
            self.encoder_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.encoder_optimizer, lr_lambda=self.critic_scheduler.lr_lambdas[0]
            )
        assert actor_encoder in ("shared", "frozen", "actor"), actor_encoder
        assert actor_encoder == "shared" or not self.onpolicy, "a separate actor encoder is off-policy only"
        self.actor_encoder_mode = actor_encoder
        self.actor_encoder, self.actor_encoder_optimizer = self.encoder, None
        if actor_encoder != "shared":
            # own copy (loaded from the same checkpoint weights): the critic loss never moves the actor's features
            self.actor_encoder = copy.deepcopy(self.encoder)
            if actor_encoder == "frozen" or not any(True for _ in self.actor_encoder.parameters()):
                self.actor_encoder.requires_grad_(False)
            else:
                self.actor_encoder.requires_grad_(True)
                self.actor_encoder_optimizer = torch.optim.Adam(
                    self.actor_encoder.parameters(), lr=self.actor_optimizer.param_groups[0]["lr"])
        # AWAC variants: reference-policy advantages (Q^{pi_ref} - V^{pi_ref}, pi_ref refreshed every awac_ref_period
        # updates, also the critic's bootstrap policy) / a slow EMA critic for the baseline V (fast Q, slow V)
        self.awac_ref_period, self.awac_v_ema = awac_ref_period, awac_v_ema
        self._ref_actor = self._slow_critic = None
        self._ref_ready = self._slow_ready = False
        self._ref_encoder = None
        if awac_ref_period > 0:
            assert self.actor_update == "awac" and actor_encoder in ("frozen", "actor"), \
                "awac_ref_period: awac + a separate (frozen or actor-trained) actor encoder"
            self._ref_actor = copy.deepcopy(self.actor).requires_grad_(False)
            self.awac_baseline_actor = self._ref_actor
            if actor_encoder == "actor":  # pi_ref = (encoder, head) snapshot, so its features do not drift between refreshes
                self._ref_encoder = copy.deepcopy(self.actor_encoder).requires_grad_(False)
        if awac_v_ema > 0.0:
            assert self.actor_update == "awac", "awac_v_ema needs actor_update=awac"
            self._slow_critic = copy.deepcopy(self.critic.critic).requires_grad_(False)
            self.awac_baseline_critic = self._slow_critic
        # extend the critic's value support down to critic_min_v (applied in load()); entropy term in the critic target
        self.critic_min_v, self.critic_entropy = critic_min_v, critic_entropy
        # critic-only random image shifts (DrQ), pixels
        self.critic_image_shift = critic_image_shift
        # split critic: V(s) = Q(s, mean of pi_ref) + a centered advantage head A(s, a) (online rows)
        self.split_adv, self.split_adv_samples = split_adv, split_adv_samples
        self.adv_head = self.adv_optimizer = None
        self._split_feat: torch.Tensor | None = None
        self._split_probs: tuple | None = None
        if split_adv:
            assert self._ref_actor is not None and self.awac_online_only and critic_backup == "learned" and not onestep, \
                "split_adv: ref-policy AWAC on online rows with the learned backup"
            assert split_adv_samples % 2 == 0, "split_adv_samples must be even (antithetic pairs)"
            n_act = self.actor.predictor.mean_bias.shape[0]
            self.adv_head = AdvantageHead(self.actor.post_norm.weight.shape[0], n_act).to(self.device)
            self.adv_optimizer = torch.optim.AdamW(self.adv_head.parameters(), lr=split_adv_lr, weight_decay=1e-2)
            self.awac_adv_override = self._split_awac_adv
        # one-step improvement: the frozen base policy (self.actor, never trained) collects every training episode; an
        # ensemble of critics initialized from Q_sim regresses Monte Carlo returns of those episodes (Q^{pi_base} in the
        # target domain); a separate candidate actor pi_theta is trained by AWAC on the base actions with
        # w = exp(max(LCB(A), 0) / awac_lambda), and only acts in the eval envs
        self.onestep = onestep
        self.os_cfg = dict(ens=onestep_ens, kappa=onestep_kappa, gate=onestep_gate, bootstrap=onestep_bootstrap,
                           prior=onestep_prior_scale, warmup=onestep_warmup_episodes)
        self._os_priors: list = []
        self._os_episodes = 0
        self._os_actor = self._os_actor_opt = None
        self._os_heads, self._os_opts, self._os_norms = [], [], []
        self._os_store: dict | None = None
        self._os_cur: dict = {}
        if onestep:
            assert onestep_ens >= 1 and onestep_gate in ("clip", "raw"), (onestep_ens, onestep_gate)
            assert actor_encoder == "frozen" and actor_bn == "frozen" and critic_bn == "frozen", \
                "onestep needs actor_encoder=frozen, actor_bn=frozen, critic_bn=frozen (fixed features / normalization)"
            assert not self.onpolicy and self._ref_actor is None and self._slow_critic is None
        assert not self.use_amp, "FlashSACRGB keeps fp32 (use_amp=False)"
        # auxiliary state prediction: a head on the image embedding regresses the (running-normalized) aux_group obs
        self.aux_group, self.aux_weight, self.image_embed_dim = aux_group, aux_weight, image_embed_dim
        self.aux_expert_only = aux_expert_only
        self._aux_loss_sum = 0.0
        self.aux_head = self.aux_optimizer = None
        if aux_expert_only:
            expert_dim = self.expert_buffer.observation[aux_group].shape[-1]
            assert aux_dim in (0, expert_dim), f"aux_dim {aux_dim} != expert buffer's {aux_group} dim {expert_dim}"
            aux_dim = expert_dim
        if aux_group:
            assert aux_head in ("linear", "mlp"), f"aux_head must be 'linear' or 'mlp', got {aux_head!r}"
            self.aux_head = (
                nn.Linear(image_embed_dim, aux_dim)
                if aux_head == "linear"
                else nn.Sequential(nn.Linear(image_embed_dim, aux_hidden_dim), nn.ReLU(), nn.Linear(aux_hidden_dim, aux_dim))
            ).to(self.device)
            self.aux_optimizer = torch.optim.Adam(self.aux_head.parameters(), lr=self.critic_optimizer.param_groups[0]["initial_lr"])
            self.aux_mean = torch.zeros(aux_dim, device=self.device)
            self.aux_m2 = torch.zeros(aux_dim, device=self.device)
            self.aux_count = torch.zeros((), device=self.device)
        # EMA copy of the policy (actor + encoder, incl. BatchNorm stats), updated after every gradient update
        self.policy_ema = policy_ema
        self.ema_actor = self.ema_encoder = None
        if policy_ema > 0.0:
            self.ema_actor = copy.deepcopy(self.actor).requires_grad_(False)
            self.ema_encoder = copy.deepcopy(self.actor_encoder).requires_grad_(False)

    @staticmethod
    def _rescale_lr(optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LambdaLR, scale: float) -> None:
        """Multiply an optimizer's base LR by ``scale``; its LambdaLR keeps the same lambda (lr = base_lr * lambda)."""
        for group in optimizer.param_groups:
            group["initial_lr"] *= scale
            group["lr"] *= scale
        scheduler.base_lrs = [lr * scale for lr in scheduler.base_lrs]
        scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]

    # -- value support -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _extend_support(self) -> None:
        """Prepend bins so the support reaches critic_min_v. New bins copy the old lowest bin's weights and share its
        probability mass; parameters are resized in place (same Parameter objects)."""
        lo, hi, n = self.critic.min_v, self.critic.max_v, self.critic.num_bins
        width = (hi - lo) / (n - 1)
        add = round((lo - self.critic_min_v) / width)
        assert add > 0 and abs(lo - add * width - self.critic_min_v) < 1e-6, f"critic_min_v must be {lo} - k * {width}"
        for net in (self.critic.critic, self.critic.critic_target):
            pr = net.predictor
            w, b = pr.w.weight.data, pr.bias.data
            pr.w.weight.data = torch.cat([w[:, :1].expand(-1, add, -1), w], dim=1).clone()
            b = torch.cat([b[:, :1].expand(-1, add), b], dim=1).clone()
            b[:, : add + 1] -= math.log(add + 1)
            pr.bias.data = b
            pr.w.weight.grad = pr.bias.grad = None
            pr.bin_values = torch.linspace(self.critic_min_v, hi, n + add, device=b.device).reshape(1, 1, -1)
            for q in (pr.w.weight, pr.bias):
                self.critic_optimizer.state.pop(q, None)
        self.critic.num_bins, self.critic.min_v = n + add, self.critic_min_v

    # -- split critic ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _split_policy(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """pi_ref's last hidden layer, pre-tanh mean and std."""
        a = self._ref_actor
        x = a.embedder(feat, False)
        for block in a.encoder:
            x = block(x, False)
        x = a.post_norm(x)
        mean, std = a.predictor.get_mean_and_std(x, False)
        return x.float(), mean.float(), std.float()

    def _split_a(self, h, mean, std, actions) -> torch.Tensor:
        eps = ((torch.atanh(actions.float().clamp(-0.999, 0.999)) - mean) / std).clamp(-5.0, 5.0)
        z = torch.randn(self.split_adv_samples // 2, *eps.shape, device=eps.device)
        return self.adv_head(h, eps, torch.cat([z, -z]))

    @torch.no_grad()
    def _split_awac_adv(self, actions: torch.Tensor) -> torch.Tensor:
        return self._split_a(*self._split_policy(self._split_feat), actions)

    def _update_split_adv(self, h, mean, std, actions, delta: torch.Tensor) -> None:
        with torch.enable_grad():
            adv = self._split_a(h, mean, std, actions)
            loss = F.mse_loss(adv, delta)
            self.adv_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.adv_optimizer.step()
        with torch.no_grad():
            adv = adv.detach()
            self._stat("split_adv_std", adv.std())
            self._stat("split_delta_std", delta.std())
            self._stat("split_delta_mean", delta.mean())
            self._stat("split_corr", ((adv - adv.mean()) * (delta - delta.mean())).mean()
                       / (adv.std() * delta.std()).clamp_min(1e-8))

    # -- features --------------------------------------------------------------------------------------------------
    def _encode(self, obs: TensorDict, encoder: nn.Module) -> torch.Tensor:
        return encoder(obs[self.image_group].float(), obs[self.state_group].float())

    def _feature_td(self, feature: torch.Tensor) -> TensorDict:
        return TensorDict({FEATURE_GROUP: feature}, batch_size=[feature.shape[0]])

    # -- rollout ---------------------------------------------------------------------------------------------------
    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.onpolicy:
            return self._act_onpolicy(obs)
        if self.onestep and self._os_actor is None:
            self._onestep_init()
        with torch.no_grad():
            feature = self._encode(obs, self.actor_encoder)
        actions = super().act(self._feature_td(feature))
        # the features carry no expert obs group, so the expert envs are applied here, on the raw obs
        actions = self._apply_expert_envs(obs, actions)
        actions = self._eval_rows_deterministic(feature, actions)
        self._last_obs = obs  # the replay buffer stores raw pixels + state
        return actions

    @torch.no_grad()
    def _eval_rows_deterministic(self, feature: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Eval envs (the last num_eval_envs rows) act with tanh(mean) of the current policy."""
        self._n_train = feature.shape[0] - self.num_eval_envs
        if self.num_eval_envs > 0:
            assert self._n_train >= 1, "num_eval_envs must leave at least one training env"
            actor = self._os_actor if (self.onestep and self._os_actor is not None) else self.actor
            mean, _ = actor.get_mean_and_std(feature[self._n_train:], training=False)
            actions = actions.clone()
            actions[self._n_train:] = torch.tanh(mean)
        return actions

    def act_random(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act_random(obs)
        self._last_obs = obs
        return actions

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
        if self.num_eval_envs > 0:
            n = self._n_train
            next_obs, rew, dones = next_obs[:n], rew[:n], dones[:n]
            extras = {k: (v[:n] if k == "time_outs" else v) for k, v in extras.items()}
            self._last_obs = self._last_obs[:n]
            self._last_actions = self._last_actions[:n]
        if self.onpolicy:
            self._record_onpolicy(next_obs, rew, dones, extras)
        if self.onestep:
            self._onestep_record(rew, dones)
        super().process_env_step(next_obs, rew, dones, extras)

    # -- learning --------------------------------------------------------------------------------------------------
    def update(self) -> dict:
        if self.onpolicy:
            return self._update_onpolicy()
        if self.onestep:
            return self._update_onestep()
        if not self.replay_buffer.can_sample():
            return {}
        if self.needs_source and self._backup_src is None:
            self.freeze_backup_source()
        sums = {"actor": 0.0, "critic": 0.0, "temperature": 0.0, "entropy": 0.0, "aux": 0.0}
        num_actor_updates = 0
        gamma_n = self.gamma**self.n_steps
        num_updates = self.num_learning_epochs * self.num_mini_batches
        for _ in range(num_updates):
            with torch.no_grad():
                if self._ref_actor is not None and (not self._ref_ready or self.update_step % self.awac_ref_period == 0):
                    self._ref_actor.load_state_dict(self.actor.state_dict())
                    if self._ref_encoder is not None:
                        self._ref_encoder.load_state_dict(self.actor_encoder.state_dict())
                    self._ref_ready = True
                if self._slow_critic is not None and not self._slow_ready:
                    self._slow_critic.load_state_dict(self.critic.critic.state_dict())
                    self._slow_ready = True
            batch = self._sample_batch()
            obs = batch["observation"].to(self.device)
            next_obs = batch["next_observation"].to(self.device)
            actions = batch["action"].to(self.device)
            rewards = batch["reward"].to(self.device)
            terminated = batch["terminated"].to(self.device)
            if self.reward_normalizer is not None:
                rewards = self.reward_normalizer.normalize_rewards(rewards)

            both = torch.cat([obs, next_obs], dim=0)
            both_c = both
            if self.critic_image_shift > 0:
                both_c = both.clone(recurse=False)
                both_c[self.image_group] = random_shift(both[self.image_group], self.critic_image_shift,
                                                        getattr(self.encoder, "num_cameras", 1))
            online_all = self._encode(both_c, self.encoder)
            with torch.no_grad():
                target_all = self._encode(both_c, self.target_encoder)
            feat, next_feat = online_all.detach().chunk(2, dim=0)
            do_actor = self.update_step % self.actor_update_period == 0 and self.update_step >= self.actor_delay_updates
            a_feat, a_next = feat, next_feat
            if self.actor_encoder is not self.encoder:
                with torch.set_grad_enabled(do_actor and self.actor_encoder_optimizer is not None):
                    a_feat, a_next = self._encode(both, self.actor_encoder).chunk(2, dim=0)
            r_next = a_next.detach()  # pi_ref's next-state features (critic bootstrap)
            if self._ref_encoder is not None:
                with torch.no_grad():
                    r_feat, r_next = self._encode(both, self._ref_encoder).chunk(2, dim=0)
                self.awac_baseline_obs = r_feat
            if self.split_adv:
                self._split_feat = r_feat if self._ref_encoder is not None else a_feat.detach()

            if do_actor:
                if self.actor_kl_coef > 0.0:
                    with torch.no_grad():
                        self._src_actor_feat = self._encode(both, self._backup_src["encoder"])  # (s, s')
                if self.actor_encoder_optimizer is not None:
                    self.actor_encoder_optimizer.zero_grad(set_to_none=True)
                actor_loss, entropy = self._update_actor(a_feat, a_next, feat, actions)
                if self.actor_encoder_optimizer is not None:
                    self.actor_encoder_optimizer.step()
                    with torch.no_grad():
                        self.actor_encoder.normalize_parameters()
                sums["actor"] += actor_loss.item()
                sums["temperature"] += self._update_temperature(entropy).item()
                sums["entropy"] += entropy.item()
                num_actor_updates += 1

            aux_target, aux_rows = None, slice(0, obs.batch_size[0])
            if self.aux_expert_only:
                if self.expert_extras is not None:
                    # expert rows are the last num_expert rows of the mini-batch (FlashSACDemo._sample_batch)
                    aux_target = self.expert_extras[self.aux_group].to(self.device).float()
                    aux_rows = slice(obs.batch_size[0] - aux_target.shape[0], obs.batch_size[0])
            elif self.aux_group:
                aux_target = obs[self.aux_group].float()
            backup_feats = None
            if self._backup_src is not None:
                with torch.no_grad():
                    backup_feats = self._encode(both, self._backup_src["encoder"]).chunk(2, dim=0)
            if self.pbrs_coef > 0.0:
                rewards = rewards + self.pbrs_coef * self._pbrs_shaping(*backup_feats, terminated, gamma_n)
            sums["critic"] += self._update_critic_rgb(
                online_all, target_all, r_next, actions, rewards, terminated, gamma_n, aux_target, aux_rows,
                backup_feats=backup_feats,
            ).item()
            with torch.no_grad():
                self._ema_update()
                if self._slow_critic is not None:
                    for e, b in zip(self._slow_critic.state_dict().values(), self.critic.critic.state_dict().values()):
                        if e.is_floating_point():
                            e.lerp_(b, self.awac_v_ema)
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
            losses["aux_state"] = self._aux_loss_sum / num_updates
            self._aux_loss_sum = 0.0
        if self.expert_buffer is not None:
            losses["expert_ratio"] = self.num_expert / self.replay_buffer._sample_batch_size
        return losses

    # -- one-step improvement on the frozen base policy ---------------------------------------------------------------
    def _onestep_init(self) -> None:
        """pi_theta and the critic ensemble start from the loaded (base / sim) actor and critic."""
        self._os_actor = copy.deepcopy(self.actor).requires_grad_(True)
        self._os_actor_opt = torch.optim.Adam(self._os_actor.parameters(), lr=self.actor_optimizer.param_groups[0]["lr"])
        self._os_actor_norm = self._build_weight_normalize_fn(self._os_actor)
        lr = self.critic_optimizer.param_groups[0]["initial_lr"]
        self._os_heads, self._os_opts, self._os_norms = [], [], []
        for _ in range(self.os_cfg["ens"]):
            h = copy.deepcopy(self.critic.critic).requires_grad_(True)
            self._os_heads.append(h)
            self._os_opts.append(torch.optim.Adam(h.parameters(), lr=lr))
            self._os_norms.append(self._build_weight_normalize_fn(h))
        # randomized prior functions (fixed, random): head j fits G - prior_scale * p_j and is read as E[Z_j] + scale p_j,
        # so the ensemble starts with spread ~ prior_scale and only contracts where target data pins it down
        self._os_priors = []
        if self.os_cfg["prior"] > 0.0:
            d_in = self.actor_encoder.out_dim + self.actor.predictor.mean_bias.shape[0]
            for _ in range(self.os_cfg["ens"]):
                p = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
                p = p.to(self.device).requires_grad_(False)
                self._os_priors.append({"net": p, "scale": None})

    @torch.no_grad()
    def _onestep_record(self, rew: torch.Tensor, dones: torch.Tensor) -> None:
        """Append the training envs' (feature, action, reward); on episode end write per-step discounted MC returns."""
        if self._os_actor is None:
            self._onestep_init()
        feat = self._encode(self._last_obs, self.actor_encoder)
        act = self._last_actions.float().clone()
        rew, dones = rew.reshape(-1).float().clone(), dones.reshape(-1).bool().clone()  # env buffers are reused in place
        for i in range(feat.shape[0]):
            cur = self._os_cur.setdefault(i, {"f": [], "a": [], "r": []})
            cur["f"].append(feat[i]); cur["a"].append(act[i]); cur["r"].append(rew[i])
            if bool(dones[i]):
                r = torch.stack(cur["r"])
                g = torch.zeros_like(r)
                run = torch.zeros((), device=r.device)
                for t in range(len(r) - 1, -1, -1):  # episode end (termination or time limit) = 0 continuation
                    run = r[t] + self.gamma * run
                    g[t] = run
                K = self.os_cfg["ens"]
                bw = (torch.poisson(torch.ones(K, device=r.device)) if self.os_cfg["bootstrap"]
                      else torch.ones(K, device=r.device))
                ep = {"f": torch.stack(cur["f"]), "a": torch.stack(cur["a"]), "g": g,
                      "w": bw.unsqueeze(0).expand(len(r), K).clone()}
                self._os_store = ep if self._os_store is None else {k: torch.cat([self._os_store[k], ep[k]])
                                                                    for k in ep}
                self._os_cur[i] = {"f": [], "a": [], "r": []}
                self._os_episodes += 1

    def _os_q(self, head: nn.Module, feat: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qs, info = head(feat, act, False)
        return qs.float().mean(0), info["log_prob"]

    @torch.no_grad()
    def _os_prior(self, j: int, feat: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """prior_scale * p_j(s, a), p_j standardized (unit std over the first batch it sees); zeros without priors."""
        if not self._os_priors:
            return torch.zeros(feat.shape[0], device=feat.device)
        pr = self._os_priors[j]
        raw = pr["net"](torch.cat([feat, act], dim=-1)).squeeze(-1)
        if pr["scale"] is None:
            pr["scale"] = (raw.mean(), raw.std().clamp(min=1e-6))
        return self.os_cfg["prior"] * (raw - pr["scale"][0]) / pr["scale"][1]

    def _os_value(self, j: int, feat: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self._os_q(self._os_heads[j], feat, act)[0] + self._os_prior(j, feat, act)

    def _update_onestep(self) -> dict:
        st = self._os_store
        if st is None or st["g"].shape[0] < 2:
            return {}
        n = st["g"].shape[0]
        B = self.replay_buffer._sample_batch_size
        num_updates = self.num_learning_epochs * self.num_mini_batches
        lo, hi, nb = self.critic.min_v, self.critic.max_v, self.critic.num_bins
        sums: dict[str, float] = {}

        def acc(k, v):
            sums[k] = sums.get(k, 0.0) + float(v)

        n_actor = 0
        for u in range(num_updates):
            idx = torch.randint(0, n, (B,), device=st["g"].device)
            f, a, g, bw = st["f"][idx], st["a"][idx], st["g"][idx], st["w"][idx]
            for j, (h, opt, norm) in enumerate(zip(self._os_heads, self._os_opts, self._os_norms)):
                target = qprop.two_hot(g - self._os_prior(j, f, a), lo, hi, nb)  # residual target under the prior
                _, lp = self._os_q(h, f, a)
                ce = -(target.unsqueeze(0) * lp.float()).sum(-1).mean(0)  # (B,), mean over the head's 2 members
                loss = (bw[:, j] * ce).sum() / bw[:, j].sum().clamp(min=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    norm()
                acc("critic", loss.item() / len(self._os_heads))
            if u % self.actor_update_period != 0 or self._os_episodes < self.os_cfg["warmup"]:
                continue
            n_actor += 1
            with torch.no_grad():
                M = self.awac_samples
                mb, sb = self.actor.get_mean_and_std(f, training=False)  # the base policy
                samp = torch.tanh(mb.unsqueeze(0) + sb.unsqueeze(0) * torch.randn(M, *mb.shape, device=mb.device))
                f_rep = f.repeat(M + 1, 1)
                a_all = torch.cat([a, samp.reshape(M * B, -1)])
                adv = torch.stack([(lambda q: q[:B] - q[B:].view(M, B).mean(0))(self._os_value(j, f_rep, a_all))
                                   for j in range(len(self._os_heads))])  # (K, B)
                mean_a = adv.mean(0)
                std_a = adv.std(0) if adv.shape[0] > 1 else torch.zeros_like(mean_a)
                lcb = mean_a - self.os_cfg["kappa"] * std_a
                z = lcb.clamp(min=0.0) if self.os_cfg["gate"] == "clip" else lcb
                w = torch.exp(z / self.awac_lambda).clamp(max=self.awac_max_weight)
            mean, std = self._os_actor.get_mean_and_std(f, training=True)
            raw_a = torch.atanh(a.clamp(-0.999, 0.999))
            logp = (torch.distributions.Normal(mean.float(), std.float()).log_prob(raw_a)
                    - safe_tanh_log_det_jacobian(raw_a)).sum(1)
            actor_loss = -(w * logp).mean()
            self._os_actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self._os_actor_opt.step()
            with torch.no_grad():
                self._os_actor_norm()
            acc("actor", actor_loss.item())
            acc("onestep_adv_std", mean_a.std().item())
            acc("onestep_ens_std", std_a.mean().item())
            acc("onestep_lcb_pos_frac", (lcb > 0).float().mean().item())
            acc("onestep_weight_mean", w.mean().item())
            acc("onestep_ess_frac", (w.sum() ** 2 / (w.pow(2).sum() * w.numel())).item())
            acc("onestep_std_ratio", (std / sb).mean().item())
        self.update_step += num_updates
        out = {"critic": sums.pop("critic", 0.0) / num_updates, "actor": sums.pop("actor", 0.0) / max(n_actor, 1),
               "temperature": 0.0, "entropy": 0.0, "onestep_rows": float(n)}
        out.update({k: v / max(n_actor, 1) for k, v in sums.items()})
        return out

    # -- on-policy policy gradient with a frozen-critic Q-Prop control variate (see qprop.py) -------------------------
    def _act_onpolicy(self, obs: TensorDict) -> torch.Tensor:
        """a = tanh(u), u ~ N(mu, sigma) with fresh noise every step (no repeated exploration noise), so a_t ~ pi(.|s_t)."""
        with torch.no_grad():
            feat = self._encode(obs, self.encoder)
            mean, std = self.actor.get_mean_and_std(feat, training=False)
            if self.op["actor"] == "awr" and self.op["awr_std_floor"] > 0.0:
                std = std.clamp_min(self.op["awr_std_floor"])
            u = mean + std * torch.randn_like(mean)
            actions = torch.tanh(u)
            logp = torch.distributions.Normal(mean, std).log_prob(u).sum(-1)
            actions = self._eval_rows_deterministic(feat, actions)
        n = self._n_train
        self.actor.last_action_std = std[:n].detach().clone()
        groups = obs[:n].select(self.image_group, self.state_group)
        self._op_pending = {"obs": groups.to("cpu").clone(), "u": u[:n].cpu(), "logp": logp[:n].cpu()}
        self._last_obs, self._last_actions = obs, actions
        return actions

    def _record_onpolicy(self, next_obs: TensorDict, rew: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        step, self._op_pending = self._op_pending, None
        assert step is not None, "process_env_step() before act()"
        dones = dones.float().reshape(-1).cpu()
        trunc = extras["time_outs"].float().reshape(-1).cpu() if "time_outs" in extras else torch.zeros_like(dones)
        step.update(reward=rew.float().reshape(-1).cpu(), terminated=(dones - trunc).clamp(min=0.0), truncated=trunc,
                    next_obs=next_obs.select(self.image_group, self.state_group).to("cpu").clone())
        self._op_steps.append(step)

    def _op_critic(self, module: nn.Module, feat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Mean over the critics of E[Z(s, a)], (B,). onpolicy_bn: "running" (BatchNorm running statistics: a fixed
        per-row function) or "batch" (statistics of this batch, CrossQ-style; running statistics left untouched)."""
        if self.op["bn"] == "running":
            return module(feat, actions, False)[0].mean(0)
        stats = [b for n, b in module.named_buffers() if "running_" in n]
        saved = [b.clone() for b in stats]
        qs = module(feat, actions, True)[0].mean(0)
        with torch.no_grad():
            for b, v in zip(stats, saved):
                b.copy_(v)
        return qs

    @torch.no_grad()
    def _op_value(self, feat: torch.Tensor) -> torch.Tensor:
        """V(s) = Q_online(s, tanh(mu(s))) ("mean_action") or the mean over onpolicy_v_samples a ~ pi ("sample")."""
        mean, std = self.actor.get_mean_and_std(feat, training=False)
        if self.op["v"] == "mean_action":
            return self._op_critic(self.critic.critic, feat, torch.tanh(mean))
        k, b = self.op["v_samples"], feat.shape[0]
        u = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(k, *mean.shape, device=mean.device)
        return self._op_critic(self.critic.critic, feat.repeat(k, 1), torch.tanh(u).reshape(k * b, -1)).view(k, b).mean(0)

    def _op_batch(self) -> dict:
        """The last onpolicy_batch_iters collection chunks, time-major (T, E); every chunk end is a bootstrap cut."""
        steps = [s for c in self._op_chunks for s in c]
        dev = self.device
        T, E = len(steps), steps[0]["u"].shape[0]
        cut = torch.zeros(T, E, device=dev)
        i = -1
        for c in self._op_chunks:
            i += len(c)
            cut[i] = 1.0
        stack = lambda k: torch.stack([s[k] for s in steps]).to(dev)  # noqa: E731
        trunc = stack("truncated")
        return {
            "T": T, "E": E,
            "obs": torch.stack([s["obs"] for s in steps]).reshape(-1).to(dev),
            "next_obs": torch.stack([s["next_obs"] for s in steps]).reshape(-1).to(dev),
            "u": stack("u").reshape(T * E, -1), "logp_old": stack("logp").reshape(-1),
            "reward": stack("reward"), "terminated": stack("terminated"), "end": ((trunc + cut) > 0).float(),
        }

    def _update_awr(self, bt: dict) -> dict:
        """Advantage-weighted regression on the latest batch with per-step credit from GAE(lambda), V = V_sim + dV:
        V_sim = frozen source value (as the PBRS potential), dV = zero-initialized head regressed to G_lambda - V_sim on
        target data. Actor loss -mean(w log pi(u|s)) at the stored pre-tanh samples, w = exp(z / beta) (z = batch-normalized
        advantage, clipped, mean 1). awr_encoder: frozen | actor (actor loss trains the encoder) | actor_value (+ dV loss)."""
        op, dev = self.op, self.device
        T, E = bt["T"], bt["E"]
        u, obs, next_obs = bt["u"], bt["obs"], bt["next_obs"]
        rew, term, end = bt["reward"], bt["terminated"], bt["end"]
        if self.reward_normalizer is not None:
            rew = self.reward_normalizer.normalize_rewards(rew.reshape(-1)).reshape(T, E)
        src = self._backup_src
        with torch.no_grad():
            phi, phi_n = self._pbrs_phi(self._encode(obs, src["encoder"]), self._encode(next_obs, src["encoder"]))
            f0, fn0 = self._encode(obs, self.encoder), self._encode(next_obs, self.encoder)
        if self._awr_dv is None:
            self._awr_dv = nn.Sequential(nn.Linear(f0.shape[1], 256), nn.ReLU(), nn.Linear(256, 1)).to(dev)
            nn.init.zeros_(self._awr_dv[2].weight)
            nn.init.zeros_(self._awr_dv[2].bias)
            self._awr_dv_opt = torch.optim.Adam(self._awr_dv.parameters(), lr=op["awr_value_lr"])
        with torch.no_grad():
            v = (phi + self._awr_dv(f0).squeeze(-1)).view(T, E)
            v_n = (phi_n + self._awr_dv(fn0).squeeze(-1)).view(T, E)
            G = qprop.lambda_returns(rew, v_n, term, end, op["lam"], self.gamma)
            adv = (G - v).reshape(-1)
            if op["awr_adv_norm"] == "none":
                z = adv  # raw advantages: weights go uniform as the true advantage spread vanishes
            elif op["awr_adv_norm"] == "running":
                bs = adv.std().clamp_min(1e-8)
                self._awr_adv_std = bs if self._awr_adv_std is None else 0.95 * self._awr_adv_std + 0.05 * bs
                z = (adv - adv.mean()) / self._awr_adv_std
            else:
                z = (adv - adv.mean()) / adv.std().clamp_min(1e-8)
            raw_w = torch.exp(z / op["awr_beta"])
            clip_frac = (raw_w >= op["awr_max_weight"]).float().mean()
            w = raw_w.clamp(max=op["awr_max_weight"])
            w = w / w.mean()
            dv_target = G.reshape(-1) - phi
        enc_a = op["awr_encoder"] in ("actor", "actor_value")
        enc_v = op["awr_encoder"] == "actor_value"
        B = T * E
        sums: dict[str, float] = {}
        n = 0
        for _ in range(op["epochs"]):
            for idx in torch.randperm(B, device=dev).chunk(op["minibatches"]):
                f = self._encode(obs[idx], self.encoder) if (enc_a or enc_v) else f0[idx]
                mean, std = self.actor.get_mean_and_std(f if enc_a else f.detach(), training=False)
                if op["awr_std_floor"] > 0.0:
                    std = std.clamp_min(op["awr_std_floor"])
                dist = torch.distributions.Normal(mean.float(), std.float())
                logp = dist.log_prob(u[idx]).sum(-1)
                actor_loss = -(w[idx] * logp).mean()
                v_loss = F.mse_loss(self._awr_dv(f if enc_v else f.detach()).squeeze(-1), dv_target[idx])
                loss = actor_loss + v_loss
                self.actor_optimizer.zero_grad(set_to_none=True)
                self._awr_dv_opt.zero_grad(set_to_none=True)
                if self.encoder_optimizer is not None:
                    self.encoder_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.actor_optimizer.step()
                self.actor_scheduler.step()
                self._awr_dv_opt.step()
                if (enc_a or enc_v) and self.encoder_optimizer is not None:
                    self.encoder_optimizer.step()
                with torch.no_grad():
                    self._actor_normalize()
                    if enc_a or enc_v:
                        self.encoder.normalize_parameters()
                for k, val in {"actor": actor_loss, "awr_value_loss": v_loss, "entropy": dist.entropy().sum(-1).mean(),
                               "awr_std": std.mean()}.items():
                    sums[k] = sums.get(k, 0.0) + float(val)
                n += 1
                self.update_step += 1
        with torch.no_grad():
            g_ = G.reshape(-1)
            losses = {k: val / max(n, 1) for k, val in sums.items()}
            losses.update({
                "critic": 0.0, "temperature": 0.0, "op_batch": float(B), "op_adv_std": float(adv.std()),
                "awr_ess_frac": float(w.sum() ** 2 / (w.pow(2).sum() * B)), "awr_clip_frac": float(clip_frac),
                "awr_vsim_mean": float(phi.mean()), "awr_dv_mean": float((v.reshape(-1) - phi).mean()),
                "op_return_mean": float(g_.mean()), "op_v_mean": float(v.mean()),
                "op_explained_var": float(1.0 - (g_ - v.reshape(-1)).var() / g_.var().clamp_min(1e-12)),
            })
        return losses

    def _update_onpolicy(self) -> dict:
        """One on-policy update on the latest batch: (1) advantages / critic targets from the pre-update Q_online,
        (2) onpolicy_epochs of the (clipped) policy-gradient surrogate with the Q-Prop control variate,
        (3) onpolicy_critic_steps CE steps of Q_online on the batch (+ optional expert rows with TD targets)."""
        if self._op_steps:
            self._op_chunks = (self._op_chunks + [self._op_steps])[-self.op["batch_iters"]:]
            self._op_steps = []
        if not self._op_chunks:
            return {}
        assert self.n_steps == 1, "onpolicy uses one-step transitions (n_steps=1)"
        if self.needs_source and self._backup_src is None:
            self.freeze_backup_source()
        op, dev = self.op, self.device
        bt = self._op_batch()
        if op["actor"] == "awr":
            return self._update_awr(bt)
        T, E = bt["T"], bt["E"]
        u, logp_old, obs, next_obs = bt["u"], bt["logp_old"], bt["obs"], bt["next_obs"]
        rew, term, end = bt["reward"], bt["terminated"], bt["end"]
        if self.reward_normalizer is not None:
            rew = self.reward_normalizer.normalize_rewards(rew.reshape(-1)).reshape(T, E)
        with torch.no_grad():
            feat = self._encode(obs, self.encoder)
            next_feat = self._encode(next_obs, self.encoder)
            mu, _ = self.actor.get_mean_and_std(feat, training=False)
            v_s = self._op_value(feat).view(T, E)
            v_n = self._op_value(next_feat).view(T, E)
            G = qprop.lambda_returns(rew, v_n, term, end, op["lam"], self.gamma)
            adv = (G - v_s).reshape(-1)
            G_c = G if op["critic_lam"] == op["lam"] else qprop.lambda_returns(rew, v_n, term, end, op["critic_lam"], self.gamma)
        g, cv = torch.zeros_like(u), torch.zeros_like(adv)
        if op["eta"] != "none":
            src = self._backup_src
            with torch.no_grad():
                src_feat = self._encode(obs, src["encoder"])
            mu_req = mu.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                q_cv = self._op_critic(src["critic"], src_feat, torch.tanh(mu_req))
                (g,) = torch.autograd.grad(q_cv.sum(), mu_req)
            cv = qprop.control_variate(g, u, mu)
        eta = qprop.eta_coef(adv, cv, op["eta"], op["eta_scope"])
        signal = adv - eta * cv
        center, scale = (signal.mean(), signal.std().clamp_min(1e-8)) if op["normalize"] else (0.0, 1.0)
        signal_n, eta_n = (signal - center) / scale, eta / scale

        B = T * E
        sums: dict[str, float] = {}
        n_pol, epochs_run = 0, 0
        for _ in range(op["epochs"]):
            kl_epoch, n_mb = 0.0, 0
            for idx in torch.randperm(B, device=dev).chunk(op["minibatches"]):
                mean, std = self.actor.get_mean_and_std(feat[idx], training=False)
                dist = torch.distributions.Normal(mean.float(), std.float())
                logp = dist.log_prob(u[idx]).sum(-1)
                entropy = dist.entropy().sum(-1)
                loss, st = qprop.policy_loss(logp, logp_old[idx], signal_n[idx], g[idx], mean.float(), eta_n[idx],
                                             op["clip"], op["kl_coef"], entropy, op["entropy_coef"])
                self.actor_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.actor_optimizer.step()
                self.actor_scheduler.step()
                with torch.no_grad():
                    self._actor_normalize()
                for k, v in {"actor": loss, "entropy": entropy.mean(), **st}.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                kl_epoch += float(st["kl"])
                n_mb += 1
                n_pol += 1
            epochs_run += 1
            if op["target_kl"] > 0.0 and kl_epoch / n_mb > 1.5 * op["target_kl"]:
                break

        crit = 0.0
        ret_probs = qprop.two_hot(G_c.reshape(-1), self.critic.min_v, self.critic.max_v, self.critic.num_bins)
        acts, rew_f, term_f = torch.tanh(u), rew.reshape(-1), term.reshape(-1)
        for _ in range(op["critic_steps"]):
            o, no, a, r, te = obs, next_obs, acts, rew_f, term_f
            probs, rows = ret_probs, torch.full((B,), op["critic_target"] == "return", device=dev)
            if op["critic_expert"] > 0 and self.expert_buffer is not None:
                ex = self.expert_buffer.sample(op["critic_expert"])
                n = op["critic_expert"]
                sel = lambda td: td.select(self.image_group, self.state_group).to(dev)  # noqa: E731
                ex_r = ex["reward"].to(dev).float()
                if self.reward_normalizer is not None:
                    ex_r = self.reward_normalizer.normalize_rewards(ex_r)
                o, no = torch.cat([o, sel(ex["observation"])]), torch.cat([no, sel(ex["next_observation"])])
                a, r = torch.cat([a, ex["action"].to(dev)]), torch.cat([r, ex_r])
                te = torch.cat([te, ex["terminated"].to(dev).float()])
                probs = torch.cat([probs, torch.zeros(n, probs.shape[1], device=dev)])
                rows = torch.cat([rows, torch.zeros(n, dtype=torch.bool, device=dev)])
            both = torch.cat([o, no], dim=0)
            online_all = self._encode(both, self.encoder)
            with torch.no_grad():
                target_all = self._encode(both, self.target_encoder)
            crit += self._update_critic_rgb(
                online_all, target_all, online_all.detach().chunk(2, dim=0)[1], a, r, te, self.gamma,
                target_override=(probs, rows),
            ).item()
            with torch.no_grad():
                self._ema_update()
                if self.encoder_optimizer is not None:
                    torch._foreach_lerp_(list(self.target_encoder.parameters()), list(self.encoder.parameters()),
                                         self.encoder_ema)
            self.update_step += 1

        with torch.no_grad():
            var_adv = adv.var(unbiased=False)
            corr = ((adv - adv.mean()) * (cv - cv.mean())).mean() / (var_adv * cv.var(unbiased=False)).sqrt().clamp_min(1e-12)
            g_ = G.reshape(-1)
            losses = {k: v / max(n_pol, 1) for k, v in sums.items() if k in ("actor", "entropy")}
            losses.update({
                "critic": crit / max(op["critic_steps"], 1), "temperature": 0.0,
                "op_kl": sums.get("kl", 0.0) / max(n_pol, 1), "op_clip_frac": sums.get("clip_frac", 0.0) / max(n_pol, 1),
                "op_ratio_max": sums.get("ratio_max", 0.0) / max(n_pol, 1), "op_epochs": float(epochs_run),
                "op_batch": float(B), "op_adv_std": float(var_adv.sqrt()), "op_signal_std": float(signal.std()),
                "op_var_ratio": float(signal.var(unbiased=False) / var_adv.clamp_min(1e-12)), "op_corr": float(corr),
                "op_eta": float(eta.mean()), "op_cv_std": float(cv.std()), "op_v_mean": float(v_s.mean()),
                "op_return_mean": float(g_.mean()),
                "op_explained_var": float(1.0 - (g_ - v_s.reshape(-1)).var() / g_.var().clamp_min(1e-12)),
            })
        return losses

    @torch.no_grad()
    def _policy_ema_update(self) -> None:
        for ema, live in ((self.ema_actor, self.actor), (self.ema_encoder, self.actor_encoder)):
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
        aux_rows: slice | None = None,
        backup_feats: tuple[torch.Tensor, torch.Tensor] | None = None,
        target_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Holiday ``_update_critic`` with the target critic on target-encoder features and the online critic on online
        (gradient-carrying) features; the critic loss (plus ``aux_weight`` x the aux state-prediction loss) also steps
        the encoder."""
        with torch.no_grad():
            sampler = self._ref_actor.sample_action_logp if self._ref_actor is not None else self._actor_sample
            next_actions, next_log_probs = sampler(actor_next_obs, training=False)  # pi_ref: evaluate the fixed policy
            next_actions, next_log_probs = next_actions.clone(), next_log_probs.clone()
            next_actor_entropy = self.temperature() * next_log_probs
            if self.onpolicy or not self.critic_entropy:
                next_actor_entropy = torch.zeros_like(next_actor_entropy)  # Q of the un-regularized objective
            n_on = 0
            if self.split_adv:
                n_exp = int(getattr(self, "num_expert", 0)) if getattr(self, "expert_buffer", None) is not None else 0
                n_on = actions_batch.shape[0] - n_exp
                h, mean, std = self._split_policy(self._split_feat[:n_on])
                taken, actions_batch = actions_batch[:n_on], actions_batch.clone()
                actions_batch[:n_on] = torch.tanh(mean)  # online rows: V(s) = Q(s, mean of pi_ref)
                next_actions[:n_on] = torch.tanh(self._split_policy(actor_next_obs[:n_on])[1])
                adv = self._split_a(h, mean, std, taken)
                rewards_raw, rewards = rewards, rewards.clone()
                rewards[:n_on] = rewards[:n_on] - adv.reshape(rewards[:n_on].shape)
            act_all = torch.cat([actions_batch, next_actions], dim=0)
            qs_all, q_infos_all = self._critic_eval_target(target_all, act_all, training=True)
            next_qs = qs_all.chunk(2, dim=1)[1]
            next_q_log_probs = q_infos_all["log_prob"].chunk(2, dim=1)[1]
            next_q_log_probs = self._select_min_q(next_qs, next_q_log_probs)
            td = lambda lp, ent: self._compute_td_target(  # noqa: E731
                lp, rewards, terminated, ent, gamma_n, self.critic.num_bins, self.critic.min_v, self.critic.max_v)
            src_sa_lp = None
            if backup_feats is not None:
                f_lp, f_ent, _, src_sa_lp = self._frozen_next(*backup_feats, actions_batch, with_sa=True)
                if self.critic_backup in ("frozen_soft", "frozen_hard"):
                    next_q_log_probs, next_actor_entropy = f_lp, f_ent
            target_probs = td(next_q_log_probs, next_actor_entropy)
            w_bayes = None
            if self.backup_mix_trust == "bayes" and backup_feats is not None:
                frozen_probs = td(f_lp, f_ent)
                bins = torch.linspace(self.critic.min_v, self.critic.max_v, self.critic.num_bins, device=frozen_probs.device)
                if self._rtrust is None:
                    self._rtrust = ResidualTrust(backup_feats[0].shape[1] + actions_batch.shape[1], frozen_probs.device,
                                                 **self._rtrust_cfg)
                phi = self._rtrust.features(backup_feats[0], actions_batch)
                w = self._rtrust.trust(phi)
                delta = ((frozen_probs - src_sa_lp.exp()) * bins).sum(-1)
                n_exp = int(getattr(self, "num_expert", 0)) if getattr(self, "expert_buffer", None) is not None else 0
                n_on = actions_batch.shape[0] - n_exp
                if self.trust_center and n_exp > 0:
                    m = delta[n_on:].mean()
                    self._delta_src = m if self._delta_src is None else 0.99 * self._delta_src + 0.01 * m
                    delta = delta - self._delta_src
                    self._stat("trust_delta_src", self._delta_src)
                self._rtrust.update(phi[:n_on], delta[:n_on])
                w_bayes = w
                if self.critic_backup == "mix":
                    target_probs = w.unsqueeze(-1) * frozen_probs + (1.0 - w).unsqueeze(-1) * target_probs
                    self._stat("backup_w", w.mean())
                self._stat("trust_w_online", w[:n_on].mean())
                self._stat("trust_low_frac", (w[:n_on] < 0.5).float().mean())
                self._stat("trust_delta_online", delta[:n_on].mean())
                if n_exp > 0:
                    self._stat("trust_delta_expert", delta[n_on:].mean())
                self._stat("trust_noise_std", self._rtrust.noise_var.sqrt())
            if self.critic_backup == "mix" and w_bayes is None:
                frozen_probs = td(f_lp, f_ent)
                w_sched = self._schedule(self.backup_mix)
                if self.backup_mix_guard_margin > 0.0:
                    bins = torch.linspace(self.critic.min_v, self.critic.max_v, self.critic.num_bins, device=frozen_probs.device)
                    gap = float(((frozen_probs - target_probs) * bins).sum(-1).mean())
                    w_sched = max(w_sched, min(1.0, max(0.0, gap / self.backup_mix_guard_margin)))
                    self._stat("backup_gap", torch.tensor(gap))
                w = w_sched * self._trust(backup_feats[1], f_lp)
                target_probs = w.unsqueeze(-1) * frozen_probs + (1.0 - w).unsqueeze(-1) * target_probs
                self._stat("backup_w", w.mean())
            if target_override is not None:
                probs, rows = target_override
                target_probs = torch.where(rows.unsqueeze(-1), probs, target_probs)
            self._last_td_target = target_probs
        pred_qs, pred_q_infos = self.critic.evaluate(online_all, act_all, training=True)
        pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]
        if self.split_adv:
            with torch.no_grad():  # unclipped one-step residual of the taken action
                bins = torch.linspace(self.critic.min_v, self.critic.max_v, self.critic.num_bins, device=pred_qs.device)
                v_next = (next_q_log_probs.exp() * bins).sum(-1)[:n_on] - next_actor_entropy.reshape(-1)[:n_on]
                delta = (rewards_raw.reshape(-1)[:n_on] + gamma_n * (1.0 - terminated.reshape(-1)[:n_on].float()) * v_next
                         - pred_qs.chunk(2, dim=1)[0].float().mean(0)[:n_on])
            self._update_split_adv(h, mean, std, taken, delta)
        critic_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean()
        loss = critic_loss
        if src_sa_lp is not None and self.anchor[0] > 0.0:
            with torch.no_grad():
                if w_bayes is not None:
                    lam = self.anchor[0] * w_bayes  # evidence-gated, no schedule
                else:
                    lam = self._schedule(self.anchor) * self._trust(backup_feats[0], src_sa_lp)
            anchor_ce = -(src_sa_lp.exp().unsqueeze(0) * pred_log_probs).sum(dim=-1)
            loss = loss + (lam.unsqueeze(0) * anchor_ce).mean()
            self._stat("anchor_lambda", lam.mean())
            self._stat("anchor_ce", anchor_ce.mean())
        if aux_target is not None:
            rows = slice(0, aux_target.shape[0]) if aux_rows is None else aux_rows
            image_embed = online_all[rows, : self.image_embed_dim]
            aux_loss = F.mse_loss(self.aux_head(image_embed), self._aux_normalize(aux_target))
            loss = critic_loss + self.aux_weight * aux_loss
            self._aux_loss_sum = getattr(self, "_aux_loss_sum", 0.0) + aux_loss.item()
            self.aux_optimizer.zero_grad(set_to_none=True)

        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad(set_to_none=True)
        loss.backward()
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

    def _kl_to_source(self, actor_obs: torch.Tensor, actions: torch.Tensor, log_probs: torch.Tensor) -> torch.Tensor:
        """actor_kl_coef x one-sample KL(pi || pi_src) at the sampled actions: log pi(a) - log pi_src(a), with pi_src the
        frozen first-update actor on frozen-encoder features (the tanh Jacobian cancels; gradients flow through log pi
        and the reparameterized action)."""
        from rsl_rl_flashsac.modules.flash_sac_layers import safe_tanh_log_det_jacobian

        src = self._backup_src
        with torch.no_grad():
            # training-mode BN over (s, s') like the live actor's forward (momentum 0: running stats never move)
            mu_s, std_s = src["actor"].get_mean_and_std(self._src_actor_feat, training=True)
            b = actions.shape[0]
            mu_s, std_s = mu_s[:b], std_s[:b]
        raw = torch.atanh(actions.float().clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        logp_src = (torch.distributions.Normal(mu_s.float(), std_s.float()).log_prob(raw)
                    - safe_tanh_log_det_jacobian(raw)).sum(-1)
        kl = log_probs.float() - logp_src
        self._stat("actor_kl_src", kl.mean().detach())
        return self.actor_kl_coef * kl.mean()

    @torch.no_grad()
    def _pbrs_phi(self, feat: torch.Tensor, next_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Phi(s), Phi(s') = mean over the frozen source critics of Q_src(., tanh(mu_src(.))); one training-mode BN
        forward over (s, a) + (s', a') like the frozen backup (momentum 0: running stats never move)."""
        src = self._backup_src
        mu, _ = src["actor"].get_mean_and_std(torch.cat([feat, next_feat]), training=False)
        qs, _ = src["critic"](torch.cat([feat, next_feat]), torch.tanh(mu), True)
        return qs.mean(0).chunk(2)

    @torch.no_grad()
    def _pbrs_shaping(self, feat: torch.Tensor, next_feat: torch.Tensor, terminated: torch.Tensor,
                      gamma_n: float) -> torch.Tensor:
        """F = gamma^n (1 - terminated) Phi(s_n) - Phi(s): the n-step telescoped sum of gamma Phi(s') - Phi(s), with the
        critic's own bootstrap discount and mask (true terminations have Phi = 0; truncations keep Phi(s_n))."""
        phi, phi_next = self._pbrs_phi(feat, next_feat)
        f = gamma_n * (1.0 - terminated) * phi_next - phi
        self._stat("pbrs_phi", phi.mean())
        self._stat("pbrs_shaping", f.mean())
        return f

    # -- frozen backup source (SGFT: bootstrap from the frozen sim value) -------------------------------------------
    def freeze_backup_source(self) -> None:
        """Freeze copies of the current encoder, actor, online critic and temperature as the backup source."""
        src = {"encoder": copy.deepcopy(self.encoder), "actor": copy.deepcopy(self.actor),
               "critic": copy.deepcopy(self.critic.critic)}
        for m in src.values():
            m.requires_grad_(False).eval()
        for m in list(src["critic"].modules()) + list(src["actor"].modules()):
            if hasattr(m, "running_mean") and hasattr(m, "momentum"):
                m.momentum = 0.0  # batch statistics like the live critic, running statistics never change
        src["alpha"] = self.temperature().detach().clone().reshape(())
        self._backup_src = src
        print(f"[FlashSACRGB] critic_backup={self.critic_backup} ({self.critic_backup_reduce} over critics): froze the "
              f"backup source (alpha {float(src['alpha']):.5f}) at update_step {self.update_step}", flush=True)

    @torch.no_grad()
    def _frozen_next(
        self, feat: torch.Tensor, next_feat: torch.Tensor, actions_batch: torch.Tensor, with_sa: bool = False
    ):
        """Next-state categorical log-probs (B, bins), entropy term (B,) and actions from the frozen source; the critic
        sees (s, a) and (s', a') in one training-mode forward, like the live target critic (CrossQ batch statistics)."""
        src = self._backup_src
        if self.critic_backup != "frozen_hard":
            actions, log_probs = src["actor"].sample_action_logp(next_feat, training=False)
            entropy = src["alpha"] * log_probs
        else:
            mean, _ = src["actor"].get_mean_and_std(next_feat, training=False)
            actions, entropy = torch.tanh(mean), torch.zeros(next_feat.shape[0], device=next_feat.device)
        qs_all, info = src["critic"](torch.cat([feat, next_feat]), torch.cat([actions_batch, actions]), True)
        lp = self._reduce_src(qs_all.chunk(2, dim=1)[1], info["log_prob"].chunk(2, dim=1)[1])
        if not with_sa:
            return lp, entropy, actions
        sa_lp = self._reduce_src(qs_all.chunk(2, dim=1)[0], info["log_prob"].chunk(2, dim=1)[0])
        return lp, entropy, actions, sa_lp

    def _reduce_src(self, qs: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
        if self.critic_backup_reduce == "min":
            return self._select_min_q(qs, lp)
        return torch.logsumexp(lp, dim=0) - math.log(lp.shape[0])

    @property
    def needs_source(self) -> bool:
        return (self.critic_backup != "learned" or self.anchor[0] > 0.0
                or (self.onpolicy and (self.op["eta"] != "none" or self.op["actor"] == "awr"))
                or self.pbrs_coef > 0.0 or self.actor_kl_coef > 0.0)

    def _schedule(self, sched: tuple) -> float:
        start, end, n = sched
        return start if n <= 0 else start + (end - start) * min(1.0, self.update_step / n)

    def _stat(self, key: str, value: torch.Tensor) -> None:
        self._stat_sums[key] = self._stat_sums.get(key, 0.0) + float(value)

    @torch.no_grad()
    def _trust(self, feat: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
        """Per-row trust in the frozen source at ``feat`` (1 = full), from a source-only precision proxy: low where the
        source's outcome is uncertain ("entropy" of Z_src) or its value is sensitive to the action ("action_var": Var over
        a ~ pi_src of E[Z_src]). 2^(-proxy / batch median), rescaled to batch mean 1 and clipped to [0, 1]."""
        if self.trust_proxy == "none":
            return torch.ones(feat.shape[0], device=feat.device)
        if self.trust_proxy == "entropy":
            proxy = -(lp.exp() * lp).sum(-1)
        else:
            src, k = self._backup_src, self.trust_samples
            rep = feat.repeat(k, 1)
            acts, _ = src["actor"].sample_action_logp(rep, training=False)
            qs, _ = src["critic"](rep, acts, True)
            proxy = qs.min(dim=0).values.reshape(k, feat.shape[0]).var(dim=0)
        f = torch.pow(2.0, -proxy / proxy.median().clamp_min(1e-8))
        self._stat("trust_proxy", proxy.mean())
        return (f / f.mean().clamp_min(1e-8)).clamp(0.0, 1.0)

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
        if self.actor_encoder is not self.encoder:
            saved["actor_encoder_state_dict"] = self.actor_encoder.state_dict()
            if self.actor_encoder_optimizer is not None:
                saved["actor_encoder_optimizer_state_dict"] = self.actor_encoder_optimizer.state_dict()
        if self.aux_head is not None:
            saved["aux_head_state_dict"] = self.aux_head.state_dict()
            saved["aux_optimizer_state_dict"] = self.aux_optimizer.state_dict()
            saved["aux_normalizer"] = {"mean": self.aux_mean, "m2": self.aux_m2, "count": self.aux_count}
        saved["target_encoder_state_dict"] = self.target_encoder.state_dict()
        if self.ema_actor is not None:
            saved["ema_actor_state_dict"] = self.ema_actor.state_dict()
            saved["ema_encoder_state_dict"] = self.ema_encoder.state_dict()
        if self.encoder_optimizer is not None:
            saved["encoder_optimizer_state_dict"] = self.encoder_optimizer.state_dict()
            saved["encoder_scheduler_state_dict"] = self.encoder_scheduler.state_dict()
        if self._rtrust is not None:
            saved["residual_trust"] = self._rtrust.state_dict()
        if self._awr_dv is not None:
            saved["awr_dv"] = self._awr_dv.state_dict()
        if self.onestep and self._os_actor is not None:
            saved["onestep"] = {"actor": self._os_actor.state_dict(), "heads": [h.state_dict() for h in self._os_heads],
                                "priors": [{"net": p["net"].state_dict(), "scale": p["scale"]} for p in self._os_priors],
                                "episodes": self._os_episodes,
                                "store": ({k: v.cpu() for k, v in self._os_store.items()} if self._os_store is not None
                                          else None)}
        if self._ref_actor is not None and self._ref_ready:
            saved["awac_ref_actor"] = self._ref_actor.state_dict()
            if self._ref_encoder is not None:
                saved["awac_ref_encoder"] = self._ref_encoder.state_dict()
        if self.adv_head is not None:
            saved["split_adv_head"] = self.adv_head.state_dict()
            saved["split_adv_optimizer"] = self.adv_optimizer.state_dict()
        if self._slow_critic is not None and self._slow_ready:
            saved["awac_slow_critic"] = self._slow_critic.state_dict()
        if self._backup_src is not None:
            saved["backup_source"] = {k: (v.state_dict() if isinstance(v, nn.Module) else v)
                                      for k, v in self._backup_src.items()}
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if self.critic.min_v > self.critic_min_v:
            saved_bins = loaded_dict["critic_state_dict"]["critic.predictor.bias"].shape[1]
            if saved_bins != self.critic.num_bins:  # resuming a run that already has the extended support
                self._extend_support()
                assert self.critic.num_bins == saved_bins, (self.critic.num_bins, saved_bins)
        extend_after = self.critic.min_v > self.critic_min_v
        self.encoder.load_state_dict(loaded_dict["encoder_state_dict"], strict=strict)
        if self.actor_encoder is not self.encoder:
            # a finetune checkpoint resumes its own actor encoder; a pretraining checkpoint seeds it with the shared one
            self.actor_encoder.load_state_dict(
                loaded_dict.get("actor_encoder_state_dict", loaded_dict["encoder_state_dict"]), strict=strict)
            if (self.actor_encoder_optimizer is not None and "actor_encoder_optimizer_state_dict" in loaded_dict
                    and (load_cfg is None or load_cfg.get("optimizer", True))):
                self.actor_encoder_optimizer.load_state_dict(loaded_dict["actor_encoder_optimizer_state_dict"])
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
        result = super().load(loaded_dict, load_cfg, strict)
        if extend_after:
            self._extend_support()
            print(f"[FlashSACRGB] critic support extended to [{self.critic.min_v}, {self.critic.max_v}], {self.critic.num_bins} bins")
        if load_cfg is None or load_cfg.get("optimizer", True):
            # loaded optimizer / scheduler states carry their own base LRs
            for name, scheduler in (("actor", self.actor_scheduler), ("temperature", self.temperature_scheduler)):
                lr = self._requested_lrs[name]
                if lr >= 0.0 and abs(scheduler.base_lrs[0] - lr) > 1e-12:
                    print(f"[FlashSACRGB] WARNING: loaded {name} optimizer base LR {scheduler.base_lrs[0]:g} overrides "
                          f"{name}_learning_rate={lr:g} (use reset_optimizers to apply it)")
        if self.ema_actor is not None:
            # resume the saved average, else start it from the loaded weights
            self.ema_actor.load_state_dict(loaded_dict.get("ema_actor_state_dict", self.actor.state_dict()))
            self.ema_encoder.load_state_dict(loaded_dict.get("ema_encoder_state_dict", self.actor_encoder.state_dict()))
        if "awr_dv" in loaded_dict and self.onpolicy and self.op["actor"] == "awr":
            sd = loaded_dict["awr_dv"]
            self._awr_dv = nn.Sequential(nn.Linear(sd["0.weight"].shape[1], 256), nn.ReLU(), nn.Linear(256, 1)).to(self.device)
            self._awr_dv.load_state_dict(sd)
            self._awr_dv_opt = torch.optim.Adam(self._awr_dv.parameters(), lr=self.op["awr_value_lr"])
        if self.onestep and "onestep" in loaded_dict:
            self._onestep_init()
            os_sd = loaded_dict["onestep"]
            self._os_actor.load_state_dict(os_sd["actor"])
            for h, s in zip(self._os_heads, os_sd["heads"]):
                h.load_state_dict(s)
            for p, s in zip(self._os_priors, os_sd.get("priors", [])):
                p["net"].load_state_dict(s["net"])
                p["scale"] = s["scale"]
            self._os_episodes = os_sd.get("episodes", 0)
            if os_sd["store"] is not None:
                self._os_store = {k: v.to(self.device) for k, v in os_sd["store"].items()}
        if self._ref_actor is not None and "awac_ref_actor" in loaded_dict:
            self._ref_actor.load_state_dict(loaded_dict["awac_ref_actor"])
            if self._ref_encoder is not None:
                self._ref_encoder.load_state_dict(loaded_dict.get("awac_ref_encoder", self.actor_encoder.state_dict()))
            self._ref_ready = True
        if self.adv_head is not None and "split_adv_head" in loaded_dict:
            self.adv_head.load_state_dict(loaded_dict["split_adv_head"])
            self.adv_optimizer.load_state_dict(loaded_dict["split_adv_optimizer"])
        if self._slow_critic is not None and "awac_slow_critic" in loaded_dict:
            self._slow_critic.load_state_dict(loaded_dict["awac_slow_critic"])
            self._slow_ready = True
        if self.backup_mix_trust == "bayes" and "residual_trust" in loaded_dict:
            sd = loaded_dict["residual_trust"]
            self._rtrust = ResidualTrust(sd["S"].shape[0] - 1, self.device, **self._rtrust_cfg)
            self._rtrust.load_state_dict(sd)
        if self.needs_source and "backup_source" in loaded_dict:
            saved = loaded_dict["backup_source"]
            self.freeze_backup_source()
            for k in ("encoder", "actor", "critic"):
                self._backup_src[k].load_state_dict(saved[k], strict=strict)
            self._backup_src["alpha"] = saved["alpha"].to(self.device).reshape(())
            print(f"[FlashSACRGB] restored the saved backup source (alpha {float(self._backup_src['alpha']):.5f})",
                  flush=True)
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

        buffer_class = (
            PerGroupDtypeMemoryEfficientBuffer
            if alg_cfg.get("buffer_optimize_memory_usage", True)
            else PerGroupDtypeTorchUniformBuffer
        )
        obs_dtype = alg_cfg.get("buffer_obs_dtype")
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
            # aux_expert_only: aux targets come from the expert buffer only (the online / real robot obs lack them)
            store_groups=sorted(
                {image_group, state_group}
                | ({alg_cfg["aux_group"]} if alg_cfg.get("aux_group") and not alg_cfg.get("aux_expert_only") else set())
            ),
        )
        if alg_cfg.get("aux_group") in obs.keys():
            alg_cfg["aux_dim"] = obs[alg_cfg["aux_group"]].shape[-1]
        elif alg_cfg.get("aux_group"):
            assert alg_cfg.get("aux_expert_only"), f"obs lack aux_group {alg_cfg['aux_group']!r} (set aux_expert_only)"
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
        feature = self.alg._encode(obs, self.alg.actor_encoder)
        actor = self.alg._os_actor if (self.alg.onestep and self.alg._os_actor is not None) else self.alg.actor
        mean, _ = actor.get_mean_and_std(feature, training=False)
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
    """"pixel" (CNN + state projection) or "state" (debug bypass: the raw state input is the feature)."""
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
    aux_expert_only: bool = False
    """Train the aux loss only on the expert rows of each mini-batch; ``aux_group`` is then read from the expert buffer
    and not stored in the online replay buffer (for real-robot data, which has no privileged state)."""
    critic_backup: str = "learned"
    """Critic bootstrap: "learned" (target critic + current actor), or the frozen source at the first update (the loaded
    sim checkpoint; saved with every checkpoint and restored on resume): "frozen_soft" (a' ~ pi_src, alpha_src log pi
    entropy term) or "frozen_hard" (a' = tanh(mean), no entropy term). With n_steps = N the target is the N-step return
    + gamma^N V_src(s_N) (SGFT's N-step shaped return + V_src(s), identical actor gradients)."""
    critic_backup_reduce: str = "min"
    """Frozen backup over the two source critics: "min" (min-Q member's distribution) or "mean" (mixture)."""
    backup_mix_w0: float = 1.0
    """critic_backup="mix": TD target = w T(frozen) + (1 - w) T(learned), w linear from w0 to w_end over anneal_updates
    (0 = constant w0), times the per-row ``trust_proxy`` weight."""
    backup_mix_w_end: float = 0.0
    backup_mix_anneal_updates: int = 0
    anchor_coef: float = 0.0
    """> 0: add coef x CE(Z_src(s, a) || Z(s, a)) to the critic loss (anchor to the frozen source), linear to
    anchor_coef_end over anchor_anneal_updates, times the per-row ``trust_proxy`` weight."""
    anchor_coef_end: float = 0.0
    anchor_anneal_updates: int = 0
    trust_proxy: str = "none"
    """Per-state trust in the source for mix / anchor: "none", "entropy" (of Z_src) or "action_var" (Var_a E[Z_src])."""
    trust_samples: int = 8
    backup_mix_guard_margin: float = 0.0
    """> 0: mix weight = max(schedule, clamp(gap / margin, 0, 1)), gap = batch mean of E[frozen target] - E[learned
    target]: the frozen bootstrap re-engages while the learned values fall below the source's."""
    actor_delay_updates: int = 0
    """Critic-only updates (no actor / temperature steps) for the first N gradient updates of the run."""
    onpolicy: bool = False
    """On-policy policy gradient on the latest batch (see qprop.py) instead of the SAC actor update: A_hat = lambda-return
    (onpolicy_lambda; 1 = Monte Carlo, bootstrapped at truncations / chunk ends) - V(s), V(s) = Q_online(s, pi(s)); the
    frozen first-update critic (Q_sim) is the Q-Prop control variate (onpolicy_eta); Q_online is trained on the batch with
    CE. Uses fresh (non-repeated) exploration noise and needs n_steps=1."""
    onpolicy_batch_iters: int = 1
    """Batch = the last N collection iterations (N x num_steps_per_env x num_envs transitions)."""
    onpolicy_epochs: int = 4
    onpolicy_minibatches: int = 1
    onpolicy_clip: float = 0.2
    """PPO ratio clip on the residual term (<= 0: no clipping)."""
    onpolicy_kl_coef: float = 0.0
    """k3 KL(old || new) penalty coefficient."""
    onpolicy_target_kl: float = 0.0
    """> 0: stop the policy epochs once the epoch mean KL exceeds 1.5 x target."""
    onpolicy_lambda: float = 1.0
    onpolicy_critic_target: str = "return"
    """Q_online CE target on batch rows: "return" (two-hot of the onpolicy_critic_lambda return) or "td" (one-step
    distributional backup through the target critic, no entropy term)."""
    onpolicy_critic_lambda: float = 0.95
    onpolicy_critic_steps: int = 32
    onpolicy_critic_expert: int = 0
    """Expert-buffer rows (TD targets) appended to every Q_online step (0 = on-policy rows only)."""
    onpolicy_v: str = "mean_action"
    """V(s): "mean_action" (Q(s, tanh(mu))) or "sample" (mean over onpolicy_v_samples a ~ pi)."""
    onpolicy_v_samples: int = 4
    onpolicy_bn: str = "running"
    """Critic BatchNorm for V and Q_sim: "running" statistics or "batch" statistics (CrossQ-style)."""
    onpolicy_eta: str = "conservative"
    """Control-variate weight: none | full | conservative | aggressive | adaptive."""
    onpolicy_eta_scope: str = "batch"
    """"batch" (one Cov(A_hat, A_bar) per batch) or "sample" (A_hat_t A_bar_t, the paper's single-sample estimate)."""
    onpolicy_entropy_coef: float = 0.0
    onpolicy_normalize: bool = True
    """Center and scale the learning signal (the analytic term is scaled by the same factor)."""
    onpolicy_actor: str = "pg"
    """"pg" (clipped policy gradient + Q-Prop, above) or "awr": advantage-weighted regression with per-step credit from
    GAE(onpolicy_lambda) on V = V_sim (frozen source value) + dV (head fitted to G_lambda - V_sim); no SAC critic/entropy."""
    awr_beta: float = 1.0
    """AWR temperature on batch-normalized advantages (w = exp(z / beta))."""
    awr_max_weight: float = 20.0
    awr_encoder: str = "actor_value"
    """Which AWR losses train the encoder: "frozen" | "actor" | "actor_value" (actor + dV regression)."""
    awr_value_lr: float = 1e-4
    awr_std_floor: float = 0.0
    """> 0: clamp the policy std from below (acting and AWR loss) against over-sharpening."""
    awr_adv_norm: str = "batch"
    num_eval_envs: int = 0
    """Last K envs act with the current policy's mean action and are never stored or trained on (set by train.py
    --num_eval_envs; their per-episode success is printed as [eval] lines)."""
    """Advantage scale for the AWR weights: "batch" (per-batch centered + std-normalized), "running" (EMA of batch stds), or
    "none" (raw advantages, w = exp(A / beta): weights go uniform, and updates vanish, as the advantage spread vanishes)."""
    backup_mix_trust: str = "schedule"
    """critic_backup=mix weight (and the anchor weight): "schedule" (anneal x trust_proxy, optional guard) or "bayes" (per-row
    P(|bias| < trust_tol) from a Bayesian linear regression of the frozen source's one-step Bellman residual on online
    target transitions over frozen source features + action; see trust.py). Saved / restored with checkpoints."""
    trust_tol: float = 0.02
    trust_prior_std: float = 0.005
    trust_forget: float = 0.9995
    trust_center: bool = False
    actor_kl_coef: float = 0.0
    """> 0: add coef x KL(pi || pi_src) (one-sample, at the actor's sampled actions) to the SAC actor loss, pi_src = the
    frozen first-update actor (trust region toward the initial policy; the critic is unchanged)."""
    actor_bn: str = "update"
    """Actor BatchNorm: "update" (training-mode batch stats in actor updates, running stats track the replay batches) or
    "frozen" (always the loaded running stats: updates train exactly the deployed function, stats never move)."""
    critic_bn: str = "update"
    """Critic BatchNorm (online, target and frozen source critic): "update" (CrossQ-style training-mode batch stats, Q
    depends on the batch composition) or "frozen" (always the loaded running stats, batch-independent)."""
    awac_ref_period: int = 0
    """> 0 (actor_update=awac, actor_encoder=frozen): advantages of a reference policy pi_ref (a frozen actor copy refreshed
    every this many updates): A = Q(s,a) - E_{a''~pi_ref} Q(s,a''), and the critic bootstraps with pi_ref (evaluates
    the fixed policy). Each refresh period is ~one step of policy improvement."""
    awac_v_ema: float = 0.0
    critic_image_shift: int = 0
    """Critic-only random image shift (pixels); 0 = off."""
    split_adv: bool = False
    """Split critic: V(s) + centered advantage head on the online rows (ref-policy AWAC)."""
    split_adv_lr: float = 3e-4
    split_adv_samples: int = 32
    critic_min_v: float = 0.0
    """Extend the loaded critic's value support down to this value (any value above the loaded min_v = keep)."""
    critic_entropy: bool = True
    """Entropy term in the critic target."""
    onestep: bool = False
    """One-step improvement: the frozen base policy collects all training data; an ensemble of Q_sim-initialized critics
    regresses its Monte Carlo returns (Q^{pi_base}); a separate actor pi_theta (eval envs + exported policy) is fit by AWAC
    on the base actions with w = exp(max(LCB, 0) / awac_lambda). Needs actor_encoder/actor_bn/critic_bn = frozen."""
    onestep_ens: int = 5
    onestep_kappa: float = 0.0
    """LCB = mean_heads(A) - kappa * std_heads(A); 0 = plain ensemble-mean advantages."""
    onestep_gate: str = "clip"
    """"clip": weights from max(LCB, 0) (no evidence -> weight 1); "raw": from LCB (negative evidence down-weights)."""
    onestep_bootstrap: bool = True
    """Per-episode Poisson(1) bootstrap weights per head (ensemble diversity = resampling of target episodes)."""
    onestep_prior_scale: float = 0.0
    """> 0: randomized prior functions (fixed random net per head, standardized, x this scale): heads fit G - prior and
    are read as E[Z] + prior, so the ensemble starts uncertain (spread ~ scale) and contracts only where data pins it."""
    onestep_warmup_episodes: int = 0
    """No candidate-actor updates until this many base episodes are stored (critic trains from the first episode)."""
    """> 0 (actor_update=awac): the AWAC baseline V(s) uses a slow EMA copy of the online critic (this rate per update)."""
    actor_encoder: str = "shared"
    """Actor features: "shared" (the critic-trained encoder), "frozen" (own copy of the loaded encoder, never trained) or
    "actor" (own copy trained only by the actor loss, at the actor LR). Off-policy only."""
    """Center the residual by a running mean of it on the expert (source-domain) rows: bias = target residual minus the
    source's own residual (removes the soft-entropy / n-step offset present even where the source is right)."""
    pbrs_coef: float = 0.0
    """> 0: potential-based shaping with the frozen first-update source, r += coef (gamma^n (1 - term) Phi(s_n) - Phi(s)),
    Phi(s) = mean over critics of Q_src(s, tanh(mu_src(s))); applied to every critic mini-batch row (online and expert).
    The source is saved with checkpoints and restored on resume, so later finetunes keep the same Phi."""
    actor_learning_rate: float = -1.0
    """Actor peak LR on the shared warmup-cosine shape (negative = ``learning_rate_peak``)."""
    temperature_learning_rate: float = -1.0
    """Temperature peak LR on the shared warmup-cosine shape (negative = ``learning_rate_peak``)."""
    policy_ema: float = 0.0
    """Rate of an EMA copy of the policy (actor + encoder, incl. BatchNorm stats) updated after every gradient update and
    saved as ``ema_actor_state_dict`` / ``ema_encoder_state_dict`` (0 = off). A frozen snapshot of the live policy can
    be much worse than the continually updated one; the average is the policy to evaluate / deploy."""
