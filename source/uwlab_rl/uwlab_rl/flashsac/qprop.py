# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy policy gradient with an optional Q-Prop control variate (Gu et al. 2017, arXiv:1611.02247).

Policy u ~ N(mu_theta(s), sigma_theta(s)) in pre-tanh space, a = tanh(u). With a frozen critic Q_cv:
    A_bar(s, u) = g(s) . (u - mu(s)),   g(s) = d/du Q_cv(s, tanh(u)) at u = mu(s)   (g, mu held fixed)
    grad J = E[grad log pi(u|s) (A_hat - eta A_bar)] + eta E[grad_theta (g . mu_theta(s))]
which is unbiased for any g that does not depend on the sampled u, since E_u[grad log pi * A_bar] = grad E_u[A_bar].
"""

from __future__ import annotations

import torch


def lambda_returns(
    reward: torch.Tensor, v_next: torch.Tensor, terminated: torch.Tensor, end: torch.Tensor, lam: float, gamma: float
) -> torch.Tensor:
    """(T, E) lambda-returns G_t = r_t + gamma * nxt_t, nxt_t = 0 if terminated, V(s'_t) if the trajectory is cut
    after t (truncation / chunk end), else (1 - lam) V(s'_t) + lam G_{t+1}. lam = 1: Monte Carlo + bootstrap at cuts."""
    out = torch.zeros_like(reward)
    nxt_g = torch.zeros_like(reward[0])
    for t in range(reward.shape[0] - 1, -1, -1):
        cont = (1.0 - lam) * v_next[t] + lam * nxt_g
        nxt = torch.where(end[t].bool(), v_next[t], cont) * (1.0 - terminated[t])
        out[t] = reward[t] + gamma * nxt
        nxt_g = out[t]
    return out


def two_hot(x: torch.Tensor, lo: float, hi: float, n: int) -> torch.Tensor:
    """(B, n) categorical on linspace(lo, hi, n) with expectation exactly clamp(x, lo, hi)."""
    pos = (x.float().clamp(lo, hi) - lo) / (hi - lo) * (n - 1)
    left = pos.floor().long().clamp(max=n - 2)
    w = (pos - left).unsqueeze(-1)
    out = torch.zeros(*x.shape, n, device=x.device, dtype=torch.float32)
    out.scatter_(-1, left.unsqueeze(-1), 1.0 - w)
    out.scatter_add_(-1, (left + 1).unsqueeze(-1), w)
    return out


def control_variate(g: torch.Tensor, u: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """First-order Taylor advantage A_bar = g . (u - mu)."""
    return (g * (u - mu)).sum(-1)


def eta_coef(adv: torch.Tensor, cv: torch.Tensor, mode: str, scope: str) -> torch.Tensor:
    """Per-row control-variate weight. mode: none (0) | full (1) | conservative (1[cov > 0]) | aggressive (sign cov) |
    adaptive (cov / var(A_bar), batch only). scope: batch (one cov over the batch) | sample (cov_t = A_hat_t A_bar_t,
    the paper's single-sample estimate)."""
    if mode == "none":
        return torch.zeros_like(adv)
    if mode == "full":
        return torch.ones_like(adv)
    if scope == "sample":
        assert mode != "adaptive", "adaptive eta needs scope=batch"
        cov = adv * cv
    else:
        cov = ((adv - adv.mean()) * (cv - cv.mean())).mean().expand_as(adv)
    if mode == "conservative":
        return (cov > 0).float()
    if mode == "aggressive":
        return torch.sign(cov)
    assert mode == "adaptive", f"unknown eta mode {mode!r}"
    return (cov / cv.var(unbiased=False).clamp_min(1e-12)).clamp(-1.0, 1.0)


def policy_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    signal: torch.Tensor,
    g: torch.Tensor,
    mu: torch.Tensor,
    eta: torch.Tensor,
    clip: float,
    kl_coef: float = 0.0,
    entropy: torch.Tensor | None = None,
    entropy_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Surrogate whose gradient at theta = theta_old is -[E grad log pi * signal + E eta grad(g . mu)].

    signal: the (already centered / scaled) learning signal A_hat - eta A_bar; g / eta must carry the same scale.
    clip > 0: PPO clipped ratio on the residual term; kl_coef: k3 KL(old || new) penalty."""
    log_ratio = logp - logp_old
    ratio = log_ratio.exp()
    if clip > 0.0:
        pg = -torch.minimum(ratio * signal, ratio.clamp(1.0 - clip, 1.0 + clip) * signal)
    else:
        pg = -ratio * signal
    analytic = -(eta * (g.detach() * mu).sum(-1))
    kl = (ratio - 1.0) - log_ratio
    loss = pg.mean() + analytic.mean() + kl_coef * kl.mean()
    if entropy is not None and entropy_coef > 0.0:
        loss = loss - entropy_coef * entropy.mean()
    with torch.no_grad():
        stats = {"kl": kl.mean(), "clip_frac": ((ratio - 1.0).abs() > clip).float().mean() if clip > 0.0
                 else torch.zeros(()), "ratio_max": ratio.max()}
    return loss, stats
