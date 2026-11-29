# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evidence-based trust in a frozen source critic: Bayesian linear regression of its one-step Bellman residual.

On target-domain transitions, delta = E[T_src(s, a)] - E[Z_src(s, a)] averages to zero wherever the source critic is
consistent with the target dynamics. A Bayesian linear model on fixed features phi(s, a) with a zero-mean prior ("the
source is right within +-prior_std") gives a posterior bias b(s, a) ~ N(mu, var); trust(s, a) = P(|b| < tol). Trust is
high until there is confident local evidence of bias, then drops only where the evidence is.
"""

from __future__ import annotations

import math

import torch


class ResidualTrust:
    def __init__(self, dim: int, device, tol: float = 0.02, prior_std: float = 0.005, forget: float = 0.9995,
                 noise_init: float = 0.05):
        self.d = dim + 1  # + bias feature
        self.tol, self.prior_std, self.forget = tol, prior_std, forget
        self.device = device
        self.S = torch.zeros(self.d, self.d, device=device, dtype=torch.float64)  # sum phi phi^T (discounted)
        self.bv = torch.zeros(self.d, device=device, dtype=torch.float64)  # sum phi delta
        self.n = torch.zeros((), device=device, dtype=torch.float64)  # effective sample count
        self.r1 = torch.zeros((), device=device, dtype=torch.float64)  # discounted sum delta
        self.r2 = torch.zeros((), device=device, dtype=torch.float64)  # discounted sum delta^2
        self.noise_init = noise_init
        self._post = None

    def features(self, feat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([feat.float(), actions.float()], dim=-1)
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.cat([x, torch.ones_like(x[:, :1])], dim=-1).double()  # |phi|^2 = 2

    @property
    def noise_var(self) -> torch.Tensor:
        if float(self.n) < 64:
            return torch.tensor(self.noise_init**2, device=self.device, dtype=torch.float64)
        mean = self.r1 / self.n
        return (self.r2 / self.n - mean**2).clamp_min(1e-8)

    def _posterior(self):
        if self._post is None:
            s2 = self.noise_var
            alpha = 2.0 / self.prior_std**2  # prior predictive std = prior_std at |phi|^2 = 2
            lam = alpha * torch.eye(self.d, device=self.device, dtype=torch.float64) + self.S / s2
            chol = torch.linalg.cholesky(lam)
            mean = torch.cholesky_solve((self.bv / s2).unsqueeze(-1), chol).squeeze(-1)
            self._post = (mean, chol)
        return self._post

    @torch.no_grad()
    def bias(self, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and variance of the source's per-step bias at phi (rows)."""
        mean, chol = self._posterior()
        mu = phi @ mean
        v = torch.cholesky_solve(phi.T, chol)  # Lambda^-1 phi^T
        var = (phi * v.T).sum(-1).clamp_min(1e-16)
        return mu, var

    @torch.no_grad()
    def trust(self, phi: torch.Tensor) -> torch.Tensor:
        mu, var = self.bias(phi)
        sd = var.sqrt()
        cdf = lambda x: 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))  # noqa: E731
        return (cdf((self.tol - mu) / sd) - cdf((-self.tol - mu) / sd)).float()

    @torch.no_grad()
    def update(self, phi: torch.Tensor, delta: torch.Tensor) -> None:
        if phi.shape[0] == 0:
            return
        f = self.forget
        delta = delta.double()
        self.S.mul_(f).add_(phi.T @ phi)
        self.bv.mul_(f).add_(phi.T @ delta)
        self.n.mul_(f).add_(phi.shape[0])
        self.r1.mul_(f).add_(delta.sum())
        self.r2.mul_(f).add_((delta**2).sum())
        self._post = None

    def state_dict(self) -> dict:
        return {"S": self.S, "bv": self.bv, "n": self.n, "r1": self.r1, "r2": self.r2}

    def load_state_dict(self, sd: dict) -> None:
        for k, v in sd.items():
            getattr(self, k).copy_(v.to(self.device))
        self._post = None
