# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Network-free tests of uwlab_rl/flashsac/qprop.py (CPU, float64): returns, two-hot targets, the eta rules, and a
Monte Carlo check that the Q-Prop gradient is unbiased (with negative controls that must be detected as biased).

    python test_qprop_math.py [--only test_...]
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "qprop", os.path.join(HERE, "..", "..", "source", "uwlab_rl", "uwlab_rl", "flashsac", "qprop.py"))
qprop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qprop)

torch.set_default_dtype(torch.float64)
DS, DA = 3, 2


def ref_lambda_return(r, vn, term, end, lam, gamma, t):
    """Textbook definition for one env: (1 - lam) sum_n lam^(n-1) G^(n) + lam^(N-1) G^(N) up to the segment end."""
    T = len(r)
    e = t
    while e < T - 1 and not (end[e] or term[e]):
        e += 1
    N = e - t + 1

    def n_step(n):
        k_last = t + n - 1
        boot = 0.0 if (k_last == e and term[e]) else vn[k_last]
        return sum(gamma ** k * r[t + k] for k in range(n)) + gamma ** n * boot

    if lam == 1.0:
        return n_step(N)
    return (1 - lam) * sum(lam ** (n - 1) * n_step(n) for n in range(1, N)) + lam ** (N - 1) * n_step(N)


class Toy:
    """Contextual bandit: s ~ N(0, I), u ~ N(W s + b, exp(log_std)), a = tanh(u), Q(s, a) = -|a - tanh(C s)|^2 * 2 + s0.
    A_hat = Q + N(0, 0.3) return noise (minus a 256-sample V(s) if baseline). The control-variate critic is a biased
    copy of Q."""

    def __init__(self, cv_kind: str, baseline: bool = False):
        self.baseline = baseline
        g = torch.Generator().manual_seed(0)
        self.C = torch.randn(DA, DS, generator=g) * 0.7
        self.W = (torch.randn(DA, DS, generator=g) * 0.3).requires_grad_(True)
        self.b = torch.zeros(DA).requires_grad_(True)
        self.log_std = torch.full((DA,), math.log(0.4)).requires_grad_(True)
        self.params = [self.W, self.b, self.log_std]
        self.cv_kind = cv_kind

    def q_true(self, s, a):
        return -2.0 * ((a - torch.tanh(s @ self.C.T)) ** 2).sum(-1) + s[:, 0]

    def q_cv(self, s, a):
        if self.cv_kind == "good":  # wrong target offset and scale: correlated, biased
            return -1.4 * ((a - torch.tanh(s @ self.C.T) - 0.15) ** 2).sum(-1)
        if self.cv_kind == "anti":
            return 2.0 * ((a - torch.tanh(s @ self.C.T)) ** 2).sum(-1)
        raise ValueError(self.cv_kind)

    def true_grad(self, n=2_000_000):
        g = torch.Generator().manual_seed(123)
        s = torch.randn(n, DS, generator=g)
        eps = torch.randn(n, DA, generator=g)
        u = s @ self.W.T + self.b + self.log_std.exp() * eps
        per = self.q_true(s, torch.tanh(u))
        grads = torch.autograd.grad(per.mean(), self.params)
        return torch.cat([x.reshape(-1) for x in grads]).detach()

    def estimate(self, gen, n, eta_mode, scope="batch", variant="ok", normalize=False):
        """One batch's ascent-direction estimate -grad(loss) through qprop.policy_loss."""
        s = torch.randn(n, DS, generator=gen)
        mu = s @ self.W.T + self.b
        std = self.log_std.exp().expand_as(mu)
        u = (mu + std * torch.randn(n, DA, generator=gen)).detach()
        adv = (self.q_true(s, torch.tanh(u)) + 0.3 * torch.randn(n, generator=gen)).detach()
        if self.baseline:
            with torch.no_grad():
                uk = mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(256, n, DA, generator=gen)
                adv = adv - self.q_true(s.expand(256, n, DS).reshape(-1, DS), torch.tanh(uk).reshape(-1, DA)).view(256, n).mean(0)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(u).sum(-1)
        point = (u if variant == "g_at_sample" else mu.detach()).clone().requires_grad_(True)
        (g,) = torch.autograd.grad(self.q_cv(s, torch.tanh(point)).sum(), point)
        cv = qprop.control_variate(g, u, mu.detach())
        eta = qprop.eta_coef(adv, cv, eta_mode, scope)
        signal = adv - eta * cv
        center, scale = (signal.mean(), signal.std()) if normalize else (0.0, 1.0)
        signal = (signal - center) / scale
        eta_a = torch.zeros_like(eta) if variant == "no_analytic" else eta / (1.0 if variant == "unscaled" else scale)
        loss, _ = qprop.policy_loss(logp, logp.detach(), signal, g, mu, eta_a, clip=0.2)
        grads = torch.autograd.grad(loss, self.params)
        return -torch.cat([x.reshape(-1) for x in grads]), float(eta.mean())

    def stats(self, eta_mode, scope="batch", variant="ok", batches=3000, n=64, normalize=False):
        gen = torch.Generator().manual_seed(7)
        est = []
        etas = []
        for _ in range(batches):
            e, m = self.estimate(gen, n, eta_mode, scope, variant, normalize)
            est.append(e)
            etas.append(m)
        est = torch.stack(est)
        return est.mean(0), est.std(0) / math.sqrt(batches), est.var(0).sum(), sum(etas) / len(etas)


def zmax(mean, se, true):
    return float(((mean - true).abs() / se).max())


class Tests:
    def test_two_hot(self):
        x = torch.tensor([-7.0, -5.0, -1.234, 0.0, 3.3333, 34.99, 35.0, 99.0])
        p = qprop.two_hot(x, -5.0, 35.0, 101)
        bins = torch.linspace(-5.0, 35.0, 101)
        ev = (p.double() * bins).sum(-1)
        assert torch.allclose(p.sum(-1).double(), torch.ones(len(x))) and (p >= 0).all()
        assert torch.allclose(ev, x.clamp(-5, 35), atol=1e-5), ev
        assert ((p > 0).sum(-1) <= 2).all()
        return f"expectation == clamp(x) to {float((ev - x.clamp(-5, 35)).abs().max()):.1e}, <= 2 nonzero bins"

    def test_lambda_returns_match_definition(self):
        g = torch.Generator().manual_seed(1)
        T, E, gamma = 23, 3, 0.97
        r = torch.randn(T, E, generator=g)
        vn = torch.randn(T, E, generator=g)
        term = torch.zeros(T, E)
        end = torch.zeros(T, E)
        term[5, 0] = 1; end[13, 0] = 1                    # terminate, then truncate
        end[9, 1] = 1; term[17, 1] = 1; end[18, 1] = 1     # truncate, terminate, single-step episode cut
        term[0, 2] = 1                                     # immediate termination
        end[T - 1] = 1                                     # chunk end is always a cut
        worst = 0.0
        for lam in (0.0, 0.5, 0.95, 1.0):
            got = qprop.lambda_returns(r, vn, term, end, lam, gamma)
            for e in range(E):
                for t in range(T):
                    want = ref_lambda_return(r[:, e].tolist(), vn[:, e].tolist(), term[:, e].tolist(),
                                             end[:, e].tolist(), lam, gamma, t)
                    worst = max(worst, abs(float(got[t, e]) - want))
        assert worst < 1e-10, worst
        mc = qprop.lambda_returns(r, vn, term, end, 1.0, gamma)
        want0 = sum(gamma ** k * float(r[k, 0]) for k in range(6))
        assert abs(float(mc[0, 0]) - want0) < 1e-10
        want_tr = sum(gamma ** k * float(r[6 + k, 0]) for k in range(8)) + gamma ** 8 * float(vn[13, 0])
        assert abs(float(mc[6, 0]) - want_tr) < 1e-10
        return (f"recursion == textbook lambda-return for lam in (0, .5, .95, 1) on 3 envs with terminations, "
                f"truncations and chunk cuts (max |diff| {worst:.1e}); MC: no bootstrap at terminations, V(s') at cuts")

    def test_eta_rules(self):
        adv = torch.tensor([1.0, -1.0, 2.0, 0.5])
        cv_pos, cv_neg = adv * 0.5 + 0.1, -adv
        assert (qprop.eta_coef(adv, cv_pos, "none", "batch") == 0).all()
        assert (qprop.eta_coef(adv, cv_pos, "full", "batch") == 1).all()
        assert (qprop.eta_coef(adv, cv_pos, "conservative", "batch") == 1).all()
        assert (qprop.eta_coef(adv, cv_neg, "conservative", "batch") == 0).all()
        assert (qprop.eta_coef(adv, cv_neg, "aggressive", "batch") == -1).all()
        ad = qprop.eta_coef(adv, cv_pos, "adaptive", "batch")
        assert torch.allclose(ad, torch.full_like(adv, 1.0))  # cov/var = 0.5*var/0.25var = 2 -> clamped to 1
        mixed = torch.tensor([1.0, -1.0, -2.0, 0.5])
        smp = qprop.eta_coef(adv, mixed, "conservative", "sample")
        assert smp.tolist() == [1.0, 1.0, 0.0, 1.0], smp
        return "none/full/conservative/aggressive/adaptive (batch) and conservative (sample) give the expected weights"

    def test_clip_gradient(self):
        g = torch.Generator().manual_seed(2)
        th = torch.randn(8, generator=g).requires_grad_(True)
        old = th.detach().clone()
        sig = torch.randn(8, generator=g)
        zero = torch.zeros(8, 1)
        e = torch.zeros(8)
        a, _ = qprop.policy_loss(th, old, sig, zero, zero, e, clip=0.2)
        b, _ = qprop.policy_loss(th, old, sig, zero, zero, e, clip=0.0)
        ga, gb = torch.autograd.grad(a, th)[0], torch.autograd.grad(b, th)[0]
        assert torch.allclose(ga, gb) and torch.allclose(ga, -sig / 8)
        moved = (old + torch.tensor([0.5, -0.5, 0.05, -0.05, 0.5, -0.5, 0.0, 0.0])).requires_grad_(True)
        sig2 = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
        c, _ = qprop.policy_loss(moved, old, sig2, zero, zero, e, clip=0.2)
        gc = torch.autograd.grad(c, moved)[0]
        # ratio e^.5 with A>0 and e^-.5 with A<0 are clipped (no gradient); improving-past-clip only
        assert gc[0] == 0 and gc[1] == 0 and gc[2] != 0 and gc[3] != 0 and gc[4] != 0 and gc[5] != 0, gc
        return "clipped == unclipped == -signal/B at theta_old; out-of-range ratios in the improving direction get 0"

    def test_normalized_is_scaled_unnormalized(self):
        toy = Toy("good")
        gen = torch.Generator().manual_seed(3)
        torch.manual_seed(0)
        st = gen.get_state()
        gn, _ = toy.estimate(gen, 256, "full", normalize=True)
        gen.set_state(st)
        s = torch.randn(256, DS, generator=gen)
        mu = s @ toy.W.T + toy.b
        std = toy.log_std.exp().expand_as(mu)
        u = (mu + std * torch.randn(256, DA, generator=gen)).detach()
        adv = (toy.q_true(s, torch.tanh(u)) + 0.3 * torch.randn(256, generator=gen)).detach()
        logp = torch.distributions.Normal(mu, std).log_prob(u).sum(-1)
        point = mu.detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(toy.q_cv(s, torch.tanh(point)).sum(), point)
        l = adv - qprop.control_variate(g, u, mu.detach())
        c, sc = l.mean(), l.std()
        surrogate = -((logp * (l - c)).mean() + (g * mu).sum(-1).mean()) / sc
        gw = -torch.cat([x.reshape(-1) for x in torch.autograd.grad(surrogate, toy.params)])
        assert torch.allclose(gn, gw, atol=1e-12), (gn - gw).abs().max()
        return f"normalized estimate == (REINFORCE on centered l + analytic term) / std(l) (max |diff| {float((gn - gw).abs().max()):.1e})"

    def test_qprop_unbiased_and_lower_variance(self):
        toy = Toy("good", baseline=True)
        true = toy.true_grad()
        out = []
        m0, se0, v0, _ = toy.stats("none")
        z0 = zmax(m0, se0, true)
        assert z0 < 4.5, f"REINFORCE itself biased? z {z0}"
        for mode in ("full", "conservative", "aggressive", "adaptive"):
            m, se, v, eta = toy.stats(mode)
            z = zmax(m, se, true)
            assert z < 4.5, f"{mode}: max z {z:.2f}"
            assert v < 0.7 * v0, f"{mode}: variance {v:.3f} vs REINFORCE {v0:.3f}"
            out.append(f"{mode} z {z:.1f} var x{v / v0:.2f} (eta {eta:.2f})")
        return (f"9 policy params, 3000 batches x 64, A_hat = Q - V(s) + noise, vs the 2M-sample reparam gradient: "
                f"REINFORCE max z {z0:.1f}; "
                + "; ".join(out))

    def test_anti_correlated_critic(self):
        toy = Toy("anti")
        true = toy.true_grad()
        _, _, v0, _ = toy.stats("none")
        res = []
        for mode, want_eta in (("conservative", 0.0), ("aggressive", -1.0)):
            m, se, v, eta = toy.stats(mode)
            z = zmax(m, se, true)
            assert z < 4.5 and abs(eta - want_eta) < 1e-9, (mode, z, eta)
            res.append(f"{mode}: eta {eta:+.0f}, z {z:.1f}, var x{v / v0:.2f}")
        return "Q_cv = -Q: " + "; ".join(res) + " (conservative switches the CV off, aggressive flips it)"

    def test_negative_controls_detected(self):
        toy = Toy("good")
        true = toy.true_grad()
        res = []
        for variant, kw in (("no_analytic", {}), ("g_at_sample", {}), ("unscaled", {"normalize": True})):
            if variant == "unscaled":
                m_ok, se_ok, _, _ = toy.stats("full", normalize=True)
                m, se, _, _ = toy.stats("full", variant=variant, normalize=True)
                # normalized estimates target true/E[scale]; compare the direction-consistent pair instead
                z = float(((m - m_ok).abs() / torch.sqrt(se ** 2 + se_ok ** 2)).max())
            else:
                m, se, _, _ = toy.stats("full", variant=variant, **kw)
                z = zmax(m, se, true)
            assert z > 8.0, f"negative control {variant} NOT detected (z {z:.1f})"
            res.append(f"{variant} z {z:.0f}")
        m, se, _, _ = toy.stats("conservative", scope="sample")
        zs = zmax(m, se, true)
        return ("bias detected for: " + ", ".join(res) + f"; paper's per-sample conservative eta: z {zs:.1f} "
                "(informational: eta_t depends on the sampled action)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    t = Tests()
    names = [n for n in dir(t) if n.startswith("test_") and (not a.only or n in a.only)]
    fails = 0
    for n in names:
        t0 = time.time()
        try:
            msg = getattr(t, n)()
            print(f"PASS {n} ({time.time() - t0:.0f} s): {msg}", flush=True)
        except Exception:
            fails += 1
            print(f"FAIL {n}:\n{traceback.format_exc()}", flush=True)
    print(f"{len(names) - fails}/{len(names)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
