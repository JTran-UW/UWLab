# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the AWAC actor update (agent.algorithm.actor_update=awac) on the vision FlashSAC learner.

    python test_awac.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402  (sets the deterministic CUDA flags)

import torch  # noqa: E402

from learner import Learner  # noqa: E402
from rsl_rl_flashsac.modules.flash_sac_layers import safe_tanh_log_det_jacobian  # noqa: E402

TARGET = [0.6, -0.4, 0.3, -0.2, 0.5, -0.5, 0.7]


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="awac_test_")
        self.expert = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))

    def learner(self, n_eps=2, **extra):
        root = tempfile.mkdtemp(dir=self.tmp)
        g = base.np.random.default_rng(0)
        for i, (T, r) in enumerate(base.EPISODES[:n_eps]):
            base.write(root, i, base.synth_episode(g, T, r))
        torch.manual_seed(0)
        lr = Learner(root, base.recipe_cfg(self.args.agent_yaml, self.expert, **extra), os.path.join(root, "logs"),
                     device=base.DEV, utd=1.0)
        lr.load_init(self.args.ckpt)
        for i in range(n_eps):
            lr.ingest(i, log=False)
        return lr

    def _features(self, alg):
        batch = alg._sample_batch()
        both = torch.cat([batch["observation"].to(alg.device), batch["next_observation"].to(alg.device)], dim=0)
        with torch.no_grad():
            feat, next_feat = alg._encode(both, alg.encoder).chunk(2, dim=0)
        return feat, next_feat, batch["action"].to(alg.device)

    @staticmethod
    def _toy(alg, target):
        toy = lambda obs, a, training: (torch.stack([-((a - target) ** 2).sum(1)] * 2), {})  # noqa: E731
        alg.critic.evaluate = alg._critic_eval = toy

    def test_loss_matches_formula(self):
        lr = self.learner(**{"algorithm.actor_update": "awac", "algorithm.awac_lambda": 0.5,
                             "algorithm.awac_max_weight": 20.0, "algorithm.awac_samples": 4})
        alg = lr.alg
        feat, next_feat, acts = self._features(alg)
        target = torch.tensor(TARGET, device=alg.device)
        self._toy(alg, target)
        b = feat.shape[0]
        torch.manual_seed(5)
        mean_all, std_all = alg.actor.get_mean_and_std(torch.cat([feat, next_feat]), training=True)
        mean, std = mean_all[:b].float().detach(), std_all[:b].float().detach()
        raw_s = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(4, *mean.shape, device=mean.device)
        q = lambda a: -((a - target) ** 2).sum(-1)  # noqa: E731
        adv = q(acts.float()) - q(torch.tanh(raw_s)).mean(0)
        w = torch.exp(adv / 0.5).clamp(max=20.0)
        raw_a = torch.atanh(acts.float().clamp(-0.999, 0.999))
        logp = (torch.distributions.Normal(mean, std).log_prob(raw_a) - safe_tanh_log_det_jacobian(raw_a)).sum(1)
        want = float(-(w * logp).mean())
        torch.manual_seed(5)
        loss, _ = alg._update_actor(feat, next_feat, feat, acts)
        err = abs(float(loss) - want)
        assert err < 1e-3 * max(1.0, abs(want)), (float(loss), want)
        return f"loss {float(loss):.5f} == hand-computed {want:.5f} (|diff| {err:.1e}); weight mean {float(w.mean()):.3f}"

    def _toy_run(self, lam, steps=300):
        lr = self.learner(**{"algorithm.actor_update": "awac", "algorithm.awac_lambda": lam,
                             "algorithm.awac_max_weight": 1e6, "algorithm.actor_learning_rate": 1e-3})
        alg = lr.alg
        feat, next_feat, acts = self._features(alg)
        target = torch.tensor(TARGET, device=alg.device)
        g = torch.Generator(device=acts.device).manual_seed(3)
        good = (target + 0.05 * torch.randn(acts.shape, generator=g, device=acts.device)).clamp(-0.99, 0.99)
        bad = (torch.rand(acts.shape, generator=g, device=acts.device) * 1.8 - 0.9)
        half = acts.shape[0] // 2
        acts = torch.cat([good[:half], bad[half:]])
        self._toy(alg, target)
        temp0 = alg.temperature.log_temp.detach().clone()
        for _ in range(steps):
            alg._update_actor(feat, next_feat, feat, acts)
            alg._update_temperature(torch.tensor(0.0, device=acts.device))
        with torch.no_grad():
            m, _ = alg.actor.get_mean_and_std(feat, training=False)
        stats = alg.pop_actor_stats()
        return float((torch.tanh(m) - target).norm(dim=1).mean()), stats, torch.equal(temp0, alg.temperature.log_temp)

    def test_advantage_weighting_beats_bc(self):
        d_awac, stats, frozen = self._toy_run(0.05)
        d_bc, _, _ = self._toy_run(1e6)
        assert d_awac < d_bc - 0.2 and frozen and stats["bon_awac_ess_frac"] < 0.9, (d_awac, d_bc, stats, frozen)
        return (f"half good / half random batch actions: |tanh(mu) - a*| awac(lambda 0.05) {d_awac:.3f} vs BC(lambda 1e6) "
                f"{d_bc:.3f}; ESS frac {stats["bon_awac_ess_frac"]:.2f}; temperature frozen")

    def test_online_only_ignores_expert_actions(self):
        """awac_online_only: loss == hand formula over the online rows; changing expert-row actions leaves the actor
        gradient bit-identical, changing an online row's action does not."""
        lr = self.learner(**{"algorithm.actor_update": "awac", "algorithm.awac_lambda": 0.5,
                             "algorithm.awac_online_only": True})
        alg = lr.alg
        feat, next_feat, acts = self._features(alg)
        n_exp, b = alg.num_expert, acts.shape[0]
        assert 0 < n_exp < b, (n_exp, b)
        target = torch.tensor(TARGET, device=alg.device)
        self._toy(alg, target)
        state = {k: v.clone() for k, v in alg.actor.state_dict().items()}

        def grad_of(a, seed=5):
            alg.actor.load_state_dict(state)
            torch.manual_seed(seed)
            grads = {}
            step = alg.actor_optimizer.step
            alg.actor_optimizer.step = lambda *x, **k: grads.setdefault(
                "g", torch.cat([p.grad.reshape(-1).clone() for p in alg.actor.parameters() if p.grad is not None]))
            loss, _ = alg._update_actor(feat, next_feat, feat, a)
            alg.actor_optimizer.step = step
            return float(loss), grads["g"]

        loss0, g0 = grad_of(acts)
        torch.manual_seed(5)
        mean_all, std_all = alg.actor.get_mean_and_std(torch.cat([feat, next_feat]), training=True)
        mean, std = mean_all[:b].float().detach(), std_all[:b].float().detach()
        raw_s = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(4, *mean.shape, device=mean.device)
        q = lambda a: -((a - target) ** 2).sum(-1)  # noqa: E731
        w = torch.exp((q(acts.float()) - q(torch.tanh(raw_s)).mean(0)) / 0.5).clamp(max=100.0)
        raw_a = torch.atanh(acts.float().clamp(-0.999, 0.999))
        logp = (torch.distributions.Normal(mean, std).log_prob(raw_a) - safe_tanh_log_det_jacobian(raw_a)).sum(1)
        want = float(-(w * logp)[: b - n_exp].mean())
        alg.actor.load_state_dict(state)
        assert abs(loss0 - want) < 1e-3 * max(1.0, abs(want)), (loss0, want)
        ex = acts.clone()
        ex[b - n_exp:] = (torch.rand_like(ex[b - n_exp:]) * 1.8 - 0.9)
        _, g_ex = grad_of(ex)
        on = acts.clone()
        on[0] = -on[0].clamp(-0.9, 0.9)
        _, g_on = grad_of(on)
        stats = alg.pop_actor_stats()
        assert torch.equal(g0, g_ex) and not torch.equal(g0, g_on), "expert actions leaked into the actor gradient"
        assert stats["bon_awac_rows"] == b - n_exp, stats
        return (f"batch {b} ({n_exp} expert): loss == formula over {b - n_exp} online rows (|diff| {abs(loss0 - want):.1e}); "
                f"randomizing all expert actions: gradient bit-identical; changing one online action: gradient changes")

    def test_learner_trains_with_awac(self):
        lr = self.learner(**{"algorithm.actor_update": "awac", "algorithm.awac_lambda": 0.3})
        alg = lr.alg
        a0 = [p.detach().clone() for p in alg.actor.parameters()]
        c0 = [p.detach().clone() for p in alg.critic.critic.parameters()]
        t0 = alg.temperature.log_temp.detach().clone()
        losses = lr.train()
        moved_a = any(not torch.equal(a, b) for a, b in zip(a0, alg.actor.parameters()))
        moved_c = any(not torch.equal(a, b) for a, b in zip(c0, alg.critic.critic.parameters()))
        keys = {"bon_awac_weight_mean", "bon_awac_adv_std", "bon_awac_ess_frac", "bon_awac_clip_frac"}
        assert keys <= set(losses) and all(math.isfinite(v) for v in losses.values()), losses
        assert moved_a and moved_c and torch.equal(t0, alg.temperature.log_temp), (moved_a, moved_c)
        return (f"{alg.update_step} updates: actor {losses['actor']:.3f}, critic {losses['critic']:.3f}, weight mean "
                f"{losses['bon_awac_weight_mean']:.3f}, adv std {losses['bon_awac_adv_std']:.4f}, ESS frac "
                f"{losses['bon_awac_ess_frac']:.2f}; temperature frozen")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--agent_yaml", required=True)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    t = Tests(a)
    names = [n for n in dir(t) if n.startswith("test_") and (not a.only or n in a.only)]
    fails = 0
    for n in names:
        t0 = time.time()
        try:
            print(f"PASS {n} ({time.time() - t0:.0f} s): {getattr(t, n)()}", flush=True)
        except Exception:
            fails += 1
            print(f"FAIL {n}:\n{traceback.format_exc()}", flush=True)
        torch.cuda.empty_cache()
    print(f"{len(names) - fails}/{len(names)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
