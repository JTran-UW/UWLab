# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the best-of-N actor update (agent.algorithm.actor_update=best_of_n) on the vision FlashSAC learner.

    python test_best_of_n.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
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

BON = {"algorithm.actor_update": "best_of_n", "algorithm.actor_bon_n": 16}


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="bon_test_")
        self.expert = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))

    def learner(self, n_eps=2, utd=1.0, **extra):
        root = tempfile.mkdtemp(dir=self.tmp)
        g = base.np.random.default_rng(0)
        for i, (T, r) in enumerate(base.EPISODES[:n_eps]):
            base.write(root, i, base.synth_episode(g, T, r))
        torch.manual_seed(0)
        lr = Learner(root, base.recipe_cfg(self.args.agent_yaml, self.expert, **extra), os.path.join(root, "logs"),
                     device=base.DEV, utd=utd)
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

    def _toy_run(self, mode: str, steps: int):
        extra = {"algorithm.actor_learning_rate": 1e-3}
        if mode == "best_of_n":
            extra.update(BON)
        lr = self.learner(**extra)
        alg = lr.alg
        torch.manual_seed(1)
        feat, next_feat, acts = self._features(alg)
        target = torch.tensor([0.6, -0.4, 0.3, -0.2, 0.5, -0.5, 0.7], device=alg.device)
        real_eval, real_critic_eval = alg.critic.evaluate, alg._critic_eval
        toy = lambda obs, a, training: (torch.stack([-((a - target) ** 2).sum(1)] * 2), {})  # noqa: E731
        alg.critic.evaluate = alg._critic_eval = toy
        critic0 = [p.detach().clone() for p in alg.critic.parameters()]
        temp0 = alg.temperature.log_temp.detach().clone()

        def dist():
            with torch.no_grad():
                m, _ = alg.actor.get_mean_and_std(feat, training=False)
            return float((torch.tanh(m) - target).norm(dim=1).mean())

        curve, gains = [dist()], []
        for i in range(steps):
            alg._update_actor(feat, next_feat, feat, acts)
            gains += [v for k, v in alg.pop_actor_stats().items() if k == "bon_q_gain_vs_sample_mean"]
            if (i + 1) % (steps // 4) == 0:
                curve.append(dist())
        alg.critic.evaluate, alg._critic_eval = real_eval, real_critic_eval
        same = all(torch.equal(a, b) for a, b in zip(critic0, alg.critic.parameters()))
        if mode == "best_of_n":
            same = same and torch.equal(temp0, alg.temperature.log_temp.detach())
        return curve, gains, same

    def test_moves_policy_to_toy_q_peak(self):
        """Toy critic Q(s, a) = -||a - a*||^2 (a* fixed), same features / init / LR for both actor updates: best-of-N
        (defaults: mse, no actor entropy, frozen temperature) must close >= 85% of the distance to a* (grad-Q SAC: ~96%),
        never pick a worse-than-average action, leave the critic weights and the temperature untouched."""
        steps = 400
        bon, gains, same = self._toy_run("best_of_n", steps)
        gq, _, _ = self._toy_run("grad_q", steps)
        red_bon, red_gq = 1 - bon[-1] / bon[0], 1 - gq[-1] / gq[0]
        assert red_bon > 0.85 and min(gains) >= 0.0 and same, (bon, gq, min(gains), same)
        return (f"mean |tanh(mu) - a*| over {steps} steps: best_of_n {' > '.join(f'{x:.3f}' for x in bon)} | grad_q "
                f"{' > '.join(f'{x:.3f}' for x in gq)}; Q(best) - mean Q(samples) min {min(gains):.4f}; critic unchanged")

    def test_learner_trains_with_best_of_n(self):
        """End to end on the vision learner: finite losses, best_of_n stats logged, actor + critic both move."""
        lr = self.learner(**BON)
        alg = lr.alg
        a0 = [p.detach().clone() for p in alg.actor.parameters()]
        c0 = [p.detach().clone() for p in alg.critic.critic.parameters()]
        losses = lr.train()
        moved_a = any(not torch.equal(a, b) for a, b in zip(a0, alg.actor.parameters()))
        moved_c = any(not torch.equal(a, b) for a, b in zip(c0, alg.critic.critic.parameters()))
        keys = {"bon_fit_loss", "bon_q_gain_vs_sample_mean", "bon_pick_mean_frac"}
        assert keys <= set(losses) and all(math.isfinite(v) for v in losses.values()), losses
        assert moved_a and moved_c and 0.0 <= losses["bon_pick_mean_frac"] <= 1.0, (moved_a, moved_c, losses)
        assert alg.update_step == lr.n_transitions, (alg.update_step, lr.n_transitions)
        return (f"{alg.update_step} updates on {lr.n_transitions} transitions: actor {losses['actor']:.3f}, critic "
                f"{losses['critic']:.3f}, entropy {losses['entropy']:.3f}, fit loss {losses["bon_fit_loss"]:.3f}, "
                f"Q gain {losses['bon_q_gain_vs_sample_mean']:.4f}, mean picked {losses['bon_pick_mean_frac']:.2f}")

    def test_include_batch_action(self):
        """actor_bon_include_batch ranks the replay / expert action too and logs how often it wins."""
        lr = self.learner(**BON, **{"algorithm.actor_bon_include_batch": True})
        losses = lr.train()
        assert "bon_pick_batch_frac" in losses and 0.0 <= losses["bon_pick_batch_frac"] <= 1.0, losses
        return f"batch action picked {losses['bon_pick_batch_frac']:.2f} of the time, mean {losses['bon_pick_mean_frac']:.2f}"

    def test_default_is_grad_q(self):
        lr = self.learner()
        losses = lr.train()
        assert lr.alg.actor_update == "grad_q" and not any(k.startswith("bon_") for k in losses), losses
        return "default config: actor_update grad_q, no best_of_n stats"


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
    print(f"{len(names) - fails}/{len(names)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
