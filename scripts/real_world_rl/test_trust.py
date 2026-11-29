# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Bayesian residual trust (trust.py) and critic_backup=mix with backup_mix_trust=bayes.

    python test_trust.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]   (math tests need no ckpt)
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

import torch  # noqa: E402

BAYES = {"algorithm.critic_backup": "mix", "algorithm.backup_mix_trust": "bayes"}


def rt_module():
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "trust", os.path.join(here, "..", "..", "source", "uwlab_rl", "uwlab_rl", "flashsac", "trust.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.ResidualTrust


class Tests:
    def __init__(self, args):
        self.args = args
        self.RT = rt_module()

    # -- math (CPU) --------------------------------------------------------------------------------------------------
    def test_posterior_matches_reference(self):
        g = torch.Generator().manual_seed(0)
        rt = self.RT(5, "cpu", tol=0.02, prior_std=0.01, forget=1.0)
        X = rt.features(torch.randn(500, 3, generator=g), torch.randn(500, 2, generator=g))
        w_true = torch.randn(6, generator=g, dtype=torch.float64) * 0.02
        y = X @ w_true + 0.05 * torch.randn(500, generator=g, dtype=torch.float64)
        for i in range(0, 500, 100):
            rt.update(X[i:i + 100], y[i:i + 100])
        s2 = float(((y - y.mean()) ** 2).mean())
        lam = (2.0 / 0.01**2) * torch.eye(6, dtype=torch.float64) + X.T @ X / s2
        mean = torch.linalg.solve(lam, X.T @ y / s2)
        q = X[:7]
        mu, var = rt.bias(q)
        ref_mu = q @ mean
        ref_var = (q * torch.linalg.solve(lam, q.T).T).sum(-1)
        assert torch.allclose(mu, ref_mu, atol=1e-10) and torch.allclose(var, ref_var, rtol=1e-8)
        return f"posterior mean / variance == closed-form Bayesian linear regression (max |dmu| {float((mu - ref_mu).abs().max()):.1e})"

    def test_trust_drops_only_where_biased(self):
        """Two feature clusters; the source is unbiased on A and biased by -0.1 per step on B."""
        g = torch.Generator().manual_seed(1)
        rt = self.RT(8, "cpu", tol=0.02, prior_std=0.005)
        ca, cb = torch.randn(8, generator=g), torch.randn(8, generator=g)
        fa = lambda n: ca + 0.1 * torch.randn(n, 8, generator=g)  # noqa: E731
        fb = lambda n: cb + 0.1 * torch.randn(n, 8, generator=g)  # noqa: E731
        act = torch.zeros(64, 0)
        t0 = rt.trust(rt.features(torch.cat([fa(32), fb(32)]), act))
        hist = []
        for k in range(60):
            pa, pb = rt.features(fa(32), act[:32]), rt.features(fb(32), act[:32])
            rt.update(torch.cat([pa, pb]), torch.cat([0.1 * torch.randn(32, generator=g, dtype=torch.float64),
                                                      -0.1 + 0.1 * torch.randn(32, generator=g, dtype=torch.float64)]))
            hist.append((float(rt.trust(pa).mean()), float(rt.trust(pb).mean())))
        ta, tb = hist[-1]
        assert float(t0.min()) > 0.99, t0
        assert ta > 0.9 and tb < 0.1, hist[-1]
        k_drop = next(i for i, (_, b) in enumerate(hist) if b < 0.5)
        return (f"no data: trust {float(t0.mean()):.3f}; after 60 batches: unbiased cluster {ta:.3f}, biased cluster {tb:.3f} "
                f"(< 0.5 after {k_drop + 1} batches of 32)")

    def test_noise_alone_keeps_trust(self):
        g = torch.Generator().manual_seed(2)
        rt = self.RT(8, "cpu", tol=0.02, prior_std=0.005)
        lo = 1.0
        for _ in range(200):
            p = rt.features(torch.randn(64, 8, generator=g), torch.zeros(64, 0))
            rt.update(p, 0.3 * torch.randn(64, generator=g, dtype=torch.float64))
            lo = min(lo, float(rt.trust(p).mean()))
        assert lo > 0.9, lo
        return f"zero-mean noise (std 0.3, 12.8k samples): trust never below {lo:.3f}"

    def test_forgetting_recovers(self):
        g = torch.Generator().manual_seed(3)
        rt = self.RT(4, "cpu", tol=0.02, prior_std=0.005, forget=0.99)
        c = torch.randn(4, generator=g)
        f = lambda: rt.features(c + 0.1 * torch.randn(32, 4, generator=g), torch.zeros(32, 0))  # noqa: E731
        for _ in range(100):
            p = f()
            rt.update(p, -0.1 + 0.05 * torch.randn(32, generator=g, dtype=torch.float64))
        low = float(rt.trust(f()).mean())
        for _ in range(600):
            p = f()
            rt.update(p, 0.05 * torch.randn(32, generator=g, dtype=torch.float64))
        high = float(rt.trust(f()).mean())
        assert low < 0.1 and high > 0.8, (low, high)
        return f"bias then fixed: trust {low:.3f} -> {high:.3f} with forget 0.99 (old evidence decays)"

    # -- integration (real networks) ----------------------------------------------------------------------------------
    def _learner(self, **extra):
        import test_real_world_rl as base
        from learner import Learner

        tmp = tempfile.mkdtemp(prefix="trust_test_")
        expert = base.harness.make_expert_buffer(os.path.join(tmp, "expert.pt"))
        root = tempfile.mkdtemp(dir=tmp)
        g = base.np.random.default_rng(0)
        for i, (T, r) in enumerate(base.EPISODES[:3]):
            base.write(root, i, base.synth_episode(g, T, r))
        torch.manual_seed(0)
        cfg = base.recipe_cfg(self.args.agent_yaml, expert, **{"algorithm.replay_buffer_size": 4096, **extra})
        lr = Learner(root, cfg, os.path.join(root, "logs"), device=base.DEV, utd=1.0)
        lr.load_init(self.args.ckpt)
        for i in range(3):
            lr.ingest(i, log=False)
        return lr, base, Learner, expert

    def test_mix_target_uses_trust_weight(self):
        lr, _, _, _ = self._learner(**BAYES)
        alg = lr.alg
        lr.train()
        rec = {}
        orig_td, orig_trust, orig_upd = alg._compute_td_target, None, None
        calls = []
        alg._compute_td_target = lambda *a: calls.append(orig_td(*a)) or calls[-1]
        rt = alg._rtrust
        orig_trust, orig_upd = rt.trust, rt.update
        rt.trust = lambda phi: rec.setdefault("w", orig_trust(phi))
        rt.update = lambda phi, d: (rec.setdefault("n_upd", phi.shape[0]), orig_upd(phi, d))
        alg.update()
        learned, frozen = calls[0], calls[1]
        want = rec["w"].unsqueeze(-1) * frozen + (1 - rec["w"]).unsqueeze(-1) * learned
        err = float((alg._last_td_target - want).abs().max())
        b = alg._last_td_target.shape[0]
        assert err < 1e-6 and rec["n_upd"] == b - alg.num_expert, (err, rec["n_upd"], b, alg.num_expert)
        return (f"target == w T_frozen + (1-w) T_learned with per-row w from the posterior (|diff| {err:.1e}, w mean "
                f"{float(rec['w'].mean()):.3f}); the regression updates on the {rec['n_upd']} online rows only (of {b})")

    def test_anchor_gated_by_trust(self):
        lr, _, _, _ = self._learner(**{"algorithm.backup_mix_trust": "bayes", "algorithm.anchor_coef": 3.0,
                                       "algorithm.anchor_coef_end": 0.0, "algorithm.anchor_anneal_updates": 10})
        alg = lr.alg
        lr.train()  # far past the 10-update anneal: a schedule would give 0
        rt = alg._rtrust
        orig = rt.trust
        rec = {}
        rt.trust = lambda phi: rec.setdefault("w", orig(phi))
        lam = alg.update()["anchor_lambda"]
        want = 3.0 * float(rec["w"].mean())
        assert alg.critic_backup == "learned" and abs(lam - want) < 1e-5 and lam > 0, (lam, want)
        return f"critic_backup=learned + anchor: anchor lambda == coef x w_bayes ({lam:.4f} == {want:.4f}), no schedule (it would be 0)"

    def test_center_subtracts_expert_residual(self):
        lr, _, _, _ = self._learner(**BAYES, **{"algorithm.trust_center": True})
        alg = lr.alg
        lr.train()
        rt = alg._rtrust
        rec = {}
        orig_upd, orig_feat = rt.update, rt.features
        rt.update = lambda phi, d: (rec.setdefault("d", d.clone()), orig_upd(phi, d))
        prev = alg._delta_src.clone()
        calls = []
        orig_td = alg._compute_td_target
        alg._compute_td_target = lambda *a: calls.append(orig_td(*a)) or calls[-1]
        orig_frozen = alg._frozen_next
        alg._frozen_next = lambda *a, **k: rec.setdefault("fz", orig_frozen(*a, **k))
        alg.update()
        frozen = calls[1]
        bins = torch.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins, device=frozen.device)
        raw = ((frozen - rec["fz"][3].exp()) * bins).sum(-1)
        n_on = raw.shape[0] - alg.num_expert
        ema = 0.99 * prev + 0.01 * raw[n_on:].mean()
        err = float((rec["d"] - (raw[:n_on] - ema)).abs().max())
        assert err < 1e-5 and abs(float(alg._delta_src - ema)) < 1e-6, err
        return f"regression input == online residual - running expert-row mean (|diff| {err:.1e}; offset {float(ema):+.4f})"

    def test_resume_restores_trust_state(self):
        lr, base, Learner, expert = self._learner(**BAYES)
        lr.train()
        path = lr.save()
        sd = {k: v.clone() for k, v in lr.alg._rtrust.state_dict().items()}
        lr2 = Learner(lr.root, base.recipe_cfg(self.args.agent_yaml, expert, **{"algorithm.replay_buffer_size": 4096,
                                                                                 **BAYES}),
                      os.path.join(lr.root, "logs2"), device=base.DEV, utd=1.0)
        lr2.alg.load(torch.load(path, map_location=base.DEV, weights_only=False), None, True)
        sd2 = lr2.alg._rtrust.state_dict()
        assert all(torch.equal(sd[k], sd2[k]) for k in sd) and float(sd["n"]) > 0
        return f"checkpoint round trip restores the regression state (effective n {float(sd['n']):.0f})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt")
    p.add_argument("--agent_yaml")
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    t = Tests(a)
    names = [n for n in dir(t) if n.startswith("test_") and (not a.only or n in a.only)]
    if not a.ckpt:
        names = [n for n in names if n not in ("test_mix_target_uses_trust_weight", "test_resume_restores_trust_state",
                                               "test_anchor_gated_by_trust", "test_center_subtracts_expert_residual")]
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
