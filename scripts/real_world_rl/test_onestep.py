# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for agent.algorithm.onestep (frozen base behaviour, MC-regressed critic ensemble, LCB-gated AWAC candidate).

    python test_onestep.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402

import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from learner import Learner  # noqa: E402

OS = {"algorithm.onestep": True, "algorithm.actor_bn": "frozen", "algorithm.actor_encoder": "frozen",
      "algorithm.critic_bn": "frozen", "algorithm.awac_lambda": 0.1, "algorithm.actor_learning_rate": 1e-3,
      "algorithm.onestep_ens": 3}


def sd(m):
    return {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}


def same(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="onestep_test_")
        self.expert = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))
        self.ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    def cfg(self, **extra):
        return base.recipe_cfg(self.args.agent_yaml, self.expert, **{"algorithm.replay_buffer_size": 4096, **OS, **extra})

    def learner(self, n_eps=3, **extra):
        root = tempfile.mkdtemp(dir=self.tmp)
        g = base.np.random.default_rng(0)
        self.eps = []
        for i, (T, r) in enumerate(base.EPISODES[:n_eps]):
            ep = base.synth_episode(g, T, r)
            self.eps.append(ep)
            base.write(root, i, ep)
        torch.manual_seed(0)
        lr = Learner(root, self.cfg(**extra), os.path.join(root, "logs"), device=base.DEV, utd=1.0)
        lr.load_init(self.args.ckpt)
        for i in range(n_eps):
            lr.ingest(i, log=False)
        return lr

    @staticmethod
    def run(alg, n=3):
        out = {}
        for _ in range(n):
            out = alg.update()
        return out

    # ---------------------------------------------------------------------------------------------------------------
    def test_mc_returns_exact(self):
        alg = self.learner().alg
        st = alg._os_store
        rows, off, err = 0, 0, 0.0
        for ep in self.eps:
            r = torch.tensor(ep["reward"], dtype=torch.float64)
            T = len(r)
            g = torch.zeros(T, dtype=torch.float64)
            run = 0.0
            for t in range(T - 1, -1, -1):
                run = float(r[t]) + alg.gamma * run
                g[t] = run
            err = max(err, float((st["g"][off:off + T].double().cpu() - g).abs().max()))
            w = st["w"][off:off + T]
            assert torch.equal(w, w[:1].expand_as(w)), "bootstrap weights must be constant within an episode"
            off += T
            rows += T
        assert st["g"].shape[0] == rows and err < 1e-4, (st["g"].shape, rows, err)
        assert torch.equal(st["a"].cpu(), torch.cat([torch.from_numpy(e["action"]).float() for e in self.eps]))
        return f"{len(self.eps)} episodes, {rows} rows: MC returns match the hand computation (max |d| {err:.1e}), actions exact"

    def test_env_buffers_not_aliased(self):
        """The env overwrites its reward / action buffers in place every step: the store must keep per-step values."""
        alg = self.learner(n_eps=0).alg
        rew_buf = torch.zeros(1, device=alg.device)
        act_buf = torch.zeros(1, 7, device=alg.device)
        obs = alg._sample_batch if False else None
        ep = self.eps_template if hasattr(self, "eps_template") else base.synth_episode(base.np.random.default_rng(1), 20, "timeout")
        T = len(ep["reward"])
        for t in range(T):
            alg._last_obs = TensorDict({alg.image_group: torch.from_numpy(ep["image"][t:t + 1]).float(),
                                        alg.state_group: torch.from_numpy(ep["state"][t:t + 1]).float()},
                                       batch_size=[1]).to(alg.device)
            act_buf.copy_(torch.from_numpy(ep["action"][t:t + 1]))
            alg._last_actions = act_buf
            rew_buf.fill_(float(ep["reward"][t]))
            alg._onestep_record(rew_buf, torch.tensor([t == T - 1], device=alg.device))
            rew_buf.fill_(-123.0)
            act_buf.fill_(0.5)
        st = alg._os_store
        r = torch.tensor(ep["reward"], dtype=torch.float64)
        g = torch.zeros(T, dtype=torch.float64)
        run = 0.0
        for t in range(T - 1, -1, -1):
            run = float(r[t]) + alg.gamma * run
            g[t] = run
        err = float((st["g"].double().cpu() - g).abs().max())
        assert err < 1e-4 and torch.allclose(st["a"].cpu(), torch.from_numpy(ep["action"]).float()), err
        return f"per-step rewards / actions survive in-place overwrites of the env buffers (MC max |d| {err:.1e})"

    def test_base_frozen_candidate_learns_and_is_exported(self):
        alg = self.learner().alg
        b0, c0 = sd(alg.actor), sd(alg._os_actor)
        assert same(b0, c0)
        self.run(alg, 5)
        assert same(b0, sd(alg.actor)), "the base policy must never change"
        dc = maxdiff(c0, sd(alg._os_actor))
        assert dc > 1e-4, dc
        o = alg._sample_batch()["observation"].to(alg.device)
        with torch.no_grad():
            f = alg._encode(o, alg.actor_encoder)
            want = torch.tanh(alg._os_actor.get_mean_and_std(f, training=False)[0]) * alg.actor.action_scale + alg.actor.action_bias
            got = alg.get_policy()(o)
        assert torch.allclose(got, want, atol=1e-6)
        return f"base actor bit-identical after updates; candidate moved {dc:.4f}; exported policy == candidate"

    def test_heads_regress_mc_returns(self):
        alg = self.learner(**{"algorithm.onestep_bootstrap": False}).alg
        st = alg._os_store
        with torch.no_grad():
            q0 = alg._os_q(alg._os_heads[0], st["f"], st["a"])[0]
        out0 = alg.update()
        out = self.run(alg, 25)
        with torch.no_grad():
            q1 = alg._os_q(alg._os_heads[0], st["f"], st["a"])[0]
        c = lambda q: float(torch.corrcoef(torch.stack([q, st["g"]]))[0, 1])  # noqa: E731
        e0, e1 = float((q0 - st["g"]).abs().mean()), float((q1 - st["g"]).abs().mean())
        assert out["critic"] < out0["critic"] and e1 < e0, (out0["critic"], out["critic"], e0, e1)
        return (f"critic CE {out0['critic']:.3f} -> {out['critic']:.3f}; |Q - G| {e0:.3f} -> {e1:.3f}; "
                f"corr(Q, G) {c(q0):+.2f} -> {c(q1):+.2f}")

    def test_bootstrap_creates_diversity(self):
        res = {}
        for boot in (False, True):
            alg = self.learner(**{"algorithm.onestep_bootstrap": boot}).alg
            out = self.run(alg, 5)
            res[boot] = out["onestep_ens_std"]
        assert res[False] < 1e-6 and res[True] > 1e-4, res
        return f"ensemble advantage std: no bootstrap {res[False]:.1e} (identical heads), bootstrap {res[True]:.4f}"

    def test_lcb_gate(self):
        """kappa huge (+ priors, so the gate is closed from update 1) -> LCB <= 0 everywhere -> every weight exactly 1 -> identical updates to lambda = 1e9 (also all-1
        weights); kappa 0 -> some rows get weight > 1 and the updates differ."""
        runs = {}
        for tag, extra in (("k100", {"algorithm.onestep_kappa": 100.0, "algorithm.onestep_prior_scale": 1.0}),
                           ("lam_inf", {"algorithm.awac_lambda": 1e9}), ("k0", {})):
            alg = self.learner(**extra).alg
            out = self.run(alg, 3)
            runs[tag] = (sd(alg._os_actor), out)
        assert runs["k100"][1]["onestep_lcb_pos_frac"] == 0.0 and runs["k100"][1]["onestep_weight_mean"] == 1.0
        d_ctrl = maxdiff(runs["k100"][0], runs["lam_inf"][0])
        assert runs["k0"][1]["onestep_lcb_pos_frac"] > 0 and runs["k0"][1]["onestep_weight_mean"] > 1.0
        d = maxdiff(runs["k0"][0], runs["k100"][0])
        assert d_ctrl == 0.0 and d > 1e-6, (d_ctrl, d)
        return (f"kappa 100: LCB>0 frac 0, weights all 1, actor == lambda 1e9 bit for bit; kappa 0: LCB>0 frac "
                f"{runs['k0'][1]['onestep_lcb_pos_frac']:.2f}, mean weight {runs['k0'][1]['onestep_weight_mean']:.3f}, "
                f"actor differs by {d:.1e}")

    def _adv_spread(self, alg, actions=None):
        st = alg._os_store
        f = st["f"][:512]
        a = st["a"][:512] if actions is None else actions
        with torch.no_grad():
            q = torch.stack([alg._os_value(j, f, a) for j in range(len(alg._os_heads))])
        return float(q.std(0).mean())

    def test_no_prior_zero_spread_at_init(self):
        alg = self.learner().alg
        sp = self._adv_spread(alg)
        alg2 = self.learner(**{"algorithm.onestep_prior_scale": 1.0}).alg
        sp2 = self._adv_spread(alg2)
        assert sp == 0.0 and 0.3 < sp2 < 3.0, (sp, sp2)
        return (f"Q spread across heads at init: no prior {sp:.1e} (all heads == Q_sim: LCB == mean, gate open); "
                f"prior 1.0: {sp2:.3f}")

    def test_prior_contracts_on_data(self):
        """The prior spread shrinks where target data pins the heads down (harness actions are uniform-random, so there
        is no meaningful off-data action set here; contraction over training is the property checked)."""
        alg = self.learner(**{"algorithm.onestep_prior_scale": 1.0, "algorithm.onestep_bootstrap": False}).alg
        traj = [self._adv_spread(alg)]
        for _ in range(4):
            self.run(alg, 50)
            traj.append(self._adv_spread(alg))
        print(f"   [prior] spread at stored (s, a) every 50 updates: {' '.join(f'{x:.3f}' for x in traj)}", flush=True)
        assert traj[-1] < 0.75 * traj[0] and all(b <= a + 1e-3 for a, b in zip(traj, traj[1:])), traj
        return f"spread at stored (s, a): {traj[0]:.3f} -> {traj[-1]:.3f} over 200 updates (monotone)"

    def test_warmup_holds_candidate(self):
        alg = self.learner(**{"algorithm.onestep_warmup_episodes": 10}).alg  # 3 episodes stored < 10
        c0, h0 = sd(alg._os_actor), sd(alg._os_heads[0])
        self.run(alg, 3)
        assert same(c0, sd(alg._os_actor)) and not same(h0, sd(alg._os_heads[0]))
        return "warmup 10 episodes with 3 stored: candidate actor unchanged, critic heads training"

    def test_act_rows(self):
        """act(): training rows = the base policy (its own noise), eval rows = tanh(candidate mean)."""
        alg = self.learner().alg
        self.run(alg, 5)  # candidate != base
        b = alg._sample_batch()
        o = b["observation"][:4].to(alg.device)
        alg.num_eval_envs = 2
        with torch.no_grad():
            acts = alg.act(o)
            f = alg._encode(o, alg.actor_encoder)
            cand = torch.tanh(alg._os_actor.get_mean_and_std(f, training=False)[0])
            base_mu = torch.tanh(alg.actor.get_mean_and_std(f, training=False)[0])
        alg.num_eval_envs = 0
        assert torch.allclose(acts[2:], cand[2:], atol=1e-6), "eval rows must be the candidate's deterministic action"
        dc = float((acts[:2] - cand[:2]).abs().max())
        assert not torch.allclose(acts[:2], base_mu[:2], atol=1e-4) and dc > 1e-3, dc  # sampled, not a mean
        return f"eval rows == tanh(candidate mean); training rows are base-policy samples (|a - candidate mean| {dc:.3f})"

    def test_resume_restores_state(self):
        lr = self.learner()
        self.run(lr.alg, 3)
        lr.n_episodes = 3
        path = lr.save()
        a, h, g = sd(lr.alg._os_actor), [sd(x) for x in lr.alg._os_heads], lr.alg._os_store["g"].clone()
        lr2 = Learner(lr.root, self.cfg(), os.path.join(lr.root, "logs2"), device=base.DEV, utd=1.0)
        lr2.resume(path)
        assert same(a, sd(lr2.alg._os_actor)) and all(same(x, sd(y)) for x, y in zip(h, lr2.alg._os_heads))
        g2 = lr2.alg._os_store["g"].cpu()  # the harness re-ingests every episode on resume (training does not)
        assert torch.equal(g.cpu(), g2[: len(g)]) and torch.equal(g.cpu(), g2[len(g):])
        assert same(sd(lr2.alg.actor), {k: v.cpu() for k, v in self.ck["actor_state_dict"].items()})
        return "resume restores the candidate actor, all heads, the MC store; the base actor is still the init"

    def test_requires_frozen_plumbing(self):
        try:
            self.learner(**{"algorithm.actor_encoder": "shared"})
        except AssertionError as e:
            return f"rejected without the frozen plumbing: {str(e)[:60]}..."
        raise AssertionError("onestep with a shared encoder should be rejected")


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
