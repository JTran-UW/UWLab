# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the AWAC variants on FlashSACRGB: reference-policy advantages (awac_ref_period) and a slow-EMA baseline
critic (awac_v_ema).

    python test_awac_variants.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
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

from learner import Learner  # noqa: E402

AWAC = {"algorithm.actor_update": "awac", "algorithm.awac_lambda": 0.1, "algorithm.awac_online_only": True,
        "algorithm.actor_bn": "frozen", "algorithm.actor_encoder": "frozen", "algorithm.critic_bn": "frozen",
        "algorithm.actor_learning_rate": 1e-3}


def sd(m):
    return {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}


def same(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="awac_var_test_")
        self.expert = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))
        self.ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    def cfg(self, **extra):
        return base.recipe_cfg(self.args.agent_yaml, self.expert, **{"algorithm.replay_buffer_size": 4096, **AWAC, **extra})

    def learner(self, n_eps=3, **extra):
        root = tempfile.mkdtemp(dir=self.tmp)
        g = base.np.random.default_rng(0)
        for i, (T, r) in enumerate(base.EPISODES[:n_eps]):
            base.write(root, i, base.synth_episode(g, T, r))
        torch.manual_seed(0)
        lr = Learner(root, self.cfg(**extra), os.path.join(root, "logs"), device=base.DEV, utd=1.0)
        lr.load_init(self.args.ckpt)
        for i in range(n_eps):
            lr.ingest(i, log=False)
        return lr

    # ---------------------------------------------------------------------------------------------------------------
    def test_ref_actor_fixed_between_refreshes(self):
        period = 12
        alg = self.learner(**{"algorithm.awac_ref_period": period}).alg
        init = {k: v.cpu() for k, v in self.ck["actor_state_dict"].items()}
        alg.update()
        assert same(sd(alg._ref_actor), init), "pi_ref must start as the loaded actor"
        for _ in range(period - 2):
            alg.update()
        moved = maxdiff(init, sd(alg.actor))
        assert same(sd(alg._ref_actor), init) and moved > 1e-4, moved  # actor learned, pi_ref did not
        while alg.update_step % period != 0:
            alg.update()
        live = sd(alg.actor)
        alg.update()  # refresh happens at the start of the update with update_step % period == 0
        assert same(sd(alg._ref_actor), live)
        return (f"pi_ref == loaded actor at start, unchanged for {period - 1} updates while the actor moved {moved:.4f}, "
                f"== the live actor right after the refresh at update {period}")

    def test_ref_actor_drives_critic_target_and_baseline(self):
        alg = self.learner(**{"algorithm.awac_ref_period": 1000}).alg
        assert alg.awac_baseline_actor is alg._ref_actor and getattr(alg, "awac_baseline_critic", None) is None
        calls = {"ref": 0, "live": 0}
        ref_fn, live_fn = alg._ref_actor.sample_action_logp, alg._actor_sample

        def ref(*a, **k):
            calls["ref"] += 1
            return ref_fn(*a, **k)

        def live(*a, **k):
            calls["live"] += 1
            return live_fn(*a, **k)

        alg._ref_actor.sample_action_logp, alg._actor_sample = ref, live
        alg.update()
        alg._ref_actor.sample_action_logp, alg._actor_sample = ref_fn, live_fn
        assert calls["ref"] >= 1 and calls["live"] == 0, calls
        # control: without awac_ref_period the live actor bootstraps
        alg2 = self.learner().alg
        assert alg2._ref_actor is None and getattr(alg2, "awac_baseline_actor", None) is None
        return f"critic bootstrap sampled from pi_ref ({calls['ref']} calls, live actor 0); default path uses the live actor"

    def test_ref_baseline_changes_advantages(self):
        """With pi_ref != pi the AWAC baseline (and hence the weights) differ from the live-policy baseline."""
        alg = self.learner(**{"algorithm.awac_ref_period": 10 ** 6}).alg
        for _ in range(10):
            alg.update()
        b = alg._sample_batch()
        with torch.no_grad():
            f = alg._encode(b["observation"].to(alg.device), alg.actor_encoder)
            m_ref, _ = alg._ref_actor.get_mean_and_std(f, training=False)
            m_live, _ = alg.actor.get_mean_and_std(f, training=False)
        d = float((m_ref - m_live).abs().mean())
        assert d > 1e-4, d
        return f"after 10 updates |mean_ref - mean_live| {d:.4f}: the baseline is pi_ref's, not the live policy's"

    def test_slow_critic_ema(self):
        res = {}
        for tau in (1.0, 0.01):
            alg = self.learner(**{"algorithm.awac_v_ema": tau}).alg
            assert alg.awac_baseline_critic is alg._slow_critic
            c0 = sd(alg.critic.critic)
            alg.update()
            for _ in range(15):
                alg.update()
            live, slow = sd(alg.critic.critic), sd(alg._slow_critic)
            res[tau] = (maxdiff(live, slow), maxdiff(c0, live))
        assert res[1.0][0] < 1e-6, res  # tau 1 tracks the live critic exactly
        assert res[0.01][0] > 0.5 * res[0.01][1] and res[0.01][1] > 1e-4, res  # tau 0.01 lags, stays near the start
        return (f"tau 1: |slow - live| {res[1.0][0]:.1e}; tau 0.01: |slow - live| {res[0.01][0]:.4f} vs live moved "
                f"{res[0.01][1]:.4f} (slow stays near the start)")

    def test_ref_encoder_with_trainable_actor_encoder(self):
        """actor_encoder=actor: pi_ref = (encoder, head) snapshot; both stay fixed between refreshes, both refresh together,
        and pi_ref's own features (not the live encoder's) feed the AWAC baseline and the critic bootstrap."""
        period = 10
        alg = self.learner(**{"algorithm.actor_encoder": "actor", "algorithm.awac_ref_period": period}).alg
        e0 = {k: v.cpu() for k, v in self.ck["encoder_state_dict"].items()}
        alg.update()
        assert alg._ref_encoder is not None and same(sd(alg._ref_encoder), e0)
        while alg.update_step < period - 2:  # spy on an actor-update step (actor_update_period 2) before the refresh
            alg.update()
        moved = maxdiff(e0, sd(alg.actor_encoder))
        assert same(sd(alg._ref_encoder), e0) and moved > 1e-5, moved
        rec = {}
        sample, base_fn, crit_fn = alg._sample_batch, alg._ref_actor.get_mean_and_std, alg._ref_actor.sample_action_logp
        alg._sample_batch = lambda *a, **k: rec.setdefault("batch", sample(*a, **k))
        alg._ref_actor.get_mean_and_std = lambda x, **k: (rec.setdefault("base_x", x.clone()), base_fn(x, **k))[1]
        alg._ref_actor.sample_action_logp = lambda x, **k: (rec.setdefault("crit_x", x.clone()), crit_fn(x, **k))[1]
        assert alg.update_step % alg.actor_update_period == 0
        alg.update()  # update_step == period - 2: actor step, no refresh yet
        alg._sample_batch, alg._ref_actor.get_mean_and_std, alg._ref_actor.sample_action_logp = sample, base_fn, crit_fn
        b = rec["batch"]
        with torch.no_grad():
            both = torch.cat([b["observation"], b["next_observation"]], dim=0).to(alg.device)
            rf, rn = alg._encode(both, alg._ref_encoder).chunk(2)
            lf, _ = alg._encode(both, alg.actor_encoder).chunk(2)
        assert torch.allclose(rec["base_x"], rf, atol=1e-5) and torch.allclose(rec["crit_x"], rn, atol=1e-5)
        dlive = float((lf - rf).abs().max())
        assert dlive > 1e-5, dlive
        alg.update()  # step period - 1
        live = (sd(alg.actor), sd(alg.actor_encoder))
        alg.update()  # update_step == period: refresh
        assert same(sd(alg._ref_actor), live[0]) and same(sd(alg._ref_encoder), live[1])
        return (f"pi_ref encoder fixed while the actor encoder moved {moved:.1e}; baseline + critic bootstrap use pi_ref's "
                f"features (live differ by {dlive:.1e}); head + encoder refresh together at update {period}")

    def test_resume_keeps_ref_encoder(self):
        extra = {"algorithm.actor_encoder": "actor", "algorithm.awac_ref_period": 10 ** 6}
        lr = self.learner(**extra)
        for _ in range(10):
            lr.alg.update()
        lr.n_episodes = 3
        path = lr.save()
        ref_e = sd(lr.alg._ref_encoder)
        lr2 = Learner(lr.root, self.cfg(**extra), os.path.join(lr.root, "logs2"), device=base.DEV, utd=1.0)
        lr2.resume(path)
        assert same(ref_e, sd(lr2.alg._ref_encoder)) and not same(ref_e, sd(lr2.alg.actor_encoder))
        return "resume restores pi_ref's encoder (distinct from the trained actor encoder)"

    def test_resume_keeps_ref_and_slow(self):
        extra = {"algorithm.awac_ref_period": 10 ** 6, "algorithm.awac_v_ema": 0.01}
        lr = self.learner(**extra)
        for _ in range(10):
            lr.alg.update()
        lr.n_episodes = 3
        path = lr.save()
        ref, slow = sd(lr.alg._ref_actor), sd(lr.alg._slow_critic)
        lr2 = Learner(lr.root, self.cfg(**extra), os.path.join(lr.root, "logs2"), device=base.DEV, utd=1.0)
        lr2.resume(path)
        assert same(ref, sd(lr2.alg._ref_actor)) and same(slow, sd(lr2.alg._slow_critic))
        assert lr2.alg._ref_ready and lr2.alg._slow_ready
        assert not same(ref, sd(lr2.alg.actor)), "pi_ref should differ from the learned actor here"
        return "resume restores pi_ref and the slow critic (no re-seeding from the live networks)"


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
