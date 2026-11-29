# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the frozen-source critic backup (agent.algorithm.critic_backup=frozen_soft|frozen_hard) on FlashSACRGB.

    python test_sgft_backup.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402  (sets the deterministic CUDA flags)

import torch  # noqa: E402

from learner import Learner  # noqa: E402

SOFT = {"algorithm.critic_backup": "frozen_soft"}
HARD = {"algorithm.critic_backup": "frozen_hard"}


def same(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="sgft_test_")
        self.expert = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))
        self.ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    def learner(self, n_eps=3, **extra):
        root = tempfile.mkdtemp(dir=self.tmp)
        g = base.np.random.default_rng(0)
        for i, (T, r) in enumerate(base.EPISODES[:n_eps]):
            base.write(root, i, base.synth_episode(g, T, r))
        torch.manual_seed(0)
        extra = {"algorithm.replay_buffer_size": 4096, **extra}
        lr = Learner(root, base.recipe_cfg(self.args.agent_yaml, self.expert, **extra), os.path.join(root, "logs"),
                     device=base.DEV, utd=1.0)
        lr.load_init(self.args.ckpt)
        for i in range(n_eps):
            lr.ingest(i, log=False)
        return lr

    def init_critic(self) -> dict:
        return {k[len("critic."):]: v for k, v in self.ck["critic_state_dict"].items() if k.startswith("critic.")}

    def spy(self, alg):
        """Capture the batch, the frozen next-state outputs and the td-target inputs of the next update."""
        rec = {}
        sample, frozen, td = alg._sample_batch, alg._frozen_next, alg._compute_td_target

        def s(*a, **k):
            rec["batch"] = sample(*a, **k)
            return rec["batch"]

        def f(feat, next_feat, actions_batch, **kw):
            out = frozen(feat, next_feat, actions_batch, **kw)
            rec["feat"], rec["next_feat"], rec["actions"] = feat.clone(), next_feat.clone(), actions_batch.clone()
            rec["frozen"] = tuple(x.clone() for x in out[:3])
            return out

        def t(*a):
            rec["td_args"] = tuple(x.clone() if torch.is_tensor(x) else x for x in a)
            rec["td_out"] = td(*a)
            return rec["td_out"]

        alg._sample_batch, alg._frozen_next, alg._compute_td_target = s, f, t
        return rec

    @staticmethod
    def frozen_q(alg, feat, next_feat, actions, next_actions):
        with torch.no_grad():
            qs, info = alg._backup_src["critic"](torch.cat([feat, next_feat]), torch.cat([actions, next_actions]), True)
        return qs.chunk(2, dim=1)[1], info["log_prob"].chunk(2, dim=1)[1]

    # ---------------------------------------------------------------------------------------------------------------
    def test_default_is_learned(self):
        lr = self.learner()
        lr.train()
        assert lr.alg.critic_backup == "learned" and lr.alg._backup_src is None
        assert "backup_source" not in lr.alg.save()
        return "default: critic_backup learned, nothing frozen, no backup_source in checkpoints"

    def test_source_is_init_and_stays_frozen(self):
        lr = self.learner(**SOFT)
        alg = lr.alg
        a0 = {k: v.clone() for k, v in alg.actor.state_dict().items()}
        lr.train()
        src = alg._backup_src
        assert src is not None
        ok = (same(src["encoder"].state_dict(), self.ck["encoder_state_dict"])
              and same(src["actor"].state_dict(), self.ck["actor_state_dict"])
              and same(src["critic"].state_dict(), self.init_critic()))
        alpha0 = float(self.ck["temperature_state_dict"]["log_temp"].exp())
        moved = not same(alg.actor.state_dict(), a0) and not same(alg.critic.critic.state_dict(), self.init_critic())
        assert ok and moved and abs(float(src["alpha"]) - alpha0) < 1e-7, (ok, moved, float(src["alpha"]), alpha0)
        n = alg.update_step
        return (f"after {n} updates: frozen encoder / actor / online critic == the init checkpoint, alpha_src == init "
                f"alpha {alpha0:.5f}; live actor and critic moved")

    def test_hard_target_matches_hand_computation(self):
        lr = self.learner(**HARD)
        alg = lr.alg
        lr.train()  # freezes the source and fills the buffer
        rec = self.spy(alg)
        alg.update()
        b = rec["batch"]
        src = alg._backup_src
        with torch.no_grad():
            both = torch.cat([b["observation"].to(alg.device), b["next_observation"].to(alg.device)], dim=0)
            feat, next_feat = alg._encode(both, src["encoder"]).chunk(2, dim=0)  # one pass, as in update()
            mean, _ = src["actor"].get_mean_and_std(next_feat, training=False)
        qs, lp = self.frozen_q(alg, feat, next_feat, b["action"].to(alg.device), torch.tanh(mean))
        want = alg._select_min_q(qs, lp)
        lp_used, ent_used = rec["td_args"][0], rec["td_args"][3]
        gamma_used = rec["td_args"][4]
        assert torch.allclose(rec["feat"], feat) and torch.allclose(rec["next_feat"], next_feat)
        assert torch.allclose(lp_used, want, atol=1e-6), float((lp_used - want).abs().max())
        assert torch.count_nonzero(ent_used) == 0 and abs(gamma_used - alg.gamma ** alg.n_steps) < 1e-12
        return (f"frozen_hard: td target uses the frozen encoder -> tanh(frozen actor mean) -> min-Q frozen critic "
                f"distribution (max |diff| {float((lp_used - want).abs().max()):.1e}), entropy term 0, gamma^n "
                f"{gamma_used:.4f}")

    def test_soft_target_uses_frozen_alpha_and_policy(self):
        lr = self.learner(**SOFT)
        alg = lr.alg
        lr.train()
        rec = self.spy(alg)
        alg.update()
        lp_used, ent_used = rec["td_args"][0], rec["td_args"][3]
        lp_f, ent_f, act = rec["frozen"]
        src = alg._backup_src
        with torch.no_grad():
            mean, std = src["actor"].get_mean_and_std(rec["next_feat"], training=False)
            raw = torch.atanh(act.clamp(-1 + 1e-6, 1 - 1e-6))
            logp = (torch.distributions.Normal(mean, std).log_prob(raw) - torch.log1p(-act.pow(2) + 1e-6)).sum(1)
        qs, lp = self.frozen_q(alg, rec["feat"], rec["next_feat"], rec["actions"], act)
        want_lp = alg._select_min_q(qs, lp)
        ok_rows = act.abs().amax(1) < 0.999
        want_ent = src["alpha"] * logp[ok_rows]
        err = (ent_used[ok_rows] - want_ent).abs().max()
        assert torch.equal(lp_used, lp_f) and torch.equal(ent_used, ent_f) and torch.allclose(lp_used, want_lp, atol=1e-6)
        assert float(err) < 1e-3 * max(1.0, float(want_ent.abs().max())), float(err)
        assert float(src["alpha"]) != float(alg.temperature()) or alg.update_step == 0
        return (f"frozen_soft: entropy term == alpha_src x log pi_src(a') for sampled a' (max |diff| {float(err):.1e}, "
                f"{int(ok_rows.sum())} unsaturated rows); distribution == frozen critic at a'; alpha_src "
                f"{float(src['alpha']):.5f} vs live {float(alg.temperature()):.5f}")

    def test_terminal_rows_are_the_return(self):
        lr = self.learner(n_eps=5, **SOFT)
        alg = lr.alg
        lr.train()
        rec, rows = self.spy(alg), 0
        for _ in range(40):
            alg.update()
            r, term = rec["td_args"][1], rec["td_args"][2]
            m = term.reshape(-1) > 0.5
            if m.any():
                bins = torch.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins, device=alg.device)
                mean_target = (rec["td_out"] * bins).sum(-1)
                assert torch.allclose(mean_target[m], r.reshape(-1)[m].clamp(alg.critic.min_v, alg.critic.max_v),
                                      atol=1e-5)
                rows += int(m.sum())
        assert rows > 0, "no terminated rows sampled"
        return f"{rows} terminated rows: target distribution mean == reward (no bootstrap)"

    def test_resume_restores_the_original_source(self):
        lr = self.learner(**SOFT)
        lr.train()
        path = lr.save()
        trained_actor = {k: v.clone() for k, v in lr.alg.actor.state_dict().items()}
        lr2 = Learner(lr.root, base.recipe_cfg(self.args.agent_yaml, self.expert, **SOFT), os.path.join(lr.root, "logs2"),
                      device=base.DEV, utd=1.0)
        lr2.resume(path)
        src = lr2.alg._backup_src
        assert src is not None and same(src["actor"].state_dict(), self.ck["actor_state_dict"])
        assert same(src["encoder"].state_dict(), self.ck["encoder_state_dict"]) and same(src["critic"].state_dict(),
                                                                                        self.init_critic())
        assert not same(src["actor"].state_dict(), trained_actor) and same(lr2.alg.actor.state_dict(), trained_actor)
        return "resume from a finetune checkpoint: frozen source == the original init weights, live actor == the trained one"

    def test_mean_reduce_is_the_mixture(self):
        lr = self.learner(**SOFT, **{"algorithm.critic_backup_reduce": "mean"})
        alg = lr.alg
        lr.train()
        rec = self.spy(alg)
        alg.update()
        lp_f, _, act = rec["frozen"]
        _, lp = self.frozen_q(alg, rec["feat"], rec["next_feat"], rec["actions"], act)
        want = lp.exp().mean(0)
        assert torch.allclose(lp_f.exp(), want, atol=1e-6) and torch.allclose(lp_f.exp().sum(-1), torch.ones_like(want[:, 0]))
        return "critic_backup_reduce=mean: frozen distribution == average of the two source critics' distributions"

    def test_frozen_critic_matches_live_at_init(self):
        """At the first update the frozen critic (training-mode BN, momentum 0) equals the live online critic on the same
        (s, a), (s', a') batch, and its running statistics stay untouched; eval-mode BN would not (reported)."""
        lr = self.learner(**HARD)
        alg = lr.alg
        alg.freeze_backup_source()
        b = alg._sample_batch()
        with torch.no_grad():
            feat = alg._encode(b["observation"].to(alg.device), alg.encoder)
            next_feat = alg._encode(b["next_observation"].to(alg.device), alg.encoder)
            mean, _ = alg.actor.get_mean_and_std(next_feat, training=False)
            act, nact = b["action"].to(alg.device), torch.tanh(mean)
            buf0 = {k: v.clone() for k, v in alg._backup_src["critic"].state_dict().items()}
            q_f, _ = self.frozen_q(alg, feat, next_feat, act, nact)
            q_live, _ = alg.critic.critic(torch.cat([feat, next_feat]), torch.cat([act, nact]), True)
            q_live = q_live.chunk(2, dim=1)[1]
            q_eval, _ = alg._backup_src["critic"](next_feat, nact, False)
        assert torch.allclose(q_f, q_live, atol=1e-5), float((q_f - q_live).abs().max())
        assert same(buf0, alg._backup_src["critic"].state_dict()), "frozen running statistics changed"
        gap = (q_eval.min(0).values - q_f.min(0).values).abs()
        return (f"frozen V == live online critic at init (max |diff| {float((q_f - q_live).abs().max()):.1e}), running "
                f"stats unchanged; eval-mode BN would be off by {float(gap.mean()):.2f} on average (V range "
                f"{float(q_f.min(0).values.min()):.2f}..{float(q_f.min(0).values.max()):.2f})")


    # -- mix / anchor / trust ---------------------------------------------------------------------------------------
    def _one_update(self, **extra):
        lr = self.learner(**extra)
        lr.train()
        torch.manual_seed(123)
        lr.alg.update()
        return lr.alg

    def test_mix_w1_is_frozen_soft(self):
        a = self._one_update(**SOFT)
        b = self._one_update(**{"algorithm.critic_backup": "mix", "algorithm.backup_mix_w0": 1.0})
        assert same(a.critic.critic.state_dict(), b.critic.critic.state_dict())
        return "mix with w = 1 gives bit-identical critic weights to frozen_soft"

    def test_mix_target_is_the_weighted_mixture(self):
        out = []
        for w0 in (0.0, 0.3, 1.0):
            lr = self.learner(**{"algorithm.critic_backup": "mix", "algorithm.backup_mix_w0": w0})
            lr.train()
            alg, calls = lr.alg, []
            td = alg._compute_td_target

            def rec(*a):
                calls.append(td(*a))
                return calls[-1]

            alg._compute_td_target = rec
            alg.update()
            learned, frozen = calls[-2], calls[-1]
            want = w0 * frozen + (1 - w0) * learned
            err = float((alg._last_td_target - want).abs().max())
            assert err < 1e-6 and (w0 in (0.0, 1.0) or float((learned - frozen).abs().max()) > 1e-3), (w0, err)
            out.append(f"w={w0}: |target - mixture| {err:.1e}")
        return "mix target == w T(frozen) + (1 - w) T(learned): " + ", ".join(out)

    def test_anchor_zero_is_noop_and_positive_pulls(self):
        lr = self.learner(**{"algorithm.anchor_coef": 50.0})
        lr.train()
        losses = lr.alg.update()
        assert lr.alg._backup_src is not None and "anchor_lambda" in losses and "anchor_ce" in losses, losses.keys()
        lr0 = self.learner(**{"algorithm.anchor_coef": 0.0})
        lr0.train()
        assert lr0.alg._backup_src is None and "anchor_lambda" not in lr0.alg.update()
        lr0, lr1 = self.learner(), self.learner(**{"algorithm.anchor_coef": 50.0})
        ce = {}
        for name, lr in (("none", lr0), ("anchor", lr1)):
            lr.train()
            if lr.alg._backup_src is None:
                lr.alg.freeze_backup_source()
            for _ in range(60):
                lr.alg.update()
            alg = lr.alg
            b = alg._sample_batch()
            with torch.no_grad():
                both = torch.cat([b["observation"].to(alg.device), b["next_observation"].to(alg.device)], dim=0)
                f = alg._encode(both, alg.encoder)
                fs = alg._encode(both, alg._backup_src["encoder"]).chunk(2, dim=0)
                _, _, _, src = alg._frozen_next(*fs, b["action"].to(alg.device), with_sa=True)
                act_all = torch.cat([b["action"].to(alg.device), b["action"].to(alg.device)])
                _, info = alg.critic.evaluate(f, act_all, training=True)
                live = info["log_prob"].chunk(2, dim=1)[0]
                ce[name] = float(-(src.exp().unsqueeze(0) * live).sum(-1).mean())
        assert ce["anchor"] < ce["none"], ce
        return f"anchor coef 50: CE(source || live) after 60 updates {ce['anchor']:.3f} vs {ce['none']:.3f} without"

    def test_trust_proxies(self):
        out = []
        for proxy in ("entropy", "action_var"):
            alg = self._one_update(**{"algorithm.critic_backup": "mix", "algorithm.trust_proxy": proxy})
            b = alg._sample_batch()
            with torch.no_grad():
                both = torch.cat([b["observation"].to(alg.device), b["next_observation"].to(alg.device)], dim=0)
                fs = alg._encode(both, alg._backup_src["encoder"]).chunk(2, dim=0)
                lp, _, _ = alg._frozen_next(*fs, b["action"].to(alg.device))
                w = alg._trust(fs[1], lp)
            assert w.shape == (fs[1].shape[0],) and torch.isfinite(w).all() and w.min() >= 0 and w.max() <= 1
            out.append(f"{proxy}: w in [{float(w.min()):.2f}, {float(w.max()):.2f}] mean {float(w.mean()):.2f}")
        alg.update_step = 50
        assert abs(alg._schedule((1.0, 0.0, 100)) - 0.5) < 1e-9 and alg._schedule((0.3, 0.0, 0)) == 0.3
        return "; ".join(out) + "; schedule linear"


    def test_mix_guard(self):
        lr = self.learner(**{"algorithm.critic_backup": "mix", "algorithm.backup_mix_w0": 0.0,
                             "algorithm.backup_mix_guard_margin": 1e-6})
        lr.train()
        alg, calls = lr.alg, []
        td = alg._compute_td_target

        def rec(*a):
            calls.append(td(*a))
            return calls[-1]

        alg._compute_td_target = rec
        losses = alg.update()
        learned, frozen = calls[-2], calls[-1]
        bins = torch.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins, device=frozen.device)
        gap = float(((frozen - learned) * bins).sum(-1).mean())
        want = frozen if gap > 0 else learned
        err = float((alg._last_td_target - want).abs().max())
        assert err < 1e-6 and "backup_gap" in losses, (gap, err)
        return f"guard (margin 1e-6, schedule w 0): gap {gap:+.3f} -> target == {'frozen' if gap > 0 else 'learned'} (|diff| {err:.1e})"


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
        gc.collect()
        torch.cuda.empty_cache()
    print(f"{len(names) - fails}/{len(names)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
