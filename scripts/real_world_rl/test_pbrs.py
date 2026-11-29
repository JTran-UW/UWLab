# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for potential-based shaping with the frozen source critic (agent.algorithm.pbrs_coef) on FlashSACRGB.

    python test_pbrs.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402  (sets the deterministic CUDA flags)

import torch  # noqa: E402

from learner import Learner  # noqa: E402

PBRS = {"algorithm.pbrs_coef": 1.0}


def same(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="pbrs_test_")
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

    @staticmethod
    def phi_ref(alg, obs, next_obs):
        """Independent Phi: frozen source encoder -> tanh(source actor mean) -> mean over source critics (training BN)."""
        src = alg._backup_src
        with torch.no_grad():
            both = torch.cat([obs, next_obs], dim=0)
            feat = src["encoder"](both[alg.image_group].float(), both[alg.state_group].float())
            mu, _ = src["actor"].get_mean_and_std(feat, training=False)
            qs, _ = src["critic"](feat, torch.tanh(mu), True)
        return qs.mean(0).chunk(2)

    def spy(self, alg):
        rec = {}
        sample, crit = alg._sample_batch, alg._update_critic_rgb

        def s(*a, **k):
            rec["batch"] = sample(*a, **k)
            return rec["batch"]

        def c(online_all, target_all, next_feat, actions, rewards, terminated, gamma_n, *a, **k):
            rec.setdefault("rewards", rewards.clone())
            rec.setdefault("terminated", terminated.clone())
            rec.setdefault("gamma_n", gamma_n)
            return crit(online_all, target_all, next_feat, actions, rewards, terminated, gamma_n, *a, **k)

        alg._sample_batch, alg._update_critic_rgb = s, c
        return rec

    # ---------------------------------------------------------------------------------------------------------------
    def test_default_is_off(self):
        lr = self.learner()
        alg = lr.alg
        rec = self.spy(alg)
        alg.update()
        raw = rec["batch"]["reward"].to(alg.device)
        assert alg._backup_src is None and torch.equal(rec["rewards"], raw) and "backup_source" not in alg.save()
        return "pbrs_coef=0: critic sees the raw batch rewards, nothing frozen, no backup_source in checkpoints"

    def test_shaped_rewards_match_formula(self):
        lr = self.learner(**PBRS)
        alg = lr.alg
        lr.train()  # freezes the source at the first update
        rec = self.spy(alg)
        alg.update()
        b = rec["batch"]
        obs, nobs = b["observation"].to(alg.device), b["next_observation"].to(alg.device)
        phi, phi_n = self.phi_ref(alg, obs, nobs)
        term = b["terminated"].to(alg.device)
        g = alg.gamma ** alg.n_steps
        want = b["reward"].to(alg.device) + g * (1.0 - term) * phi_n - phi
        err = float((rec["rewards"] - want).abs().max())
        assert abs(rec["gamma_n"] - g) < 1e-12 and err < 1e-4, (err, rec["gamma_n"], g)
        shaping = rec["rewards"] - b["reward"].to(alg.device)
        n_exp = alg.num_expert
        return (f"batch {len(want)} ({n_exp} expert rows): critic reward == r + gamma^{alg.n_steps} (1-term) Phi(s') - "
                f"Phi(s) (max |diff| {err:.1e}); Phi mean {float(phi.mean()):.3f}, shaping mean {float(shaping.mean()):+.3f}, "
                f"expert rows shaped too (mean {float(shaping[-n_exp:].mean()):+.3f})")

    def test_terminal_mask(self):
        lr = self.learner(**PBRS)
        alg = lr.alg
        lr.train()
        b = alg._sample_batch()
        obs, nobs = b["observation"].to(alg.device), b["next_observation"].to(alg.device)
        with torch.no_grad():
            feat, nfeat = alg._encode(torch.cat([obs, nobs]), alg._backup_src["encoder"]).chunk(2)
        n = feat.shape[0]
        term = (torch.arange(n, device=alg.device) % 2).float()
        f = alg._pbrs_shaping(feat, nfeat, term, 0.97)
        phi, phi_n = alg._pbrs_phi(feat, nfeat)
        ok_t = torch.allclose(f[term == 1], -phi[term == 1], atol=1e-6)
        ok_c = torch.allclose(f[term == 0], 0.97 * phi_n[term == 0] - phi[term == 0], atol=1e-6)
        assert ok_t and ok_c
        return "terminated rows: F == -Phi(s) (no Phi(s')); other rows (incl. truncations): gamma^n Phi(s') - Phi(s)"

    def test_phi_frozen_while_critic_trains(self):
        lr = self.learner(**PBRS)
        alg = lr.alg
        lr.train()
        b = alg._sample_batch()
        obs, nobs = b["observation"].to(alg.device), b["next_observation"].to(alg.device)
        phi0, _ = self.phi_ref(alg, obs, nobs)
        crit0 = {k: v.clone() for k, v in alg.critic.critic.state_dict().items()}
        stats0 = {k: v.clone() for k, v in alg._backup_src["critic"].state_dict().items()}
        for _ in range(30):
            alg.update()
        phi1, _ = self.phi_ref(alg, obs, nobs)
        moved = not same(alg.critic.critic.state_dict(), crit0)
        assert torch.equal(phi0, phi1) and moved and same(alg._backup_src["critic"].state_dict(), stats0)
        assert same(alg._backup_src["critic"].state_dict(), self.init_critic())
        return (f"after {alg.update_step} updates the live critic moved, Phi is bit-identical and the source critic "
                f"(incl. BN running stats) == the init checkpoint")

    def test_actor_kl_zero_at_init_and_off_by_default(self):
        lr = self.learner()
        assert lr.alg.actor_reg is None
        lr = self.learner(**{"algorithm.actor_kl_coef": 1.0})
        alg = lr.alg
        out = alg.update()
        kl = out["actor_kl_src"] * alg.actor_update_period  # stat summed on actor steps, averaged over all updates
        assert alg.actor_reg is not None and abs(kl) < 0.1, kl
        return f"default: no actor regularizer; coef 1: KL(pi || pi_src) at init {kl:+.4f} (pi == pi_src)"

    def test_actor_kl_pulls_back_to_source(self):
        """Flat toy critic (no Q gradient): an actor whose mean was pushed off returns toward pi_src only with the KL."""
        res = {}
        for coef in (0.0, 3.0):
            lr = self.learner(**{"algorithm.actor_kl_coef": coef, "algorithm.actor_learning_rate": 1e-3,
                                 "algorithm.critic_backup": "frozen_hard" if coef == 0 else "learned"})
            alg = lr.alg
            alg.update()  # freezes the source
            b = alg._sample_batch()
            obs = b["observation"].to(alg.device)
            with torch.no_grad():
                feat = alg._encode(obs, alg.encoder)
                alg.actor.predictor.mean_bias.add_(0.5)
                n = feat.shape[0]
                m0 = alg.actor.get_mean_and_std(torch.cat([feat, feat]), training=True)[0][:n]
                for mm in alg._backup_src["actor"].modules():  # as frozen by freeze_backup_source
                    if hasattr(mm, "running_mean") and hasattr(mm, "momentum"):
                        mm.momentum = 0.0
                src_feat = alg._encode(obs, alg._backup_src["encoder"])
                src_mu = alg._backup_src["actor"].get_mean_and_std(src_feat, training=True)[0]
            alg._critic_eval = lambda o, a, training: (torch.zeros(2, a.shape[0], device=a.device), {})
            if coef > 0:
                alg._src_actor_feat = alg._encode(obs, alg._backup_src["encoder"]).detach()
            for _ in range(60):
                alg._update_actor(feat, feat, feat, b["action"].to(alg.device))
            with torch.no_grad():
                m1 = alg.actor.get_mean_and_std(torch.cat([feat, feat]), training=True)[0][:n]
            res[coef] = (float((m0 - src_mu).abs().mean()), float((m1 - src_mu).abs().mean()))
        assert res[3.0][1] < 0.25 * res[3.0][0] and res[3.0][1] < 0.5 * res[0.0][1], res
        return (f"|mu - mu_src| after 60 steps: KL coef 3: {res[3.0][0]:.3f} -> {res[3.0][1]:.3f}; "
                f"coef 0 (control): {res[0.0][0]:.3f} -> {res[0.0][1]:.3f}")

    def test_resume_keeps_original_phi(self):
        lr = self.learner(**PBRS)
        lr.train()
        path = lr.save()
        lr2 = Learner(lr.root, base.recipe_cfg(self.args.agent_yaml, self.expert, **PBRS), os.path.join(lr.root, "logs2"),
                      device=base.DEV, utd=1.0)
        lr2.resume(path)
        src = lr2.alg._backup_src
        assert src is not None and same(src["critic"].state_dict(), self.init_critic())
        assert same(src["encoder"].state_dict(), self.ck["encoder_state_dict"])
        assert same(src["actor"].state_dict(), self.ck["actor_state_dict"])
        return "resume from a shaped finetune checkpoint: Phi's encoder / actor / critic == the original init checkpoint"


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
