# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the on-policy Q-Prop update (agent.algorithm.onpolicy=true) on the real vision FlashSAC networks.

Transitions are driven through FlashSACRGB.act() / process_env_step() exactly as the runner does; every check recomputes
the expected quantity independently of the implementation.

    python test_onpolicy.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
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
from tensordict import TensorDict  # noqa: E402

from learner import Learner  # noqa: E402
from test_qprop_math import ref_lambda_return  # noqa: E402
from uwlab_rl.flashsac import qprop  # noqa: E402

torch.set_default_dtype(torch.float32)
# (T, end): "term" = termination, "trunc" = time-out, "open" = still running at the chunk end
CHUNK = [(37, "term"), (60, "trunc"), (30, "open")]


def flat(params) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="onpolicy_test_")
        path = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))
        d = torch.load(path, weights_only=False)
        d["metadata"]["n_step"] = 1
        torch.save(d, path)
        self.expert = path
        self.ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    def learner(self, **extra):
        root = tempfile.mkdtemp(dir=self.tmp)
        torch.manual_seed(0)
        cfg = {"algorithm.onpolicy": True, "algorithm.n_steps": 1, "algorithm.replay_buffer_size": 4096, **extra}
        lr = Learner(root, base.recipe_cfg(self.args.agent_yaml, self.expert, **cfg), os.path.join(root, "logs"),
                     device=base.DEV, utd=1.0)
        lr.load_init(self.args.ckpt)
        return lr

    def drive(self, alg, chunk=CHUNK, seed=0):
        """Run act() / process_env_step() like the runner; returns the per-step log for independent recomputation."""
        g = torch.Generator().manual_seed(seed)
        dev = alg.device
        log = []

        def obs():
            return TensorDict({alg.image_group: torch.randint(0, 256, (1, *base.IMG), generator=g).float(),
                               alg.state_group: torch.randn(1, base.ST, generator=g)}, batch_size=[1]).to(dev)

        o = obs()
        for T, kind in chunk:
            for t in range(T):
                a = alg.act(o)
                last = t == T - 1
                nxt = obs()
                r = torch.tensor([float(torch.rand((), generator=g) < 0.3) * 0.1], device=dev)
                done = torch.tensor([float(last and kind != "open")], device=dev)
                extras = {"time_outs": torch.tensor([float(last and kind == "trunc")], device=dev)}
                if last and kind == "trunc":
                    extras["time_outs_obs"] = nxt
                    reset = obs()
                else:
                    reset = nxt
                log.append({"obs": o, "a": a.clone(), "r": float(r), "next_obs": nxt,
                            "term": float(last and kind == "term"), "end": float(last and kind != "term")})
                alg.process_env_step(reset if (last and kind == "trunc") else nxt, r, done, extras)
                o = reset if (last and kind != "open") else nxt
        log[-1]["end"] = 1.0  # the chunk end is a bootstrap cut
        return log

    # -------------------------------------------------------------------------------------------------------------
    def test_act_records_exact_policy_samples(self):
        alg = self.learner().alg
        log = self.drive(alg, [(40, "open")])
        steps = alg._op_steps
        assert len(steps) == 40
        z = []
        worst_a = worst_lp = 0.0
        for s, entry in zip(steps, log):
            feat = alg._encode(entry["obs"], alg.encoder)
            mean, std = alg.actor.get_mean_and_std(feat, training=False)
            u = s["u"].to(alg.device)
            worst_a = max(worst_a, float((torch.tanh(u) - entry["a"]).abs().max()))
            lp = torch.distributions.Normal(mean, std).log_prob(u).sum(-1)
            worst_lp = max(worst_lp, float((lp.cpu() - s["logp"]).abs().max()))
            z.append(((u - mean) / std).reshape(-1))
        repeats = sum(bool(torch.allclose(z[i], z[i + 1])) for i in range(len(z) - 1))
        assert worst_a < 1e-6 and worst_lp < 1e-4 and repeats == 0, (worst_a, worst_lp, repeats)
        return (f"40 steps: returned action == tanh(stored u) (max {worst_a:.1e}), stored log pi == recomputed "
                f"(max {worst_lp:.1e}), 0/39 repeated noise draws (SAC's zeta noise repeats)")

    def test_first_gradient_matches_independent_recomputation(self):
        """The first actor step's gradient == hand-built REINFORCE + Q-Prop gradient on the recorded batch."""
        lr = self.learner(**{"algorithm.onpolicy_epochs": 1, "algorithm.onpolicy_eta": "full",
                             "algorithm.onpolicy_critic_steps": 0, "algorithm.onpolicy_lambda": 0.9})
        alg = lr.alg
        log = self.drive(alg)
        alg.freeze_backup_source()
        src = alg._backup_src
        dev, gamma, lam = alg.device, alg.gamma, 0.9
        obs = torch.cat([e["obs"] for e in log])
        nobs = torch.cat([e["next_obs"] for e in log])
        u = torch.stack([s["u"] for s in alg._op_steps]).reshape(len(log), -1).to(dev)
        logp_old = torch.stack([s["logp"] for s in alg._op_steps]).reshape(-1).to(dev)
        with torch.no_grad():
            feat, nfeat = alg._encode(obs, alg.encoder), alg._encode(nobs, alg.encoder)
            mu_s, _ = alg.actor.get_mean_and_std(feat, training=False)
            mu_n, _ = alg.actor.get_mean_and_std(nfeat, training=False)
            v_s = alg.critic.critic(feat, torch.tanh(mu_s), False)[0].mean(0)
            v_n = alg.critic.critic(nfeat, torch.tanh(mu_n), False)[0].mean(0)
        r = [e["r"] for e in log]
        term = [e["term"] for e in log]
        end = [e["end"] for e in log]
        G = torch.tensor([ref_lambda_return(r, v_n.tolist(), term, end, lam, gamma, t) for t in range(len(log))],
                         device=dev)
        adv = G - v_s
        mu_req = mu_s.clone().requires_grad_(True)
        q = src["critic"](alg._encode(obs, src["encoder"]).detach(), torch.tanh(mu_req), False)[0].mean(0)
        (gq,) = torch.autograd.grad(q.sum(), mu_req)
        cv = (gq * (u - mu_s)).sum(-1)
        sig = adv - cv
        sc = sig.std()
        mean, std = alg.actor.get_mean_and_std(feat, training=False)
        logp = torch.distributions.Normal(mean, std).log_prob(u).sum(-1)
        # the first step's ratio pi/pi_old is 1 up to float32 batch-size numerics (see test_ratio_one_then_kl)
        ratio = (logp - logp_old).exp()
        surrogate = -((ratio * (sig - sig.mean()) / sc).mean() + ((gq * mean).sum(-1) / sc).mean())
        params = list(alg.actor.parameters())
        want = flat([g_ if g_ is not None else torch.zeros_like(p_) for g_, p_ in
                     zip(torch.autograd.grad(surrogate, params, allow_unused=True), params)])
        got = {}
        step = alg.actor_optimizer.step

        def spy(*a, **k):
            if "g" not in got:
                got["g"] = flat([p.grad if p.grad is not None else torch.zeros_like(p) for p in alg.actor.parameters()])
            return step(*a, **k)

        alg.actor_optimizer.step = spy
        losses = alg.update()
        rel = float((got["g"] - want).norm() / want.norm())
        cos = float(torch.nn.functional.cosine_similarity(got["g"], want, dim=0))
        assert rel < 1e-4, (rel, cos)
        return (f"{len(log)}-step chunk (termination @37, time-out @97, open @127): |g - g_ref| / |g_ref| {rel:.1e} "
                f"(cos {cos:.6f}); corr(A_hat, A_bar) {losses['op_corr']:+.3f}, Var(l)/Var(A_hat) {losses['op_var_ratio']:.3f}")

    def test_returns_wiring(self):
        """lambda_returns sees the recorded rewards, terminations and cuts (time-out + chunk end) in order."""
        lr = self.learner(**{"algorithm.onpolicy_eta": "none", "algorithm.onpolicy_critic_steps": 0,
                             "algorithm.onpolicy_epochs": 1})
        alg = lr.alg
        log = self.drive(alg)
        seen = {}
        orig = qprop.lambda_returns

        def spy(reward, v_next, terminated, end, lam, gamma):
            seen.setdefault("args", (reward.clone(), terminated.clone(), end.clone(), lam, gamma))
            return orig(reward, v_next, terminated, end, lam, gamma)

        qprop.lambda_returns = spy
        try:
            alg.update()
        finally:
            qprop.lambda_returns = orig
        reward, terminated, end, lam, gamma = seen["args"]
        want_r = torch.tensor([e["r"] for e in log])
        want_t = torch.tensor([e["term"] for e in log])
        want_e = torch.tensor([e["end"] for e in log])
        assert torch.equal(reward.reshape(-1).cpu(), want_r) and torch.equal(terminated.reshape(-1).cpu(), want_t)
        assert torch.equal(end.reshape(-1).cpu(), want_e), (end.reshape(-1).nonzero().tolist(), want_e.nonzero().tolist())
        assert lam == 1.0 and abs(gamma - 0.99) < 1e-12
        return (f"rewards / terminations (t={int(want_t.nonzero()[0])}) / cuts (t={want_e.nonzero().reshape(-1).tolist()}) "
                f"match the driven episodes; lambda {lam}, gamma {gamma}")

    def test_init_from_sim_and_frozen_source(self):
        lr = self.learner(**{"algorithm.onpolicy_critic_steps": 8, "algorithm.onpolicy_epochs": 2})
        alg = lr.alg
        ck_actor = {k: v for k, v in self.ck["actor_state_dict"].items()}
        ck_critic = {k[len("critic."):]: v for k, v in self.ck["critic_state_dict"].items() if k.startswith("critic.")}
        same = lambda sd, ref: all(torch.equal(sd[k].cpu(), ref[k].cpu()) for k in ref)  # noqa: E731
        assert same(alg.actor.state_dict(), ck_actor) and same(alg.critic.critic.state_dict(), ck_critic)
        t0 = alg.temperature.log_temp.detach().clone()
        self.drive(alg)
        alg.update()
        src = alg._backup_src
        assert same(src["critic"].state_dict(), ck_critic) and same(src["actor"].state_dict(), ck_actor), "source drifted"
        assert not same(alg.critic.critic.state_dict(), ck_critic) and not same(alg.actor.state_dict(), ck_actor)
        assert torch.equal(t0, alg.temperature.log_temp)
        return ("pi_online / Q_online start == checkpoint; after an update Q_sim (frozen source) still == checkpoint, "
                "pi_online and Q_online moved, temperature untouched")

    def test_cv_gradient_matches_finite_difference(self):
        alg = self.learner().alg
        log = self.drive(alg, [(8, "open")])
        alg.freeze_backup_source()
        src = alg._backup_src
        obs = torch.cat([e["obs"] for e in log])
        with torch.no_grad():
            sf = alg._encode(obs, src["encoder"])
            mu, _ = alg.actor.get_mean_and_std(alg._encode(obs, alg.encoder), training=False)
        mu_req = mu.clone().requires_grad_(True)
        q = alg._op_critic(src["critic"], sf, torch.tanh(mu_req))
        (g,) = torch.autograd.grad(q.sum(), mu_req)
        h = 1e-2
        fd = torch.zeros_like(mu)
        with torch.no_grad():
            for i in range(mu.shape[1]):
                e = torch.zeros_like(mu)
                e[:, i] = h
                fd[:, i] = (alg._op_critic(src["critic"], sf, torch.tanh(mu + e))
                            - alg._op_critic(src["critic"], sf, torch.tanh(mu - e))) / (2 * h)
        rel = float((g - fd).norm() / fd.norm())
        assert rel < 2e-2, rel
        return f"dQ_sim/du at u=mu (autograd through tanh + critic, running BN) == central differences (rel err {rel:.1e})"

    def test_batch_bn_mode(self):
        """onpolicy_bn=batch: the CV gradient backpropagates, the update runs, BN running stats are left untouched."""
        lr = self.learner(**{"algorithm.onpolicy_bn": "batch", "algorithm.onpolicy_eta": "full",
                             "algorithm.onpolicy_critic_steps": 0, "algorithm.onpolicy_epochs": 1})
        alg = lr.alg
        self.drive(alg)
        alg.freeze_backup_source()
        live = {n: b.clone() for n, b in alg.critic.critic.named_buffers()}
        src = {n: b.clone() for n, b in alg._backup_src["critic"].named_buffers()}
        losses = alg.update()
        same = lambda m, ref: all(torch.equal(b, ref[n]) for n, b in m.named_buffers())  # noqa: E731
        assert same(alg.critic.critic, live) and same(alg._backup_src["critic"], src)
        assert losses["op_cv_std"] > 0
        return f"batch-statistics V and Q_sim gradient run; all critic buffers unchanged; Abar std {losses['op_cv_std']:.4f}"

    def test_critic_targets(self):
        lr = self.learner(**{"algorithm.onpolicy_epochs": 1, "algorithm.onpolicy_critic_steps": 32,
                             "algorithm.onpolicy_critic_expert": 16, "algorithm.onpolicy_critic_lambda": 0.8})
        alg = lr.alg
        log = self.drive(alg)
        B = len(log)
        with torch.no_grad():
            obs, nobs = torch.cat([e["obs"] for e in log]), torch.cat([e["next_obs"] for e in log])
            feat, nfeat = alg._encode(obs, alg.encoder), alg._encode(nobs, alg.encoder)
            v_n = alg.critic.critic(nfeat, torch.tanh(alg.actor.get_mean_and_std(nfeat, training=False)[0]), False)[0].mean(0)
        r, term, end = [e["r"] for e in log], [e["term"] for e in log], [e["end"] for e in log]
        G_c = torch.tensor([ref_lambda_return(r, v_n.tolist(), term, end, 0.8, alg.gamma, t) for t in range(B)])
        want = qprop.two_hot(G_c, alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins)
        firsts = {}
        orig = alg._update_critic_rgb

        def spy(online_all, *a, **k):
            out = orig(online_all, *a, **k)
            firsts.setdefault("tgt", alg._last_td_target.detach().clone())
            return out

        alg._update_critic_rgb = spy
        alg.update()
        tgt = firsts["tgt"].cpu()
        assert tgt.shape[0] == B + 16
        err = float((tgt[:B] - want).abs().max())
        bins = torch.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins)
        ex_spread = float(((tgt[B:] > 1e-6).sum(-1)).float().mean())
        assert err < 1e-4, err
        assert ex_spread > 2.5, "expert rows should carry a distributional TD target, not a two-hot"
        ev = float((tgt[:B] * bins).sum(-1).sub(G_c.clamp(alg.critic.min_v, alg.critic.max_v)).abs().max())
        return (f"batch rows: target == two-hot(G_lambda=0.8) (max {err:.1e}; E[target] == G to {ev:.1e}); 16 expert rows: "
                f"TD distribution ({ex_spread:.0f} nonzero bins avg)")

    def test_critic_fits_batch_returns(self):
        lr = self.learner(**{"algorithm.onpolicy_epochs": 1, "algorithm.onpolicy_critic_steps": 64})
        alg = lr.alg
        self.drive(alg)
        losses = []
        orig = alg._update_critic_rgb
        alg._update_critic_rgb = lambda *a, **k: losses.append(float(orig(*a, **k))) or torch.tensor(losses[-1])
        alg.update()
        first, last = sum(losses[:4]) / 4, sum(losses[-4:]) / 4
        assert last < first, losses
        return f"pre-step CE on the batch's two-hot returns (training-mode loss): {first:.3f} -> {last:.3f} over 64 steps"

    def test_td_target_has_no_entropy_term(self):
        lr = self.learner(**{"algorithm.onpolicy_critic_target": "td"})
        alg = lr.alg
        self.drive(alg, [(20, "open")])
        alg._op_chunks, alg._op_steps = [alg._op_steps], []
        bt = alg._op_batch()
        both = torch.cat([bt["obs"], bt["next_obs"]])
        r, te = bt["reward"].reshape(-1), bt["terminated"].reshape(-1)
        acts = torch.tanh(bt["u"])
        outs = []
        alphas = []
        for log_temp in (float(alg.temperature.log_temp), 5.0):
            alphas.append(float(torch.exp(torch.tensor(log_temp))))
            with torch.no_grad():
                alg.temperature.log_temp.fill_(log_temp)
            snap = {k: v.clone() for k, v in alg.critic.state_dict().items()}
            enc = {k: v.clone() for k, v in alg.encoder.state_dict().items()}
            torch.manual_seed(11)
            online = alg._encode(both, alg.encoder)
            with torch.no_grad():
                target = alg._encode(both, alg.target_encoder)
            alg._update_critic_rgb(online, target, online.detach().chunk(2)[1], acts, r, te, alg.gamma)
            outs.append(alg._last_td_target.clone())
            alg.critic.load_state_dict(snap)
            alg.encoder.load_state_dict(enc)
        d = float((outs[0] - outs[1]).abs().max())
        alg.onpolicy = False
        torch.manual_seed(11)
        online = alg._encode(both, alg.encoder)
        with torch.no_grad():
            target = alg._encode(both, alg.target_encoder)
        alg._update_critic_rgb(online, target, online.detach().chunk(2)[1], acts, r, te, alg.gamma)
        d_sac = float((alg._last_td_target - outs[1]).abs().max())
        assert d < 1e-6 and d_sac > 1e-3, (d, d_sac)
        return (f"onpolicy TD target identical at alpha {alphas[0]:.2g} and {alphas[1]:.3g} (max diff {d:.1e}); "
                f"the SAC target at alpha {alphas[1]:.3g} differs by {d_sac:.2f} (control)")

    def _first_ratio(self, tf32: bool):
        torch.backends.cudnn.allow_tf32 = tf32
        try:
            lr = self.learner(**{"algorithm.onpolicy_eta": "none", "algorithm.onpolicy_epochs": 4,
                                 "algorithm.onpolicy_critic_steps": 0, "algorithm.actor_learning_rate": 1e-4})
            alg = lr.alg
            self.drive(alg)
            calls = []
            orig = qprop.policy_loss

            def spy(logp, logp_old, *a, **k):
                calls.append(float((logp - logp_old).abs().max()))
                return orig(logp, logp_old, *a, **k)

            qprop.policy_loss = spy
            try:
                losses = alg.update()
            finally:
                qprop.policy_loss = orig
            return calls, losses, float(alg.actor.last_action_std.median())
        finally:
            torch.backends.cudnn.allow_tf32 = True

    def test_ratio_one_then_kl(self):
        on, losses, sd = self._first_ratio(True)
        off, _, _ = self._first_ratio(False)
        assert off[0] < 1e-3 and on[0] < 5e-2 and on[-1] > 1e-2 and losses["op_kl"] > 0, (on, off)
        return (f"first step |log pi - log pi_old|: {off[0]:.1e} with cuDNN TF32 off, {on[0]:.1e} with TF32 on (default; "
                f"batch-1 rollout vs batched update convs, amplified by policy std ~{sd:.3f}: ratio within "
                f"{(2.718281828 ** on[0] - 1) * 100:.1f}% of 1); after {len(on) - 1} steps at lr 1e-4: {on[-1]:.2f}, mean KL "
                f"{losses['op_kl']:.2e}")

    def test_batch_window(self):
        lr = self.learner(**{"algorithm.onpolicy_batch_iters": 2, "algorithm.onpolicy_critic_steps": 1,
                             "algorithm.onpolicy_epochs": 1})
        alg = lr.alg
        sizes = []
        for i, T in enumerate((20, 30, 40)):
            self.drive(alg, [(T, "open")], seed=i)
            sizes.append(int(alg.update()["op_batch"]))
        bt = alg._op_batch()
        cuts = bt["end"].reshape(-1).nonzero().reshape(-1).tolist()
        assert sizes == [20, 50, 70] and cuts == [29, 69], (sizes, cuts)
        return f"batch_iters=2: batch sizes {sizes} (last two chunks), bootstrap cuts at {cuts} (each chunk end)"

    # -- AWR actor mode --------------------------------------------------------------------------------------------
    AWR = {"algorithm.onpolicy_actor": "awr", "algorithm.onpolicy_eta": "none", "algorithm.onpolicy_critic_steps": 0}

    def test_awr_loss_and_gae_match_independent_recomputation(self):
        lam, beta = 0.9, 0.7
        lr = self.learner(**self.AWR, **{"algorithm.onpolicy_epochs": 1, "algorithm.onpolicy_minibatches": 1,
                                         "algorithm.onpolicy_lambda": lam, "algorithm.awr_beta": beta,
                                         "algorithm.awr_encoder": "frozen"})
        alg = lr.alg
        log = self.drive(alg)
        alg.freeze_backup_source()
        u = torch.stack([s["u"] for s in alg._op_steps]).reshape(len(log), -1).to(alg.device)
        obs, nobs = torch.cat([e["obs"] for e in log]), torch.cat([e["next_obs"] for e in log])
        src = alg._backup_src
        with torch.no_grad():
            sf, snf = alg._encode(obs, src["encoder"]), alg._encode(nobs, src["encoder"])
            mu = src["actor"].get_mean_and_std(torch.cat([sf, snf]), training=False)[0]
            v_all = src["critic"](torch.cat([sf, snf]), torch.tanh(mu), True)[0].mean(0)
            phi, phi_n = v_all.chunk(2)  # dV starts at 0 -> V = V_sim
            feat = alg._encode(obs, alg.encoder)
        r, term, end = [e["r"] for e in log], [e["term"] for e in log], [e["end"] for e in log]
        G = torch.tensor([ref_lambda_return(r, phi_n.tolist(), term, end, lam, alg.gamma, t) for t in range(len(log))],
                         device=alg.device)
        adv = G - phi
        z = (adv - adv.mean()) / adv.std()
        w = torch.exp(z / beta).clamp(max=20.0)
        w = w / w.mean()
        mean, std = alg.actor.get_mean_and_std(feat, training=False)
        want = float(-(w * torch.distributions.Normal(mean, std).log_prob(u).sum(-1)).mean())
        got = alg.update()
        err = abs(got["actor"] - want)
        assert err < 1e-3 * max(1.0, abs(want)), (got["actor"], want)
        return (f"AWR actor loss == -mean(w log pi) with w from GAE(lambda {lam}) on V_sim (|diff| {err:.1e}); "
                f"ESS frac {got['awr_ess_frac']:.2f}, adv std {got['op_adv_std']:.3f}")

    def test_awr_encoder_modes(self):
        moved = {}
        for mode in ("frozen", "actor", "actor_value"):
            lr = self.learner(**self.AWR, **{"algorithm.awr_encoder": mode, "algorithm.onpolicy_epochs": 2})
            alg = lr.alg
            enc0 = {k: v.clone() for k, v in alg.encoder.state_dict().items()}
            act0 = {k: v.clone() for k, v in alg.actor.state_dict().items()}
            self.drive(alg)
            alg.update()
            moved[mode] = (not all(torch.equal(enc0[k], v) for k, v in alg.encoder.state_dict().items()),
                           not all(torch.equal(act0[k], v) for k, v in alg.actor.state_dict().items()),
                           float(alg._awr_dv[2].weight.abs().sum()) > 0)
        assert moved["frozen"] == (False, True, True) and moved["actor"] == (True, True, True)
        assert moved["actor_value"] == (True, True, True), moved
        return f"(encoder moved, actor moved, dV trained): {moved}"

    def test_awr_value_head_learns_residual(self):
        """dV fits G - V_sim: on a fixed batch, repeated updates shrink the value loss."""
        lr = self.learner(**self.AWR, **{"algorithm.awr_encoder": "frozen", "algorithm.onpolicy_epochs": 20,
                                         "algorithm.awr_value_lr": 1e-3, "algorithm.actor_learning_rate": 0.0})
        alg = lr.alg
        self.drive(alg)
        first = alg.update()
        alg._op_steps = []
        second = alg.update()  # same chunk (batch_iters keeps the last chunk), dV now fitted
        assert second["awr_value_loss"] < 0.7 * first["awr_value_loss"], (first["awr_value_loss"], second["awr_value_loss"])
        assert second["op_explained_var"] > first["op_explained_var"], (first["op_explained_var"], second["op_explained_var"])
        return (f"dV regression loss {first['awr_value_loss']:.3f} -> {second['awr_value_loss']:.3f}; "
                f"explained var of V {first['op_explained_var']:.2f} -> {second['op_explained_var']:.2f}")

    def test_awr_std_floor_in_act_and_loss(self):
        floor = 0.6
        lr = self.learner(**self.AWR, **{"algorithm.awr_std_floor": floor, "algorithm.onpolicy_epochs": 1,
                                         "algorithm.onpolicy_minibatches": 1, "algorithm.awr_encoder": "frozen"})
        alg = lr.alg
        log = self.drive(alg, [(30, "open")])
        obs = torch.cat([e["obs"] for e in log])
        u = torch.stack([s["u"] for s in alg._op_steps]).reshape(len(log), -1).to(alg.device)
        lp = torch.stack([s["logp"] for s in alg._op_steps]).reshape(-1).to(alg.device)
        with torch.no_grad():
            feat = alg._encode(obs, alg.encoder)
            mean, std = alg.actor.get_mean_and_std(feat, training=False)
        assert float(std.min()) < floor, "test needs some raw std below the floor"
        want_lp = torch.distributions.Normal(mean, std.clamp_min(floor)).log_prob(u).sum(-1)
        err = float((want_lp - lp).abs().max())
        unclamped = float((torch.distributions.Normal(mean, std).log_prob(u).sum(-1) - lp).abs().max())
        assert err < 1e-2 and unclamped > 10 * err, (err, unclamped)  # 1e-2: cuDNN TF32 batch-1 vs batched (test_ratio_one)
        return (f"raw std min {float(std.min()):.3f} < floor {floor}: stored log pi == clamped-Gaussian log pi (max |diff| "
                f"{err:.1e}, TF32-level) vs {unclamped:.2f} without the clamp")

    def test_awr_running_adv_norm(self):
        lr = self.learner(**self.AWR, **{"algorithm.awr_adv_norm": "running", "algorithm.onpolicy_epochs": 1})
        alg = lr.alg
        self.drive(alg, [(40, "open")], seed=0)
        s1 = alg.update()["op_adv_std"]
        ema1 = float(alg._awr_adv_std)
        self.drive(alg, [(40, "open")], seed=1)
        s2 = alg.update()["op_adv_std"]
        ema2 = float(alg._awr_adv_std)
        assert abs(ema1 - s1) < 1e-4 and abs(ema2 - (0.95 * ema1 + 0.05 * s2)) < 1e-4, (s1, s2, ema1, ema2)
        return f"running scale: first batch {ema1:.3f} == its std; then 0.95 x {ema1:.3f} + 0.05 x {s2:.3f} = {ema2:.3f}"

    def test_eval_envs_deterministic_and_not_stored(self):
        """num_eval_envs=2 of 3 envs: eval rows act with tanh(mean), only row 0 reaches the replay buffer / recorder."""
        out = {}
        for mode, extra in (("sac", {"algorithm.onpolicy": False}), ("awr", self.AWR)):
            lr = self.learner(**extra)
            alg = lr.alg
            alg.num_eval_envs = 2
            g = torch.Generator().manual_seed(0)
            obs = TensorDict({alg.image_group: torch.randint(0, 256, (3, *base.IMG), generator=g).float(),
                              alg.state_group: torch.randn(3, base.ST, generator=g)}, batch_size=[3]).to(alg.device)
            n0 = len(alg.replay_buffer)
            for t in range(5):
                a = alg.act(obs)
                with torch.no_grad():
                    mean, _ = alg.actor.get_mean_and_std(alg._encode(obs, alg.encoder)[1:], training=False)
                assert torch.allclose(a[1:], torch.tanh(mean), atol=1e-5), "eval rows not deterministic"
                alg.process_env_step(obs, torch.zeros(3, device=alg.device), torch.zeros(3, device=alg.device),
                                     {"time_outs": torch.zeros(3, device=alg.device)})
            stored = len(alg.replay_buffer) - n0
            rec = [tuple(st["u"].shape) for st in alg._op_steps] if mode == "awr" else []
            assert stored in (4, 5) and (mode == "sac" or all(r == (1, 7) for r in rec)), (stored, rec)
            out[mode] = stored
        return f"eval rows == tanh(mean) in SAC and AWR modes; replay buffer grew by {out} transitions over 5 steps (1 train env)"

    def test_awr_raw_advantages(self):
        """awr_adv_norm=none: w = exp(A / beta) (clipped, mean 1) on raw advantages; scaling A down makes w more uniform."""
        lr = self.learner(**self.AWR, **{"algorithm.awr_adv_norm": "none", "algorithm.awr_beta": 0.5,
                                         "algorithm.onpolicy_epochs": 1, "algorithm.onpolicy_minibatches": 1})
        alg = lr.alg
        self.drive(alg, [(40, "open")])
        got = {}
        orig = qprop.lambda_returns
        qprop.lambda_returns = lambda *a: got.setdefault("G", orig(*a))
        try:
            out = alg.update()
        finally:
            qprop.lambda_returns = orig
        assert 0.0 < out["awr_ess_frac"] <= 1.0
        for scale in (1.0, 0.01):
            adv = torch.randn(256) * scale
            w = torch.exp(adv / 0.5).clamp(max=20.0)
            w = w / w.mean()
            ess = float(w.sum() ** 2 / (w.pow(2).sum() * len(w)))
            got[scale] = ess
        assert got[0.01] > 0.999 and got[1.0] < 0.5, got
        return (f"raw-advantage weights: ESS frac {got[1.0]:.2f} at adv std 1 vs {got[0.01]:.4f} at adv std 0.01 (-> uniform, "
                f"no update); run ESS {out['awr_ess_frac']:.2f}")

    def test_end_to_end_defaults(self):
        lr = self.learner()
        alg = lr.alg
        self.drive(alg)
        losses = alg.update()
        import math
        assert all(math.isfinite(v) for v in losses.values()), losses
        keys = ("actor", "critic", "op_kl", "op_corr", "op_var_ratio", "op_eta", "op_explained_var")
        return "defaults: " + ", ".join(f"{k} {losses[k]:.3g}" for k in keys)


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
