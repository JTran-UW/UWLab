# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for agent.algorithm.actor_encoder (shared | frozen | actor) and agent.algorithm.critic_bn=frozen on FlashSACRGB.

    python test_separate_encoder.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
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


def sd(m):
    return {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}


def same(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="sep_enc_test_")
        self.expert = base.harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))
        self.ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    def cfg(self, **extra):
        return base.recipe_cfg(self.args.agent_yaml, self.expert, **{"algorithm.replay_buffer_size": 4096, **extra})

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

    def obs(self, alg):
        return alg._sample_batch()["observation"].to(alg.device)

    @staticmethod
    def run(alg, n=30):
        for _ in range(n):
            alg.update()

    # ---------------------------------------------------------------------------------------------------------------
    def test_shared_is_default(self):
        alg = self.learner().alg
        assert alg.actor_encoder is alg.encoder and alg.actor_encoder_optimizer is None and alg.critic_bn == "update"
        assert "actor_encoder_state_dict" not in alg.save()
        return "default: actor_encoder is the shared encoder, no extra optimizer or checkpoint keys"

    def test_frozen_encoder_isolated_and_policy_identical(self):
        """A1 offline: actor LR 0 + actor_bn frozen + actor_encoder frozen -> the deployed policy never changes, while the
        critic's encoder trains."""
        lr = self.learner(**{"algorithm.actor_encoder": "frozen", "algorithm.actor_bn": "frozen",
                             "algorithm.actor_learning_rate": 0.0})
        alg = lr.alg
        o = self.obs(alg)
        pol = alg.get_policy()
        with torch.no_grad():
            p0 = pol(o).clone()
        e0 = {k: v.cpu() for k, v in self.ck["encoder_state_dict"].items()}
        self.run(alg)
        with torch.no_grad():
            p1 = pol(o)
        enc_moved = maxdiff(e0, sd(alg.encoder))
        assert same(e0, sd(alg.actor_encoder)) and enc_moved > 1e-4, enc_moved
        dp = float((p1 - p0).abs().max())
        assert dp < 1e-4, dp
        return (f"{alg.update_step} updates: critic encoder moved (max|d| {enc_moved:.4f}), actor encoder bit-identical to "
                f"the checkpoint, deployed action max|d| {dp:.1e}")

    def test_frozen_encoder_negative_control(self):
        """Same as above with the shared encoder: the deployed policy DOES move (the channel the separation removes)."""
        lr = self.learner(**{"algorithm.actor_bn": "frozen", "algorithm.actor_learning_rate": 0.0})
        alg = lr.alg
        o = self.obs(alg)
        pol = alg.get_policy()
        with torch.no_grad():
            p0 = pol(o).clone()
        self.run(alg)
        with torch.no_grad():
            dp = float((pol(o) - p0).abs().max())
        assert dp > 1e-3, dp
        return f"shared encoder, actor LR 0 + actor_bn frozen: deployed action max|d| {dp:.3f} after {alg.update_step} updates"

    def test_actor_mode_trained_only_by_actor_loss(self):
        # no actor updates: the critic loss alone must not move the actor encoder
        alg = self.learner(**{"algorithm.actor_encoder": "actor", "algorithm.actor_delay_updates": 10 ** 6}).alg
        a0 = sd(alg.actor_encoder)
        self.run(alg, 20)
        assert same(a0, sd(alg.actor_encoder)) and maxdiff(a0, sd(alg.encoder)) > 1e-4
        # with actor updates it moves, and differs from the critic encoder
        alg = self.learner(**{"algorithm.actor_encoder": "actor", "algorithm.actor_learning_rate": 1e-3}).alg
        a0 = sd(alg.actor_encoder)
        self.run(alg, 20)
        da, dce = maxdiff(a0, sd(alg.actor_encoder)), maxdiff(sd(alg.actor_encoder), sd(alg.encoder))
        assert da > 1e-4 and dce > 1e-4, (da, dce)
        return (f"actor delay on: actor encoder bit-identical while the critic encoder trains; actor updates on: actor "
                f"encoder moved {da:.4f}, differs from the critic encoder by {dce:.4f}")

    def test_actor_encoder_resume(self):
        extra = {"algorithm.actor_encoder": "actor", "algorithm.actor_learning_rate": 1e-3}
        lr = self.learner(**extra)
        self.run(lr.alg, 10)
        path = lr.save()
        want = sd(lr.alg.actor_encoder)
        lr2 = Learner(lr.root, self.cfg(**extra), os.path.join(lr.root, "logs2"), device=base.DEV, utd=1.0)
        lr2.resume(path)
        assert same(want, sd(lr2.alg.actor_encoder)) and not same(want, sd(lr2.alg.encoder))
        assert lr2.alg.actor_encoder_optimizer.state_dict()["state"], "optimizer state not restored"
        return "resume restores the trained actor encoder (distinct from the critic encoder) and its Adam state"

    def test_critic_bn_frozen_batch_independent(self):
        res = {}
        for name, extra in (("update", {}), ("frozen", {"algorithm.critic_bn": "frozen"})):
            alg = self.learner(**extra).alg
            b = alg._sample_batch()
            with torch.no_grad():
                f = alg._encode(b["observation"].to(alg.device), alg.encoder)
                a = b["action"].to(alg.device)
                n = f.shape[0] // 2
                q_full, _ = alg.critic.evaluate(f, a, training=True)
                q_half, _ = alg.critic.evaluate(f[:n], a[:n], training=True)
            res[name] = float((q_full[:, :n] - q_half).abs().max())
            if name == "frozen":
                st0 = {k: v for k, v in sd(alg.critic).items() if "running_" in k}
                self.run(alg, 10)
                st1 = {k: v for k, v in sd(alg.critic).items() if "running_" in k}
                assert same(st0, st1)
                assert all(m.frozen_stats for m in alg._backup_src["critic"].modules() if hasattr(m, "frozen_stats")) \
                    if alg._backup_src is not None else True
        assert res["frozen"] < 1e-5 and res["update"] > 1e-3, res
        return (f"Q on the same rows, full vs half batch: update {res['update']:.3f}, frozen {res['frozen']:.1e}; frozen "
                f"running stats (online + target critic) unchanged after 10 updates")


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
