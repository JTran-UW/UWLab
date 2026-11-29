# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for agent.algorithm.actor_bn=frozen on FlashSACRGB (actor BatchNorm running stats never move, updates use them).

    python test_actor_bn.py --ckpt <model.pt> --agent_yaml <params/agent.yaml> [--only test_...]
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

FROZEN = {"algorithm.actor_bn": "frozen"}


def stats(sd):
    return {k: v for k, v in sd.items() if "running_" in k}


def weights(sd):
    return {k: v for k, v in sd.items() if "running_" not in k and v.is_floating_point()}


def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="actor_bn_test_")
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

    def run(self, alg, n=30):
        for _ in range(n):
            alg.update()

    def init_actor(self):
        return {k: v for k, v in self.ck["actor_state_dict"].items()}

    def feats(self, alg):
        b = alg._sample_batch()
        with torch.no_grad():
            return alg._encode(b["observation"].to(alg.device), alg.encoder)

    # ---------------------------------------------------------------------------------------------------------------
    def test_default_stats_drift_with_zero_actor_lr(self):
        """Negative control: the default recipe moves the actor's BN running stats even with actor LR 0."""
        lr = self.learner(**{"algorithm.actor_learning_rate": 0.0})
        alg = lr.alg
        a0 = self.init_actor()
        self.run(alg)
        a1 = {k: v.cpu() for k, v in alg.actor.state_dict().items()}
        ds, dw = maxdiff(stats(a0), stats(a1)), maxdiff(weights(a0), weights(a1))
        assert ds > 1e-2 and dw < 1e-5, (ds, dw)
        return f"actor_bn=update, ALR 0, {alg.update_step} updates: BN stats max|d| {ds:.3f}, weights max|d| {dw:.1e}"

    def test_frozen_zero_lr_policy_identical(self):
        lr = self.learner(**FROZEN, **{"algorithm.actor_learning_rate": 0.0, "algorithm.encoder_lr_scale": 0.0})
        alg = lr.alg
        f = self.feats(alg)
        with torch.no_grad():
            m0 = alg.actor.get_mean_and_std(f, training=False)[0].clone()
        a0 = self.init_actor()
        self.run(alg)
        a1 = {k: v.cpu() for k, v in alg.actor.state_dict().items()}
        assert all(torch.equal(stats(a0)[k], stats(a1)[k]) for k in stats(a0))
        dw = maxdiff(weights(a0), weights(a1))
        with torch.no_grad():
            m1 = alg.actor.get_mean_and_std(f, training=False)[0]
        dm = float((m1 - m0).abs().max())
        assert dw < 1e-5 and dm < 1e-4, (dw, dm)
        return (f"actor_bn=frozen, ALR 0, frozen encoder, {alg.update_step} updates: BN stats bit-identical, weights "
                f"max|d| {dw:.1e}, deployed mean max|d| {dm:.1e}")

    def test_frozen_learning_actor_keeps_stats(self):
        lr = self.learner(**FROZEN, **{"algorithm.actor_learning_rate": 1e-3})
        alg = lr.alg
        a0 = self.init_actor()
        self.run(alg)
        a1 = {k: v.cpu() for k, v in alg.actor.state_dict().items()}
        assert all(torch.equal(stats(a0)[k], stats(a1)[k]) for k in stats(a0))
        dw = maxdiff(weights(a0), weights(a1))
        assert dw > 1e-3, dw
        return f"actor_bn=frozen, ALR 1e-3: weights moved (max|d| {dw:.3f}), BN running stats bit-identical"

    def test_frozen_train_forward_equals_deployed(self):
        """With frozen stats the actor update trains the same function the policy deploys (no batch-stat mismatch)."""
        res = {}
        for name, extra in (("update", {}), ("frozen", FROZEN)):
            alg = self.learner(**extra).alg
            f = self.feats(alg)
            sd = {k: v.clone() for k, v in alg.actor.state_dict().items()}
            with torch.no_grad():
                mt = alg.actor.get_mean_and_std(f, training=True)[0]
                me = alg.actor.get_mean_and_std(f, training=False)[0]
            alg.actor.load_state_dict(sd)  # undo any stat update from the training-mode call
            res[name] = float((mt - me).abs().max())
        assert res["frozen"] == 0.0 and res["update"] > 1e-3, res
        return f"max|train-mode mean - deployed mean|: update {res['update']:.3f}, frozen {res['frozen']:.1e}"

    def test_frozen_survives_save_resume(self):
        lr = self.learner(**FROZEN)
        lr.train()
        path = lr.save()
        lr2 = Learner(lr.root, base.recipe_cfg(self.args.agent_yaml, self.expert, **{"algorithm.replay_buffer_size": 4096},
                                               **FROZEN), os.path.join(lr.root, "logs2"), device=base.DEV, utd=1.0)
        lr2.resume(path)
        flags = [m.frozen_stats for m in lr2.alg.actor.modules() if hasattr(m, "frozen_stats")]
        assert flags and all(flags)
        a0, a1 = stats(self.init_actor()), stats({k: v.cpu() for k, v in lr2.alg.actor.state_dict().items()})
        assert all(torch.equal(a0[k], a1[k]) for k in a0)
        return f"resumed learner: {len(flags)} actor BN layers frozen, running stats == the init checkpoint"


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
