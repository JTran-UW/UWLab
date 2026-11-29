"""Frozen-source one-step residual delta = E[T_src] - E[Z_src(s,a)] on SIM expert transitions (where the source is right)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa
import torch  # noqa
from learner import Learner  # noqa
p = argparse.ArgumentParser(); p.add_argument("--ckpt"); p.add_argument("--agent_yaml"); p.add_argument("--expert")
a = p.parse_args()
import tempfile
root = tempfile.mkdtemp()
g = base.np.random.default_rng(0)
for i, (T, r) in enumerate(base.EPISODES[:3]):
    base.write(root, i, base.synth_episode(g, T, r))
for soft, name in ((True, "frozen_soft (entropy term)"),):
    cfg = base.recipe_cfg(a.agent_yaml, a.expert, **{"algorithm.critic_backup": "mix", "algorithm.backup_mix_trust": "bayes",
          "algorithm.n_steps": 1, "algorithm.mini_batch_size": 512, "algorithm.expert_ratio": 0.75,
          "algorithm.expert_buffer_mmap": True})
    lr = Learner(root, cfg, None, device=base.DEV, utd=1.0); lr.load_init(a.ckpt)
    for i in range(3): lr.ingest(i, log=False)
    alg = lr.alg
    vals = []
    for _ in range(20):
        out = alg.update()
        vals.append(out.get("trust_delta_expert", float("nan")))
    t = torch.tensor(vals)
    print(f"[probe] {name}: delta on sim expert rows mean {float(t.mean()):+.4f} (per-update std {float(t.std()):.4f}), "
          f"alpha {float(alg.temperature()):.5f}", flush=True)
