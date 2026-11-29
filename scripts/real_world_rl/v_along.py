import argparse, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--rec", "--out"): p.add_argument(k, required=True)
a = p.parse_args(); tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")), **{"algorithm.replay_buffer_size": 4096}), None, device=base.DEV, utd=1.0)
lr.load_init(a.init); c = lr.alg.critic.critic; d = np.load(a.rec); f, mu = [torch.tensor(d[k]).float().to(base.DEV) for k in ("f", "mu")]
with torch.no_grad(): q = torch.stack([c(f[e], mu[e], False)[0].float().mean(0) for e in range(len(f))]).cpu().numpy()
np.savez(a.out, q=q); print("[v] done", q.shape)
