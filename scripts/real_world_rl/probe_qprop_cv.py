"""How much of Q_sim's action dependence under pi_sim does the first-order (Q-Prop) term capture, on real expert states?

    python probe_qprop_cv.py --ckpt <model.pt> --agent_yaml <agent.yaml> --expert <buffer.pt> [--n 512 --k 64]
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402

import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from learner import Learner  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--agent_yaml", required=True)
p.add_argument("--expert", required=True)
p.add_argument("--n", type=int, default=512)
p.add_argument("--k", type=int, default=64)
a = p.parse_args()

tmp = tempfile.mkdtemp()
fake = base.harness.make_expert_buffer(os.path.join(tmp, "e.pt"))
d = torch.load(fake, weights_only=False)
d["metadata"]["n_step"] = 1
torch.save(d, fake)
lr = Learner(tmp, base.recipe_cfg(a.agent_yaml, fake, **{"algorithm.onpolicy": True, "algorithm.n_steps": 1}),
             None, device=base.DEV)
lr.load_init(a.ckpt)
alg = lr.alg
dev = alg.device
buf = torch.load(a.expert, mmap=True, weights_only=False)
N = int(buf["num_in_buffer"])
idx = torch.randperm(N, generator=torch.Generator().manual_seed(0))[: a.n].sort().values
obs = TensorDict({alg.image_group: buf["observation"][alg.image_group][idx].float(),
                  alg.state_group: buf["observation"][alg.state_group][idx].float()}, batch_size=[a.n]).to(dev)
crit = alg.critic.critic
with torch.no_grad():
    feat = alg._encode(obs, alg.encoder)
    mu, std = alg.actor.get_mean_and_std(feat, training=False)
for bn in ("running", "batch"):
    alg.op["bn"] = bn
    mu_req = mu.clone().requires_grad_(True)
    q_mu = alg._op_critic(crit, feat, torch.tanh(mu_req))
    (g,) = torch.autograd.grad(q_mu.sum(), mu_req)
    with torch.no_grad():
        k = a.k
        u = mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(k, *mu.shape, device=dev)
        q = torch.stack([alg._op_critic(crit, feat, torch.tanh(u[i])) for i in range(k)])  # (k, n)
        exact = q - q.mean(0)
        lin = (g.unsqueeze(0) * (u - mu.unsqueeze(0))).sum(-1)
        lin_c = lin - lin.mean(0)
        corr = (exact * lin_c).mean(0) / (exact.std(0, unbiased=False) * lin_c.std(0, unbiased=False)).clamp_min(1e-12)
        r2_lin = 1 - ((exact - lin_c) ** 2).mean(0) / exact.var(0, unbiased=False).clamp_min(1e-12)
        print(f"[{bn} BN] {a.n} states x {k} actions ~ pi_sim:")
        print(f"  Q(s, tanh mu): mean {float(q_mu.mean()):.2f}, std over states {float(q_mu.std()):.3f}")
        print(f"  std over actions of Q(s, a) (true action dependence), median over states: {float(exact.std(0).median()):.4f}")
        print(f"  std over actions of the linear term g.(u-mu), median: {float(lin.std(0).median()):.4f}")
        print(f"  E_a[Q(s,a)] - Q(s, tanh mu), median: {float((q.mean(0) - q_mu).median()):+.4f}  (curvature: <0 = mu at a peak)")
        print(f"  corr(linear, true) over actions, median {float(corr.median()):+.3f}; R^2 of linear median {float(r2_lin.median()):+.3f}")
        print(f"  |g| median {float(g.norm(dim=-1).median()):.4f}; policy std (pre-tanh) median {float(std.median()):.3f}; "
              f"|tanh(mu)| > 0.95 in {float((torch.tanh(mu).abs() > 0.95).float().mean()) * 100:.0f}% of action dims")
