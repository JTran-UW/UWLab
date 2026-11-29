"""How much did a finetune change the policy? Actor weight change (relative L2) and deployed-action change on the run's
own replay observations vs the init checkpoint (uses actor_encoder_state_dict when the run had a separate actor encoder).

    python probe_policy_change.py --init <model.pt> --agent_yaml <agent.yaml> --run <run dir> --ckpts 25 75 149
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402

import torch  # noqa: E402

from learner import Learner  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--init", required=True)
p.add_argument("--agent_yaml", required=True)
p.add_argument("--run", required=True)
p.add_argument("--ckpts", nargs="*", type=int, default=[25, 75, 149])
p.add_argument("--n", type=int, default=4096)
a = p.parse_args()
dev = base.DEV
tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")),
             **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
enc, act = lr.alg.encoder.eval(), lr.alg.actor.eval()
rb = torch.load(os.path.join(a.run, "replay_latest.pt"), map_location="cpu", weights_only=False, mmap=True)
N = int(rb["num_in_buffer"])
idx = torch.randperm(N, generator=torch.Generator().manual_seed(0))[: a.n].sort().values
img, st = rb["observation"]["image"][idx], rb["observation"]["vision_state"][idx]


@torch.no_grad()
def policy(c):
    enc.load_state_dict(c.get("actor_encoder_state_dict", c["encoder_state_dict"]))
    act.load_state_dict(c["actor_state_dict"])
    mus, sds = [], []
    for i in range(0, len(idx), 256):
        m, s = act.get_mean_and_std(enc(img[i:i + 256].to(dev).float(), st[i:i + 256].to(dev).float()), training=False)
        mus.append(m.cpu()); sds.append(s.cpu())
    return torch.cat(mus), torch.cat(sds)


def weights(c):
    return {k: v.float() for k, v in c["actor_state_dict"].items() if "running_" not in k and v.is_floating_point()}


c0 = torch.load(a.init, map_location="cpu", weights_only=False)
w0 = weights(c0)
mu0, sd0 = policy(c0)
print(f"[probe] {os.path.basename(a.run)}: {len(idx)} replay obs, init pre-tanh std median {float(sd0.median()):.3f}")
for k in a.ckpts:
    path = os.path.join(a.run, f"model_{k}.pt")
    if not os.path.exists(path):
        continue
    c = torch.load(path, map_location="cpu", weights_only=False)
    w = weights(c)
    num = sum(float((w[n] - w0[n]).pow(2).sum()) for n in w0) ** 0.5
    den = sum(float(w0[n].pow(2).sum()) for n in w0) ** 0.5
    mu, sd = policy(c)
    z = ((mu - mu0) / sd0).norm(dim=1)
    dt = (torch.tanh(mu) - torch.tanh(mu0)).abs()
    print(f"[probe]   model_{k:3d}: actor weights ||d||/||w|| {num / den:.4f} | deployed action |d| (tanh) mean {float(dt.mean()):.3f}"
          f" | ||d / sigma_init|| median {float(z.median()):.2f}, frac > 1 sigma {float((z > 1).float().mean()):.2f} | "
          f"std ratio {float((sd / sd0).median()):.2f}", flush=True)
