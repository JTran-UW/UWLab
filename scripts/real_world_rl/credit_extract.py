"""Dump a one-step checkpoint's base-policy store with the base policy's pre-tanh mean / std per row (for offline
structured-credit fits).  python credit_extract.py --init <run5 model.pt> --agent_yaml <agent.yaml> --ckpt <onestep model_k.pt> --out <npz>"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from learner import Learner  # noqa: E402

p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--ckpt", "--out"):
    p.add_argument(k, required=True)
a = p.parse_args()
tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")),
             **{"algorithm.replay_buffer_size": 4096}), None, device=base.DEV, utd=1.0)
lr.load_init(a.init)
actor = lr.alg.actor.eval()
st = torch.load(a.ckpt, map_location="cpu", weights_only=False)["onestep"]["store"]
f, act, g = st["f"].float(), st["a"].float(), st["g"].float()
mus, sds = [], []
with torch.no_grad():
    for i in range(0, len(f), 4096):
        m, s = actor.get_mean_and_std(f[i:i + 4096].to(base.DEV), training=False)
        mus.append(m.cpu()); sds.append(s.cpu())
mu, sd = torch.cat(mus), torch.cat(sds)
np.savez_compressed(a.out, f=f.half().numpy(), a=act.numpy(), g=g.numpy(), mu=mu.numpy(), sd=sd.numpy())
print(f"[credit_extract] rows {len(f)} feat {tuple(f.shape)} -> {a.out}; mu |.| {float(mu.abs().mean()):.3f} sd median "
      f"{float(sd.median()):.3f}", flush=True)
