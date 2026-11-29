"""Base-policy replay (replay_latest.pt) -> npz of frozen run5 features, actions, true per-step rewards / dones, and the
base policy's pre-tanh mean / std.  python credit_extract_rb.py --init <run5.pt> --agent_yaml <yaml> --replay <pt> --out <npz>"""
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
for k in ("--init", "--agent_yaml", "--replay", "--out"):
    p.add_argument(k, required=True)
a = p.parse_args()
tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")),
             **{"algorithm.replay_buffer_size": 4096}), None, device=base.DEV, utd=1.0)
lr.load_init(a.init)
alg = lr.alg
enc, actor = alg.encoder.eval(), alg.actor.eval()
rb = torch.load(a.replay, map_location="cpu", weights_only=False, mmap=True)
N = int(rb["num_in_buffer"])
img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]
fs, mus, sds = [], [], []
with torch.no_grad():
    for i in range(0, N, 1024):
        f = enc(img[i:i + 1024].to(base.DEV).float(), st[i:i + 1024].to(base.DEV).float())
        m, s = actor.get_mean_and_std(f, training=False)
        fs.append(f.half().cpu()); mus.append(m.cpu()); sds.append(s.cpu())
out = dict(f=torch.cat(fs).numpy(), a=rb["action"][:N].float().numpy(), r=rb["reward"][:N].float().numpy(),
           term=rb["terminated"][:N].float().numpy(), trunc=rb["truncated"][:N].float().numpy(),
           mu=torch.cat(mus).numpy(), sd=torch.cat(sds).numpy(), vs=st[:N].float().numpy())
np.savez_compressed(a.out, **out)
r = out["r"]
print(f"[credit_extract_rb] rows {N}; reward min/median/max {r.min():.3f}/{np.median(r):.3f}/{r.max():.3f}; "
      f"terminated {int(out['term'].sum())} truncated {int(out['trunc'].sum())}", flush=True)
