"""Frozen-actor (ALR 0) finetunes: split the deployed-action change into encoder drift vs actor BatchNorm running-stat drift.

    python probe_bn_drift.py --init <run5 model.pt> --agent_yaml <params/agent.yaml> --run <frozenpi run dir> [--ckpts 25 50 149]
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
p.add_argument("--ckpts", nargs="*", type=int, default=[25, 50, 149])
p.add_argument("--n", type=int, default=4096)
a = p.parse_args()
dev = base.DEV
tmp = tempfile.mkdtemp()
expert = base.harness.make_expert_buffer(os.path.join(tmp, "expert.pt"))
root = tempfile.mkdtemp(dir=tmp)
lr = Learner(root, base.recipe_cfg(a.agent_yaml, expert, **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
alg = lr.alg
enc, act = alg.encoder.eval(), alg.actor.eval()

rb = torch.load(os.path.join(a.run, "replay_latest.pt"), map_location="cpu", weights_only=False, mmap=True)
N = int(rb["num_in_buffer"])
g = torch.Generator().manual_seed(0)
idx = torch.randperm(N, generator=g)[: a.n].sort().values
img = rb["observation"]["image"][idx]
st = rb["observation"]["vision_state"][idx]
stored = rb["action"][idx]
early = idx < 25 * 160


def ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def is_stat(k):
    return k.endswith("running_mean") or k.endswith("running_var") or k.endswith("num_batches_tracked")


@torch.no_grad()
def mean_actions(enc_sd, act_sd):
    enc.load_state_dict(enc_sd)
    act.load_state_dict(act_sd)
    mus, sds = [], []
    for i in range(0, len(idx), 256):
        f = enc(img[i:i + 256].to(dev).float() / 1.0, st[i:i + 256].to(dev).float())
        m, s = act.get_mean_and_std(f, training=False)
        mus.append(m.cpu())
        sds.append(s.cpu())
    return torch.cat(mus), torch.cat(sds)


c0 = ck(a.init)
E0, A0 = c0["encoder_state_dict"], c0["actor_state_dict"]
mu0, sd0 = mean_actions(E0, A0)
print(f"[probe] {a.run}: {len(idx)} target-domain replay obs ({int(early.sum())} from eps 0-24); init pre-tanh std "
      f"median {float(sd0.median()):.3f}", flush=True)


scale = 1.0  # stored actions are the normalized tanh actions
print(f"[probe] stored action range [{float(stored.min()):.2f}, {float(stored.max()):.2f}], action_scale {scale}")


def fit0(win):
    return float((torch.tanh(mu0) * scale - stored)[win].abs().mean())


def report(tag, mu, sd):
    du = (mu - mu0).abs()
    z = ((mu - mu0) / sd0).norm(dim=1)  # change in units of the init policy's own noise
    dt = (torch.tanh(mu) - torch.tanh(mu0)).abs()
    win = (idx >= (ep_lo * 160)) & (idx < (ep_hi * 160))
    fit = float((torch.tanh(mu) * scale - stored)[win].abs().mean())
    return (f"{tag:22s} stored-action |err| eps {ep_lo}-{ep_hi - 1} {fit:.3f} (init {fit0(win):.3f}) |d mean| pre-tanh {float(du.mean()):.3f}  tanh {float(dt.mean()):.3f}  ||d/sigma|| median "
            f"{float(z.median()):.2f} (eps0-24 {float(z[early].median()):.2f}, later {float(z[~early].median()):.2f})  "
            f"frac>1sigma {float((z > 1).float().mean()):.2f}  std ratio {float((sd / sd0).median()):.2f}")


for k in a.ckpts:
    c = ck(os.path.join(a.run, f"model_{k}.pt"))
    E1, A1 = c["encoder_state_dict"], c["actor_state_dict"]
    wdiff = max(float((A1[n].float() - A0[n].float()).abs().max()) for n in A0 if not is_stat(n))
    sdiff = max(float((A1[n].float() - A0[n].float()).abs().max()) for n in A0 if is_stat(n) and A0[n].is_floating_point())
    ediff = max(float((E1[n].float() - E0[n].float()).abs().max()) for n in E0)
    A_bn = {n: (A1[n] if is_stat(n) else A0[n]) for n in A0}  # init weights + finetuned BN stats
    print(f"\n[probe] model_{k}: actor weights max|d| {wdiff:.2e} | actor BN stats max|d| {sdiff:.3f} | encoder max|d| {ediff:.3f}")
    ep_hi = k + 1 if k < 149 else 150
    ep_lo = max(0, ep_hi - 10)
    for tag, (e, ac) in {"encoder only": (E1, A0), "BN stats only": (E0, A_bn), "both (as deployed)": (E1, A1)}.items():
        print("   " + report(tag, *mean_actions(e, ac)), flush=True)
