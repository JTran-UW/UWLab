"""Train the run5 critic + encoder 160 updates on one success / one failure (+75% expert); Q over on-policy actions before / after."""
import argparse, os, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--replay", "--expert", "--out"): p.add_argument(k, required=True)
p.add_argument("--sizes", default="300,150,50,10"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=24000)
a = p.parse_args(); dev = base.DEV; tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")), **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
lr.load_init(a.init); alg = lr.alg; enc, act, crit = alg.encoder, alg.actor, alg.critic.critic; act.requires_grad_(False)
print("[two] recipe gamma", alg.gamma, "tau", getattr(alg, "critic_tau", getattr(alg, "tau", None)), "alpha", float(alg.temperature()), "normalizer", alg.reward_normalizer is not None, "nstep", alg.n_steps, flush=True)
rb = torch.load(a.replay, map_location="cpu", weights_only=False, mmap=True); T = 160; E = int(rb["num_in_buffer"]) // T
img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]; R = rb["reward"][:E*T].float().view(E, T); term = rb["terminated"][:E*T].float().view(E, T); trunc = rb["truncated"][:E*T].float().view(E, T); ok = R > 0.05

import time
N = E*T; succ = ok.any(1).numpy(); first = torch.where(ok.any(1), ok.float().argmax(1), torch.full((E,), T)).numpy()
IM, VS, AC, RW, DN = img[:N].clone().to(dev), st[:N].clone().to(dev).float(), rb["action"][:N].clone().to(dev).float(), R.reshape(-1).to(dev), term.reshape(-1).to(dev)
en = rb["episode_end_next_observations"]; k0 = next(iter(en)); END = {int(k): v for k, v in en.items()} if hasattr(en, "items") else {}
NXT = torch.arange(1, N+1, device=dev).clamp(max=N-1); isend = torch.zeros(N, dtype=torch.bool, device=dev); isend[T-1::T] = True
eI = torch.stack([END[e*T+T-1][alg.image_group].reshape(IM.shape[1:]) for e in range(E)]).to(dev); eV = torch.stack([END[e*T+T-1][alg.state_group].reshape(VS.shape[1:]) for e in range(E)]).to(dev).float()
def nxt(i):
    I, V = IM[NXT[i]].clone(), VS[NXT[i]].clone(); m = isend[i]; I[m], V[m] = eI[i[m] // T], eV[i[m] // T]; return I, V
perm = np.random.default_rng(123).permutation(E); HO, POOL = np.sort(perm[:126]), perm[126:]; print("[adv] E", E, "succ", succ.mean(), "heldout succ", succ[HO].mean(), flush=True)
fenc = copy.deepcopy(enc).requires_grad_(False); bins, lo, hi = alg.critic.num_bins, alg.critic.min_v, alg.critic.max_v; snap = [copy.deepcopy(m.state_dict()) for m in (enc, crit)]; te0 = copy.deepcopy(alg.target_encoder.state_dict()); tgt0 = copy.deepcopy(alg.critic.critic_target.state_dict())
K = 32; g = torch.Generator(device=dev).manual_seed(1); EV = [int(e) for e in HO] + [int(e) for e in POOL[:10]] + [int(e) for e in POOL[10:50]]
MU, SD, SMP = {}, {}, {}
with torch.no_grad():
    for e in EV:
        i = torch.arange(e*T, (e+1)*T, device=dev); m, sd = act.get_mean_and_std(fenc(IM[i].float(), VS[i]), training=False); SMP[e] = torch.tanh(m[None] + sd[None]*torch.randn((K, *m.shape), device=dev, generator=g))
def evalq():
    qt, qs = [], []
    with torch.no_grad():
        for e in EV:
            i = torch.arange(e*T, (e+1)*T, device=dev); f = enc(IM[i].float(), VS[i]); qt.append(crit(f, AC[i], False)[0].float().mean(0).cpu().numpy())
            qs.append(crit(f[None].expand(K, -1, -1).reshape(-1, f.shape[-1]), SMP[e].reshape(-1, 7), False)[0].float().mean(0).view(K, T).cpu().numpy())
    return np.stack(qt).astype(np.float32), np.stack(qs).astype(np.float32)
res = dict(R=R.numpy(), EV=EV, HO=HO, POOL=POOL, succ=succ, first=first); 

import glob
pre = np.stack([np.arange(T) < min(first[e], T) for e in EV]) & (np.arange(T)[None] >= 10); pre[len(HO):] = False
def rep(nm):
    qt, qs = evalq(); sd = qs.std(1)[pre]; print(f"[ck] {nm:44s} within-state sd median {np.median(sd):.4f} mean {sd.mean():.4f} frac<.005 {(sd<.005).mean():.2f} V sd {qs.mean(1)[pre].std():.2f}", flush=True)
rep("Q_sim")
for p in sorted(glob.glob("runs/adv_scaling/ck/*.pt")):
    c = torch.load(p, map_location="cpu", weights_only=False); enc.load_state_dict(c["encoder_state_dict"]); alg.critic.load_state_dict(c["critic_state_dict"]); rep(os.path.basename(p))
