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
fenc = copy.deepcopy(enc).requires_grad_(False); NOENT, FLOOR = os.environ.get("NOENT") == "1", float(os.environ.get("FLOOR", "-5"))
if FLOOR < -5:
    add = int(round((-5 - FLOOR) / 0.4))
    for c_ in (alg.critic.critic, alg.critic.critic_target):  # extra bins below -5 share bin 0's weights and probability mass
        pr = c_.predictor; b0 = pr.bias.data; w0 = pr.w.weight.data; sh = np.log(add + 1)
        pr.w.weight = torch.nn.Parameter(torch.cat([w0[:, :1].expand(-1, add, -1), w0], 1).clone(), requires_grad=pr.w.weight.requires_grad)
        nb = torch.cat([b0[:, :1].expand(-1, add), b0], 1).clone(); nb[:, :add + 1] -= sh
        pr.bias = torch.nn.Parameter(nb, requires_grad=pr.bias.requires_grad); pr.bin_values = torch.linspace(FLOOR, 35.0, 101 + add, device=dev).reshape(1, 1, -1)
    alg.critic.num_bins, alg.critic.min_v = 101 + add, FLOOR
bins, lo, hi = alg.critic.num_bins, alg.critic.min_v, alg.critic.max_v; snap = [copy.deepcopy(m.state_dict()) for m in (enc, crit)]; te0 = copy.deepcopy(alg.target_encoder.state_dict()); tgt0 = copy.deepcopy(alg.critic.critic_target.state_dict())
X = torch.load(a.expert, map_location="cpu", mmap=True, weights_only=False); ei = torch.randperm(X["action"].shape[0], generator=torch.Generator().manual_seed(0))[:24576].sort().values
gx = lambda t: t[ei].clone().to(dev)
ex = dict(I=gx(X["observation"]["image"]), V=gx(X["observation"]["vision_state"]), NI=gx(X["next_observation"]["image"]), NV=gx(X["next_observation"]["vision_state"]), A=gx(X["action"]).float(), R=gx(X["reward"]).float(), D=gx(X["terminated"]).float())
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
res = dict(R=R.numpy(), EV=EV, HO=HO, POOL=POOL, succ=succ, first=first); res["qt_base"], res["qs_base"] = evalq(); print("[v] init V med %.3f spread %.4f bins %d floor %.0f noent %s" % (np.median(res["qs_base"][:126].mean(1)), np.median(res["qs_base"][:126].std(1)[:, 10:]), bins, lo, NOENT), flush=True); np.savez(a.out, **res)
def run(M):
    for m, s in zip((enc, crit), snap): m.load_state_dict(s)
    tc = copy.deepcopy(crit).requires_grad_(False); tc.load_state_dict(tgt0); te = copy.deepcopy(alg.target_encoder).requires_grad_(False); te.load_state_dict(te0); opt = torch.optim.Adam([*enc.parameters(), *crit.parameters()], lr=3e-5, fused=True); gg = torch.Generator(device=dev).manual_seed(a.seed)
    pool = torch.tensor(np.concatenate([np.arange(e*T, (e+1)*T) for e in POOL[:M]]) if M else [0], device=dev); NE = 384 if M else 512; t0 = time.time()
    norms = [x for m in (enc, crit) for x in m.modules() if hasattr(x, "normalize_parameters")]
    for n in range(1, a.steps+1):
        ie = torch.randint(len(ex["R"]), (NE,), generator=gg, device=dev); b = {k: v[ie] for k, v in ex.items()}
        if M:
            i = pool[torch.randint(len(pool), (128,), generator=gg, device=dev)]; NI, NV = nxt(i); on = dict(I=IM[i], V=VS[i], NI=NI, NV=NV, A=AC[i], R=RW[i], D=DN[i]); b = {k: torch.cat([on[k], b[k]]) for k in b}
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                na, nlp = alg._actor_sample(fenc(b["NI"].float(), b["NV"]).float(), training=False); fn = te(b["NI"].float(), b["NV"]); q, inf = tc(fn, na, False)
                y = alg._compute_td_target(alg._select_min_q(q.float(), inf["log_prob"].float()), b["R"], b["D"], (0.0 if NOENT else 1.0)*alg.temperature()*nlp.float(), alg.gamma, bins, lo, hi)
            lp = crit(enc(b["I"].float(), b["V"]), b["A"], False)[1]["log_prob"]
        L = -(y[None]*lp.float()).sum(-1).mean(); opt.zero_grad(); L.backward(); opt.step()
        with torch.no_grad():
            for x in norms: x.normalize_parameters()
            torch._foreach_lerp_(list(tc.parameters()), list(crit.parameters()), 0.01); torch._foreach_lerp_(list(te.parameters()), list(enc.parameters()), alg.encoder_ema)
        if n == 200: print(f"[adv] M {M}: {(time.time()-t0)/200*1000:.0f} ms/update loss {float(L):.3f}", flush=True)
        if n in (800, 1600, 4000, 8000, 16000, 24000):
            res[f"qt_{M}_{n}"], res[f"qs_{M}_{n}"] = evalq(); np.savez(a.out, **res); print("[v] %s M %d n %d V med %.2f q01 %.2f | spread med %.4f frac<.005 %.2f" % (os.path.basename(a.out), M, n, np.median(res[f"qs_{M}_{n}"][:126].mean(1)), np.quantile(res[f"qs_{M}_{n}"][:126].mean(1), .01), np.median(res[f"qs_{M}_{n}"][:126].std(1)[:, 10:]), (res[f"qs_{M}_{n}"][:126].std(1)[:, 10:] < .005).mean()), flush=True); print(f"[adv] M {M} n {n} loss {float(L):.3f} {time.time()-t0:.0f}s", flush=True)
for M in [int(x) for x in a.sizes.split(",")]: run(M)
print("[adv] ALL DONE", flush=True)
