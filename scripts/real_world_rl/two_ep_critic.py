"""Train the run5 critic + encoder 160 updates on one success / one failure (+75% expert); Q over on-policy actions before / after."""
import argparse, os, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--replay", "--expert", "--sim", "--out"): p.add_argument(k, required=True)
a = p.parse_args(); dev = base.DEV; tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")), **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
lr.load_init(a.init); alg = lr.alg; enc, act, crit = alg.encoder, alg.actor, alg.critic.critic; act.requires_grad_(False)
print("[two] recipe gamma", alg.gamma, "tau", getattr(alg, "critic_tau", getattr(alg, "tau", None)), "alpha", float(alg.temperature()), "normalizer", alg.reward_normalizer is not None, "nstep", alg.n_steps, flush=True)
rb = torch.load(a.replay, map_location="cpu", weights_only=False, mmap=True); T = 160; E = int(rb["num_in_buffer"]) // T
print("[two] replay keys", {k: (tuple(v.shape) if torch.is_tensor(v) else (list(v.keys()) if hasattr(v, "keys") else v)) for k, v in rb.items()}, flush=True)
img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]; R = rb["reward"][:E*T].float().view(E, T); term = rb["terminated"][:E*T].float().view(E, T); trunc = rb["truncated"][:E*T].float().view(E, T); ok = R > 0.05
sm = np.load(a.sim); S, F = int(sm["succ"][2]), int(sm["fail"][0]); print("[two] S", S, "first", int(ok[S].float().argmax()), "F", F, "trunc at", trunc[S].nonzero().flatten().tolist(), "term", float(term.sum()), "R sum S/F", float(R[S].sum()), float(R[F].sum()), "mean penalty F", float(R[F].mean()), flush=True)
has_next = "next_observation" in rb
def ep(e):
    s = slice(e*T, (e+1)*T); I, V = img[s].clone().to(dev), st[s].clone().to(dev).float()
    if has_next: NI, NV = rb["next_observation"][alg.image_group][s].clone().to(dev), rb["next_observation"][alg.state_group][s].clone().to(dev).float()
    else: NI, NV = torch.cat([I[1:], I[-1:]]), torch.cat([V[1:], V[-1:]])
    return dict(I=I, V=V, NI=NI, NV=NV, A=rb["action"][s].clone().to(dev).float(), R=R[e].to(dev), D=term[e].to(dev))
fenc = copy.deepcopy(enc).requires_grad_(False)
succ = [int(x) for x in sm["succ"]]; fail = [int(x) for x in sm["fail"]]
ho_s = [e for e in succ if e != S][:15]; ho_f = [e for e in fail if e != F][:15]; evals = [S, F] + ho_s + ho_f; K = 64
D = {e: ep(e) for e in evals}; ACT = {}
res = {"S": S, "F": F, "first": np.array([int(ok[e].float().argmax()) if ok[e].any() else -1 for e in evals]), "ho_s": ho_s, "ho_f": ho_f}
g = torch.Generator(device=dev).manual_seed(1); eps_all = []
with torch.no_grad():
    for e in evals:
        m, sd = act.get_mean_and_std(fenc(D[e]["I"].float(), D[e]["V"]), training=False)
        ACT[e] = torch.tanh(m[None] + sd[None] * torch.randn((K, *m.shape), device=dev, generator=g))
        eps_all.append(((torch.atanh(D[e]["A"].clamp(-.999999, .999999)) - m) / sd).cpu().numpy())
eps_all = np.stack(eps_all); rep = (np.abs(np.diff(eps_all, axis=1)) < 2e-2).all(-1)
print("[two] recovered eps: std %.3f mean %.3f frac|eps|>4 %.4f; steps repeating the previous noise %.2f" % (eps_all.std(), eps_all.mean(), (np.abs(eps_all) > 4).mean(), rep.mean()), flush=True)
def Qof():
    o_t, o_s = [], []
    with torch.no_grad():
        for e in evals:
            f = enc(D[e]["I"].float(), D[e]["V"]); o_t.append(crit(f, D[e]["A"], False)[0].float().mean(0).cpu().numpy())
            fk = f[None].expand(K, -1, -1).reshape(-1, f.shape[-1]); o_s.append(crit(fk, ACT[e].reshape(-1, 7), False)[0].float().mean(0).view(K, T).cpu().numpy())
    return np.stack(o_t), np.stack(o_s)
X = torch.load(a.expert, map_location="cpu", mmap=True, weights_only=False); ei = torch.randperm(X["action"].shape[0], generator=torch.Generator().manual_seed(0))[:16384].sort().values
gx = lambda t: t[ei].clone().to(dev)
ex = dict(I=gx(X["observation"]["image"]), V=gx(X["observation"]["vision_state"]), NI=gx(X["next_observation"]["image"]), NV=gx(X["next_observation"]["vision_state"]), A=gx(X["action"]).float(), R=gx(X["reward"]).float(), D=gx(X["terminated"]).float())
bins, lo, hi = alg.critic.num_bins, alg.critic.min_v, alg.critic.max_v; snap = [copy.deepcopy(m.state_dict()) for m in (enc, crit)]
tgt0 = copy.deepcopy(alg.critic.critic_target.state_dict())
def run(train, seed, NU=160, B=512):
    for m, s in zip((enc, crit), snap): m.load_state_dict(s)
    tc = copy.deepcopy(crit).requires_grad_(False); tc.load_state_dict(tgt0)
    opt = torch.optim.Adam([*enc.parameters(), *crit.parameters()], lr=3e-5); gg = torch.Generator(device=dev).manual_seed(seed); ls = []
    on = {k: torch.cat([D[e][k] for e in train]) for k in ex} if train else None; NE = B - 128 if train else B
    for n in range(NU):
        ie = torch.randint(len(ex["R"]), (NE,), generator=gg, device=dev); b = {k: v[ie] for k, v in ex.items()}
        if train:
            io = torch.randint(len(on["R"]), (128,), generator=gg, device=dev); b = {k: torch.cat([on[k][io], b[k]]) for k in b}
        with torch.no_grad():
            fa = fenc(b["NI"].float(), b["NV"]); na, nlp = alg._actor_sample(fa, training=False); fn = enc(b["NI"].float(), b["NV"])
            q, i = tc(fn, na, False); ln = alg._select_min_q(q, i["log_prob"])
            y = alg._compute_td_target(ln.float(), b["R"], b["D"], alg.temperature() * nlp, alg.gamma, bins, lo, hi)
        lp = crit(enc(b["I"].float(), b["V"]), b["A"], False)[1]["log_prob"]; L = -(y[None] * lp).sum(-1).mean(); opt.zero_grad(); L.backward(); opt.step()
        with torch.no_grad():
            for m in (enc, crit):
                for x in m.modules():
                    if hasattr(x, "normalize_parameters"): x.normalize_parameters()
            for pt, pc in zip(tc.parameters(), crit.parameters()): pt.lerp_(pc, 0.01)
        ls.append(float(L))
    return np.mean(ls[:10]), np.mean(ls[-10:])
res["qt_base"], res["qs_base"] = Qof()
# 1-step TD error along the episodes before any update (online critic, sampled next actions)
with torch.no_grad():
    td = []
    for e in evals:
        d = D[e]; fn = enc(d["NI"].float(), d["NV"]); vn = torch.stack([crit(fn, torch.tanh(x), False)[0].float().mean(0) for x in [act.get_mean_and_std(fenc(d["NI"].float(), d["NV"]), training=False)[0]]]).mean(0)
        td.append((d["R"] + alg.gamma * (1 - d["D"]) * vn - crit(enc(d["I"].float(), d["V"]), d["A"], False)[0].float().mean(0)).cpu().numpy())
res["td"] = np.stack(td); res["R"] = np.stack([D[e]["R"].cpu().numpy() for e in evals]); res["evals"] = evals
for name, tr in (("expert_only", []), ("success", [S]), ("failure", [F]), ("both", [S, F])):
    for seed in range(3):
        l = run(tr, seed); qt, qs = Qof(); res[f"qt_{name}_{seed}"], res[f"qs_{name}_{seed}"] = qt, qs
        print(f"[two] {name} seed {seed} loss {l[0]:.3f} -> {l[1]:.3f}; dV(S) {qs[0].mean()-res['qs_base'][0].mean():+.3f} dV(F) {qs[1].mean()-res['qs_base'][1].mean():+.3f}", flush=True)
for nm, e in (("S", S), ("F", F)): res["img_" + nm] = D[e]["I"].cpu().numpy()
np.savez_compressed(a.out, **res); print("[two] saved", flush=True)
