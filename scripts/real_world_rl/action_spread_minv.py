"""Within-state spread of Q over policy actions for every checkpoint of a finetuning run, on that run's own replay states."""
import argparse, glob, os, re, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--dir", "--out"): p.add_argument(k, required=True)
a = p.parse_args(); dev = base.DEV; tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")), **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
lr.load_init(a.init); alg = lr.alg; alg.critic_min_v = -25.0; alg._extend_support(); enc, act, crit = alg.encoder, alg.actor, alg.critic.critic; fenc, fact = copy.deepcopy(enc), copy.deepcopy(act); T, K = 160, 64
cks = sorted(glob.glob(a.dir + "/model_*.pt"), key=lambda q: int(re.findall(r"model_(\d+)", q)[0]))
rb = torch.load(a.dir + "/replay_latest.pt", map_location="cpu", weights_only=False, mmap=True); E = int(rb["num_in_buffer"]) // T; R = rb["reward"][:E*T].float().view(E, T); ok = R > .05
sel = np.unique(np.linspace(0, E - 1, 40).astype(int)); img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]
D = [(img[e*T:(e+1)*T].to(dev).float(), st[e*T:(e+1)*T].to(dev).float(), rb["action"][e*T:(e+1)*T].to(dev).float()) for e in sel]
pre = np.stack([(np.arange(T) >= 10) & (np.arange(T) < (int(ok[e].float().argmax()) if ok[e].any() else T)) for e in sel])
def spread(ae, ac):
    S, A, V = [], [], []
    g = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad():
        for I, X, U in D:
            m, sd = ac.get_mean_and_std(ae(I, X), training=False); s = torch.tanh(m[None] + sd[None] * torch.randn((K, *m.shape), device=dev, generator=g)); f = enc(I, X)
            q = crit(f[None].expand(K, -1, -1).reshape(-1, f.shape[-1]), s.reshape(-1, 7), False)[0].float().mean(0).view(K, T); qt = crit(f, U, False)[0].float().mean(0)
            S.append(q.std(0).cpu().numpy()); A.append((qt - q.mean(0)).cpu().numpy()); V.append(q.mean(0).cpu().numpy())
    return np.stack(S), np.stack(A), np.stack(V)
out = {"eps": [], "pre": pre, "E": E}; rows = []
def rec(ep, ae, ac):
    S, A, V = spread(ae, ac); Sb, Ab, _ = spread(fenc, fact); out["eps"].append(ep); rows.append((S, A, V, Sb))
    s, sb = S[pre], Sb[pre]; print(f"[sp] {os.path.basename(a.dir)} ep {ep:3d} own-policy sd median {np.median(s):.4f} mean {s.mean():.4f} frac<.005 {(s<.005).mean():.2f} | base-policy sd median {np.median(sb):.4f} frac<.005 {(sb<.005).mean():.2f} | sd(A taken) {A[pre].std():.3f} | V sd {V[pre].std():.2f}", flush=True)
rec(0, fenc, fact)
for q in cks:
    c = torch.load(q, map_location="cpu", weights_only=False); enc.load_state_dict(c["encoder_state_dict"]); alg.critic.load_state_dict(c["critic_state_dict"]); ac = copy.deepcopy(act); ac.load_state_dict(c["actor_state_dict"]); ae = copy.deepcopy(enc); ae.load_state_dict(c.get("actor_encoder_state_dict", c["encoder_state_dict"]))
    rec(int(re.findall(r"model_(\d+)", q)[0]), ae, ac)
for i, n in enumerate(("S", "A", "V", "Sb")): out[n] = np.stack([r[i] for r in rows])
np.savez_compressed(a.out, **out)
