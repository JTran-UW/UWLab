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
lr.load_init(a.init); alg = lr.alg; enc, act, crit = alg.encoder, alg.actor, alg.critic.critic; fenc, fact = copy.deepcopy(enc), copy.deepcopy(act); T, K = 160, 64
cks = sorted(glob.glob(a.dir + "/model_*.pt"), key=lambda q: int(re.findall(r"model_(\d+)", q)[0]))
rb = torch.load(a.dir + "/replay_latest.pt", map_location="cpu", weights_only=False, mmap=True); E = int(rb["num_in_buffer"]) // T; R = rb["reward"][:E*T].float().view(E, T); ok = R > .05
sel = np.unique(np.linspace(0, E - 1, 40).astype(int)); img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]
D = [(img[e*T:(e+1)*T].to(dev).float(), st[e*T:(e+1)*T].to(dev).float(), rb["action"][e*T:(e+1)*T].to(dev).float()) for e in sel]
pre = np.stack([(np.arange(T) >= 10) & (np.arange(T) < (int(ok[e].float().argmax()) if ok[e].any() else T)) for e in sel])

from uwlab_rl.flashsac.rgb import AdvantageHead
def polstats(ac, ae, I, X):
    x = ac.embedder(ae(I, X), False)
    for b in ac.encoder: x = b(x, False)
    x = ac.post_norm(x); m, sd = ac.predictor.get_mean_and_std(x, False); return x.float(), m.float(), sd.float()
g = torch.Generator(device=dev).manual_seed(0); cor0 = []
with torch.no_grad():
    base = []
    for I, X, U in D:
        m, sd = fact.get_mean_and_std(fenc(I, X), training=False); z = torch.randn((K, *m.shape), device=dev, generator=g); s_ = torch.tanh(m[None] + sd[None]*z); f = fenc(I, X)
        base.append((s_, crit(f[None].expand(K,-1,-1).reshape(-1, f.shape[-1]), s_.reshape(-1,7), False)[0].float().mean(0).view(K, T)))
for q in cks:
    c = torch.load(q, map_location="cpu", weights_only=False); enc.load_state_dict(c["encoder_state_dict"]); alg.critic.load_state_dict(c["critic_state_dict"]); cr, Vs, As, Rs, Es, ok_ = [], [], [], [], [], []
    with torch.no_grad():
        for (s_, q0), (I, X, U), p_ in zip(base, D, pre):
            f = enc(I, X); q1 = crit(f[None].expand(K,-1,-1).reshape(-1, f.shape[-1]), s_.reshape(-1,7), False)[0].float().mean(0).view(K, T)
            z0, z1 = [x - x.mean(0) for x in (q0, q1)]; cr.append(((z0*z1).sum(0)/(z0.norm(dim=0)*z1.norm(dim=0)+1e-9)).cpu().numpy()[p_])
        print(f"[r3] {os.path.basename(a.dir)} ep {os.path.basename(q)}: action-ranking corr with Q_sim within state {np.concatenate(cr).mean():+.2f}", flush=True)
    if "split_adv_head" in c:
        ac = copy.deepcopy(act); ac.load_state_dict(c["awac_ref_actor"]); ae = copy.deepcopy(enc); ae.load_state_dict(c["awac_ref_encoder"]); h = AdvantageHead(act.post_norm.weight.shape[0], 7).to(dev); h.load_state_dict(c["split_adv_head"])
        with torch.no_grad():
            for (I, X, U), p_ in zip(D, pre):
                x, m, sd = polstats(ac, ae, I, X); e_ = ((torch.atanh(U.clamp(-.999, .999)) - m) / sd); z = torch.randn(32, *e_.shape, device=dev); A = h(x, e_.clamp(-5, 5), torch.cat([z, -z])); As.append(A.cpu().numpy()[p_]); Es.append(e_.cpu().numpy()[p_])
        A, E_ = np.concatenate(As), np.concatenate(Es); per = lambda n: np.concatenate([x for x, k in zip(As, range(len(As))) if (k >= len(As)-n)])
        print(f"[r3]   A on replay rows: mean {A.mean():+.4f} sd {A.std():.3f} | eps of replay actions vs ref policy: mean |mean| {np.abs(E_.mean(0)).mean():.2f} sd {E_.std(0).mean():.2f} frac|eps|>3 {(np.abs(E_)>3).mean():.3f}; oldest 10 eps sd {np.concatenate(Es[:10]).std():.2f} newest {np.concatenate(Es[-10:]).std():.2f}", flush=True)
