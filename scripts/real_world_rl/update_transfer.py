"""Does a lesson at one pre-grasp transfer to matching pre-grasps at other resets? (run5 critic / actor, recorded rollouts)"""
import argparse, os, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--rec", "--out"): p.add_argument(k, required=True)
p.add_argument("--n_src", type=int, default=40); p.add_argument("--steps", type=int, default=10)
a = p.parse_args(); dev = base.DEV; tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")),
             **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
lr.load_init(a.init); alg = lr.alg; enc, act, crit = alg.encoder, alg.actor, alg.critic.critic
d = dict(np.load(a.rec)); E, T = d["ok"].shape
def aa2R(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9; k = v / th; th = th[..., None]
    K = np.zeros(v.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
ee, R = d["vs"][..., 13:16].astype(float), aa2R(d["vs"][..., 16:19].astype(float)); peg = d["peg"][..., :3].astype(float); q = d["peg"][..., 3:].astype(float)
x, y, z, w = [q[..., i] for i in range(4)]; zax = np.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], -1)
held = peg[..., 2] > 0.05
A = np.concatenate([np.tile(np.eye(3), (held.sum(), 1, 1)), R[held]], 2).reshape(-1, 6); sol, *_ = np.linalg.lstsq(A, (peg[held] - ee[held]).reshape(-1), rcond=None)
res = np.abs((A @ sol) - (peg[held] - ee[held]).reshape(-1)); print(f"[xfer] frame fit on {held.sum()} held frames: base shift {sol[:3].round(3)} tool offset {sol[3:].round(3)} |res| median {np.median(res)*100:.1f} cm", flush=True)
rel = np.einsum("etij,eti->etj", R, peg - ee - sol[:3]) - sol[3:]; ax = np.einsum("etij,eti->etj", R, zax)
first = np.where(d["ok"].any(1), d["ok"].argmax(1), T); tt = np.arange(T)[None].repeat(E, 0); pre_seat = tt < first[:, None]
openg = d["mu"][..., 6] > 0
pg = pre_seat & (~held) & (peg[..., 2] < 0.03) & (np.linalg.norm(rel, axis=-1) < 0.10) & openg
carry = pre_seat & held
print(f"[xfer] pre-grasp states {pg.sum()} in {pg.any(1).sum()} eps; carry {carry.sum()}; mean |rel| {np.linalg.norm(rel[pg],axis=-1).mean()*100:.1f} cm", flush=True)
img = torch.tensor(d["img"], device=dev); vs = torch.tensor(d["vs"], device=dev).float()
def feat(idx):
    return enc(img[idx[:, 0], idx[:, 1]].float(), vs[idx[:, 0], idx[:, 1]])
def Q(f, ac): return crit(f, ac, False)[0].float().mean(0)
hid = {}; crit.post_norm.register_forward_hook(lambda m, i, o: hid.__setitem__("h", o))
P = np.argwhere(pg); rng = np.random.default_rng(0)
with torch.no_grad():  # hidden of critic at (s, mean action)
    H = []
    for e in range(E):
        ix = torch.tensor([[e, t] for t in range(T)], device=dev); f = feat(ix); mu = torch.tanh(act.get_mean_and_std(f, training=False)[0]); Q(f, mu); H.append(hid["h"].permute(1, 0, 2).reshape(T, -1).cpu().numpy())
snap = [copy.deepcopy(m.state_dict()) for m in (enc, crit, act)]
def restore():
    for m, s in zip((enc, crit, act), snap): m.load_state_dict(s)
def variants(f, dim, kind):
    mu = torch.tanh(act.get_mean_and_std(f, training=False)[0]).detach()
    up, dn = mu.clone(), mu.clone()
    if kind == "grip": up[:, 6], dn[:, 6] = -0.7, 0.7
    else: up[:, 2], dn[:, 2] = (mu[:, 2] - 0.3).clamp(-.99, .99), (mu[:, 2] + 0.3).clamp(-.99, .99)
    return mu, up, dn
out = {}
for kind in ("grip", "z"):
    rows = []
    for si in rng.permutation(len(P)):
        e, t = P[si]; dr = np.linalg.norm(rel - rel[e, t], axis=-1); ang = np.degrees(np.arccos(np.clip(np.abs((ax * ax[e, t]).sum(-1)), 0, 1)))
        other = np.arange(E)[:, None] != e
        g = {"same_ep_adjacent": (~other) & (np.abs(tt - t) == 1), "match": pg & other & (dr < 0.02) & (ang < 20), "unmatched_pregrasp": pg & other & ((dr > 0.05) | (ang > 50)),
             "near_abs_unmatched": pg & other & (np.linalg.norm(ee - ee[e, t], axis=-1) < 0.06) & ((dr > 0.04) | (ang > 50)), "carry": carry & other}
        if g["match"].sum() < 3: continue
        ids = {}
        for k, m in g.items():
            c = np.argwhere(m); ids[k] = c[rng.permutation(len(c))[:40]]
        D = np.concatenate([[[e, t]]] + [v for v in ids.values()]); dt = torch.tensor(D, device=dev); lab = ["src"] + [k for k, v in ids.items() for _ in range(len(v))]
        rec = {"n": {k: len(v) for k, v in ids.items()}}
        restore()
        with torch.no_grad():
            f = feat(dt); mu, up, dn = variants(f, 0, kind); base_m = torch.atanh(mu.clamp(-.999, .999)); q0 = [Q(f, v) for v in (mu, up, dn)]
        for lesson in ("contrast", "raise"):
            restore(); opt = torch.optim.Adam([*enc.parameters(), *crit.parameters()], lr=3e-5); s1 = dt[:1]
            for _ in range(a.steps):
                fs = feat(s1); qu, qd = Q(fs, up[:1]), Q(fs, dn[:1])
                L = ((qu - qd) - (q0[1][:1] - q0[2][:1] + 0.5)).pow(2).mean() if lesson == "contrast" else (qu - (q0[1][:1] + 0.5)).pow(2).mean()
                opt.zero_grad(); L.backward(); opt.step()
            with torch.no_grad():
                f1 = feat(dt); q1 = [Q(f1, v) for v in (mu, up, dn)]; dq = [(x1 - x0).cpu().numpy() for x1, x0 in zip(q1, q0)]
            rec[lesson] = {"dC": dq[1] - dq[2], "dUp": dq[1], "dMu": dq[0], "dDn": dq[2]}
        restore(); opt = torch.optim.Adam([*enc.parameters(), *act.parameters()], lr=5e-6); j = 6 if kind == "grip" else 2; sg = -1.0
        for _ in range(a.steps):
            m = act.get_mean_and_std(feat(dt[:1]), training=False)[0]; L = -(sg * m[:, j]).mean(); opt.zero_grad(); L.backward(); opt.step()
        with torch.no_grad():
            m1 = act.get_mean_and_std(feat(dt), training=False)[0]; rec["actor"] = (sg * (m1 - base_m)[:, j]).cpu().numpy()
        rec["lab"] = np.array(lab); rows.append(rec)
        if len(rows) >= a.n_src: break
    print(f"[xfer] === lesson '{kind}': {len(rows)} source pre-grasps; mean group sizes " + str({k: round(float(np.mean([r['n'][k] for r in rows])), 1) for k in rows[0]['n']}), flush=True)
    def summ(get, name, denom=lambda r: None):
        txt = []
        for k in ("same_ep_adjacent", "match", "near_abs_unmatched", "unmatched_pregrasp", "carry"):
            v = []
            for r in rows:
                x_ = get(r); m = r["lab"] == k
                if m.sum() and abs(x_[0]) > 1e-4: v.append(x_[m].mean() / x_[0])
            b = [np.mean(rng.choice(v, len(v))) for _ in range(1000)] if v else [np.nan]
            txt.append(f"{k} {np.mean(v):+.2f} [{np.quantile(b,.025):+.2f},{np.quantile(b,.975):+.2f}]")
        print(f"[xfer] {name:46s} src change {np.mean([get(r)[0] for r in rows]):+.3f} | transfer fraction: " + " | ".join(txt), flush=True)
    summ(lambda r: r["contrast"]["dC"], "critic, contrast lesson: d[Q(up)-Q(dn)]")
    summ(lambda r: r["raise"]["dUp"], "critic, raise lesson: dQ(up)")
    summ(lambda r: r["raise"]["dC"], "critic, raise lesson: d[Q(up)-Q(dn)]")
    print("[xfer]   raise lesson at source: dQ(up) %+.3f dQ(mean) %+.3f dQ(dn) %+.3f ; at matches: %+.3f %+.3f %+.3f" % (*[np.mean([r["raise"][k][0] for r in rows]) for k in ("dUp", "dMu", "dDn")], *[np.mean([r["raise"][k][r["lab"] == "match"].mean() for r in rows]) for k in ("dUp", "dMu", "dDn")]), flush=True)
    summ(lambda r: r["actor"], "actor, push mean: d(mean dim)")
np.savez_compressed(a.out, H=np.stack(H), pg=pg, rel=rel, ax=ax, first=first)
