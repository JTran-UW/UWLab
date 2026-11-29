"""Does a lesson at one pre-grasp transfer to matching pre-grasps at other resets? (run5 critic / actor, recorded rollouts)"""
import argparse, os, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--rec", "--out"): p.add_argument(k, required=True)
p.add_argument("--src_sid", type=int, default=2221); p.add_argument("--src_t", type=int, default=30); p.add_argument("--n_src", type=int, default=40); p.add_argument("--steps", type=int, default=10)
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

snap=[copy.deepcopy(m.state_dict()) for m in (enc,act)]
def allp():
    M,S=[],[]
    with torch.no_grad():
        for e in range(E):
            m,sd=act.get_mean_and_std(feat(torch.tensor([[e,t] for t in range(T)],device=dev)),training=False); M.append(m.cpu().numpy()); S.append(sd.cpu().numpy())
    return np.stack(M),np.stack(S)
m0,s0=allp(); src=int(np.where(d["sid"]==a.src_sid)[0][0]); ix=torch.tensor([[src,a.src_t]],device=dev); out=dict(m0=m0,s0=s0,rel=rel,ax=ax,pg=pg,held=held,first=first,ee=ee,src=src,src_t=a.src_t)
N=torch.distributions.Normal(0.,1.)
for name,j in (("close",6),("down",2)):
    for mod,sdict in zip((enc,act),snap): mod.load_state_dict(sdict)
    opt=torch.optim.Adam([*enc.parameters(),*act.parameters()],lr=5e-6); n=0; tr=[]
    p0=None
    while n<400:
        m,sd=act.get_mean_and_std(feat(ix),training=False); lp=torch.log(N.cdf(-m[:,j]/sd[:,j]).clamp_min(1e-30)); pr=float(lp.exp())
        if p0 is None: p0=pr
        tr.append(pr)
        if pr>min(.95,p0+.5) : break
        (-(N.log_prob(m[:,j]/sd[:,j])*0-m[:,j].mul(-1)/sd[:,j].detach()).mean() if pr<1e-3 else -lp.mean()).backward(); opt.step(); opt.zero_grad(); n+=1
    m1,s1=allp(); out[f"m_{name}"],out[f"s_{name}"]=m1,s1
    print(f"[viz] {name}: source {a.src_sid}@{a.src_t} P {p0:.4f} -> {tr[-1]:.3f} in {n} Adam steps",flush=True)
np.savez_compressed(a.out,**out)
