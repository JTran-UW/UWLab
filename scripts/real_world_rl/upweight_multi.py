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

img=torch.tensor(d["img"],device=dev); vs=torch.tensor(d["vs"],device=dev).float()
def ps(e,t):
    i=torch.tensor([[e,t]],device=dev); return act.get_mean_and_std(enc(img[i[:,0],i[:,1]].float(),vs[i[:,0],i[:,1]]),training=False)

ix=lambda i:int(np.where(d["sid"]==i)[0][0]); S=(ix(2221),30); E,T=d["ok"].shape
def allp():
    M,Z=[],[]
    with torch.no_grad():
        for e in range(E):
            m,sd=act.get_mean_and_std(enc(img[e].float(),vs[e]),training=False); M.append(m.cpu().numpy()); Z.append(sd.cpu().numpy())
    return np.stack(M),np.stack(Z)
with torch.no_grad(): m0,s0=ps(*S)
A0=allp(); sg=torch.tensor([[1,-1,1,-1,1,-1,-1.]],device=dev); u=m0+1.5*sg*s0
opt=torch.optim.Adam([*enc.parameters(),*act.parameters()],lr=5e-6)
for n in range(301):
    m,sd=ps(*S); frac=float(((m-m0)/s0*sg).mean()/1.5)
    if frac>0.6: break
    L=(0.5*((u-m)/sd)**2+torch.log(sd)).sum(); opt.zero_grad(); L.backward(); opt.step()
A1=allp(); print("[viz] steps",n,"frac",frac,flush=True)
np.savez(a.out,m0=A0[0],s0=A0[1],m1=A1[0],s1=A1[1],u=u.cpu().numpy()[0],n=n)
