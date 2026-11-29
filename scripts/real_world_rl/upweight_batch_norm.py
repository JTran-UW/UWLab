"""Does a lesson at one pre-grasp transfer to matching pre-grasps at other resets? (run5 critic / actor, recorded rollouts)"""
import argparse, os, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--rec", "--out"): p.add_argument(k, required=True)
p.add_argument("--src_sid", type=int, default=2221); p.add_argument("--src_t", type=int, default=30); p.add_argument("--expert", required=True); p.add_argument("--n_src", type=int, default=40); p.add_argument("--steps", type=int, default=10)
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

NS=80; B=512; NE=384
snap=[copy.deepcopy(x.state_dict()) for x in (enc,act)]
X=torch.load(a.expert,map_location="cpu",mmap=True,weights_only=False); g=torch.Generator().manual_seed(0)
ei=torch.randperm(X["action"].shape[0],generator=g)[:8192].sort().values
ex_i,ex_v,ex_a=[t[ei].clone().to(dev) for t in (X["observation"]["image"],X["observation"]["vision_state"],X["action"])]
okk=d["ok"]; first=np.where(okk.any(1),okk.argmax(1),T); pre=np.arange(T)[None]<first[:,None]; pre[S]=False
on=torch.tensor(np.argwhere(pre),device=dev); rec=torch.tensor(d["a"],device=dev).float(); raw=lambda x: torch.atanh(x.clamp(-.999,.999))
print("[viz] online rows",len(on),"expert rows",len(ei),flush=True)
def renorm():
    with torch.no_grad():
        for mod in (enc,act):
            for q in mod.modules():
                if hasattr(q,"normalize_parameters"): q.normalize_parameters()
renorm(); A0=allp()
for _x,_s in zip((enc,act),snap): print("[viz] renorm max change", max(float((v-_s[kk]).abs().max()) for kk,v in _x.state_dict().items() if v.is_floating_point()),flush=True)
def run(k,seed):
    for mod,sd_ in zip((enc,act),snap): mod.load_state_dict(sd_)
    opt=torch.optim.Adam([*enc.parameters(),*act.parameters()],lr=5e-6); gg=torch.Generator(device=dev).manual_seed(seed); out={}
    si,sv=img[S][None].float(),vs[S][None]
    for n in range(1,NS+1):
        e=torch.randint(len(ex_i),(NE,),generator=gg,device=dev); o=on[torch.randint(len(on),(B-NE,),generator=gg,device=dev)]
        I=torch.cat([img[o[:,0],o[:,1]],ex_i[e]]).float(); V=torch.cat([vs[o[:,0],o[:,1]],ex_v[e]]); U=torch.cat([raw(rec[o[:,0],o[:,1]]),raw(ex_a[e])])
        if k>0: I[:k],V[:k],U[:k]=si,sv,u
        m,sd=act.get_mean_and_std(enc(I,V),training=False); L=(0.5*((U-m)/sd)**2+torch.log(sd)).sum(1).mean(); opt.zero_grad(); L.backward(); opt.step(); renorm()
        if n==1 and seed==0: print("[viz] k",k,"loss",float(L),flush=True)
        if n in (13,NS): out[n]=allp()
    return out
res={"m0":A0[0],"s0":A0[1],"u":u.cpu().numpy()[0]}
for seed in range(4):
    for k in (0,-1,1,5,25,512):
        o=run(max(k,0),seed)
        for n in o: res[f"m_{seed}_{k}_{n}"],res[f"s_{seed}_{k}_{n}"]=o[n]
    print("[viz] seed",seed,"done",flush=True)
np.savez_compressed(a.out,**res)
