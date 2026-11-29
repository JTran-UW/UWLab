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


NS,B,NE,DEL=160,512,384,float(os.environ.get("DEL","1.0"))
act.requires_grad_(False)
snap=[copy.deepcopy(x.state_dict()) for x in (enc,crit)]; fenc,fcrit=copy.deepcopy(enc).requires_grad_(False),copy.deepcopy(crit).requires_grad_(False)
X=torch.load(a.expert,map_location="cpu",mmap=True,weights_only=False); g=torch.Generator().manual_seed(0)
ei=torch.randperm(X["action"].shape[0],generator=g)[:8192].sort().values
ob,nb=X["observation"],X["next_observation"]
ei_,ev,en,env_=[t[ei].clone().to(dev) for t in (ob["image"],ob["vision_state"],nb["image"],nb["vision_state"])]; ea,er,ed=[X[k][ei].clone().to(dev).float() for k in ("action","reward","terminated")]
rn=alg.reward_normalizer; er=rn.normalize_rewards(er) if rn is not None else er
print("[viz] reward normalizer",rn is not None,"norm reward mean/max",float(er.mean()),float(er.max()),"raw max",float(X["reward"][ei].max()),"alpha",float(alg.temperature()),"gamma",alg.gamma,flush=True)
okk=d["ok"]; first=np.where(okk.any(1),okk.argmax(1),T); pre=np.arange(T)[None]<first[:,None]; pre[S]=False
held_out=np.zeros(E,bool); held_out[[ix(q) for q in (2221,1680,2896,1154,2303)]]=True
_r=np.random.default_rng(0); _o=np.where(~held_out)[0]; held_out[_r.permutation(_o)[:7]]=True
pre[held_out]=False
on=torch.tensor(np.argwhere(pre),device=dev); rec=torch.tensor(d["a"],device=dev).float()
bins,lo,hi=alg.critic.num_bins,alg.critic.min_v,alg.critic.max_v
def ev_(net,f,ac):
    q,i=net(f,ac,False); return q.float(),i["log_prob"].float()
Z=lambda n: torch.zeros(n,device=dev)
# fixed action sets per state (tanh space): mean, up, dn, 8 policy samples
ACT={}
with torch.no_grad():
    for e in range(E):
        f=fenc(img[e].float(),vs[e]); m,sd=act.get_mean_and_std(f,training=False); ge=torch.Generator(device=dev).manual_seed(e)
        ACT[e]=torch.tanh(torch.stack([m,m+1.5*sd*sg,m-1.5*sd*sg]+[m+sd*torch.randn(m.shape,device=dev,generator=ge) for _ in range(8)]))
CS=[(ix(2221),30)]+[(ix(a_),b_) for a_,b_ in [(1680, 21), (2896, 63), (1154, 141)]]+[(ix(2303),4)]
ort=torch.tensor([[1,1,-1,-1,0,0,0.]],device=dev); ort=ort*(sg.norm()/ort.norm())  # same length, orthogonal to the lesson direction
assert float((ort*sg).sum())==0.0
CF=[]
with torch.no_grad():
    for e,t in CS:
        f=fenc(img[e,t][None].float(),vs[e,t][None]); m,sd=act.get_mean_and_std(f,training=False); ge=torch.Generator(device=dev).manual_seed(e)
        CF.append(torch.tanh(torch.cat([m+1.5*sd*sg,m,m-1.5*sd*sg,m+1.5*sd*ort,m+sd*torch.randn(m.shape,device=dev,generator=ge)])))
def allq():
    with torch.no_grad():
        o=[]
        for (e,t),A in zip(CS,CF):
            f=enc(img[e,t][None].float(),vs[e,t][None]).expand(len(A),-1); q,lp=ev_(crit,f,A); o.append(lp.exp().cpu().numpy())
        return np.stack(o)   # (state, head, action, bins)
Q0=allq(); 0 and print("[viz] source Q mean/up/dn",Q0[:3,S[0],S[1]],"sd over samples",Q0[3:,S[0],S[1]].std(),"mean |Q| presteps",Q0[0][pre].mean(),Q0[0][pre].std(),flush=True)
def renorm():
    with torch.no_grad():
        for mod in (enc,crit):
            for q in mod.modules():
                if hasattr(q,"normalize_parameters"): q.normalize_parameters()
def shift(lp,r): return alg._compute_td_target(lp,r,Z(len(r)),Z(len(r)),1.0,bins,lo,hi)
su,sd_=ACT[S[0]][1,S[1]],ACT[S[0]][2,S[1]]
def run(kind,k,seed):
    for mod,s_ in zip((enc,crit),snap): mod.load_state_dict(s_)
    opt=torch.optim.Adam([*enc.parameters(),*crit.parameters()],lr=3e-5); gg=torch.Generator(device=dev).manual_seed(seed)
    out={}
    for n in range(1,NS+1):
        e=torch.randint(len(ei),(NE,),generator=gg,device=dev); o=on[torch.randint(len(on),(B-NE,),generator=gg,device=dev)]
        I=torch.cat([img[o[:,0],o[:,1]],ei_[e]]).float(); V=torch.cat([vs[o[:,0],o[:,1]],ev[e]]); A=torch.cat([rec[o[:,0],o[:,1]],ea[e]])
        with torch.no_grad():
            if k>0:
                I[:k],V[:k]=img[S][None].float(),vs[S][None]; A[:k]=su
                if kind=="contrast": A[k//2:k]=sd_
            f0=fenc(I[:B-NE],V[:B-NE]); q0,lp0=ev_(fcrit,f0,A[:B-NE]); tp=torch.stack([shift(lp0[j],Z(B-NE)) for j in range(lp0.shape[0])])
            if k>0:
                r=torch.full((k,),DEL,device=dev)
                if kind=="contrast": r[k//2:]=-DEL
                for j in range(lp0.shape[0]): tp[j,:k]=shift(lp0[j,:k],r)
            fn=fenc(en[e].float(),env_[e]); na,nlp=alg._actor_sample(fn,training=False); qn,lpn=ev_(fcrit,fn,na); ln=alg._select_min_q(qn,lpn)
            te=alg._compute_td_target(ln,er[e],ed[e],alg.temperature()*nlp,alg.gamma,bins,lo,hi)
            tgt=torch.cat([tp,te[None].expand(tp.shape[0],-1,-1)],1)
        _,lp=ev_(crit,enc(I,V),A); L=-(tgt*lp).sum(-1).mean(); opt.zero_grad(); L.backward(); opt.step(); renorm()
        if n in (40,NS): out[n]=allq()
    return out,float(L)
res={"Q0":Q0,"held_out":held_out}
import itertools
res["bins"]=np.linspace(lo,hi,bins)
for seed in range(3):
    for k in (0,1,25):
        o,l=run("success",k,seed); res[f"p_{k}_{seed}"]=o[NS]; print("[viz]",seed,k,"loss %.3f"%l,flush=True)
np.savez_compressed(a.out,**res)
