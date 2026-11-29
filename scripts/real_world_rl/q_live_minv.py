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
img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]
out = {"bins": np.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins)}
for e in (0, 25, 50, 149):
    ae, ac = fenc, fact
    if e:
        c = torch.load(f"{a.dir}/model_{e}.pt", map_location="cpu", weights_only=False); enc.load_state_dict(c["encoder_state_dict"]); alg.critic.load_state_dict(c["critic_state_dict"])
        ac = copy.deepcopy(act); ac.load_state_dict(c["actor_state_dict"]); ae = copy.deepcopy(enc); ae.load_state_dict(c.get("actor_encoder_state_dict", c["encoder_state_dict"]))
    I, X, U = img[e*T:(e+1)*T].to(dev).float(), st[e*T:(e+1)*T].to(dev).float(), rb["action"][e*T:(e+1)*T].to(dev).float()
    with torch.no_grad():
        f = enc(I, X); q, inf = crit(f, U, False); m, sd = ac.get_mean_and_std(ae(I, X), training=False)
        s_ = torch.tanh(m[None] + sd[None] * torch.randn((K, *m.shape), device=dev)); qs = crit(f[None].expand(K, -1, -1).reshape(-1, f.shape[-1]), s_.reshape(-1, 7), False)[0].float().mean(0).view(K, T)
    out[f"p{e}"], out[f"q{e}"], out[f"qs{e}"], out[f"img{e}"], out[f"ok{e}"], out[f"r{e}"] = inf["log_prob"].exp().float().mean(0).cpu().numpy(), q.float().mean(0).cpu().numpy(), qs.cpu().numpy(), I.byte().cpu().numpy(), ok[e].numpy(), R[e].numpy()
    print("[sp] ep", e, "success", bool(ok[e].any()), "first", int(ok[e].float().argmax()) if ok[e].any() else -1, "Q mean %.2f" % q.float().mean(), "spread med %.4f" % qs.std(0).median(), flush=True)
np.savez_compressed(a.out, **out)
