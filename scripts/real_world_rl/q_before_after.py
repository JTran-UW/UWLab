"""Critic distribution at each recorded (s, a) of training episode k, before and after the post-episode-k update."""
import argparse, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--dir", "--out"): p.add_argument(k, required=True)
p.add_argument("--episodes", type=int, default=5)
a = p.parse_args(); dev = base.DEV; tmp = tempfile.mkdtemp(); T = 160
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")), **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
lr.load_init(a.init); alg = lr.alg; enc, crit = alg.encoder, alg.critic.critic
rb = torch.load(a.dir + "/replay_latest.pt", map_location="cpu", weights_only=False, mmap=True); assert int(rb["num_in_buffer"]) >= a.episodes * T
img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]
out = {"bins": np.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins)}
def load(j):  # critic after j update blocks
    c = torch.load(a.init if j == 0 else f"{a.dir}/model_{j-1}.pt", map_location="cpu", weights_only=False)
    if j: assert c["iter"] == j - 1, c["iter"]
    enc.load_state_dict(c["encoder_state_dict"]); alg.critic.load_state_dict(c["critic_state_dict"])
for e in range(a.episodes):
    s = slice(e * T, (e + 1) * T); I, X, U = img[s].to(dev).float(), st[s].to(dev).float(), rb["action"][s].to(dev).float(); R = rb["reward"][s].float().view(-1); ok = R > .05
    for tag, j in (("s", 0), ("b", e), ("a", e + 1)):
        load(j)
        with torch.no_grad(): q, inf = crit(enc(I, X), U, False)
        out[f"p{tag}{e}"], out[f"q{tag}{e}"] = inf["log_prob"].exp().float().mean(0).cpu().numpy(), q.float().mean(0).cpu().numpy()
    out[f"img{e}"], out[f"ok{e}"], out[f"r{e}"] = I.byte().cpu().numpy(), ok.numpy(), R.numpy()
    print("[ba] ep", e + 1, "success", bool(ok.any()), "first", int(ok.float().argmax()) if ok.any() else -1, "Q before %.2f after %.2f" % (out[f"qb{e}"].mean(), out[f"qa{e}"].mean()), "max|dQ| %.2f" % np.abs(out[f"qa{e}"] - out[f"qb{e}"]).max(), flush=True)
np.savez_compressed(a.out, **out)
