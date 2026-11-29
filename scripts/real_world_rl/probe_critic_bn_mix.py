"""CrossQ-style critic (training-mode BatchNorm): how much does Q on FIXED target-domain rows change with the rest of the
batch (pretraining-like 5% expert rows vs the finetune's 75%)? Uses the init (run5) encoder + critic, no training.

    python probe_critic_bn_mix.py --init <model.pt> --agent_yaml <agent.yaml> --replay <run>/replay_latest.pt --expert <rb.pt>
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base  # noqa: E402

import torch  # noqa: E402

from learner import Learner  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--init", required=True)
p.add_argument("--agent_yaml", required=True)
p.add_argument("--replay", required=True)
p.add_argument("--expert", required=True)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--probe", type=int, default=128)
p.add_argument("--draws", type=int, default=8)
a = p.parse_args()
dev = base.DEV
tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")),
             **{"algorithm.replay_buffer_size": 4096}), None, device=dev, utd=1.0)
lr.load_init(a.init)
alg = lr.alg
enc, critic = alg.encoder.eval(), alg.critic
g = torch.Generator().manual_seed(0)


def rows(path, n, lo=0, hi=None):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    obs = d["observation"]
    N = int(d.get("num_in_buffer", obs["image"].shape[0]))
    hi = N if hi is None else min(hi, N)
    idx = (torch.randperm(hi - lo, generator=g)[:n] + lo).sort().values
    return obs["image"][idx].clone(), obs["vision_state"][idx].clone(), d["action"][idx].clone()


on_img, on_st, on_act = rows(a.replay, 4096, 0, 25 * 160)  # target-domain rows from the first 25 episodes
ex_img, ex_st, ex_act = rows(a.expert, 4096)
print(f"[probe] online rows {tuple(on_img.shape)}, expert rows {tuple(ex_img.shape)}", flush=True)

with torch.no_grad():
    def feat(img, st):
        return torch.cat([enc(img[i:i + 512].to(dev).float(), st[i:i + 512].to(dev).float()) for i in range(0, len(img), 512)])
    f_on, f_ex = feat(on_img, on_st), feat(ex_img, ex_st)
    a_on, a_ex = on_act.to(dev), ex_act.to(dev)
    P = a.probe
    fp, ap = f_on[:P], a_on[:P]  # the fixed probe rows
    # an alternative action at the same probe states, to see whether action RANKINGS move too
    ap2 = (ap + 0.2 * torch.randn(ap.shape, generator=g).to(dev)).clamp(-1, 1)

    def q_in_batch(ratio, alt=False):
        n_exp = round(ratio * a.batch)
        n_fill = a.batch - P - n_exp
        assert n_fill >= 0
        i_on = torch.randperm(len(f_on) - P, generator=g)[:n_fill].to(dev) + P
        i_ex = torch.randperm(len(f_ex), generator=g)[:n_exp].to(dev)
        F_ = torch.cat([fp, f_on[i_on], f_ex[i_ex]])
        A_ = torch.cat([ap2 if alt else ap, a_on[i_on], a_ex[i_ex]])
        qs, _ = critic.evaluate(F_, A_, training=True)
        return qs.float().mean(0)[:P]

    qe, _ = critic.evaluate(fp, ap, training=False)
    q_eval = qe.float().mean(0)
    res = {}
    for r in (0.05, 0.25, 0.75):
        res[r] = torch.stack([q_in_batch(r) for _ in range(a.draws)])
        res[(r, "alt")] = torch.stack([q_in_batch(r, alt=True) for _ in range(a.draws)])
    print(f"[probe] Q on {P} fixed target rows: spread across rows (std) {float(res[0.05].mean(0).std()):.3f}; "
          f"eval-mode (running stats) mean {float(q_eval.mean()):.3f}")
    for r in (0.05, 0.25, 0.75):
        m = res[r].mean(0)
        print(f"  expert {r:.2f}: mean Q {float(m.mean()):+.3f} | |Q - Q(5%)| mean {float((m - res[0.05].mean(0)).abs().mean()):.3f}"
              f" | |Q - eval-mode| {float((m - q_eval).abs().mean()):.3f} | draw-to-draw std {float(res[r].std(0).mean()):.3f}"
              f" | corr with 5% {float(torch.corrcoef(torch.stack([m, res[0.05].mean(0)]))[0, 1]):.3f}")
    d5 = (res[0.05] - res[(0.05, "alt")]).mean(0)
    d75 = (res[0.75] - res[(0.75, "alt")]).mean(0)
    print(f"  action contrast Q(s,a) - Q(s,a+0.2 noise): std {float(d5.std()):.3f} @5% vs {float(d75.std()):.3f} @75%; "
          f"|change| {float((d75 - d5).abs().mean()):.3f}; sign agreement {float(((d5 > 0) == (d75 > 0)).float().mean()):.2f}; "
          f"corr {float(torch.corrcoef(torch.stack([d5, d75]))[0, 1]):.3f}")
