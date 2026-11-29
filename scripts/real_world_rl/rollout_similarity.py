"""Internal states of run5 for a few replay episodes (encoder output, actor last hidden), + mean/std over many episodes."""
import argparse, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_real_world_rl as base
import numpy as np, torch
from learner import Learner
p = argparse.ArgumentParser()
for k in ("--init", "--agent_yaml", "--replay", "--out"): p.add_argument(k, required=True)
a = p.parse_args(); tmp = tempfile.mkdtemp()
lr = Learner(tempfile.mkdtemp(dir=tmp), base.recipe_cfg(a.agent_yaml, base.harness.make_expert_buffer(os.path.join(tmp, "e.pt")),
             **{"algorithm.replay_buffer_size": 4096}), None, device=base.DEV, utd=1.0)
lr.load_init(a.init); alg = lr.alg
enc, act = alg.encoder.eval(), alg.actor.eval()
rb = torch.load(a.replay, map_location="cpu", weights_only=False, mmap=True)
T = 160; E = int(rb["num_in_buffer"]) // T
img, st = rb["observation"][alg.image_group], rb["observation"][alg.state_group]
r = rb["reward"][:E * T].float().view(E, T); ok = r > 0.05
hid = {}
act.post_norm.register_forward_hook(lambda m, i, o: hid.__setitem__("h", o))
def run(e):
    s = slice(e * T, (e + 1) * T)
    with torch.no_grad():
        f = enc(img[s].to(base.DEV).float(), st[s].to(base.DEV).float())
        mean, _ = act.get_mean_and_std(f, training=False)
    return f.cpu(), hid["h"].cpu(), torch.tanh(mean).cpu()
succ = [e for e in range(E) if ok[e].any()]; fail = [e for e in range(E) if not ok[e].any()]
sel = succ[:40] + fail[:40]
D = {e: run(e) for e in sel}
np.savez_compressed(a.out, succ=succ[:40], fail=fail[:40], first=[int(ok[e].float().argmax()) for e in succ[:40]],
    f=np.stack([D[e][0] for e in sel]), h=np.stack([D[e][1] for e in sel]), mu=np.stack([D[e][2] for e in sel]),
    grip=np.stack([rb["action"][e*T:(e+1)*T, 6].numpy() for e in sel]), img=np.stack([img[e*T:(e+1)*T].numpy() for e in sel[:2] + sel[40:41]]))
print("[sim] saved", len(sel), "episodes; hidden", D[sel[0]][1].shape, flush=True)
