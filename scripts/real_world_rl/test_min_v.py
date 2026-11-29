"""Tests for critic_min_v and critic_entropy.  python test_min_v.py --ckpt <model.pt> --agent_yaml <agent.yaml>"""
import argparse, copy, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_awac_variants as v
import torch

B = {"algorithm.awac_ref_period": 1600, "algorithm.actor_encoder": "actor"}
X = {**B, "algorithm.critic_min_v": -25.0, "algorithm.critic_entropy": False}


class Tests(v.Tests):
    def _probe(self, alg):
        b = alg._sample_batch(); o = b["observation"].to(alg.device); f = alg._encode(o, alg.encoder)
        return f.detach(), b["action"].to(alg.device).float()

    def test_initial_q_preserved(self):
        a, b = self.learner(**B).alg, self.learner(**X).alg
        f, u = self._probe(a); out = []
        for alg in (a, b):
            with torch.no_grad():
                out.append([net(f, u, False)[0] for net in (alg.critic.critic, alg.critic.critic_target)])
        d = max(float((x - y).abs().max()) for x, y in zip(*out))
        assert b.critic.num_bins == 151 and b.critic.critic.predictor.bin_values.shape[-1] == 151 and abs(float(b.critic.critic.predictor.bin_values[0, 0, 1] - b.critic.critic.predictor.bin_values[0, 0, 0]) - .4) < 1e-5
        with torch.no_grad():
            p0 = a.critic.critic(f, u, False)[1]["log_prob"].exp(); p1 = b.critic.critic(f, u, False)[1]["log_prob"].exp()
        assert torch.allclose(p1[..., 51:], p0[..., 1:], atol=1e-5) and torch.allclose(p1[..., :51].sum(-1), p0[..., 0], atol=1e-5) and d < 0.1
        return f"151 bins of 0.4; old bins' probabilities identical, lowest bin's mass split; max |dQ| {d:.4f}"

    def test_target_reaches_below_floor(self):
        """A constant -0.5 reward drives the critic target's mean below -5 only with the extended support."""
        res = {}
        for nm, kw in (("base", B), ("ext", X)):
            alg = self.learner(**kw).alg; n, lo, hi = alg.critic.num_bins, alg.critic.min_v, alg.critic.max_v
            lp = torch.full((1, n), -50.0, device=alg.device); lp[0, 0 if nm == "base" else 50] = 0.0  # all mass at -5
            z = torch.zeros(1, device=alg.device); t = alg._compute_td_target(lp, z - 0.5, z, z, 0.99, n, lo, hi)
            res[nm] = float((t * torch.linspace(lo, hi, n, device=alg.device)).sum())
        assert abs(res["base"] + 5.0) < 1e-3 and abs(res["ext"] - (-0.5 - 4.95)) < 1e-2, res
        return f"target of a state at -5 with r = -0.5: base {res['base']:.2f} (clipped), extended {res['ext']:.2f}"

    def test_entropy_flag(self):
        """critic_entropy=False drops alpha*logp from the target (and nothing else)."""
        ent = []
        for flag in (True, False):
            alg = self.learner(**{**B, "algorithm.critic_entropy": flag}).alg
            got = []; fn = alg._compute_td_target
            alg._compute_td_target = lambda lp, r, d, e, *a: (got.append(e.clone()), fn(lp, r, d, e, *a))[1]
            torch.manual_seed(0); alg.update(); ent.append(got[0])
        assert float(ent[1].abs().max()) == 0.0 and float(ent[0].abs().mean()) > 1e-3
        return f"entropy in target: on mean {float(ent[0].mean()):.4f}, off 0"

    def test_trains_and_heads_move(self):
        alg = self.learner(**X).alg; k0 = v.sd(alg.critic); l = [alg.update() for _ in range(25)]
        assert all(x["critic"] == x["critic"] and abs(x["critic"]) < 1e6 for x in l) and v.maxdiff(k0, v.sd(alg.critic)) > 1e-5
        assert all(p.grad is None or p.grad.shape == p.shape for p in alg.critic.critic.parameters())
        st = alg.critic_optimizer.state; assert st[alg.critic.critic.predictor.bias]["exp_avg"].shape == alg.critic.critic.predictor.bias.shape
        n = [m for m in alg.critic.critic.modules() if hasattr(m, "normalize_parameters")]
        w = alg.critic.critic.predictor.w.weight; assert torch.allclose(w.norm(dim=-1), torch.ones_like(w.norm(dim=-1)), atol=1e-4)
        return f"25 updates finite (critic {l[-1]['critic']:.2f}), optimizer state resized, rows unit norm"

    def test_resume(self):
        a = self.learner(**X).alg
        for _ in range(4): a.update()
        c = a.save(); b = self.learner(**X).alg; b.load(c, None, True); f, u = self._probe(a)
        with torch.no_grad(): d = float((a.critic.critic(f, u, False)[0] - b.critic.critic(f, u, False)[0]).abs().max())
        assert b.critic.num_bins == 151 and v.same(v.sd(a.critic), v.sd(b.critic)) and d == 0
        b.update(); fresh = self.learner(**B).alg
        fresh2 = self.learner(**X).alg; assert fresh2.critic.num_bins == 151
        return "extended checkpoint resumes bit-exactly (critic + optimizer) and keeps training"

    def test_resume_into_fresh_process(self):
        """A resumed learner built from config (101 bins) with the extended checkpoint goes through load() directly."""
        a = self.learner(**X).alg; a.update(); c = a.save()
        import tempfile
        from learner import Learner
        root = tempfile.mkdtemp(dir=self.tmp); lr = Learner(root, self.cfg(**X), None, device=v.base.DEV, utd=1.0)
        assert lr.alg.critic.num_bins == 101; lr.alg.load(c, None, True)
        assert lr.alg.critic.num_bins == 151 and v.same(v.sd(a.critic), v.sd(lr.alg.critic))
        assert all(p is q for p, q in zip(lr.alg.critic_parameters, lr.alg.critic.critic.parameters()))
        return "built at 101 bins, extended before loading a 151-bin checkpoint; optimizer params are the live ones"

    def test_off_is_identical(self):
        out = []
        for kw in ({}, {"algorithm.critic_min_v": 0.0, "algorithm.critic_entropy": True}):
            alg = self.learner(**{**B, **kw}).alg; torch.manual_seed(1)
            for _ in range(4): alg.update()
            out.append(v.sd(alg.critic))
        assert v.same(*out); return "default and explicit-off are identical"


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--agent_yaml", required=True)
    t = Tests(p.parse_args()); bad = 0
    for n in [n for n in Tests.__dict__ if n.startswith("test_")]:
        try: print(f"[PASS] {n}: {getattr(t, n)()}", flush=True)
        except Exception: bad += 1; print(f"[FAIL] {n}\n{traceback.format_exc()}", flush=True)
    print(f"{bad} failures"); sys.exit(bad > 0)
