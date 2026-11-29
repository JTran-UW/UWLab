"""Tests for critic_image_shift and split_adv.  python test_split_adv.py --ckpt <model.pt> --agent_yaml <agent.yaml>"""
import argparse, copy, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_awac_variants as v
import torch
from uwlab_rl.flashsac.rgb import AdvantageHead, random_shift

SPLIT = {"algorithm.awac_ref_period": 1600, "algorithm.actor_encoder": "actor", "algorithm.split_adv": True}


class Tests(v.Tests):
    def test_shift_exact(self):
        """Every output is an exact integer translation, cameras shift independently, range = +-pad, pad range covered."""
        g = torch.arange(64 * 64).reshape(1, 1, 64, 64).float().expand(256, 6, 64, 64).clone()
        torch.manual_seed(0)
        o = random_shift(g, 2, 2)
        dy, dx = [], []
        for c in (0, 3):
            x = o[:, c, 32, 32] - (32 * 64 + 32)  # value offset = 64*dy + dx
            y = torch.round(x / 64); dy.append(y); dx.append(x - 64 * y)
            assert torch.equal(o[:, c], o[:, c + 1]) and torch.equal(o[:, c], o[:, c + 2])  # same shift within a camera
        assert set(torch.cat(dy).tolist()) == {-2, -1, 0, 1, 2} and set(torch.cat(dx).tolist()) == {-2, -1, 0, 1, 2}
        assert (dy[0] != dy[1]).any() and not torch.equal(dx[0], dx[1])
        k = 5; a, b = int(dy[0][k]), int(dx[0][k])
        assert torch.equal(o[k, 0, 4:60, 4:60], g[k, 0, 4 + a:60 + a, 4 + b:60 + b])
        return "exact translations, per-camera independent, full +-2 range"

    def test_centered_and_grad_isolated(self):
        """E_eps[A] = 0; a state-only target gives A no systematic fit while an eps-linear one is learned."""
        torch.manual_seed(0)
        h = torch.randn(512, 128)
        def fit(target):
            n = AdvantageHead(128, 7); o = torch.optim.AdamW(n.parameters(), lr=3e-4, weight_decay=1e-2)
            for _ in range(400):
                e = torch.randn(512, 7); z = torch.randn(16, 512, 7); l = (n(h, e, torch.cat([z, -z])) - target(h, e)).pow(2).mean()
                o.zero_grad(); l.backward(); o.step()
            e = torch.randn(512, 7); z = torch.randn(256, 512, 7)
            with torch.no_grad():
                return n, n(h, e, torch.cat([z, -z])), e
        n, a, _ = fit(lambda h, e: 2 * h[:, 0]); n2, a2, e2 = fit(lambda h, e: 0.5 * e[:, 3])
        zz = torch.randn(2048, 512, 7); z = torch.randn(256, 512, 7)
        with torch.no_grad():
            m = torch.stack([n2(h, zz[i], torch.cat([z, -z])) for i in range(0, 2048, 8)]).mean(0).abs().mean()
        c = torch.corrcoef(torch.stack([a2, 0.5 * e2[:, 3]]))[0, 1]
        assert a.std() < 0.2 and c > 0.9 and m < 0.06, (a.std(), c, m)
        return f"state-only target: A std {a.std():.3f} (target std 2); eps-linear target: corr {c:.3f}; |E_eps A| {m:.3f}"

    def test_zero_init_and_scope(self):
        """A starts at 0 (so AWAC weights are 1) and is trained by online rows; off = byte-identical baseline."""
        a0 = self.learner(**SPLIT).alg
        b = a0._sample_batch(); f = a0._encode(b["observation"].to(a0.device), a0.actor_encoder)
        a0._ref_actor.load_state_dict(a0.actor.state_dict()); a0._split_feat = f.detach()
        assert float(a0._split_awac_adv(b["action"].to(a0.device)).abs().max()) == 0.0
        w0 = copy.deepcopy(a0.adv_head.state_dict()); l = [a0.update() for _ in range(20)]
        moved = v.maxdiff(v.sd(a0.adv_head), {k: x.cpu() for k, x in w0.items()})
        assert moved > 1e-5 and all(k in l[-1] for k in ("split_adv_std", "split_corr"))
        assert all(abs(x["critic"]) < 1e6 and x["critic"] == x["critic"] for x in l)
        return f"A == 0 at start; head moved {moved:.4f}; losses finite, delta_std {l[-1]['split_delta_std']:.2f} corr {l[-1]['split_corr']:.2f}"

    def test_off_is_identical(self):
        out = []
        for kw in ({}, {"algorithm.split_adv": False, "algorithm.critic_image_shift": 0}):
            alg = self.learner(**{"algorithm.awac_ref_period": 1600, "algorithm.actor_encoder": "actor", **kw}).alg
            torch.manual_seed(1)
            for _ in range(4): alg.update()
            out.append(v.sd(alg.critic))
        alg = self.learner(**{"algorithm.awac_ref_period": 1600, "algorithm.actor_encoder": "actor", "algorithm.critic_image_shift": 2}).alg
        torch.manual_seed(1)
        for _ in range(4): alg.update()
        assert v.same(*out) and v.maxdiff(out[0], v.sd(alg.critic)) > 0
        return "flags off: identical critic; shift 2 changes it"

    def test_expert_rows_untouched_by_split(self):
        """Perturbing expert actions never changes A's target/grad (head depends on online rows only)."""
        res = []
        for bump in (0.0, 0.3):
            alg = self.learner(**SPLIT).alg
            sb = alg._sample_batch
            def samp(sb=sb, alg=alg, bump=bump):
                b = sb(); n = b["action"].shape[0] - alg.num_expert; b["action"] = b["action"].clone(); b["action"][n:] = (b["action"][n:] + bump).clamp(-.99, .99); return b
            torch.manual_seed(3); alg._sample_batch = samp
            got = []
            orig = alg._update_split_adv
            alg._update_split_adv = lambda h, m, s, a, d: (got.append((a.clone(), d.clone())), orig(h, m, s, a, d))
            torch.manual_seed(5); alg.num_learning_epochs = 1; alg.num_mini_batches = 1; alg.update()
            res.append(got[0])
        assert torch.equal(res[0][0], res[1][0]) and torch.allclose(res[0][1], res[1][1], atol=1e-5)
        assert res[0][0].shape[0] < 64
        return f"online rows only ({res[0][0].shape[0]} of 64): targets unchanged when expert actions change"

    def test_checkpoint_roundtrip(self):
        a = self.learner(**SPLIT).alg
        for _ in range(3): a.update()
        c = a.save(); b = self.learner(**SPLIT).alg; b.load(c, None, True)
        assert v.same(v.sd(a.adv_head), v.sd(b.adv_head))
        return "head + optimizer restored"


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--agent_yaml", required=True)
    t = Tests(p.parse_args()); bad = 0
    for n in [n for n in Tests.__dict__ if n.startswith("test_")]:
        try: print(f"[PASS] {n}: {getattr(t, n)()}", flush=True)
        except Exception: bad += 1; print(f"[FAIL] {n}\n{traceback.format_exc()}", flush=True)
    print(f"{bad} failures"); sys.exit(bad > 0)
