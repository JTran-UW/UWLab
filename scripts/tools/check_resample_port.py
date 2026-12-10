"""Offline check of the mix + guard + delay port (no simulator, real checkpoint weights, synthetic observations)."""
import argparse, copy, os, tempfile
import torch, yaml
from tensordict import TensorDict
from rsl_rl_flashsac.runners import OffPolicyRunner

p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--dino", required=True); a = p.parse_args()
DEV = "cuda:0"; T, D, S, NA = 138, 384, 19, 7
class L(yaml.SafeLoader): pass
L.add_multi_constructor("tag:yaml.org,2002:python/", lambda l, s, n: (l.construct_sequence(n, deep=True) if isinstance(n, yaml.SequenceNode) else l.construct_mapping(n, deep=True) if isinstance(n, yaml.MappingNode) else l.construct_scalar(n)))
BASE = yaml.load(open(os.path.join(os.path.dirname(a.ckpt), "params", "agent.yaml")), L)
RESET = {"actor": True, "critic": True, "optimizer": False, "iteration": False}

class Env:
    def __init__(self, n, scale):
        self.num_envs, self.device, self.cfg = n, DEV, {}
        self.action_scale = torch.tensor(scale, dtype=torch.float32); self.action_bias = torch.zeros_like(self.action_scale); self.num_actions = NA
        self._obs = rand_obs(n, 0)
    def get_observations(self): return self._obs.to(self.device)

def rand_obs(n, seed):
    g = torch.Generator().manual_seed(seed)
    return TensorDict({"dino_tokens": torch.randn(n, T, D, generator=g), "vision_state": torch.randn(n, S, generator=g)}, batch_size=[n]).to(DEV)

def expert_file(path, n=2000):
    g = torch.Generator().manual_seed(1); o = lambda: {"dino_tokens": torch.randn(n, T, D, generator=g).half(), "vision_state": torch.randn(n, S, generator=g)}
    torch.save({"metadata": {"n_step": 1, "gamma": 0.99, "obs_groups": ["dino_tokens", "vision_state"]}, "num_in_buffer": n, "observation": o(), "next_observation": o(),
                "action": torch.rand(n, NA, generator=g) * 2 - 1, "reward": torch.rand(n, generator=g), "terminated": torch.zeros(n), "truncated": torch.zeros(n)}, path)

def build(tmp, n_envs=3, n_eval=2, alr=5e-6, expert=True, **over):
    cfg = copy.deepcopy(BASE); alg = cfg["algorithm"]
    alg.update(dict(encoder_weights=a.dino, expert_policy_checkpoint="", expert_bc_weight=0.0, expert_bc_encoder=False, actor_eval_bn=False, critic_pick_every=0,
                    aux_group="", policy_ema=0.0, n_steps=1, num_learning_epochs=1, num_mini_batches=8, mini_batch_size=512, actor_update_period=2, replay_buffer_size=4096,
                    buffer_min_length=100, buffer_device="cpu", learning_rate_init=3e-5, learning_rate_peak=3e-5, learning_rate_end=1.5e-5, learning_rate_warmup_steps=0,
                    learning_rate_decay_steps=16000, actor_learning_rate=alr, temperature_learning_rate=3e-5 if alr > 0 else 0.0, use_compile=False,
                    actor_bn="frozen", critic_bn="frozen", actor_encoder="frozen", num_eval_envs=n_eval,
                    expert_buffer_path=os.path.join(tmp, "e.pt") if expert else "", expert_ratio=0.75, expert_buffer_device="cpu", expert_buffer_mmap=False))
    alg.update(over); cfg["num_steps_per_env"], cfg["start_training"], cfg["logger"] = 160, 0, "tensorboard"
    r = OffPolicyRunner(Env(n_envs, cfg["action_bound_scale"]), cfg, log_dir=None, device=DEV); r.load(a.ckpt, load_cfg=RESET, map_location=DEV); return r

def collect(alg, n_envs, steps=140):
    for t in range(steps):
        alg.act(rand_obs(n_envs, 100 + t)); done = torch.zeros(n_envs, device=DEV)
        alg.process_env_step(rand_obs(n_envs, 1000 + t), torch.rand(n_envs, device=DEV), done, {"time_outs": torch.zeros(n_envs, device=DEV)})

@torch.no_grad()
def deployed(alg, obs): return (alg.get_policy()(obs) / alg.actor.action_scale).clone()  # tanh units
def bn_stats(mod): return torch.cat([b.flatten().float() for n, b in mod.named_buffers() if "running" in n] + [torch.zeros(1, device=DEV)])  # LayerNorm: no running stats
LN = BASE["algorithm"].get("actor_critic_norm", "batch") == "layer"

def trial(tmp, name, **over):
    r = build(tmp, **over); alg = r.alg; probe = rand_obs(64, 7)

MG = dict(critic_backup="mix", backup_mix_w0=1.0, backup_mix_w_end=0.0, backup_mix_anneal_updates=8000, backup_mix_guard_margin=1.0,
          awac_ref_period=1600, awac_online_only=True, actor_bon_n=16, actor_bon_include_mean=True, actor_bon_include_batch=False)
MODES = {"bon": dict(actor_update="best_of_n", actor_bon_loss="nll"), "softq": dict(actor_update="softq", actor_softq_temp=1.0)}
same = lambda m, sd: all(torch.equal(v, sd[k].to(v.device)) for k, v in m.state_dict().items())
ok = True
def check(name, cond, msg):
    global ok; ok &= bool(cond); print(f"[resample] {name}: {'PASS' if cond else 'FAIL'} {msg}", flush=True)
with tempfile.TemporaryDirectory() as tmp:
    expert_file(os.path.join(tmp, "e.pt"))
    for mode, over in MODES.items():
        # (a) full recipe: 8000-update delay
        r = build(tmp, actor_delay_updates=8000, **MG, **over); alg = r.alg; probe = rand_obs(64, 7); a0 = deployed(alg, probe)
        collect(alg, 3); L = [alg.update() for _ in range(3)]
        check(f"{mode} (a) delay 8000", float((deployed(alg, probe) - a0).abs().max()) == 0.0 and alg._ref_actor is not None and alg._backup_src is not None,
              f"action change {float((deployed(alg, probe) - a0).abs().max()):.3g}, pi_ref {alg._ref_actor is not None}, source {alg._backup_src is not None}, backup_w {L[-1].get('backup_w', float('nan')):.4f}")
        # (b)-(e) delay 16, refresh 16
        r = build(tmp, **{**MG, **over, "actor_delay_updates": 16, "awac_ref_period": 16}); alg = r.alg; a0 = deployed(alg, probe); collect(alg, 3)
        rec = {}
        f_ref = alg._ref_actor.get_mean_and_std
        def spy_ref(x, **k): out = f_ref(x, **k); rec["ref_in"], rec["ref_mean"] = x.detach().clone(), out[0].detach().float().clone(); rec["ref_calls"] = rec.get("ref_calls", 0) + 1; return out
        alg._ref_actor.get_mean_and_std = spy_ref
        f_rs = alg._update_actor_resample
        def spy_rs(a_obs, a_next, c_obs, act):
            rec["a_obs"], rec["c_obs"] = a_obs.detach().clone(), c_obs.detach().clone(); out = f_rs(a_obs, a_next, c_obs, act)
            with torch.no_grad():  # recompute Q with the critic as it was when the candidates were scored (the actor step does not touch it)
                rw = alg._resample_last["raw"]; qs, _ = alg.critic.evaluate(c_obs.repeat(rw.shape[0], 1), torch.tanh(rw).reshape(-1, rw.shape[-1]), training=False)
                rec["q_re"] = torch.minimum(qs[0], qs[1]).float().view(rw.shape[0], -1)
            return out
        alg._update_actor_resample = spy_rs
        L1 = [alg.update() for _ in range(2)]; d1 = float((deployed(alg, probe) - a0).abs().max()); calls_delay = rec.get("ref_calls", 0); had_rs = "a_obs" in rec
        L2 = [alg.update() for _ in range(2)]; d2 = float((deployed(alg, probe) - a0).abs().max())
        check(f"{mode} (b) delay 16", d1 == 0.0 and not had_rs and d2 > 0, f"after 16 updates action change {d1:.3g} (resample called during delay: {had_rs}); after 32: {d2:.3g}")
        s = alg.pop_actor_stats() if False else L2[-1]
        check(f"{mode} (b) online rows", abs(s.get("bon_rows", -1) - 128.0) < 1e-6, f"rows {s.get('bon_rows')}, ESS frac {s.get('bon_w_ess_frac', float('nan')):.3f}, w max {s.get('bon_w_max', float('nan')):.3f}, q spread {s.get('bon_q_spread', float('nan')):.4f}, pick mean {s.get('bon_pick_mean_frac', float('nan')):.3f}")
        last = alg._resample_last; raw, q, w, best = last["raw"], last["q"], last["w"], last["best"]
        check(f"{mode} (c) proposal = pi_ref on actor-encoder feats", torch.equal(rec["ref_in"], rec["a_obs"]) and torch.allclose(raw[16], rec["ref_mean"]),
              f"pi_ref input == actor_obs: {torch.equal(rec['ref_in'], rec['a_obs'])}; mean candidate == pi_ref mean: {torch.allclose(raw[16], rec['ref_mean'])}; |actor feats - critic feats| max {float((rec['a_obs'] - rec['c_obs']).abs().max()):.3g}; candidates K+1 = {raw.shape[0]}")
        q_re = rec["q_re"]
        check(f"{mode} (d) Q / argmax recomputed", torch.allclose(q_re, q, atol=1e-4) and torch.equal(q_re.argmax(0), best), f"max |Q - recomputed| {float((q_re - q).abs().max()):.2e}, argmax agree {float((q_re.argmax(0) == best).float().mean()):.3f}")
        if mode == "bon":
            check("bon (d) target one-hot at argmax", torch.equal(w.argmax(0), best) and torch.allclose(w.sum(0), torch.ones_like(w[0])) and float(w.max(0).values.min()) == 1.0, "weights are one-hot at argmax Q")
        else:
            z = (q - q.mean(0, keepdim=True)) / (q.std(0, keepdim=True) + 1e-6)
            check("softq (e) weights", torch.allclose(w.sum(0), torch.ones_like(w[0]), atol=1e-5) and torch.allclose(w, torch.softmax(z, 0), atol=1e-6),
                  f"sum-to-1 max err {float((w.sum(0) - 1).abs().max()):.2e}; vs softmax(standardized Q) max err {float((w - torch.softmax(z, 0)).abs().max()):.2e}")
            K = raw.shape[0]
            for t in (1e6, 1e-4):
                alg.actor_softq_temp = t; alg._update_actor_resample(rec["a_obs"], rec["a_obs"], rec["c_obs"], torch.zeros(rec["a_obs"].shape[0], 7, device=DEV))
                wt, bt = alg._resample_last["w"], alg._resample_last["best"]
                if t > 1: check("softq (e) t large", float((wt - 1.0 / K).abs().max()) < 1e-4, f"t={t:g}: max |w - 1/K| {float((wt - 1.0 / K).abs().max()):.2e}")
                else: check("softq (e) t small", torch.equal(wt.argmax(0), bt) and float(wt.max(0).values.mean()) > 0.99, f"t={t:g}: argmax(w) == argmax(Q) {torch.equal(wt.argmax(0), bt)}, mean max weight {float(wt.max(0).values.mean()):.4f}")
            alg.actor_softq_temp = 1.0
        sv = alg.save(); r2 = build(tmp, **{**MG, **over, "actor_delay_updates": 16, "awac_ref_period": 16}); r2.alg.load(sv, {"actor": True, "critic": True, "optimizer": True, "iteration": True}, True)
        check(f"{mode} (f) save/load", same(r2.alg._ref_actor, sv["awac_ref_actor"]) and all(same(r2.alg._backup_src[k], sv["backup_source"][k]) for k in ("encoder", "actor", "critic", "actor_encoder") if k in sv["backup_source"]),
              f"pi_ref restored, backup source restored (keys {sorted(sv['backup_source'])})")
print("[resample] ALL CHECKS PASSED" if ok else "[resample] SOME CHECKS FAILED")
