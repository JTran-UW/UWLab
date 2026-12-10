"""Offline check of the ref-policy AWAC port (no simulator, real m19200 weights, synthetic observations): build + load with the
awacref flags; AWAC moves the deployed action and a critic-only update does not; pi_ref is a frozen copy refreshed every
awac_ref_period updates and is the critic's bootstrap policy; awac_online_only keeps expert rows out of the actor loss."""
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
    a0, cb0, ab0 = deployed(alg, probe), bn_stats(alg.critic), bn_stats(alg.actor)
    w_a0 = torch.cat([q.flatten() for q in alg.actor.parameters()]).clone(); w_c0 = torch.cat([q.flatten() for q in alg.critic.critic.parameters()]).clone()
    collect(alg, 3); losses = [alg.update() for _ in range(3)]
    out = dict(d_action=float((deployed(alg, probe) - a0).abs().max()), d_actor_w=float((torch.cat([q.flatten() for q in alg.actor.parameters()]) - w_a0).abs().max()),
               d_critic_w=float((torch.cat([q.flatten() for q in alg.critic.critic.parameters()]) - w_c0).abs().max()),
               d_critic_bn=float((bn_stats(alg.critic) - cb0).abs().max()), d_actor_bn=float((bn_stats(alg.actor) - ab0).abs().max()), critic_loss=losses[-1]["critic"])
    print(f"[port] {name}: " + " ".join(f"{k}={v:.3g}" for k, v in out.items()), flush=True); return r, out


AW = dict(actor_update="awac", awac_lambda=0.1, awac_online_only=True, awac_ref_period=1600)
flat = lambda m: torch.cat([q.flatten().float() for q in m.state_dict().values()])
with tempfile.TemporaryDirectory() as tmp:
    expert_file(os.path.join(tmp, "e.pt"))
    # (a) build + load
    r = build(tmp, **AW); alg = r.alg; ck = torch.load(a.ckpt, map_location=DEV, weights_only=False)
    same = lambda m, sd: all(torch.equal(v, sd[k].to(v.device)) for k, v in m.state_dict().items())
    assert alg.actor_update == "awac" and alg.awac_lambda == 0.1 and alg.awac_online_only and alg.awac_ref_period == 1600 and alg.awac_samples == 4 and alg.awac_max_weight == 100.0
    assert same(alg.actor, ck["actor_state_dict"]) and same(alg.critic, ck["critic_state_dict"]) and same(alg.actor_encoder, ck["encoder_state_dict"])
    assert alg._ref_actor is not None and alg._ref_actor is not alg.actor and alg.awac_baseline_actor is alg._ref_actor and not any(q.requires_grad for q in alg._ref_actor.parameters()) and alg._ref_encoder is None
    print("[awac] (a) built with", AW, "and loaded m19200; awac_samples", alg.awac_samples, "max_weight", alg.awac_max_weight, flush=True)
    del r, alg
    # (b) AWAC moves the deployed action; critic-only (actor LR 0) does not
    _, plumb = trial(tmp, "awacref, actor LR 0 (critic only)", alr=0.0, **AW)
    _, rec = trial(tmp, "awacref recipe, actor LR 5e-6", **AW)
    _, fast = trial(tmp, "awacref, actor LR 1e-3", alr=1e-3, **AW)
    assert plumb["d_action"] < 1e-5 and plumb["d_actor_w"] < 1e-6 and plumb["d_critic_w"] > 0 and plumb["d_actor_bn"] == 0 and plumb["d_critic_bn"] == 0
    assert rec["d_actor_w"] > 0 and rec["d_action"] > 1e-5 and fast["d_action"] > 10 * rec["d_action"] and rec["d_actor_bn"] == 0 and rec["d_critic_bn"] == 0
    # (c) pi_ref: frozen between refreshes, refreshed at awac_ref_period, and the critic bootstraps from it (never from the live actor)
    r = build(tmp, alr=1e-3, **{**AW, "awac_ref_period": 16}); alg = r.alg; collect(alg, 3)   # 8 updates per call -> refresh every 2nd call
    calls = {"ref": 0, "live": 0}; ref_fn, live_fn = alg._ref_actor.sample_action_logp, alg._actor_sample
    def _ref(*x, **k): calls["ref"] += 1; return ref_fn(*x, **k)
    def _live(*x, **k): calls["live"] += 1; return live_fn(*x, **k)
    alg._ref_actor.sample_action_logp, alg._actor_sample = _ref, _live
    init = flat(alg.actor).clone(); alg.update()                    # updates 0..7, refresh at 0
    assert alg._ref_ready and torch.equal(flat(alg._ref_actor), init) and not torch.equal(flat(alg.actor), init), "ref must hold the step-0 actor"
    alg.update()                                                    # updates 8..15: no refresh
    assert torch.equal(flat(alg._ref_actor), init), "ref must not refresh before awac_ref_period"
    snap = flat(alg.actor).clone(); alg.update()                    # updates 16..23: refresh at 16
    assert alg.update_step == 24 and torch.equal(flat(alg._ref_actor), snap) and not torch.equal(flat(alg.actor), snap), "ref must refresh at awac_ref_period"
    assert calls["ref"] == 24 and calls["live"] == 0, calls
    sd = alg.save(); assert "awac_ref_actor" in sd and all(torch.equal(v, sd["awac_ref_actor"][k]) for k, v in alg._ref_actor.state_dict().items())
    print("[awac] (c) pi_ref frozen for 16 updates, refreshed at update 16; critic bootstrap calls: pi_ref", calls["ref"], "live actor", calls["live"], flush=True)
    del r, alg
    # (d) awac_online_only: only the online rows (512 - 384 expert) enter the actor loss; control uses all rows; no expert buffer -> all rows
    def rows(**over):
        r = build(tmp, alr=1e-3, **{**AW, **over}); collect(r.alg, 3); out = r.alg.update(); return out
    on, off, noexp = rows(), rows(awac_online_only=False), rows(expert=False)
    print("[awac] (d) rows in the actor loss: online_only", on["bon_awac_rows"], "| control online_only=False", off["bon_awac_rows"], "| no expert buffer", noexp["bon_awac_rows"],
          "| weight mean %.3f ess %.3f clip %.3f adv std %.3f" % (on["bon_awac_weight_mean"], on["bon_awac_ess_frac"], on["bon_awac_clip_frac"], on["bon_awac_adv_std"]), flush=True)
    assert on["bon_awac_rows"] == 128 and off["bon_awac_rows"] == 512 and noexp["bon_awac_rows"] == 512 and abs(on["expert_ratio"] - 0.75) < 1e-9
    # exactness: with online_only the actor step is identical whatever the expert rows' ACTIONS are (they only enter through the weights of excluded rows)
    def step(scramble, **over):
        torch.manual_seed(0); r = build(tmp, alr=1e-3, **{**AW, **over}); alg = r.alg; collect(alg, 3); torch.manual_seed(1)
        b = alg._sample_batch(); f = lambda o: alg._encode(o.to(DEV), alg.actor_encoder)
        obs, nxt, act = b["observation"], b["next_observation"], b["action"].to(DEV).clone()
        if scramble: act[-alg.num_expert:] = torch.rand_like(act[-alg.num_expert:]) * 2 - 1
        with torch.no_grad(): fa, fn_, fc = f(obs), f(nxt), alg._encode(obs.to(DEV), alg.encoder)
        torch.manual_seed(2); alg._update_actor(fa, fn_, fc, act); return flat(alg.actor)
    d_on = float((step(False) - step(True)).abs().max())
    print("[awac] (d) actor after one step, expert actions scrambled vs not: max |d| = %.3g (online_only)" % d_on, flush=True)
    d_off = float((step(False, awac_online_only=False) - step(True, awac_online_only=False)).abs().max())
    print("[awac] (d) negative control online_only=False: max |d| = %.3g" % d_off, flush=True)
    assert d_on == 0.0 and d_off > 1e-6, (d_on, d_off)
    print("[awac] ALL CHECKS PASSED", flush=True)
