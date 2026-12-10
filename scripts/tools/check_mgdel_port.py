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
    a0, cb0, ab0 = deployed(alg, probe), bn_stats(alg.critic), bn_stats(alg.actor)
    w_a0 = torch.cat([q.flatten() for q in alg.actor.parameters()]).clone(); w_c0 = torch.cat([q.flatten() for q in alg.critic.critic.parameters()]).clone()
    collect(alg, 3); losses = [alg.update() for _ in range(3)]
    out = dict(d_action=float((deployed(alg, probe) - a0).abs().max()), d_actor_w=float((torch.cat([q.flatten() for q in alg.actor.parameters()]) - w_a0).abs().max()),
               d_critic_w=float((torch.cat([q.flatten() for q in alg.critic.critic.parameters()]) - w_c0).abs().max()),
               d_critic_bn=float((bn_stats(alg.critic) - cb0).abs().max()), d_actor_bn=float((bn_stats(alg.actor) - ab0).abs().max()), critic_loss=losses[-1]["critic"])
    print(f"[port] {name}: " + " ".join(f"{k}={v:.3g}" for k, v in out.items()), flush=True); return r, out



MG = dict(critic_backup="mix", backup_mix_w0=1.0, backup_mix_w_end=0.0, backup_mix_anneal_updates=8000, backup_mix_guard_margin=1.0, actor_delay_updates=8000)
flat = lambda m: torch.cat([q.flatten().float() for q in m.state_dict().values()])
same = lambda m, sd: all(torch.equal(v, sd[k].to(v.device)) for k, v in m.state_dict().items())
def spy_td(alg, own_reward_shift=0.0):
    """Record every _compute_td_target call of an update (call 0 = learned target, call 1 = frozen-source target)."""
    rec = []; fn = alg._compute_td_target
    def wrapped(lp, rewards, *rest):
        if own_reward_shift and len(rec) % 2 == 0: rewards = rewards + own_reward_shift
        out = fn(lp, rewards, *rest); rec.append(out.clone()); return out
    alg._compute_td_target = wrapped; return rec
with tempfile.TemporaryDirectory() as tmp:
    expert_file(os.path.join(tmp, "e.pt")); ck = torch.load(a.ckpt, map_location=DEV, weights_only=False)
    # (a) build + load with the six args
    r = build(tmp, **MG); alg = r.alg
    assert alg.critic_backup == "mix" and alg.backup_mix == (1.0, 0.0, 8000) and alg.backup_mix_guard_margin == 1.0 and alg.actor_delay_updates == 8000 and alg.needs_source and alg._backup_src is None
    assert same(alg.actor, ck["actor_state_dict"]) and same(alg.critic, ck["critic_state_dict"]) and same(alg.encoder, ck["encoder_state_dict"])
    print("[mgdel] (a) built with", MG, "and loaded the checkpoint", flush=True)
    # (b) update 0: the mixed target is the frozen-source target (w = 1); the source is a frozen copy of the checkpoint
    collect(alg, 3); rec = spy_td(alg); bins = torch.linspace(alg.critic.min_v, alg.critic.max_v, alg.critic.num_bins, device=DEV)
    out = alg.update(); src = alg._backup_src
    assert len(rec) == 16 and alg.update_step == 8
    d0 = float((rec[1] - rec[0]).abs().max()); ev = lambda p: float((p * bins).sum(-1).mean())
    assert src is not None and same(src["encoder"], ck["encoder_state_dict"]) and same(src["actor"], ck["actor_state_dict"]) and torch.equal(flat(src["critic"]), flat(copy.deepcopy(src["critic"])))
    crit_ck = {k[len("critic."):]: v for k, v in ck["critic_state_dict"].items() if k.startswith("critic.")}
    assert same(src["critic"], crit_ck) and not any(q.requires_grad for m in (src["encoder"], src["actor"], src["critic"]) for q in m.parameters())
    print("[mgdel] (b) source = checkpoint encoder/actor/online critic (frozen, alpha %.5f); update 0: learned vs frozen target max |d| %.3g, E[learned] %.3f E[frozen] %.3f" % (float(src["alpha"]), d0, ev(rec[0]), ev(rec[1])), flush=True)
    assert d0 > 1e-4, "learned and frozen targets must differ (different critic / sampled action)"
    del r, alg
    r = build(tmp, **{**MG, "backup_mix_anneal_updates": 0, "backup_mix_guard_margin": 0.0, "actor_delay_updates": 0}, num_mini_batches=1); alg = r.alg; collect(alg, 3); rec = spy_td(alg)
    out = alg.update(); dm = float((alg._last_td_target - rec[1]).abs().max())
    print("[mgdel] (b) w = 1 (constant): mixed target vs frozen-source target max |d| = %.3g, backup_w %.3f" % (dm, out["backup_w"]), flush=True)
    assert dm == 0.0 and out["backup_w"] == 1.0 and "backup_gap" not in out
    del r, alg
    # (c) w follows the linear schedule (guard off): anneal over 16 updates, 8 updates per call
    r = build(tmp, **{**MG, "backup_mix_anneal_updates": 16, "backup_mix_guard_margin": 0.0, "actor_delay_updates": 0}); alg = r.alg; collect(alg, 3)
    ws = [alg.update()["backup_w"] for _ in range(3)]; exp = [1 - 3.5 / 16, 1 - 11.5 / 16, 0.0]
    print("[mgdel] (c) schedule: logged backup_w per call", [round(w, 5) for w in ws], "expected", exp, flush=True)
    assert all(abs(w - e) < 1e-6 for w, e in zip(ws, exp))
    sd = alg.save(); assert "backup_source" in sd and sd["update_step"] == 24
    r2 = build(tmp, **{**MG, "backup_mix_anneal_updates": 16, "backup_mix_guard_margin": 0.0, "actor_delay_updates": 0}); alg2 = r2.alg
    alg2.load(sd, None, True)
    assert alg2.update_step == 24 and alg2._backup_src is not None and all(torch.equal(flat(alg2._backup_src[k]), flat(alg._backup_src[k])) for k in ("encoder", "actor", "critic")) and float(alg2._backup_src["alpha"]) == float(alg._backup_src["alpha"])
    assert same(alg2._backup_src["actor"], ck["actor_state_dict"]) and not same(alg2.critic, ck["critic_state_dict"])
    print("[mgdel] (c) save -> load (resume): update_step 24 and the frozen source restored (source actor == checkpoint actor, live critic != checkpoint)", flush=True)
    del r, alg, r2, alg2
    # (d) guard: schedule at 0 (w0 = w_end = 0); the guard sets w = clamp(gap / margin, 0, 1), gap = E[frozen target] - E[learned target]
    def guard(shift):
        torch.manual_seed(0); r = build(tmp, **{**MG, "backup_mix_w0": 0.0, "backup_mix_anneal_updates": 0, "actor_delay_updates": 0}, num_mini_batches=1); alg = r.alg; collect(alg, 3)
        rec = spy_td(alg, shift); torch.manual_seed(1); out = alg.update(); gap = ev(rec[1]) - ev(rec[0]); w = max(0.0, min(1.0, gap))
        mixed = w * rec[1] + (1 - w) * rec[0]; return out["backup_gap"], out["backup_w"], gap, float((alg._last_td_target - mixed).abs().max())
    for shift in (0.0, -0.5, +0.5, -3.0):
        g_log, w_log, gap, dmix = guard(shift)
        print("[mgdel] (d) learned-target reward shift %+.1f: logged gap %+.4f (recomputed %+.4f) -> backup_w %.4f (expected %.4f); mixed target err %.3g" % (shift, g_log, gap, w_log, max(0.0, min(1.0, gap)), dmix), flush=True)
        assert abs(g_log - gap) < 1e-4 and abs(w_log - max(0.0, min(1.0, gap))) < 1e-4 and dmix < 1e-5
        if shift == -0.5: assert 0.2 < w_log < 0.9, "pessimistic learned targets must raise w"
        if shift == +0.5: assert w_log == 0.0, "optimistic learned targets leave w at the schedule"
        if shift == -3.0: assert w_log == 1.0
    # (e) actor delay: no actor / temperature step for the first actor_delay_updates updates, then the actor moves
    r = build(tmp, alr=1e-3, **{**MG, "actor_delay_updates": 16}); alg = r.alg; collect(alg, 3); probe = rand_obs(64, 7); a0, w0, t0 = deployed(alg, probe), flat(alg.actor).clone(), float(alg.temperature())
    o1, o2 = alg.update(), alg.update()
    d_del, dw_del, dt_del = float((deployed(alg, probe) - a0).abs().max()), float((flat(alg.actor) - w0).abs().max()), abs(float(alg.temperature()) - t0)
    o3 = alg.update(); d_after, dw_after = float((deployed(alg, probe) - a0).abs().max()), float((flat(alg.actor) - w0).abs().max())
    print("[mgdel] (e) delay 16: after 16 updates deployed action change %.3g, actor weights %.3g, temperature %.3g (actor loss logged %.3g, %.3g); after 24 updates action %.3g, weights %.3g" % (d_del, dw_del, dt_del, o1["actor"], o2["actor"], d_after, dw_after), flush=True)
    assert d_del == 0.0 and dw_del == 0.0 and dt_del == 0.0 and o1["actor"] == 0.0 and o2["actor"] == 0.0 and d_after > 1e-4 and dw_after > 0
    del r, alg
    # (f) critic-only (actor LR 0) with the full recipe args and no delay: the deployed action does not move; with the recipe LR it does
    _, plumb = trial(tmp, "mgdel args, delay 0, actor LR 0 (critic only)", alr=0.0, **{**MG, "actor_delay_updates": 0})
    _, rec_ = trial(tmp, "mgdel args, delay 0, actor LR 5e-6", **{**MG, "actor_delay_updates": 0})
    _, full = trial(tmp, "mgdel recipe (delay 8000), actor LR 5e-6", **MG)
    assert plumb["d_action"] < 1e-5 and plumb["d_critic_w"] > 0 and rec_["d_action"] > 1e-5 and full["d_action"] < 1e-5 and full["d_actor_w"] == 0.0 and full["d_critic_w"] > 0
    print("[mgdel] ALL CHECKS PASSED", flush=True)
