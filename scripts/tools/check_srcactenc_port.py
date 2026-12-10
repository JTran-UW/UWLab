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

MG = dict(critic_backup="mix", backup_mix_w0=1.0, backup_mix_w_end=0.0, backup_mix_anneal_updates=8000, backup_mix_guard_margin=1.0, actor_delay_updates=8000)
same = lambda m, sd: all(torch.equal(v, sd[k].to(v.device)) for k, v in m.state_dict().items())
with tempfile.TemporaryDirectory() as tmp:
    expert_file(os.path.join(tmp, "e.pt")); ck = torch.load(a.ckpt, map_location=DEV, weights_only=False); sep = "actor_encoder_state_dict" in ck
    r = build(tmp, **MG); alg = r.alg
    print(f"[src] checkpoint has its own actor encoder: {sep}")
    print(f"[src] live actor encoder == checkpoint actor encoder: {same(alg.actor_encoder, ck['actor_encoder_state_dict' if sep else 'encoder_state_dict'])}")
    print(f"[src] live actor encoder == live critic encoder: {same(alg.actor_encoder, alg.encoder.state_dict())}")
    rec = []; collect(alg, 3)
    alg.freeze_backup_source(); src = alg._backup_src; orig = src["actor"].sample_action_logp
    def spy(f, **kw): rec.append(f.detach().clone()); return orig(f, **kw)
    src["actor"].sample_action_logp = spy
    print(f"[src] source keys {sorted(k for k in src)}; source actor encoder == checkpoint actor encoder: {same(src['actor_encoder'], ck['actor_encoder_state_dict' if sep else 'encoder_state_dict'])}")
    b = alg._sample_batch(); nxt = b["next_observation"].to(DEV)
    with torch.no_grad():
        f_act = alg._encode(nxt, src["actor_encoder"]); f_crit = alg._encode(nxt, src["encoder"]); obs = b["observation"].to(DEV)
        alg._frozen_next(alg._encode(obs, src["encoder"]), f_crit, b["action"].to(DEV), f_act)
        a_act = torch.tanh(src["actor"].get_mean_and_std(f_act, training=False)[0]); a_crit = torch.tanh(src["actor"].get_mean_and_std(f_crit, training=False)[0])
    print(f"[src] source actor was fed actor-encoder features: {torch.equal(rec[-1], f_act)}; |actor feats - critic feats| max {float((f_act - f_crit).abs().max()):.3g}")
    print(f"[src] source actor mean action, actor feats vs critic feats: max |diff| {float((a_act - a_crit).abs().max()):.3g} (tanh units)")
    losses = [alg.update() for _ in range(2)]; print(f"[src] two full updates ran: critic loss {losses[-1]['critic']:.3f}, backup_w {losses[-1].get('backup_w', float('nan')):.4f}")
    sv = alg.save(); print(f"[src] saved backup_source keys {sorted(sv['backup_source'])}")
    r2 = build(tmp, **MG); r2.alg.load(sv, {"actor": True, "critic": True, "optimizer": True, "iteration": True}, True)
    print(f"[src] restored source actor encoder equals saved: {same(r2.alg._backup_src['actor_encoder'], sv['backup_source']['actor_encoder']) if r2.alg._backup_src else 'n/a'}")
