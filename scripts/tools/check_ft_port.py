"""Offline check of the 1-env finetune port (no simulator): m19200 loads with the recipe flags; frozen actor BN / critic BN /
actor encoder keep the deployed policy fixed under critic updates (with negative controls); eval rows; expert mixing; LRs."""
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

with tempfile.TemporaryDirectory() as tmp:
    expert_file(os.path.join(tmp, "e.pt"))
    # (a) load + wiring
    r = build(tmp); alg = r.alg; ck = torch.load(a.ckpt, map_location=DEV, weights_only=False)
    same = lambda m, sd: all(torch.equal(v, sd[k].to(v.device)) for k, v in m.state_dict().items())
    assert same(alg.actor, ck["actor_state_dict"]) and same(alg.critic, ck["critic_state_dict"]) and same(alg.encoder, ck["encoder_state_dict"]) and same(alg.actor_encoder, ck["encoder_state_dict"])
    assert alg.actor_encoder is not alg.encoder and not any(q.requires_grad for q in alg.actor_encoder.parameters()) and alg.update_step == 0
    lr = lambda o: [g["lr"] for g in o.param_groups]
    print("[port] loaded", os.path.basename(a.ckpt), "norm", "layer" if LN else "batch", "; lrs actor", lr(alg.actor_optimizer), "critic", lr(alg.critic_optimizer), "encoder (head, dino tail)", lr(alg.encoder_optimizer), "temperature", lr(alg.temperature_optimizer), "alpha", float(alg.alpha), flush=True)
    assert abs(lr(alg.actor_optimizer)[0] - 5e-6) < 1e-12 and abs(lr(alg.critic_optimizer)[0] - 3e-5) < 1e-12
    # (d) eval rows + storage, (e) expert share
    obs = rand_obs(3, 5); act = alg.act(obs); mean, _ = alg.actor.get_mean_and_std(alg._encode(obs, alg.actor_encoder), training=False)
    assert torch.allclose(act[1:], torch.tanh(mean[1:]), atol=1e-6) and not torch.allclose(act[:1], torch.tanh(mean[:1]), atol=1e-4)
    alg.process_env_step(rand_obs(3, 6), torch.rand(3, device=DEV), torch.zeros(3, device=DEV), {"time_outs": torch.zeros(3, device=DEV)}); collect(alg, 3, 139)
    assert alg.replay_buffer._num_in_buffer == 140, alg.replay_buffer._num_in_buffer
    out = alg.update(); print("[port] update ok:", {k: round(float(v), 5) for k, v in out.items()}, "num_expert", alg.num_expert, flush=True)
    assert alg.num_expert == 384 and abs(out["expert_ratio"] - 0.75) < 1e-9
    sd = alg.save(); assert "actor_encoder_state_dict" in sd and same(alg.actor_encoder, ck["encoder_state_dict"]) and not same(alg.encoder, ck["encoder_state_dict"])
    del r, alg
    # (b, c) frozen policy under critic updates + negative controls
    _, plumb = trial(tmp, "plumbing (actor LR 0, all frozen)", alr=0.0)
    _, sac = trial(tmp, "recipe (actor LR 5e-6, all frozen)")
    _, neg_enc = trial(tmp, "NEG actor_encoder=shared, actor LR 0", alr=0.0, actor_encoder="shared")
    _, neg_abn = trial(tmp, "NEG actor_bn=update, actor LR 0", alr=0.0, actor_bn="update")
    _, neg_cbn = trial(tmp, "NEG critic_bn=update, actor LR 0", alr=0.0, critic_bn="update")
    assert plumb["d_action"] < 1e-5 and plumb["d_actor_w"] < 1e-6 and plumb["d_critic_bn"] == 0 and plumb["d_actor_bn"] == 0 and plumb["d_critic_w"] > 0
    assert sac["d_actor_w"] > 0 and sac["d_action"] > 0
    assert neg_enc["d_action"] > 1e-4
    if LN:  # no BatchNorm: actor_bn / critic_bn are no-ops, so "update" must behave exactly like "frozen"
        assert neg_abn["d_action"] < 1e-5 and neg_abn["d_actor_bn"] == 0 and neg_cbn["d_critic_bn"] == 0 and neg_cbn["d_action"] < 1e-5
        r0 = build(tmp); n_bn = sum(hasattr(m, "running_mean") for m in list(r0.alg.actor.modules()) + list(r0.alg.critic.modules())); assert n_bn == 0 and r0.alg._frozen_bn_layers == 0, n_bn
        print("[port] LayerNorm: 0 BatchNorm layers, actor_bn/critic_bn=frozen touched 0 layers (no-ops)", flush=True)
    else:
        assert neg_abn["d_action"] > 1e-4 and neg_abn["d_actor_bn"] > 0 and neg_cbn["d_critic_bn"] > 0
    print("[port] ALL CHECKS PASSED", flush=True)
