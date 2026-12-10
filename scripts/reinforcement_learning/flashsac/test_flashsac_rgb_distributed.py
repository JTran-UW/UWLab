"""Distributed-correctness tests for FlashSACRGB data-parallel training.

Real FlashSACRGB / FlashSAC update code, real networks (PixelStateEncoder, FlashSACActor, FlashSACCritic), real replay
buffer, optimizers and schedulers, built by FlashSACRGB.construct_algorithm; only the environment is synthetic (random
pixels / state / aux obs, a different stream per rank, like per-rank envs).

  --suite dist   (torch.distributed.run --nproc_per_node 2):
    T1 broadcast  per-rank inits differ before learn()'s broadcast_parameters() (non-vacuous); after it every parameter,
                  buffer, aux normalizer and EMA copy equals rank 0's
    T2 data       ranks hold and sample different replay data
    T3 gradients  the gradient every optimizer applies (actor, temperature, critic, encoder, aux head) equals the mean
                  over ranks of each rank's single-process gradient on its own mini-batch, and is identical on all ranks
                  (global batch = mini_batch_size x world_size)
    T4 lockstep   after each of K update() calls with fresh per-rank data, every parameter, buffer, Adam state, aux
                  normalizer and EMA copy equals rank 0's
  --suite single (one process): this implementation == --ref_rgb_path bit for bit (single-GPU behavior unchanged)

--rgb_path FILE tests another rgb.py (e.g. the pre-fix one, which must FAIL T1/T3/T4).
usage (inside the SIF): python -m torch.distributed.run --nproc_per_node 2 test_flashsac_rgb_distributed.py --suite dist
"""

import argparse
import copy
import importlib.util
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by torch.use_deterministic_algorithms on CUDA
import torch
import torch.distributed as dist
from tensordict import TensorDict

parser = argparse.ArgumentParser()
parser.add_argument("--suite", choices=["dist", "single"], required=True)
parser.add_argument("--rgb_path", default="", help="rgb.py under test (default: the package's)")
parser.add_argument("--ref_rgb_path", default="", help="--suite single: the reference rgb.py")
parser.add_argument("--device", default="cuda")
parser.add_argument("--compile", type=int, default=1)
parser.add_argument("--mini_batch", type=int, default=512, help="per-rank mini-batch")
parser.add_argument("--num_mini_batches", type=int, default=4)
parser.add_argument("--lockstep_calls", type=int, default=20)
parser.add_argument("--deterministic", type=int, default=0, help="torch.use_deterministic_algorithms(True) (removes kernel nondeterminism from the comparisons)")
args = parser.parse_args()

import uwlab_rl.flashsac  # noqa: E402,F401  (package context for a file-loaded rgb.py)

NUM_ENVS, A, STATE, AUX, IMG = 64, 7, 19, 21, (6, 64, 64)
RESULTS = []
DEV = "cpu"  # collective device (set per rank in suite_dist)


def load_rgb(path: str, name: str):
    if not path:
        import uwlab_rl.flashsac.rgb as m
        return m
    spec = importlib.util.spec_from_file_location(f"uwlab_rl.flashsac.{name}", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def base_cfg(mod, multi_gpu: dict | None) -> dict:
    # values from the ArmJoints production run's params/agent.yaml (Hyak 42747828), sizes reduced for the test
    alg = dict(
        class_name=f"{mod.__name__}:FlashSACRGB", replay_buffer_size=16384, buffer_min_length=1024,
        buffer_optimize_memory_usage=True, buffer_device=None, buffer_obs_dtype={"image": "uint8"},
        num_learning_epochs=1, num_mini_batches=args.num_mini_batches, mini_batch_size=args.mini_batch,
        learning_rate_init=3e-4, learning_rate_peak=3e-4, learning_rate_end=3e-6, learning_rate_warmup_steps=0,
        learning_rate_decay_steps=None, actor_bc_alpha=0.0, actor_noise_zeta_mu=2.0, actor_noise_zeta_max=16,
        actor_update_period=2, critic_target_update_tau=0.01, temp_initial_value=0.01, temp_target_sigma=0.15,
        temp_target_entropy=None, gamma=0.99, n_steps=3, normalize_reward=False, normalized_G_max=5.0,
        use_compile=bool(args.compile), compile_mode="auto", use_amp=False, rnd_cfg=None, symmetry_cfg=None,
        expert_buffer_path="", expert_ratio=0.0, image_group="image", state_group="vision_state",
        image_embed_dim=256, state_embed_dim=64, encoder_ema=0.05, encoder_type="pixel", encoder_num_cameras=2,
        encoder_width=0.55, encoder_lr_scale=1.0, aux_group="aux_state", aux_head="mlp", aux_hidden_dim=256,
        aux_weight=0.1, policy_ema=1e-4,
    )
    return dict(
        algorithm=alg, max_iterations=20000, multi_gpu=multi_gpu,
        obs_groups={"actor": ["image", "vision_state"], "critic": ["image", "vision_state"]},
        actor=dict(class_name="FlashSACActor", num_blocks=2, hidden_dim=128, log_std_min=-10.0, log_std_max=2.0),
        critic=dict(class_name="FlashSACCritic", num_blocks=2, hidden_dim=256, num_bins=101, min_v=-5.0, max_v=35.0),
    )


class DataStream:
    """Synthetic per-rank env: random pixels / state / aux, sparse rewards, occasional terminations."""

    def __init__(self, seed: int, device: str):
        self.g = torch.Generator(device="cpu").manual_seed(seed)
        self.device = device

    def obs(self) -> TensorDict:
        g = self.g
        return TensorDict({
            "image": torch.randint(0, 256, (NUM_ENVS, *IMG), generator=g).float(),
            "vision_state": torch.randn(NUM_ENVS, STATE, generator=g),
            "aux_state": torch.randn(NUM_ENVS, AUX, generator=g) * 3 + 1,
        }, batch_size=[NUM_ENVS]).to(self.device)

    def step(self, alg, n: int) -> None:
        for _ in range(n):
            alg.act_random(self.obs())
            rew = (torch.rand(NUM_ENVS, generator=self.g) < 0.1).float().to(self.device)
            done = (torch.rand(NUM_ENVS, generator=self.g) < 0.02).float().to(self.device)
            alg.process_env_step(self.obs(), rew, done, {"time_outs": torch.zeros(NUM_ENVS, device=self.device)})


def build(mod, device: str, multi_gpu: dict | None, init_seed: int):
    torch.manual_seed(init_seed)
    torch.cuda.manual_seed_all(init_seed)
    env = SimpleNamespace(num_actions=A, action_bias=torch.zeros(A), action_scale=torch.ones(A), num_envs=NUM_ENVS)
    obs = DataStream(0, device).obs()
    return mod.FlashSACRGB.construct_algorithm(obs, env, base_cfg(mod, multi_gpu), device)


def state_tensors(alg) -> dict[str, torch.Tensor]:
    """Every tensor that defines the learner: parameters + buffers of all modules, aux normalizer, optimizer states."""
    out = {}
    mods = {"actor": alg.actor, "critic": alg.critic, "temperature": alg.temperature, "encoder": alg.encoder,
            "target_encoder": alg.target_encoder, "aux_head": alg.aux_head, "ema_actor": alg.ema_actor,
            "ema_encoder": alg.ema_encoder}
    for mname, m in mods.items():
        if m is None:
            continue
        for n, t in list(m.named_parameters()) + list(m.named_buffers()):
            out[f"{mname}.{n}"] = t.detach()
    if alg.aux_head is not None:
        out.update({"aux_norm.mean": alg.aux_mean, "aux_norm.m2": alg.aux_m2, "aux_norm.count": alg.aux_count})
    opts = {"actor_opt": alg.actor_optimizer, "critic_opt": alg.critic_optimizer, "temperature_opt": alg.temperature_optimizer,
            "encoder_opt": alg.encoder_optimizer, "aux_opt": alg.aux_optimizer}
    for oname, o in opts.items():
        if o is None:
            continue
        for gi, group in enumerate(o.param_groups):
            for pi, p in enumerate(group["params"]):
                for k, v in o.state.get(p, {}).items():
                    if torch.is_tensor(v):
                        out[f"{oname}.g{gi}.p{pi}.{k}"] = v
    return out


def diff_to_rank0(tensors: dict[str, torch.Tensor]) -> dict[str, float]:
    """max |t - t_rank0| per tensor, maxed over ranks (all ranks get the same dict)."""
    out = {}
    for k, t in tensors.items():
        x = t.detach().reshape(-1).to(device=DEV, dtype=torch.float64)
        ref = x.clone()
        dist.broadcast(ref, src=0)
        d = torch.tensor([float((x - ref).abs().max()) if x.numel() else 0.0], device=x.device, dtype=torch.float64)
        dist.all_reduce(d, op=dist.ReduceOp.MAX)
        out[k] = float(d)
    return out


def group_max(d: dict[str, float]) -> dict[str, float]:
    g = {}
    for k, v in d.items():
        top = k.split(".")[0]
        g[top] = max(g.get(top, 0.0), v)
    return g


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok))
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def capture_steps(alg) -> tuple[dict, list]:
    """Pre-step hooks recording the gradient each optimizer applies on its first step."""
    grads, handles = {}, []
    opts = {"actor": alg.actor_optimizer, "temperature": alg.temperature_optimizer, "critic": alg.critic_optimizer,
            "encoder": alg.encoder_optimizer, "aux_head": alg.aux_optimizer}
    for name, o in opts.items():
        if o is None:
            continue

        def hook(opt, a, kw, name=name):
            if name not in grads:
                grads[name] = torch.cat([p.grad.detach().reshape(-1).clone() for g in opt.param_groups
                                         for p in g["params"] if p.grad is not None])
        handles.append(o.register_step_pre_hook(hook))
    return grads, handles


def run_one_update(alg, seed: int, update_step: int) -> dict:
    alg.update_step = update_step
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    grads, handles = capture_steps(alg)
    alg.update()
    for h in handles:
        h.remove()
    return grads


def suite_dist() -> None:
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = f"cuda:{rank}" if args.device == "cuda" else "cpu"
    global DEV
    DEV = device
    if args.deterministic:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.cuda.set_device(rank)
    mod = load_rgb(args.rgb_path, "rgb_under_test")
    mg = {"global_rank": rank, "local_rank": rank, "world_size": world}
    if rank == 0:
        print(f"[test] rgb.py = {mod.__file__}; world {world}; device {args.device}; compile {args.compile}; "
              f"per-rank mini-batch {args.mini_batch} x {args.num_mini_batches} updates/iteration "
              f"(global batch {args.mini_batch * world})", flush=True)

    # T1: like train.py (seed + local_rank), every rank builds its own init; learn() then calls broadcast_parameters()
    alg = build(mod, device, mg, init_seed=1 + rank)
    before = group_max(diff_to_rank0(state_tensors(alg)))
    alg.broadcast_parameters()
    after = diff_to_rank0(state_tensors(alg))
    after_g = group_max(after)
    record("T1a per-rank inits differ before broadcast (non-vacuous)", before["encoder"] > 0 and before["actor"] > 0,
           " ".join(f"{k}={v:.2e}" for k, v in before.items()))
    bad = {k: v for k, v in after.items() if v != 0.0}
    record("T1b every tensor equals rank 0 after broadcast_parameters()", not bad,
           " ".join(f"{k}={v:.2e}" for k, v in after_g.items()) + (f" | first mismatch {next(iter(bad))}" if bad else ""))

    # T2: per-rank data
    data = DataStream(1000 + rank, device)
    data.step(alg, 40)
    torch.manual_seed(7)
    b = alg._sample_batch()["observation"]["vision_state"].float()
    s = torch.tensor([float(b.sum()), float((b * b).sum())], device=b.device, dtype=torch.float64)
    ref = s.clone()
    dist.broadcast(ref, src=0)
    differs = torch.tensor([float((s - ref).abs().max() > 0)], device=b.device)
    dist.all_reduce(differs, op=dist.ReduceOp.SUM)
    record("T2 ranks sample different replay data", int(differs) == world - 1,
           f"{int(differs)} of {world - 1} other ranks sample a batch different from rank 0's")

    # T3: applied gradient == mean over ranks of the single-process gradient on the rank's own batch
    nmb = alg.num_mini_batches
    alg.num_mini_batches = 1
    alg.broadcast_parameters()
    ref_alg = build(mod, device, None, init_seed=99)
    ref_alg.num_mini_batches = 1
    ref_alg.replay_buffer = alg.replay_buffer
    for step, names in ((0, ("actor", "temperature")), (1, ("critic", "encoder", "aux_head"))):
        saved = copy.deepcopy(alg.save())
        ref_alg.load(copy.deepcopy(saved), None, strict=True)
        local = run_one_update(ref_alg, seed=123 + step, update_step=step)
        applied = run_one_update(alg, seed=123 + step, update_step=step)
        for n in names:
            if n not in applied or n not in local:
                record(f"T3 {n} gradient (update_step {step})", False, f"no step captured (applied {n in applied}, local {n in local})")
                continue
            loc = local[n].to(torch.float64)
            gathered = [torch.zeros_like(loc) for _ in range(world)]
            dist.all_gather(gathered, loc)
            mean = torch.stack(gathered).mean(0)
            app = applied[n].to(torch.float64)
            scale = float(mean.abs().max()) or 1.0
            err = torch.tensor([float((app - mean).abs().max()) / scale], device=app.device, dtype=torch.float64)
            same = app.clone()
            dist.broadcast(same, src=0)
            cross = torch.tensor([float((app - same).abs().max())], device=app.device, dtype=torch.float64)
            spread = torch.tensor([float((gathered[0] - gathered[-1]).abs().max()) / scale], device=app.device, dtype=torch.float64)
            for t in (err, cross):
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
            ok = float(err) < 1e-4 and float(cross) == 0.0
            record(f"T3 {n} gradient (update_step {step})", ok,
                   f"max|applied - mean_r(local_r)|/max|mean| = {float(err):.2e}, applied differs across ranks by {float(cross):.2e}, "
                   f"local grads differ across ranks by {float(spread):.2e} (non-vacuous), {app.numel()} values")
        alg.load(saved, None, strict=True)
        alg.broadcast_parameters()
    alg.num_mini_batches = nmb

    # T4: lockstep over K update() calls with fresh per-rank data
    worst, first_bad = {}, None
    for call in range(args.lockstep_calls):
        data.step(alg, 2)
        alg.update()
        d = diff_to_rank0(state_tensors(alg))
        for k, v in group_max(d).items():
            worst[k] = max(worst.get(k, 0.0), v)
        if first_bad is None:
            nz = [k for k, v in d.items() if v != 0.0]
            if nz:
                first_bad = (call, nz[0], d[nz[0]])
    record(f"T4 lockstep: all tensors equal rank 0 after each of {args.lockstep_calls} update() calls "
           f"({args.lockstep_calls * alg.num_mini_batches} gradient steps)", first_bad is None,
           " ".join(f"{k}={v:.2e}" for k, v in worst.items()) + (f" | first mismatch: call {first_bad[0]} {first_bad[1]} {first_bad[2]:.2e}" if first_bad else ""))
    n_fail = sum(not ok for _, ok in RESULTS)
    if rank == 0:
        print(f"SUMMARY {len(RESULTS) - n_fail}/{len(RESULTS)} passed", flush=True)
    dist.destroy_process_group()


def suite_single() -> None:
    device = "cuda:0" if args.device == "cuda" else "cpu"
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if args.deterministic:
        torch.use_deterministic_algorithms(True)

    def run(path: str, tag: str, data_seed: int) -> dict:
        mod = load_rgb(path, f"rgb_{tag}")
        alg = build(mod, device, None, init_seed=5)
        data = DataStream(data_seed, device)
        data.step(alg, 40)
        for call in range(args.lockstep_calls):
            torch.manual_seed(call)
            torch.cuda.manual_seed_all(call)
            data.step(alg, 2)
            alg.update()
        print(f"[test] {tag}: {mod.__file__} (data seed {data_seed})", flush=True)
        return {k: v.detach().to(torch.float64).cpu().clone() for k, v in state_tensors(alg).items()}

    def maxdiff(a: dict, b: dict) -> float:
        if a.keys() != b.keys():
            return float("inf")
        return max(float((a[k] - b[k]).abs().max()) for k in a)

    test = run(args.rgb_path, "test", 2000)
    ref = run(args.ref_rgb_path, "ref", 2000)
    ref2 = run(args.ref_rgb_path, "ref_again", 2000)
    other = run(args.ref_rgb_path, "ref_other_data", 2001)
    noise, d, sens = maxdiff(ref, ref2), maxdiff(test, ref), maxdiff(ref, other)
    record("S0 determinism: reference run twice is bit-identical", noise == 0.0, f"max |diff| {noise:.3e}")
    record("S1 sensitivity: a different data seed changes the result (non-vacuous)", sens > 0.0, f"max |diff| {sens:.3e}")
    record(f"S2 single-process: tested rgb.py == reference rgb.py after {args.lockstep_calls} update() calls "
           f"({args.lockstep_calls * args.num_mini_batches} gradient steps)", d <= noise,
           f"{len(ref)} tensors, max |diff| {d:.3e} (determinism floor {noise:.3e})")


if __name__ == "__main__":
    suite_dist() if args.suite == "dist" else suite_single()
    sys.exit(0 if all(ok for _, ok in RESULTS) else 1)
