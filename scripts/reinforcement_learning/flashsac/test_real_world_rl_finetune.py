# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the real-world-rl finetune options of FlashSACRGB (no Isaac Sim needed).

Builds FlashSACRGB from the ArmJoints run's agent.yaml, loads model_19999.pt, feeds synthetic 1-env transitions through
process_env_step (as the runner does) and mixes a synthetic expert buffer with the real group shapes.

    python test_real_world_rl_finetune.py unit --ckpt <model_19999.pt> --agent_yaml <params/agent.yaml>
    python test_real_world_rl_finetune.py dump --variant {full_load,reset} --out <file>   # baseline-vs-new parity
    python test_real_world_rl_finetune.py compare <a> <b> [--expect_diff]
"""

import argparse
import contextlib
import copy
import io
import os
import sys
import tempfile
import types

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import yaml
from tensordict import TensorDict

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

DEVICE = "cuda:0"
IMG, STATE, AUX = (6, 64, 64), 19, 42
ACTION_SCALE = [17.04, 16.88, 27.88, 16.03, 20.52, 6.46, 11.53]
EP_LEN = 160


def make_expert_buffer(path: str, n: int = 2048, groups=("aux_state", "image", "vision_state"), seed: int = 123) -> str:
    g = torch.Generator().manual_seed(seed)

    def obs():
        out = {"image": torch.randint(0, 256, (n, *IMG), generator=g, dtype=torch.uint8),
               "vision_state": torch.randn(n, STATE, generator=g), "aux_state": torch.randn(n, AUX, generator=g) * 3 + 1}
        return {k: v for k, v in out.items() if k in groups}

    torch.save({"observation": obs(), "next_observation": obs(),
                "action": torch.rand(n, 7, generator=g) * 2 - 1, "reward": torch.rand(n, generator=g),
                "terminated": torch.zeros(n), "truncated": torch.zeros(n), "num_in_buffer": n,
                "metadata": {"n_step": 3, "gamma": 0.99, "obs_groups": sorted(groups), "success_rate": 1.0}}, path)
    return path


def build(agent_yaml: str, expert_path: str, **alg_overrides):
    from uwlab_rl.flashsac import FlashSACRGB

    with open(agent_yaml) as f:
        cfg = yaml.unsafe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg["max_iterations"] = alg_overrides.pop("max_iterations", 5)
    obs_groups = alg_overrides.pop("_obs_groups", ("aux_state",))
    alg = cfg["algorithm"]
    alg.update(replay_buffer_size=4096, buffer_min_length=EP_LEN, mini_batch_size=64, num_mini_batches=4,
               use_compile=False, expert_buffer_path=expert_path, expert_ratio=0.25, expert_buffer_mmap=False)
    alg.update(alg_overrides)
    obs = sample_obs(torch.Generator().manual_seed(0), with_aux="aux_state" in obs_groups)
    env = types.SimpleNamespace(num_actions=7, action_bias=torch.zeros(7), action_scale=torch.tensor(ACTION_SCALE))
    return FlashSACRGB.construct_algorithm(obs, env, cfg, DEVICE)


def sample_obs(g: torch.Generator, with_aux: bool = True) -> TensorDict:
    d = {"image": torch.randint(0, 256, (1, *IMG), generator=g).float(), "vision_state": torch.randn(1, STATE, generator=g)}
    if with_aux:
        d["aux_state"] = torch.randn(1, AUX, generator=g) * 3 + 1
    return TensorDict({k: v.to(DEVICE) for k, v in d.items()}, batch_size=[1])


def fill(alg, steps: int, seed: int = 7, with_aux: bool = True) -> None:
    """1-env rollout of synthetic transitions through process_env_step (time-out every EP_LEN steps)."""
    g = torch.Generator().manual_seed(seed)
    obs = sample_obs(g, with_aux)
    for t in range(steps):
        alg._last_obs, alg._last_actions = obs, (torch.rand(1, 7, generator=g) * 2 - 1).to(DEVICE)
        next_obs = sample_obs(g, with_aux)
        done = torch.tensor([float((t + 1) % EP_LEN == 0)], device=DEVICE)
        alg.process_env_step(next_obs, torch.rand(1, generator=g).to(DEVICE), done, {"time_outs": done.clone()})
        obs = next_obs


def state_of(alg) -> dict:
    out = {"update_step": torch.tensor(alg.update_step)}
    mods = {"actor": alg.actor, "critic": alg.critic, "temperature": alg.temperature, "encoder": alg.encoder,
            "target_encoder": alg.target_encoder}
    if alg.aux_head is not None:
        mods["aux_head"] = alg.aux_head
        out.update(aux_mean=alg.aux_mean.cpu(), aux_m2=alg.aux_m2.cpu(), aux_count=alg.aux_count.cpu())
    if alg.ema_actor is not None:
        mods.update(ema_actor=alg.ema_actor, ema_encoder=alg.ema_encoder)
    for name, m in mods.items():
        for k, v in m.state_dict().items():
            out[f"{name}.{k}"] = v.detach().cpu().clone()
    for name in ("actor", "critic", "temperature", "encoder", "aux"):
        opt = getattr(alg, f"{name}_optimizer", None)
        if opt is None:
            continue
        out[f"lr.{name}"] = torch.tensor(opt.param_groups[0]["lr"], dtype=torch.float64)
        params = [p for group in opt.param_groups for p in group["params"]]
        for i, p in enumerate(params):
            for k, v in opt.state.get(p, {}).items():
                out[f"opt.{name}.{i}.{k}"] = v.detach().cpu().clone()
    return out


def run_updates(alg, calls: int) -> list:
    return [alg.update() for _ in range(calls)]


# -- parity (works on baseline and new code) ------------------------------------------------------------------------
def dump(args) -> None:
    expert = make_expert_buffer(os.path.join(tempfile.mkdtemp(), "expert.pt"))
    torch.manual_seed(0)
    overrides = dict(args.override or [])
    overrides = {k: yaml.safe_load(v) for k, v in overrides.items()}
    alg = build(args.agent_yaml, expert, **overrides)
    load_cfg = None if args.variant == "full_load" else {"actor": True, "critic": True, "optimizer": False, "iteration": False}
    ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=False)
    alg.load(ckpt, load_cfg, strict=True)
    torch.manual_seed(1)
    fill(alg, 3 * EP_LEN)
    losses = run_updates(alg, 3)
    out = state_of(alg)
    out["losses"] = losses
    torch.save(out, args.out)
    print(f"[dump] {args.variant} -> {args.out}: {len(out)} entries, losses {losses[-1]}")


def compare(args) -> None:
    a, b = torch.load(args.a, weights_only=False), torch.load(args.b, weights_only=False)
    la, lb = a.pop("losses"), b.pop("losses")
    keys_a, keys_b = set(a), set(b)
    assert keys_a == keys_b, f"key sets differ: {sorted(keys_a ^ keys_b)[:10]}"
    diff = [k for k in sorted(a) if not torch.equal(a[k], b[k])]
    same_losses = la == lb
    if args.expect_diff:
        assert diff, "expected a difference (sensitivity control) but every tensor is bitwise equal"
        print(f"[compare] PASS (expected difference): {len(diff)}/{len(a)} tensors differ, e.g. {diff[:3]}")
    else:
        assert not diff and same_losses, f"{len(diff)}/{len(a)} tensors differ: {diff[:5]}; losses equal={same_losses}"
        print(f"[compare] PASS: all {len(a)} tensors and {len(la)} loss dicts bitwise equal")


# -- unit tests (new code) ------------------------------------------------------------------------------------------
RESET = {"actor": True, "critic": True, "optimizer": False, "iteration": False}
RECIPE = dict(learning_rate_init=3e-5, learning_rate_peak=3e-5, learning_rate_end=1.5e-5, actor_learning_rate=5e-6,
              temperature_learning_rate=3e-5, expert_ratio=0.75)


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp()
        self.expert = make_expert_buffer(os.path.join(self.tmp, "expert.pt"))
        self.ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=False)

    def load(self, alg, load_cfg):
        return alg.load(copy.deepcopy(self.ckpt), load_cfg, strict=True)

    def test_reset_optimizers_loads_weights_only(self):
        alg = build(self.args.agent_yaml, self.expert, **RECIPE)
        restore_iter = self.load(alg, RESET)
        assert restore_iter is False, "iteration must not be restored"
        assert alg.update_step == 0
        ck = self.ckpt
        pairs = [("actor_state_dict", alg.actor), ("critic_state_dict", alg.critic), ("temperature_state_dict", alg.temperature),
                 ("encoder_state_dict", alg.encoder), ("target_encoder_state_dict", alg.target_encoder),
                 ("aux_head_state_dict", alg.aux_head)]
        n = 0
        for key, mod in pairs:
            for k, v in mod.state_dict().items():
                assert torch.equal(v, ck[key][k].to(v.device)), f"{key}.{k} not loaded"
                n += 1
        for k in ("mean", "m2", "count"):
            assert torch.equal(getattr(alg, f"aux_{k}"), ck["aux_normalizer"][k].to(DEVICE))
        for name in ("actor", "critic", "temperature", "encoder", "aux"):
            opt = getattr(alg, f"{name}_optimizer")
            assert len(opt.state) == 0, f"{name} optimizer has state after reset"
        for name in ("actor", "critic", "temperature", "encoder"):
            assert getattr(alg, f"{name}_scheduler").last_epoch == 0
        lrs = {n_: getattr(alg, f"{n_}_optimizer").param_groups[0]["lr"] for n_ in ("actor", "critic", "temperature", "encoder", "aux")}
        assert lrs == {"actor": 5e-6, "critic": 3e-5, "temperature": 3e-5, "encoder": 3e-5, "aux": 3e-5}, lrs
        return f"{n} weight tensors + aux normalizer equal to model_19999; 5 optimizers empty; LRs {lrs}"

    def test_full_load_control(self):
        alg = build(self.args.agent_yaml, self.expert, **RECIPE)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            restore_iter = self.load(alg, None)
        assert restore_iter is True and alg.update_step == self.ckpt["update_step"]
        assert len(alg.actor_optimizer.state) > 0 and len(alg.encoder_optimizer.state) > 0
        warn = buf.getvalue()
        assert "WARNING: loaded actor optimizer base LR" in warn, warn
        return f"full load restores update_step {alg.update_step} + optimizer state; override warning printed"

    def test_lr_schedule(self):
        from rsl_rl_flashsac.utils import warmup_cosine_decay_scheduler

        alg = build(self.args.agent_yaml, self.expert, max_iterations=5, **RECIPE)
        self.load(alg, RESET)
        fill(alg, EP_LEN + 16)
        f = warmup_cosine_decay_scheduler(init_value=3e-5, peak_value=3e-5, end_value=1.5e-5, warmup_steps=0,
                                          decay_steps=5 * 4)
        checked = 0
        for call in range(5):
            alg.update()
            k_c = alg.update_step
            k_a = (k_c + alg.actor_update_period - 1) // alg.actor_update_period
            want = {"critic": f(k_c), "encoder": f(k_c), "actor": f(k_a) * 5e-6 / 3e-5, "temperature": f(k_a), "aux": 3e-5}
            for name, w in want.items():
                got = getattr(alg, f"{name}_optimizer").param_groups[0]["lr"]
                assert abs(got - w) <= 1e-12 * max(abs(w), 1e-30), f"call {call} {name}: lr {got} != {w}"
                checked += 1
        assert abs(alg.critic_optimizer.param_groups[0]["lr"] - 1.5e-5) < 1e-15, "critic must end at learning_rate_end"
        return f"{checked} LR values match the analytic warmup-cosine x per-network scale (critic ends at 1.5e-5)"

    def _equiv_run(self, seed_data=True, **ov):
        torch.manual_seed(0)
        alg = build(self.args.agent_yaml, self.expert, **{**RECIPE, **ov})
        self.load(alg, RESET)
        torch.manual_seed(1)
        fill(alg, 2 * EP_LEN)
        run_updates(alg, 3)
        st = state_of(alg)
        return alg, {k: v for k, v in st.items() if k.split(".")[0] in
                     ("actor", "critic", "temperature", "encoder", "target_encoder", "update_step")}

    def test_aux_removed(self):
        alg_a, a = self._equiv_run(aux_group="")
        assert alg_a.aux_head is None and alg_a.aux_optimizer is None
        assert set(alg_a.replay_buffer._store_groups) == {"image", "vision_state"}, alg_a.replay_buffer._store_groups
        assert set(alg_a.expert_buffer.observation) == {"image", "vision_state"}
        _, b = self._equiv_run(aux_weight=0.0)
        diff = [k for k in a if not torch.equal(a[k], b[k])]
        assert not diff, f"aux removed != aux weight 0: {diff[:5]}"
        _, c = self._equiv_run(aux_weight=0.1)
        assert any(not torch.equal(a[k], c[k]) for k in a if k.startswith("encoder.")), "control: aux 0.1 must move encoder"
        return (f"aux removed: no head/optimizer, aux_state not stored, expert buffer with aux_state accepted; "
                f"{len(a)} actor/critic/encoder tensors bitwise == aux_weight 0 run; aux 0.1 control differs")

    def test_aux_expert_only(self):
        torch.manual_seed(0)
        alg = build(self.args.agent_yaml, self.expert, num_mini_batches=1, aux_expert_only=True,
                    _obs_groups=("image", "vision_state"), **RECIPE)
        assert set(alg.replay_buffer._store_groups) == {"image", "vision_state"}
        assert alg.aux_head[-1].out_features == AUX
        self.load(alg, RESET)
        fill(alg, EP_LEN + 16, with_aux=False)  # real-robot-like: online obs have no aux_state
        rec = {}
        orig_sample, orig_norm, head = alg.expert_buffer.sample, alg._aux_normalize, alg.aux_head

        def sample(n):
            out = orig_sample(n)
            rec["expert"] = dict(out)
            return out

        def norm(x):
            rec["target"] = x.clone()
            return orig_norm(x)

        class Rec(torch.nn.Module):
            def forward(self, x):
                rec["head_in"] = x.detach().clone()
                return head(x)

        orig_batch = alg._sample_batch

        def sample_batch():
            rec["batch"] = orig_batch()
            return rec["batch"]

        alg.expert_buffer.sample, alg._aux_normalize, alg.aux_head = sample, norm, Rec()
        alg._sample_batch = sample_batch
        checked = 0
        for _ in range(6):
            enc_before = copy.deepcopy(alg.encoder)
            count_before = alg.aux_count.clone()
            losses = alg.update()
            e, b, nb = rec["expert"]["observation"], rec["batch"]["observation"], rec["batch"]["next_observation"]
            n_exp, n = alg.num_expert, b.batch_size[0]
            assert rec["head_in"].shape[0] == n_exp == 48, rec["head_in"].shape
            assert torch.equal(b["image"][n - n_exp:].cpu(), e["image"].float().cpu()), "expert rows are not the batch tail"
            # recompute the update's (s, s') encoding with the pre-update encoder: same batch layout -> bitwise equal
            with torch.no_grad():
                full = enc_before(torch.cat([b["image"], nb["image"]]).to(DEVICE).float(),
                                  torch.cat([b["vision_state"], nb["vision_state"]]).to(DEVICE).float())[:, : alg.image_embed_dim]
            assert torch.equal(rec["head_in"], full[n - n_exp : n]), "aux head input != encoder features of the expert rows"
            assert not torch.equal(rec["head_in"], full[:n_exp]), "sanity: online rows must differ"
            assert torch.equal(rec["target"], e["aux_state"].to(DEVICE).float()), "aux targets are not the expert rows'"
            assert torch.equal(alg.aux_count, count_before + n_exp), "normalizer must see expert rows only"
            assert losses["aux_state"] > 0
            checked += 1
        return (f"{checked} updates: aux head input bitwise == encoder features of the 48 expert rows (rows 16:64 of 64), "
                f"targets == expert aux_state, normalizer +48/update; online obs carried no aux_state")

    def test_aux_expert_only_no_expert_rows(self):
        alg = build(self.args.agent_yaml, self.expert, aux_expert_only=True, expert_ratio=0.001,
                    _obs_groups=("image", "vision_state"))
        self.load(alg, RESET)
        fill(alg, EP_LEN + 16, with_aux=False)
        losses = alg.update()
        assert alg.num_expert == 0 and losses["aux_state"] == 0.0 and alg.expert_extras is None
        return "expert share rounding to 0 rows: aux skipped, no crash"

    def test_missing_group_rejected(self):
        bad = make_expert_buffer(os.path.join(self.tmp, "no_aux.pt"), groups=("image", "vision_state"))
        try:
            build(self.args.agent_yaml, bad, aux_expert_only=True, _obs_groups=("image", "vision_state"))
        except AssertionError as e:
            assert "lack" in str(e), e
            return f"expert buffer without aux_state rejected: {str(e)[-60:]}"
        raise AssertionError("expert buffer lacking aux_state was accepted")


def check_run(args) -> None:
    """Audit an end-to-end smoke run (real_world_rl_sim_smoke.sh): counters, LRs, aux keys, weights moved, Adam steps."""
    import glob

    from rsl_rl_flashsac.utils import warmup_cosine_decay_scheduler

    with open(os.path.join(args.run_dir, "params", "agent.yaml")) as f:
        cfg = yaml.unsafe_load(f)
    a = cfg["algorithm"]
    per_it = a["num_learning_epochs"] * a["num_mini_batches"]
    ckpts = sorted(glob.glob(os.path.join(args.run_dir, "model_*.pt")), key=lambda p: int(p.split("_")[-1][:-3]))
    assert ckpts, f"no checkpoints in {args.run_dir}"
    last = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
    src = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n_upd = last["update_step"]
    it = last["iter"]
    assert n_upd == (it + 1) * per_it, f"update_step {n_upd} != (iter {it} + 1) x {per_it}"
    f = warmup_cosine_decay_scheduler(init_value=a["learning_rate_init"], peak_value=a["learning_rate_peak"],
                                      end_value=a["learning_rate_end"], warmup_steps=a["learning_rate_warmup_steps"],
                                      decay_steps=cfg["max_iterations"] * per_it)
    n_act = (n_upd + a["actor_update_period"] - 1) // a["actor_update_period"]
    peak = a["learning_rate_peak"]
    want = {"critic": f(n_upd), "encoder": f(n_upd), "actor": f(n_act) * a["actor_learning_rate"] / peak,
            "temperature": f(n_act) * a["temperature_learning_rate"] / peak}
    lines = []
    for name, w in want.items():
        got = last[f"{name}_optimizer_state_dict"]["param_groups"][0]["lr"]
        assert abs(got - w) <= 1e-9 * w, f"{name} lr {got} != {w}"
        steps = {float(s["step"]) for s in last[f"{name}_optimizer_state_dict"]["state"].values()}
        want_steps = n_act if name in ("actor", "temperature") else n_upd
        assert steps == {float(want_steps)}, f"{name} Adam steps {steps} != {want_steps} (fresh optimizer)"
        lines.append(f"{name} lr {got:.4g} Adam steps {want_steps}")
    has_aux = "aux_head_state_dict" in last
    if args.expect_aux == "none":
        assert not has_aux and not a["aux_group"], "aux head saved although aux was removed"
    else:
        assert has_aux and a["aux_expert_only"], "expected an aux head trained on expert rows"
        st = {float(s["step"]) for s in last["aux_optimizer_state_dict"]["state"].values()}
        assert st == {float(n_upd)}, f"aux Adam steps {st} != {n_upd}"
        dcount = float(last["aux_normalizer"]["count"] - src["aux_normalizer"]["count"])
        n_exp = round(a["expert_ratio"] * a["mini_batch_size"])
        assert dcount == n_upd * n_exp, f"aux normalizer saw {dcount} rows, expected {n_upd} x {n_exp} expert rows"
        lines.append(f"aux normalizer +{dcount:.0f} rows = {n_upd} updates x {n_exp} expert rows")
    moved = {}
    for key in ("actor_state_dict", "critic_state_dict", "encoder_state_dict"):
        d = [float((last[key][k].float() - src[key][k].float()).abs().max()) for k in src[key] if src[key][k].is_floating_point()]
        moved[key] = max(d)
        assert moved[key] > 0, f"{key} did not change"
    print(f"[check_run] PASS {os.path.basename(args.run_dir)}: {len(ckpts)} ckpts, iter {it}, update_step {n_upd}; "
          + "; ".join(lines) + "; max|dW| " + ", ".join(f"{k.split('_')[0]} {v:.2e}" for k, v in moved.items()))


def unit(args) -> None:
    t = Tests(args)
    names = [n for n in dir(t) if n.startswith("test_") and (not args.only or n in args.only)]
    failed = 0
    for n in names:
        try:
            print(f"PASS {n}: {getattr(t, n)()}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {type(e).__name__}: {e}")
    print(f"{len(names) - failed}/{len(names)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("unit", "dump"):
        s = sub.add_parser(name)
        s.add_argument("--ckpt", required=True)
        s.add_argument("--agent_yaml", required=True)
        if name == "dump":
            s.add_argument("--variant", choices=("full_load", "reset"), required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--override", nargs=2, action="append", metavar=("KEY", "VALUE"))
        else:
            s.add_argument("--only", nargs="*")
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--expect_diff", action="store_true")
    s = sub.add_parser("check_run")
    s.add_argument("--run_dir", required=True)
    s.add_argument("--ckpt", required=True)
    s.add_argument("--expect_aux", choices=("none", "expert_only"), required=True)
    a = p.parse_args()
    {"unit": unit, "dump": dump, "compare": compare, "check_run": check_run}[a.cmd](a)
