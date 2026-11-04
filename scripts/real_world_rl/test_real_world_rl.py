# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the real-world RL stochastic policy export and learner (no Isaac Sim needed).

    python test_real_world_rl.py --ckpt <pretrained model_*.pt> --agent_yaml <its params/agent.yaml> [--only test_x ...]
"""

import argparse
import copy
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "reinforcement_learning", "flashsac"))
import test_real_world_rl_finetune as harness  # noqa: E402  (sets deterministic CUDA flags)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import protocol  # noqa: E402
from learner import Learner, set_dotted  # noqa: E402

from rsl_rl_flashsac.runners import OffPolicyRunner  # noqa: E402
from rsl_rl_flashsac.utils import build_truncated_zeta_cdf, warmup_cosine_decay_scheduler  # noqa: E402
from uwlab_rl.flashsac.export import ExportedPolicy, build_stochastic_policy  # noqa: E402

DEV = "cuda:0"
IMG, ST = (6, 64, 64), 19


def recipe_cfg(agent_yaml: str, expert: str, total_updates: int = 2000, **extra) -> dict:
    with open(agent_yaml) as f:
        cfg = yaml.unsafe_load(f)
    with open(os.path.join(HERE, "recipe_1env.yaml")) as f:
        ov = yaml.safe_load(f)
    ov.update({"algorithm.expert_buffer_path": expert, "algorithm.use_compile": False,
               "algorithm.learning_rate_decay_steps": total_updates, "algorithm.mini_batch_size": 64,
               "algorithm.expert_buffer_mmap": False, "logger": "tensorboard"})
    ov.update(extra)
    for k, v in ov.items():
        set_dotted(cfg, k, v)
    return cfg


def synth_episode(rng: np.random.Generator, T: int, end_reason: str, policy_version: int = 0) -> dict:
    image = rng.integers(0, 256, size=(T + 1, *IMG), dtype=np.uint8)
    state = rng.standard_normal((T + 1, ST)).astype(np.float32)
    action = np.tanh(rng.standard_normal((T, 7))).astype(np.float32)
    success = np.zeros(T, dtype=np.uint8)
    if rng.random() < 0.7:
        success[rng.integers(T // 2, T):] = 1
    reward = (0.1 * success - 1e-3 * rng.random(T)).astype(np.float32)
    return dict(image=image, state=state, action=action, end_reason=end_reason, policy_version=policy_version,
                reward=reward, success=success)


def write(root: str, idx: int, ep: dict) -> None:
    protocol.write_episode(root, idx, ep["image"], ep["state"], ep["action"], ep["end_reason"], ep["policy_version"])
    protocol.write_label(root, idx, ep["reward"], ep["success"])


EPISODES = [(160, "timeout"), (37, "terminated"), (160, "timeout"), (55, "aborted"), (160, "timeout")]


class ReplayEnv:
    """VecEnv that replays recorded episodes like an Isaac env: after done it returns the NEXT episode's first obs
    (reset), with the true final obs in extras["time_outs_obs"] for time-outs."""

    def __init__(self, eps: list, action_scale, device: str):
        self.num_envs, self.device, self.cfg = 1, device, {}
        self.action_scale = torch.tensor(action_scale, dtype=torch.float32)
        self.action_bias = torch.zeros_like(self.action_scale)
        self.num_actions = 7
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)
        self.max_episode_length = 160
        self.steps = []
        for ei, ep in enumerate(eps):
            T = ep["action"].shape[0]
            for t in range(T):
                self.steps.append((ei, t, T))
        self.eps, self.i = eps, 0

    def _obs(self, ei: int, t: int) -> TensorDict:
        ep = self.eps[ei]
        return TensorDict({"image": torch.from_numpy(ep["image"][t:t + 1]).float(),
                           "vision_state": torch.from_numpy(ep["state"][t:t + 1]).float()}, batch_size=[1]).to(self.device)

    def get_observations(self) -> TensorDict:
        ei, t, _ = self.steps[self.i]
        return self._obs(ei, t)

    def current_action(self) -> torch.Tensor:
        ei, t, _ = self.steps[self.i]
        return torch.from_numpy(self.eps[ei]["action"][t:t + 1]).to(self.device)

    def step(self, actions):
        ei, t, T = self.steps[self.i]
        ep = self.eps[ei]
        rew = torch.tensor([float(ep["reward"][t])], device=self.device)
        last = t == T - 1
        timeout = last and ep["end_reason"] != "terminated"
        extras = {"time_outs": torch.tensor([float(timeout)], device=self.device)}
        if timeout:
            extras["time_outs_obs"] = self._obs(ei, T)
        self.i += 1
        if last:
            nxt = self._obs(ei + 1, 0) if ei + 1 < len(self.eps) else self._obs(ei, T)
        else:
            nxt = self._obs(ei, t + 1)
        return nxt, rew, torch.tensor([float(last)], device=self.device), extras


def buffer_state(rb) -> dict:
    out = {f"obs.{k}": v[: rb._num_in_buffer].cpu() for k, v in rb._observations.items()}
    out.update(actions=rb._actions[: rb._num_in_buffer].cpu(), rewards=rb._rewards[: rb._num_in_buffer].cpu(),
               terminated=rb._terminateds[: rb._num_in_buffer].cpu(), truncated=rb._truncateds[: rb._num_in_buffer].cpu(),
               num=torch.tensor(rb._num_in_buffer), idx=torch.tensor(rb._current_idx))
    return out


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="rwrl_test_")
        self.expert = harness.make_expert_buffer(os.path.join(self.tmp, "expert.pt"))

    def new_root(self, n_eps=None, seed=0):
        root = tempfile.mkdtemp(dir=self.tmp)
        rng = np.random.default_rng(seed)
        eps = [synth_episode(rng, T, r) for T, r in (EPISODES if n_eps is None else EPISODES[:n_eps])]
        for i, ep in enumerate(eps):
            write(root, i, ep)
        return root, eps

    def learner(self, root, utd=1.0, total_updates=2000, **extra):
        torch.manual_seed(0)
        cfg = recipe_cfg(self.args.agent_yaml, self.expert, total_updates, **extra)
        lr = Learner(root, cfg, os.path.join(root, "logs"), device=DEV, utd=utd)
        lr.load_init(self.args.ckpt)
        return lr

    # -- (1) export -------------------------------------------------------------------------------------------------
    def test_act_matches_flashsac_act(self):
        lr = self.learner(self.new_root(1)[0])
        alg = lr.alg
        g = torch.Generator().manual_seed(3)
        obs = [TensorDict({"image": torch.randint(0, 256, (1, *IMG), generator=g).float(),
                           "vision_state": torch.randn(1, ST, generator=g)}, batch_size=[1]).to(DEV) for _ in range(300)]
        pol = build_stochastic_policy(alg, *lr._example, device=DEV)
        alg._cached_noise, alg._noise_repeat_count, alg._noise_repeat_n = None, 0, 1
        torch.manual_seed(42)
        a_ref, n_ref = [], []
        for o in obs:
            a_ref.append(alg.act(o).clone())
            n_ref.append(alg._noise_repeat_n)
        torch.manual_seed(42)
        a_exp, n_exp = [], []
        for o in obs:
            a, a_env = pol.act(o["image"].to(torch.uint8), o["vision_state"])
            a_exp.append(a)
            n_exp.append(int(pol.repeat_n))
            assert torch.allclose(a_env, pol.to_env(a))
        a_ref, a_exp = torch.cat(a_ref), torch.cat(a_exp)
        assert n_ref == n_exp, "noise repeat schedule differs"
        err = float((a_ref - a_exp).abs().max())
        assert err < 1e-5, f"max |act(export) - FlashSAC.act| = {err}"
        switches = sum(1 for i in range(1, len(n_ref)) if n_ref[i] != n_ref[i - 1])
        return f"300 steps, same seed: actions max diff {err:.1e}, identical noise-repeat schedule (>= {switches} redraws)"

    def test_cpu_export_matches_live_actor(self):
        lr = self.learner(self.new_root(1)[0])
        alg = lr.alg
        pol = lr.policy()
        g = torch.Generator().manual_seed(5)
        img = torch.randint(0, 256, (64, *IMG), generator=g, dtype=torch.uint8)
        st = torch.randn(64, ST, generator=g)
        enc_cpu, act_cpu = copy.deepcopy(alg.encoder).cpu().eval(), copy.deepcopy(alg.actor).cpu().eval()
        with torch.no_grad():
            m_cpu, s_cpu = act_cpu.get_mean_and_std(enc_cpu(img.float(), st), training=False)
            det_ref = ExportedPolicy(enc_cpu, act_cpu)(img, st)
            m, s = pol.mean_and_std(img, st)
            gpu = {}
            for tf32 in (False, True):
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
                mg, _ = alg.actor.get_mean_and_std(alg.encoder(img.to(DEV).float(), st.to(DEV)), training=False)
                gpu[tf32] = float((mg.cpu() - m_cpu).abs().max())
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
            e_mean, e_std = float((m - m_cpu).abs().max()), float((s - s_cpu).abs().max())
            e_det = float((pol(img, st) - det_ref).abs().max())
        assert e_mean < 1e-5 and e_std < 1e-5, (e_mean, e_std)
        assert e_det < 1e-5, e_det
        assert gpu[False] < 1e-4, gpu
        a, a_env = pol.act(img[:1], st[:1])
        assert not pol(img, st).requires_grad and not a.requires_grad and not a_env.requires_grad, "export tracks grads"
        assert not any(p.requires_grad for p in pol.parameters()), "exported parameters require grad"
        return (f"CPU TorchScript vs CPU eager live actor: mean {e_mean:.1e}, std {e_std:.1e}; forward vs ExportedPolicy "
                f"{e_det:.1e}; GPU eager vs CPU: {gpu[False]:.1e} fp32, {gpu[True]:.1e} with TF32 (GPU-side precision)")

    def test_noise_repeat_distribution(self):
        lr = self.learner(self.new_root(1)[0])
        pol = lr.policy()
        img, st = lr._example
        torch.manual_seed(7)
        lengths, run, prev = [], 0, None
        for _ in range(20000):
            pol.act(img, st)
            noise = pol.cached_noise.clone()
            if prev is not None and not torch.equal(noise, prev):
                lengths.append(run)
                run = 0
            run += 1
            prev = noise
        cdf = build_truncated_zeta_cdf(mu=2.0, max_n=16)
        pmf = torch.diff(cdf, prepend=torch.zeros(1)).numpy()
        counts = np.bincount(np.array(lengths), minlength=17)[1:17]
        expected = pmf * counts.sum()
        chi2 = float((((counts - expected) ** 2) / expected).sum())
        assert chi2 < 37.7, f"chi2 {chi2:.1f} (15 dof, p=0.001 critical 37.7)"
        return f"{len(lengths)} noise segments: repeat lengths match truncated zeta(2, 16), chi2 {chi2:.1f} (15 dof)"

    def test_publish_versions(self):
        root, _ = self.new_root(2)
        lr = self.learner(root)
        p0 = lr.publish()
        lr.ingest(0)
        lr.train()
        p1 = lr.publish()
        v, path = protocol.latest_policy(root)
        assert v == 1 and path == p1, (v, path)
        img, st = lr._example
        a0, a1 = torch.jit.load(p0), torch.jit.load(p1)
        fresh = lr.policy()
        d01 = float((a0(img, st) - a1(img, st)).abs().max())
        d1 = float((a1(img, st) - fresh(img, st)).abs().max())
        assert d01 > 0 and d1 == 0, (d01, d1)
        assert not glob.glob(os.path.join(root, "policies", "*.tmp*"))
        return f"v0 -> v1 after {lr.alg.update_step} updates: outputs differ ({d01:.1e}); latest.json -> v1 == current actor"

    # -- (2) learner ------------------------------------------------------------------------------------------------
    def test_ingest_matches_runner_learn(self):
        root, eps = self.new_root()
        lr = self.learner(root)
        for i in range(len(eps)):
            lr.ingest(i, log=False)
        cfg = recipe_cfg(self.args.agent_yaml, self.expert)
        cfg["algorithm"]["num_mini_batches"] = 1
        cfg["num_steps_per_env"] = 1
        env = ReplayEnv(eps, cfg["action_bound_scale"], DEV)
        torch.manual_seed(0)
        ref = OffPolicyRunner(env, cfg, log_dir=None, device=DEV)
        ref.load(self.args.ckpt, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        alg = ref.alg

        def act(obs):
            alg._last_obs, alg._last_actions = obs, env.current_action()
            return alg._last_actions

        alg.act = alg.act_random = act
        alg.update = lambda: {}
        ref.learn(num_learning_iterations=len(env.steps))
        a, b = buffer_state(lr.alg.replay_buffer), buffer_state(alg.replay_buffer)
        diff = [k for k in a if not torch.equal(a[k], b[k])]
        assert not diff, f"replay buffer differs from the training path in {diff}"
        ea, eb = lr.alg.replay_buffer._episode_end_next_observations, alg.replay_buffer._episode_end_next_observations
        assert set(ea) == set(eb), (sorted(ea), sorted(eb))
        term = b["terminated"].bool()
        same = differ_term = 0
        for idx in ea:
            eq = all(torch.equal(ea[idx][k].cpu(), eb[idx][k].cpu()) for k in ea[idx])
            if eq:
                same += 1
            else:
                assert term[idx], f"episode-end next obs differs at a non-terminated transition {idx}"
                differ_term += 1
        n = int(a["num"])
        return (f"{n} stored n-step transitions from {len(eps)} episodes (timeout/terminated/aborted) bitwise == "
                f"OffPolicyRunner.learn() on a replay env; {same} episode-end next obs equal, {differ_term} differ only "
                f"at terminated transitions (learner keeps the true final obs, Isaac the reset obs; masked in the target)")

    def test_utd_cadence_and_lr(self):
        root, eps = self.new_root(3)
        out = []
        for utd in (1.0, 0.5):
            lr = self.learner(root, utd=utd, total_updates=1000)
            f = warmup_cosine_decay_scheduler(init_value=3e-5, peak_value=3e-5, end_value=1.5e-5, warmup_steps=0,
                                              decay_steps=1000)
            for i in range(len(eps)):
                lr.ingest(i, log=False)
                lr.train()
                want = int(round(utd * lr.n_transitions))
                assert lr.alg.update_step == want, (utd, i, lr.alg.update_step, want)
                k, ka = lr.alg.update_step, (lr.alg.update_step + 1) // 2
                for name, w in (("critic", f(k)), ("encoder", f(k)), ("actor", f(ka) / 6), ("temperature", f(ka))):
                    got = getattr(lr.alg, f"{name}_optimizer").param_groups[0]["lr"]
                    assert abs(got - w) <= 1e-12, (name, got, w)
            out.append(f"utd {utd}: {lr.alg.update_step} updates for {lr.n_transitions} transitions")
        return "; ".join(out) + "; LRs == analytic cosine (actor 5e-6 = 1/6 of 3e-5) after every episode"

    def test_resume_is_bitwise_continuation(self):
        root, eps = self.new_root(4)
        a = self.learner(root)
        for i in range(2):
            a.ingest(i)
            a.train()
        ckpt = a.save()
        for i in range(2, 4):
            a.ingest(i)
            a.train()
        sa = harness.state_of(a.alg)
        torch.manual_seed(999)  # a fresh process would have arbitrary RNG state
        cfg = recipe_cfg(self.args.agent_yaml, self.expert)
        b = Learner(root, cfg, os.path.join(root, "logs_b"), device=DEV)
        b.resume(ckpt)
        assert b.n_episodes == 2 and b.alg.update_step == int(round(b.n_transitions))
        for i in range(2, 4):
            b.ingest(i)
            b.train()
        sb = harness.state_of(b.alg)
        diff = [k for k in sa if not torch.equal(sa[k], sb[k])]
        assert not diff, f"{len(diff)}/{len(sa)} tensors differ after resume, e.g. {diff[:4]}"
        return f"interrupted at episode 2 + resumed == uninterrupted: all {len(sa)} tensors bitwise equal after 4 episodes"

    def test_learner_process_end_to_end(self):
        root = tempfile.mkdtemp(dir=self.tmp)
        cmd = [sys.executable, "-u", os.path.join(HERE, "learner.py"), "--root", root, "--agent_yaml", self.args.agent_yaml,
               "--init_checkpoint", self.args.ckpt, "--recipe", os.path.join(HERE, "recipe_1env.yaml"),
               "--set", f"algorithm.expert_buffer_path={self.expert}", "algorithm.use_compile=false",
               "algorithm.expert_buffer_mmap=false", "--total_updates", "2000", "--log_dir", os.path.join(root, "logs"),
               "--max_episodes", "4", "--save_every", "2", "--idle_timeout", "120", "--poll", "0.2"]
        log = open(os.path.join(self.tmp, "learner_e2e.log"), "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        rng = np.random.default_rng(11)
        versions = []
        try:
            for i in range(4):  # fake actor: strict lag 0 (waits for the policy trained on all previous episodes)
                t0 = time.time()
                while (protocol.latest_policy(root) or (-1,))[0] < i:
                    assert proc.poll() is None, "learner exited early"
                    assert time.time() - t0 < 300, f"no policy v{i}"
                    time.sleep(0.2)
                v, path = protocol.latest_policy(root)
                pol = torch.jit.load(path)
                T = 40 + 10 * i
                ep = synth_episode(rng, T, "timeout" if i % 2 == 0 else "terminated", policy_version=v)
                acts = [pol.act(torch.from_numpy(ep["image"][t:t + 1]), torch.from_numpy(ep["state"][t:t + 1]))[0]
                        for t in range(T)]
                ep["action"] = torch.cat(acts).numpy()
                write(root, i, ep)
                versions.append(v)
            proc.wait(timeout=300)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.returncode == 0, open(log.name).read()[-2000:]
        pols = sorted(p for p in os.listdir(os.path.join(root, "policies")) if p.endswith(".pt"))
        ck = torch.load(os.path.join(root, "logs", "model_4.pt"), map_location="cpu", weights_only=False)
        n_tr = sum(40 + 10 * i for i in range(4))
        assert ck["infos"]["episodes"] == 4 and ck["infos"]["transitions"] == n_tr and ck["update_step"] == n_tr, ck["infos"]
        assert versions == [0, 1, 2, 3], versions
        assert pols[:5] == [f"policy_{i:06d}.pt" for i in range(5)], pols
        assert glob.glob(os.path.join(root, "logs", "events.out.tfevents.*")), os.listdir(os.path.join(root, "logs"))
        # the last published policy must be the actor AFTER the last episode's updates (== the final checkpoint)
        chk = Learner(root, recipe_cfg(self.args.agent_yaml, self.expert), None, device=DEV)
        chk.runner.load(os.path.join(root, "logs", "model_4.pt"), map_location=DEV)
        img, st = (torch.from_numpy(x[:8]) for x in (ep["image"], ep["state"]))
        d = float((torch.jit.load(os.path.join(root, "policies", pols[4])).mean_and_std(img, st)[0]
                   - chk.policy().mean_and_std(img, st)[0]).abs().max())
        assert d == 0.0, f"published v4 != final checkpoint actor (max diff {d})"
        return (f"learner.py subprocess + fake actor using each published policy's act(): 4 episodes ({n_tr} steps) "
                f"-> {ck['update_step']} updates, policies v0..v4 (v4 == final checkpoint actor), checkpoints at 2 "
                f"and 4, tensorboard written")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--agent_yaml", required=True)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    t = Tests(a)
    names = [n for n in dir(t) if n.startswith("test_") and (not a.only or n in a.only)]
    failed = 0
    for n in names:
        t0 = time.time()
        try:
            msg = getattr(t, n)()
            print(f"PASS {n} ({time.time() - t0:.0f} s): {msg}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {type(e).__name__}: {str(e)[:600]}", flush=True)
    print(f"{len(names) - failed}/{len(names)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
