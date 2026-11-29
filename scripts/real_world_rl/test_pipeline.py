# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the actor / labeler / train.py plumbing with the fake env backend (no Isaac Sim, no robot).

    python test_pipeline.py --ckpt <pretrained model_*.pt> --agent_yaml <its params/agent.yaml> [--only test_x ...]
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "reinforcement_learning", "flashsac"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import protocol  # noqa: E402
from actor import run_actor  # noqa: E402
from envs.fake import FakeEnv  # noqa: E402
from labeler import run_labeler  # noqa: E402
from labelers.base import OracleLabeler  # noqa: E402

PY = sys.executable
PYPATH = os.environ.get("PYTHONPATH", "")


def publish_versions(src: str, root: str, versions: list, delay: float):
    """Publish copies of a policy file as successive versions (a fake learner)."""
    for v in versions:
        time.sleep(delay)
        protocol.publish_policy(root, v, lambda f: f.write(open(src, "rb").read()))


class Tests:
    def __init__(self, args):
        self.args = args
        self.tmp = tempfile.mkdtemp(prefix="rwrl_pipe_", dir=os.path.join(REPO, "runs") if os.path.isdir(os.path.join(REPO, "runs")) else None)
        # a real stochastic policy (v0 of the checkpoint) via learner.py --publish_only
        self.policy_root = os.path.join(self.tmp, "policy_src")
        subprocess.run([PY, os.path.join(HERE, "learner.py"), "--root", self.policy_root, "--agent_yaml", args.agent_yaml,
                        "--init_checkpoint", args.ckpt, "--recipe", os.path.join(HERE, "recipe_1env.yaml"),
                        "--set", "algorithm.expert_ratio=0.0", "algorithm.use_compile=false", "--total_updates", "100",
                        "--log_dir", os.path.join(self.tmp, "pl"), "--publish_only", "--device", "cpu"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.policy_file = protocol.latest_policy(self.policy_root)[1]

    def test_lag_limit(self):
        out = []
        for lag in (0, 1):
            root = tempfile.mkdtemp(dir=self.tmp)
            pub = threading.Thread(target=publish_versions, args=(self.policy_file, root, list(range(6)), 0.6))
            pub.start()
            t0 = time.time()
            run_actor(FakeEnv(max_steps=10, terminate_prob=0.0, seed=lag), root, 5, max_lag=lag, poll=0.05,
                      log=lambda s: None)
            pub.join()
            vs = [int(protocol.read_episode(root, i)["policy_version"]) for i in range(5)]
            assert all(v >= i - lag for i, v in enumerate(vs)), (lag, vs)
            out.append(f"lag {lag}: versions {vs} ({time.time() - t0:.1f} s)")
        assert out[0] != out[1]
        return "; ".join(out) + " -> every episode i used a policy >= v(i - lag)"

    def test_recorded_policy_alignment(self):
        root = tempfile.mkdtemp(dir=self.tmp)
        protocol.publish_policy(root, 0, lambda f: f.write(open(self.policy_file, "rb").read()))
        torch.manual_seed(3)
        run_actor(FakeEnv(max_steps=60, terminate_prob=0.02, seed=1), root, 4, max_lag=10, log=lambda s: None)
        pol = torch.jit.load(protocol.policy_path(root, 0))
        seg_lengths, n = [], 0
        for i in range(4):
            ep = protocol.read_episode(root, i)
            T = ep["action"].shape[0]
            with torch.no_grad():  # one obs at a time, as the actor does (CPU kernels differ by batch size)
                ms = [pol.mean_and_std(torch.from_numpy(ep["image"][t:t + 1]), torch.from_numpy(ep["state"][t:t + 1]))
                      for t in range(T)]
            mean, std = torch.cat([m for m, _ in ms]), torch.cat([s_ for _, s_ in ms])
            assert torch.equal(mean, torch.from_numpy(ep["policy_mean"])), "stored obs / policy mean misaligned"
            a = torch.from_numpy(ep["action"]).double().clamp(-1 + 1e-7, 1 - 1e-7)
            eps = (torch.atanh(a) - mean.double()) / std.double()
            # FlashSAC exploration: one noise vector held for 1..16 steps -> eps piecewise constant
            run = 1
            for t in range(1, T):
                if torch.allclose(eps[t], eps[t - 1], atol=1e-3):
                    run += 1
                else:
                    seg_lengths.append(run)
                    run = 1
            n += T
        assert max(seg_lengths) <= 16 and len(seg_lengths) > 5, seg_lengths
        return (f"{n} steps / 4 episodes: recomputed policy mean from STORED obs bitwise == recorded; implied noise "
                f"piecewise constant in {len(seg_lengths)} segments of 1..{max(seg_lengths)} steps (zeta max 16)")

    def test_actor_and_labeler_restart(self):
        root = tempfile.mkdtemp(dir=self.tmp)
        protocol.publish_policy(root, 0, lambda f: f.write(open(self.policy_file, "rb").read()))
        run_actor(FakeEnv(max_steps=20, seed=2), root, 3, max_lag=10, log=lambda s: None)
        run_labeler(OracleLabeler(), root, 2, log=lambda s: None)
        stamps = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(root, "*", "ep_*.npz"))}
        run_actor(FakeEnv(max_steps=20, seed=3), root, 5, max_lag=10, log=lambda s: None)
        run_labeler(OracleLabeler(), root, 5, log=lambda s: None)
        eps = sorted(os.listdir(os.path.join(root, "episodes")))
        labs = sorted(os.listdir(os.path.join(root, "labels")))
        assert eps == labs == [f"ep_{i:06d}.npz" for i in range(5)], (eps, labs)
        assert all(os.path.getmtime(p) == t for p, t in stamps.items()), "restart rewrote existing files"
        for i in range(5):
            ep, lab = protocol.read_episode(root, i), protocol.read_label(root, i, protocol.read_episode(root, i)["action"].shape[0])
            assert np.array_equal(lab["reward"], ep["info_oracle_reward"].astype(np.float32))
            assert np.array_equal(lab["success"], ep["info_oracle_success"].astype(np.uint8))
        return "actor 3 -> 5 and labeler 2 -> 5 continue at the first missing index, nothing rewritten; oracle labels == recorded"

    def _config(self, root, max_episodes, actor_env, extra_actor=None):
        host = ["env", f"PYTHONPATH={PYPATH}", PY]
        cfg = {"root": root, "runtimes": {"host": host},
               "learner": {"runtime": "host", "agent_yaml": self.args.agent_yaml, "init_checkpoint": self.args.ckpt,
                           "recipe": os.path.join(HERE, "recipe_1env.yaml"), "env_vars": {"CUDA_VISIBLE_DEVICES": ""},
                           "set": ["algorithm.expert_ratio=0.0", "algorithm.use_compile=false", "algorithm.mini_batch_size=64",
                                   "algorithm.replay_buffer_size=4096"],
                           "total_updates": 2000, "save_every": 2, "extra_args": ["--device", "cpu"]},
               "actor": {"runtime": "host", "max_episodes": max_episodes, "seed": 0, "env": actor_env,
                         "policy_timeout": 300, **(extra_actor or {})},
               "labeler": {"runtime": "host", "type": "oracle"}}
        path = os.path.join(self.tmp, f"cfg_{os.path.basename(root)}.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f)
        return path

    def _train(self, cfg_path, extra, timeout=900):
        t0 = time.time()
        r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--config", cfg_path, *extra], capture_output=True,
                           text=True, timeout=timeout)
        return r, time.time() - t0

    def test_new_session_by_default(self):
        """No flag -> a fresh <config root>/<timestamp> session every launch; --resume latest / <dir> continues one;
        --root on a directory holding a session is refused."""
        base = os.path.join(self.tmp, "sessions")
        cfg = self._config(base, 2, {"type": "fake", "max_steps": 10, "seed": 1})
        old = os.path.join(base, "20200101_000000")
        protocol.publish_policy(old, 0, lambda f: f.write(open(self.policy_file, "rb").read()))
        new = []
        for _ in range(2):
            r, _ = self._train(cfg, ["--dry_run"])
            assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
            new.append(r.stdout.split("[train] new session ")[1].split()[0])
            time.sleep(1.1)
        assert len(set(new + [old])) == 3 and all(os.path.dirname(d) == base for d in new), new
        assert all(not os.path.exists(os.path.join(d, "policies")) for d in new)
        r, _ = self._train(cfg, ["--dry_run", "--resume", old])
        assert r.returncode == 0 and f"resuming session {old}" in r.stdout, r.stdout[-1500:]
        r, _ = self._train(cfg, ["--dry_run", "--root", old])
        assert r.returncode != 0 and "already holds a session" in r.stdout + r.stderr, r.stdout + r.stderr
        r, _ = self._train(cfg, ["--dry_run", "--resume", "latest"])
        assert r.returncode == 0 and f"resuming session {sorted(new)[-1]}" in r.stdout, r.stdout[-1500:]
        assert sorted(os.listdir(os.path.join(old, "policies"))) == ["latest.json", "policy_000000.pt"]
        return (f"2 plain launches -> 2 new timestamped sessions next to an existing one (untouched); --resume <dir> "
                f"and --resume latest continue; --root on an existing session refused")

    def test_train_end_to_end_and_resume(self):
        root = os.path.join(self.tmp, "e2e")
        env = {"type": "fake", "max_steps": 40, "terminate_prob": 0.01, "seed": 5}
        r, dt = self._train(self._config(root, 4, env), ["--root", root])
        assert r.returncode == 0, r.stdout[-2000:] + open(os.path.join(root, "logs", "learner.log")).read()[-3000:]
        r2, dt2 = self._train(self._config(root, 7, env), ["--resume", root])
        assert r2.returncode == 0, r2.stdout[-2000:]
        learner_log = open(os.path.join(root, "logs", "learner.log")).read()
        assert "resuming from" in learner_log and "model_4.pt" in learner_log, learner_log[-1500:]
        ck = torch.load(os.path.join(root, "learner", "model_7.pt"), map_location="cpu", weights_only=False)
        n_tr = sum(protocol.read_episode(root, i)["action"].shape[0] for i in range(7))
        assert ck["infos"]["episodes"] == 7 and ck["infos"]["transitions"] == n_tr and ck["update_step"] == n_tr, ck["infos"]
        vs = [int(protocol.read_episode(root, i)["policy_version"]) for i in range(7)]
        assert vs == list(range(7)), vs  # default max_lag 0: lockstep
        pols = sorted(p for p in os.listdir(os.path.join(root, "policies")) if p.endswith(".pt"))
        assert pols[-1] == "policy_000007.pt", pols
        chk = subprocess.run([PY, os.path.join(HERE, "check_run.py"), "--root", root], capture_output=True, text=True)
        assert chk.returncode == 0 and "[check] PASS" in chk.stdout, chk.stdout[-1500:] + chk.stderr[-1500:]
        return (f"train.py 4 episodes ({dt:.0f} s) then re-run to 7 ({dt2:.0f} s): learner resumed from model_4, "
                f"{n_tr} transitions -> {ck['update_step']} updates, policy versions used {vs}, published v0..v7; check_run.py PASS")

    def test_stop_marker_ends_learner_and_labeler(self):
        """After the actor quits (STOP.json), the labeler and learner finish the kept episodes and exit on their own;
        the learner saves a final checkpoint. train.py --resume removes the marker and continues the session."""
        root = os.path.join(self.tmp, "stop")
        env = {"type": "fake", "max_steps": 30, "terminate_prob": 0.0, "seed": 9}
        r, _ = self._train(self._config(root, 3, env), ["--root", root])
        assert r.returncode == 0, r.stdout[-2000:]
        protocol.write_stop(root, 3)
        t0 = time.time()  # re-running train.py (here only the labeler, all 3 episodes already labeled) drops the marker
        r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--config", self._config(root, 3, env), "--resume", root,
                            "--only", "labeler"], capture_output=True, text=True, timeout=300)
        dt = time.time() - t0
        assert r.returncode == 0 and not os.path.exists(protocol.stop_path(root)), (r.returncode, r.stdout[-1500:])
        protocol.write_stop(root, 3)
        cfg = self._config(root, 50, env)  # a 50-episode session the actor ended after 3
        with open(cfg) as f:
            c = yaml.safe_load(f)
        from labeler import run_labeler
        from labelers.base import make_labeler

        n = run_labeler(make_labeler(c["labeler"]), root, 50, poll=0.05, log=lambda s_: None)
        assert n == 3, n
        lr = subprocess.run([PY, os.path.join(HERE, "learner.py"), "--root", root, "--agent_yaml", self.args.agent_yaml,
                             "--resume", "auto", "--recipe", os.path.join(HERE, "recipe_1env.yaml"), "--set",
                             "algorithm.expert_ratio=0.0", "algorithm.use_compile=false", "algorithm.mini_batch_size=64",
                             "algorithm.replay_buffer_size=4096", "--total_updates", "2000", "--log_dir",
                             os.path.join(root, "learner"), "--max_episodes", "50", "--save_every", "2", "--device", "cpu",
                             "--poll", "0.1"], capture_output=True, text=True, timeout=600,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        assert lr.returncode == 0 and "actor stopped at 3 episodes" in lr.stdout, lr.stdout[-2000:] + lr.stderr[-1500:]
        assert os.path.exists(os.path.join(root, "learner", "model_3.pt"))
        return (f"train.py removed a stale STOP.json at launch (--resume continues the session, {dt:.0f} s); with STOP=3 "
                f"the labeler returns after 3 episodes and the learner resumes, finds nothing new, saves model_3 and exits 0")

    def test_ctrl_c_saves_learner(self):
        """Ctrl-C on train.py mid-session: the learner finishes its episode, saves, exits; --resume continues from it."""
        import signal

        root = os.path.join(self.tmp, "ctrlc")
        env = {"type": "fake", "max_steps": 30, "terminate_prob": 0.0, "seed": 11}
        out = open(os.path.join(self.tmp, "ctrlc_train.log"), "w")
        proc = subprocess.Popen([PY, os.path.join(HERE, "train.py"), "--config", self._config(root, 50, env), "--root",
                                 root], stdout=out, stderr=subprocess.STDOUT)
        llog = os.path.join(root, "logs", "learner.log")
        t0 = time.time()
        while not (os.path.exists(llog) and "[learner] ep 2:" in open(llog).read()):
            assert proc.poll() is None, open(out.name).read()[-1500:]
            assert time.time() - t0 < 300, "learner never reached episode 3"
            time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=150)
        log = open(llog).read()
        ckpts = sorted(glob.glob(os.path.join(root, "learner", "model_*.pt")), key=lambda q: int(q.split("_")[-1][:-3]))
        assert rc == 130 and "shutdown: saving at" in log and ckpts, (rc, log[-1500:])
        k = int(ckpts[-1].split("_")[-1][:-3])
        ck = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        assert k >= 3 and ck["infos"]["episodes"] == k and f"[learner] ep {k - 1}:" in log, (k, ck["infos"])
        time.sleep(2)
        left = subprocess.run(["pgrep", "-f", root], capture_output=True, text=True).stdout.split()
        assert not left, f"processes left running: {left}"
        r, _ = self._train(self._config(root, k + 1, env), ["--resume", root])
        log2 = open(llog).read()
        assert r.returncode == 0 and f"resuming from {ckpts[-1]}" in log2, (r.stdout[-1500:], log2[-1500:])
        return (f"SIGINT to train.py after the learner's 3rd episode -> exit 130 after the learner finished, saved model_{k} "
                f"(= all {k} ingested episodes) and exited; no process left; --resume continued from model_{k}")

    def test_train_stops_all_on_failure(self):
        root = os.path.join(self.tmp, "fail")
        # an invalid env kwarg crashes the actor at start-up; learner + labeler must be stopped
        env = {"type": "fake", "max_steps": 40, "not_an_arg": 1}
        r, dt = self._train(self._config(root, 4, env), ["--root", root], timeout=180)
        assert r.returncode == 1 and "['actor'] exited" in r.stdout, r.stdout[-1500:]
        time.sleep(2)
        left = subprocess.run(["pgrep", "-f", f"{root}"], capture_output=True, text=True).stdout.split()
        assert not left, f"processes left running: {left}"
        return f"actor crash -> train.py exit 1 after {dt:.0f} s, learner and labeler stopped, no process left"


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
            print(f"FAIL {n}: {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print(f"{len(names) - failed}/{len(names)} passed")
    if failed:
        print(f"kept {t.tmp} for inspection")
    else:
        shutil.rmtree(t.tmp, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
