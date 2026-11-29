# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real-world RL training: one entry point that runs the learner, actor and labeler for an experiment config.

The env backend (actor.env.type: sim | real) and the labeler (labeler.type: oracle | vlm | ...) are chosen in the
config; every component runs as its own process in its own runtime (e.g. the Isaac SIF for the learner and a sim
actor, the robot's python for a real actor) and they communicate only through the queue in ``root`` (protocol.py).
Every launch starts a NEW session in <config root>/<YYYYmmdd_HHMMSS> (no episodes, learner from init_checkpoint).
--resume <session dir | latest> continues one instead: the actor and labeler continue at the first missing episode /
label and the learner resumes from its newest checkpoint.

    python scripts/real_world_rl/train.py --config scripts/real_world_rl/configs/sim2sim.yaml [--resume latest]
        [--root <exact new session dir>] [--dry_run] [--only actor]
"""

from __future__ import annotations

import argparse
import glob
import os
import signal
import subprocess
import sys
import time

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
COMPONENTS = ("labeler", "learner", "actor")


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def has_data(root: str) -> bool:
    return any(os.path.isdir(os.path.join(root, d)) and os.listdir(os.path.join(root, d))
               for d in ("episodes", "labels", "policies", "learner"))


def session_root(base: str, resume: str | None, root: str | None) -> str:
    if resume == "latest":
        found = sorted(d for d in glob.glob(os.path.join(base, "2*_*")) if os.path.isdir(d))
        if not found:
            raise SystemExit(f"[train] --resume latest: no sessions under {base}")
        return found[-1]
    if resume:
        if not has_data(resolve(resume)):
            raise SystemExit(f"[train] --resume {resume}: no session data there")
        return resolve(resume)
    new = resolve(root) if root else os.path.join(base, time.strftime("%Y%m%d_%H%M%S"))
    if has_data(new):
        raise SystemExit(f"[train] {new} already holds a session: pass --resume {new} to continue it")
    return new


def learner_args(cfg: dict, root: str) -> list[str]:
    lc = cfg["learner"]
    args = ["--root", root, "--agent_yaml", resolve(lc["agent_yaml"]), "--init_checkpoint", resolve(lc["init_checkpoint"]),
            "--resume", "auto", "--total_updates", str(lc["total_updates"]), "--utd", str(lc.get("utd", 1.0)),
            "--log_dir", os.path.join(root, "learner"), "--logger", lc.get("logger", "tensorboard"),
            "--max_episodes", str(cfg["actor"]["max_episodes"]), "--save_every", str(lc.get("save_every", 10)),
            "--seed", str(lc.get("seed", 1))]
    if lc.get("recipe"):
        args += ["--recipe", resolve(lc["recipe"])]
    if lc.get("set"):
        args += ["--set", *lc["set"]]
    return args + [str(x) for x in lc.get("extra_args", [])]


def commands(cfg: dict, cfg_path: str) -> dict:
    root = cfg["root"]
    out = {}
    for name in COMPONENTS:
        c = cfg[name]
        runtime = list(cfg["runtimes"][c["runtime"]])
        script = f"scripts/real_world_rl/{name}.py"
        args = learner_args(cfg, root) if name == "learner" else ["--config", cfg_path]
        env = {}
        if c.get("gpu") is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(c["gpu"])
        env.update({k: str(v) for k, v in c.get("env_vars", {}).items()})
        out[name] = (runtime + [script] + args, env)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--only", nargs="*", choices=COMPONENTS, help="Run only these components (default: all).")
    p.add_argument("--dry_run", action="store_true", help="Print the component commands and exit.")
    p.add_argument("--resume", help="Continue a session: its directory, or 'latest' under the config root.")
    p.add_argument("--root", help="Exact directory for a new session (default: <config root>/<timestamp>).")
    a = p.parse_args()
    assert not (a.resume and a.root), "--resume and --root are exclusive"
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    cfg["root"] = session_root(resolve(cfg["root"]), a.resume, a.root)
    print(f"[train] {'resuming' if a.resume else 'new'} session {cfg['root']}", flush=True)
    os.makedirs(os.path.join(cfg["root"], "logs"), exist_ok=True)
    cfg_path = os.path.join(cfg["root"], "config.yaml")  # resolved copy, visible to every runtime under REPO
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    cmds = commands(cfg, cfg_path)
    names = a.only or list(COMPONENTS)
    for n in names:
        print(f"[train] {n}: {' '.join(f'{k}={v}' for k, v in cmds[n][1].items())} {' '.join(cmds[n][0])}", flush=True)
    if a.dry_run:
        return 0
    stop = os.path.join(cfg["root"], "STOP.json")
    if os.path.exists(stop):  # the resumed session was ended by the operator
        os.remove(stop)

    procs = {}

    def stop_all(sig=signal.SIGTERM, grace: float = 90.0):  # the learner finishes its episode and saves on SIGTERM
        for n, (proc, _) in procs.items():
            if proc.poll() is None:
                os.killpg(proc.pid, sig)
        t0 = time.time()
        while any(proc.poll() is None for proc, _ in procs.values()) and time.time() - t0 < grace:
            time.sleep(0.5)
        for proc, _ in procs.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)

    def on_signal(signum, frame):
        print(f"[train] signal {signum}: stopping all components", flush=True)
        stop_all()
        sys.exit(130)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    for n in names:
        cmd, env = cmds[n]
        log = open(os.path.join(cfg["root"], "logs", f"{n}.log"), "a")
        log.write(f"\n===== {time.strftime('%F %T')} {' '.join(cmd)}\n")
        log.flush()
        procs[n] = (subprocess.Popen(cmd, cwd=REPO, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True), log)
    status = 0
    while True:
        done = {n: proc.poll() for n, (proc, _) in procs.items()}
        failed = [n for n, rc in done.items() if rc not in (None, 0)]
        if failed:
            print(f"[train] {failed} exited with {[done[n] for n in failed]}: stopping all (see {cfg['root']}/logs)",
                  flush=True)
            stop_all()
            status = 1
            break
        if all(rc == 0 for rc in done.values()):
            print("[train] all components finished", flush=True)
            break
        time.sleep(2.0)
    for _, log in procs.values():
        log.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
